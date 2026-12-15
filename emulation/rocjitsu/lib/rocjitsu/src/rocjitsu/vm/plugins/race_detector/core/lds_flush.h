// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/types.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// @brief Reports a tensor or asynchronous copy of LDS bytes stored by an
/// earlier DS or FLAT write, when no LDS flush is ordered between the write and
/// the copy.
///
/// A flush is a 32-bit DS OR from six or more lanes to one dword, completed by
/// a DS wait (docs/race-detector.md, "LDS flush reporting").
///
/// A write by the copying wave is checked whenever it issued before the copy.
/// A write by another wave is checked only once a barrier orders it before the
/// copy; before that, the detector reports the pair as a race.
class LdsFlushTracker {
public:
  /// Whether `event`, an LDS access, is ordered before an access by `accessor`.
  using OrderedBefore = std::function<bool(WaveId accessor, EventId event)>;
  /// The status of a flush. Trimmed events have retired.
  using Status = std::function<EventStatus(EventId event)>;

  /// An atomic with fewer active lanes is not a flush.
  static constexpr int kFlushLanes = 6;

  LdsFlushTracker(int waves, OrderedBefore orderedBefore, Status status)
      : waves_(static_cast<size_t>(waves)), orderedBefore_(std::move(orderedBefore)),
        status_(std::move(status)) {}

  /// @brief Record a DS or FLAT store or atomic to LDS.
  void recordWrite(WaveId wave, EventId event, const IntervalSet &bytes,
                   const InstructionSnapshot &instruction) {
    if (event.isValid() && !bytes.empty()) {
      waves_[wave.value].writes.push_back({event, bytes, instruction, {}});
    }
  }

  /// A fault can cancel a routed issue before its LDS lanes execute. Other
  /// waves can issue newer events while this wave is waiting for a retry.
  void cancelRoutedIssue(WaveId wave, int firstEvent) {
    std::erase_if(waves_[wave.value].writes,
                  [&](const Write &write) { return write.event.value >= firstEvent; });
    for (auto &writer : waves_) {
      for (auto &write : writer.writes) {
        std::erase_if(write.flushes, [&](const Flush &flush) {
          return flush.wave == wave && flush.event.value >= firstEvent;
        });
      }
    }
  }

  /// A peer may see an earlier iteration without seeing the next one. Only
  /// coalesce writes from the same PC once every live wave sees the newer one.
  void publishWrite(WaveId wave, EventId event) {
    auto &writes = waves_[wave.value].writes;
    const auto published = std::ranges::find(writes, event, &Write::event);
    if (published == writes.end()) {
      return;
    }
    const auto redundant = [&](const Write &old) {
      return old.instruction.pc() == published->instruction.pc() &&
             covers(published->bytes, old.bytes);
    };
    writes.erase(std::remove_if(writes.begin(), published, redundant), published);
  }

  /// @brief Record a DS OR, as a flush or as a write.
  ///
  /// `dword` is the LDS dword every active lane addresses, or nullopt when the
  /// lanes address more than one. Returns whether the atomic is a flush.
  bool recordAtomic(WaveId wave, EventId event, std::optional<int> dword, int lanes,
                    const IntervalSet &bytes, const InstructionSnapshot &instruction) {
    if (!dword || lanes < kFlushLanes || !event.isValid()) {
      recordWrite(wave, event, bytes, instruction);
      return false;
    }
    for (size_t i = 0; i < waves_.size(); ++i) {
      const bool own = static_cast<int>(i) == wave.value;
      for (auto &write : waves_[i].writes) {
        // DS instructions of a wave issue in order, so the flush follows each
        // earlier write of its own wave; another wave's write must be ordered
        // before the flush.
        if (std::ranges::find(write.flushes, wave, &Flush::wave) != write.flushes.end() ||
            (!own && !orderedBefore_(wave, write.event))) {
          continue;
        }
        write.flushes.push_back({event, wave});
      }
    }
    return true;
  }

  struct Finding {
    WaveId writerWave{-1};
    InstructionSnapshot writer;
    /// The lowest range of the copy's bytes that overlaps the write.
    Interval bytes{0, 0};
  };

  /// @brief Check a copy by `accessor` that accesses `bytes`, read or written.
  ///
  /// Returns the earlier writes with no flush ordered between them and the
  /// copy, one per writing instruction.
  std::vector<Finding> checkCopy(WaveId accessor, const IntervalSet &bytes) {
    std::vector<Finding> findings;
    for (size_t i = 0; i < waves_.size(); ++i) {
      auto &writes = waves_[i].writes;
      // The detector retires a completed DS event once every live wave has
      // acquired it. No future copy needs the writes covered by that flush.
      std::erase_if(writes, [&](const Write &write) {
        return std::ranges::any_of(write.flushes, [&](const Flush &flush) {
          return status_(flush.event) == EventStatus::RETIRED;
        });
      });
      for (const auto &write : writes) {
        // A write by the copying wave is earlier once it has issued; a flush
        // must follow it even when no wait does.
        if (static_cast<int>(i) != accessor.value && !orderedBefore_(accessor, write.event)) {
          continue;
        }
        if (std::ranges::any_of(write.flushes, [&](const Flush &flush) {
              return status_(flush.event) != EventStatus::ACTIVE &&
                     orderedBefore_(accessor, flush.event);
            })) {
          continue;
        }
        const auto overlap = firstOverlap(write.bytes, bytes);
        if (!overlap || std::ranges::any_of(findings, [&](const Finding &f) {
              return f.writer.pc() == write.instruction.pc();
            })) {
          continue;
        }
        findings.push_back({.writerWave = WaveId{static_cast<int>(i)},
                            .writer = write.instruction,
                            .bytes = *overlap});
      }
    }
    return findings;
  }

private:
  struct Flush {
    EventId event;
    WaveId wave;
  };
  struct Write {
    EventId event;
    IntervalSet bytes;
    InstructionSnapshot instruction;
    /// Only the first covering flush per wave matters. A later flush by that
    /// wave cannot become visible to a copy before the first one.
    std::vector<Flush> flushes;
  };
  struct Wave {
    std::vector<Write> writes;
  };

  /// Whether `outer` covers every byte of `inner`. Both are finalized.
  static bool covers(const IntervalSet &outer, const IntervalSet &inner) {
    for (const auto &iv : inner) {
      auto it = std::ranges::upper_bound(outer, iv.start, {}, &Interval::start);
      if (it == outer.begin() || std::prev(it)->end < iv.end) {
        return false;
      }
    }
    return true;
  }

  static std::optional<Interval> firstOverlap(const IntervalSet &a, const IntervalSet &b) {
    for (const auto &iv : b) {
      const auto it = std::ranges::upper_bound(a, iv.start, {}, &Interval::end);
      if (it != a.end() && it->start < iv.end) {
        return Interval{std::max(it->start, iv.start), std::min(it->end, iv.end)};
      }
    }
    return std::nullopt;
  }

  std::vector<Wave> waves_;
  OrderedBefore orderedBefore_;
  Status status_;
};

} // namespace rocjitsu::plugins::race_detector
