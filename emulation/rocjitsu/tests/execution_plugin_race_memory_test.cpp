// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "execution_plugin_race_test_util.h"
#include "execution_plugin_test_util.h"
#include "race-detector/race_test_instruction.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_address.h"
#include "rocjitsu/isa/decode_result.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/lds.h"
#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"
#include "util/diagnostic.h"

#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand_types.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;
using namespace rocjitsu::plugins::race_detector;
using namespace rocjitsu::test::execution_plugin;

class TexelStatusSparsePage final : public AddressSpaceTranslator {
public:
  VmTranslationResult translate(uint64_t addr, size_t size, VmAccessKind access) const override {
    return IdentityAddressSpaceTranslator{}.translate(addr, size, access);
  }
  std::shared_ptr<const PrtRanges> nonresident_prt_ranges() const override {
    return std::make_shared<const PrtRanges>(PrtRanges{{0x5000, 0x6000}});
  }
};

TEST(RaceDetectorPluginTest, Gfx11BufferTfeTracksOnlyWrittenStatusLanes) {
  for (const char *arch : {"rdna3", "rdna3_5"}) {
    for (bool typed : {false, true}) {
      SCOPED_TRACE(testing::Message() << arch << " typed=" << typed);
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      auto *wave = cu->dispatch_wf(0, 0x8000, 106, 32, 32);
      ASSERT_NE(wave, nullptr);
      std::array<Wavefront *, 1> waves{wave};
      f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
      GpuVm vm;
      const auto space =
          vm.register_address_space(5, std::make_shared<TexelStatusSparsePage>(),
                                    std::make_shared<GpuMemoryPhysicalAccess>(*f.mem));
      cu->set_gpu_vm(&vm);
      wave->set_address_space(space);
      wave->set_exec(3);
      wave->debug_write_sgpr(0, 0x4000);
      wave->debug_write_sgpr(1, 0);
      wave->debug_write_sgpr(2, 0x2000);
      wave->debug_write_sgpr(3, (2u << 28) | (20u << 12) | 4u);
      f.mem->write32(0x4000, 42);
      for (unsigned lane : {0u, 1u}) {
        wave->debug_write_vgpr(0, lane, lane * 0x1000);
        wave->debug_write_vgpr(9, lane, 0xdeadbeef);
      }
      std::vector<uint32_t> code;
      if (typed) {
        rdna3::MtbufBuilderFields fields{};
        fields.offen = fields.tfe = 1;
        fields.vdata = 8;
        fields.soffset = 128;
        fields.format = 20;
        const auto load = rdna3::build_mtbuf(rdna3::kTbufferLoadFormatXMtbuf, fields);
        code.assign(load.begin(), load.end());
      } else {
        rdna3::MubufBuilderFields fields{};
        fields.offen = fields.tfe = 1;
        fields.vdata = 8;
        fields.soffset = 128;
        const auto load = rdna3::build_mubuf(rdna3::kBufferLoadB32Mubuf, fields);
        code.assign(load.begin(), load.end());
      }
      const auto read = rdna3::build_vop1(rdna3::kVMovB32Vop1, {.src0 = 265, .vdst = 3})[0];
      const uint32_t wait = rdna3::build_sopp(rdna3::kSWaitcntSopp, {.simm16 = 0x0007})[0];
      code.insert(code.end(), {read, read, wait, read});
      f.mem->load_image(reinterpret_cast<const uint8_t *>(code.data()), code.size() * 4, wave->pc);
      ASSERT_TRUE(cu->step());
      for (unsigned lane : {0u, 1u}) {
        wave->set_exec(uint64_t{1} << lane);
        const auto count = cu->memory_wait_diagnostic_count();
        const auto size = sink.str().size();
        ASSERT_TRUE(cu->step());
        EXPECT_EQ(wave->debug_read_vgpr(3, lane), lane ? 1u : 0xdeadbeefu);
        EXPECT_EQ(cu->memory_wait_diagnostic_count() - count, lane);
        EXPECT_EQ(sink.str().find("RACE ", size) != std::string::npos, lane != 0);
      }
      const auto count = cu->memory_wait_diagnostic_count();
      const auto size = sink.str().size();
      ASSERT_TRUE(cu->step());
      ASSERT_TRUE(cu->step());
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), count);
      EXPECT_EQ(sink.str().find("RACE ", size), std::string::npos);
      wave->set_address_space({});
      cu->set_gpu_vm(nullptr);
      wave->halt();
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx11FlatVmemReplacementUsesTheWritebackClassAndWrittenLanes) {
  enum Op { Buffer, BufferTfe, BufferD16, Sample };
  for (const auto arch : {"rdna3", "rdna3.5"}) {
    for (auto op : {Buffer, BufferTfe, BufferD16, Sample}) {
      SCOPED_TRACE(testing::Message() << arch << " op=" << op);
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto plugin = std::make_unique<RaceDetectorPlugin>();
      const auto *detector = plugin.get();
      ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      auto *wf = cu->dispatch_wf(0, 0x8000, 106, 32, 32);
      ASSERT_NE(wf, nullptr);
      std::array<Wavefront *, 1> waves{wf};
      f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
      GpuVm vm;
      auto space = vm.register_address_space(5, std::make_shared<TexelStatusSparsePage>(),
                                             std::make_shared<GpuMemoryPhysicalAccess>(*f.mem));
      cu->set_gpu_vm(&vm);
      wf->set_address_space(space);
      wf->set_exec(3);
      constexpr uint32_t flat_value = 0xabcd9876;
      f.mem->write32(0x7000, flat_value);
      f.mem->write32(0x4000, op == BufferD16 ? 0x1234 : 42);
      wf->debug_write_sgpr(0, 0x4000);
      wf->debug_write_sgpr(2, 0x2000);
      wf->debug_write_sgpr(3, (2u << 28) | (20u << 12) | 4u);
      wf->debug_write_sgpr(8, 0x4000 >> 8);
      wf->debug_write_sgpr(9, 20u << 20);
      wf->debug_write_sgpr(11, (9u << 28) | 4); // A 1x1 R32_UINT image.
      wf->debug_write_sgpr(12, 63);
      for (unsigned lane : {0u, 1u}) {
        wf->debug_write_vgpr(4, lane, 0x7000);
        wf->debug_write_vgpr(0, lane, op == BufferTfe ? lane * 0x1000 : 0);
      }
      auto flat = rdna3::build_flat(rdna3::kFlatLoadB32Flat, {.addr = 4, .saddr = 124, .vdst = 9});
      std::vector<uint32_t> words(flat.begin(), flat.end());
      if (op == Sample) {
        auto sample = rdna3::build_mimg(
            rdna3::kImageSampleLzMimg,
            {.dim = 1, .unorm = 1, .dmask = 1, .vaddr = 16, .vdata = 9, .srsrc = 2, .ssamp = 5});
        words.insert(words.end(), sample.begin(), sample.end());
      } else {
        auto buffer = rdna3::build_mubuf(op == BufferD16 ? rdna3::kBufferLoadD16B16Mubuf
                                                         : rdna3::kBufferLoadB32Mubuf,
                                         {.vdata = uint8_t(op == BufferTfe ? 8 : 9),
                                          .tfe = uint8_t(op == BufferTfe),
                                          .offen = 1,
                                          .soffset = 128});
        words.insert(words.end(), buffer.begin(), buffer.end());
      }
      const auto move = op == BufferD16 ? rdna3::kVMovB16Vop1 : rdna3::kVMovB32Vop1;
      const auto read = rdna3::build_vop1(move, {.src0 = 265, .vdst = 3})[0];
      // GFX11 v_mov_b16 selects the high half of v9 through source bit 7.
      const auto read_rest =
          op == BufferD16 ? rdna3::build_vop1(move, {.src0 = 265 | 128, .vdst = 3})[0] : read;
      words.insert(words.end(), {legacy_wait_word(cu->arch(), 0, 63), read, read_rest});
      f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, wf->pc);
      ASSERT_TRUE(cu->step());
      wf->set_exec(op == Buffer ? 2 : 3);
      ASSERT_TRUE(cu->step());
      EXPECT_EQ(sink.str().find("Race on VGPR v9") != std::string::npos, op == Sample);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() != 0, op == Sample);
      ASSERT_TRUE(cu->step());
      EXPECT_EQ(wf->memory_wait_scoreboard()->outstanding(WaitCounterKind::Load), 0u);
      EXPECT_EQ(wf->memory_wait_scoreboard()->outstanding(WaitCounterKind::Ds), 1u);
      auto &race =
          *static_cast<RaceWavefrontState *>(wf->plugin_state(detector->slot_index()))->race_state;
      EXPECT_TRUE(race.hasPendingCounter(WaitCounterType::LGKMCNT));
      wf->set_exec(2);
      const auto count = cu->memory_wait_diagnostic_count();
      const auto messages = sink.str();
      ASSERT_TRUE(cu->step());
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), count);
      EXPECT_EQ(wf->debug_read_vgpr(3, 1), op == BufferTfe ? 1u : op == BufferD16 ? 0x1234u : 42u);
      if (op != Sample) {
        // D16 preserves the upper half on the same lane. The full-width loads
        // preserve the other lane's entire FLAT result.
        const unsigned lane = op == BufferD16 ? 1 : 0;
        wf->set_exec(uint64_t{1} << lane);
        ASSERT_TRUE(cu->step());
        EXPECT_EQ(wf->debug_read_vgpr(3, lane), op == BufferD16 ? (flat_value >> 16) : flat_value);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), count);
      }
      EXPECT_EQ(sink.str(), messages);
      wf->set_address_space({});
      cu->set_gpu_vm(nullptr);
      wf->halt();
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10WaitAndRaceChecksFollowSharedVgprLanes) {
  enum Access { Read, Write, ReadLowAfterD16, ReadLowAfterD16Hi };
  struct Case {
    Access access;
    uint8_t reg, producer_lane, consumer_lane;
    bool wait, hazard;
  };
  // The 64-bit load to v[15:16] straddles the private and shared allocations.
  const Case cases[] = {
      {Read, 16, 2, 34, false, true},
      {Write, 16, 34, 2, false, true},
      {Read, 15, 2, 34, false, false},
      {Read, 15, 2, 2, false, true},
      {Read, 16, 2, 35, false, false},
      {Read, 16, 2, 34, true, false},
      {ReadLowAfterD16, 16, 2, 34, false, true},
      {ReadLowAfterD16Hi, 16, 2, 34, false, false},
  };
  for (const char *arch : {"rdna1", "rdna2"}) {
    for (uint32_t shared : {0u, 16u}) {
      for (const auto &c : cases) {
        SCOPED_TRACE(testing::Message() << arch << " shared=" << shared << " access=" << c.access
                                        << " v" << +c.reg << " producer=" << +c.producer_lane
                                        << " consumer=" << +c.consumer_lane << " wait=" << c.wait);
        PluginFixture f;
        ASSERT_NO_FATAL_FAILURE(f.initialize(2, arch, 64, 106, 32));
        PluginSinkConfig sinks;
        auto &sink = sinks.emplace<StringSink>();
        f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
        ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
        f.soc->set_plugin_group(f.plugin_group_);
        f.plugin_group_->onInit();
        auto *cu = f.cu();
        cu->set_functional_quantum(1);
        auto *wave = cu->dispatch_wf_at(0, 0, 0x8000, 106, 32, 64, 1);
        ASSERT_NE(wave, nullptr);
        ASSERT_NE(wave->vgpr_alloc().base, 0u);
        wave->set_shared_vgpr_count(shared);
        wave->set_lds_size(256);
        std::array waves{wave};
        f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);

        const bool half = c.access == ReadLowAfterD16 || c.access == ReadLowAfterD16Hi;
        const auto ds = half ? rdna2::build_ds(c.access == ReadLowAfterD16 ? rdna2::kDsReadU16D16
                                                                           : rdna2::kDsReadU16D16Hi,
                                               {.addr = 6, .vdst = 16})
                             : rdna2::build_ds(rdna2::kDsReadB64, {.addr = 6, .vdst = 15});
        std::vector<uint32_t> program{ds[0], ds[1],
                                      c.wait ? 0xbf8cc07fu : 0xbf800000u}; // lgkmcnt(0) or nop
        if (half) {
          const auto store =
              rdna2::build_ds(rdna2::kDsWriteB16, {.offset0 = 8, .addr = 6, .data0 = c.reg});
          program.insert(program.end(), store.begin(), store.end());
        } else if (c.access == Read) {
          program.push_back(rdna2::build_vop1(rdna2::kVMovB32Vop1,
                                              {.src0 = uint16_t(256 + c.reg), .vdst = 3})[0]);
        } else {
          program.push_back(
              rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 128, .vdst = c.reg})[0]);
        }
        program.push_back(0xbf810000u);
        f.mem->load_image(reinterpret_cast<const uint8_t *>(program.data()), program.size() * 4,
                          wave->pc);
        wave->set_exec(uint64_t{1} << c.producer_lane);
        ASSERT_TRUE(cu->step());
        wave->set_exec(uint64_t{1} << c.consumer_lane);
        f.run_until_idle();
        ASSERT_TRUE(cu->is_idle());
        const bool hazard = c.hazard && (shared || c.consumer_lane == c.producer_lane);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(hazard));
        EXPECT_EQ(sink.str().find("RACE ") != std::string::npos, hazard) << sink.str();
        if (hazard) {
          EXPECT_NE(sink.str().find(std::format("reg={} wave=0 lane={} ", c.reg, c.consumer_lane)),
                    std::string::npos)
              << sink.str();
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10ImageTfeTracksTheLanesThatReceiveStatus) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(
        f.initialize(1, arch == rocjitsu::IsaFamily::Rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
    PluginSinkConfig sinks;
    auto &sink = sinks.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();
    auto *cu = f.cu();
    constexpr uint64_t pc = 0x8000;
    auto *wave = cu->dispatch_wf(0, pc, 106, 32, 32);
    ASSERT_NE(wave, nullptr);
    std::array<Wavefront *, 1> waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
    GpuVm vm;
    auto space = vm.register_address_space(5, std::make_shared<TexelStatusSparsePage>(),
                                           std::make_shared<GpuMemoryPhysicalAccess>(*f.mem));
    cu->set_gpu_vm(&vm);
    wave->set_process_id(5);
    wave->set_address_space(space);
    // 2048x1 linear R32_UINT. Texel 1024 is in the sparse page at 0x5000.
    const std::array descriptor{0x40u,
                                (20u << 20) | (3u << 30),
                                511u,
                                (9u << 28) | 4u | (1u << 9),
                                arch == rocjitsu::IsaFamily::Rdna2 ? 2047u : 0u,
                                0u,
                                0u,
                                0u};
    for (unsigned i = 0; i < descriptor.size(); ++i) {
      wave->debug_write_sgpr(i, descriptor[i]);
    }
    wave->set_exec(3);
    for (unsigned lane : {0u, 1u}) {
      wave->debug_write_vgpr(0, lane, lane * 1024);
      wave->debug_write_vgpr(1, lane, 0);
      wave->debug_write_vgpr(9, lane, 0xdeadbeef);
    }
    rdna1::MimgBuilderFields fields{};
    fields.dim = fields.unorm = fields.dmask = fields.tfe = 1;
    fields.vdata = 8;
    const auto fetch = rdna1::build_mimg(rdna1::kImageLoadMimg, fields);
    const auto read = rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 265, .vdst = 3})[0];
    const uint32_t code[]{fetch[0], fetch[1], read, read, legacy_wait_word(arch, 0, 63), read};
    f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), pc);
    ASSERT_TRUE(cu->step());
    ASSERT_EQ(wave->pc, pc + 8);
    for (unsigned lane : {0u, 1u}) {
      const auto before = sink.str().size();
      const auto count = cu->memory_wait_diagnostic_count();
      wave->set_exec(uint64_t{1} << lane);
      ASSERT_TRUE(cu->step());
      EXPECT_EQ(wave->debug_read_vgpr(3, lane), lane ? 1u : 0xdeadbeefu);
      EXPECT_EQ(sink.str().find("RACE ", before) != std::string::npos, lane != 0);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() - count, lane);
    }
    const auto before = sink.str().size();
    const auto count = cu->memory_wait_diagnostic_count();
    ASSERT_TRUE(cu->step());
    ASSERT_TRUE(cu->step());
    EXPECT_EQ(sink.str().find("RACE ", before), std::string::npos);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), count);
    // An older texture sample and an ordinary fetch have distinct GFX10 writeback classes.
    const auto sample = rdna1::build_mimg(
        rdna1::kImageSampleLz, {.dim = 1, .dmask = 1, .vaddr = 5, .vdata = 9, .ssamp = 2});
    const auto unrelated = rdna1::build_mimg(
        rdna1::kImageSampleLz, {.dim = 1, .dmask = 1, .vaddr = 5, .vdata = 6, .ssamp = 2});
    wave->set_exec(2);
    wave->debug_write_vgpr(5, 1, 0);
    for (unsigned intervening : {0u, 1u}) {
      for (unsigned threshold : {0u, 1u, 2u}) {
        SCOPED_TRACE(testing::Message() << "intervening=" << intervening << " wait=" << threshold);
        std::vector<uint32_t> program{legacy_wait_word(arch, 0, 0), sample[0], sample[1]};
        if (intervening) {
          program.insert(program.end(), {unrelated[0], unrelated[1]});
        }
        program.insert(program.end(), {legacy_wait_word(arch, threshold, 0), fetch[0], fetch[1]});
        const uint64_t start = 0x9000 + (3 * intervening + threshold) * 256;
        wave->pc = start;
        f.mem->load_image(reinterpret_cast<const uint8_t *>(program.data()),
                          program.size() * sizeof(uint32_t), start);
        const auto fetch_pc = start + (program.size() - 2) * sizeof(uint32_t);
        for (unsigned step = 0; step < 32 && wave->pc < fetch_pc; ++step) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wave->pc, fetch_pc);
        const auto count = cu->memory_wait_diagnostic_count();
        testing::internal::CaptureStderr();
        const bool stepped = cu->step();
        const auto diagnostic = testing::internal::GetCapturedStderr();
        ASSERT_TRUE(stepped);
        EXPECT_EQ(wave->debug_read_vgpr(9, 1), 1u);
        const bool hazard = threshold > intervening;
        EXPECT_EQ(cu->memory_wait_diagnostic_count() - count, unsigned(hazard));
        if (hazard) {
          EXPECT_NE(diagnostic.find("A wait threshold <= " + std::to_string(intervening) +
                                    " is required"),
                    std::string::npos);
        }
      }
    }
    wave->set_address_space({});
    cu->set_gpu_vm(nullptr);
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, Rdna1TexelStatusIsAFullDwordResultOnActiveLanes) {
  PluginFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(1, "rdna1", 32, 106, 32));
  PluginSinkConfig sinks;
  auto &sink = sinks.emplace<StringSink>();
  f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
  auto race = std::make_unique<RaceDetectorPlugin>();
  ASSERT_TRUE(f.plugin_group_->add(std::move(race)));
  f.soc->set_plugin_group(f.plugin_group_);
  f.plugin_group_->onInit();
  auto *cu = f.cu();
  auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
  ASSERT_NE(wave, nullptr);
  std::array<Wavefront *, 1> waves{wave};
  f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
  GpuVm vm;
  const auto as = vm.register_address_space(5, std::make_shared<TexelStatusSparsePage>(),
                                            std::make_shared<GpuMemoryPhysicalAccess>(*f.mem));
  cu->set_gpu_vm(&vm);
  wave->set_address_space(as);
  wave->set_process_id(5);
  const auto sb = wave->sgpr_alloc().base;
  const auto vb = wave->vgpr_alloc().base;
  for (uint32_t i = 0; i < 16; ++i) {
    cu->write_sgpr(sb + i, 0);
  }
  cu->write_sgpr(sb, 0x4000 >> 8);
  cu->write_sgpr(sb + 1, (20u << 20) | (1u << 29)); // 1x1 R32_UINT.
  cu->write_sgpr(sb + 3, (9u << 28) | 4);
  cu->write_sgpr(sb + 5, 256u << 8); // Warn for LOD below 1.0.
  cu->write_sgpr(sb + 10, 1u << 26); // Mip filtering enables the warning.
  cu->write_sgpr(sb + 12, 0x4000);
  cu->write_sgpr(sb + 14, 0x3000);
  cu->write_sgpr(sb + 15, (3u << 28) | (20u << 12));
  f.mem->write32(0x4000, 12345);
  for (unsigned lane : {1u, 2u}) {
    cu->write_vgpr(vb, lane, 0);
    cu->write_vgpr(vb + 1, lane, 0);
  }
  for (const auto &[image, d16, flag, dst] :
       std::array<std::tuple<bool, bool, bool, uint8_t>, 6>{{{false, false, true, 8},
                                                             {true, false, true, 8},
                                                             {true, true, true, 8},
                                                             {false, false, false, 8},
                                                             {true, false, false, 8},
                                                             {false, false, true, 15}}}) {
    SCOPED_TRACE(testing::Message() << image << "/" << d16 << "/" << flag << "/v" << unsigned(dst));
    const uint8_t payload = d16 ? 2 : 1;
    const uint8_t status = dst + payload;
    const bool writes_status = flag && status < wave->num_vgprs();
    const uint32_t sentinel = 0xfeedbeefu;
    for (unsigned lane = 0; lane <= 2; ++lane) {
      cu->write_vgpr(vb + status, lane, sentinel);
    }
    // Buffer VADDR aliases its status slot. Lane 1 is resident, lane 2 is in the hole.
    if (!image) {
      cu->write_vgpr(vb + status, 1, 0);
      cu->write_vgpr(vb + status, 2, 0x1000);
    }
    wave->set_exec(6);
    const auto fetch =
        image ? rdna1::build_mimg(rdna1::kImageSampleLzMimg, {.dim = 1,
                                                              .dmask = uint8_t(d16 ? 7 : 1),
                                                              .lwe = uint8_t(flag),
                                                              .vdata = dst,
                                                              .ssamp = 2,
                                                              .d16 = uint8_t(d16)})
              : rdna1::build_mubuf(rdna1::kBufferLoadDword, {.offen = 1,
                                                             .vaddr = status,
                                                             .vdata = dst,
                                                             .srsrc = 3,
                                                             .tfe = uint8_t(flag),
                                                             .soffset = 128});
    const uint64_t pc = wave->pc + 0x100;
    wave->pc = pc; // Distinct PCs avoid race-report deduplication between cases.
    const auto read =
        rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = uint16_t(256 + status), .vdst = 3})[0];
    const uint32_t code[] = {fetch[0], fetch[1], read, read, legacy_wait_word(cu->arch(), 0, 63),
                             read,     S_ENDPGM};
    f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), pc);
    const auto advance = [&](unsigned word) {
      for (unsigned tick = 0; tick < 32 && wave->pc < pc + 4 * word; ++tick) {
        ASSERT_TRUE(cu->step());
      }
      ASSERT_EQ(wave->pc, pc + 4 * word);
    };
    ASSERT_NO_FATAL_FAILURE(advance(2));
    EXPECT_EQ(cu->read_vgpr_storage(vb + status, 0), sentinel);
    EXPECT_EQ(cu->read_vgpr_storage(vb + status, 2),
              writes_status ? (image ? 2u : 1u) : (image ? sentinel : 0x1000u));
    const auto pending_loads = [&](uint16_t reg) {
      return wave->memory_wait_shadow().pending({RegClass::VGPR, reg, 1});
    };
    EXPECT_EQ(pending_loads(dst), !flag || writes_status);
    EXPECT_EQ(pending_loads(status), writes_status);
    const auto before = sink.str().size();
    // The buffer preserves the resident status. Both active texture lanes have a LOD warning.
    wave->set_exec(image ? 1 : 2);
    ASSERT_NO_FATAL_FAILURE(advance(3));
    EXPECT_EQ(sink.str().find("RACE ", before), std::string::npos);
    wave->set_exec(4);
    ASSERT_NO_FATAL_FAILURE(advance(4));
    EXPECT_EQ(sink.str().find("RACE ", before) != std::string::npos, writes_status)
        << sink.str().substr(before);
    const auto after = sink.str().size();
    ASSERT_NO_FATAL_FAILURE(advance(6));
    EXPECT_FALSE(pending_loads(status));
    EXPECT_EQ(sink.str().find("RACE ", after), std::string::npos);
  }
  wave->set_address_space({});
  cu->set_gpu_vm(nullptr);
  wave->halt();
}

TEST(RaceDetectorPluginTest, Gfx10PackedImageOperandsMatchWaitChecksAndRegisterReads) {
  struct Case {
    uint8_t dim;
    uint16_t opcode;
    bool a16;
    bool nsa;
    // Prefix (offset, bias, compare or directional gradients), followed by coordinates.
    std::vector<uint8_t> masks;
    bool compare = false;
  };
  const Case cases[] = {
      {0, rdna1::kImageSampleDG16Mimg, false, false, {0x3, 0x3, 0xf}},
      {0, rdna1::kImageSampleDG16Mimg, true, false, {0x3, 0x3, 0x3}},
      {1, rdna1::kImageSampleDG16Mimg, true, false, {0xf, 0xf, 0xf}},
      {2,
       rdna1::kImageSampleCDOG16Mimg,
       true,
       true,
       {0xf, 0xf, 0xf, 0x3, 0xf, 0x3, 0xf, 0x3},
       true},
      {3, rdna1::kImageSampleDOG16Mimg, false, true, {0xf, 0xf, 0xf, 0xf, 0xf, 0xf}},
      {0, rdna1::kImageSampleBMimg, true, false, {0x3, 0x3}},
      {1, rdna1::kImageSampleCBOMimg, true, true, {0xf, 0x3, 0xf, 0xf}, true},
      {1, rdna1::kImageGather4BMimg, true, false, {0x3, 0xf}},
      {0, rdna1::kImageSampleBMimg, false, false, {0xf, 0xf}},
      {0, rdna1::kImageSampleDMimg, true, false, {0xf, 0xf, 0x3}},
      {2, rdna1::kImageSampleDMimg, false, false, {0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf}},
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const bool gfx1010 = arch == rocjitsu::IsaFamily::Rdna1;
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(1, gfx1010 ? "rdna1" : "rdna2", 32, 106, 32));
    PluginSinkConfig sinks;
    auto &sink = sinks.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
    auto observed = std::make_unique<OrderingPlugin>();
    auto &events = observed->events;
    ASSERT_TRUE(f.plugin_group_->add(std::move(observed)));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();
    auto *cu = f.cu();
    auto *wave = cu->dispatch_wf(0, 0x8000, 106, 32, 32);
    ASSERT_NE(wave, nullptr);
    std::array<Wavefront *, 1> waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(0, 0, 32, 106, waves);
    wave->set_lds_size(16);
    wave->set_m0(16);
    cu->lds().write32(wave->lds_base(), 0);
    const auto vb = wave->vgpr_alloc().base;
    const auto sb = wave->sgpr_alloc().base;
    constexpr uint32_t texel = 0x40e00000; // R32_FLOAT 7.0.
    // A point on a cube seam can select an adjacent face. Each 1x1 R32 face occupies one aligned
    // row.
    for (unsigned face = 0; face < 6; ++face) {
      f.mem->write32(0x4000 + 256 * face, texel);
    }
    cu->write_sgpr(sb, 0x4000 >> 8);
    cu->write_sgpr(sb + 1, 22u << 20);
    cu->write_sgpr(sb + 8, 7u << 12); // Compare ALWAYS.
    const auto issue = [&](const auto &words, uint64_t exec) {
      const uint64_t pc = wave->pc + 0x80;
      wave->pc = pc;
      wave->set_exec(exec);
      f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, pc);
      for (unsigned tick = 0; tick < 32 && wave->pc == pc; ++tick) {
        ASSERT_TRUE(cu->step());
      }
      ASSERT_EQ(wave->pc, pc + words.size() * 4);
    };
    const auto check_input = [&](const auto &instruction, uint8_t reg, uint8_t mask,
                                 const auto &prepare, const auto &verify) {
      for (const bool high : {false, true}) {
        const auto producer = rdna1::build_ds(high ? rdna1::kDsReadU16D16Hi : rdna1::kDsReadU16D16,
                                              {.addr = 30, .vdst = reg});
        for (const auto &[lanes, waited] : {std::pair{4u, false}, {4u, true}, {2u, false}}) {
          SCOPED_TRACE(testing::Message() << "v" << unsigned(reg) << " high=" << high
                                          << " lanes=" << lanes << " waited=" << waited);
          prepare(high);
          ASSERT_NO_FATAL_FAILURE(issue(producer, lanes));
          if (waited) {
            ASSERT_NO_FATAL_FAILURE(issue(std::array{legacy_wait_word(arch, 63, 0)}, 1));
          }
          events.clear();
          const auto output = sink.str().size();
          const auto warnings = cu->memory_wait_diagnostic_count();
          ASSERT_NO_FATAL_FAILURE(issue(instruction, 5));
          const bool hazard = !waited && (lanes & 5) && (mask & (high ? 0xc : 0x3));
          EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, hazard);
          EXPECT_EQ(sink.str().find("type=VGPR access=read reg=" + std::to_string(reg) + " ",
                                    output) != std::string::npos,
                    hazard);
          std::array<uint8_t, 32> bytes{};
          for (const auto &event : events) {
            if (event.kind == HookEvent::READ_VGPR && event.physical_reg == vb + reg) {
              for (unsigned lane = 0; lane < bytes.size(); ++lane) {
                if ((event.lane_mask >> lane) & 1) {
                  bytes[lane] |= event.byte_mask;
                }
              }
            }
          }
          for (unsigned lane = 0; lane < bytes.size(); ++lane) {
            EXPECT_EQ(bytes[lane], lane == 0 || lane == 2 ? mask : 0) << lane;
          }
          verify();
          ASSERT_NO_FATAL_FAILURE(issue(std::array{legacy_wait_word(arch, 0, 0)}, 1));
        }
      }
    };
    for (const auto &test : cases) {
      SCOPED_TRACE(testing::Message() << int(arch) << " dim=" << unsigned(test.dim)
                                      << " op=" << test.opcode << " a16=" << test.a16);
      cu->write_sgpr(sb + 3, ((8u + test.dim) << 28) | 4u);
      cu->write_sgpr(sb + 4, test.dim == 3 ? 5 : test.dim < 2 && !gfx1010 ? 63 : 0);
      const auto reg_at = [&](unsigned i) { return uint8_t(test.nsa ? 2 * i + 1 : i); };
      const unsigned nsa = test.nsa ? (test.masks.size() + 2) / 4 : 0;
      const auto base = rdna1::build_mimg(test.opcode, {.nsa = uint8_t(nsa),
                                                        .dim = test.dim,
                                                        .dmask = 1,
                                                        .vaddr = reg_at(0),
                                                        .vdata = 24,
                                                        .ssamp = 2,
                                                        .a16 = uint8_t(test.a16)});
      std::vector<uint32_t> sample(base.begin(), base.end());
      sample.resize(2 + nsa);
      if (test.nsa) {
        for (unsigned i = 1; i < test.masks.size(); ++i) {
          sample[2 + (i - 1) / 4] |= uint32_t(reg_at(i)) << (8 * ((i - 1) % 4));
        }
      }
      for (unsigned word = 0; word < test.masks.size(); ++word) {
        ASSERT_NO_FATAL_FAILURE(check_input(
            sample, reg_at(word), test.masks[word], [](bool) {},
            [&] {
              EXPECT_EQ(cu->read_vgpr_storage(vb + 24, 2), test.compare ? 0x3f800000u : texel);
            }));
      }
    }
    // Choose between two 1D mip levels using the low FP16; the high half contains a NaN.
    cu->write_sgpr(sb + 1, (22u << 20) | (1u << 30));     // Width 2.
    cu->write_sgpr(sb + 3, (8u << 28) | (1u << 16) | 4u); // LAST_LEVEL=1.
    cu->write_sgpr(sb + 4, gfx1010 ? 0 : 63);
    cu->write_sgpr(sb + 5, 1u << 4); // MAX_MIP=1.
    cu->write_sgpr(sb + 9, 256u << 12);
    cu->write_sgpr(sb + 10, 1u << 26);    // Point mip filter.
    constexpr uint32_t mip1 = 0x40400000; // 3.0.
    cu->write_sgpr(sb, 0x6000 >> 8);
    // In a GFX10 linear mip chain the smaller, one-texel level is first.
    f.mem->write32(0x6000, mip1);
    f.mem->write32(0x6100, texel);
    f.mem->write32(0x6104, texel);
    for (bool bias : {false, true}) {
      for (bool higher : {false, true}) {
        SCOPED_TRACE(testing::Message() << "numeric bias=" << bias << " higher=" << higher);
        for (unsigned lane = 0; lane < 4; ++lane) {
          const uint32_t low = higher ? 0x3c00 : bias ? 0 : 0x3800;
          cu->write_vgpr(vb, lane, 0x7e000000u | low);
          cu->write_vgpr(vb + 1, lane, bias && (lane & 1) ? 0x3800 : 0);
          cu->write_vgpr(vb + 2, lane, 0);
        }
        ASSERT_NO_FATAL_FAILURE(
            issue(rdna1::build_mimg(bias ? rdna1::kImageSampleBMimg : rdna1::kImageSampleDG16Mimg,
                                    {.dmask = 1, .vdata = 24, .ssamp = 2, .a16 = 1}),
                  15));
        EXPECT_EQ(cu->read_vgpr_storage(vb + 24, 0), higher ? mip1 : texel);
        ASSERT_NO_FATAL_FAILURE(issue(std::array{legacy_wait_word(arch, 0, 0)}, 1));
      }
    }
    struct Transfer {
      uint16_t op;
      uint8_t dim;
      std::vector<uint32_t> coords;
      unsigned offset; // Byte offset for lane 2.
      bool a16 = true;
      bool nsa = false;
      bool returns = false; // GLC on an atomic.
    };
    const unsigned msaa_offset = gfx1010 ? 32892 : 32956; // (3,7), fragment 2, 64KB_R_X.
    std::vector<Transfer> transfers{
        {rdna1::kImageLoadMimg, 0, {1}, 4},
        {rdna1::kImageLoadPckMimg, 0, {1}, 4},
        {rdna1::kImageStoreMimg, 0, {1}, 4},
        {rdna1::kImageAtomicAddMimg, 0, {1}, 4},
        {rdna1::kImageAtomicAddMimg, 0, {1}, 4, true, false, true},
        {rdna1::kImageLoadMimg, 4, {1, 1}, 260},
        {rdna1::kImageStorePckMimg, 5, {1, 1, 1}, 772, true, true},
        {rdna1::kImageAtomicAddMimg, 2, {1, 1, 1}, 772, true, true, true},
        {rdna1::kImageLoadMipMimg, 1, {1, 1, 1}, 260, true, true},
        {rdna1::kImageStoreMipPckMimg, 1, {1, 1, 1}, 260, true, true},
        {rdna1::kImageLoadMimg, 6, {3, 7, 2}, msaa_offset, true, true},
        {rdna1::kImageStoreMimg, 6, {3, 7, 2}, msaa_offset, true, true},
        {rdna1::kImageLoadMimg, 0, {1}, 4, false},
        {rdna1::kImageGetResinfoMimg, 1, {1}, 0},
        {rdna1::kImageGetResinfoMimg, 1, {0x7e000001}, 0, false},
    };
    if (arch == rocjitsu::IsaFamily::Rdna2) {
      // On a four-sample surface DMASK=1 fetches fragment zero for every index.
      transfers.push_back({rdna2::kImageMsaaLoadMimg, 6, {3, 7, 2}, 188, true, true});
    }
    unsigned base_address = 0x200000;
    for (const auto &test : transfers) {
      SCOPED_TRACE(testing::Message()
                   << int(arch) << " transfer=" << test.op << " dim=" << unsigned(test.dim)
                   << " a16=" << test.a16 << " return=" << test.returns);
      const bool query = test.op == rdna1::kImageGetResinfoMimg;
      const bool atomic = test.op == rdna1::kImageAtomicAddMimg;
      const bool store = test.op == rdna1::kImageStoreMimg ||
                         test.op == rdna1::kImageStorePckMimg ||
                         test.op == rdna1::kImageStoreMipPckMimg;
      const bool mip =
          query || test.op == rdna1::kImageLoadMipMimg || test.op == rdna1::kImageStoreMipPckMimg;
      const bool msaa = test.dim == 6;
      const unsigned height = msaa ? 8 : mip ? 4 : 2;
      const unsigned levels = msaa ? 2 : unsigned(mip);
      base_address += 0x10000;
      cu->write_sgpr(sb, base_address >> 8);
      cu->write_sgpr(sb + 1, (20u << 20) | (3u << 30)); // R32_UINT, width 8.
      cu->write_sgpr(sb + 2, 1u | ((height - 1) << 14));
      cu->write_sgpr(sb + 3,
                     ((8u + test.dim) << 28) | (msaa ? 27u << 20 : 0) | (levels << 16) | 4u);
      cu->write_sgpr(sb + 4, test.dim == 2 || test.dim == 4 || test.dim == 5 ? 1
                             : gfx1010                                       ? 0
                                                                             : 63);
      cu->write_sgpr(sb + 5, unsigned(mip) << 4);
      const unsigned count = test.a16 ? (test.coords.size() + 1) / 2 : test.coords.size();
      const auto reg_at = [&](unsigned word) { return uint8_t(test.nsa ? 2 * word + 1 : word); };
      const auto encoded = rdna1::build_mimg(test.op, {.nsa = uint8_t(test.nsa),
                                                       .dim = test.dim,
                                                       .dmask = 1,
                                                       .unorm = 1,
                                                       .glc = uint8_t(test.returns),
                                                       .r128 = uint8_t(msaa),
                                                       .vaddr = reg_at(0),
                                                       .vdata = 24,
                                                       .a16 = uint8_t(test.a16)});
      std::vector<uint32_t> words(encoded.begin(), encoded.end());
      if (test.nsa) {
        words.push_back(0);
        for (unsigned i = 1; i < count; ++i) {
          words[2] |= uint32_t(reg_at(i)) << (8 * (i - 1));
        }
      }
      for (unsigned index = 0; index < count; ++index) {
        const bool odd_tail = test.a16 && index * 2 + 1 == test.coords.size();
        const auto prepare = [&](bool high) {
          cu->l1_vector().flush_all();
          cu->l2()->flush_all();
          f.mem->write32(base_address, 17);
          f.mem->write32(base_address + test.offset, 99);
          for (unsigned lane = 0; lane <= 2; ++lane) {
            // Lane 0 uses x=0, leaving lane 2 as the sole writer at the tested texel.
            const auto coord = [&](unsigned i) {
              return lane == 0 && i == 0 && !query ? 0u : test.coords[i];
            };
            for (unsigned i = 0; i < count; ++i) {
              uint32_t value = test.a16 ? coord(2 * i) : coord(i);
              if (test.a16) {
                value |= (2 * i + 1 < test.coords.size() ? coord(2 * i + 1) : 0x7e00u) << 16;
              }
              cu->write_vgpr(vb + reg_at(i), lane, value);
              if (i == index) {
                cu->lds().write32(wave->lds_base() + 4 * lane, high ? value >> 16 : value & 0xffff);
              }
            }
            cu->write_vgpr(vb + 30, lane, 4 * lane);
            cu->write_vgpr(vb + 24, lane, store || atomic ? 7u : 0xdeadbeefu);
          }
        };
        const auto verify = [&] {
          const unsigned result = query                                ? (test.a16 ? 4 : 0)
                                  : store || (atomic && !test.returns) ? 7
                                                                       : 99;
          EXPECT_EQ(cu->read_vgpr_storage(vb + 24, 2), result);
          cu->l1_vector().flush_all();
          cu->l2()->flush_all();
          EXPECT_EQ(f.mem->read32(base_address + test.offset), atomic ? 106u : store ? 7u : 99u);
        };
        ASSERT_NO_FATAL_FAILURE(
            check_input(words, reg_at(index), odd_tail ? 0x3 : 0xf, prepare, verify));
        if (store || (atomic && !test.returns)) {
          ASSERT_NO_FATAL_FAILURE(
              issue(rdna1::build_sopk(rdna1::kSWaitcntVscnt, {.sdst = 125}), 1));
        }
      }
    }
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, Gfx10ResourceInfoTracksVmcntAndVgprWriteback) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(arch);
    const bool gfx1010 = arch == rocjitsu::IsaFamily::Rdna1;
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(1, gfx1010 ? "rdna1" : "rdna2", 32, 106, 32));
    PluginSinkConfig sinks;
    auto &sink = sinks.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    auto plugin = std::make_unique<RaceDetectorPlugin>();
    auto *observer = plugin.get();
    ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
    auto routing = std::make_unique<MemoryObservationPlugin>();
    const auto &routed = routing->accesses;
    ASSERT_TRUE(f.plugin_group_->add(std::move(routing)));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();
    auto *cu = f.cu();
    auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
    ASSERT_NE(wave, nullptr);
    std::array<Wavefront *, 1> waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
    auto &race =
        *static_cast<RaceWavefrontState *>(wave->plugin_state(observer->slot_index()))->race_state;
    const auto sb = wave->sgpr_alloc().base;
    const auto vb = wave->vgpr_alloc().base;
    cu->write_sgpr(sb, 0x4000 >> 8);
    cu->write_sgpr(sb + 1, 20u << 20);
    cu->write_sgpr(sb + 3, (9u << 28) | 4u);
    cu->write_sgpr(sb + 4, gfx1010 ? 0 : 63);
    cu->write_sgpr(sb + 12, 0x4000);
    cu->write_sgpr(sb + 14, 256);
    cu->write_sgpr(sb + 15, (3u << 28) | (20u << 12));
    f.mem->write32(0x4000, 123);
    const auto step = [&](const auto &words, uint64_t exec) {
      const uint64_t pc = wave->pc + 0x100;
      wave->pc = pc;
      wave->set_exec(exec);
      f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), sizeof(words), pc);
      for (unsigned tick = 0; tick < 32 && wave->pc == pc; ++tick) {
        ASSERT_TRUE(cu->step());
      }
      ASSERT_EQ(wave->pc, pc + sizeof(words));
    };
    const auto wait = [&](uint8_t threshold) {
      ASSERT_NO_FATAL_FAILURE(step(std::array{legacy_wait_word(arch, threshold, 63)}, 1));
    };
    const auto read = [&](uint16_t reg, uint64_t exec, bool hazard) {
      SCOPED_TRACE(testing::Message() << "read v" << reg << " exec=" << exec);
      const auto output = sink.str().size();
      ASSERT_NO_FATAL_FAILURE(step(
          rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = uint16_t(256 + reg), .vdst = 3}), exec));
      EXPECT_EQ(sink.str().find("type=VGPR access=read reg=" + std::to_string(reg), output) !=
                    std::string::npos,
                hazard);
    };
    const auto fetch = [](bool sample, uint8_t dst) {
      return sample ? rdna1::build_mimg(rdna1::kImageSampleLz,
                                        {.dim = 1, .dmask = 1, .vdata = dst, .ssamp = 2})
                    : rdna1::build_mubuf(rdna1::kBufferLoadDword,
                                         {.vdata = dst, .srsrc = 3, .soffset = 128});
    };
    const auto query = [](uint8_t dst, uint8_t addr = 0, uint8_t mask = 3) {
      return rdna1::build_mimg(rdna1::kImageGetResinfo,
                               {.dim = 1, .dmask = mask, .vaddr = addr, .vdata = dst});
    };
    for (uint32_t reg : {8u, 9u}) {
      for (unsigned lane : {1u, 2u}) {
        cu->write_vgpr(vb + reg, lane, 0xdeadbeef);
      }
      ASSERT_NO_FATAL_FAILURE(step(query(8), 5));
      EXPECT_EQ(cu->read_vgpr_storage(vb + reg, 1), 0xdeadbeefu);
      EXPECT_NE(cu->read_vgpr_storage(vb + reg, 2), 0xdeadbeefu);
      ASSERT_NO_FATAL_FAILURE(read(reg, 2, false));
      ASSERT_NO_FATAL_FAILURE(read(reg, 4, true));
      ASSERT_NO_FATAL_FAILURE(wait(0));
      ASSERT_NO_FATAL_FAILURE(read(reg, 4, false));
    }

    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << "query VADDR waited=" << waited);
      ASSERT_NO_FATAL_FAILURE(step(query(8), 1));
      if (waited) {
        ASSERT_NO_FATAL_FAILURE(wait(0));
      }
      const auto output = sink.str().size();
      ASSERT_NO_FATAL_FAILURE(step(query(12, 8), 1));
      EXPECT_EQ(sink.str().find("type=VGPR access=read reg=8", output) != std::string::npos,
                !waited);
      ASSERT_NO_FATAL_FAILURE(wait(0));
    }
    const auto output = sink.str().size();
    ASSERT_NO_FATAL_FAILURE(step(query(8, 8), 1));
    EXPECT_EQ(sink.str().find("RACE ", output), std::string::npos);
    ASSERT_NO_FATAL_FAILURE(wait(0));
    cu->write_vgpr(vb + 8, 0, 0xdeadbeefu);
    cu->write_vgpr(vb + 9, 0, 0xbad0c0deu);
    ASSERT_NO_FATAL_FAILURE(step(query(8, 0, 0), 1));
    EXPECT_EQ(cu->read_vgpr_storage(vb + 8, 0), 0u);
    EXPECT_EQ(cu->read_vgpr_storage(vb + 9, 0), 0xbad0c0deu);
    ASSERT_NO_FATAL_FAILURE(read(8, 1, true));
    ASSERT_NO_FATAL_FAILURE(wait(0));

    cu->write_sgpr(sb + 3, 0); // An unbound image still writes zero results.
    cu->write_vgpr(vb + 8, 0, 0xdeadbeefu);
    ASSERT_NO_FATAL_FAILURE(step(query(8), 1));
    EXPECT_EQ(cu->read_vgpr_storage(vb + 8, 0), 0u);
    ASSERT_NO_FATAL_FAILURE(read(8, 1, true));
    ASSERT_NO_FATAL_FAILURE(wait(0));
    cu->write_sgpr(sb + 3, (9u << 28) | 4u);

    // Even an empty or suppressed younger query moves the older load's VMCNT position.
    for (const auto &[exec, dst] : {std::pair{1u, 8u}, {0u, 8u}, {1u, 15u}}) {
      SCOPED_TRACE(testing::Message() << "exec=" << exec << " dst=" << dst);
      const auto routes = routed.size();
      ASSERT_NO_FATAL_FAILURE(step(fetch(false, 12), 1));
      ASSERT_EQ(routed.size(), routes + 1);
      ASSERT_NO_FATAL_FAILURE(step(query(dst), exec));
      EXPECT_EQ(routed.size(), routes + 1);
      const auto &events = race.getWaveMemoryEvents();
      EXPECT_TRUE(events.empty());
      EXPECT_EQ(wave->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Load), 2u);
      ASSERT_NO_FATAL_FAILURE(wait(1));
      ASSERT_NO_FATAL_FAILURE(read(12, 1, false));
      EXPECT_EQ(cu->read_vgpr_storage(vb + 3, 0), 123u);
      ASSERT_NO_FATAL_FAILURE(read(dst, 1, exec && dst == 8));
      ASSERT_NO_FATAL_FAILURE(wait(0));
    }
    ASSERT_NO_FATAL_FAILURE(step(query(8), 4));
    ASSERT_NO_FATAL_FAILURE(wait(0));
    const auto query_value = cu->read_vgpr_storage(vb + 9, 2);
    ASSERT_NE(query_value, 123u);
    for (bool sample : {false, true}) {
      for (bool query_first : {false, true}) {
        SCOPED_TRACE(testing::Message() << "sample=" << sample << " query_first=" << query_first);
        const auto q = query(8);
        const auto peer = fetch(sample, 9); // Only the query's second result overlaps.
        ASSERT_NO_FATAL_FAILURE(step(query_first ? q : peer, 4));
        const auto output = sink.str().size();
        ASSERT_NO_FATAL_FAILURE(step(query_first ? peer : q, 4));
        EXPECT_EQ(sink.str().find("type=VGPR access=write reg=9", output) != std::string::npos,
                  sample);
        ASSERT_NO_FATAL_FAILURE(wait(0));
        if (!sample) {
          EXPECT_EQ(cu->read_vgpr_storage(vb + 9, 2), query_first ? 123u : query_value);
        }
      }
    }
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, Gfx10IssuedEmptyFetchCountsTowardsPartialVmcnt) {
  enum class Younger {
    Active,
    Empty,
    Suppressed,
    NotIssued,
    Store,
    EmptyFlat,
    SuppressedFlat,
    EmptyFlatStore
  };
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const bool rdna1 = arch == rocjitsu::IsaFamily::Rdna1;
    SCOPED_TRACE(rdna1 ? "rdna1" : "rdna2");
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(1, rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
    PluginSinkConfig sinks;
    auto &sink = sinks.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    auto race = std::make_unique<RaceDetectorPlugin>();
    auto *plugin = race.get();
    ASSERT_TRUE(f.plugin_group_->add(std::move(race)));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();
    auto *cu = f.cu();
    auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
    ASSERT_NE(wave, nullptr);
    std::array<Wavefront *, 1> waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
    auto &race_state =
        *static_cast<RaceWavefrontState *>(wave->plugin_state(plugin->slot_index()))->race_state;
    GpuVm vm;
    auto space = vm.register_address_space(5, std::make_shared<TexelStatusSparsePage>(),
                                           std::make_shared<GpuMemoryPhysicalAccess>(*f.mem));
    cu->set_gpu_vm(&vm);
    wave->set_address_space(space);
    wave->set_process_id(5);
    const auto sb = wave->sgpr_alloc().base;
    for (unsigned i = 0; i < 16; ++i) {
      cu->write_sgpr(sb + i, 0);
    }
    cu->write_sgpr(sb, 0x4000 >> 8);
    cu->write_sgpr(sb + 1, (20u << 20) | (uint32_t(rdna1) << 29));
    cu->write_sgpr(sb + 3, (9u << 28) | 4u);
    cu->write_sgpr(sb + 4, rdna1 ? 0 : 63);           // GFX10.3 encodes the 256-byte row pitch.
    cu->write_sgpr(sb + 5, rdna1 ? 256u << 8 : 0);    // LWE reports LOD below 1.0.
    cu->write_sgpr(sb + 10, rdna1 ? 1u << 26 : 0);    // Mip filtering enables the warning.
    cu->write_sgpr(sb + 12, rdna1 ? 0x5000 : 0x4000); // TFE reads the sparse page on RDNA1.
    cu->write_sgpr(sb + 14, 256);
    cu->write_sgpr(sb + 15, (3u << 28) | (20u << 12));
    f.mem->write32(0x4000, 123);
    const uint16_t result = rdna1 ? 9 : 8;
    const auto read =
        rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = uint16_t(256 + result), .vdst = 3});
    for (bool image : {false, true}) {
      const auto fetch = [&](uint8_t dst) {
        return image ? rdna1::build_mimg(
                           rdna1::kImageSampleLzMimg,
                           {.dim = 1, .dmask = 1, .lwe = uint8_t(rdna1), .vdata = dst, .ssamp = 2})
                     : rdna1::build_mubuf(
                           rdna1::kBufferLoadDword,
                           {.vdata = dst, .srsrc = 3, .tfe = uint8_t(rdna1), .soffset = 128});
      };
      for (const auto &[younger, wait, hazard] :
           std::array<std::tuple<Younger, int, bool>, 12>{{{Younger::Active, 1, false},
                                                           {Younger::Empty, 1, false},
                                                           {Younger::Suppressed, 1, false},
                                                           {Younger::Empty, -1, true},
                                                           {Younger::Empty, 0, false},
                                                           {Younger::NotIssued, 1, true},
                                                           {Younger::Store, 1, true},
                                                           {Younger::EmptyFlat, 1, false},
                                                           {Younger::EmptyFlat, -1, true},
                                                           {Younger::EmptyFlat, 0, false},
                                                           {Younger::SuppressedFlat, 1, false},
                                                           {Younger::EmptyFlatStore, 1, true}}}) {
        SCOPED_TRACE(testing::Message() << image << "/" << int(younger) << "/" << wait);
        const auto a = fetch(8);
        auto b = fetch(younger == Younger::Suppressed ? uint8_t(rdna1 ? 15 : 16) : uint8_t(4));
        if (younger == Younger::NotIssued) {
          b = {S_NOP, S_NOP};
        }
        if (younger == Younger::Store) {
          b = rdna1::build_mubuf(rdna1::kBufferStoreDword,
                                 {.vdata = 4, .srsrc = 3, .soffset = 128});
        }
        const bool flat = younger == Younger::EmptyFlat || younger == Younger::SuppressedFlat ||
                          younger == Younger::EmptyFlatStore;
        if (flat) {
          b = younger == Younger::EmptyFlatStore
                  ? rdna1::build_flat(rdna1::kFlatStoreDword, {.saddr = 125})
                  : rdna1::build_flat(
                        rdna1::kFlatLoadDword,
                        {.saddr = 125,
                         .vdst = uint8_t(younger == Younger::SuppressedFlat ? 16 : 4)});
        }
        const uint64_t pc = wave->pc + 0x100;
        wave->pc = pc;
        const auto wait_vs = rdna1::build_sopk(rdna1::kSWaitcntVscnt, {.sdst = 125})[0];
        const uint32_t code[] = {a[0],
                                 a[1],
                                 b[0],
                                 b[1],
                                 wait < 0 ? S_NOP : legacy_wait_word(arch, wait, 63),
                                 read[0],
                                 0xbf8c0000u,
                                 wait_vs,
                                 S_ENDPGM};
        f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), pc);
        const auto advance = [&](unsigned word) {
          for (unsigned tick = 0; tick < 32 && wave->pc < pc + 4 * word; ++tick) {
            ASSERT_TRUE(cu->step());
          }
          ASSERT_EQ(wave->pc, pc + 4 * word);
        };
        wave->set_exec(1);
        ASSERT_NO_FATAL_FAILURE(advance(2));
        EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base + result, 0),
                  rdna1 ? (image ? 2u : 1u) : 123u);
        wave->set_exec(younger == Younger::Active || younger == Younger::Suppressed ||
                               younger == Younger::SuppressedFlat
                           ? 1
                           : 0);
        ASSERT_NO_FATAL_FAILURE(advance(4));
        const auto &events = race_state.getWaveMemoryEvents();
        const bool issues_fetch = younger != Younger::NotIssued && younger != Younger::Store &&
                                  younger != Younger::EmptyFlatStore;
        EXPECT_TRUE(events.empty());
        EXPECT_EQ(wave->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Load),
                  issues_fetch ? 2u : 1u);
        EXPECT_EQ(wave->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Ds),
                  unsigned(flat));
        wave->set_exec(1);
        ASSERT_NO_FATAL_FAILURE(advance(5));
        const uint64_t warnings = cu->memory_wait_diagnostic_count();
        const size_t output = sink.str().size();
        ASSERT_NO_FATAL_FAILURE(advance(6));
        EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, hazard);
        EXPECT_EQ(sink.str().find("RACE ", output) != std::string::npos, hazard);
        ASSERT_NO_FATAL_FAILURE(advance(8));
      }
    }

    // Compare overlapping writebacks using the same issued buffer and sampler instructions.
    const auto check_waw = [&](std::array<uint32_t, 2> older, std::array<uint32_t, 2> younger,
                               uint64_t younger_exec, bool waited, bool hazard) {
      SCOPED_TRACE(testing::Message()
                   << std::hex << older[0] << '/' << older[1] << " -> " << younger[0] << '/'
                   << younger[1] << " exec=" << younger_exec << " waited=" << waited);
      const uint64_t pc = wave->pc + 0x100;
      wave->pc = pc;
      const uint32_t vm0 = legacy_wait_word(arch, 0, 63);
      const uint32_t code[] = {older[0], older[1], waited ? vm0 : S_NOP, younger[0], younger[1],
                               vm0,      S_ENDPGM};
      f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), pc);
      const auto advance = [&](unsigned word) {
        for (unsigned tick = 0; tick < 32 && wave->pc < pc + 4 * word; ++tick) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wave->pc, pc + 4 * word);
      };
      wave->set_exec(1);
      ASSERT_NO_FATAL_FAILURE(advance(3));
      wave->set_exec(younger_exec);
      const auto before = sink.str().size();
      ASSERT_NO_FATAL_FAILURE(advance(5));
      EXPECT_EQ(sink.str().find("access=write", before) != std::string::npos, hazard)
          << sink.str().substr(before);
      ASSERT_NO_FATAL_FAILURE(advance(6));
    };
    const auto fetch = [&](bool sample, uint8_t dst) {
      return sample ? rdna1::build_mimg(
                          rdna1::kImageSampleLz,
                          {.dim = 1, .dmask = 1, .lwe = uint8_t(rdna1), .vdata = dst, .ssamp = 2})
                    : rdna1::build_mubuf(
                          rdna1::kBufferLoadDword,
                          {.vdata = dst, .srsrc = 3, .tfe = uint8_t(rdna1), .soffset = 128});
    };
    for (bool first_sample : {false, true}) {
      const auto first = fetch(first_sample, 8);
      for (bool second_sample : {false, true}) {
        // The younger payload aliases the older RDNA1 status, or the older RDNA2 payload.
        const auto second = fetch(second_sample, result);
        ASSERT_NO_FATAL_FAILURE(check_waw(first, second, 1, false, first_sample != second_sample));
        if (first_sample != second_sample) {
          ASSERT_NO_FATAL_FAILURE(check_waw(first, second, 1, true, false));
          ASSERT_NO_FATAL_FAILURE(check_waw(first, second, 2, false, false));
          ASSERT_NO_FATAL_FAILURE(check_waw(first, fetch(second_sample, 12), 1, false, false));
        }
      }
    }
    cu->write_sgpr(sb + 12, 0x4000); // The D16 controls read the resident page.
    if (rdna1) {
      // The resident buffer keeps its trailing status word, so the younger sample can write it.
      ASSERT_NO_FATAL_FAILURE(check_waw(fetch(false, 8), fetch(true, result), 1, false, false));
    }
    const auto half_sample = rdna1::build_mimg(
        rdna1::kImageSampleLz, {.dim = 1, .dmask = 1, .vdata = 8, .ssamp = 2, .d16 = 1});
    for (bool high : {false, true}) {
      const auto half_buffer =
          rdna1::build_mubuf(high ? rdna1::kBufferLoadShortD16Hi : rdna1::kBufferLoadShortD16,
                             {.vdata = 8, .srsrc = 3, .soffset = 128});
      ASSERT_NO_FATAL_FAILURE(check_waw(half_sample, half_buffer, 1, false, !high));
      ASSERT_NO_FATAL_FAILURE(check_waw(half_buffer, half_sample, 1, false, !high));
    }
    wave->set_address_space({});
    cu->set_gpu_vm(nullptr);
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, Gfx10IssuedEmptyDsOperationCountsInItsOwnLgkmOrder) {
  enum class Lanes { Active, Empty, Suppressed };
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const bool rdna1 = arch == rocjitsu::IsaFamily::Rdna1;
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(1, rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
    PluginSinkConfig sinks;
    auto &sink = sinks.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    auto plugin = std::make_unique<RaceDetectorPlugin>();
    auto *race = plugin.get();
    ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();
    auto *cu = f.cu();
    auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
    ASSERT_NE(wave, nullptr);
    wave->set_lds_size(256);
    std::array<Wavefront *, 1> waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
    auto &state =
        *static_cast<RaceWavefrontState *>(wave->plugin_state(race->slot_index()))->race_state;
    cu->write_vgpr(wave->vgpr_alloc().base + 4, 0, 4);
    cu->write_vgpr(wave->vgpr_alloc().base + 5, 0, 4);
    wave->lds().write32(wave->lds_base() + 4, 9);
    for (bool first_gds : {false, true}) {
      enum class Second { Lds, Gds, FlatLoad, FlatStore };
      for (auto second_op : {Second::Lds, Second::Gds, Second::FlatLoad, Second::FlatStore}) {
        const bool second_gds = second_op == Second::Gds;
        const bool flat = second_op == Second::FlatLoad || second_op == Second::FlatStore;
        for (const auto &[lanes, lgkm] :
             std::array<std::pair<Lanes, int>, 5>{{{Lanes::Active, 1},
                                                   {Lanes::Empty, 1},
                                                   {Lanes::Suppressed, 1},
                                                   {Lanes::Empty, -1},
                                                   {Lanes::Empty, 0}}}) {
          if (flat && (lanes == Lanes::Active ||
                       (lanes == Lanes::Suppressed && second_op == Second::FlatStore))) {
            continue;
          }
          SCOPED_TRACE(testing::Message() << int(arch) << "/" << first_gds << "/" << int(second_op)
                                          << "/" << int(lanes) << "/" << lgkm);
          cu->gws_device().access_gds(arch, 0, [](Lds &gds) { gds.write32(4, 9); });
          const auto first = rdna2::build_ds(first_gds ? rdna2::kDsOrderedCount : rdna2::kDsReadB32,
                                             {.offset0 = uint8_t(first_gds ? 4 : 0),
                                              .gds = uint8_t(first_gds),
                                              .addr = 4,
                                              .vdst = 2});
          auto second = rdna2::build_ds(rdna2::kDsReadB32,
                                        {.gds = uint8_t(second_gds),
                                         .addr = 5,
                                         .vdst = uint8_t(lanes == Lanes::Suppressed ? 16 : 8)});
          if (flat) {
            second = second_op == Second::FlatLoad
                         ? rdna2::build_flat(
                               rdna2::kFlatLoadDwordFlat,
                               {.saddr = 125, .vdst = uint8_t(lanes == Lanes::Suppressed ? 16 : 8)})
                         : rdna2::build_flat(rdna2::kFlatStoreDwordFlat, {.saddr = 125});
          }
          const auto read = rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 258, .vdst = 3})[0];
          const uint32_t exp0 = legacy_wait_word(arch, 63, 63) & ~(7u << 4);
          const uint32_t code[] = {
              first[0],  first[1],    exp0,
              second[0], second[1],   lgkm < 0 ? S_NOP : legacy_wait_word(arch, 63, lgkm),
              read,      0xbf8c0000u, rdna1::build_sopk(rdna1::kSWaitcntVscnt, {.sdst = 125})[0],
              S_ENDPGM};
          const auto pc = wave->pc + 0x100;
          wave->pc = pc;
          f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), pc);
          const auto advance = [&](unsigned word) {
            for (unsigned tick = 0; tick < 32 && wave->pc < pc + 4 * word; ++tick) {
              ASSERT_TRUE(cu->step());
            }
            ASSERT_EQ(wave->pc, pc + 4 * word);
          };
          wave->set_exec(1);
          wave->set_m0(first_gds ? 0 : 256);
          ASSERT_NO_FATAL_FAILURE(advance(3));
          EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base + 2, 0), 9u);
          wave->set_exec(lanes == Lanes::Empty ? 0 : 1);
          wave->set_m0(256);
          ASSERT_NO_FATAL_FAILURE(advance(5));
          const auto &events = state.getWaveMemoryEvents();
          const bool active = lanes == Lanes::Active;
          EXPECT_EQ(events.size(), unsigned(!first_gds) + unsigned(active && !second_gds));
          if (!first_gds) {
            EXPECT_EQ(state.getDetector()->events().pendingCounterIncrement(
                          events.front(), WaitCounterType::LGKMCNT),
                      !active && !second_gds ? 2 : 1);
          }
          const auto &scoreboard = wave->ensure_memory_wait_scoreboard();
          EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Ds), 2u);
          EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Exp), unsigned(second_gds));
          wave->set_exec(1);
          ASSERT_NO_FATAL_FAILURE(advance(6));
          const auto warnings = cu->memory_wait_diagnostic_count();
          const auto before = sink.str().size();
          ASSERT_NO_FATAL_FAILURE(advance(7));
          const bool hazard = lgkm < 0 || (lgkm == 1 && first_gds != second_gds);
          EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, hazard);
          EXPECT_EQ(sink.str().find("RACE ", before) != std::string::npos, hazard);
          ASSERT_NO_FATAL_FAILURE(advance(9));
        }
      }
    }
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, OrderedCountTracksRestoredExecAndIndependentGdsCounterEvents) {
  for (const auto arch : {"rdna1", "rdna2"}) {
    SCOPED_TRACE(arch);
    PluginFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, arch, 64, 106, 32));
    PluginSinkConfig sinks;
    sinks.emplace<StringSink>();
    fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    auto observer = std::make_unique<MemoryObservationPlugin>();
    auto *observed = observer.get();
    ASSERT_TRUE(fixture.plugin_group_->add(std::move(observer)));
    auto race_plugin = std::make_unique<RaceDetectorPlugin>();
    ASSERT_TRUE(fixture.plugin_group_->add(std::move(race_plugin)));
    fixture.soc->set_plugin_group(fixture.plugin_group_);
    fixture.plugin_group_->onInit();
    auto *cu = fixture.cu();
    auto *wave = cu->dispatch_wf(0, 0x100, 106, 16, 64);
    ASSERT_NE(wave, nullptr);
    wave->set_m0(0);
    std::array<Wavefront *, 1> waves{wave};
    fixture.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
    auto decoder = Decoder::create(wave->cu().arch());
    for (const auto &[incoming, dst] :
         std::array<std::pair<uint64_t, uint8_t>, 3>{{{6, 2}, {0, 2}, {2, 16}}}) {
      SCOPED_TRACE(testing::Message() << incoming << "/" << unsigned(dst));
      const bool allocated = dst < wave->num_vgprs();
      wave->pc += 0x20; // Race reports are deduplicated by instruction PC.
      wave->set_exec(incoming);
      const auto count =
          rdna2::build_ds(rdna2::kDsOrderedCount, {.gds = 1, .addr = 1, .vdst = dst});
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, count.data()));
      ASSERT_TRUE(inst);
      fixture.plugin_group_->onAmdgpuBeforeExecuteInstruction(wave->pc, *inst, *wave);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wave).succeeded());
      ASSERT_EQ(test::ComputeUnitTestAccess::route_memory_inst(*cu, std::move(inst), *wave),
                VmAccessOutcome::Complete);
      ASSERT_FALSE(observed->accesses.empty());
      const auto &access = observed->accesses.back();
      EXPECT_EQ(access.decoded_space, DecodedMemorySpace::GDS);
      EXPECT_EQ(access.architectural_exec_lane_mask, incoming);
      EXPECT_EQ(access.active_lane_mask, allocated ? incoming : 0);
      EXPECT_EQ(access.valid_lane_mask, allocated ? incoming : 0);
      EXPECT_EQ(access.request_lane_mask, allocated && incoming ? 2u : 0u);
      EXPECT_EQ(access.ordered_count_result_lane_mask,
                std::optional<uint64_t>(allocated ? ~uint64_t{0} : 0));
      ASSERT_EQ(access.issued_counters.size(), 2u);
    }
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, OrderedCountProtectsOnlyItsContributingVgprLaneUntilExpcnt) {
  for (std::string_view arch : {"rdna1", "rdna2"}) {
    SCOPED_TRACE(arch);
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 106, 32));
    PluginSinkConfig sinks;
    auto &sink = sinks.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();
    auto *cu = f.cu();
    auto *wave = cu->dispatch_wf(0, 0, 106, 16, 32);
    ASSERT_NE(wave, nullptr);
    wave->set_m0(0);
    wave->set_lds_size(256);
    std::array<Wavefront *, 1> waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);

    const auto overwrite = [&](std::array<uint32_t, 2> producer, uint32_t issued_exec,
                               unsigned lane, uint8_t reg, uint32_t wait, bool expect_race) {
      SCOPED_TRACE(testing::Message()
                   << issued_exec << "/" << lane << "/v" << int(reg) << "/" << std::hex << wait);
      // Each producer has a different PC because the plugin deduplicates reports.
      const uint64_t pc = wave->pc + 0x100;
      wave->pc = pc;
      const auto mov = rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 129, .vdst = reg})[0];
      const uint32_t code[] = {producer[0], producer[1], wait, mov, 0xbf8c0000u, S_ENDPGM};
      f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), pc);
      const auto advance = [&](unsigned word) {
        for (unsigned tick = 0; tick < 32 && wave->pc < pc + 4 * word; ++tick) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wave->pc, pc + 4 * word);
      };
      wave->set_exec(issued_exec);
      ASSERT_NO_FATAL_FAILURE(advance(3));
      wave->set_exec(uint32_t{1} << lane);
      const size_t before = sink.str().size();
      const auto diagnostics = cu->memory_wait_diagnostic_count();
      ASSERT_NO_FATAL_FAILURE(advance(4));
      EXPECT_EQ(cu->memory_wait_diagnostic_count() != diagnostics, expect_race);
      const auto report = sink.str().substr(before);
      EXPECT_EQ(report.find("RACE ") != std::string::npos, expect_race) << report;
      if (expect_race) {
        EXPECT_NE(report.find("type=VGPR access=write reg=" + std::to_string(reg)),
                  std::string::npos)
            << report;
      }
      EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base + reg, lane), 1u);
      ASSERT_NO_FATAL_FAILURE(advance(5));
    };
    const uint32_t lgkm0 = legacy_wait_word(cu->arch(), 63, 0);
    const uint32_t exp0 = legacy_wait_word(cu->arch(), 63, 63) & ~(7u << 4);
    const auto count = rdna2::build_ds(rdna2::kDsOrderedCount, {.gds = 1, .addr = 1, .vdst = 2});
    ASSERT_NO_FATAL_FAILURE(overwrite(count, 6, 1, 1, S_NOP, true));
    ASSERT_NO_FATAL_FAILURE(overwrite(count, 6, 2, 1, S_NOP, false));
    ASSERT_NO_FATAL_FAILURE(overwrite(count, 6, 0, 1, S_NOP, false));
    ASSERT_NO_FATAL_FAILURE(overwrite(count, 6, 1, 4, S_NOP, false));
    ASSERT_NO_FATAL_FAILURE(overwrite(count, 0, 1, 1, S_NOP, false));
    ASSERT_NO_FATAL_FAILURE(overwrite(count, 6, 1, 1, lgkm0, true));
    ASSERT_NO_FATAL_FAILURE(overwrite(count, 6, 1, 1, exp0, false));
    const auto suppressed =
        rdna2::build_ds(rdna2::kDsOrderedCount, {.gds = 1, .addr = 1, .vdst = 16});
    ASSERT_NO_FATAL_FAILURE(overwrite(suppressed, 6, 1, 1, S_NOP, false));
    // The LDS store snapshots its input at issue.
    wave->set_m0(256);
    const auto vb = wave->vgpr_alloc().base;
    cu->write_vgpr(vb + 4, 1, 4);
    cu->write_vgpr(vb + 4, 2, 8);
    cu->write_vgpr(vb + 1, 1, 23);
    const auto store = rdna2::build_ds(rdna2::kDsWriteB32, {.addr = 4, .data0 = 1});
    ASSERT_NO_FATAL_FAILURE(overwrite(store, 6, 1, 1, S_NOP, false));
    EXPECT_EQ(wave->lds().read32(wave->lds_base() + 4), 23u);
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, Gfx10OrderedCountAndGdsLoadsHonorWritebackOrder) {
  enum class Operation { OrderedCount, LdsLoad, GdsLoad };
  const auto ds = [](Operation op, uint8_t src) {
    return rdna2::build_ds(op == Operation::OrderedCount ? rdna2::kDsOrderedCount
                                                         : rdna2::kDsReadB32,
                           {.gds = uint8_t(op != Operation::LdsLoad), .addr = src, .vdst = 2});
  };
  for (std::string_view arch : {"rdna1", "rdna2"}) {
    for (auto [first, second] : {std::pair{Operation::OrderedCount, Operation::OrderedCount},
                                 std::pair{Operation::OrderedCount, Operation::LdsLoad},
                                 std::pair{Operation::LdsLoad, Operation::OrderedCount},
                                 std::pair{Operation::OrderedCount, Operation::GdsLoad},
                                 std::pair{Operation::GdsLoad, Operation::OrderedCount}}) {
      // The ordinary GDS load executor is implemented on RDNA1.
      if (arch == "rdna2" && (first == Operation::GdsLoad || second == Operation::GdsLoad)) {
        continue;
      }
      SCOPED_TRACE(testing::Message() << arch << "/" << int(first) << "/" << int(second));
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      constexpr uint64_t pc = 0x100;
      auto *cu = f.cu();
      auto *wf = cu->dispatch_wf(0, pc, 106, 16, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_lds_size(256);
      std::array<Wavefront *, 1> waves{wf};
      f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
      const auto vb = wf->vgpr_alloc().base;
      cu->write_vgpr(vb + 4, 0, 4);
      cu->write_vgpr(vb + 5, 1, 4);
      const auto a = ds(first, 4);
      const auto b = ds(second, 5);
      const auto read = rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 258, .vdst = 3})[0];
      const uint32_t exp0 = legacy_wait_word(cu->arch(), 63, 63) & ~(7u << 4);
      const uint32_t lgkm0 = legacy_wait_word(cu->arch(), 63, 0);
      const uint32_t program[] = {a[0], a[1], exp0, b[0], b[1], exp0, read, lgkm0, read, S_ENDPGM};
      f.mem->load_image(reinterpret_cast<const uint8_t *>(program), sizeof(program), pc);
      const auto run_to = [&](unsigned next_word) {
        for (unsigned tick = 0; tick < 32 && wf->pc < pc + 4 * next_word; ++tick) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wf->pc, pc + 4 * next_word);
      };
      wf->set_m0(first == Operation::OrderedCount ? 0 : 8);
      wf->set_exec(1);
      ASSERT_NO_FATAL_FAILURE(run_to(3)); // Release the outgoing data before changing EXEC.
      ASSERT_EQ(cu->memory_wait_diagnostic_count(), 0u);
      ASSERT_EQ(sink.str().find("RACE "), std::string::npos);
      wf->set_m0(second == Operation::OrderedCount ? 0 : 8);
      wf->set_exec(2);
      ASSERT_NO_FATAL_FAILURE(run_to(6));
      const bool cross_type = first == Operation::LdsLoad || second == Operation::LdsLoad;
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(cross_type));
      EXPECT_EQ(sink.str().find("access=write") != std::string::npos, cross_type) << sink.str();
      if (first == Operation::OrderedCount && second == Operation::OrderedCount) {
        EXPECT_EQ(cu->read_vgpr_storage(vb + 2, 0), 4u);
        EXPECT_EQ(cu->read_vgpr_storage(vb + 2, 31), 4u);
      }
      // EXPCNT released the inputs. The result is still pending until LGKMCNT.
      ASSERT_NO_FATAL_FAILURE(run_to(7));
      if (!cross_type) {
        EXPECT_GT(cu->memory_wait_diagnostic_count(), 0u);
        EXPECT_NE(sink.str().find("access=read"), std::string::npos) << sink.str();
      }
      const auto reports = cu->memory_wait_diagnostic_count();
      const size_t output = sink.str().size();
      ASSERT_NO_FATAL_FAILURE(run_to(9));
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), reports);
      EXPECT_EQ(sink.str().find("RACE ", output), std::string::npos);
      wf->halt();
    }
  }
}

TEST(RaceDetectorPluginTest, NamedVmcntWaitRetiresMonolithicAndSplitLoadEvents) {
  auto run = [](WaitCounterType event_counter, std::optional<uint32_t> addend) {
    PluginFixture f;
    f.initialize(/*num_wf_slots=*/1, /*arch=*/addend ? "rdna2" : "rdna3", /*wavefront_size=*/32,
                 /*sgprs_per_wf=*/128);
    if (testing::Test::HasFatalFailure()) {
      return false;
    }
    PluginSinkConfig sink_config;
    sink_config.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sink_config));
    auto plugin = std::make_unique<RaceDetectorPlugin>();
    auto *reporter = plugin.get();
    EXPECT_TRUE(f.plugin_group_->add(std::move(plugin)));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();

    auto *cu = f.cu();
    auto *wf = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0, /*sgprs=*/128, /*vgprs=*/256, 32);
    EXPECT_NE(wf, nullptr);
    if (!wf) {
      return false;
    }
    wf->set_exec(1u);
    std::array<amdgpu::Wavefront *, 1> waves{wf};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(
        /*dispatch_id=*/1, /*wg_id=*/0, /*physical_vgpr_count=*/256,
        /*physical_sgpr_count=*/128, waves);

    auto &state =
        *static_cast<RaceWavefrontState *>(wf->plugin_state(reporter->slot_index()))->race_state;
    const std::array ranges{LdsByteRange{0, 4}};
    state.registerLdsRangeEvent(testInstruction(wf->pc), MemoryEventType::GLOBAL_TO_LDS, ranges,
                                CounterObligations(event_counter, MemoryOrderClass::VMEM),
                                MemoryOrderClass::VMEM);

    if (addend) {
      cu->write_sgpr(wf->sgpr_alloc().base + 2, *addend);
      execute_wait(*f.plugin_group_, *wf, 0xbc020001u); // s_waitcnt_vmcnt s2, 1.
    } else {
      execute_wait(*f.plugin_group_, *wf, 0xbcfc0000u); // s_waitcnt_vmcnt null, 0.
    }
    return state.getWaveMemoryEvents().empty();
  };

  for (const auto counter : {WaitCounterType::VMCNT, WaitCounterType::LOADCNT}) {
    EXPECT_TRUE(run(counter, std::nullopt));
    EXPECT_TRUE(run(counter, 63));
    EXPECT_FALSE(run(counter, 0));
  }
}

TEST(RaceDetectorPluginTest, FlatLoadWaitMakesOnlyTheCorrespondingLanesReady) {
  enum class Wait { None, Result, Both };
  for (const bool is_rdna4 : {false, true}) {
    for (const uint64_t shared_lanes : {0u, 1u, 2u, 3u}) {
      for (const bool wait_lds : {false, true}) {
        const uint64_t consumer_lanes = wait_lds ? shared_lanes : 3 & ~shared_lanes;
        if (!consumer_lanes) {
          continue;
        }
        for (const auto waited : {Wait::None, Wait::Result, Wait::Both}) {
          SCOPED_TRACE(is_rdna4 ? "rdna4" : "cdna4");
          SCOPED_TRACE(shared_lanes);
          SCOPED_TRACE(consumer_lanes);
          SCOPED_TRACE(static_cast<unsigned>(waited));
          const uint32_t wave_size = is_rdna4 ? 32 : 64;
          const uint32_t sgprs = is_rdna4 ? 128 : 104;
          PluginFixture f;
          ASSERT_NO_FATAL_FAILURE(f.initialize(1, is_rdna4 ? "rdna4" : "cdna4", wave_size, sgprs));
          PluginSinkConfig sink_config;
          auto &sink = sink_config.emplace<StringSink>();
          f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sink_config));
          ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
          f.soc->set_plugin_group(f.plugin_group_);
          f.plugin_group_->onInit();
          auto *cu = f.cu();
          constexpr uint64_t shared_base = uint64_t{1} << 48;
          cu->set_apertures(shared_base, shared_base + UINT32_MAX, 0, 0);
          auto *wf = cu->dispatch_wf(0, 0x100, sgprs, 256, wave_size);
          ASSERT_NE(wf, nullptr);
          wf->set_exec(3);
          std::array<amdgpu::Wavefront *, 1> waves{wf};
          f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 256, sgprs, waves);

          auto decoder = Decoder::create(cu->arch());
          std::unique_ptr<Instruction> load;
          if (is_rdna4) {
            const auto words = rdna4::build_vflat(
                rdna4::kFlatLoadB32Vflat, {.saddr = amdgpu::kModernNullSelector, .vdst = 8});
            load.reset(decode_valid(*decoder, words.data()));
          } else {
            const auto words =
                cdna4::build_flat(cdna4::kFlatLoadDwordFlat, {.saddr = 0x7F, .vdst = 8});
            load.reset(decode_valid(*decoder, words.data()));
          }
          ASSERT_NE(load, nullptr);

          // Model routing after aperture resolution. Only uniform shared
          // requests use LOCAL; all shared addresses are rewritten into LDS.
          wf->set_lds_base(0x200);
          const bool local_route = shared_lanes == 3;
          auto data = std::make_unique<VectorMemState>(local_route ? LOCAL_MEM : GLOBAL_MEM);
          data->is_load = true;
          data->exec_mask = data->lane_mask = 3;
          data->wf_size = wave_size;
          data->elem_size = 4;
          data->num_elems = 1;
          data->dst_reg_base = wf->vgpr_alloc().base + 8;
          data->flat_local_lane_mask = local_route ? 0 : shared_lanes;
          std::array<uint64_t, 64> original_addresses{};
          for (uint32_t lane = 0; lane < 2; ++lane) {
            original_addresses[lane] =
                (shared_lanes & (uint64_t{1} << lane) ? shared_base + 0x40 : 0x1000) + lane * 4;
            data->per_lane_addr[lane] =
                (shared_lanes & (uint64_t{1} << lane) ? wf->lds_base() + 0x40 : 0x1000) + lane * 4;
          }
          for (unsigned lane = 0; lane < 2; ++lane) {
            cu->write_vgpr(wf->vgpr_alloc().base, lane, original_addresses[lane]);
            cu->write_vgpr(wf->vgpr_alloc().base + 1, lane, original_addresses[lane] >> 32);
          }
          cu->track_memory_wait(*load, *wf);
          load->set_data(std::move(data));
          RoutedMemoryIssue access;
          access.route = local_route ? MemoryRoute::LOCAL : MemoryRoute::GLOBAL;
          access.decoded_space = DecodedMemorySpace::FLAT;
          access.request_lane_mask = 3;
          access.flat_local_lane_mask = shared_lanes;
          access.normalized_to_local = local_route;
          f.plugin_group_->onAmdgpuBeforeExecuteInstruction(wf->pc, *load, *wf);
          f.plugin_group_->onAmdgpuRoutedMemoryIssue(access, *load, *wf);
          auto &core = wf->ensure_memory_wait_scoreboard();
          core.bind(0x200, wf, &ComputeUnitCore::report_memory_wait);

          const auto wait_zero = [&](bool lds) {
            const uint32_t word =
                is_rdna4 ? (lds ? 0xbfc60000u : 0xbfc00000u) : (lds ? 0xbf8cc07fu : 0xbf8c0f70u);
            execute_wait(*f.plugin_group_, *wf, word);
            core.wait(lds ? WaitCounterKind::Ds : WaitCounterKind::Load, 0);
          };
          if (waited != Wait::None) {
            wait_zero(wait_lds);
          }
          if (waited == Wait::Both) {
            wait_zero(!wait_lds);
          }
          const auto warnings = cu->memory_wait_diagnostic_count();
          core.access({RegClass::VGPR, 8, 1}, consumer_lanes, 0xF, false);
          // The plugin reports an instruction's register hazards after it executes.
          f.plugin_group_->onAmdgpuAfterExecuteInstruction(0x200, *load, *wf);

          const bool missing_wait = waited == Wait::None;
          EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, missing_wait);
          EXPECT_EQ(sink.str().find("RACE ") != std::string::npos, missing_wait);
          if (missing_wait) {
            EXPECT_NE(sink.str().find("  Conflict: pending register result at PC 0x100, wave 0.\n"),
                      std::string::npos)
                << sink.str();
          }
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, ParameterLoadReadsThreeCoefficientsAndWritesFourLanes) {
  constexpr std::array coefficient_addresses{128, 144, 160};
  for (const auto arch : {"rdna3", "rdna3_5"}) {
    for (const int store_address : {0, 128, 132, 144, 160}) {
      SCOPED_TRACE(testing::Message() << arch << " store=" << store_address);
      PluginFixture fixture;
      ASSERT_NO_FATAL_FAILURE(fixture.initialize(2, arch));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      auto plugin = std::make_unique<RaceDetectorPlugin>();
      auto *detector = plugin.get();
      fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      ASSERT_TRUE(fixture.plugin_group_->add(std::move(plugin)));
      fixture.soc->set_plugin_group(fixture.plugin_group_);
      fixture.plugin_group_->onInit();
      auto *cu = fixture.cu();
      std::array waves{cu->dispatch_wf(0, 0x1000, 32, 32), cu->dispatch_wf(0, 0x2000, 32, 32)};
      for (auto *wave : waves) {
        ASSERT_NE(wave, nullptr);
        wave->set_lds_base(0);
        wave->set_lds_size(256);
        wave->set_exec(1);
      }
      fixture.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 256, 64, waves);
      const auto decoder = Decoder::create(cu->arch());
      const auto issue = [&](auto words, amdgpu::Wavefront &wave) {
        auto decoded = decoder->decode_window(words);
        ASSERT_TRUE(decoded.succeeded());
        auto instruction = std::move(decoded).value();
        fixture.plugin_group_->onAmdgpuBeforeExecuteInstruction(wave.pc, *instruction, wave);
        ASSERT_TRUE(cu->execute_instruction(instruction.get(), wave).succeeded());
        test::ComputeUnitTestAccess::route_memory_inst(*cu, std::move(instruction), wave);
      };
      cu->write_vgpr(waves[0]->vgpr_alloc().base, 0, store_address);
      ASSERT_NO_FATAL_FAILURE(
          issue(rdna3::build_ds(rdna3::kDsStoreB32Ds, {.addr = 0, .data0 = 1}), *waves[0]));
      waves[1]->set_m0(128);
      ASSERT_NO_FATAL_FAILURE(
          issue(rdna3::build_ldsdir(rdna3::kLdsParamLoadLdsdir, {.vdst = 6}), *waves[1]));
      EXPECT_EQ(sink.str().find("Race on LDS byte ") != std::string::npos,
                std::ranges::binary_search(coefficient_addresses, store_address))
          << sink.str();
      auto *state =
          static_cast<RaceWavefrontState *>(waves[1]->plugin_state(detector->slot_index()));
      ASSERT_NE(state, nullptr);
      const auto &events = state->race_state->getDetector()->events();
      const EventId load{1};
      ASSERT_TRUE(events.contains(load));
      const auto &reads = events.ldsIntervals(load);
      EXPECT_TRUE(
          std::ranges::equal(reads, coefficient_addresses, [](const auto &range, int address) {
            return range.start == address && range.end == address + 4;
          }));
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx11WritebacksRespectImageAndLdsClasses) {
  enum Op { Flat, Image, Bvh, Sample, SampleL, SampleLz, SampleD, Direct, Ds, Resinfo, Param, Lod };
  // Both GFX11 profiles encode these operations and their field layouts identically.
  const auto encode = [](Op op, uint8_t dst) -> std::vector<uint32_t> {
    if (op == Direct || op == Param) {
      const auto words = rdna3::build_ldsdir(op == Direct ? rdna3::kLdsDirectLoadLdsdir
                                                          : rdna3::kLdsParamLoadLdsdir,
                                             {.vdst = dst, .wait_vdst = 15});
      return {words.begin(), words.end()};
    }
    if (op == Ds) {
      const auto words = rdna3::build_ds(rdna3::kDsLoadB32Ds, {.vdst = dst});
      return {words.begin(), words.end()};
    }
    if (op == Flat) {
      const auto words = rdna3::build_flat(rdna3::kFlatLoadB32Flat, {.saddr = 124, .vdst = dst});
      return {words.begin(), words.end()};
    }
    const auto opcode = op == Image      ? rdna3::kImageLoadMimg
                        : op == Sample   ? rdna3::kImageSampleMimg
                        : op == SampleL  ? rdna3::kImageSampleLMimg
                        : op == SampleLz ? rdna3::kImageSampleLzMimg
                        : op == SampleD  ? rdna3::kImageSampleDMimg
                        : op == Bvh      ? rdna3::kImageBvhIntersectRayMimg
                        : op == Lod      ? rdna3::kImageGetLodMimg
                                         : rdna3::kImageGetResinfoMimg;
    const auto words = rdna3::build_mimg(
        opcode, {.dim = uint8_t(op != Bvh),
                 .unorm = 1,
                 .dmask = uint8_t(op == Bvh ? 15 : 1),
                 .r128 = uint8_t(op == Bvh),
                 .vaddr = 16,
                 .vdata = dst,
                 .srsrc = uint8_t(op == Bvh ? 3 : 0),
                 .ssamp = uint8_t(op == Lod || (op >= Sample && op <= SampleD) ? 2 : 0)});
    return {words.begin(), words.end()};
  };
  const auto pipeline = [](Op op, unsigned lane, unsigned shared_lanes) {
    switch (op) {
    case Flat:
      return (shared_lanes >> lane) & 1 ? Ds : Image;
    case Lod:
    case SampleL:
    case SampleLz:
    case SampleD:
      return Sample;
    case Param:
      return Direct;
    case Resinfo:
      return Image;
    default:
      return op;
    }
  };
  constexpr Op ops[]{
      // FLAT writeback follows the address space selected by each lane.
      Flat,
      Direct,
      Ds,
      Image,
      Bvh,
      Sample,
      SampleL,
      SampleLz,
      SampleD,
      // Inline LOD queries use sample writeback order.
      Lod,
      Resinfo,
      Param,
  };
  constexpr uint64_t shared = uint64_t{2} << 32, global = uint64_t{8} << 32;
  for (const auto arch : {"rdna3", "rdna3.5"}) {
    for (const auto a : ops) {
      for (const auto b : ops) {
        for (const unsigned shared_lanes : {0u, 5u, 15u}) {
          if (shared_lanes && a != Flat && b != Flat) {
            continue;
          }
          enum Wait { None, Full, Partial };
          for (auto wait : {None, Full, Partial}) {
            const auto has_vmcnt_result = [](Op op) {
              return op == Image || op == Bvh || (op >= Sample && op <= SampleD) || op == Resinfo ||
                     op == Lod;
            };
            if (wait == Partial && (!has_vmcnt_result(a) || !has_vmcnt_result(b))) {
              continue;
            }
            SCOPED_TRACE(testing::Message() << arch << " ops=" << a << ',' << b
                                            << " shared=" << shared_lanes << " wait=" << wait);
            PluginFixture f;
            ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 128, 32));
            PluginSinkConfig sinks;
            auto &sink = sinks.emplace<StringSink>();
            f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
            ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
            auto observer = std::make_unique<MemoryObservationPlugin>();
            const auto *observed = observer.get();
            ASSERT_TRUE(f.plugin_group_->add(std::move(observer)));
            f.soc->set_plugin_group(f.plugin_group_);
            f.plugin_group_->onInit();
            auto *cu = f.cu();
            constexpr uint64_t pc = 0x8000;
            cu->set_apertures(shared, shared + UINT32_MAX, 0, 0);
            auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
            ASSERT_NE(wf, nullptr);
            // Model a MEM_ORDERED launch. The partial wait orders VMcnt,
            // while overlapping VGPR writes still depend on the return class.
            wf->set_ib_sts2_gfx11((cu->arch() == IsaFamily::Rdna3 ? 2u : 1u) << 8);
            wf->set_lds_size(1024);
            wf->set_exec(15);
            wf->set_m0(0);
            std::array<Wavefront *, 1> waves{wf};
            f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 128, waves);
            const auto sb = wf->sgpr_alloc().base;
            cu->write_sgpr(sb, 0x4000 >> 8);
            cu->write_sgpr(sb + 1, 20u << 20);
            cu->write_sgpr(sb + 3, (9u << 28) | 4); // 1x1 R32_UINT image, select X.
            cu->write_sgpr(sb + 4, 63);
            cu->write_sgpr(sb + 12, 0x6000 >> 8);
            cu->write_sgpr(sb + 15,
                           kGfx11BvhResourceType << 28); // One triangle node in the BVH resource.
            f.mem->write32(0x4000, 0x1234);
            for (unsigned lane = 0; lane < 4; ++lane) {
              wf->debug_write_vgpr(1, lane, (shared_lanes & (1u << lane) ? shared : global) >> 32);
            }
            wf->lds().write32(0, 0xabcd);
            f.mem->write32(global, 0x4321);
            auto words = encode(a, 8);
            if (wait == Partial) {
              // A second VMEM read establishes the older result under vmcnt(1).
              auto younger = encode(b, 12);
              words.insert(words.end(), younger.begin(), younger.end());
              words.push_back(0xbf890407u); // s_waitcnt vmcnt(1) lgkmcnt(0)
              words.push_back(rdna3::build_vop1(rdna3::kVMovB32Vop1, {.src0 = 264, .vdst = 6})[0]);
            } else {
              words.push_back(wait == Full ? rdna3::build_sopp(rdna3::kSWaitcntSopp)[0]
                                           : rdna3::build_sopp(rdna3::kSNopSopp)[0]);
              const auto second = encode(b, 8);
              words.insert(words.end(), second.begin(), second.end());
            }
            f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4,
                              pc);
            for (unsigned tick = 0; tick < 32 && wf->pc < pc + words.size() * 4; ++tick) {
              ASSERT_TRUE(cu->step());
            }
            ASSERT_EQ(wf->pc, pc + words.size() * 4);
            const auto routed = [](Op op) { return op != Resinfo && op != Lod; };
            ASSERT_EQ(observed->accesses.size(), unsigned(routed(a)) + unsigned(routed(b)));
            for (const auto &access : observed->accesses) {
              EXPECT_NE(access.request_lane_mask, 0u);
            }
            const auto point_sample = [](Op op) {
              return op == Sample || op == SampleL || op == SampleLz;
            };
            bool race = std::string_view(arch) == "rdna3.5" && (point_sample(a) || point_sample(b));
            for (unsigned lane = 0; lane < 4; ++lane) {
              race |= pipeline(a, lane, shared_lanes) != pipeline(b, lane, shared_lanes);
            }
            EXPECT_EQ(sink.str().find("Race on VGPR v8") != std::string::npos,
                      race && wait == None);
            EXPECT_EQ(cu->memory_wait_diagnostic_count() != 0, race && wait == None);
            wf->halt();
          }
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx11FlatWriteOrderFollowsThePipelineOfEachLane) {
  constexpr uint64_t shared = uint64_t{2} << 32, global = uint64_t{8} << 32, pc = 0x8000;
  enum Op { Flat, Ds, Global, Read };
  // The two masks select LDS for each FLAT access. Native DS always uses LDS.
  struct Case {
    Op first, second;
    uint32_t first_shared, second_shared;
    bool wait_vm, wait_ds;
    int race_lane;
    uint64_t second_exec = 15;
  };
  for (bool gfx115 : {false, true}) {
    for (const auto c :
         {Case{Flat, Flat, 15, 15, false, false, -1}, Case{Flat, Flat, 5, 5, false, false, -1},
          Case{Flat, Flat, 5, 7, false, false, 1}, Case{Flat, Flat, 5, 7, true, false, -1},
          Case{Flat, Flat, 5, 7, false, true, 1}, Case{Flat, Ds, 15, 0, false, false, -1},
          Case{Flat, Ds, 15, 0, false, false, -1, 5}, Case{Ds, Flat, 0, 15, false, false, -1},
          Case{Flat, Ds, 5, 0, false, false, 1}, Case{Ds, Flat, 0, 5, false, false, 1},
          Case{Flat, Read, 15, 0, false, true, -1}, Case{Flat, Read, 0, 0, true, false, -1},
          Case{Flat, Read, 0, 0, false, true, 0}, Case{Flat, Read, 5, 0, true, true, -1},
          Case{Flat, Global, 0, 0, false, false, -1},
          Case{Flat, Global, 0, 0, false, false, -1, 5}}) {
      SCOPED_TRACE(testing::Message() << "gfx115=" << gfx115 << " ops=" << c.first << c.second
                                      << " LDS masks=" << c.first_shared << ',' << c.second_shared
                                      << " waits=" << c.wait_vm << c.wait_ds);
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(1, gfx115 ? "rdna3.5" : "rdna3", 32, 128, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      cu->set_apertures(shared, shared + UINT32_MAX, 0, 0);
      auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_lds_size(1024);
      wf->set_exec(15);
      std::array<Wavefront *, 1> waves{wf};
      f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 128, waves);
      const uint32_t vgpr = wf->vgpr_alloc().base;
      const auto set_routes = [&](uint32_t mask) {
        for (unsigned lane = 0; lane < 4; ++lane) {
          wf->debug_write_vgpr(1, lane, (mask & (1u << lane) ? shared : global) >> 32);
        }
      };
      const auto flat =
          gfx115 ? rdna3_5::build_flat(rdna3_5::kFlatLoadB32Flat, {.saddr = 124, .vdst = 2})
                 : rdna3::build_flat(rdna3::kFlatLoadB32Flat, {.saddr = 124, .vdst = 2});
      const auto ds = gfx115 ? rdna3_5::build_ds(rdna3_5::kDsLoadB32Ds, {.vdst = 2})
                             : rdna3::build_ds(rdna3::kDsLoadB32Ds, {.vdst = 2});
      const auto read = gfx115
                            ? rdna3_5::build_vop1(rdna3_5::kVMovB32Vop1, {.src0 = 258, .vdst = 3})
                            : rdna3::build_vop1(rdna3::kVMovB32Vop1, {.src0 = 258, .vdst = 3});
      const auto first = c.first == Flat ? flat : ds;
      const auto global_load = rdna3::build_flat(rdna3::kFlatLoadB32Flat,
                                                 {.offset = 4, .seg = 2, .saddr = 124, .vdst = 2});
      const auto second = c.second == Global ? global_load : c.second == Flat ? flat : ds;
      const bool vm_replacement = c.second == Global;
      const uint32_t insns[] = {
          first[0],
          first[1],
          legacy_wait_word(cu->arch(), c.wait_vm ? 0 : 63, c.wait_ds ? 0 : 63),
          c.second == Read ? read[0] : second[0],
          second[1],
          legacy_wait_word(cu->arch(), vm_replacement ? 0 : 63, vm_replacement ? 63 : 0),
          read[0],
          read[0]};
      f.mem->load_image(reinterpret_cast<const uint8_t *>(insns), sizeof(insns), pc);
      wf->lds().write32(0, 0xabcd);
      f.mem->write32(global, 0x1234);
      f.mem->write32(global + 4, 0x8765);
      set_routes(c.first_shared);
      ASSERT_TRUE(cu->step());
      EXPECT_EQ(wf->pc, pc + 8);
      ASSERT_TRUE(cu->step());
      set_routes(c.second_shared);
      wf->set_exec(c.second_exec);
      const bool ds_replacement = c.first == Flat && c.second == Ds && c.first_shared == 15;
      if (ds_replacement) {
        wf->lds().write32(4, 0x8765);
        for (unsigned lane = 0; lane < 4; ++lane) {
          wf->debug_write_vgpr(0, lane, 4);
        }
      }
      ASSERT_TRUE(cu->step());
      EXPECT_EQ(wf->pc, pc + (c.second == Read ? 16 : 20));
      EXPECT_EQ(sink.str().find("Race on VGPR v2") != std::string::npos, c.race_lane >= 0);
      if (c.race_lane >= 0) {
        EXPECT_NE(sink.str().find(std::format("wave 0, lane {}]", c.race_lane)), std::string::npos);
      }
      EXPECT_EQ(cu->memory_wait_diagnostic_count() != 0, c.race_lane >= 0);
      for (unsigned lane = 0; lane < 4; ++lane) {
        const bool from_lds =
            c.second == Ds || (c.second == Read ? c.first_shared : c.second_shared) & (1u << lane);
        EXPECT_EQ(cu->read_vgpr_storage(vgpr + (c.second == Read ? 3 : 2), lane),
                  (ds_replacement || vm_replacement) && (c.second_exec & (1u << lane)) ? 0x8765u
                  : from_lds                                                           ? 0xabcdu
                                                                                       : 0x1234u);
      }
      if (ds_replacement || vm_replacement) {
        ASSERT_TRUE(cu->step()); // Wait only for the replacement pipeline.
        auto &scoreboard = *wf->memory_wait_scoreboard();
        EXPECT_EQ(
            scoreboard.outstanding(vm_replacement ? WaitCounterKind::Ds : WaitCounterKind::Load),
            1u);                 // FLAT retains its other counter position.
        ASSERT_TRUE(cu->step()); // Consume the replacement on its lanes.
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
        EXPECT_EQ(sink.str().find("Race on VGPR v2"), std::string::npos);
        if (const uint64_t uncovered = 15 & ~c.second_exec) {
          wf->set_exec(uncovered);
          ASSERT_TRUE(cu->step());
          EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
          EXPECT_EQ(sink.str().find("Race on VGPR v2"), std::string::npos);
        }
      }
      wf->halt();
    }
  }
}

TEST(RaceDetectorPluginTest, FlatResultsRequireTargetCompletionCounters) {
  enum class Space { Global, Lds, Scratch, GlobalAndScratch };
  for (const std::string_view arch : {"cdna1", "cdna2", "cdna3", "cdna4", "rdna1", "rdna2", "rdna3",
                                      "rdna3_5", "rdna4", "cdna5"}) {
    const bool gfx10 = arch == "rdna1" || arch == "rdna2";
    const bool gfx11 = arch == "rdna3" || arch == "rdna3_5";
    const bool cdna_legacy = arch.starts_with("cdna") && arch != "cdna5";
    const bool split = arch == "rdna4" || arch == "cdna5";
    const uint32_t wave_size = cdna_legacy ? 64 : 32;
    const uint32_t sgprs = cdna_legacy ? 104 : 128;
    for (const auto space : {Space::Global, Space::Lds, Space::Scratch, Space::GlobalAndScratch}) {
      for (const unsigned width : {1u, 4u}) {
        for (const uint64_t mask : {uint64_t{0}, uint64_t{0xA000'0000'A000'0008}, ~uint64_t{0}}) {
          const uint64_t exec = mask & (~uint64_t{0} >> (64 - wave_size));
          // None, VM zero, LGKM zero, both zero, and a nonzero wait on both.
          for (const unsigned waits : {0u, 1u, 2u, 3u, 4u}) {
            SCOPED_TRACE(static_cast<unsigned>(space));
            SCOPED_TRACE(arch);
            SCOPED_TRACE(width);
            SCOPED_TRACE(exec);
            SCOPED_TRACE(waits);
            PluginFixture f;
            ASSERT_NO_FATAL_FAILURE(f.initialize(1, std::string(arch), wave_size, sgprs));
            PluginSinkConfig sink_config;
            auto &sink = sink_config.emplace<StringSink>();
            auto plugin = std::make_unique<RaceDetectorPlugin>();
            auto *plugin_ptr = plugin.get();
            f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sink_config));
            ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
            f.soc->set_plugin_group(f.plugin_group_);
            f.plugin_group_->onInit();

            constexpr uint64_t kShared = 0x0001'0000'0000'0000ULL;
            constexpr uint64_t kPrivate = 0x0002'0000'0000'0000ULL;
            constexpr uint64_t kGlobal = 0x400000;
            constexpr uint64_t kScratch = 0x800000;
            constexpr uint32_t kCanary = 0xBAD0BAD0;
            auto *cu = f.cu();
            cu->set_apertures(kShared, kShared + 0xFFFF, kPrivate, kPrivate + 0xFFFF);
            auto *wf = cu->dispatch_wf(0, 0x100, sgprs, 256, wave_size);
            ASSERT_NE(wf, nullptr);
            wf->set_exec(exec);
            const uint32_t lds_size = wave_size * 16;
            wf->set_lds_base(cu->allocate_lds(lds_size));
            wf->set_lds_size(lds_size);
            wf->set_scratch_base(kScratch);
            wf->set_scratch_lane_size(256);
            std::array<amdgpu::Wavefront *, 1> waves{wf};
            f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 256, sgprs, waves);
            const uint32_t vb = wf->vgpr_alloc().base;
            for (uint32_t lane = 0; lane < wave_size; ++lane) {
              const bool scratch =
                  space == Space::Scratch || (space == Space::GlobalAndScratch && (lane & 1));
              // CDNA5 embeds the lane in the pointer; older targets use the
              // private aperture and obtain the lane from the issuing thread.
              const uint64_t private_address =
                  arch == "cdna5" ? kScratch + (uint64_t{lane} << 52) + 0x20 : kPrivate + 0x20;
              const uint64_t address = space == Space::Lds ? kShared + lane * 16
                                       : scratch           ? private_address
                                                           : kGlobal + lane * 16;
              cu->write_vgpr(vb, lane, static_cast<uint32_t>(address));
              cu->write_vgpr(vb + 1, lane, static_cast<uint32_t>(address >> 32));
              for (unsigned part = 0; part < width; ++part) {
                const uint32_t value = 1000 + lane * 4 + part;
                cu->write_vgpr(vb + 8 + part, lane, kCanary);
                if (space == Space::Lds) {
                  cu->lds().write32(wf->lds_base() + lane * 16 + part * 4, value);
                } else {
                  const uint64_t physical = !scratch
                                                ? address + part * 4
                                                : kScratch + (8 + part) * wave_size * 4 + lane * 4;
                  f.mem->load_image(reinterpret_cast<const uint8_t *>(&value), 4, physical);
                }
              }
            }

            auto decoder = Decoder::create(cu->arch());
            std::unique_ptr<Instruction> load;
            // Routing consumes the load, so after-execute notifications use a copy.
            std::unique_ptr<Instruction> finished;
            const auto decode = [&](const auto &words) {
              load.reset(decode_valid(*decoder, words.data()));
              finished.reset(decode_valid(*decoder, words.data()));
            };
            if (cdna_legacy) {
              // CDNA1–4 share these generic FLAT load encodings.
              decode(cdna2::build_flat(width == 1 ? cdna2::kFlatLoadDwordFlat
                                                  : cdna2::kFlatLoadDwordx4Flat,
                                       {.addr = 0, .saddr = 0x7F, .vdst = 8}));
            } else if (gfx10) {
              decode(rdna2::build_flat(width == 1 ? rdna2::kFlatLoadDwordFlat
                                                  : rdna2::kFlatLoadDwordx4Flat,
                                       {.addr = 0, .saddr = 0x7F, .vdst = 8}));
            } else if (gfx11) {
              decode(
                  rdna3::build_flat(width == 1 ? rdna3::kFlatLoadB32Flat : rdna3::kFlatLoadB128Flat,
                                    {.addr = 0, .saddr = 124, .vdst = 8}));
            } else if (arch == "rdna4") {
              decode(rdna4::build_vflat(
                  width == 1 ? rdna4::kFlatLoadB32Vflat : rdna4::kFlatLoadB128Vflat,
                  {.saddr = amdgpu::kModernNullSelector, .vdst = 8, .vaddr = 0}));
            } else {
              decode(cdna5::build_vflat(
                  width == 1 ? cdna5::kFlatLoadB32Vflat : cdna5::kFlatLoadB128Vflat,
                  {.saddr = amdgpu::kModernNullSelector, .vdst = 8, .vaddr = 0}));
            }
            ASSERT_NE(load, nullptr);
            wf->ensure_memory_wait_scoreboard().check_instruction(*load, *wf);
            cu->track_memory_wait(*load, *wf);
            f.plugin_group_->onAmdgpuBeforeExecuteInstruction(wf->pc, *load, *wf);
            ASSERT_TRUE(cu->execute_instruction(load.get(), *wf).succeeded());
            ASSERT_EQ(test::ComputeUnitTestAccess::route_memory_inst(*cu, std::move(load), *wf),
                      amdgpu::VmAccessOutcome::Complete);
            // Inspect eager values without making these assertions instruction consumers.
            for (unsigned part = 0; part < width; ++part) {
              for (uint32_t lane = 0; lane < wave_size; ++lane) {
                EXPECT_EQ(cu->read_vgpr_storage(vb + 8 + part, lane),
                          exec & (uint64_t{1} << lane) ? 1000 + lane * 4 + part : kCanary);
              }
            }

            auto *plugin_state =
                static_cast<RaceWavefrontState *>(wf->plugin_state(plugin_ptr->slot_index()));
            ASSERT_NE(plugin_state, nullptr);
            auto &core = wf->ensure_memory_wait_scoreboard();
            const uint8_t vmcnt = waits == 4 ? 1 : (waits & 1) ? 0 : 63;
            const uint8_t ds_max = cdna_legacy ? 15 : 63;
            const uint8_t lgkmcnt = waits == 4 ? 1 : (waits & 2) ? 0 : ds_max;
            if (split) {
              execute_wait(*f.plugin_group_, *wf, 0xbfc00000u | vmcnt);
              execute_wait(*f.plugin_group_, *wf, 0xbfc60000u | lgkmcnt);
            } else {
              execute_wait(*f.plugin_group_, *wf,
                           legacy_wait_word(wf->cu().arch(), vmcnt, lgkmcnt));
            }
            if (vmcnt != 63) {
              core.wait(WaitCounterKind::Load, vmcnt);
            }
            if (lgkmcnt != ds_max) {
              core.wait(WaitCounterKind::Ds, lgkmcnt);
            }

            core.bind(0x200, wf, &ComputeUnitCore::report_memory_wait);
            // Inactive consumers do not acquire a dependency on active lanes.
            core.access({RegClass::VGPR, 8, 1}, ~exec, 0xF, false);
            // The plugin reports an instruction's register hazards after it executes.
            f.plugin_group_->onAmdgpuAfterExecuteInstruction(0x200, *finished, *wf);
            EXPECT_EQ(sink.str().find("RACE "), std::string::npos);
            for (unsigned part = 0; part < width; ++part) {
              core.access({RegClass::VGPR, static_cast<uint16_t>(8 + part), 1}, exec, 0xF, false);
            }
            f.plugin_group_->onAmdgpuAfterExecuteInstruction(0x200, *finished, *wf);
            const bool missing = exec && (space == Space::Lds ? lgkmcnt != 0 : vmcnt != 0);
            EXPECT_EQ(sink.str().find("RACE ") != std::string::npos, missing);
            if (missing) {
              EXPECT_NE(
                  sink.str().find("  Conflict: pending register result at PC 0x100, wave 0.\n"),
                  std::string::npos)
                  << sink.str();
            }
          }
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, VmemOnlyFlatStoresAndAtomicsKeepTheLdsCounterSlot) {
  enum class Form { Store, Atomic, ReturningAtomic };
  for (const auto arch : {"rdna1", "rdna2", "rdna3", "rdna3_5"}) {
    for (const auto form : {Form::Store, Form::Atomic, Form::ReturningAtomic}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(static_cast<int>(form));
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 128, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto plugin = std::make_unique<RaceDetectorPlugin>();
      const auto *race_plugin = plugin.get();
      ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();

      constexpr uint64_t global = 0x400000, shared = uint64_t{1} << 48;
      auto *cu = f.cu();
      cu->set_apertures(shared, shared + UINT32_MAX, 0, 0);
      auto *wf = cu->dispatch_wf(0, 0x100, 128, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      std::array<Wavefront *, 1> waves{wf};
      f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 128, waves);
      wf->debug_write_vgpr(0, 0, global);
      wf->debug_write_vgpr(1, 0, 0);
      wf->debug_write_vgpr(4, 0, 3);
      f.mem->write32(global, 9);
      const bool returns = form == Form::ReturningAtomic;
      const bool gfx10 = cu->arch() == IsaFamily::Rdna1 || cu->arch() == IsaFamily::Rdna2;
      const auto glc = static_cast<uint8_t>(returns);
      const auto opcode10 =
          form == Form::Store ? rdna2::kFlatStoreDwordFlat : rdna2::kFlatAtomicAddFlat;
      const auto opcode11 =
          form == Form::Store ? rdna3::kFlatStoreB32Flat : rdna3::kFlatAtomicAddU32Flat;
      const auto words =
          gfx10 ? rdna2::build_flat(opcode10,
                                    {.glc = glc, .addr = 0, .data = 4, .saddr = 127, .vdst = 8})
                : rdna3::build_flat(opcode11,
                                    {.glc = glc, .addr = 0, .data = 4, .saddr = 124, .vdst = 8});
      auto decoder = Decoder::create(cu->arch());
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      cu->track_memory_wait(*inst, *wf);
      f.plugin_group_->onAmdgpuBeforeExecuteInstruction(wf->pc, *inst, *wf);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      test::ComputeUnitTestAccess::route_memory_inst(*cu, std::move(inst), *wf);

      auto &race = *static_cast<RaceWavefrontState *>(wf->plugin_state(race_plugin->slot_index()))
                        ->race_state;
      auto &core = wf->ensure_memory_wait_scoreboard();
      const auto vmem = returns ? WaitCounterType::VMCNT : WaitCounterType::VSCNT;
      const auto core_vmem = returns ? WaitCounterKind::Load : WaitCounterKind::Store;
      // GFX10 compacts counter-only events without older dependencies.
      const unsigned lds_events = gfx10 ? 0u : 1u;
      EXPECT_EQ(race.getWaveMemoryEvents().size(), gfx10 ? 0u : 2u);
      EXPECT_EQ(core.outstanding(core_vmem), 1u);
      EXPECT_EQ(core.outstanding(WaitCounterKind::Ds), 1u);
      PendingWaitCount wait;
      wait.add(vmem, 0);
      race.dispatch(wait);
      core.wait(core_vmem, 0);
      EXPECT_EQ(race.getWaveMemoryEvents().size(), lds_events);
      EXPECT_EQ(race.hasPendingCounter(WaitCounterType::LGKMCNT), !gfx10);
      EXPECT_EQ(core.outstanding(WaitCounterKind::Ds), 1u);
      if (returns) {
        core.access({RegClass::VGPR, 8, 1}, 1, 0xf, false);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
        EXPECT_EQ(sink.str().find("Race on VGPR v8"), std::string::npos);
      }
    }
  }
}

TEST(RaceDetectorPluginTest, EmptyMemoryIssuesOrderOlderResultsOnGfx11AndGfx12) {
  enum class Route { Flat, Global, Lds };
  enum class Younger { None, ActiveLoad, EmptyLoad, EmptyStore };
  for (std::string_view arch : {"rdna3", "rdna3.5", "rdna4", "cdna5"}) {
    const bool split = arch == "rdna4" || arch == "cdna5";
    for (const auto route : {Route::Flat, Route::Global, Route::Lds}) {
      for (const auto younger :
           {Younger::None, Younger::ActiveLoad, Younger::EmptyLoad, Younger::EmptyStore}) {
        if (route != Route::Flat && younger == Younger::EmptyStore) {
          continue;
        }
        for (const uint16_t threshold : {0, 1}) {
          SCOPED_TRACE(testing::Message()
                       << arch << "/" << int(route) << "/" << int(younger) << "/" << threshold);
          PluginFixture f;
          ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 128, 32));
          PluginSinkConfig sinks;
          auto &sink = sinks.emplace<StringSink>();
          f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
          auto plugin = std::make_unique<RaceDetectorPlugin>();
          const auto *race = plugin.get();
          ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
          f.soc->set_plugin_group(f.plugin_group_);
          f.plugin_group_->onInit();

          constexpr uint64_t global = 0x400000, shared = 0x0001'0000'0000'0000;
          auto *cu = f.cu();
          cu->set_apertures(shared, shared + UINT32_MAX, 0, 0);
          auto *wf = cu->dispatch_wf(0, 0x8000, 128, 32, 32);
          ASSERT_NE(wf, nullptr);
          wf->set_lds_size(256);
          std::array<Wavefront *, 1> waves{wf};
          f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 128, waves);
          wf->debug_write_vgpr(0, 0, global);
          wf->debug_write_vgpr(0, 1, route == Route::Global ? global + 4 : 0);
          wf->debug_write_vgpr(1, 1, route == Route::Flat ? shared >> 32 : 0);
          wf->debug_write_vgpr(2, 1, 4);
          f.mem->write32(global, 10);
          f.mem->write32(global + 4, 11);
          wf->lds().write32(wf->lds_base(), route == Route::Lds ? 10 : 11);
          wf->lds().write32(wf->lds_base() + 4, 11);

          std::vector<uint32_t> code;
          const auto append = [&](const auto &words) {
            code.insert(code.end(), words.begin(), words.end());
          };
          const auto load = [&](uint8_t destination) {
            if (route == Route::Lds) {
              if (split) {
                append(rdna4::build_vds(rdna4::kDsLoadB32Vds, {.addr = 2, .vdst = destination}));
              } else {
                append(rdna3::build_ds(rdna3::kDsLoadB32Ds, {.addr = 2, .vdst = destination}));
              }
            } else if (route == Route::Global) {
              if (split) {
                append(rdna4::build_vglobal(
                    rdna4::kGlobalLoadB32Vglobal,
                    {.saddr = amdgpu::kModernNullSelector, .vdst = destination}));
              } else {
                append(rdna3::build_flat(rdna3::kFlatLoadB32Flat,
                                         {.seg = 2, .saddr = 124, .vdst = destination}));
              }
            } else if (split) {
              append(
                  rdna4::build_vflat(rdna4::kFlatLoadB32Vflat,
                                     {.saddr = amdgpu::kModernNullSelector, .vdst = destination}));
            } else {
              append(
                  rdna3::build_flat(rdna3::kFlatLoadB32Flat, {.saddr = 124, .vdst = destination}));
            }
          };
          if (route != Route::Flat) {
            load(7);
          }
          const size_t empty_first = code.size();
          load(8);
          const size_t older_end = code.size();
          if (younger == Younger::ActiveLoad || younger == Younger::EmptyLoad) {
            load(9);
          }
          if (younger == Younger::EmptyStore) {
            if (split) {
              append(rdna4::build_vflat(rdna4::kFlatStoreB32Vflat,
                                        {.saddr = amdgpu::kModernNullSelector, .vsrc = 9}));
            } else {
              append(rdna3::build_flat(rdna3::kFlatStoreB32Flat, {.data = 9, .saddr = 124}));
            }
          }
          // A FLAT store also issues to DS, but uses the store counter instead of the load counter.
          const uint16_t load_wait = younger == Younger::EmptyStore ? 0 : threshold;
          if (split) {
            append(rdna4::build_sopp(rdna4::kSWaitLoadcntSopp, {.simm16 = load_wait}));
            append(rdna4::build_sopp(rdna4::kSWaitDscntSopp, {.simm16 = threshold}));
          } else {
            code.push_back(legacy_wait_word(cu->arch(), load_wait, threshold));
          }
          const size_t consumer = code.size();
          append(rdna3::build_vop1(rdna3::kVMovB32Vop1, {.src0 = 264, .vdst = 3}));
          const uint64_t pc = wf->pc;
          f.mem->load_image(reinterpret_cast<const uint8_t *>(code.data()), code.size() * 4, pc);
          const auto advance = [&](size_t words) {
            for (unsigned tick = 0; tick < 32 && wf->pc < pc + 4 * words; ++tick) {
              ASSERT_TRUE(cu->step());
            }
            ASSERT_EQ(wf->pc, pc + 4 * words);
          };
          if (empty_first) {
            wf->set_exec(0);
            ASSERT_NO_FATAL_FAILURE(advance(empty_first));
            const auto *state =
                static_cast<RaceWavefrontState *>(wf->plugin_state(race->slot_index()));
            EXPECT_TRUE(state->race_state->getWaveMemoryEvents().empty());
            const auto counter = route == Route::Lds ? WaitCounterKind::Ds : WaitCounterKind::Load;
            EXPECT_EQ(wf->ensure_memory_wait_scoreboard().outstanding(counter), 0u);
          }
          wf->set_exec(3);
          ASSERT_NO_FATAL_FAILURE(advance(older_end));
          wf->set_exec(younger == Younger::ActiveLoad ? 3 : 0);
          ASSERT_NO_FATAL_FAILURE(advance(consumer));
          wf->set_exec(3);
          const auto diagnostics = cu->memory_wait_diagnostic_count();
          const auto output = sink.str().size();
          ASSERT_NO_FATAL_FAILURE(advance(code.size()));
          // An empty GFX11 FLAT cannot prove progress of the older LDS
          // result, even when VM work was pending at issue.
          const bool empty_flat = !split && route == Route::Flat &&
                                  (younger == Younger::EmptyLoad || younger == Younger::EmptyStore);
          const bool hazard = threshold == 1 && (younger == Younger::None || empty_flat);
          EXPECT_EQ(cu->memory_wait_diagnostic_count() != diagnostics, hazard);
          EXPECT_EQ(sink.str().find("Race on VGPR v8", output) != std::string::npos, hazard);
          EXPECT_EQ(wf->debug_read_vgpr(3, 0), 10u);
          EXPECT_EQ(wf->debug_read_vgpr(3, 1), 11u);
          wf->halt();
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10FlatReturnedBytesFollowTheirCounter) {
  struct Wait {
    uint8_t vm, lgkm;
    bool younger;
  };
  constexpr std::array waits{Wait{63, 63, false}, Wait{0, 63, false}, Wait{63, 0, false},
                             Wait{0, 1, false},   Wait{1, 0, false},  Wait{0, 0, false},
                             Wait{1, 1, false},   Wait{1, 1, true},   Wait{1, 63, true},
                             Wait{63, 1, true}};
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(
        f.initialize(1, arch == rocjitsu::IsaFamily::Rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
    PluginSinkConfig sinks;
    auto &sink = sinks.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();
    auto *cu = f.cu();
    ASSERT_FALSE(cu->sram_ecc());
    constexpr uint64_t shared = 0x0001'0000'0000'0000ULL;
    constexpr uint64_t global = 0x400000;
    constexpr uint32_t value = 0x33442211;
    cu->set_apertures(shared, shared + 0xffff, 0, 0);
    auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
    ASSERT_NE(wave, nullptr);
    wave->set_lds_size(256);
    std::array<Wavefront *, 1> waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
    const uint32_t base = wave->vgpr_alloc().base;
    f.mem->write32(global, value);
    wave->lds().write32(wave->lds_base(), value);
    for (unsigned lane : {0u, 1u}) {
      const uint64_t address = lane ? shared : global;
      cu->write_vgpr(base, lane, static_cast<uint32_t>(address));
      cu->write_vgpr(base + 1, lane, address >> 32);
      cu->write_vgpr(base + 4, lane, 0); // The returning atomic adds zero to the initialized value.
    }
    for (const auto op : {rdna1::kFlatAtomicAddFlat, rdna1::kFlatLoadShortD16Flat,
                          rdna1::kFlatLoadShortD16HiFlat}) {
      const bool atomic = op == rdna1::kFlatAtomicAddFlat;
      const bool high_result = op == rdna1::kFlatLoadShortD16HiFlat;
      for (const auto wait : waits) {
        for (const unsigned reader : {0u, 1u, 2u}) {
          for (const bool read_high : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << int(arch) << "/" << op << "/" << int(wait.vm) << "/" << int(wait.lgkm)
                         << "/" << wait.younger << "/" << reader << "/" << read_high);
            const auto produce = rdna1::build_flat(
                op, {.glc = uint8_t(atomic), .addr = 0, .data = 4, .saddr = 125, .vdst = 8});
            const auto younger =
                rdna1::build_flat(rdna1::kFlatLoadDword, {.saddr = 125, .vdst = 9});
            // v_mov_b32_sdwa v3, v8 src0_sel:WORD_0/WORD_1.
            const uint32_t code[] = {produce[0],
                                     produce[1],
                                     wait.younger ? younger[0] : S_NOP,
                                     wait.younger ? younger[1] : S_NOP,
                                     legacy_wait_word(arch, wait.vm, wait.lgkm),
                                     0x7e0602f9u,
                                     read_high ? 0x00051608u : 0x00041608u,
                                     0xbf8c0000u,
                                     S_ENDPGM};
            const uint64_t pc = wave->pc + 0x40;
            wave->pc = pc;
            f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), pc);
            const auto advance = [&](unsigned words) {
              for (unsigned tick = 0; tick < 32 && wave->pc < pc + 4 * words; ++tick) {
                ASSERT_TRUE(cu->step());
              }
              ASSERT_EQ(wave->pc, pc + 4 * words);
            };
            constexpr uint32_t canary = 0xaaaabbbb;
            for (unsigned lane : {0u, 1u, 2u}) {
              cu->write_vgpr(base + 8, lane, canary);
            }
            wave->set_exec(3); // Global lane 0 and LDS lane 1 share the same FLAT result.
            ASSERT_NO_FATAL_FAILURE(advance(2));
            const uint32_t returned = atomic        ? value
                                      : high_result ? (value << 16) | (canary & 0xffff)
                                                    : (canary & 0xffff0000) | (value & 0xffff);
            EXPECT_EQ(cu->read_vgpr_storage(base + 8, 0), returned);
            EXPECT_EQ(cu->read_vgpr_storage(base + 8, 1), returned);
            EXPECT_EQ(cu->read_vgpr_storage(base + 8, 2), canary);
            wave->set_exec(0);
            ASSERT_NO_FATAL_FAILURE(advance(5));
            wave->set_exec(uint64_t{1} << reader);
            const auto warnings = cu->memory_wait_diagnostic_count();
            const auto output = sink.str().size();
            ASSERT_NO_FATAL_FAILURE(advance(7));
            const auto count = reader == 0 ? wait.vm : wait.lgkm;
            const bool pending = count != 0 && (count != 1 || !wait.younger);
            const bool hazard = pending && reader < 2 && (atomic || high_result == read_high);
            EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, hazard);
            EXPECT_EQ(sink.str().find("RACE ", output) != std::string::npos, hazard);
            ASSERT_NO_FATAL_FAILURE(advance(8));
          }
        }
      }
    }
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, Gfx12TrapDrainsSplitMemoryCounters) {
  for (const auto *arch : {"rdna4", "cdna5"}) {
    SCOPED_TRACE(arch);
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 128));
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto plugin = std::make_unique<RaceDetectorPlugin>();
    const auto *observer = plugin.get();
    ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
    f.soc->set_plugin_group(f.plugin_group_);
    auto *wave = f.cu()->dispatch_wf(0, 0x8000, 128, 16, 32);
    ASSERT_NE(wave, nullptr);
    std::array waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(0, 0, 16, 128, waves);
    auto &race =
        *static_cast<RaceWavefrontState *>(wave->plugin_state(observer->slot_index()))->race_state;
    register_pending_event(race, 0x7000, MemoryEventType::GLOBAL_TO_VGPR, WaitCounterType::LOADCNT,
                           MemoryOrderClass::VMEM);
    register_pending_event(race, 0x7010, MemoryEventType::LDS_TO_VGPR, WaitCounterType::DSCNT,
                           MemoryOrderClass::LDS);
    const std::array km{
        MemoryCounterObligation{WaitCounterType::KMCNT, MemoryOrderClass::UNORDERED}};
    race.registerEvent(testInstruction(0x7020), MemoryEventType::GLOBAL_TO_SGPR, km,
                       MemoryOrderClass::UNORDERED);
    ASSERT_EQ(race.getWaveMemoryEvents().size(), 3u);
    constexpr uint64_t handler = 0xa000;
    f.cu()->set_trap_handler_resolver(
        [](const Wavefront &) -> std::optional<ComputeUnitCore::TrapHandlerConfig> {
          return ComputeUnitCore::TrapHandlerConfig{handler, 0, true};
        });
    const auto code = cdna5::build_sopp(cdna5::kSTrapSopp, {.simm16 = 7});
    f.mem->load_image(reinterpret_cast<const uint8_t *>(code.data()), sizeof(code), wave->pc);
    ASSERT_TRUE(f.cu()->step());
    ASSERT_TRUE(wave->in_trap_handler());
    EXPECT_EQ(wave->pc, handler);
    EXPECT_TRUE(race.getWaveMemoryEvents().empty());
    wave->halt();
  }
}

TEST(RaceDetectorPluginTest, Gfx10IssuedTrapCompletesOnlyTheIssuingWavesMemory) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (bool retry : {false, true}) {
      SCOPED_TRACE(testing::Message() << "arch=" << arch << " retry=" << retry);
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(
          f.initialize(2, arch == rocjitsu::IsaFamily::Rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto plugin = std::make_unique<RaceDetectorPlugin>();
      auto *observer = plugin.get();
      ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      constexpr uint64_t handler = 0xa000;
      std::array<Wavefront *, 2> waves{cu->dispatch_wf(0, 0x8000, 106, 16, 32),
                                       cu->dispatch_wf(0, 0x9000, 106, 16, 32)};
      auto *trapped = waves[0];
      const auto query =
          rdna1::build_mimg(rdna1::kImageGetResinfo, {.dim = 1, .dmask = 1, .vdata = 8});
      const auto read = rdna1::build_ds(rdna1::kDsReadB32, {.addr = 0, .vdst = 9});
      const auto use_query = rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 264, .vdst = 10});
      const auto use_lds = rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 265, .vdst = 11});
      const auto store = rdna1::build_ds(rdna1::kDsWriteB32, {.addr = 0, .data0 = 12});
      for (auto *wave : waves) {
        ASSERT_NE(wave, nullptr);
        wave->set_lds_size(512);
        wave->set_exec(1);
        cu->write_sgpr(wave->sgpr_alloc().base + 3, (9u << 28) | 4u); // 1x1 2D image.
        cu->write_vgpr(wave->vgpr_alloc().base + 12, 0, 99);
        const uint32_t code[] = {query[0],
                                 query[1],
                                 read[0],
                                 read[1],
                                 rdna1::build_sopp(rdna1::kSTrapSopp, {.simm16 = 7})[0],
                                 use_query[0],
                                 use_lds[0],
                                 store[0],
                                 store[1]};
        f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), wave->pc);
      }
      const uint32_t body[] = {use_query[0], use_lds[0]};
      f.mem->load_image(reinterpret_cast<const uint8_t *>(body), sizeof(body), handler);
      cu->set_trap_handler_resolver(
          [=](const Wavefront &wave) -> std::optional<ComputeUnitCore::TrapHandlerConfig> {
            if (&wave == trapped) {
              return ComputeUnitCore::TrapHandlerConfig{handler, 0, true};
            }
            return std::nullopt;
          });
      cu->lds().write32(0, 41);
      cu->begin_workgroup(0, 0, 2);
      f.plugin_group_->onAmdgpuWorkgroupDispatched(0, 0, 32, 106, waves);
      const auto select = [&](Wavefront *wave) {
        for (auto *other : waves) {
          other->set_runtime_suspended(other != wave);
        }
      };
      const auto advance = [&](Wavefront *wave, uint64_t target) {
        for (unsigned tick = 0; tick < 32 && wave->pc != target; ++tick) {
          cu->step();
        }
        ASSERT_EQ(wave->pc, target);
      };
      for (auto *wave : waves) {
        select(wave);
        ASSERT_NO_FATAL_FAILURE(advance(wave, wave->pc + 16));
        ASSERT_TRUE(wave->wait_counters().empty());
      }
      select(trapped);
      if (retry) {
        trapped->wait_counters().increment(WaitCounterType::VSCNT);
        cu->step();
        ASSERT_EQ(trapped->pc, 0x8010u);
        ASSERT_FALSE(trapped->in_trap_handler());
        ASSERT_FALSE(trapped->memory_wait_scoreboard()->empty());
        auto *state =
            static_cast<RaceWavefrontState *>(trapped->plugin_state(observer->slot_index()));
        EXPECT_EQ(state->race_state->getWaveMemoryEvents().size(), 1u);
        trapped->release_wait_counter(WaitCounterType::VSCNT);
      }
      ASSERT_NO_FATAL_FAILURE(advance(trapped, handler));
      ASSERT_TRUE(trapped->in_trap_handler());
      EXPECT_EQ(trapped->ttmp(0), 0x8010u);
      EXPECT_EQ((trapped->ttmp(1) >> 16) & 0xffu, 7u);
      for (auto *wave : waves) {
        select(wave);
        const bool pending = wave != trapped;
        if (pending) {
          // The peer has no handler. Its trap retires even with a held counter.
          wave->wait_counters().increment(WaitCounterType::VMCNT);
          ASSERT_NO_FATAL_FAILURE(advance(wave, wave->pc + 4));
          EXPECT_FALSE(wave->in_trap_handler());
          wave->release_wait_counter(WaitCounterType::VMCNT);
        }
        for (unsigned reg : {8u, 9u}) {
          const auto warnings = cu->memory_wait_diagnostic_count();
          const auto output = sink.str().size();
          ASSERT_NO_FATAL_FAILURE(advance(wave, wave->pc + 4));
          EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base + reg + 2, 0),
                    reg == 8 ? 1u : 41u);
          EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, pending);
          EXPECT_EQ(sink.str().find("type=VGPR access=read reg=" + std::to_string(reg), output) !=
                        std::string::npos,
                    pending);
        }
      }
      // The trap completed the reader's LDS access but only a workgroup barrier publishes it.
      const auto output = sink.str().size();
      ASSERT_NO_FATAL_FAILURE(advance(waves[1], waves[1]->pc + 8));
      EXPECT_EQ(cu->lds().read32(0), 99u);
      EXPECT_NE(sink.str().find("type=LDS access=write", output), std::string::npos);
      for (auto *wave : waves) {
        wave->halt();
      }
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10BarrierPublishesCompletedLdsReadsFromExitedWaves) {
  enum class Read { Direct, Ds, Flat, FlatVmWait, FlatLgkmWait, DsLgkmWait };
  enum class Finish { Live, Endpgm, Saved, Ordered, DeferredEndpgm, Forced };
  struct Case {
    Read read;
    Finish finish;
    unsigned barriers;
    bool other_group = false;
  };
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (const Case test : {Case{Read::Direct, Finish::Endpgm, 0},
                            {Read::Direct, Finish::Endpgm, 1},
                            {Read::Direct, Finish::Endpgm, 2, true},
                            {Read::Direct, Finish::Live, 0},
                            {Read::Direct, Finish::Live, 1},
                            {Read::FlatVmWait, Finish::Live, 1},
                            {Read::FlatLgkmWait, Finish::Live, 1},
                            {Read::Ds, Finish::Endpgm, 0},
                            {Read::Ds, Finish::Endpgm, 1},
                            {Read::DsLgkmWait, Finish::Endpgm, 1},
                            {Read::Flat, Finish::Endpgm, 0},
                            {Read::Flat, Finish::Endpgm, 1},
                            {Read::FlatVmWait, Finish::Endpgm, 1},
                            {Read::FlatLgkmWait, Finish::Endpgm, 1},
                            {Read::Ds, Finish::Saved, 1},
                            {Read::Ds, Finish::Ordered, 1},
                            {Read::Ds, Finish::DeferredEndpgm, 1},
                            {Read::Ds, Finish::Forced, 1}}) {
      SCOPED_TRACE(testing::Message()
                   << int(arch) << " read=" << int(test.read) << " finish=" << int(test.finish)
                   << " barriers=" << test.barriers << " other_group=" << test.other_group);
      unsigned ordered_messages = 0;
      PluginFixture f;
      const unsigned groups = test.other_group ? 2 : 1;
      ASSERT_NO_FATAL_FAILURE(f.initialize(
          2 * groups, arch == rocjitsu::IsaFamily::Rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto race = std::make_unique<RaceDetectorPlugin>();
      ASSERT_TRUE(f.plugin_group_->add(std::move(race)));
      auto hooks = std::make_unique<OrderingPlugin>();
      const auto &events = hooks->events;
      ASSERT_TRUE(f.plugin_group_->add(std::move(hooks)));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      if (test.finish == Finish::Ordered) {
        cu->set_sendmsg_handler([&](Wavefront &, uint32_t message) {
          EXPECT_EQ(message, 7u); // MSG_ORDERED_PS_DONE
          ++ordered_messages;
          return true;
        });
      }
      constexpr uint64_t shared = 0x0001'0000'0000'0000ULL;
      cu->set_apertures(shared, shared + 0xffff, 0, 0);
      std::vector<Wavefront *> waves;
      for (unsigned group = 0; group < groups; ++group) {
        for (unsigned i = 0; i < 2; ++i) {
          auto *wave = cu->dispatch_wf(group, 0x8000 + 0x4000 * waves.size(), 106, 16, 32);
          ASSERT_NE(wave, nullptr);
          waves.push_back(wave);
          wave->set_lds_base(256 * group);
          wave->set_lds_size(16);
          wave->set_m0(0x20004);
          wave->set_exec(1);
          const auto vb = wave->vgpr_alloc().base;
          cu->write_vgpr(vb, 0, 4);
          cu->write_vgpr(vb + 1, 0, uint32_t(shared >> 32));
          cu->write_vgpr(vb + 2, 0, 99);
        }
        cu->lds().write32(256 * group + 4, 41);
        cu->begin_workgroup(0, group, 2);
        f.plugin_group_->onAmdgpuWorkgroupDispatched(0, group, 32, 106, std::span(waves).last(2));
      }
      const auto issue = [&](unsigned index, const auto &words, bool end = false) {
        auto *wave = waves[index];
        for (auto *candidate : waves) {
          if (!candidate->is_halted()) {
            candidate->set_runtime_suspended(candidate != wave);
          }
        }
        const uint64_t pc = wave->pc + 0x100;
        wave->pc = pc;
        f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), sizeof(words), pc);
        for (unsigned tick = 0; tick < 32 && !wave->is_halted() && wave->pc == pc; ++tick) {
          ASSERT_TRUE(cu->step() || wave->is_halted() || wave->pc != pc);
        }
        ASSERT_EQ(wave->is_halted(), end);
        if (!end) {
          ASSERT_EQ(wave->pc, pc + sizeof(words));
        }
      };
      for (unsigned group = 0; group < groups; ++group) {
        const unsigned reader = 2 * group;
        if (test.read == Read::Direct) {
          ASSERT_NO_FATAL_FAILURE(
              issue(reader, rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 254, .vdst = 9})));
        } else if (test.read == Read::Ds || test.read == Read::DsLgkmWait) {
          ASSERT_NO_FATAL_FAILURE(
              issue(reader, rdna1::build_ds(rdna1::kDsReadB32, {.addr = 0, .vdst = 9})));
          if (test.read == Read::DsLgkmWait) {
            ASSERT_NO_FATAL_FAILURE(issue(reader, std::array{legacy_wait_word(arch, 63, 0)}));
          }
        } else {
          ASSERT_NO_FATAL_FAILURE(
              issue(reader, rdna1::build_flat(rdna1::kFlatLoadDword,
                                              {.addr = 0, .saddr = 125, .vdst = 9})));
          if (test.read != Read::Flat) {
            const bool vm = test.read == Read::FlatVmWait;
            ASSERT_NO_FATAL_FAILURE(
                issue(reader, std::array{legacy_wait_word(arch, vm ? 0 : 63, vm ? 63 : 0)}));
          }
        }
        auto *wave = waves[reader];
        EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base + 9, 0), 41u);
        if (test.finish == Finish::Forced) {
          ASSERT_NO_FATAL_FAILURE(issue(reader, std::array{S_NOP}));
          wave->halt();
        } else if (test.finish == Finish::DeferredEndpgm) {
          // Hold a physical counter while the decoded END_PGM enters ENDING.
          wave->wait_counters().increment(WaitCounterType::VSCNT);
          ASSERT_NO_FATAL_FAILURE(issue(reader, std::array{S_ENDPGM}));
          ASSERT_EQ(wave->state(), WfState::ENDING);
          ASSERT_EQ(wave->wait_counters().vscnt, 1u);
          EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base + 9, 0), 41u);
          wave->release_wait_counter(WaitCounterType::VSCNT);
          ASSERT_TRUE(wave->is_halted());
        } else if (test.finish != Finish::Live) {
          const auto op = test.finish == Finish::Saved     ? rdna1::kSEndpgmSavedSopp
                          : test.finish == Finish::Ordered ? rdna1::kSEndpgmOrderedPsDoneSopp
                                                           : rdna1::kSEndpgmSopp;
          ASSERT_NO_FATAL_FAILURE(issue(reader, rdna1::build_sopp(op, {}), true));
        }
      }
      EXPECT_EQ(ordered_messages, test.finish == Finish::Ordered ? groups : 0u);
      for (unsigned barrier = 0; barrier < test.barriers; ++barrier) {
        const auto words = rdna1::build_sopp(rdna1::kSBarrierSopp, {});
        if (test.finish == Finish::Live) {
          ASSERT_NO_FATAL_FAILURE(issue(0, words));
        }
        ASSERT_NO_FATAL_FAILURE(issue(1, words));
        // The following scheduler cycle publishes the legacy barrier before the next instruction.
        ASSERT_NO_FATAL_FAILURE(issue(1, std::array{S_NOP}));
      }
      EXPECT_EQ(std::ranges::count(events, HookEvent::BARRIER_RESOLVED, &HookEvent::kind),
                test.barriers);
      for (unsigned group = 0; group < groups; ++group) {
        const auto output = sink.str().size();
        ASSERT_NO_FATAL_FAILURE(
            issue(2 * group + 1, rdna1::build_ds(rdna1::kDsWriteB32, {.addr = 0, .data0 = 2})));
        EXPECT_EQ(cu->lds().read32(256 * group + 4), 99u);
        // Each workgroup publishes its own completed reads. Shader termination supplies all waits.
        const bool ended = test.finish != Finish::Live && test.finish != Finish::Forced;
        const bool lds_ready = ended || test.read == Read::Direct ||
                               test.read == Read::DsLgkmWait || test.read == Read::FlatLgkmWait;
        const bool hazard = group != 0 || test.barriers == 0 || !lds_ready;
        EXPECT_EQ(sink.str().find("type=LDS access=write", output) != std::string::npos, hazard)
            << sink.str().substr(output);
      }
      if (test.finish == Finish::Live && test.read == Read::FlatLgkmWait) {
        const auto mov = rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 265, .vdst = 3});
        const auto output = sink.str().size();
        ASSERT_NO_FATAL_FAILURE(issue(0, mov));
        EXPECT_EQ(sink.str().find("RACE ", output), std::string::npos);
      }
      for (auto *wave : waves) {
        if (!wave->is_halted()) {
          wave->halt();
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10LdsDirectSourceChecksTheBroadcastBytesWithoutIssuingMemory) {
  enum class Store { Flat, Ds, Byte };
  enum class Read {
    Mov,
    First,
    Ds,
    Empty,
    SuppressedPair,
    Invalid,
    OutOfBounds,
    OtherGroup,
    SameWave,
    InterpP1,
    InterpP2,
    InterpMov
  };
  enum class Sync { None, Lgkm, LgkmBarrier, Barrier };
  constexpr uint32_t word = 0x1234ff80;
  constexpr uint32_t sentinel = 0xdecafbad;
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const auto check = [&](Store store, uint32_t writer_offset, Read read, unsigned type, Sync sync,
                           bool hazard, uint32_t value, bool read_first = false) {
      SCOPED_TRACE(testing::Message() << int(arch) << " store=" << int(store) << " offset="
                                      << writer_offset << " read=" << int(read) << " type=" << type
                                      << " sync=" << int(sync) << " read_first=" << read_first);
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(
          f.initialize(2, arch == rocjitsu::IsaFamily::Rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto plugin = std::make_unique<RaceDetectorPlugin>();
      auto *observer = plugin.get();
      ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      constexpr uint64_t shared = 0x0001'0000'0000'0000ULL;
      cu->set_apertures(shared, shared + 0xffff, 0, 0);
      const bool other = read == Read::OtherGroup;
      const bool interp =
          read == Read::InterpP1 || read == Read::InterpP2 || read == Read::InterpMov;
      std::array<Wavefront *, 2> waves{cu->dispatch_wf(0, 0x8000, 106, 16, 32),
                                       cu->dispatch_wf(other ? 1 : 0, 0xa000, 106, 16, 32)};
      auto *writer = waves[0];
      const unsigned reader_index = read == Read::SameWave ? 0 : 1;
      auto *reader = waves[reader_index];
      ASSERT_NE(writer, nullptr);
      ASSERT_NE(reader, nullptr);
      writer->set_lds_base(256);
      reader->set_lds_base(other ? 512 : 256);
      const unsigned allocation = interp ? 96 : 16;
      writer->set_lds_size(allocation);
      reader->set_lds_size(read == Read::OutOfBounds ? 4 : allocation);
      if (other) {
        f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, std::span(waves).first(1));
        f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 1, 32, 106, std::span(waves).last(1));
      } else {
        f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
      }
      cu->lds().write32(writer->lds_base() + 4, 0);
      cu->lds().write32(reader->lds_base() + 4, 0);
      const auto wv = writer->vgpr_alloc().base;
      cu->write_vgpr(wv, 0, writer_offset);
      cu->write_vgpr(wv + 1, 0, uint32_t(shared >> 32));
      cu->write_vgpr(wv + 2, 0, word);
      const auto rv = reader->vgpr_alloc().base;
      for (unsigned lane : {0u, 2u, 4u}) {
        cu->write_vgpr(rv + 1, lane, 4);
        cu->write_vgpr(rv + 9, lane, sentinel);
        cu->write_vgpr(rv + 15, lane, sentinel);
      }
      const auto issue = [&](unsigned who, const auto &words, uint64_t exec) {
        auto *wave = waves[who];
        waves[1 - who]->set_runtime_suspended(true);
        wave->set_runtime_suspended(false);
        wave->set_exec(exec);
        const uint64_t pc = wave->pc + 0x100;
        wave->pc = pc;
        f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), sizeof(words), pc);
        for (unsigned tick = 0; tick < 32 && wave->pc == pc; ++tick) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wave->pc, pc + sizeof(words));
      };
      const auto write = [&] {
        writer->set_m0(16);
        if (store == Store::Flat) {
          ASSERT_NO_FATAL_FAILURE(issue(
              0, rdna1::build_flat(rdna1::kFlatStoreDword, {.addr = 0, .data = 2, .saddr = 125}),
              1));
        } else {
          ASSERT_NO_FATAL_FAILURE(
              issue(0,
                    rdna1::build_ds(store == Store::Byte ? rdna1::kDsWriteB8 : rdna1::kDsWriteB32,
                                    {.addr = 0, .data0 = 2}),
                    1));
        }
      };
      const auto synchronize = [&](unsigned wave) {
        if (sync == Sync::Lgkm || sync == Sync::LgkmBarrier) {
          ASSERT_NO_FATAL_FAILURE(issue(wave, std::array{legacy_wait_word(arch, 63, 0)}, 1));
        }
        if (sync == Sync::Barrier || sync == Sync::LgkmBarrier) {
          report_workgroup_barrier(*f.plugin_group_, waves);
        }
      };
      if (!read_first) {
        ASSERT_NO_FATAL_FAILURE(write());
        ASSERT_NO_FATAL_FAILURE(synchronize(0));
      }
      auto &state = *static_cast<RaceWavefrontState *>(reader->plugin_state(observer->slot_index()))
                         ->race_state;
      const auto prior_events = state.getWaveMemoryEvents();
      const auto before = sink.str().size();
      const uint64_t exec = read == Read::Empty ? 0 : 0x14;
      reader->set_m0((type << 16) | 4);
      const auto mov = rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 254, .vdst = 9});
      if (interp) {
        reader->set_m0(1u << 16); // The two active quads use separate primitive coefficient blocks.
        const uint8_t op = read == Read::InterpP1 ? 0 : read == Read::InterpP2 ? 1 : 2;
        ASSERT_NO_FATAL_FAILURE(
            issue(reader_index, rdna1::build_vintrp(op, {.vsrc = 2, .vdst = 9}), exec));
      } else if (read == Read::Ds) {
        ASSERT_NO_FATAL_FAILURE(
            issue(reader_index, rdna1::build_ds(rdna1::kDsReadB32, {.addr = 1, .vdst = 9}), exec));
      } else if (read == Read::Invalid) {
        auto inst = Decoder::create(arch)->decode_window(mov);
        ASSERT_TRUE(inst.succeeded());
        reader->set_exec(exec);
        f.plugin_group_->onAmdgpuBeforeExecuteInstruction(reader->pc, *inst.value(), *reader);
        ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *reader).failed());
        EXPECT_EQ(reader->instruction_execution_error(),
                  InstructionExecutionError::UnsupportedOperandValue);
      } else if (read == Read::SuppressedPair) {
        // v_cvt_f64_u32 v[15:16], lds_direct exceeds the 16 allocated VGPRs.
        ASSERT_NO_FATAL_FAILURE(
            issue(reader_index,
                  rdna1::build_vop1(rdna1::kVCvtF64U32Vop1, {.src0 = 254, .vdst = 15}), exec));
        EXPECT_EQ(cu->read_vgpr_storage(rv + 15, 2), sentinel);
      } else if (read == Read::First) {
        ASSERT_NO_FATAL_FAILURE(issue(
            reader_index,
            rdna1::build_vop1(rdna1::kVReadfirstlaneB32Vop1, {.src0 = 254, .vdst = 9}), exec));
        EXPECT_EQ(cu->read_sgpr(reader->sgpr_alloc().base + 9), value);
      } else {
        ASSERT_NO_FATAL_FAILURE(issue(reader_index, mov, exec));
      }
      const auto read_report = sink.str().substr(before);
      EXPECT_EQ(read_report.find("type=LDS access=read") != std::string::npos,
                !read_first && hazard)
          << read_report;
      if (read != Read::Ds) {
        EXPECT_EQ(state.getWaveMemoryEvents(), prior_events);
        EXPECT_EQ(reader->wait_counters().lgkmcnt, 0u);
        EXPECT_EQ(reader->wait_counters().vmcnt, 0u);
      }
      for (unsigned lane : {0u, 2u, 4u}) {
        if (interp || read == Read::Invalid) {
          continue; // Interpolation values depend on the coefficients for each primitive.
        }
        const bool writes_v9 = read != Read::First && read != Read::SuppressedPair;
        EXPECT_EQ(cu->read_vgpr_storage(rv + 9, lane),
                  writes_v9 && (exec & (1u << lane)) ? value : sentinel);
      }
      if (read_first) {
        ASSERT_NO_FATAL_FAILURE(synchronize(reader_index));
        const auto output = sink.str().size();
        ASSERT_NO_FATAL_FAILURE(write());
        const auto write_report = sink.str().substr(output);
        EXPECT_EQ(write_report.find("type=LDS access=write") != std::string::npos, hazard)
            << write_report;
        if (hazard && read != Read::Ds) {
          EXPECT_NE(write_report.find("  Conflict: read from LDS at PC "), std::string::npos)
              << write_report;
          EXPECT_EQ(write_report.find("pending counters"), std::string::npos) << write_report;
        }
      }
      for (auto *wave : waves) {
        wave->halt();
      }
    };
    for (const auto &[read, first, last] : {std::tuple{Read::InterpP1, 0u, 4u},
                                            {Read::InterpP2, 32u, 32u},
                                            {Read::InterpMov, 0u, 0u}}) {
      for (uint32_t offset : {first, last + 48}) {
        ASSERT_NO_FATAL_FAILURE(check(Store::Ds, offset, read, 0, Sync::None, true, 0));
        ASSERT_NO_FATAL_FAILURE(check(Store::Ds, offset, read, 0, Sync::LgkmBarrier, false, 0));
      }
      ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 44, read, 0, Sync::None, false, 0));
    }
    for (auto store : {Store::Flat, Store::Ds}) {
      for (auto read : {Read::Mov, Read::Ds}) {
        ASSERT_NO_FATAL_FAILURE(check(store, 4, read, 2, Sync::None, true, word));
        ASSERT_NO_FATAL_FAILURE(check(store, 4, read, 2, Sync::Lgkm, true, word));
        ASSERT_NO_FATAL_FAILURE(check(store, 4, read, 2, Sync::LgkmBarrier, false, word));
        ASSERT_NO_FATAL_FAILURE(check(store, 4, read, 2, Sync::None, true, 0, true));
        ASSERT_NO_FATAL_FAILURE(check(store, 4, read, 2, Sync::Lgkm, true, 0, true));
        // A VALU read has completed when it returns; a native DS read still needs its wait.
        ASSERT_NO_FATAL_FAILURE(check(store, 4, read, 2, Sync::Barrier, read == Read::Ds, 0, true));
        ASSERT_NO_FATAL_FAILURE(check(store, 4, read, 2, Sync::LgkmBarrier, false, 0, true));
      }
    }
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::SameWave, 2, Sync::None, false, 0, true));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 0, Read::Mov, 2, Sync::None, false, 0, true));
    ASSERT_NO_FATAL_FAILURE(check(Store::Byte, 5, Read::Mov, 4, Sync::None, false, 0, true));
    ASSERT_NO_FATAL_FAILURE(check(Store::Byte, 5, Read::Mov, 5, Sync::None, true, 0, true));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::Empty, 2, Sync::None, false, sentinel, true));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::OutOfBounds, 2, Sync::None, false, 0, true));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::SameWave, 2, Sync::None, true, word));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::SameWave, 2, Sync::Lgkm, false, word));
    ASSERT_NO_FATAL_FAILURE(check(Store::Flat, 0, Read::Mov, 2, Sync::Lgkm, false, 0));
    ASSERT_NO_FATAL_FAILURE(check(Store::Flat, 4, Read::OtherGroup, 2, Sync::Lgkm, false, 0));
    ASSERT_NO_FATAL_FAILURE(check(Store::Flat, 4, Read::First, 2, Sync::Lgkm, true, word));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::Empty, 2, Sync::None, false, sentinel));
    ASSERT_NO_FATAL_FAILURE(
        check(Store::Ds, 4, Read::SuppressedPair, 2, Sync::None, false, sentinel));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::Invalid, 3, Sync::None, false, sentinel));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::OutOfBounds, 2, Sync::None, false, 0));
    ASSERT_NO_FATAL_FAILURE(check(Store::Ds, 4, Read::Mov, 4, Sync::Lgkm, true, 0xffffff80u));
    // A writer at byte 5 overlaps a halfword beginning at 4, but not its low byte.
    ASSERT_NO_FATAL_FAILURE(check(Store::Byte, 5, Read::Mov, 0, Sync::Lgkm, false, 0));
    ASSERT_NO_FATAL_FAILURE(check(Store::Byte, 5, Read::Mov, 1, Sync::Lgkm, true, 0x8000));
    ASSERT_NO_FATAL_FAILURE(check(Store::Byte, 5, Read::Mov, 5, Sync::Lgkm, true, 0xffff8000u));
  }
}

TEST(RaceDetectorPluginTest, Gfx10SharedFlatClampsCompleteLaneTransfersAtTheWorkgroupEnd) {
  enum class Action { Load, Store, Add, AddReturn };
  struct Form {
    uint16_t opcode;
    Action action;
    unsigned words;
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const bool rdna1 = arch == rocjitsu::IsaFamily::Rdna1;
    const unsigned size = rdna1 ? 512 : 1024;
    const auto check = [&](Form form, unsigned offset, bool mixed) {
      SCOPED_TRACE(testing::Message() << int(arch) << "/" << form.opcode << "/" << int(form.action)
                                      << "/" << offset << "/" << mixed);
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(1, rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto observer = std::make_unique<MemoryObservationPlugin>();
      const auto *observed = observer.get();
      ASSERT_TRUE(f.plugin_group_->add(std::move(observer)));
      auto race = std::make_unique<RaceDetectorPlugin>();
      const auto *plugin = race.get();
      ASSERT_TRUE(f.plugin_group_->add(std::move(race)));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      constexpr uint64_t shared = uint64_t{1} << 48, global = 0x5000;
      cu->set_apertures(shared, shared + 0xffff, 0, 0);
      ASSERT_EQ(cu->allocate_lds(size), 0u);
      const unsigned base = cu->allocate_lds(size);
      ASSERT_EQ(base, size);
      auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
      ASSERT_NE(wave, nullptr);
      wave->set_lds_base(base);
      wave->set_lds_size(size);
      wave->set_m0(size);
      const uint64_t exec = mixed ? 5 : 1;
      wave->set_exec(exec);
      std::array<Wavefront *, 1> waves{wave};
      f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
      constexpr uint32_t initial = 0x11111111u, canary = 0xccccccccu;
      auto &lds = wave->lds();
      const auto vb = wave->vgpr_alloc().base;
      ASSERT_GT(lds.size_bytes(), base + size + 32);
      for (unsigned address = base + size - 32; address < base + size + 32; address += 4) {
        lds.write32(address, initial);
      }
      for (unsigned word = 0; word < 4; ++word) {
        f.mem->write32(global + 4 * word, initial);
      }
      const auto data = [](unsigned word) { return word == 1 ? 0u : 3u + word; };
      for (unsigned lane : {0u, 1u, 2u}) {
        // The masked lane points to an unrelated in-bounds LDS word.
        const uint64_t address = lane == 0 ? shared + offset : lane == 1 ? shared + 16 : global;
        cu->write_vgpr(vb, lane, uint32_t(address));
        cu->write_vgpr(vb + 1, lane, address >> 32);
        for (unsigned word = 0; word < form.words; ++word) {
          cu->write_vgpr(vb + 4 + word, lane, data(word));
          cu->write_vgpr(vb + 8 + word, lane, canary);
        }
      }
      const auto issue = [&](const auto &words) {
        auto pc = wave->pc + 0x100;
        wave->pc = pc;
        f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, pc);
        for (unsigned tick = 0; tick < 32 && wave->pc == pc; ++tick) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wave->pc, pc + 4 * words.size());
      };
      const bool atomic = form.action == Action::Add || form.action == Action::AddReturn;
      const bool returns = form.action == Action::Load || form.action == Action::AddReturn;
      ASSERT_NO_FATAL_FAILURE(
          issue(rdna1::build_flat(form.opcode, {.glc = uint8_t(form.action == Action::AddReturn),
                                                .addr = 0,
                                                .data = 4,
                                                .saddr = 125,
                                                .vdst = 8})));
      const unsigned width = 4 * form.words;
      const bool fits = offset + width <= size;
      ASSERT_EQ(observed->accesses.size(), 1u);
      const auto &access = observed->accesses.front();
      EXPECT_EQ(access.request_lane_mask, exec);
      EXPECT_EQ(access.flat_local_lane_mask, 1u);
      EXPECT_EQ(access.flat_local_oob_lane_mask, fits ? 0u : 1u);
      const auto vm = returns ? WaitCounterType::VMCNT : WaitCounterType::VSCNT;
      EXPECT_EQ(std::ranges::count(access.issued_counters, vm), 1);
      EXPECT_EQ(std::ranges::count(access.issued_counters, WaitCounterType::LGKMCNT), 1);
      auto &state =
          *static_cast<RaceWavefrontState *>(wave->plugin_state(plugin->slot_index()))->race_state;
      const auto &events = state.getWaveMemoryEvents();
      const auto &registry = state.getDetector()->events();
      unsigned lds_bytes = 0;
      for (auto id : events) {
        for (const auto &interval : registry.ldsIntervals(id)) {
          EXPECT_EQ(interval.start, int(base + offset));
          EXPECT_EQ(interval.end, int(base + offset + width));
          lds_bytes += interval.end - interval.start;
        }
      }
      EXPECT_EQ(lds_bytes, fits ? width : 0u);
      for (unsigned word = 0; word < form.words; ++word) {
        const uint32_t result = form.action == Action::Load ? initial
                                : atomic                    ? initial + data(word)
                                                            : data(word);
        EXPECT_EQ(lds.read32(base + offset + 4 * word), fits ? result : initial);
        EXPECT_EQ(f.mem->read32(global + 4 * word), mixed ? result : initial);
        EXPECT_EQ(cu->read_vgpr_storage(vb + 8 + word, 0),
                  returns ? (fits ? initial : 0u) : canary);
        EXPECT_EQ(cu->read_vgpr_storage(vb + 8 + word, 1), canary);
        EXPECT_EQ(cu->read_vgpr_storage(vb + 8 + word, 2), returns && mixed ? initial : canary);
      }
      if (returns) {
        wave->set_exec(1);
        // An LDS lane that returns zero still waits on its LDS counter.
        ASSERT_NO_FATAL_FAILURE(
            issue(std::array{legacy_wait_word(arch, mixed ? 0 : 63, mixed ? 63 : 0)}));
        for (bool waited : {false, true}) {
          if (waited) {
            ASSERT_NO_FATAL_FAILURE(issue(std::array{legacy_wait_word(arch, 0, 0)}));
          }
          const auto output = sink.str().size();
          const auto warnings = cu->memory_wait_diagnostic_count();
          ASSERT_NO_FATAL_FAILURE(
              issue(rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 264, .vdst = 14})));
          const bool pending = mixed && !waited;
          EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, pending);
          EXPECT_EQ(sink.str().find("type=VGPR access=read reg=8 ", output) != std::string::npos,
                    pending);
        }
        EXPECT_TRUE(state.getWaveMemoryEvents().empty());
      }
      wave->halt();
    };
    for (auto form : {Form{rdna1::kFlatLoadDword, Action::Load, 1},
                      Form{rdna1::kFlatStoreDword, Action::Store, 1},
                      Form{rdna1::kFlatLoadDwordx4Flat, Action::Load, 4},
                      Form{rdna1::kFlatStoreDwordx4Flat, Action::Store, 4},
                      Form{rdna1::kFlatAtomicAdd, Action::Add, 1},
                      Form{rdna1::kFlatAtomicAdd, Action::AddReturn, 1},
                      Form{rdna1::kFlatAtomicAddX2Flat, Action::Add, 2},
                      Form{rdna1::kFlatAtomicAddX2Flat, Action::AddReturn, 2}}) {
      for (bool mixed : {false, true}) {
        for (unsigned offset : {size - 4 * form.words, size - (form.words == 1 ? 2 : 4), size}) {
          ASSERT_NO_FATAL_FAILURE(check(form, offset, mixed));
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10BufferToLdsChecksDestinationBeforeRequestingSource) {
  class SourcePages final : public AddressSpaceTranslator {
  public:
    explicit SourcePages(uint32_t readable) : readable_(readable) {}
    VmTranslationResult translate(uint64_t addr, size_t bytes, VmAccessKind access) const override {
      if (access == VmAccessKind::Read && addr >= 0x10000 && addr < 0x18000) {
        const auto bit = uint32_t{1} << ((addr - 0x10000) / 4096);
        seen |= bit;
        if (!(readable_ & bit)) {
          return {.outcome = VmAccessOutcome::Faulted, .translation = {}};
        }
      }
      return IdentityAddressSpaceTranslator{}.translate(addr, bytes, access);
    }
    mutable uint32_t seen = 0;

  private:
    uint32_t readable_;
  };
  struct Case {
    unsigned bytes_to_end;
    uint32_t exec, requests;
    bool bad_source = false;
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const bool rdna1 = arch == rocjitsu::IsaFamily::Rdna1;
    const unsigned size = rdna1 ? 512 : 1024;
    for (auto op : {rdna1::kBufferLoadDword, rdna1::kBufferLoadUbyte, rdna1::kBufferLoadSbyte,
                    rdna1::kBufferLoadFormatX}) {
      // Lane 1 is inactive in the sparse case. The last lane of each nonempty request mask
      // reaches the final DWORD, and a byte load still needs four bytes at its LDS destination.
      for (auto test : {Case{12, 0xd, 5}, Case{4, 3, 1}, Case{0, 3, 0}, Case{2, 3, 0},
                        Case{12, 0xd, 4, true}}) {
        SCOPED_TRACE(testing::Message() << int(arch) << "/" << op << "/" << test.bytes_to_end << "/"
                                        << test.exec << "/" << test.bad_source);
        PluginFixture f;
        ASSERT_NO_FATAL_FAILURE(f.initialize(1, rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
        PluginSinkConfig sinks;
        sinks.emplace<StringSink>();
        f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
        auto observer = std::make_unique<MemoryObservationPlugin>();
        auto *observed = observer.get();
        ASSERT_TRUE(f.plugin_group_->add(std::move(observer)));
        auto race = std::make_unique<RaceDetectorPlugin>();
        auto *plugin = race.get();
        ASSERT_TRUE(f.plugin_group_->add(std::move(race)));
        f.soc->set_plugin_group(f.plugin_group_);
        f.plugin_group_->onInit();
        auto *cu = f.cu();
        ASSERT_EQ(cu->allocate_lds(size), 0u);
        const auto base = cu->allocate_lds(size);
        ASSERT_EQ(base, size);
        auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
        ASSERT_NE(wave, nullptr);
        GpuVm vm;
        auto pages = std::make_shared<SourcePages>(test.requests);
        auto space =
            vm.register_address_space(5, pages, std::make_shared<GpuMemoryPhysicalAccess>(*f.mem));
        cu->set_gpu_vm(&vm);
        wave->set_address_space(space);
        wave->set_process_id(5);
        const unsigned start = size - test.bytes_to_end;
        constexpr unsigned imm = 4;
        wave->set_lds_base(base);
        wave->set_lds_size(size);
        wave->set_m0(0xabcd0000 | (start - imm));
        wave->set_exec(test.exec);
        std::array<Wavefront *, 1> waves{wave};
        f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
        const auto sb = wave->sgpr_alloc().base, vb = wave->vgpr_alloc().base;
        cu->write_sgpr(sb, 0x10000);
        cu->write_sgpr(sb + 1, 0);
        cu->write_sgpr(sb + 2, 0x6000);
        cu->write_sgpr(sb + 3, (3u << 28) | (20u << 12) | 4); // 32_UINT, select X.
        std::array<uint32_t, 8> expected;
        expected.fill(0xcccccccc);
        for (unsigned i = 0; i < expected.size(); ++i) {
          wave->lds().write32(base + size - 16 + 4 * i, expected[i]);
        }
        for (unsigned lane = 0; lane < 4; ++lane) {
          const auto page = lane == 0 && test.bad_source ? 7 : lane;
          cu->write_vgpr(vb, lane, 4096 * page);
          const uint32_t value = 0x66554480u + lane;
          f.mem->write32(0x10000 + 4096 * page + imm, value);
          if (test.requests & (1u << lane)) {
            const uint32_t result = op == rdna1::kBufferLoadSbyte   ? (0xffffff00u | (value & 0xff))
                                    : op == rdna1::kBufferLoadUbyte ? (value & 0xff)
                                                                    : value;
            expected[(start + 4 * lane - (size - 16)) / 4] = result;
          }
        }
        const auto words = rdna1::build_mubuf(
            op, {.offset = imm, .offen = 1, .lds = 1, .vaddr = 0, .vdata = 8, .soffset = 128});
        const auto pc = wave->pc;
        f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), sizeof(words), pc);
        ASSERT_TRUE(cu->step());
        EXPECT_EQ(wave->pc, pc + sizeof(words));
        EXPECT_EQ(pages->seen, test.requests);
        ASSERT_EQ(observed->accesses.size(), 1u);
        const auto &access = observed->accesses.front();
        EXPECT_TRUE(access.lds_destination);
        EXPECT_EQ(access.active_lane_mask, test.exec);
        EXPECT_EQ(access.request_lane_mask, test.requests);
        EXPECT_EQ(access.valid_lane_mask, test.requests);
        EXPECT_EQ(access.issued_counters, std::vector{WaitCounterType::VMCNT});
        auto &state = *static_cast<RaceWavefrontState *>(wave->plugin_state(plugin->slot_index()))
                           ->race_state;
        const auto &events = state.getWaveMemoryEvents();
        ASSERT_EQ(events.size(), test.requests ? 1u : 0u);
        const auto &registry = state.getDetector()->events();
        const IntervalSet empty;
        const auto &intervals = events.empty() ? empty : registry.ldsIntervals(events.front());
        if (test.requests) {
          EXPECT_EQ(registry.pendingCounterIncrement(events.front(), WaitCounterType::VMCNT), 1);
        }
        for (unsigned i = 0; i < expected.size(); ++i) {
          const unsigned addr = base + size - 16 + 4 * i;
          EXPECT_EQ(wave->lds().read32(addr), expected[i]);
          for (unsigned byte = 0; byte < 4; ++byte) {
            EXPECT_EQ(intervals.firstOverlap(addr + byte, addr + byte + 1).has_value(),
                      expected[i] != 0xcccccccc);
          }
        }
        wave->set_address_space({});
        cu->set_gpu_vm(nullptr);
        wave->halt();
      }
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10PairedDsUsesOneAccessAndOnlyData0ForEqualOffsets) {
  enum class Op { Read, Write, Exchange };
  struct Form {
    uint16_t read, write, exchange;
    unsigned width, stride;
  };
  const std::array forms{
      Form{rdna1::kDsRead2B32, rdna1::kDsWrite2B32, rdna1::kDsWrxchg2RtnB32, 1, 4},
      Form{rdna1::kDsRead2B64, rdna1::kDsWrite2B64, rdna1::kDsWrxchg2RtnB64, 2, 8},
      Form{rdna1::kDsRead2st64B32, rdna1::kDsWrite2st64B32, rdna1::kDsWrxchg2st64RtnB32, 1, 256},
      Form{rdna1::kDsRead2st64B64, rdna1::kDsWrite2st64B64, rdna1::kDsWrxchg2st64RtnB64, 2, 512}};
  for (const auto arch : {"rdna1", "rdna2"}) {
    for (const auto &form : forms) {
      for (const auto op : {Op::Read, Op::Write, Op::Exchange}) {
        for (const auto &[equal, data1] :
             std::array<std::pair<bool, unsigned>, 3>{{{false, 4}, {true, 4}, {true, 16}}}) {
          if (op == Op::Read && data1 != 4) {
            continue;
          }
          SCOPED_TRACE(testing::Message() << arch << "/" << form.write << "/" << int(op)
                                          << " equal=" << equal << " data1=" << data1);
          PluginFixture f;
          ASSERT_NO_FATAL_FAILURE(f.initialize(1, arch, 32, 106, 32));
          PluginSinkConfig sinks;
          auto &sink = sinks.emplace<StringSink>();
          f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
          auto memory = std::make_unique<MemoryObservationPlugin>();
          auto *observed = memory.get();
          ASSERT_TRUE(f.plugin_group_->add(std::move(memory)));
          ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
          f.soc->set_plugin_group(f.plugin_group_);
          f.plugin_group_->onInit();
          auto *cu = f.cu();
          auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
          ASSERT_NE(wave, nullptr);
          const uint32_t lds = 1024, base = 32, source = 832;
          wave->set_lds_base(lds);
          wave->set_lds_size(1024);
          wave->set_m0(1024);
          wave->set_exec(1);
          std::array<Wavefront *, 1> waves{wave};
          f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
          const auto vb = wave->vgpr_alloc().base;
          cu->write_vgpr(vb, 0, base);
          cu->write_vgpr(vb + 12, 0, source);
          for (unsigned i = 0; i < form.width; ++i) {
            wave->lds().write32(lds + base + form.stride + 4 * i, 11 + i);
            wave->lds().write32(lds + base + 4 * i, 21 + i);
            wave->lds().write32(lds + source + 4 * i, 41 + i);
            cu->write_vgpr(vb + 2 + i, 0, 31 + i);
          }
          const auto producer = rdna1::build_ds(
              form.width == 1 ? rdna1::kDsReadB32 : rdna1::kDsReadB64, {.addr = 12, .vdst = 4});
          const auto pair = rdna1::build_ds(op == Op::Read    ? form.read
                                            : op == Op::Write ? form.write
                                                              : form.exchange,
                                            {.offset0 = 1,
                                             .offset1 = uint8_t(equal),
                                             .addr = 0,
                                             .data0 = 2,
                                             .data1 = uint8_t(data1),
                                             .vdst = 8});
          const uint32_t code[] = {producer[0], producer[1], pair[0], pair[1], S_ENDPGM};
          f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), wave->pc);
          ASSERT_TRUE(cu->step());
          ASSERT_EQ(wave->pc, 0x8008u);
          const auto warnings = cu->memory_wait_diagnostic_count();
          const auto output = sink.str().size();
          ASSERT_TRUE(cu->step());
          ASSERT_EQ(wave->pc, 0x8010u);
          const bool reads_pending_data1 = op != Op::Read && !equal;
          EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, reads_pending_data1);
          EXPECT_EQ(sink.str().find("type=VGPR access=read reg=4 ", output) != std::string::npos,
                    reads_pending_data1);
          ASSERT_EQ(observed->accesses.size(), 2u);
          const auto &access = observed->accesses.back();
          EXPECT_EQ(access.request_lane_mask, 1u);
          ASSERT_EQ(access.issued_counters.size(), 1u);
          EXPECT_EQ(access.issued_counters.front(), WaitCounterType::LGKMCNT);
          EXPECT_EQ(access.secondary_addresses.empty(), equal);
          if (!access.secondary_addresses.empty()) {
            EXPECT_EQ(access.secondary_addresses[0], lds + base);
          }
          for (unsigned i = 0; i < form.width; ++i) {
            EXPECT_EQ(wave->lds().read32(lds + base + form.stride + 4 * i),
                      (op == Op::Read ? 11 : 31) + i);
            EXPECT_EQ(wave->lds().read32(lds + base + 4 * i),
                      (equal || op == Op::Read ? 21 : 41) + i);
            if (op != Op::Write) {
              EXPECT_EQ(cu->read_vgpr_storage(vb + 8 + i, 0), 11 + i);
              EXPECT_EQ(cu->read_vgpr_storage(vb + 8 + form.width + i, 0), (equal ? 11 : 21) + i);
            }
          }
          wave->halt();
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, IndexedDsReportsOnlyExecutedWorkgroupLdsBytes) {
  enum class Access { Read, Write, Add, AddReturn };
  struct Form {
    uint16_t opcode;
    Access access;
    uint8_t words;
    bool dual = false;
  };
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const bool gfx1010 = arch == rocjitsu::IsaFamily::Rdna1;
    const uint32_t size = gfx1010 ? 512 : 1024;
    const auto check = [&](Form form, uint32_t offset, bool reverse, unsigned probe) {
      SCOPED_TRACE(testing::Message() << int(arch) << "/" << form.opcode << "/" << offset << "/"
                                      << reverse << "/" << probe);
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(2, gfx1010 ? "rdna1" : "rdna2", 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto race = std::make_unique<RaceDetectorPlugin>();
      const auto *plugin = race.get();
      ASSERT_TRUE(f.plugin_group_->add(std::move(race)));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      const uint32_t base = size;
      std::array<Wavefront *, 2> waves{cu->dispatch_wf(0, 0x8000, 106, 16, 32),
                                       cu->dispatch_wf(0, 0xa000, 106, 16, 32)};
      const uint8_t first = form.dual && reverse ? 1 : 0;
      const uint8_t second = form.dual && !reverse ? 1 : 0;
      const unsigned width = form.words * 4;
      const std::array<uint32_t, 2> addresses{offset + first * width, offset + second * width};
      for (unsigned who = 0; who < waves.size(); ++who) {
        auto *wave = waves[who];
        ASSERT_NE(wave, nullptr);
        wave->set_lds_base(base);
        wave->set_lds_size(size);
        wave->set_m0(size);
        wave->set_exec(1);
        const auto vb = wave->vgpr_alloc().base;
        cu->write_vgpr(vb, 0, who ? addresses[probe] : offset);
        for (unsigned i = 2; i < 12; ++i) {
          cu->write_vgpr(vb + i, 0, i < 8 ? i + 1 : 0xaaaaaaaa);
        }
      }
      auto &lds = waves[0]->lds();
      ASSERT_GT(lds.size_bytes(), base + size + 32);
      for (uint32_t p = base + size - 32; p < base + size + 32; p += 4) {
        lds.write32(p, 41);
      }
      f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
      const auto issue = [&](unsigned who, const auto &words) {
        waves[1 - who]->set_runtime_suspended(true);
        auto *wave = waves[who];
        wave->set_runtime_suspended(false);
        const uint64_t pc = wave->pc + 0x100;
        wave->pc = pc;
        f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, pc);
        for (unsigned tick = 0; tick < 32 && wave->pc == pc; ++tick) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wave->pc, pc + words.size() * 4);
      };
      ASSERT_NO_FATAL_FAILURE(issue(0, rdna1::build_ds(form.opcode, {.offset0 = first,
                                                                     .offset1 = second,
                                                                     .addr = 0,
                                                                     .data0 = 2,
                                                                     .data1 = 6,
                                                                     .vdst = 8})));
      auto &state = *static_cast<RaceWavefrontState *>(waves[0]->plugin_state(plugin->slot_index()))
                         ->race_state;
      const auto &events = state.getWaveMemoryEvents();
      const bool write = form.access != Access::Read;
      const bool returns = form.access == Access::Read || form.access == Access::AddReturn;
      const auto executes = [&](unsigned part) { return addresses[part] + width <= size; };
      const unsigned parts = form.dual ? 2 : 1;
      const bool tracked = executes(0) || (form.dual && executes(1));
      ASSERT_EQ(events.size(), unsigned(tracked));
      const auto &registry = state.getDetector()->events();
      const IntervalSet empty;
      const auto &intervals = events.empty() ? empty : registry.ldsIntervals(events.front());
      EXPECT_EQ(waves[0]->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Ds), 1u);
      if (tracked) {
        EXPECT_EQ(registry.pendingCounterIncrement(events.front(), WaitCounterType::LGKMCNT), 1);
      }
      for (unsigned part = 0; part < parts; ++part) {
        const uint32_t address = base + addresses[part];
        for (unsigned i = 0; i < width; ++i) {
          EXPECT_EQ(intervals.firstOverlap(address + i, address + i + 1).has_value(),
                    executes(part));
        }
        for (unsigned i = 0; i < form.words; ++i) {
          const uint32_t operand = (part ? 7u : 3u) + i;
          const uint32_t stored = form.access == Access::Write ? operand : 41 + operand;
          EXPECT_EQ(lds.read32(address + 4 * i), write && executes(part) ? stored : 41u);
          if (returns) {
            EXPECT_EQ(
                cu->read_vgpr_storage(waves[0]->vgpr_alloc().base + 8 + part * form.words + i, 0),
                executes(part) ? 41u : 0u);
          }
        }
      }
      const auto before = sink.str().size();
      ASSERT_NO_FATAL_FAILURE(
          issue(1, rdna1::build_ds(write ? rdna1::kDsReadB32 : rdna1::kDsWriteB32,
                                   {.addr = 0, .data0 = 2, .vdst = 12})));
      EXPECT_EQ(sink.str().find("type=LDS ", before) != std::string::npos, executes(probe));
      if (write) {
        EXPECT_EQ(cu->read_vgpr_storage(waves[1]->vgpr_alloc().base + 12, 0),
                  addresses[probe] + 4 > size ? 0u : lds.read32(base + addresses[probe]));
      }
      if (returns && !executes(probe)) {
        const auto read = rdna1::build_vop1(
            rdna1::kVMovB32Vop1, {.src0 = uint16_t(264 + probe * form.words), .vdst = 14});
        for (const uint8_t lgkm : {1u, 0u}) {
          ASSERT_NO_FATAL_FAILURE(issue(0, std::array{legacy_wait_word(arch, 63, lgkm)}));
          const auto warnings = cu->memory_wait_diagnostic_count();
          const auto output = sink.str().size();
          ASSERT_NO_FATAL_FAILURE(issue(0, read));
          EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, lgkm == 1);
          EXPECT_EQ(sink.str().find("type=VGPR access=read", output) != std::string::npos,
                    lgkm == 1);
        }
      }
      for (auto *wave : waves) {
        wave->halt();
      }
    };
    for (const Form form :
         {Form{rdna1::kDsReadB32, Access::Read, 1}, Form{rdna1::kDsWriteB32, Access::Write, 1},
          Form{rdna1::kDsAddRtnU32, Access::AddReturn, 1}, Form{rdna1::kDsAddU32, Access::Add, 1},
          Form{rdna1::kDsReadB128, Access::Read, 4}, Form{rdna1::kDsWriteB128, Access::Write, 4}}) {
      ASSERT_NO_FATAL_FAILURE(check(form, size - 4 * form.words, false, 0));
      ASSERT_NO_FATAL_FAILURE(check(form, size, false, 0));
      if (form.words > 1) {
        ASSERT_NO_FATAL_FAILURE(check(form, size - 4, false, 0));
      }
    }
    for (const Form form : {Form{rdna1::kDsRead2B32, Access::Read, 1, true},
                            Form{rdna1::kDsWrite2B64, Access::Write, 2, true}}) {
      for (const bool reverse : {false, true}) {
        for (const unsigned probe : {0u, 1u}) {
          ASSERT_NO_FATAL_FAILURE(check(form, size - 8 * form.words, reverse, probe));
          ASSERT_NO_FATAL_FAILURE(check(form, size - (form.words == 1 ? 4 : 12), reverse, probe));
        }
      }
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10FlatLdsBytesAndReturnedRegistersHaveIndependentWaits) {
  enum class Op { FlatRead, FlatWrite, FlatAdd, DsRead, DsWrite, DsAdd, DsAdd64, Direct };
  enum class Wait { None, Vm, Ds, Both, DsOne, DsOneWithYounger };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const auto check = [&](Op first, Op next, Wait wait, bool peer = false, bool barrier = false,
                           bool overlap = true, uint64_t flat_exec = 5) {
      SCOPED_TRACE(testing::Message() << int(arch) << "/" << int(first) << "/" << int(next) << "/"
                                      << int(wait) << " peer=" << peer << " barrier=" << barrier
                                      << " overlap=" << overlap << " exec=" << flat_exec);
      PluginFixture f;
      ASSERT_NO_FATAL_FAILURE(
          f.initialize(2, arch == rocjitsu::IsaFamily::Rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto plugin = std::make_unique<RaceDetectorPlugin>();
      ASSERT_TRUE(plugin->initialize(R"({"lds_waw":true})").succeeded());
      ASSERT_TRUE(f.plugin_group_->add(std::move(plugin)));
      f.soc->set_plugin_group(f.plugin_group_);
      f.plugin_group_->onInit();
      auto *cu = f.cu();
      constexpr uint64_t shared = 0x0001'0000'0000'0000ULL;
      cu->set_apertures(shared, shared + 0xffff, 0, 0);
      std::array<Wavefront *, 2> waves{cu->dispatch_wf(0, 0x8000, 106, 16, 32),
                                       cu->dispatch_wf(0, 0xa000, 106, 16, 32)};
      for (auto *wave : waves) {
        ASSERT_NE(wave, nullptr);
        wave->set_lds_size(256);
        const auto vb = wave->vgpr_alloc().base;
        for (unsigned lane = 0; lane < 3; ++lane) {
          // Lane 0 accesses LDS byte 4. Lane 2 is global. Inactive lane 1 points to LDS byte 0.
          uint64_t address = lane == 2 ? 0x5000 : shared + (lane == 0 ? 4 : 0);
          cu->write_vgpr(vb, lane, uint32_t(address));
          cu->write_vgpr(vb + 1, lane, address >> 32);
          cu->write_vgpr(vb + 4, lane, overlap ? 4 : 0);
          cu->write_vgpr(vb + 5, lane, 99);
          cu->write_vgpr(vb + 6, lane, 0);
        }
        const auto sb = wave->sgpr_alloc().base;
        cu->write_sgpr(sb, 0x5000);
        cu->write_sgpr(sb + 1, 0);
        cu->write_sgpr(sb + 2, 256);
        cu->write_sgpr(sb + 3, (3u << 28) | (20u << 12));
      }
      f.mem->write32(0x5000, 99);
      waves[0]->lds().write32(waves[0]->lds_base() + 4, 41);
      ASSERT_EQ(waves[0]->lds_base(), waves[1]->lds_base());
      f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 32, 106, waves);
      const auto issue = [&](unsigned who, const auto &words, uint64_t exec) {
        auto *wave = waves[who];
        waves[1 - who]->set_runtime_suspended(true);
        wave->set_runtime_suspended(false);
        wave->set_exec(exec);
        const uint64_t pc = wave->pc + 0x100;
        wave->pc = pc;
        f.mem->load_image(reinterpret_cast<const uint8_t *>(words.data()),
                          words.size() * sizeof(uint32_t), pc);
        for (unsigned tick = 0; tick < 32 && wave->pc == pc; ++tick) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wave->pc, pc + 4 * words.size());
      };
      const auto is_flat = [](Op op) {
        return op == Op::FlatRead || op == Op::FlatWrite || op == Op::FlatAdd;
      };
      const auto memory = [&](unsigned who, Op op, uint8_t dest) {
        waves[who]->set_m0(op == Op::Direct ? (overlap ? 4 : 0) : 256);
        if (is_flat(op)) {
          const auto opcode = op == Op::FlatRead    ? rdna1::kFlatLoadDword
                              : op == Op::FlatWrite ? rdna1::kFlatStoreDword
                                                    : rdna1::kFlatAtomicAdd;
          issue(who,
                rdna1::build_flat(
                    opcode,
                    {.glc = uint8_t(op == Op::FlatAdd), .data = 5, .saddr = 125, .vdst = dest}),
                flat_exec);
        } else if (op == Op::Direct) {
          issue(who, rdna1::build_mubuf(rdna1::kBufferLoadDword, {.lds = 1, .soffset = 128}), 1);
        } else {
          const auto opcode = op == Op::DsRead    ? rdna1::kDsReadB32
                              : op == Op::DsWrite ? rdna1::kDsWriteB32
                              : op == Op::DsAdd64 ? rdna1::kDsAddRtnU64
                                                  : rdna1::kDsAddRtnU32;
          const uint8_t addr = op == Op::DsAdd64 ? 6 : 4;
          issue(who, rdna1::build_ds(opcode, {.addr = addr, .data0 = 5, .vdst = dest}), 1);
        }
      };
      ASSERT_NO_FATAL_FAILURE(memory(0, first, 8));
      const bool returns = first == Op::FlatRead || first == Op::FlatAdd;
      if (returns && (flat_exec & 1)) {
        EXPECT_EQ(cu->read_vgpr_storage(waves[0]->vgpr_alloc().base + 8, 0), 41u);
      }
      if (wait == Wait::DsOneWithYounger) {
        ASSERT_NO_FATAL_FAILURE(
            issue(0, rdna1::build_ds(rdna1::kDsReadB32, {.addr = 4, .vdst = 12}), 0));
      }
      const bool vm = wait == Wait::Vm || wait == Wait::Both;
      const bool lgkm = wait == Wait::Ds || wait == Wait::Both;
      const bool partial = wait == Wait::DsOne || wait == Wait::DsOneWithYounger;
      const bool ds_ready = lgkm || wait == Wait::DsOneWithYounger;
      ASSERT_NO_FATAL_FAILURE(issue(0,
                                    std::array{legacy_wait_word(arch, vm ? 0 : 63,
                                                                lgkm      ? 0
                                                                : partial ? 1
                                                                          : 63)},
                                    1));
      if (first == Op::FlatWrite && vm) {
        ASSERT_NO_FATAL_FAILURE(
            issue(0, rdna1::build_sopk(rdna1::kSWaitcntVscnt, {.sdst = 125}), 1));
      }
      if (barrier) {
        report_workgroup_barrier(*f.plugin_group_, waves);
      }
      const auto before = sink.str().size();
      ASSERT_NO_FATAL_FAILURE(memory(peer ? 1 : 0, next, 9));
      const bool atomic_pair = (first == Op::FlatAdd && next == Op::DsAdd) ||
                               (first == Op::DsAdd && next == Op::FlatAdd);
      const bool lds_conflict = !atomic_pair && overlap && (flat_exec & 1) &&
                                (peer ? !(ds_ready && barrier) : next == Op::Direct && !ds_ready);
      EXPECT_EQ(sink.str().find("type=LDS ", before) != std::string::npos, lds_conflict)
          << sink.str().substr(before);
      if (lds_conflict && is_flat(first)) {
        const auto report = sink.str().substr(before);
        if (ds_ready) {
          EXPECT_NE(report.find("Wait requirements satisfied for this operation in wave 0."),
                    std::string::npos)
              << report;
          EXPECT_NE(report.find("no synchronization between waves 0 and 1"), std::string::npos)
              << report;
        } else {
          EXPECT_NE(report.find("pending counters: lgkmcnt."), std::string::npos) << report;
        }
      }
      // The plugin suppresses further reports involving an instruction already reported as racing.
      if (returns && (flat_exec & 1) && !lds_conflict) {
        const auto output = sink.str().size();
        const auto warnings = cu->memory_wait_diagnostic_count();
        ASSERT_NO_FATAL_FAILURE(
            issue(0, rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 264, .vdst = 10}), 1));
        EXPECT_EQ(sink.str().find("type=VGPR access=read reg=8 ", output) != std::string::npos,
                  !ds_ready);
        EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, !ds_ready);
      }
      for (auto *wave : waves) {
        wave->halt();
      }
    };
    ASSERT_NO_FATAL_FAILURE(check(Op::FlatAdd, Op::DsAdd, Wait::None, true));
    ASSERT_NO_FATAL_FAILURE(check(Op::DsAdd, Op::FlatAdd, Wait::None, true));
    // Matching atomics remain exempt after completion, while their LDS history
    // is still visible to the other wave without a barrier.
    ASSERT_NO_FATAL_FAILURE(check(Op::FlatAdd, Op::DsAdd, Wait::Both, true));
    ASSERT_NO_FATAL_FAILURE(check(Op::DsAdd, Op::FlatAdd, Wait::Both, true));
    // A 64-bit atomic at byte zero overlaps the DWORD at byte four without
    // denoting the same atomic element.
    ASSERT_NO_FATAL_FAILURE(check(Op::FlatAdd, Op::DsAdd64, Wait::None, true));
    ASSERT_NO_FATAL_FAILURE(check(Op::DsAdd64, Op::FlatAdd, Wait::None, true));
    for (auto [first, next] : {std::pair{Op::FlatRead, Op::DsWrite},
                               {Op::DsWrite, Op::FlatRead},
                               {Op::FlatWrite, Op::DsRead},
                               {Op::DsRead, Op::FlatWrite},
                               {Op::FlatAdd, Op::DsRead},
                               {Op::DsRead, Op::FlatAdd},
                               {Op::FlatRead, Op::DsAdd},
                               {Op::DsAdd, Op::FlatRead},
                               {Op::FlatRead, Op::Direct}}) {
      for (auto wait :
           {Wait::None, Wait::Vm, Wait::Ds, Wait::Both, Wait::DsOne, Wait::DsOneWithYounger}) {
        ASSERT_NO_FATAL_FAILURE(check(first, next, wait));
      }
      ASSERT_NO_FATAL_FAILURE(check(first, next, Wait::Ds, true));
      ASSERT_NO_FATAL_FAILURE(check(first, next, Wait::Ds, true, true));
      ASSERT_NO_FATAL_FAILURE(check(first, next, Wait::Vm, true, true));
      ASSERT_NO_FATAL_FAILURE(check(first, next, Wait::None, true, false, false));
      ASSERT_NO_FATAL_FAILURE(check(first, next, Wait::None, true, false, true, 4));
    }
  }
}

TEST(RaceDetectorPluginTest, Gfx10FlatWritebackWithIndexedLdsAndOrdinaryVmem) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    PluginFixture f;
    ASSERT_NO_FATAL_FAILURE(
        f.initialize(1, arch == rocjitsu::IsaFamily::Rdna1 ? "rdna1" : "rdna2", 32, 106, 32));
    PluginSinkConfig sinks;
    auto &sink = sinks.emplace<StringSink>();
    f.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    ASSERT_TRUE(f.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
    f.soc->set_plugin_group(f.plugin_group_);
    f.plugin_group_->onInit();

    auto *cu = f.cu();
    constexpr uint64_t shared = 0x0001'0000'0000'0000ULL;
    cu->set_apertures(shared, shared + 0xFFFF, 0, 0);
    auto *wave = cu->dispatch_wf(0, 0x8000, 106, 16, 32);
    ASSERT_NE(wave, nullptr);
    wave->set_lds_base(cu->allocate_lds(256));
    wave->set_lds_size(256);
    wave->set_m0(256);
    std::array<Wavefront *, 1> waves{wave};
    f.plugin_group_->onAmdgpuWorkgroupDispatched(1, 0, 16, 106, waves);
    const auto vb = wave->vgpr_alloc().base;
    for (unsigned lane = 0; lane < 2; ++lane) {
      const uint32_t offset = lane * 4;
      cu->write_vgpr(vb, lane, offset);
      cu->write_vgpr(vb + 1, lane, shared >> 32);
      cu->write_vgpr(vb + 4, lane, offset);
      wave->lds().write32(wave->lds_base() + offset, 41 + lane);
    }
    const auto sb = wave->sgpr_alloc().base;
    cu->write_sgpr(sb, 0x4000);
    cu->write_sgpr(sb + 1, 0);
    cu->write_sgpr(sb + 2, 256);
    cu->write_sgpr(sb + 3, (3u << 28) | (20u << 12));
    f.mem->write32(0x4000, 41);
    enum class Op { Lds, Flat, Buffer };
    const auto load = [](Op op, uint8_t dst) {
      if (op == Op::Buffer) {
        return rdna2::build_mubuf(rdna2::kBufferLoadDword, {.vdata = dst, .soffset = 128});
      }
      return op == Op::Flat ? rdna2::build_flat(rdna2::kFlatLoadDwordFlat,
                                                {.addr = 0, .saddr = 127, .vdst = dst})
                            : rdna2::build_ds(rdna2::kDsReadB32, {.addr = 4, .vdst = dst});
    };
    const auto check_waw = [&](Op older, Op younger, bool wait_vm, bool wait_ds,
                               uint64_t second_exec, uint8_t second_dst) {
      SCOPED_TRACE(testing::Message()
                   << int(older) << "/" << int(younger) << " wait_vm=" << wait_vm
                   << " wait_ds=" << wait_ds << " exec=" << second_exec << " dst=" << +second_dst);
      const auto first = load(older, 8);
      const auto second = load(younger, second_dst);
      const uint64_t pc = wave->pc + 0x100;
      wave->pc = pc;
      const uint32_t code[] = {
          first[0],  first[1],  legacy_wait_word(arch, wait_vm ? 0 : 63, wait_ds ? 0 : 63),
          second[0], second[1], legacy_wait_word(arch, 0, 0),
          S_ENDPGM};
      f.mem->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), pc);
      const auto advance = [&](unsigned word) {
        for (unsigned tick = 0; tick < 32 && wave->pc < pc + word * 4; ++tick) {
          ASSERT_TRUE(cu->step());
        }
        ASSERT_EQ(wave->pc, pc + word * 4);
      };
      wave->set_exec(1);
      ASSERT_NO_FATAL_FAILURE(advance(3));
      EXPECT_EQ(cu->read_vgpr_storage(vb + 8, 0), 41u);
      wave->set_exec(second_exec);
      const auto before = sink.str().size();
      const auto warnings = cu->memory_wait_diagnostic_count();
      ASSERT_NO_FATAL_FAILURE(advance(5));
      const bool overlap = (second_exec & 1) && second_dst == 8;
      // This FLAT resolves entirely to LDS. Only the indexed LDS pair can
      // use its writeback FIFO to overwrite an outstanding LDS result.
      const bool pending_vm = older == Op::Buffer && younger != Op::Buffer && !wait_vm;
      const bool pending_ds =
          older != Op::Buffer && !(older == Op::Lds && younger == Op::Lds) && !wait_ds;
      const bool needs_wait = overlap && (pending_vm || pending_ds);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() != warnings, needs_wait);
      EXPECT_EQ(sink.str().find("access=write", before) != std::string::npos, needs_wait)
          << sink.str().substr(before);
      ASSERT_NO_FATAL_FAILURE(advance(6));
    };
    for (const Op older : {Op::Lds, Op::Flat, Op::Buffer}) {
      for (const Op younger : {Op::Lds, Op::Flat, Op::Buffer}) {
        for (const bool wait_vm : {false, true}) {
          for (const bool wait_ds : {false, true}) {
            ASSERT_NO_FATAL_FAILURE(check_waw(older, younger, wait_vm, wait_ds, 1, 8));
          }
        }
        ASSERT_NO_FATAL_FAILURE(check_waw(older, younger, false, false, 2, 8));
        ASSERT_NO_FATAL_FAILURE(check_waw(older, younger, false, false, 1, 9));
      }
    }
    wave->halt();
  }
}

} // namespace
