// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/plugins/race_detector/core/wave_race_state.h"

#include <cstdint>
#include <span>

namespace rocjitsu {
class ExecutionPluginGroup;
namespace amdgpu {
class Wavefront;
}
} // namespace rocjitsu

namespace rocjitsu::test::execution_plugin {
void report_workgroup_barrier(ExecutionPluginGroup &group, std::span<amdgpu::Wavefront *> members);

void register_pending_event(plugins::race_detector::WaveRaceState &race, uint64_t pc,
                            plugins::race_detector::MemoryEventType type,
                            amdgpu::WaitCounterType counter,
                            plugins::race_detector::MemoryOrderClass order);

void execute_wait(ExecutionPluginGroup &plugins, amdgpu::Wavefront &wave, uint32_t word);

uint32_t legacy_wait_word(IsaFamily arch, uint8_t vmcnt, uint8_t lgkmcnt);
} // namespace rocjitsu::test::execution_plugin
