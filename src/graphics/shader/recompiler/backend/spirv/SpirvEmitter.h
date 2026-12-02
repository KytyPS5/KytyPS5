#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

// Host device capabilities and user options that change the emitted SPIR-V. Built once per device.
struct Profile {
	bool maintenance8         = false; // Dynamic texel offsets on image samples.
	bool native_float_min_max = false; // NMin/NMax give the guest's NaN and signed-zero results.
	// OpReadClockKHR Device tick in picoseconds; 0 without shaderDeviceClock.
	uint32_t device_clock_period_ps = 0;
	// Storage buffer elements past the descriptor range, to the byte, read zero and drop writes.
	bool robust_buffer_access = false;
	// 8 and 8_8 sRGB textures sample through sRGB views; without one the shader decodes them.
	bool r8_srgb_views   = false;
	bool r8g8_srgb_views = false;
	// Native float ops: NaN, signed-zero and denormal results may differ from the guest.
	bool relaxed_float = false;
	// Ray queries: recognized traversal loops trace the dispatch's host TLAS.
	bool ray_query = false;
	// A wave64 program run as halves orders its LDS accesses with a subgroup barrier (KYTY76_LDS_SYNC=0: off).
	bool lds_lane_sync = true;
	// AMD Adrenalin fails vkCreateGraphicsPipelines with VK_ERROR_UNKNOWN when a fragment
	// shader reads BaryCoordKHR/BaryCoordNoPerspKHR and the pipeline uses a strip or fan
	// topology with two or more color attachments. Emit the AMD-native builtins
	// (SPV_AMD_shader_explicit_vertex_parameter) instead; they carry the same values.
	bool amd_barycentrics = false;
};

inline constexpr Profile DefaultProfile {};

// Resets and writes backend IDs and descriptor indices; do not emit the same program concurrently.
// mip_stats_records=false emits the plain variant of a pixel shader instrumented for GET_LOD_STATS
// (UsesMipStats): the same bindings and code without the per-sample recording, whose storage
// buffer atomics make the driver run the depth and stencil tests after a shader that can discard.
// ray_stats: the native ray tracing sites count the rays they send back to the guest traversal
// (CompileOptions::ray_stats).
std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  uint32_t       push_data_start_dword = 0,
                                  const Profile& profile               = DefaultProfile,
                                  bool           emit_debug_info       = false,
                                  bool           mip_stats_records     = true,
                                  bool           ray_stats             = false);

// A pixel shader that samples an image through a T# the draw supplies records GET_LOD_STATS
// mip statistics for it (see LodStatsCounter).
[[nodiscard]] bool UsesMipStats(const IR::Program& program);
} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_ */
