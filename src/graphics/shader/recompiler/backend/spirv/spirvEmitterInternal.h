#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_INTERNAL_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_INTERNAL_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvBuilder.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <spirv/unified1/GLSL.std.450.h>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {

struct InputBinding : IR::StageInput {
	uint32_t variable_id = 0;
};

struct OutputBinding : IR::StageOutput {
	uint32_t variable_id        = 0;
	uint32_t mesh_data_variable = 0;
};

using ImageDimension = Decoder::ImageDimension;

// Component counts are the guest's; 1D images are host 2D images one texel high.
struct ImageDimensionInfo {
	ImageDimension dimension;
	uint32_t       spirv_dimension;
	uint32_t       coordinate_components;
	uint32_t       spatial_components;
	uint32_t       arrayed;
	uint32_t       multisampled;
	bool           one_dimensional;
};

constexpr std::array<ImageDimensionInfo, 7> ImageDimensions {{
    {ImageDimension::Dim1D, spv::Dim2D, 1, 1, 0, 0, true},
    {ImageDimension::Dim1DArray, spv::Dim2D, 2, 1, 1, 0, true},
    {ImageDimension::Dim2D, spv::Dim2D, 2, 2, 0, 0, false},
    {ImageDimension::Dim2DArray, spv::Dim2D, 3, 2, 1, 0, false},
    {ImageDimension::Dim3D, spv::Dim3D, 3, 3, 0, 0, false},
    {ImageDimension::Dim2DMsaa, spv::Dim2D, 2, 2, 0, 1, false},
    {ImageDimension::Dim2DMsaaArray, spv::Dim2D, 3, 2, 1, 1, false},
}};

const ImageDimensionInfo& ImageDimensionInfoFor(ImageDimension dimension);

struct BufferDefinition {
	uint32_t variable             = 0;
	uint32_t type                 = 0;
	uint32_t element_type         = 0;
	uint32_t pointer_type         = 0;
	uint32_t element_pointer_type = 0;
};

struct ImageDefinition {
	uint32_t variable     = 0;
	uint32_t type         = 0;
	uint32_t pointer_type = 0;
	uint32_t sampled_type = 0;
};

struct EmitterState {
	EmitterState(IR::Program& program_, ShaderStageInputInfo input_info_, const Profile& profile_)
	    : builder(program_.stage == ShaderType::Mesh ? 0x00010400u : 0x00010300u),
	      program(program_), input_info(input_info_), profile(profile_) {
		if (ShaderWorkgroupInput(program.stage, input_info) != nullptr) {
			lds_storage_class = spv::StorageClassWorkgroup;
		}
		if (program.info.uses_lds && program.stage == ShaderType::Compute &&
		    input_info.compute->lds_storage) {
			lds_storage_class = spv::StorageClassStorageBuffer;
		}
	}

	Builder                                          builder;
	IR::Program&                                     program;
	ShaderStageInputInfo                             input_info;
	const Profile&                                      profile;
	uint32_t                                        debug_source = 0;
	uint32_t                                        void_type = 0;
	uint32_t                                        bool_type = 0;
	uint32_t                                        u32_type = 0;
	uint32_t                                        u64_type = 0;
	uint32_t                                        i32_type = 0;
	uint32_t                                        f32_type = 0;
	uint32_t                                        f64_type = 0;
	uint32_t                                        u32_pair_type = 0;
	uint32_t                                        i32_pair_type = 0;
	uint32_t                                        function_type = 0;
	std::array<uint32_t, 3>                          bool_vector_types {};
	std::array<uint32_t, 3>                          u32_vector_types {};
	std::array<uint32_t, 3>                          i32_vector_types {};
	std::array<uint32_t, 3>                          f32_vector_types {};
	std::array<uint32_t, IR::NumTessellationAttributes> tess_variables {};
	uint32_t                                         tess_inner_variable = 0;

	uint32_t                                         lane_count              = 1;
	uint32_t                                         lane_half               = 0;
	std::vector<std::pair<const char*, uint32_t>>    emit_trace;
	std::array<BufferDefinition, 4>                  storage_buffers {};
	std::vector<uint32_t>                           memory_byte_offsets;
	std::vector<uint32_t>                           memory_byte_sizes;
	// By buffer binding: the stride read from the shader data, for the buffers whose stride is
	// read at run time (0 for the others).
	std::vector<uint32_t>                           memory_strides;
	uint32_t                                         bda_pagetable_variable  = 0;
	uint32_t                                         fault_buffer_variable   = 0;
	uint32_t                                         bda_pointer_function    = 0;
	// A compute program with outlined call targets: no function call sits under a lane guard.
	bool                                             converged_calls         = false;
	uint32_t                                         bda_masked_function     = 0;
	// bda_load_u32 and its variants by {coherent, guarded}: see DefineBdaLoads.
	std::map<std::array<uint32_t, 2>, uint32_t>      bda_load_functions;
	uint32_t                                         indirect_format_function = 0;
	uint32_t                                         indirect_format_geometry_function = 0;
	std::map<std::array<uint32_t, 4>, uint32_t>        indirect_buffer_load_functions;
	uint32_t                                         bvh_intersect_function  = 0;
	uint32_t                                         bvh8_result_type       = 0;
	uint32_t                                         bvh8_intersect_function = 0;
	uint32_t                                         bvh_stack_function      = 0;
	// Upstream's ray queries over its BVH mirror (RayQueryInitialize...): one per lane half.
	std::array<uint32_t, 2>                          ray_query_mirror_variables {};
	// Native ray tracing: per site and emulated lane half (see spirvEmitterRayQuery.cpp).
	std::array<std::array<uint32_t, 2>, 4>           ray_query_variables {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_states {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_nodes {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_slots {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_lists {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_counts {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_currents {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_bases {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_inline_records {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_result_t {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_result_word {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_result_instance {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_result_u {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_result_v {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_result_node {};
	// Wave-uniform: the selected key.
	std::array<uint32_t, 4>                          ray_query_selected_instance {};
	std::array<uint32_t, 4>                          ray_query_selected_leaf {};
	// The per-lane alpha test (RayQueryAlpha): per site and half, its arguments; the guest leaf
	// code's sample of the bindless table it samples (nullptr: the sites run the leaf code).
	std::array<std::array<uint32_t, 2>, 4>           ray_query_alpha {};
	std::array<std::array<uint32_t, 2>, 4>           ray_query_alpha_cache {};
	std::array<bool, 4>                              ray_query_alpha_sites {};
	// Sites whose alpha test reads its data as a closest hit leaf code does (RayQueryAlphaLane),
	// those of them whose reference is threshold * factor (RayQueryAlphaFactor), and sites whose
	// opacity comes from the geometry only (RayQueryInitGeometryOpacity).
	std::array<bool, 4>                              ray_query_alpha_lane {};
	std::array<bool, 4>                              ray_query_alpha_factor {};
	std::array<bool, 4>                              ray_query_geometry_opacity {};
	// The format of the guest data each site's alpha test reads (RayQueryAlpha's last argument,
	// IR::RayTracingAlphaFields::Pack()).
	std::array<uint32_t, 4>                          ray_query_alpha_format {};
	const IR::Inst*                                  ray_query_alpha_sample = nullptr;
	// Sites whose alpha test is Resident Evil Village's (RayQueryAlphaEntry), and the program's two
	// samples it stands for (the first texture's xy and the second one's x; nullptr: not found).
	std::array<bool, 4>                              ray_query_alpha_entry {};
	std::array<const IR::Inst*, 2>                   ray_query_entry_samples {};
	// --rt-stats: the sites count the rays they send back to the guest traversal; per site, the
	// count of the first emulated half until the last one adds it (see EmitRayQueryInit).
	bool                                             ray_stats              = false;
	std::array<uint32_t, 4>                          ray_stats_first_half {};
	uint32_t                                         gds_variable            = 0;
	uint32_t                                         gds_length              = 0;
	uint32_t                                         push_constant_variable  = 0;
	uint32_t                                         shader_data_storage_variable = 0;
	// GET_LOD_STATS counters (DescriptorBindingKind::MipStats); mip_stats_records is false for the
	// plain variant, which declares the binding but records nothing.
	uint32_t                                         mip_stats_variable      = 0;
	bool                                             mip_stats_records       = true;
	uint32_t                                         flattened_srt_variable  = 0;
	// Table mode (IR::Program::table_mode, EmitTableMode): the block's device address, each slot the shader reads (0:
	// not given), and each buffer's device address and size in dwords.
	uint32_t                                         table_block             = 0;
	std::vector<uint32_t>                            table_slot_values;
	std::vector<uint32_t>                            table_bases;
	std::vector<uint32_t>                            table_lengths;
	// Each buffer's stride, from its V# (the renderer gives a pair's program the V#s of other strides).
	std::vector<uint32_t>                            table_strides;
	// The buffer words (the V#s' fourth dwords) of the buffers whose format is decoded at run time
	// (IR::TablePlan::runtime_formats), else 0.
	std::vector<uint32_t>                            table_buffer_words;
	uint32_t                                         uniform_buffer_variable = 0;
	spv::StorageClass                                lds_storage_class = spv::StorageClassFunction;
	// Per-invocation memory (scratch and function-local LDS) lives in Function variables of
	// main unless the program has outlined functions, which need it as Private.
	spv::StorageClass                                scratch_storage_class = spv::StorageClassFunction;
	uint32_t                                         lds_base_dwords         = 0;
	uint32_t                                         lds_variable            = 0;
	uint32_t                                         lds_u64_variable        = 0;
	std::array<uint32_t, 2>                          scratch_variable {};
	std::array<ImageDefinition, IR::ImageBindingCount> images {};
	std::array<ImageDefinition, IR::ImageBindingCount> heap_images {};
	uint32_t                   sampler_variable                      = 0;
	uint32_t                   sampler_type                          = 0;
	uint32_t                   sampler_pointer_type                  = 0;
	uint32_t                   main_func                             = 0;
	uint32_t                   mesh_guest_func                       = 0;
	uint32_t                   mesh_allocation                       = 0;
	uint32_t                   mesh_primitive_data                   = 0;
	uint32_t                   mesh_primitives                       = 0;
	uint32_t                   mesh_cull                             = 0;
	uint32_t                   mesh_payload                          = 0;
	uint32_t                   entry_label                           = 0;
	uint32_t                   current_label                         = 0;
	const IR::Block*           current_block                         = nullptr;
	uint32_t                   pixel_valid_mask_variable             = 0;
	uint32_t                   subgroup_local_invocation_id_variable = 0;
	uint32_t                   helper_invocation_variable            = 0;
	uint32_t                   per_vertex_variable                   = 0;
	uint32_t                   point_size_variable                   = 0;
	uint32_t                   clip_distance_variable                = 0;
	uint32_t                   invalid_position_clip_distance        = UINT32_MAX;
	uint32_t                   user_clip_planes                      = 0;
	uint32_t                   cull_distance_variable                = 0;
	uint32_t                   layer_variable                        = 0;
	uint32_t                   viewport_index_variable               = 0;
	uint32_t                   depth_variable                        = 0;
	uint32_t                   object_primitive_id_variable          = 0;
	uint32_t                   sample_mask_variable                  = 0;
	std::vector<InputBinding>  inputs;
	std::vector<OutputBinding> outputs;
	std::vector<uint32_t>      interface_variables;
};

uint32_t TypeVoid(EmitterState& state);
uint32_t TypeBool(EmitterState& state);
uint32_t TypeBoolVector(EmitterState& state, uint32_t components);
uint32_t TypeU32(EmitterState& state);
uint32_t TypeU64(EmitterState& state);
uint32_t TypeU32Pair(EmitterState& state);
uint32_t TypeBvh8Result(EmitterState& state);
uint32_t TypeI32(EmitterState& state);
uint32_t TypeI32Pair(EmitterState& state);
uint32_t TypeF32(EmitterState& state);
uint32_t TypeF16(EmitterState& state);
uint32_t TypeF16x2(EmitterState& state);
uint32_t TypeF64(EmitterState& state);
uint32_t TypeU32Vector(EmitterState& state, uint32_t components);

uint32_t TypeU32Composite(EmitterState& state, uint32_t components);
uint32_t TypeI32Vector(EmitterState& state, uint32_t components);
uint32_t TypeF32Vector(EmitterState& state, uint32_t components);
uint32_t TypePointer(EmitterState& state, spv::StorageClass storage_class, uint32_t pointee);
uint32_t TypeFunction(EmitterState& state);
uint32_t TypeStorageBufferElementPointer(EmitterState& state, uint32_t bits = 32);
uint32_t TypePhysicalU32Pointer(EmitterState& state);
uint32_t TypePhysicalU32BufferPointer(EmitterState& state);
uint32_t TypePushConstantElementPointer(EmitterState& state);
uint32_t TypeU32ArrayPointer(EmitterState& state, spv::StorageClass storage_class, uint32_t dwords);
uint32_t TypeU32ElementPointer(EmitterState& state, spv::StorageClass storage_class);

inline void EmitLabel(EmitterState& state, uint32_t label) {
	state.current_label = label;
	state.builder.AddFunction(spv::OpLabel, label);
	if (state.debug_source != 0 && state.current_block != nullptr) {
		// Source lines encode the containing native block's byte offset plus one.
		state.builder.AddFunction(spv::OpLine, state.debug_source,
		                          state.current_block->start_pc + 1u, 0u);
	}
}

uint32_t TypeId(EmitterState& state, IR::Type type);

// Function control of the shared memory helpers (BDA pointer, runtime-V# buffer loads, format
// conversion). Programs of inlined call targets call them from hundreds of sites, and the NVIDIA
// compiler inlining each copy ran out of time and memory: Wolverine's 0xe6d76d24f59f8015 did
// not compile in 10 minutes and 25 GB with them inlined, and takes 166 s and 5.5 GB with one
// copy of each. Other programs keep inlining them.
inline spv::FunctionControlMask SharedHelperControl(const EmitterState& state) {
	return state.program.inlined_call_entries.empty() ? spv::FunctionControlMaskNone
	                                                  : spv::FunctionControlDontInlineMask;
}

// Shared instruction construction; typed aliases add no forwarding functions.
template <spv::Op opcode, IR::Type type, typename... Args>
uint32_t EmitNative(EmitterState& state, Args... args) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(opcode, TypeId(state, type), result, args...);
	if constexpr (type == IR::Type::F64 &&
	              (opcode == spv::OpFMul || opcode == spv::OpFDiv || opcode == spv::OpExtInst)) {
		state.builder.AddAnnotation(spv::OpDecorate, result, spv::DecorationNoContraction);
	}
	return result;
}

uint32_t GlslStd450(EmitterState& state);

template <GLSLstd450 opcode, IR::Type type, typename... Args>
uint32_t EmitGlsl(EmitterState& state, Args... args) {
	return EmitNative<spv::OpExtInst, type>(state, GlslStd450(state), opcode, args...);
}

inline uint32_t Unary(EmitterState& state, spv::Op opcode, uint32_t type, uint32_t value) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(opcode, type, result, value);
	return result;
}

inline uint32_t PackU64(EmitterState& state, uint32_t low, uint32_t high) {
	const auto pair = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 2), pair, low, high);
	return Unary(state, spv::OpBitcast, TypeU64(state), pair);
}

inline uint32_t Binary(EmitterState& state, spv::Op opcode, uint32_t type, uint32_t lhs,
                       uint32_t rhs) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(opcode, type, result, lhs, rhs);
	return result;
}

inline uint32_t Select(EmitterState& state, uint32_t type, uint32_t condition, uint32_t true_value,
                       uint32_t false_value) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelect, type, result, condition, true_value, false_value);
	return result;
}

struct ValueEmitContext {
	explicit ValueEmitContext(EmitterState& state_): state(state_) {}

	uint32_t              Def(IR::Value value);
	uint32_t              Arg(const IR::Inst& inst, size_t index);
	uint32_t              HalfArg(const IR::Inst& inst, size_t index, uint32_t half);
	uint32_t              Ballot(IR::Value predicate);
	uint32_t              FirstLane(uint32_t ballot);
	uint32_t              Shuffle(const IR::Inst& inst, size_t index, uint32_t lane);
	uint32_t              Result(const IR::Inst& inst);
	uint32_t              Define(const IR::Inst& inst, uint32_t value);
	uint32_t              ResourceIndex(IR::Value value, IR::ValueOpcode opcode);
	const IR::Inst*       ImageAddress(IR::Value value);
	const IR::MemoryInfo& Memory(const IR::Inst& inst) const;
	const IR::ExportInfo& Export(const IR::Inst& inst) const;
	[[noreturn]] void     Fail(const char* reason) const;
	[[noreturn]] void     Fail(const IR::Inst& inst, const char* reason) const;

	EmitterState&                                                      state;
	const std::unordered_map<const IR::Inst*, uint32_t>*               dispatcher_spills = nullptr;
	std::unordered_map<const IR::Inst*, std::pair<uint32_t, uint32_t>> dispatcher_block_loads;
	uint32_t                                                           scratch_u32_variable = 0;
	ValueEmitContext*                                                  other_half = nullptr;
	uint32_t                                                           half       = 0;
};

constexpr uint32_t NoImageComponent = 0xffffffffu;

struct DppTargetLane {
	uint32_t lane  = 0;
	uint32_t valid = 0;
};

struct ImageSampleLayout {
	uint32_t offset = NoImageComponent;
	uint32_t dref   = NoImageComponent;
	uint32_t bias   = NoImageComponent;
	uint32_t coord  = 0;
	uint32_t lod    = NoImageComponent;
	uint32_t clamp  = NoImageComponent;
	uint32_t grad_x = NoImageComponent;
	uint32_t grad_y = NoImageComponent;
};

struct F32Class {
	uint32_t nan  = 0;
	uint32_t zero = 0;
};

uint32_t PixelParameterLocation(const EmitterState& state, uint32_t attr);

bool PixelParameterIsFlat(const EmitterState& state, uint32_t attr);

bool PixelParameterIsCustom(const EmitterState& state, uint32_t attr);

Format::ComponentType VertexParameterScalarKind(const EmitterState& state, uint32_t location);

uint32_t VertexParameterComponentCount(const InputBinding& input);

uint32_t VertexParameterScalarType(EmitterState& state, Format::ComponentType kind);

uint32_t OutputVariableForExport(const EmitterState& state, const IR::ExportInfo& exp);
uint32_t MrtOutputType(EmitterState& state, uint32_t index);

uint32_t ConstantU32(EmitterState& state, uint32_t value);

uint32_t EmitSubgroupLocalInvocationId(EmitterState& state);

[[noreturn]] void ExitDescriptorBindingFailure(const EmitterState&       state,
                                               IR::DescriptorBindingKind kind, uint32_t resource,
                                               const char* reason);

uint32_t ImageScalarType(EmitterState& state, Prospero::TextureNumericClass numeric_class);

uint32_t ImageVectorType(EmitterState& state, Prospero::TextureNumericClass numeric_class,
                         uint32_t components);

uint32_t ImageType(EmitterState& state, const IR::ImageResource& image);

uint32_t ImageViewSizeType(EmitterState& state, ImageDimension dimension);

uint32_t ImageDescriptorPointer(EmitterState& state, uint32_t resource, uint32_t mip = 0,
                                uint32_t array_index = 0);

uint32_t LoadImageDescriptor(EmitterState& state, uint32_t resource, uint32_t mip = 0,
                             uint32_t array_index = 0);

uint32_t LoadSamplerDescriptor(EmitterState& state, uint32_t sampler, uint32_t array_index = 0);

uint32_t MakeSampledImage(EmitterState& state, uint32_t resource, uint32_t sampler_id,
                          uint32_t mip = 0, uint32_t array_index = 0,
                          bool sampler_dynamic = false);

// sample is 0 (no id) for single-sampled images.
void EmitStorageImageWrite(EmitterState& state, uint32_t resource, uint32_t mip_lod, uint32_t coord,
                           uint32_t texel, uint32_t array_index, uint32_t sample);

spv::ExecutionModel ExecutionModelForStage(ShaderType stage);

uint32_t ConstantI32(EmitterState& state, int32_t value);

uint32_t ConstantF32(EmitterState& state, uint32_t bits);

uint32_t ConstantF32Value(EmitterState& state, float value);

uint32_t ConstantBool(EmitterState& state, bool value);

uint32_t ConstantU64(EmitterState& state, uint64_t value);

uint32_t ConstantU32CompositeZero(EmitterState& state, uint32_t components);

uint32_t DefineInterfaceVariable(EmitterState& state, uint32_t type, spv::StorageClass storage,
                                 const char* name);
void     DefineModule(EmitterState& state);
void     DefineTessellationInterfaces(EmitterState& state);
void     DefineTessellationExecutionModes(EmitterState& state);
void     DefineMeshOutputs(EmitterState& state, uint32_t clip_distance_count,
                           uint32_t cull_distance_count);
void     EmitMeshEntryPoint(EmitterState& state);
uint32_t MeshOutputPointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index = 0);
uint32_t MeshPrimitivePointer(EmitterState& state);

DppTargetLane EmitDppTargetLane(EmitterState& state, const IR::DppMoveFlags& flags);

uint32_t InputVariableForKind(const EmitterState& state, IR::StageInputKind kind);

const InputBinding* InputBindingForParameter(const EmitterState& state, uint32_t location);

uint32_t EmitVertexParameterComponentU32(EmitterState& state, const InputBinding& input,
                                         uint32_t component);

uint32_t EmitInputComponentU32(EmitterState& state, IR::StageInputKind kind, uint32_t component);

uint32_t EmitLocalInvocationIndex(EmitterState& state);

uint32_t EmitBallotLaneActiveBool(EmitterState& state, uint32_t ballot, uint32_t lane);

uint32_t EmitSubgroupLaneActiveBool(EmitterState& state, uint32_t lane);

inline constexpr auto EmitAddU32 = EmitNative<spv::OpIAdd, IR::Type::U32, uint32_t, uint32_t>;

uint32_t EmitBinaryU32(EmitterState& state, spv::Op opcode, uint32_t lhs, uint32_t rhs);

uint32_t EmitShaderDataDwordLoad(EmitterState& state, uint32_t dword_index);
uint32_t EmitPushDataLoad(EmitterState& state, uint32_t index);

uint32_t StorageBufferPackedStride(const EmitterState& state, const IR::MemoryInfo& mem);

Prospero::BufferFormat StorageBufferFormat(const EmitterState& state, const IR::MemoryInfo& mem);

uint32_t SharedIndirectBufferResource(const EmitterState& state, uint32_t resource);

void EmitMemoryBindings(EmitterState& state);

uint32_t LdsDwordCount(const EmitterState& state);
void EnsureLdsStorage(EmitterState& state);

struct MemoryResourceAccess {
	IR::ResourceKind      kind             = IR::ResourceKind::None;
	uint32_t              object_pointer   = 0;
	uint32_t              descriptor_index = 0;
	uint32_t              length           = 0;
	uint32_t              byte_offset      = 0;
	uint32_t              element_bits     = 32;
	bool                  non_uniform      = false;
	spv::MemoryAccessMask memory_access    = spv::MemoryAccessMaskNone;
	// Table mode: object_pointer is a physical storage buffer pointer (EmitTableMode); loads and stores through it
	// carry their alignment (EmitAccessLoad, EmitAccessStore).
	bool                  physical         = false;
};

// A load or store through a buffer access's element pointer (with the alignment a physical pointer needs).
uint32_t EmitAccessLoad(EmitterState& state, uint32_t type, uint32_t pointer, const MemoryResourceAccess& access);
void     EmitAccessStore(EmitterState& state, uint32_t pointer, uint32_t value, const MemoryResourceAccess& access);
// Table mode, at the function's entry (state.table_*).
void EmitTableMode(EmitterState& state);
uint32_t TypePhysicalStorageBufferPointer(EmitterState& state, uint32_t bits);

uint32_t EmitIndirectResourceIndex(EmitterState& state, uint32_t key, uint32_t mapping_offset,
                                   uint32_t search_iterations, uint32_t default_resource);
// Record tables (PointerTable::buffer): the record's key finds its block of elements,
// [count, ordinal...], and the element its ordinal; anything else selects the root (0).
uint32_t EmitRecordTableIndex(EmitterState& state, uint32_t key, uint32_t element,
                              uint32_t mapping_offset, uint32_t search_iterations);
// Whether a descriptor source is a record table.
bool IsRecordTableSource(const EmitterState& state, uint32_t source);
// Slot word of an image heap byte offset; offsets past the heap select the null element.
uint32_t EmitImageHeapEntry(EmitterState& state, uint32_t key, uint32_t mapping_offset);
MemoryResourceAccess PrepareMemoryResourceAccess(EmitterState& state, const IR::MemoryInfo& mem,
                                                 uint32_t array_index = 0u);

MemoryResourceAccess PrepareStorageBufferResourceAccess(EmitterState&         state,
                                                        const IR::MemoryInfo& mem,
                                                        BufferDefinition& buffer,
                                                        uint32_t array_index = 0);

uint32_t EmitMemoryElementInBounds(EmitterState& state, const MemoryResourceAccess& access,
                                   uint32_t index);
// EmitMemoryElementInBounds, or true for storage buffers the device bounds-checks; only
// loads and plain stores may use it.
uint32_t EmitStorageElementInBounds(EmitterState& state, const MemoryResourceAccess& access,
                                    uint32_t index);

uint32_t EmitMemoryElementPointer(EmitterState& state, const MemoryResourceAccess& access,
                                  uint32_t index);

uint32_t EmitStorageBufferElementPointer(EmitterState& state, const MemoryResourceAccess& access,
                                         uint32_t index, uint32_t pointer_type);

inline constexpr auto EmitTBufferSelectF32 =
    EmitNative<spv::OpSelect, IR::Type::F32, uint32_t, uint32_t, uint32_t>;

bool IsSignedFormatComponent(Format::ComponentType type);

uint32_t NormalizeFormatComponent(EmitterState& state, const Format::BufferFormatInfo& info,
                                  uint32_t component, uint32_t raw);

enum class UnormRounding { RoundEven, HalfUp, Truncate };

uint32_t EncodeFormattedStoreComponent(EmitterState& state, const Format::BufferFormatInfo& info,
                                       uint32_t component, uint32_t data, uint32_t data_bits,
                                       UnormRounding rounding = UnormRounding::RoundEven);

uint32_t EncodePackedColorComponent(EmitterState& state, const Format::BufferFormatInfo& info,
                                    uint32_t component, uint32_t data, uint32_t data_bits,
                                    UnormRounding rounding = UnormRounding::RoundEven);

spv::Op SpirvAtomicOpcode(IR::ValueOpcode opcode);

uint32_t EmitAtomicOperation(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t pointer,
                             uint32_t scope);

void EmitAtomicMemoryBarrier(EmitterState& state, IR::ResourceKind kind);

uint32_t EmitFloatAtomicReplacement(EmitterState& state, uint32_t old, uint32_t source,
                                    bool max_value);

uint32_t EmitDsFloatAtomicReplacement(EmitterState& state, uint32_t old, uint32_t source,
                                      bool max_value);

uint32_t EmitDsSwizzleTargetLane(EmitterState& state, uint32_t subid, uint32_t control);

inline constexpr auto EmitSelectValueU32 =
    EmitNative<spv::OpSelect, IR::Type::U32, uint32_t, uint32_t, uint32_t>;

uint32_t EmitAndConstant(EmitterState& state, uint32_t value, uint32_t mask);

inline constexpr auto EmitOrU32 = EmitNative<spv::OpBitwiseOr, IR::Type::U32, uint32_t, uint32_t>;

uint32_t EmitCompareU32Constant(EmitterState& state, spv::Op opcode, uint32_t value,
                                uint32_t constant);

inline constexpr auto EmitBitcastF32ToU32 = EmitNative<spv::OpBitcast, IR::Type::U32, uint32_t>;

inline constexpr auto EmitBitcastU32ToF32 = EmitNative<spv::OpBitcast, IR::Type::F32, uint32_t>;

inline constexpr auto EmitAndU32 = EmitNative<spv::OpBitwiseAnd, IR::Type::U32, uint32_t, uint32_t>;

inline constexpr auto EmitLogicalAndBool =
    EmitNative<spv::OpLogicalAnd, IR::Type::U1, uint32_t, uint32_t>;

inline constexpr auto EmitLogicalOrBool =
    EmitNative<spv::OpLogicalOr, IR::Type::U1, uint32_t, uint32_t>;

inline constexpr auto EmitLogicalNotBool = EmitNative<spv::OpLogicalNot, IR::Type::U1, uint32_t>;

F32Class EmitClassifyF32Bits(EmitterState& state, uint32_t bits);

uint32_t EmitClassMaskF32(ValueEmitContext& ctx, uint32_t value, IR::Value mask);
uint32_t EmitClassMaskF16(ValueEmitContext& ctx, uint32_t bits, IR::Value mask);

uint32_t EmitMinMaxF32Value(EmitterState& state, uint32_t lhs, uint32_t rhs, bool max_value);

uint32_t EmitFlushF32DenormToSignedZero(EmitterState& state, uint32_t value);

uint32_t EmitTrigCycleF32(EmitterState& state, uint32_t src, bool preserve_signed_zero);

inline constexpr auto EmitFNegateValue = EmitNative<spv::OpFNegate, IR::Type::F32, uint32_t>;

inline constexpr auto EmitFAbsValue = EmitGlsl<GLSLstd450FAbs, IR::Type::F32, uint32_t>;

uint32_t EmitF16BitsToF32(EmitterState& state, uint32_t bits);
uint32_t EmitF32BitsToF16RtzBits(EmitterState& state, uint32_t bits);

void EmitProgram(EmitterState& state);

void DefineGetBdaPointer(EmitterState& state);
void DefineBdaLoads(EmitterState& state);
// Marks the entry of the program's shader hash and adds `count` (an id) to its guest rays
// (BufferCache::HACK_MARK_GUEST_RAYS).
void EmitGuestRayCount(EmitterState& state, uint32_t count);
void DefineIndirectBufferLoads(ValueEmitContext& ctx);
void DefineBvhIntersect(EmitterState& state);
void DefineTrinityBvhIntersect(EmitterState& state);
uint32_t BvhNode(EmitterState& state, uint32_t address);
uint32_t BvhNodeWord(EmitterState& state, uint32_t block, uint32_t word);
uint32_t EmitBvhTriangle(EmitterState& state, const std::array<std::array<uint32_t, 3>, 3>& positions,
                         std::array<uint32_t, 3> origin, std::array<uint32_t, 3> direction,
                         uint32_t remap, uint32_t triangle_id, uint32_t bary);
void DefineTrinityFunctions(EmitterState& state);
void DeclareRayQueryVariables(EmitterState& state);
// After every function variable is declared.
void InitializeRayQueryVariables(EmitterState& state);
uint32_t GetBdaPointer(EmitterState& state, uint32_t address);
uint32_t GetBdaPointerMasked(EmitterState& state, uint32_t address, uint32_t active);
// Guest memory reads of the native ray tracing alpha test (spirvEmitterRayQuery.cpp), with the
// semantics of the guest instructions it stands for: a dword at a guest address (S_LOAD_DWORD),
// a dword of a buffer through a V# (S_BUFFER_LOAD_DWORD) and an element through a V#
// (BUFFER_LOAD_FORMAT_X idxen); zero where the guest would read zero.
uint32_t EmitGuestDwordLoad(ValueEmitContext& ctx, uint32_t address);
uint32_t EmitScalarBufferDwordLoad(ValueEmitContext& ctx, const std::array<uint32_t, 4>& vsharp,
                                   uint32_t offset);
uint32_t EmitFormattedBufferLoadX(ValueEmitContext& ctx, const std::array<uint32_t, 4>& vsharp,
                                  uint32_t index);
// A guest object of `size` bytes at a guest address: one translation when it lies in one
// caching page (`inside`; `host` is then its host address, 0 when the page has no buffer).
struct GuestObject {
	uint32_t address = 0;
	uint32_t host    = 0;
	uint32_t inside  = 0;
};
GuestObject EmitGuestObject(ValueEmitContext& ctx, uint32_t address, uint32_t size);
// The dword at `offset` (< size) of the object, as EmitGuestDwordLoad() would read it.
uint32_t EmitGuestObjectDword(ValueEmitContext& ctx, const GuestObject& object, uint32_t offset);
// The same with the offset an id (a dword multiple below the size).
uint32_t EmitGuestObjectDwordAt(ValueEmitContext& ctx, const GuestObject& object, uint32_t offset_id);
// The three elements of a triangle of an index buffer through its V# from element `first`, as
// EmitFormattedBufferLoadX() reads each.
std::array<uint32_t, 3> EmitTriangleIndices(ValueEmitContext& ctx, const std::array<uint32_t, 4>& vsharp,
                                            uint32_t first);
// `size` bytes of a buffer from `offset` through a V#, read dword by dword as
// EmitScalarBufferDwordLoad() would.
struct ScalarBufferObject {
	uint32_t    size   = 0;
	uint32_t    offset = 0;
	GuestObject object;
};
void     EmitScalarBufferObject(ValueEmitContext& ctx, const std::array<uint32_t, 4>& vsharp, uint32_t offset,
                                uint32_t size, ScalarBufferObject& object);
uint32_t EmitScalarBufferObjectDword(ValueEmitContext& ctx, const ScalarBufferObject& object, uint32_t offset);
// Whether `inst` samples a 2D float bindless table image at an explicit level, and that sample
// at table entry `key`, coordinates (u, v) and level `lod` (F32): the texel as the instruction
// returns it (U32x4).
bool     IsImageTableSampleLod(const EmitterState& state, const IR::Inst& inst);
uint32_t EmitImageTableSampleLod(ValueEmitContext& ctx, const IR::Inst& sample, uint32_t key,
                                 uint32_t u, uint32_t v, uint32_t lod);
// Whether `inst` samples a 2D float image of a bindless or indirect T# table at an explicit level
// (the sample can then be emitted for another key, EmitImageSampleLodAtKey()), and that sample for
// the T# at key `key` (the value the instruction computes from the T#'s offset in its table),
// coordinates (u, v) and level `lod` (F32): the texel as the instruction returns it (U32x4).
bool     IsImageKeySampleLod(const EmitterState& state, const IR::Inst& inst);
uint32_t EmitImageSampleLodAtKey(ValueEmitContext& ctx, const IR::Inst& sample, uint32_t key,
                                 uint32_t u, uint32_t v, uint32_t lod);

// These templates accept local lambdas from several emitter translation units.
template <typename Fn>
auto EmitIndexSwitch(EmitterState& state, uint32_t index, uint32_t count,
                        uint32_t result_type, Fn&& emit) {
	constexpr bool has_result = !std::is_void_v<std::invoke_result_t<Fn, uint32_t>>;
	EXIT_IF(count == 0u);
	const auto merge_label = state.builder.AllocateId();
	std::vector<uint32_t> labels(count);
	std::vector<uint32_t> words {spv::OpSwitch, index, merge_label};
	for (uint32_t item = 0; item < count; item++) {
		labels[item] = state.builder.AllocateId();
		words.push_back(item);
		words.push_back(labels[item]);
	}
	if constexpr (has_result) {
		words[2] = labels.front();
	}
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(words);
	std::vector<uint32_t> phi;
	if constexpr (has_result) {
		phi = {spv::OpPhi, result_type, state.builder.AllocateId()};
	}
	for (uint32_t item = 0; item < count; item++) {
		EmitLabel(state, labels[item]);
		if constexpr (has_result) {
			phi.push_back(emit(item));
			phi.push_back(state.current_label);
		} else {
			emit(item);
		}
		state.builder.AddFunction(spv::OpBranch, merge_label);
	}
	EmitLabel(state, merge_label);
	if constexpr (has_result) {
		state.builder.AddFunction(phi);
		return phi[2];
	}
}

template <typename Fn>
void EmitIfCondition(EmitterState& state, uint32_t condition, Fn&& fn) {
	if (condition == ConstantBool(state, true)) {
		fn();
		return;
	}
	const auto then_label  = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, condition, then_label, merge_label);
	EmitLabel(state, then_label);
	fn();
	state.builder.AddFunction(spv::OpBranch, merge_label);
	EmitLabel(state, merge_label);
}

template <typename Fn>
uint32_t EmitValueOrDefaultIfCondition(EmitterState& state, uint32_t condition, uint32_t type,
                                       uint32_t default_value, Fn&& fn) {
	if (condition == ConstantBool(state, true)) return fn();
	const auto then_label  = state.builder.AllocateId();
	const auto header     = state.current_label;
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, condition, then_label, merge_label);
	EmitLabel(state, then_label);
	const auto then_value = fn();
	const auto then_exit  = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge_label);
	EmitLabel(state, merge_label);
	const auto value = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, type, value, then_value, then_exit, default_value,
	                          header);
	return value;
}

template <typename Fn>
uint32_t EmitValueOrZeroIfCondition(EmitterState& state, uint32_t condition, Fn&& fn) {
	return EmitValueOrDefaultIfCondition(state, condition, TypeU32(state), ConstantU32(state, 0),
	                                     std::forward<Fn>(fn));
}

template <typename Fn>
uint32_t AtomicUpdate(EmitterState& state, uint32_t pointer, IR::ResourceKind kind, Fn&& desired) {
	const auto scope     = kind == IR::ResourceKind::Lds ? spv::ScopeWorkgroup : spv::ScopeDevice;
	const auto preheader = state.builder.AllocateId();
	const auto header    = state.builder.AllocateId();
	const auto cont      = state.builder.AllocateId();
	const auto merge     = state.builder.AllocateId();
	const auto initial   = state.builder.AllocateId();
	const auto observed  = state.builder.AllocateId();
	const auto exchanged = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBranch, preheader);
	EmitLabel(state, preheader);
	state.builder.AddFunction(spv::OpAtomicLoad, TypeU32(state), initial, pointer,
	                          ConstantU32(state, scope),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone));
	state.builder.AddFunction(spv::OpBranch, header);
	EmitLabel(state, header);
	state.builder.AddFunction(spv::OpPhi, TypeU32(state), observed, initial, preheader, exchanged,
	                          cont);
	const auto next = desired(observed);
	state.builder.AddFunction(spv::OpAtomicCompareExchange, TypeU32(state), exchanged, pointer,
	                          ConstantU32(state, scope),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone), next, observed);
	const auto success = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), success, exchanged, observed);
	state.builder.AddFunction(spv::OpLoopMerge, merge, cont, spv::LoopControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, success, merge, cont);
	EmitLabel(state, cont);
	state.builder.AddFunction(spv::OpBranch, header);
	EmitLabel(state, merge);
	EmitAtomicMemoryBarrier(state, kind);
	return observed;
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_INTERNAL_H_ */
