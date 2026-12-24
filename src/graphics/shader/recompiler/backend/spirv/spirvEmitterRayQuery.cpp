#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

constexpr uint32_t Candidate = spv::RayQueryIntersectionRayQueryCandidateIntersectionKHR;

// One query per 32-lane half of an emulated wave64.
uint32_t RayQuery(EmitterState& s) {
	auto& variable = s.ray_query_variables[s.lane_half];
	if (variable == 0) {
		variable = s.builder.DefineGlobalVariable(
		    TypePointer(s, spv::StorageClassPrivate, s.builder.Type(spv::OpTypeRayQueryKHR)),
		    spv::StorageClassPrivate);
	}
	return variable;
}

// The context address the host writes into shader data; 0 when the dispatch has no context.
uint32_t ContextAddress(EmitterState& s) {
	const auto dword = s.program.bindings.ray_query_dword;
	return PackU64(s, EmitShaderDataDwordLoad(s, dword), EmitShaderDataDwordLoad(s, dword + 1));
}

uint32_t LoadContext(EmitterState& s, uint32_t address, uint32_t offset, uint32_t type,
                     uint32_t alignment) {
	const auto at      = Binary(s, spv::OpIAdd, TypeU64(s), address, ConstantU64(s, offset));
	const auto pointer = Unary(s, spv::OpConvertUToPtr,
	                           TypePointer(s, spv::StorageClassPhysicalStorageBuffer, type), at);
	const auto value   = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpLoad, type, value, pointer, spv::MemoryAccessAlignedMask,
	                      alignment);
	return value;
}

} // namespace

uint32_t EmitWorkgroupIndex(EmitterState& s) {
	const auto group_x = EmitInputComponentU32(s, IR::StageInputKind::WorkgroupId, 0);
	const auto group_y = EmitInputComponentU32(s, IR::StageInputKind::WorkgroupId, 1);
	const auto group_z = EmitInputComponentU32(s, IR::StageInputKind::WorkgroupId, 2);
	const auto count_x = EmitInputComponentU32(s, IR::StageInputKind::NumWorkgroups, 0);
	const auto count_y = EmitInputComponentU32(s, IR::StageInputKind::NumWorkgroups, 1);
	const auto row     = EmitAddU32(s, group_y, EmitBinaryU32(s, spv::OpIMul, group_z, count_y));
	return EmitAddU32(s, group_x, EmitBinaryU32(s, spv::OpIMul, row, count_x));
}

namespace {

// The address of a workgroup's marks, at a word of them.
uint32_t CallMaskPointer(EmitterState& s, uint32_t workgroup, uint32_t word) {
	const auto dword = s.program.bindings.call_mask_dword;
	const auto base =
	    PackU64(s, EmitShaderDataDwordLoad(s, dword), EmitShaderDataDwordLoad(s, dword + 1));
	const auto offset = Binary(
	    s, spv::OpShiftLeftLogical, TypeU32(s),
	    Binary(s, spv::OpIAdd, TypeU32(s),
	           Binary(s, spv::OpIMul, TypeU32(s), workgroup, ConstantU32(s, IR::CallMaskWords)),
	           word),
	    ConstantU32(s, 2u));
	return Unary(
	    s, spv::OpConvertUToPtr, TypePhysicalU32Pointer(s),
	    Binary(s, spv::OpIAdd, TypeU64(s), base, Unary(s, spv::OpUConvert, TypeU64(s), offset)));
}

void ReturnUnless(EmitterState& s, uint32_t condition) {
	const auto run   = s.builder.AllocateId();
	const auto leave = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpSelectionMerge, run, spv::SelectionControlMaskNone);
	s.builder.AddFunction(spv::OpBranchConditional, condition, run, leave);
	EmitLabel(s, leave);
	s.builder.AddFunction(spv::OpReturn);
	EmitLabel(s, run);
}

uint32_t LoadU32(EmitterState& s, uint32_t pointer) {
	const auto value = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpLoad, TypeU32(s), value, pointer, spv::MemoryAccessAlignedMask,
	                      4u);
	return value;
}

} // namespace

uint32_t PointerAt(EmitterState& s, uint32_t base, uint32_t dword) {
	return Unary(
	    s, spv::OpConvertUToPtr, TypePhysicalU32Pointer(s),
	    Binary(s, spv::OpIAdd, TypeU64(s), base,
	           Unary(s, spv::OpUConvert, TypeU64(s),
	                 EmitBinaryU32(s, spv::OpShiftLeftLogical, dword, ConstantU32(s, 2u)))));
}

// Takes the lane this one stands for from the program's queue. Behind it come the lanes of the
// workgroups in no queue (gpu_call_queues.comp). One past the end of either leaves: the host then
// runs a wave without it.
void TakeQueuedLane(EmitterState& s) {
	using Queue      = IR::CallQueue;
	const auto dword = s.program.bindings.call_queue_dword;
	const auto base =
	    PackU64(s, EmitShaderDataDwordLoad(s, dword), EmitShaderDataDwordLoad(s, dword + 1u));
	const auto queue =
	    EmitAddU32(s,
	               EmitBinaryU32(s, spv::OpIMul, EmitShaderDataDwordLoad(s, dword + 2u),
	                             ConstantU32(s, sizeof(Queue) / 4u)),
	               ConstantU32(s, Queue::HeaderSize / 4u));
	const auto field = [&](size_t offset) {
		return LoadU32(
		    s, PointerAt(s, base,
		                 EmitAddU32(s, queue, ConstantU32(s, static_cast<uint32_t>(offset / 4u)))));
	};
	const auto* cs = ShaderWorkgroupInput(s.program.stage, s.input_info);
	const auto  lanes =
	    ConstantU32(s, std::max(cs->threads_num[0], 1u) * std::max(cs->threads_num[1], 1u) *
	                       std::max(cs->threads_num[2], 1u));
	const auto first      = field(offsetof(Queue, first));
	const auto listed     = EmitBinaryU32(s, spv::OpISub, field(offsetof(Queue, end)), first);
	const auto host_group = EmitAddU32(
	    s, EmitInputComponentU32(s, IR::StageInputKind::WorkgroupId, 0),
	    EmitBinaryU32(s, spv::OpIMul, EmitInputComponentU32(s, IR::StageInputKind::WorkgroupId, 1),
	                  ConstantU32(s, Queue::MaxWidth)));
	const auto listed_groups = EmitBinaryU32(
	    s, spv::OpUDiv,
	    EmitAddU32(s, listed, EmitBinaryU32(s, spv::OpISub, lanes, ConstantU32(s, 1u))), lanes);
	const auto in_list = Binary(s, spv::OpULessThan, TypeBool(s), host_group, listed_groups);
	// Counted from the first lane of its part.
	const auto place =
	    EmitAddU32(s,
	               EmitBinaryU32(s, spv::OpIMul,
	                             EmitBinaryU32(s, spv::OpISub, host_group,
	                                           Select(s, TypeU32(s), in_list, ConstantU32(s, 0u),
	                                                  listed_groups)),
	                             lanes),
	               EmitLocalInvocationIndex(s));
	const auto unlisted = EmitBinaryU32(
	    s, spv::OpIMul, LoadU32(s, PointerAt(s, base, ConstantU32(s, Queue::UnlistedOffset / 4u))),
	    lanes);
	ReturnUnless(s, Binary(s, spv::OpULessThan, TypeBool(s), place,
	                       Select(s, TypeU32(s), in_list, listed, unlisted)));
	const auto lane = EmitValueOrDefaultIfCondition(
	    s, in_list, TypeU32(s),
	    EmitAddU32(s, place,
	               EmitBinaryU32(s, spv::OpIMul, ConstantU32(s, IR::CallMaskGroups), lanes)),
	    [&] {
		    return LoadU32(s, PointerAt(s, base,
		                                EmitAddU32(s, EmitAddU32(s, first, place),
		                                           ConstantU32(s, Queue::ListOffset / 4u))));
	    });
	s.queued_lane = EmitBinaryU32(s, spv::OpUMod, lane, lanes);
	auto group    = EmitBinaryU32(s, spv::OpUDiv, lane, lanes);
	for (uint32_t axis = 0; axis < 2u; ++axis) {
		const auto count         = LoadU32(s, PointerAt(s, base, ConstantU32(s, axis)));
		s.queued_workgroup[axis] = EmitBinaryU32(s, spv::OpUMod, group, count);
		group                    = EmitBinaryU32(s, spv::OpUDiv, group, count);
	}
	s.queued_workgroup[2] = group;
}

void EmitLeaveWithoutCalls(EmitterState& s) {
	if (s.program.call_mask == 0u) return;
	if (s.program.call_queue) return TakeQueuedLane(s);
	const auto mask_dword = s.program.bindings.call_words_dword +
	                        static_cast<uint32_t>(s.program.call_functions.size());
	const auto workgroup  = EmitWorkgroupIndex(s);
	const auto marked =
	    Binary(s, spv::OpULessThan, TypeBool(s), workgroup, ConstantU32(s, IR::CallMaskGroups));
	const auto called =
	    EmitValueOrDefaultIfCondition(s, marked, TypeBool(s), ConstantBool(s, true), [&] {
		    auto found = ConstantU32(s, 0u);
		    for (uint32_t word = 0; word < IR::CallMaskWords; ++word) {
			    const auto bits  = EmitShaderDataDwordLoad(s, mask_dword + word);
			    const auto value = LoadU32(s, CallMaskPointer(s, workgroup, ConstantU32(s, word)));
			    found            = Binary(s, spv::OpBitwiseOr, TypeU32(s), found,
			                              Binary(s, spv::OpBitwiseAnd, TypeU32(s), value, bits));
		    }
		    return Binary(s, spv::OpINotEqual, TypeBool(s), found, ConstantU32(s, 0u));
	    });
	ReturnUnless(s, called);
}

uint32_t EmitGetCallFunction(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitShaderDataDwordLoad(ctx.state,
	                               ctx.state.program.bindings.call_words_dword + inst.Arg(0).U32());
}

// Both halves of an invocation's lanes leave with the first.
void EmitLeaveUnless(ValueEmitContext& ctx, const IR::Inst& inst) {
	if (ctx.half == 0) ReturnUnless(ctx.state, ctx.Arg(inst, 0));
}

// One lane of a subgroup marks the function they all call: its slot takes the address's low word,
// which tells it from another function of the slot.
void EmitReportCall(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	EmitIfCondition(s, ctx.Arg(inst, 1), [&] {
		if (s.program.queues_calls) {
			const auto workgroup = EmitWorkgroupIndex(s);
			const auto known     = Binary(s, spv::OpULessThan, TypeBool(s), workgroup,
			                              ConstantU32(s, IR::CallMaskGroups));
			EmitIfCondition(s, known, [&] {
				const auto dword = s.program.bindings.call_queue_dword;
				const auto base  = PackU64(s, EmitShaderDataDwordLoad(s, dword),
				                           EmitShaderDataDwordLoad(s, dword + 1u));
				const auto slot  = EmitBinaryU32(s, spv::OpShiftRightLogical,
				                                 EmitBinaryU32(s, spv::OpIMul, ctx.Arg(inst, 0),
				                                               ConstantU32(s, IR::CallMaskHash)),
				                                 ConstantU32(s, IR::CallMaskShift));
				const auto lane  = EmitAddU32(
				    s,
				    EmitBinaryU32(s, spv::OpIMul, workgroup, ConstantU32(s, s.program.wave_size)),
				    EmitLocalInvocationIndex(s));
				s.builder.AddFunction(spv::OpStore, PointerAt(s, base, lane),
				                      EmitBinaryU32(s, spv::OpBitwiseOr,
				                                    EmitShaderDataDwordLoad(s, dword + 2u), slot),
				                      spv::MemoryAccessAlignedMask, 4u);
			});
		}
		const auto elected = s.builder.AllocateId();
		s.builder.AddFunction(spv::OpGroupNonUniformElect, TypeBool(s), elected,
		                      ConstantU32(s, spv::ScopeSubgroup));
		EmitIfCondition(s, elected, [&] {
			const auto dword  = s.program.bindings.call_report_dword;
			const auto base   = PackU64(s, EmitShaderDataDwordLoad(s, dword),
			                            EmitShaderDataDwordLoad(s, dword + 1));
			const auto target = ctx.Arg(inst, 0);
			const auto slot   = Binary(s, spv::OpBitwiseAnd, TypeU32(s),
			                           Binary(s, spv::OpShiftRightLogical, TypeU32(s), target,
			                                  ConstantU32(s, IR::CallReportShift)),
			                           ConstantU32(s, IR::CallReportWords - 1u));
			// The report is the CPU's memory: a copy the GPU holds after the marks tells what is
			// there.
			const auto held = CallMaskPointer(s, ConstantU32(s, IR::CallMaskGroups), slot);
			EmitIfCondition(
			    s, Binary(s, spv::OpINotEqual, TypeBool(s), LoadU32(s, held), target), [&] {
				    s.builder.AddFunction(spv::OpStore, held, target, spv::MemoryAccessAlignedMask,
				                          4u);
				    const auto offset =
				        Binary(s, spv::OpShiftLeftLogical, TypeU32(s), slot, ConstantU32(s, 2u));
				    const auto at = Binary(s, spv::OpIAdd, TypeU64(s), base,
				                           Unary(s, spv::OpUConvert, TypeU64(s), offset));
				    s.builder.AddFunction(
				        spv::OpStore, Unary(s, spv::OpConvertUToPtr, TypePhysicalU32Pointer(s), at),
				        target, spv::MemoryAccessAlignedMask, 4u);
			    });
			const auto workgroup = EmitWorkgroupIndex(s);
			const auto marked    = Binary(s, spv::OpULessThan, TypeBool(s), workgroup,
			                              ConstantU32(s, IR::CallMaskGroups));
			EmitIfCondition(s, marked, [&] {
				const auto place = Binary(
				    s, spv::OpShiftRightLogical, TypeU32(s),
				    Binary(s, spv::OpIMul, TypeU32(s), target, ConstantU32(s, IR::CallMaskHash)),
				    ConstantU32(s, IR::CallMaskShift));
				const auto word =
				    Binary(s, spv::OpShiftRightLogical, TypeU32(s), place, ConstantU32(s, 5u));
				const auto bit =
				    Binary(s, spv::OpShiftLeftLogical, TypeU32(s), ConstantU32(s, 1u),
				           Binary(s, spv::OpBitwiseAnd, TypeU32(s), place, ConstantU32(s, 31u)));
				const auto marks = CallMaskPointer(s, workgroup, word);
				const auto unset =
				    Binary(s, spv::OpIEqual, TypeBool(s),
				           Binary(s, spv::OpBitwiseAnd, TypeU32(s), LoadU32(s, marks), bit),
				           ConstantU32(s, 0u));
				EmitIfCondition(s, unset, [&] {
					s.builder.AddFunction(spv::OpAtomicOr, TypeU32(s), s.builder.AllocateId(),
					                      marks, ConstantU32(s, spv::ScopeDevice),
					                      ConstantU32(s, spv::MemorySemanticsMaskNone), bit);
				});
			});
		});
	});
}

// Flag 1 also takes a mirror that leaves out the instances the host has no mirror of yet.
uint32_t EmitRayQueryValid(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      s       = ctx.state;
	const auto address = ContextAddress(s);
	const auto present = Binary(s, spv::OpINotEqual, TypeBool(s), address, ConstantU64(s, 0));
	return EmitValueOrDefaultIfCondition(s, present, TypeBool(s), ConstantBool(s, false), [&] {
		const uint32_t word = inst.Flags<uint32_t>() != 0 ? 12 : 0;
		return Binary(s, spv::OpINotEqual, TypeBool(s),
		              LoadContext(s, address, word, TypeU32(s), 4), ConstantU32(s, 0));
	});
}

// Only a finite ray with a nonnegative t_max is traced: any other starts a query that culls every
// instance, a miss as in the guest's traversal.
void EmitRayQueryInitialize(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	EmitIfCondition(s, ctx.Arg(inst, 8), [&] {
		const auto              f = TypeF32(s), b = TypeBool(s), zero = ConstantF32Value(s, 0.0f);
		std::array<uint32_t, 7> ray {};
		for (uint32_t i = 0; i < ray.size(); ++i) {
			ray[i] = Unary(s, spv::OpBitcast, f, ctx.Arg(inst, i));
		}
		auto traced = Binary(s, spv::OpFOrdGreaterThanEqual, b, ray[6], zero);
		for (uint32_t i = 0; i < 6; ++i) {
			const auto finite = Binary(s, spv::OpFOrdLessThan, b, EmitFAbsValue(s, ray[i]),
			                           ConstantF32(s, 0x7f800000u));
			traced            = Binary(s, spv::OpLogicalAnd, b, traced, finite);
		}
		for (auto& value: ray) {
			value = Select(s, f, traced, value, zero);
		}
		const auto vector = [&](uint32_t first) {
			const auto result = s.builder.AllocateId();
			s.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(s, 3), result,
			                      ray[first], ray[first + 1], ray[first + 2]);
			return result;
		};
		const auto structure = Unary(s, spv::OpConvertUToAccelerationStructureKHR,
		                             s.builder.Type(spv::OpTypeAccelerationStructureKHR),
		                             LoadContext(s, ContextAddress(s), 16, TypeU64(s), 8));
		s.builder.AddFunction(spv::OpRayQueryInitializeKHR, RayQuery(s), structure,
		                      ConstantU32(s, 0),
		                      Select(s, TypeU32(s), traced, ctx.Arg(inst, 7), ConstantU32(s, 0)),
		                      vector(0), zero, vector(3), ray[6]);
	});
}

uint32_t EmitRayQueryProceed(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeBool(s), ConstantBool(s, false),
	    [&] { return Unary(s, spv::OpRayQueryProceedKHR, TypeBool(s), RayQuery(s)); });
}

// The mirror's SBT offset of an instance is its first prim record.
uint32_t EmitRayQueryCandidate(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeU32Vector(s, 4), ConstantU32CompositeZero(s, 4), [&] {
		    const auto query = RayQuery(s), candidate = ConstantU32(s, Candidate);
		    const auto get = [&](spv::Op op, uint32_t type) {
			    return Binary(s, op, type, query, candidate);
		    };
		    const auto bits =
		        Unary(s, spv::OpBitcast, TypeU32Vector(s, 2),
				      get(spv::OpRayQueryGetIntersectionBarycentricsKHR, TypeF32Vector(s, 2)));
		    const auto record =
		        Binary(s, spv::OpIAdd, TypeU32(s),
				       get(spv::OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR,
				           TypeU32(s)),
				       get(spv::OpRayQueryGetIntersectionPrimitiveIndexKHR, TypeU32(s)));
		    const auto u = s.builder.AllocateId(), v = s.builder.AllocateId();
		    s.builder.AddFunction(spv::OpCompositeExtract, TypeU32(s), u, bits, 0u);
		    s.builder.AddFunction(spv::OpCompositeExtract, TypeU32(s), v, bits, 1u);
		    const auto t      = Unary(s, spv::OpBitcast, TypeU32(s),
			                          get(spv::OpRayQueryGetIntersectionTKHR, TypeF32(s)));
		    const auto result = s.builder.AllocateId();
		    s.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(s, 4), result, t, u, v,
			                      record);
		    return result;
	    });
}

// Instance i of the mirror has custom index i: the guest record at i * 128 in the instance array.
uint32_t EmitRayQueryCandidateInstance(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(s, ctx.Arg(inst, 0), TypeU64(s), ConstantU64(s, 0), [&] {
		const auto index  = Binary(s, spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR,
		                           TypeU32(s), RayQuery(s), ConstantU32(s, Candidate));
		const auto offset = Binary(s, spv::OpShiftLeftLogical, TypeU64(s),
		                           Unary(s, spv::OpUConvert, TypeU64(s), index), ConstantU32(s, 7));
		return Binary(s, spv::OpIAdd, TypeU64(s),
		              LoadContext(s, ContextAddress(s), 24, TypeU64(s), 8), offset);
	});
}

uint32_t EmitRayQueryCandidateFrontFace(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeBool(s), ConstantBool(s, false), [&] {
		    return Binary(s, spv::OpRayQueryGetIntersectionFrontFaceKHR, TypeBool(s), RayQuery(s),
			              ConstantU32(s, Candidate));
	    });
}

void EmitRayQueryConfirm(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	EmitIfCondition(s, ctx.Arg(inst, 0), [&] {
		s.builder.AddFunction(spv::OpRayQueryConfirmIntersectionKHR, RayQuery(s));
	});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
