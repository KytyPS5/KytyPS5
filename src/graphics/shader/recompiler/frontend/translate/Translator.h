#pragma once

#include "common/assert.h"
#include "graphics/shader/recompiler/frontend/translate/Translate.h"
#include "graphics/shader/recompiler/ir/IREmitter.h"

#include <array>
#include <optional>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Frontend {

inline const Decoder::Operand& SourceAt(const Decoder::Instruction& inst, uint32_t index) {
	switch (index) {
		case 0: return inst.src0;
		case 1: return inst.src1;
		case 2: return inst.src2;
		case 3: return inst.src3;
		default: EXIT("decoded source operand index is out of range");
	}
}

inline Decoder::Operand ConditionOperand(Decoder::OperandKind kind) {
	Decoder::Operand operand;
	operand.kind = kind;
	return operand;
}

// Per VGPR, the pcs of its first V_WRITELANE_B32 and its last V_READLANE_B32.
using LaneSpills = std::array<std::pair<uint32_t, uint32_t>, IR::NumVectorRegs>;
inline constexpr LaneSpills NoLaneSpills {};

class Translator {
public:
	Translator(IR::Program& program, IR::Block* block, uint32_t vector_limit,
	           const LaneSpills& lane_spills, uint8_t float_mode)
	    : program(program), ir(block), current_vector_limit(vector_limit), lane_spills(lane_spills),
	      float_mode(float_mode) {}

	// A program of a call group keeps each lane's state in `reg` (LaneState). `drops`: in this
	// block EXEC may take lanes the program dropped, and leaves them out.
	enum class LaneState : uint32_t { Undecided, Own, Dropped };
	void KeepLaneState(IR::VectorReg reg, bool drops) {
		lane_state  = reg;
		drops_lanes = drops;
	}
	void SetLanes(Decoder::Program::Lanes lanes);

	void TranslateInstruction(const Decoder::Instruction& inst);
	// Saves the scalar registers of call `call`, or starts a function it runs from them.
	void CallState(uint32_t call, bool restore);
	// A program that runs functions apart keeps in `reg` whether a lane entered one.
	void KeepEntered(IR::VectorReg reg) { entered = reg; }
	void StartCall() {
		if (entered) ir.SetVectorReg(*entered, IR::U32(IR::Value(0u)));
	}
	void EnterFunction();
	void ReportCall(uint32_t reg);
	// Ends the program for a wave none of whose lanes it still runs, once all calls are made.
	// `first`: as LaneGroup::first.
	void LeaveWithoutLanes(bool first);
	void LeaveFunction(const std::bitset<128>& written);
	bool lane_branch = false; // The block ends in a branch each lane takes by itself.
	void TranslateEmbeddedFetch(const Decoder::Instruction& inst, uint32_t attribute,
	                            uint32_t component_count, const ShaderBufferResource& resource);
	void AddBranchCondition(const CFG::Graph& graph, const CFG::BasicBlock& source,
	                        IR::Block& info);

private:
	Decoder::Operand DestinationOperand(const Decoder::Instruction& inst);
	Decoder::Operand OffsetOperand(const Decoder::Operand& operand, uint32_t offset);
	Decoder::Operand ScalarDestinationOperand(const Decoder::Operand& operand, uint32_t offset);
	Decoder::Operand PlainOperand(const Decoder::Operand& operand);
	std::array<IR::U32, 2> BallotMask(IR::U1 value);
	std::array<IR::U32, 2> ExecMask();
	std::array<IR::U32, 2> PresentMask();
	IR::U1                 LiveLanes();
	void                   SetExec(IR::U1 value);
	std::array<IR::U32, 2> VectorMask(IR::U1 value);
	IR::U32                ReadRawU32(const Decoder::Operand& operand);
	IR::U32                ReadScalarCode(uint32_t code);
	IR::U32                ApplyBitSourceModifiers(const Decoder::Operand& operand, IR::U32 value);
	IR::Value              ReadOperand(const Decoder::Operand& operand, IR::Type type);
	IR::U1                 ThreadBit(const std::array<IR::U32, 2>& mask);
	IR::U1                 HalfThreadBit(bool high, IR::U32 word);
	void                   WriteRawU32(const Decoder::Operand& operand, IR::U32 value);
	IR::F32                ApplyF32ResultModifiers(const Decoder::Operand& operand, IR::F32 value);
	void                   WriteOperand(const Decoder::Operand& operand, IR::Value value);
	IR::U32                PackHalf2x16(IR::F32 low, IR::F32 high);
	void                   Write16Bits(const Decoder::Operand& operand, IR::U32 value);
	void                   WriteF16(const Decoder::Operand& operand, IR::F32 value);
	IR::U32                ReadU32(const Decoder::Operand& operand);
	std::array<IR::U32, 2> ReadU32Pair(const Decoder::Operand& operand);
	IR::U64                ReadU64(const Decoder::Operand& operand);
	IR::F32 ReadF16LaneAsF32(const Decoder::Operand& operand, bool high_lane, bool flush_denorms = false);
	IR::F32 ReadF16AsF32(const Decoder::Operand& operand);
	IR::F32 ReadMixF32(const Decoder::Operand& operand);
	IR::U32 ReadU16LaneAsU32(const Decoder::Operand& operand, bool high_lane, bool sign_extend);
	IR::U32 ReadU16AsU32(const Decoder::Operand& operand, bool sign_extend);
	IR::U32 Read16LaneBits(const Decoder::Operand& operand, bool high_lane);
	std::array<IR::U32, 2> ExtractU64(IR::U64 value);
	void    WriteU32Pair(const Decoder::Operand& operand, const std::array<IR::U32, 2>& value);
	IR::U32 ConditionBit(const Decoder::Operand& operand);
	IR::U1  ReadMask(const Decoder::Operand& operand);
	IR::U1  ReadMaskValid(const Decoder::Operand& operand);
	void    WriteMask(const Decoder::Operand& operand, IR::U1 value,
	                  const std::array<IR::U32, 2>& mask, bool write_64 = false);
	void    WriteVectorMask(const Decoder::Operand& operand, IR::U1 value);
	IR::U1  WrittenScc(const Decoder::Operand& operand, IR::U1 result_scc, bool write_64 = false);

	IR::MemoryFlags AddMemoryInfo(const IR::MemoryInfo& memory, uint32_t pc);
	IR::ExportFlags AddExportInfo(const Decoder::Instruction& inst);
	struct AddressOperands {
		IR::Value resource;
		IR::Value low;
		IR::Value high;
	};
	struct BufferAddress {
		IR::U32 index;
		IR::U32 offset;
		IR::U32 soffset;
	};
	AddressOperands ReadAddressOperands(const Decoder::Instruction& inst, uint32_t first_source);
	IR::U32         GetResourceDword(uint32_t index, uint32_t dword);
	IR::Value       GetBufferResource(const IR::MemoryInfo& memory);
	IR::Value       GetAddressResource(IR::Value low, IR::Value high);
	IR::Value       GetScalarAddressResource(uint32_t base);
	IR::Value       GetImageResource(const IR::MemoryInfo& memory);
	IR::Value       GetSamplerResource(const IR::MemoryInfo& memory);
	IR::Value     MakeImageAddress(const Decoder::Instruction& inst, const Decoder::Operand& base);
	IR::Value     ConstructU32x4(const Decoder::Operand& base, uint32_t count);
	void          WriteImageComponents(const Decoder::Operand& dst, IR::Value value,
	                                   const IR::MemoryInfo& memory, uint32_t component_limit);
	BufferAddress ReadBufferAddress(const Decoder::Instruction& inst, uint32_t source_offset);
	IR::U32       WidenSubdword(IR::Value value, uint32_t bits, bool sign);
	IR::Value     NarrowSubdword(IR::U32 value, uint32_t bits);
	void          S_LOAD(const Decoder::Instruction& inst, bool raw);
	void          BUFFER_LOAD(const Decoder::Instruction& inst);
	void          BUFFER_STORE(const Decoder::Instruction& inst);
	void          BUFFER_ATOMIC(const Decoder::Instruction& inst, IR::ValueOpcode opcode);
	void          IMAGE_ATOMIC(const Decoder::Instruction& inst, IR::ValueOpcode opcode32,
	                           IR::ValueOpcode opcode64 = IR::ValueOpcode::Count);
	void DS_ATOMIC(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool returns_value);
	void FLAT_LOAD(const Decoder::Instruction& inst);
	void FLAT_STORE(const Decoder::Instruction& inst);
	void IMAGE_GET_RESINFO(const Decoder::Instruction& inst);
	void IMAGE_GET_LOD(const Decoder::Instruction& inst);
	void IMAGE_LOAD(const Decoder::Instruction& inst);
	void IMAGE_STORE(const Decoder::Instruction& inst);
	void IMAGE_SAMPLE(const Decoder::Instruction& inst);
	void IMAGE_GATHER(const Decoder::Instruction& inst);
	IR::U32   DsAddress(const Decoder::Instruction& inst, IR::U32 address);
	IR::Value LoadSharedU32(uint32_t width, IR::U32 address, const IR::MemoryInfo& memory,
	                        uint32_t pc);
	IR::Value ExtractSharedU32(IR::Value value, uint32_t width, uint32_t index);
	void WriteSharedU32(uint32_t width, IR::U32 address, const std::array<IR::Value, 4>& values,
	                    const IR::MemoryInfo& memory, uint32_t pc);
	void DS_READ(const Decoder::Instruction& inst);
	void IMAGE_BVH8(const Decoder::Instruction& inst);
	void DS_BVH_STACK(const Decoder::Instruction& inst);
	void DS_READ2(const Decoder::Instruction& inst);
	void DS_WRITE(const Decoder::Instruction& inst);
	void DS_WRITE2(const Decoder::Instruction& inst);
	void DS_APPEND_CONSUME(const Decoder::Instruction& inst, IR::ValueOpcode opcode);
	void DS_ADDTID(const Decoder::Instruction& inst, bool write);
	void DS_SWIZZLE_B32(const Decoder::Instruction& inst);
	void DS_PERMUTE(const Decoder::Instruction& inst, bool backward);
	void DS_ORDERED_COUNT(const Decoder::Instruction& inst);

	IR::F32 SelectF32(IR::U1 condition, IR::F32 true_value, IR::F32 false_value);
	IR::U32 PackU16Lanes(IR::U32 low, IR::U32 high);
	IR::U32 Saturate16(IR::U32 value, bool signed_value);
	void EmitCompareResult(const Decoder::Instruction& inst, IR::U1 value, bool scalar);
	void EmitCompareConstant(const Decoder::Instruction& inst, bool value, bool scalar);
	void EmitIntegerCompare(const Decoder::Instruction& inst, IR::ValueOpcode opcode, IR::Type type,
	                        bool scalar, bool swap_operands = false);
	void EmitInteger16Compare(const Decoder::Instruction& inst, IR::ValueOpcode opcode,
	                          bool signed_value);
	void EmitFloatCompare(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool half);
	void EmitFloatOrderedCompare(const Decoder::Instruction& inst, bool ordered,
	                             IR::Type type = IR::Type::F32);
	void EmitFloatClassCompare(const Decoder::Instruction& inst, bool half = false);
	void V_CVT_F32_UBYTE(const Decoder::Instruction& inst, uint32_t byte_index);
	void V_CVT_F32_U32(const Decoder::Instruction& inst);
	void V_CVT_F32_I32(const Decoder::Instruction& inst);
	void V_CVT_U32_F32(const Decoder::Instruction& inst);
	void V_CVT_I32_F32(const Decoder::Instruction& inst);
	void V_CVT_F16_F32(const Decoder::Instruction& inst);
	void V_CVT_F32_F16(const Decoder::Instruction& inst);
	void V_CVT_F16_16(const Decoder::Instruction& inst, bool signed_value);
	void V_CVT_16_F16(const Decoder::Instruction& inst, bool signed_value);
	void V_CVT_RPI_I32_F32(const Decoder::Instruction& inst);
	void V_CVT_FLR_I32_F32(const Decoder::Instruction& inst);
	void V_FREXP_EXP_I32_F32(const Decoder::Instruction& inst);
	void V_CVT_OFF_F32_I4(const Decoder::Instruction& inst);
	void V_CVT_PKRTZ_F16_F32(const Decoder::Instruction& inst);
	void V_CVT_PKNORM_F32(const Decoder::Instruction& inst, IR::ValueOpcode opcode);
	void V_CVT_PK_U8_F32(const Decoder::Instruction& inst);
	void V_CVT_PK_16_32(const Decoder::Instruction& inst, bool signed_value);
	void V_PACK_B32_F16(const Decoder::Instruction& inst);
	void PackedFloat16(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool accumulator,
	                   bool quiet_snan);
	void Float16Unary(const Decoder::Instruction& inst, IR::ValueOpcode opcode,
	                  bool invalid_negative);
	void Float16Trig(const Decoder::Instruction& inst, IR::ValueOpcode opcode);
	void Float16Binary(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool reverse);
	void Float16Ternary(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool accumulator,
	                    bool mix);
	void FloatUnary(const Decoder::Instruction& inst, IR::ValueOpcode opcode);
	void V_FRACT(const Decoder::Instruction& inst, IR::Type type);
	void FloatBinary(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool reverse);
	void FloatTernary(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool accumulator,
	                  bool mix);
	void V_FREXP_MANT_F32(const Decoder::Instruction& inst);
	void V_DOT2C_F32_F16(const Decoder::Instruction& inst);
	void V_CUBEID_F32(const Decoder::Instruction& inst);
	void V_CUBESC_F32(const Decoder::Instruction& inst);
	void V_CUBETC_F32(const Decoder::Instruction& inst);
	void V_CUBEMA_F32(const Decoder::Instruction& inst);
	void FloatCube(const Decoder::Instruction& inst, uint32_t result_kind);
	void Integer16Shift(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool arithmetic);
	void Integer16Binary(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool sign);
	void Integer16Ternary(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool sign);
	void Integer16Mad(const Decoder::Instruction& inst, bool sign);
	void PackedInteger16Shift(const Decoder::Instruction& inst, IR::ValueOpcode opcode,
	                          bool arithmetic);
	void PackedInteger16Binary(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool sign);
	void PackedInteger16Mad(const Decoder::Instruction& inst, bool sign);
	void S_U64_MASK(const Decoder::Instruction& inst, IR::ValueOpcode logical_opcode,
	                IR::ValueOpcode bit_opcode, bool negate_rhs, bool negate_result, bool unary);
	IR::U1 U64MaskBinary(const Decoder::Instruction& inst, IR::ValueOpcode opcode, bool negate_rhs,
	                     bool negate_result);
	void SimpleInteger(const Decoder::Instruction& inst, IR::ValueOpcode opcode, IR::Type type,
	                   bool reverse, bool mask_shift_count, bool update_scc);
	void S_ASHR_I64(const Decoder::Instruction& inst);
	void ComposedIntegerBinary(const Decoder::Instruction& inst, IR::ValueOpcode opcode,
	                           bool negate_rhs, bool negate_result, bool update_scc);
	void Integer3(const Decoder::Instruction& inst, IR::ValueOpcode inner, IR::ValueOpcode outer);
	void S_FF_I32_B64(const Decoder::Instruction& inst, bool find_zero, bool from_msb, bool sign);
	void V_FFBH_32(const Decoder::Instruction& inst, bool sign);
	void Integer24(const Decoder::Instruction& inst, bool sign, bool addend, bool high = false);
	void V_MAD_U64_U32(const Decoder::Instruction& inst);
	void V_SAD_U32(const Decoder::Instruction& inst);
	void V_MSAD_U8(const Decoder::Instruction& inst);
	void S_BITSET_B32(const Decoder::Instruction& inst, bool set);
	void S_BITSET_B64(const Decoder::Instruction& inst, bool set);
	void V_BCNT_U32_B32(const Decoder::Instruction& inst);
	void V_MBCNT_U32_B32(const Decoder::Instruction& inst, bool low);
	void S_BITREPLICATE_B64_B32(const Decoder::Instruction& inst);
	void S_QUADMASK(const Decoder::Instruction& inst, bool is64);
	void BFM_B32(const Decoder::Instruction& inst);
	IR::U32 RightMask32(IR::U32 count);
	void    S_BFM_B64(const Decoder::Instruction& inst);
	void    S_BFE_U32(const Decoder::Instruction& inst, bool sign);
	void    S_BFE_U64(const Decoder::Instruction& inst);
	void    V_BFE_U32(const Decoder::Instruction& inst, bool sign);
	void    V_BFI_B32(const Decoder::Instruction& inst);
	void    S_BITCMP_B32(const Decoder::Instruction& inst, bool expected);
	void    S_BITCMP_B64(const Decoder::Instruction& inst, bool expected);
	void    V_ALIGN_B32(const Decoder::Instruction& inst, bool byte_offset);
	void    V_PERM_B32(const Decoder::Instruction& inst);
	void    V_CNDMASK_B32(const Decoder::Instruction& inst);
	void    PackB16(const Decoder::Instruction& inst, bool high0, bool high1);

	void S_SUBVECTOR_LOOP(const Decoder::Instruction& inst, bool begin);
	void S_SAVEEXEC(const Decoder::Instruction& inst, IR::ValueOpcode operation, bool negate_exec,
	                bool negate_source, bool write_64);
	void ADD_U32(const Decoder::Instruction& inst, bool vector, bool use_carry_in);
	void SUB_U32(const Decoder::Instruction& inst, bool vector, bool reverse);
	void SUBB_U32(const Decoder::Instruction& inst, bool vector, bool reverse);
	void S_ABSDIFF_I32(const Decoder::Instruction& inst);
	void S_ADD_SUB_I32(const Decoder::Instruction& inst, bool subtract);
	void S_LSHL_ADD_U32(const Decoder::Instruction& inst, uint32_t shift_amount);
	void ScalarMinMax32(const Decoder::Instruction& inst, IR::ValueOpcode value_opcode,
	                    IR::ValueOpcode compare_opcode);
	void EmitControlNop();
	void S_WAITCNT_VSCNT(const Decoder::Instruction& inst);
	void S_BARRIER();
	void S_SENDMSG(const Decoder::Instruction& inst);
	void S_TTRACEDATA();
	void S_INST_PREFETCH();
	void S_GETPC_B64(const Decoder::Instruction& inst);
	void S_CSELECT_B32(const Decoder::Instruction& inst);
	void ScalarSelect64(const Decoder::Instruction& inst, const Decoder::Operand& false_source);
	void MOV_B32(const Decoder::Instruction& inst, bool apply_float_modifiers);
	void S_MOV_B64(const Decoder::Instruction& inst);
	void S_WQM(const Decoder::Instruction& inst, bool wide);
	void V_MOVRELS_B32(const Decoder::Instruction& inst);
	void V_MOVRELD_B32(const Decoder::Instruction& inst);
	void V_READFIRSTLANE_B32(const Decoder::Instruction& inst);
	void V_READLANE_B32(const Decoder::Instruction& inst);
	void V_WRITELANE_B32(const Decoder::Instruction& inst);
	void V_PERMLANE16_B32(const Decoder::Instruction& inst, bool x16);
	void V_INTERP_P2_F32(const Decoder::Instruction& inst);
	void V_INTERP_P2_F16(const Decoder::Instruction& inst);
	void V_INTERP_MOV_F32(const Decoder::Instruction& inst);
	void EXP(const Decoder::Instruction& inst);

	void EmitScalar(const Decoder::Instruction& inst);
	void EmitVector(const Decoder::Instruction& inst);
	void EmitInterpolation(const Decoder::Instruction& inst);
	void EmitMemory(const Decoder::Instruction& inst);
	static void FailMissingTranslation(const Decoder::Instruction& inst);

	IR::Program&      program;
	IR::IREmitter     ir;
	IR::U1            instruction_branch_condition;
	Decoder::Opcode   current_opcode       = Decoder::Opcode::UNKNOWN;
	uint32_t          current_pc           = 0;
	uint32_t          current_vector_limit = 1;
	const LaneSpills& lane_spills;
	uint8_t           float_mode;
	std::optional<IR::VectorReg> lane_state;
	bool                         drops_lanes = false;
	std::optional<IR::VectorReg> entered;
};

} // namespace Libs::Graphics::ShaderRecompiler::Frontend
