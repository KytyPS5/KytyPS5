#pragma once

#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/ir/Reg.h"
#include "graphics/shader/recompiler/ir/Value.h"

#include <array>
#include <initializer_list>
#include <list>
#include <span>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

// A standard list provides stable instruction addresses without adding an intrusive-container
// dependency.
class Block {
public:
	using InstructionList = std::list<Inst>;
	using iterator        = InstructionList::iterator;
	using const_iterator  = InstructionList::const_iterator;

	Block() = default;
	~Block();

	Block(const Block&)            = delete;
	Block& operator=(const Block&) = delete;
	Block(Block&&)                 = delete;
	Block& operator=(Block&&)      = delete;

	Inst&    AppendNewInst(ValueOpcode opcode, std::initializer_list<Value> args = {},
	                       uint64_t flags = 0);
	iterator PrependNewInst(iterator insertion_point, ValueOpcode opcode,
	                        std::initializer_list<Value> args = {}, uint64_t flags = 0);
	void     AddBranch(Block* block);
	void     RemoveBranch(Block* block);

	[[nodiscard]] InstructionList&        Instructions();
	[[nodiscard]] const InstructionList&  Instructions() const;
	[[nodiscard]] std::span<Block* const> ImmPredecessors() const;
	[[nodiscard]] std::span<Block* const> ImmSuccessors() const;
	[[nodiscard]] uint32_t Definition() const { return definition; }
	void SetDefinition(uint32_t value) const { definition = value; }

	iterator       begin();
	const_iterator begin() const;
	iterator       end();
	const_iterator end() const;
	bool           empty() const;

	struct SwitchCase {
		uint32_t value;
		Block*   target;
	};
	struct Terminator {
		CFG::TerminatorKind     kind           = CFG::TerminatorKind::Return;
		Block*                  true_block     = nullptr;
		Block*                  false_block    = nullptr;
		Block*                  merge_block    = nullptr;
		Block*                  continue_block = nullptr;
		std::vector<SwitchCase> cases;
		bool                    indexed     = false;
		bool                    loop_header = false;
	};
	uint32_t   id       = 0;
	uint32_t   start_pc = 0;
	uint32_t   end_pc   = 0;
	Terminator terminator;
	// A conditional branch takes its condition, and an indirect branch its selector, from the
	// argument of the block's Reference or ReferenceU32 instruction, which value replacement
	// updates.
	[[nodiscard]] Value Condition() const;
	[[nodiscard]] Value IndirectTarget() const;
	void                SetCondition(Value value);
	void                SetIndirectTarget(Value value);

	// The SSA pass's definitions of SGPRs, their thread-bit and mask-tag views, VGPRs, SCC, EXEC,
	// EXEC_LO/HI, VCC, VCC_LO/HI and M0 in this block.
	std::array<Value, 3 * NumScalarRegs + NumVectorRegs + 8> ssa_values {};

private:
	[[nodiscard]] Value BranchArg(ValueOpcode opcode) const;
	void                SetBranch(ValueOpcode opcode, Value value);

	InstructionList     instructions;
	std::vector<Block*> predecessors;
	std::vector<Block*> successors;
	Inst*               branch     = nullptr;
	mutable uint32_t    definition = 0;
};

using BlockList = std::vector<Block*>;

} // namespace Libs::Graphics::ShaderRecompiler::IR
