#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <gtest/gtest.h>

#include <algorithm>

namespace {

using namespace Libs::Graphics::ShaderRecompiler;

constexpr uint32_t Sopp(uint32_t opcode, uint32_t dwords = 0) {
	return 0xbf800000u | (opcode << 16u) | dwords;
}
// s_cmp_lt_u32 sN, 2
constexpr uint32_t LessThanTwo(uint32_t sgpr) {
	return 0xbf0a0000u | (130u << 8u) | sgpr;
}
// s_mov_b32 sN, constant
constexpr uint32_t Move(uint32_t sgpr, uint32_t constant) {
	return 0xbe800300u | (sgpr << 16u) | (128u + constant);
}

constexpr uint32_t EndProgram = 1, Branch = 2, BranchSccZero = 4;

// `if (s0 < 2) { if (s1 < 2) C else B } else A`, laid out with each test branching to its
// farther arm and C jumping over B and A to the merge. Goto elimination must nest both selections
// as if/else, without a dispatch selection that re-tests route variables.
TEST(ShaderStructurize, ElseIfChainNestsWithoutRouteDispatch) {
	const uint32_t code[] = {
	    LessThanTwo(0), Sopp(BranchSccZero, 6), // to A
	    LessThanTwo(1), Sopp(BranchSccZero, 2), // to B
	    Move(2, 1),     Sopp(Branch, 3),        // C, to M
	    Move(2, 2),     Sopp(Branch, 1),        // B, to M
	    Move(2, 3),                             // A
	    Sopp(EndProgram),                       // M
	};
	Decoder::Program program;
	Decoder::DecodeProgram(code, program);
	const auto graph = CFG::Structurize(CFG::BuildGraph(program));

	ASSERT_EQ(graph.failure_kind, CFG::FailureKind::None);
	EXPECT_EQ(std::ranges::count(graph.blocks, CFG::TerminatorKind::ConditionalBranch,
	                             [](const auto& block) { return block.terminator.kind; }),
	          2);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
