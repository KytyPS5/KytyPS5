#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

inline constexpr uint32_t MOVRELS_GROUP_SIZE = 8u;

// V_MOVRELS and V_MOVRELD compare M0 with every VGPR index they may reach. Folds to false each
// comparison that an upper bound of M0 rules out; constant propagation then drops the VGPRs past
// that bound.
void PruneMovRelCandidates(const BlockList& blocks);

} // namespace Libs::Graphics::ShaderRecompiler::IR
