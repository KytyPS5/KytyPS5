#pragma once

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct Program;

// A vector register keeps its value on the lanes a write leaves out, so each write under EXEC
// selects between the new value and the old one. Few of the old ones are read again: this drops
// those that no lane reads, and the registers they hold on the host. Returns how many it dropped.
uint32_t DropInactiveLaneValues(Program& program);

} // namespace Libs::Graphics::ShaderRecompiler::IR
