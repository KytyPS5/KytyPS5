#version 450 core
#extension GL_GOOGLE_include_directive : require

layout(std430, binding = 0) readonly buffer Htile {
	uint words[];
} htile;

layout(push_constant) uniform Parameters {
	uint first_word;
	uint pitch_blocks;
	uint slice_xor;
	uint state_mask;
} parameters;

#include "gpu_htile.inc"

void main() {
	const uint word = htile.words[WordIndex(uvec2(gl_FragCoord.xy), parameters.first_word,
	                                        parameters.pitch_blocks, parameters.slice_xor)];
	if ((word & parameters.state_mask) != 0u) {
		discard;
	}
}
