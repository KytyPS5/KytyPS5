#version 450 core
#extension GL_EXT_samplerless_texture_functions : require

layout(binding = 0, set = 0) uniform texture2DMS src_tex;

layout(push_constant, std430) uniform Params {
	uint sample_index;
	uint _pad0;
	uint _pad1;
	uint _pad2;
} params;

layout(location = 0) out vec4 out_color;

void main() {
	const ivec2 coord = ivec2(gl_FragCoord.xy);
	out_color        = vec4(texelFetch(src_tex, coord, int(params.sample_index)).x);
}
