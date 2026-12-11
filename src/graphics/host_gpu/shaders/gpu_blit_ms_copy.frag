#version 450 core
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require

#include "gpu_tiler_color.inc"

#if defined(SRC_UINT)
layout(binding = 0, set = 0) uniform utexture2DMS src_tex;
#else
layout(binding = 0, set = 0) uniform texture2DMS src_tex;
#endif

#if defined(DST_UINT)
layout(location = 0) out uvec4 out_color;
#endif

layout(push_constant, std430) uniform Params {
	uint src_transform;
	uint dst_transform;
	uint src_kind;
	uint dst_kind;
} params;

void main() {
	const ivec2 coord = ivec2(gl_FragCoord.xy);
	uint  words[4]  = uint[4](0u, 0u, 0u, 0u);
	float depth     = 0.0;
#if defined(SRC_UINT)
	const uvec4 px = texelFetch(src_tex, coord, gl_SampleID);
	words          = uint[4](px.x, px.y, px.z, px.w);
#else
	const float d = texelFetch(src_tex, coord, gl_SampleID).x;
	depth         = d;
	// src_kind: 0 = D32 float, 1 = D16 unorm, 2 = D24 unorm, 3 = S8 unorm.
	if (params.src_kind == 0u) {
		words[0] = floatBitsToUint(d);
	} else if (params.src_kind == 1u) {
		words[0] = uint(round(d * 65535.0));
	} else if (params.src_kind == 2u) {
		words[0] = uint(round(d * 16777215.0));
	} else {
		words[0] = uint(round(d * 255.0));
	}
#endif
	// Match TileManager::TransformColor: undo the source order, then apply the destination one.
	if (params.src_transform != 0u || params.dst_transform != 0u) {
		uvec2 value = uvec2(words[0], words[1]);
		value       = transform_color(value, params.src_transform, false);
		value       = transform_color(value, params.dst_transform, true);
		words[0]    = value.x;
		words[1]    = value.y;
	}
#if defined(DST_UINT)
	out_color = uvec4(words[0], words[1], words[2], words[3]);
#else
	float out_depth;
#if defined(SRC_FLOAT)
	// dst_kind matches src_kind numbering; kind 3 (stencil) has no depth encoding.
	if (params.src_kind == params.dst_kind || params.src_kind == 3u) {
		out_depth = depth;
	} else if (params.src_kind == 2u && params.dst_kind == 0u) {
		out_depth = uintBitsToFloat(words[0]);
	} else if (params.src_kind == 0u && params.dst_kind == 2u) {
		out_depth = float(words[0] & 0x00ffffffu) / 16777215.0;
	} else {
		out_depth = depth;
	}
#else
	if (params.dst_kind == 0u) {
		out_depth = uintBitsToFloat(words[0]);
	} else if (params.dst_kind == 1u) {
		out_depth = float(words[0] & 0xffffu) / 65535.0;
	} else {
		out_depth = float(words[0] & 0x00ffffffu) / 16777215.0;
	}
#endif
	gl_FragDepth = out_depth;
#endif
}
