#version 450 core
#extension GL_EXT_samplerless_texture_functions : require

#if defined(FIRST_SAMPLE_UINT)
layout(binding = 0, set = 0) uniform utexture2DMS source;
layout(location = 0) out uvec4 color;
#elif defined(FIRST_SAMPLE_SINT)
layout(binding = 0, set = 0) uniform itexture2DMS source;
layout(location = 0) out ivec4 color;
#else
layout(binding = 0, set = 0) uniform texture2DMS source;
layout(location = 0) out vec4 color;
#endif

void main() {
	color = texelFetch(source, ivec2(gl_FragCoord.xy), 0);
}
