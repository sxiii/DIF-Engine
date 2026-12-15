// Weight views for the unit decoders (inc/unit_*.glsl); include once per shader.
#ifndef WBUF_GLSL
#define WBUF_GLSL
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer W32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer W16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer W128 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer W64 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer W32V4 { uvec4 v[]; };
#endif
