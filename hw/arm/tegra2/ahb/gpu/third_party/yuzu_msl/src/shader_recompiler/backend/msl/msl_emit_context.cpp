// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <format>

#include "common/div_ceil.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/msl/emit_msl.h"
#include "shader_recompiler/backend/msl/msl_emit_context.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/runtime_info.h"
#include "unorm_tables.h"

namespace Shader::Backend::MSL {
namespace {

std::string_view StageName(Stage stage) {
    switch (stage) {
    case Stage::VertexA:
    case Stage::VertexB:
        return "vs";
    case Stage::TessellationControl:
        return "tcs";
    case Stage::TessellationEval:
        return "tes";
    case Stage::Geometry:
        return "gs";
    case Stage::Fragment:
        return "fs";
    case Stage::Compute:
        return "cs";
    }
    return "unk";
}

std::string_view MslInputType(AttributeType type) {
    switch (type) {
    case AttributeType::Float:
        return "float4";
    case AttributeType::SignedInt:
        return "int4";
    case AttributeType::UnsignedInt:
        return "uint4";
    case AttributeType::Disabled:
    default:
        return "float4";
    }
}

/*
 * (swvm) Attribute @i of SET_VERTEX_ATTRIBUTE_A @format, fetched by the vertex program from its stream's table entry
 * (RuntimeInfo::table_attributes): a function converting its bytes as the host's fetch of the format would (the
 * renderer's vertex_format, the AttributeFetch conversions), missing components 0, 0, 0, 1.
 */
std::string StreamFetch(u32 i, u32 format, AttributeType type) {
    const u32 offset = (format >> 7) & 0x3fff, size = (format >> 21) & 0x3f, kind = (format >> 27) & 7;
    const bool bgra = format >> 31;
    const std::string_view ty = MslInputType(type);
    const bool int_out = ty != "float4";
    /* The components' widths, from the low bits up (packed) or each its own bytes. */
    std::vector<u32> bits;
    bool packed = false;
    switch (size) {
    case 0x01: bits = {32, 32, 32, 32}; break;
    case 0x02: bits = {32, 32, 32}; break;
    case 0x04: bits = {32, 32}; break;
    case 0x12: bits = {32}; break;
    case 0x03: bits = {16, 16, 16, 16}; break;
    case 0x05: bits = {16, 16, 16}; break;
    case 0x0f: bits = {16, 16}; break;
    case 0x1b: bits = {16}; break;
    case 0x0a: case 0x33: case 0x2f: bits = {8, 8, 8, 8}; break;
    case 0x13: bits = {8, 8, 8}; break;
    case 0x18: bits = {8, 8}; break;
    case 0x1d: case 0x34: bits = {8}; break;
    case 0x30: bits = {10, 10, 10, 2}; packed = true; break;
    default: break;
    }
    std::string body;
    std::array<std::string, 4> c{"0", "0", "0", "1"};
    if (size == 0x31) {
        body = "const uint r=swvm_rd(p,4u);";
        c = {"swvm_small_float(r&0x7ffu,6u)", "swvm_small_float((r>>11u)&0x7ffu,6u)",
             "swvm_small_float(r>>22u,5u)", "1.0f"};
    } else {
        u32 at = 0;
        for (size_t j = 0; j < bits.size(); j++) {
            const u32 b = bits[j];
            std::string r;
            if (packed) {
                r = std::format("((r>>{}u)&{}u)", at, (1u << b) - 1);
            } else {
                r = std::format("swvm_rd(p+{}u,{}u)", at / 8, b / 8);
            }
            at += b;
            const std::string s = b == 32 ? std::format("int({})", r)
                                          : std::format("(int({}<<{}u)>>{})", r, 32 - b, 32 - b);
            const bool sign = kind == 1 || kind == 3 || kind == 6;
            if (int_out) {
                c[j] = sign ? s : r;
            } else if (kind == 7 && !packed) {
                c[j] = b == 32 ? std::format("as_type<float>({})", r)
                     : b == 16 ? std::format("float(as_type<half>(ushort({})))", r)
                               : std::format("float({})", r);
            } else if ((kind == 1 || kind == 2) && b == 32) {
                /* (32-bit normalized: as the console converts them, swvm_unorm32/swvm_snorm32) */
                c[j] = kind == 1 ? std::format("swvm_snorm32({})", s) : std::format("swvm_unorm32({})", r);
            } else if ((kind == 1 || kind == 2 || (packed && (kind == 0 || kind == 7))) && b < 32) {
                c[j] = kind == 1 ? std::format("max(precise::divide(float({}),{}.0f),-1.0f)", s, (1u << (b - 1)) - 1)
                                 : std::format("precise::divide(float({}),{}.0f)", r, (1u << b) - 1);
            } else {
                c[j] = std::format("float({})", sign ? s : r);
            }
        }
        if (packed) {
            body = "const uint r=swvm_rd(p,4u);";
        }
        if (bgra && kind == 2 && bits.size() == 4 && bits[0] == 8) {
            std::swap(c[0], c[2]);
        }
    }
    if (int_out && c[3] == "1") {
        c[3] = "1";
    } else if (!int_out) {
        for (auto& v : c) {
            if (v == "0" || v == "1") v += ".0f";
        }
    }
    return std::format("static inline {0} swvm_fetch{1}(constant SwvmStream &s, uint vid, uint iid, uint base) {{\n"
                       "  if (s.address == 0ul) return {0}(0);\n"
                       "  device const uchar *p = reinterpret_cast<device const uchar *>(s.address + "
                       "ulong(s.divisor ? base + (iid - base) / s.divisor : vid) * s.stride + {2}ul);\n"
                       "  {3}return {0}({4},{5},{6},{7});\n}}\n\n",
                       ty, i, offset, body, c[0], c[1], c[2], c[3]);
}

std::string_view MslInterpAttr(Interpolation interp) {
    switch (interp) {
    case Interpolation::Smooth:
        return "";
    case Interpolation::Flat:
        return " [[flat]]";
    case Interpolation::NoPerspective:
        return " [[center_no_perspective]]";
    }
    return "";
}

/* (swvm) @component: of the texture's texels, as Metal requires; a depth texture's are floats. */
std::string MslTextureType(TextureType type, bool is_depth, bool is_ms, TextureComponent component) {
    if (is_depth) {
        switch (type) {
        case TextureType::Color1D: /* (swvm) 1D textures are 2D ones of height 1 */
        case TextureType::Color2D:
        case TextureType::Color2DRect:
            return "depth2d<float>";
        case TextureType::ColorArray1D:
        case TextureType::ColorArray2D:
            return "depth2d_array<float>";
        case TextureType::ColorCube:
            return "depthcube<float>";
        case TextureType::ColorArrayCube:
            return "depthcube_array<float>";
        default:
            return "depth2d<float>";
        }
    }
    std::string_view kind{"texture2d"};
    switch (type) {
    case TextureType::Color1D: /* (swvm) 1D textures are 2D ones of height 1 (texture1d has no levels) */
        break;
    case TextureType::ColorArray1D:
        kind = "texture2d_array";
        break;
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        kind = is_ms ? "texture2d_ms" : "texture2d";
        break;
    case TextureType::ColorArray2D:
        kind = is_ms ? "texture2d_ms_array" : "texture2d_array";
        break;
    case TextureType::Color3D:
        kind = "texture3d";
        break;
    case TextureType::ColorCube:
        kind = "texturecube";
        break;
    case TextureType::ColorArrayCube:
        kind = "texturecube_array";
        break;
    case TextureType::Buffer:
        kind = "texture_buffer";
        break;
    }
    return std::format("{}<{}>", kind,
                       component == TextureComponent::Float  ? "float"
                       : component == TextureComponent::Uint ? "uint"
                                                             : "int");
}

/* (swvm) How many vertices a primitive of @topology has, as the geometry program takes them in. */
u32 InputVertices(InputTopology topology) {
    switch (topology) {
    case InputTopology::Points:
        return 1;
    case InputTopology::Lines:
        return 2;
    case InputTopology::LinesAdjacency:
        return 4;
    case InputTopology::Triangles:
        return 3;
    case InputTopology::TrianglesAdjacency:
        return 6;
    }
    return 1;
}

/*
 * (swvm) An image as declared: of the component type of the format it is accessed as (MslImageComponent), read
 * and written as the shader does. 1D images are 2D ones of height 1, as textures are.
 */
std::string MslImageType(TextureType type, std::string_view component, bool is_written, bool is_read) {
    const std::string_view access = (is_written && is_read) ? "access::read_write"
                                    : is_written            ? "access::write"
                                                            : "access::read";
    std::string_view kind;
    switch (type) {
    case TextureType::ColorArray1D:
    case TextureType::ColorArray2D:
        kind = "texture2d_array";
        break;
    case TextureType::Color3D:
        kind = "texture3d";
        break;
    case TextureType::Buffer:
        kind = "texture_buffer";
        break;
    default:
        kind = "texture2d";
        break;
    }
    return std::format("{}<{}, {}>", kind, component, access);
}

template <size_t N>
std::string MslTable(const char* type, const char* name, const std::array<std::string, N>& values) {
    std::string out = std::format("constant {} {}[{}] = {{", type, name, N);
    for (size_t i = 0; i < N; ++i) {
        out += (i ? "," : "") + values[i];
    }
    return out + "};\n";
}

/*
 * (swvm) swvm_srgb_read(v, mask): the components @mask of what Metal's sRGB decoding gave (@v) as the console's
 * texture unit decodes them (tegra_gpu::kSrgbReadConsole): Metal's own values for the bytes (kSrgbReadMetal) mapped
 * onto the console's, piecewise linearly between them. A texel read alone, or a blend of two neighbouring values,
 * comes out exact; blends of values further apart by the line between the nearest two. The byte is found from the
 * exact curve's inverse, then corrected by one against Metal's values (within 0.4 of a step of it).
 */
const std::string& SrgbReadHelpers() {
    static const std::string text = [] {
        std::array<std::string, 257> metal, console;
        for (uint32_t k = 0; k < 257; ++k) {
            const uint32_t i = std::min(k, 255u);
            metal[k] = k == 256 ? std::string("2.0f") : std::format("as_type<float>({}u)", tegra_gpu::kSrgbReadMetal[i]);
            console[k] = std::format("{:.9e}f", float(tegra_gpu::kSrgbReadConsole[i]) / 16384.0f);
        }
        return MslTable("float", "swvm_srgb_metal", metal) + MslTable("float", "swvm_srgb_console", console) +
               "inline float swvm_srgb_read1(float v) {\n"
               "  if (!(v > 0.0f)) return 0.0f;\n"
               "  const float s = v <= 0.0031308f ? v * 12.92f : 1.055f * powr(v, 1.0f / 2.4f) - 0.055f;\n"
               "  int k = clamp(int(s * 255.0f), 0, 255);\n"
               "  k -= (k > 0 && v < swvm_srgb_metal[k]) ? 1 : 0;\n"
               "  k += v >= swvm_srgb_metal[k + 1] ? 1 : 0;\n"
               "  k = min(k, 255);\n"
               "  const float lo = swvm_srgb_metal[k], hi = swvm_srgb_metal[k + 1];\n"
               "  const float t = k == 255 ? 0.0f : (v - lo) / (hi - lo);\n"
               "  return swvm_srgb_console[k] * (1.0f - t) + swvm_srgb_console[k + 1] * t;\n"
               "}\n"
               "inline float4 swvm_srgb_read(float4 v, uint mask) {\n"
               "  return float4((mask & 1u) ? swvm_srgb_read1(v.x) : v.x, (mask & 2u) ? swvm_srgb_read1(v.y) : v.y,"
               " (mask & 4u) ? swvm_srgb_read1(v.z) : v.z, (mask & 8u) ? swvm_srgb_read1(v.w) : v.w);\n"
               "}\n";
    }();
    return text;
}

/*
 * (swvm) swvm_unorm(x, kind): a colour as a unorm target of tegra_gpu::UnormKind @kind stores it (the hardware's, as
 * clear_color_stored's: measured, tools/gputest), given back as a value Metal stores so. Components of n bits:
 * truncated to n + 4 fractional bits, then to the nearest value, halves down; NaN, negatives and denormals 0, 1 and past
 * it the largest. sRGB colour and alpha and RGB10A2's alpha: by the measured thresholds; sRGB's colour given back linear
 * (srgb_to_linear, as clears').
 *
 * In floats, exact for up to 10 bits: the truncated value times 2^n - 1 has at most 24. What is only stored is, for 8
 * and 10 bits, the truncated value less half its distance to the next (so the one exact half, 0.5, goes down, and none
 * comes to lie on one): Metal's conversion to unorm rounds correctly (Metal Shading Language Specification, 8.7.1.2).
 * Blending's inputs are the stored steps' own values, correctly rounded (swvm_over), and sRGB's the middle of theirs, as
 * its conversion may be off by more (8.7.7).
 */
const std::string& UnormHelpers() {
    static const std::string text = [] {
        /* sRGB, by the step below a component: its threshold to the next, the two steps' colours, linear, and alpha's
           threshold. (Thresholds in 1/65536; the last step's: never reached.) */
        std::array<std::string, 256> srgb;
        const auto linear = [](uint32_t k) { return tegra_gpu::srgb_to_linear(float(k) / 255.0f); };
        for (uint32_t k = 0; k < 256; ++k) {
            srgb[k] = k == 255 ? std::string("{65537.0f,1.0f,1.0f,65537.0f}")
                               : std::format("{{{}.0f,{:.9e}f,{:.9e}f,{}.0f}}", tegra_gpu::kSrgbThresholds[k], linear(k),
                                             linear(k + 1), tegra_gpu::kSrgbAlphaThresholds[k]);
        }
        const auto& alpha2 = tegra_gpu::kAlpha2Thresholds;
        /* (Of an alpha of 10 bits, k / 1023: the lowest k whose truncated value reaches the threshold.) */
        const auto alpha2_of10 = [&](uint32_t i) { return (alpha2[i] * 1023u + 16383u) / 16384u; };
        return MslTable("float4", "swvm_srgb", srgb) +
               /* The steps, as floats: of up to 10 bits, and of 15 and 16 (a product in 32 bits). */
               "inline float4 swvm_steps(float4 x, uint bits) {\n"
               "  const float f = float(1u << (bits + 4u)), top = float((1u << bits) - 1u);\n"
               "  return ceil(fma(floor(saturate(x) * f), top / f, -0.5f));\n"
               "}\n"
               "inline float4 swvm_steps16(float4 x, uint bits) {\n"
               "  const uint4 k = uint4(saturate(x) * float(1u << (bits + 4u)));\n"
               "  const int4 r = int4((k & 15u) << bits) - int4(k) + int((1u << (bits + 3u)) - 1u);\n"
               "  return float4(int4(k >> 4u) + (r >> int(bits + 4u)));\n"
               "}\n"
               /* snorm: the magnitude as unorm's of one bit less, then the sign (measured, blend_probe). */
               "inline float4 swvm_snorm_steps(float4 x, uint bits) {\n"
               "  return copysign(bits == 8u ? swvm_steps(abs(x), 7u) : swvm_steps16(abs(x), 15u), x);\n"
               "}\n"
               /* k / top of a whole k up to top, 2^n - 1, correctly rounded: the product and its error's. */
               "inline float4 swvm_over(float4 k, float top) {\n"
               "  const float4 q = k * (1.0f / top);\n"
               "  return fma(fma(-top, q, k), 1.0f / top, q);\n"
               "}\n"
               "inline float swvm_srgb1(float x) {\n"
               "  const float c = saturate(x);\n"
               "  const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * powr(c, 1.0f / 2.4f) - 0.055f;\n"
               "  const float3 t = swvm_srgb[min(uint(s * 255.0f), 255u)].xyz;\n"
               "  return floor(c * 65536.0f) >= t.x ? t.z : t.y;\n"
               "}\n"
               "inline float swvm_srgb_alpha(float x) {\n"
               "  const float c = saturate(x), i = floor(c * 255.0f);\n"
               "  return (floor(c * 65536.0f) >= swvm_srgb[uint(i)].w ? i + 1.0f : i) * (1.0f / 255.0f);\n"
               "}\n" +
               std::format("inline float swvm_alpha2(float x, float a, float b, float c) {{\n"
                           "  return x >= c ? 1.0f : x >= b ? 2.0f / 3.0f : x >= a ? 1.0f / 3.0f : 0.0f;\n"
                           "}}\n"
                           "inline float swvm_alpha2_stored(float x) {{\n"
                           "  return swvm_alpha2(x, {}.0f / 16384.0f, {}.0f / 16384.0f, {}.0f / 16384.0f);\n"
                           "}}\n"
                           /* RGB10A2's alpha, blended at 10 bits, stored as unblended. */
                           "inline float swvm_alpha2_of10(float k) {{ return swvm_alpha2(k, {}.0f, {}.0f, {}.0f); }}\n",
                           alpha2[0], alpha2[1], alpha2[2], alpha2_of10(0), alpha2_of10(1), alpha2_of10(2)) +
               /* fp16 truncated toward zero, past the largest the largest (to_small_float); Metal's rounds to
                  the nearest, so a step back when that went past. */
               "inline float swvm_half_trunc(float x) {\n"
               "  const half h = half(x);\n"
               "  return abs(float(h)) > abs(x) ? float(as_type<half>(ushort(as_type<ushort>(h) - 1u))) "
               ": float(h);\n"
               "}\n"
               "inline float4 swvm_unorm(float4 x, uint kind) {\n"
               "  switch (kind) {\n"
               "  case 1u: return saturate(fma(floor(x * 4096.0f), 1.0f / 4096.0f, -1.0f / (255.0f * 8192.0f)));\n"
               "  case 2u: return swvm_over(swvm_steps16(x, 16u), 65535.0f);\n"
               "  case 3u: return float4(swvm_srgb1(x.x), swvm_srgb1(x.y), swvm_srgb1(x.z), swvm_srgb_alpha(x.w));\n"
               "  case 4u: return float4(saturate(fma(floor(x.xyz * 16384.0f), 1.0f / 16384.0f,"
               " -1.0f / (1023.0f * 32768.0f))), swvm_alpha2_stored(x.w));\n"
               /* 5 and 6 bits: the high bits of the 8-bit value (measured of R5G6B5; A1R5G5B5's taken as the same). */
               "  case 5u: return float4(floor(swvm_steps(x, 8u).xyz * float3(0.125f, 0.25f, 0.125f)) *"
               " float3(1.0f / 31.0f, 1.0f / 63.0f, 1.0f / 31.0f), x.w);\n"
               "  case 6u: { const float4 k = swvm_steps(x, 8u);"
               " return float4(floor(k.xyz * 0.125f) * (1.0f / 31.0f), k.w >= 128.0f ? 1.0f : 0.0f); }\n"
               /* Blend inputs (blend_kind): RGB10A2's alpha at 10 bits; fp16 truncated. */
               "  case 7u: return swvm_over(swvm_steps(x, 10u), 1023.0f);\n"
               "  case 8u: return float4(swvm_half_trunc(x.x), swvm_half_trunc(x.y), swvm_half_trunc(x.z),"
               " swvm_half_trunc(x.w));\n"
               "  case 9u: return swvm_over(swvm_snorm_steps(x, 8u), 127.0f);\n"
               "  case 10u: return swvm_over(swvm_snorm_steps(x, 16u), 32767.0f);\n"
               "  case 11u: return swvm_over(swvm_steps(x, 8u), 255.0f);\n"
               "  default: return x;\n"
               "  }\n"
               "}\n"
               /* Blending in the fragment program (BuildShaderBlend). fp16: one minus a half rounded to the nearest
                  (1 - x exact in fp32); the products of halves are exact in fp32, their sum's error by a two-sum (the
                  shaders are compiled with safe math), the exact sum rounded to the nearest even half. */
               "inline float swvm_half_om(float x) { return float(half(1.0f - x)); }\n"
               "inline float3 swvm_half_om(float3 x) { return float3(half3(1.0f - x)); }\n"
               "inline float swvm_half_sum(float p, float q) {\n"
               "  const float s = p + q, bq = s - p, e = (p - (s - bq)) + (q - bq);\n"
               "  const half h = half(s);\n"
               "  const float hf = float(h);\n"
               "  if (e == 0.0f || hf == s || isnan(s)) return hf;\n"
               "  if (isinf(hf)) return (abs(s) == 65520.0f && (e < 0.0f) == (s > 0.0f)) ? copysign(65504.0f, s) : hf;\n"
               "  const ushort b = as_type<ushort>(h);\n"
               /* The half on s's other side; s halfway between them: the error picks the side. */
               "  const bool up = s > hf;\n"
               "  const ushort ob = (b & 0x7fffu) == 0u ? (up ? 0x0001u : 0x8001u)\n"
               "                    : ((b & 0x8000u) != 0u) == up ? ushort(b - 1u) : ushort(b + 1u);\n"
               "  const float of = float(as_type<half>(ob));\n"
               "  if (s - hf != of - s) return hf;\n"
               "  return (e > 0.0f) == (of > hf) ? of : hf;\n"
               "}\n"
               "inline float swvm_blend_half(float s, float fs, float d, float fd, uint eq) {\n"
               "  switch (eq) {\n"
               "  case 1u: return swvm_half_sum(s * fs, -(d * fd));\n"
               "  case 2u: return swvm_half_sum(-(s * fs), d * fd);\n"
               "  case 3u: return min(s, d);\n"
               "  case 4u: return max(s, d);\n"
               "  default: return swvm_half_sum(s * fs, d * fd);\n"
               "  }\n"
               "}\n"
               /* Unorm: inputs and factors in steps of 1 / m, the exact result in 1 / m^2, rounded to the nearest,
                  halves up. Of up to 10 bits in floats: exact up to 2 m^2, and no quotient within 1 / 2m of a half (m
                  is odd). */
               "inline float swvm_blend_steps(float s, float fs, float d, float fd, uint eq, float m) {\n"
               "  float v;\n"
               "  switch (eq) {\n"
               "  case 1u: v = max(s * fs - d * fd, 0.0f); break;\n"
               "  case 2u: v = max(d * fd - s * fs, 0.0f); break;\n"
               "  case 3u: return min(s, d);\n"
               "  case 4u: return max(s, d);\n"
               "  default: v = min(s * fs + d * fd, m * m); break;\n"
               "  }\n"
               "  return floor(fma(v, 1.0f / m, 0.5f));\n"
               "}\n"
               "inline uint swvm_blend_unorm(long s, long fs, long d, long fd, uint eq, long m) {\n"
               "  long v;\n"
               "  switch (eq) {\n"
               "  case 1u: v = s * fs - d * fd; break;\n"
               "  case 2u: v = d * fd - s * fs; break;\n"
               "  case 3u: return uint(min(s, d));\n"
               "  case 4u: return uint(max(s, d));\n"
               "  default: v = s * fs + d * fd; break;\n"
               "  }\n"
               "  v = clamp(v, 0l, m * m);\n"
               "  return uint((2l * v + m) / (2l * m));\n"
               "}\n"
               /* snorm: the same from -m^2 to m^2, to the nearest (never halfway: m is odd). */
               "inline int swvm_blend_snorm(long s, long fs, long d, long fd, uint eq, long m) {\n"
               "  long v;\n"
               "  switch (eq) {\n"
               "  case 1u: v = s * fs - d * fd; break;\n"
               "  case 2u: v = d * fd - s * fs; break;\n"
               "  case 3u: return int(min(s, d));\n"
               "  case 4u: return int(max(s, d));\n"
               "  default: v = s * fs + d * fd; break;\n"
               "  }\n"
               "  v = clamp(v, -m * m, m * m);\n"
               "  const long r = (2l * abs(v) + m) / (2l * m);\n"
               "  return int(v < 0l ? -r : r);\n"
               "}\n";
    }();
    return text;
}

} // namespace

#define SOFT_FLOAT(...) #__VA_ARGS__
#define ROUNDED_PRODUCT(...)
constexpr std::string_view SOFT_FLOATS{
#include "shader_recompiler/backend/msl/soft_float.inc"
};
#undef SOFT_FLOAT
#undef ROUNDED_PRODUCT
#define SOFT_FLOAT(...)
#define ROUNDED_PRODUCT(...) #__VA_ARGS__
constexpr std::string_view ROUNDED_PRODUCTS{
#include "shader_recompiler/backend/msl/soft_float.inc"
};
#undef SOFT_FLOAT
#undef ROUNDED_PRODUCT

/// (swvm) Needs SOFT_FLOATS
static bool UsesSoftFloats(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::FPRoundToHalf:
        return true;
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPFma32:
    case IR::Opcode::FSwizzleAdd:
    case IR::Opcode::ConvertF32S32:
    case IR::Opcode::ConvertF32U32:
    case IR::Opcode::ConvertF32S64:
    case IR::Opcode::ConvertF32U64:
        return RoundingMode(inst) != 0;
    default:
        break;
    }
    if (inst.Type() == IR::Type::F64) {
        return true;
    }
    for (size_t i = 0; i < inst.NumArgs(); ++i) {
        if (inst.GetOpcode() != IR::Opcode::Phi && inst.Arg(i).Type() == IR::Type::F64) {
            return true;
        }
    }
    return false;
}

EmitContext::EmitContext(IR::Program& program, Bindings& bindings, const RuntimeInfo& runtime_info_, VertexCapture capture_)
    : info{program.info}, runtime_info{runtime_info_}, stage{program.stage},
      stage_name{StageName(program.stage)}, capture{capture_},
      gs_in_layout{runtime_info_.previous_stage_stores, false}, gs_out_layout{program.info.stores, true} {
    if (stage == Stage::Geometry) {
        /* (swvm) The geometry kernel's sizes, fixed by its header and the draw's input topology. */
        gs_max_vertices = std::max(program.output_vertices, 1u);
        gs_output_primitive_vertices = program.output_topology == OutputTopology::PointList   ? 1
                                       : program.output_topology == OutputTopology::LineStrip ? 2
                                                                                               : 3;
        gs_input_vertices = InputVertices(runtime_info.input_topology);
        gs_invocations = std::max(program.invocations, 1u);
        /* Each vertex's index, and at most as many strip restarts (none between points). */
        gs_indices = gs_output_primitive_vertices == 1 ? gs_max_vertices : 2 * gs_max_vertices;
        gs_streams = UsesGeometryStreams(program);
    }
    if (stage == Stage::TessellationControl) {
        /* (swvm) Its output control points (a thread each), as its header has them; Metal's most. */
        tess_out_layout = CaptureLayout{program.info.stores, false};
        tess_output_vertices = std::clamp(program.invocations, 1u, 32u);
    }
    tess_quads = runtime_info.tess_primitive == TessPrimitive::Quads;
    large_shared = stage == Stage::Compute && program.shared_memory_size > kMaxThreadgroupMemory;
    const auto uses = [&program](std::initializer_list<IR::Opcode> opcodes) {
        return std::ranges::any_of(program.blocks, [opcodes](const IR::Block* block) {
            return std::ranges::any_of(block->Instructions(), [opcodes](const IR::Inst& inst) {
                return std::ranges::find(opcodes, inst.GetOpcode()) != opcodes.end();
            });
        });
    };
    fences_device = stage == Stage::Compute && uses({IR::Opcode::DeviceMemoryBarrier});
    reads_clock = uses({IR::Opcode::ReadClock});
    places_samples = uses({IR::Opcode::SampleOffset, IR::Opcode::SamplePlace});
    queries_lod = uses({IR::Opcode::ImageQueryLod});
    rounded_products = std::ranges::any_of(program.blocks, [](const IR::Block* block) {
        return std::ranges::any_of(block->Instructions(), [](const IR::Inst& inst) {
            return inst.GetOpcode() == IR::Opcode::FPMul32 && RoundingMode(inst) != 0;
        });
    });
    soft_floats = std::ranges::any_of(program.blocks, [](const IR::Block* block) {
        return std::ranges::any_of(block->Instructions(), UsesSoftFloats);
    });
    if (stage == Stage::Fragment) {
        reads_coverage = uses({IR::Opcode::SampleCoverage, IR::Opcode::CentroidOffset});
        reads_centroid = uses({IR::Opcode::CentroidOffset});
        places_inputs = uses({IR::Opcode::CentroidOffset, IR::Opcode::GetAttributeAt});
        for (const IR::Block* const block : program.blocks) {
            for (const IR::Inst& inst : block->Instructions()) {
                if (inst.GetOpcode() == IR::Opcode::GetAttributeAt && IR::IsGeneric(inst.Arg(0).Attribute())) {
                    const u32 index{IR::GenericAttributeIndex(inst.Arg(0).Attribute())};
                    pulled_inputs[index] = program.info.interpolation[index] != Interpolation::Flat;
                }
            }
        }
    }
    reduces_barriers = uses({IR::Opcode::BarrierCount, IR::Opcode::GetBarrierResult});
    workgroup_size = program.workgroup_size;
    local_words = Common::DivCeil(program.local_memory_size, 4U);
    header += "#include <metal_stdlib>\nusing namespace metal;\n\n";
    /* (swvm) The address space of shared memory. */
    header += large_shared ? "#define SMEM_AS device\n" : "#define SMEM_AS threadgroup\n";
    DefineHelperFunctions();
    SetupStageIO();
    SetupConstantBuffers(bindings);
    SetupStorageBuffers(bindings);
    SetupTextures(bindings);
    SetupImages(bindings);
}

void EmitContext::DefineHelperFunctions() {
    header +=
        "inline int ftoi(float x) { return as_type<int>(x); }\n"
        "inline uint ftou(float x) { return as_type<uint>(x); }\n"
        "inline float itof(int x) { return as_type<float>(x); }\n"
        "inline float utof(uint x) { return as_type<float>(x); }\n"
        "inline uint packHalf2x16(float2 v) { return as_type<uint>(half2(v)); }\n"
        "inline float2 unpackHalf2x16(uint v) { return float2(as_type<half2>(v)); }\n"
        "inline uint packFloat2x16(half2 v) { return as_type<uint>(v); }\n"
        "inline half2 unpackFloat2x16(uint v) { return as_type<half2>(v); }\n"
        "inline ulong packUint2x32(uint2 v) { return ulong(v.x) | (ulong(v.y) << 32); }\n"
        /* (swvm) Float atomics' operands and results: flushed, NaN canonical. */
        "inline float swvm_f32ftz(float x) { return abs(x) < FLT_MIN ? copysign(0.0f, x) : x; }\n"
        "inline uint swvm_f32out(float x) { x = swvm_f32ftz(x); return isnan(x) ? 0x7fffffffu : as_type<uint>(x); }\n"
        "inline half2 swvm_h2ftz(half2 x) { return select(x, copysign(half2(0.0h), x), abs(x) < half2(HALF_MIN)); }\n"
        "inline uint swvm_h2out(half2 x) { x = swvm_h2ftz(x); "
        "return as_type<uint>(select(x, as_type<half2>(0x7fff7fffu), isnan(x))); }\n"
        /* (-0 is less than 0) */
        "inline half2 swvm_h2min(half2 x, half2 y) { x = swvm_h2ftz(x); y = swvm_h2ftz(y); "
        "return select(min(x, y), as_type<half2>(as_type<uint>(x) | as_type<uint>(y)), x == y); }\n"
        "inline half2 swvm_h2max(half2 x, half2 y) { x = swvm_h2ftz(x); y = swvm_h2ftz(y); "
        "return select(max(x, y), as_type<half2>(as_type<uint>(x) & as_type<uint>(y)), x == y); }\n"
        /* (swvm) The atomics Metal has not, as compare-and-swap loops (yuzu's GLSL backend's): the old value. */
        "#define SWVM_CAS(name, T, op) \\\n"
        "inline uint name(device atomic_uint* p, T b) { uint a = atomic_load_explicit(p, memory_order_relaxed); "
        "while (!atomic_compare_exchange_weak_explicit(p, &a, (op), memory_order_relaxed, memory_order_relaxed)) {} "
        "return a; } \\\n"
        "inline uint name(threadgroup atomic_uint* p, T b) { uint a = atomic_load_explicit(p, memory_order_relaxed); "
        "while (!atomic_compare_exchange_weak_explicit(p, &a, (op), memory_order_relaxed, memory_order_relaxed)) {} "
        "return a; }\n"
        "SWVM_CAS(cas_inc, uint, a >= b ? 0u : a + 1u)\n"
        "SWVM_CAS(cas_dec, uint, a == 0u || a > b ? b : a - 1u)\n"
        "SWVM_CAS(cas_fadd, float, swvm_f32out(swvm_f32ftz(as_type<float>(a)) + swvm_f32ftz(b)))\n"
        "SWVM_CAS(cas_fadd16x2, half2, swvm_h2out(swvm_h2ftz(as_type<half2>(a)) + swvm_h2ftz(b)))\n"
        "SWVM_CAS(cas_fmin16x2, half2, swvm_h2out(swvm_h2min(as_type<half2>(a), b)))\n"
        "SWVM_CAS(cas_fmax16x2, half2, swvm_h2out(swvm_h2max(as_type<half2>(a), b)))\n"
        "SWVM_CAS(cas_fadd32x2, float2, swvm_h2out(swvm_h2ftz(as_type<half2>(a)) + swvm_h2ftz(half2(b))))\n"
        "SWVM_CAS(cas_fmin32x2, float2, swvm_h2out(swvm_h2min(as_type<half2>(a), half2(b))))\n"
        "SWVM_CAS(cas_fmax32x2, float2, swvm_h2out(swvm_h2max(as_type<half2>(a), half2(b))))\n"
        "inline uint2 unpackUint2x32(ulong v) { return uint2(uint(v), uint(v >> 32)); }\n"
        /*
         * (swvm) 64-bit atomics, which the host has not, on word pairs: add (with the carry), and, or and xor whole
         * as the hardware's; exchange, min and max can tear under contention. The old value.
         */
        "#define SWVM_A64(name, AS, ...) inline uint2 name(AS atomic_uint* p, uint2 v) { __VA_ARGS__ }\n"
        "#define SWVM_A64_BOTH(name, ...) SWVM_A64(name, device, __VA_ARGS__) SWVM_A64(name, threadgroup, "
        "__VA_ARGS__)\n"
        "#define SWVM_A64_WORDS(name, fn) SWVM_A64_BOTH(name, return uint2(fn(&p[0], v.x, memory_order_relaxed), "
        "fn(&p[1], v.y, memory_order_relaxed));)\n"
        "SWVM_A64_WORDS(atom64_and, atomic_fetch_and_explicit)\n"
        "SWVM_A64_WORDS(atom64_or, atomic_fetch_or_explicit)\n"
        "SWVM_A64_WORDS(atom64_xor, atomic_fetch_xor_explicit)\n"
        "SWVM_A64_WORDS(atom64_xchg, atomic_exchange_explicit)\n"
        "SWVM_A64_BOTH(atom64_add, uint lo = atomic_fetch_add_explicit(&p[0], v.x, memory_order_relaxed); "
        "uint hi = atomic_fetch_add_explicit(&p[1], v.y + (lo + v.x < lo ? 1u : 0u), memory_order_relaxed); "
        "return uint2(lo, hi);)\n"
        /* (64-bit arithmetic in a compare-and-swap loop crashes Apple's compiler: words compared instead.) */
        "#define SWVM_A64_CAS(name, take) SWVM_A64_BOTH(name, "
        "uint lo = atomic_load_explicit(&p[0], memory_order_relaxed); uint hi; bool g; "
        "do { hi = atomic_load_explicit(&p[1], memory_order_relaxed); g = (take); } "
        "while (g && !atomic_compare_exchange_weak_explicit(&p[0], &lo, v.x, memory_order_relaxed, "
        "memory_order_relaxed)); "
        "if (g) { atomic_store_explicit(&p[1], v.y, memory_order_relaxed); } "
        "return uint2(lo, hi);)\n"
        "SWVM_A64_CAS(atom64_umin, v.y < hi || (v.y == hi && v.x < lo))\n"
        "SWVM_A64_CAS(atom64_umax, v.y > hi || (v.y == hi && v.x > lo))\n"
        "SWVM_A64_CAS(atom64_smin, int(v.y) < int(hi) || (v.y == hi && v.x < lo))\n"
        "SWVM_A64_CAS(atom64_smax, int(v.y) > int(hi) || (v.y == hi && v.x > lo))\n"
        /* Compare-and-swap: v.xy is compared (x alone: atom32_cas), v.zw stored. The high words are read before the low
         * ones are exchanged, and stored after. */
        "#define SWVM_ATOM_CAS(AS) \\\n"
        "inline uint atom32_cas(AS atomic_uint* p, uint2 v) { uint a = v.x; "
        "while (!atomic_compare_exchange_weak_explicit(p, &a, v.y, memory_order_relaxed, memory_order_relaxed) && "
        "a == v.x) {} return a; } \\\n"
        "inline uint2 atom64_cas(AS atomic_uint* p, uint4 v) { "
        "uint hi = atomic_load_explicit(&p[1], memory_order_relaxed); "
        "if (hi != v.y) { return uint2(atomic_load_explicit(&p[0], memory_order_relaxed), hi); } "
        "uint lo = atom32_cas(p, v.xz); "
        "if (lo == v.x) { atomic_store_explicit(&p[1], v.w, memory_order_relaxed); } return uint2(lo, hi); }\n"
        "SWVM_ATOM_CAS(device)\nSWVM_ATOM_CAS(threadgroup)\n"
        /* SAFEADD, a ring's allocation, as measured on the console: the words are the position and the limit (the end
         * of what is free), of 31 bits, v how far to go and the ring's size. The position may not pass the limit, and
         * at the size starts over. Without room bit 31 of both is set; that of the position returned says it too. */
        "SWVM_A64(atom64_safeadd, device, uint lo = atomic_load_explicit(&p[0], memory_order_relaxed); "
        "uint hi; uint next; bool room; "
        "do { hi = atomic_load_explicit(&p[1], memory_order_relaxed); "
        "uint limit = hi & 0x7fffffffu; uint sum = (lo & 0x7fffffffu) + (v.x & 0x7fffffffu); "
        "bool below = (lo & 0x7fffffffu) <= limit; bool wraps = sum >= v.y; "
        "next = (wraps && !below ? sum - v.y : sum) & 0x7fffffffu; "
        "room = below ? !wraps && next <= limit : !wraps || next <= limit; "
        "if (!room) { next = lo | 0x80000000u; } } "
        "while (!atomic_compare_exchange_weak_explicit(&p[0], &lo, next, memory_order_relaxed, memory_order_relaxed)); "
        "if (!room) { atomic_fetch_or_explicit(&p[1], 0x80000000u, memory_order_relaxed); } "
        "return uint2(room ? lo & 0x7fffffffu : lo | 0x80000000u, hi);)\n"
        "inline uint bitfieldInsert(uint base, uint insert, int offset, int bits) {\n"
        "  if (bits <= 0) return base;\n"
        "  if (bits >= 32) return insert;\n"
        "  uint mask = ((1u << uint(bits)) - 1u) << uint(offset);\n"
        "  return (base & ~mask) | ((insert << uint(offset)) & mask);\n"
        "}\n"
        "inline uint bitfieldUExtract(uint val, int offset, int bits) {\n"
        "  if (bits <= 0) return 0u;\n"
        "  if (bits >= 32) return val;\n"
        "  return (val >> uint(offset)) & ((1u << uint(bits)) - 1u);\n"
        "}\n"
        "inline uint bitfieldSExtract(uint val, int offset, int bits) {\n"
        "  if (bits <= 0) return 0u;\n"
        "  if (bits >= 32) return val;\n"
        "  int shift = 32 - bits;\n"
        "  return uint((int(val) << (shift - offset)) >> shift);\n"
        "}\n"
        "inline int findUMsb(uint v) { return v == 0u ? -1 : int(31u - clz(v)); }\n"
        "inline int findSMsb(int v) {\n"
        "  uint u = v < 0 ? ~uint(v) : uint(v);\n"
        "  return u == 0u ? -1 : int(31u - clz(u));\n"
        "}\n"
        "inline uint uaddCarry(uint a, uint b, thread uint& carry) {\n"
        "  uint r = a + b; carry = r < a ? 1u : 0u; return r;\n"
        "}\n"
        "inline uint usubBorrow(uint a, uint b, thread uint& borrow) {\n"
        "  borrow = a < b ? 1u : 0u; return a - b;\n"
        "}\n"
        "struct MslDrawState { float y_direction; float clip_y_scale; float z_scale; float z_bias; float4 render_area;"
        " float point_size; uint program_point_size; uint instance_base; uint clip_enable; float lod_bias[32];"
        " uint draw_layer; uint layer_cull; ulong fragment_counter; ulong predicate; uint rt_layer;"
        " float z_near; float z_range; uint depth16; uint swizzle; float zb_min; float zb_max; float zb_scale;"
        " uint wclip[16]; uint wclip_mode; int window_x; int window_y; uint window_flip; float point_nudge; float line_nudge_y;"
        " float blend_color[4]; float zbias_units; float zbias_slope; float zbias_clamp;";
    header += runtime_info.eight_samples ? " uint first_sample; uint total_samples; uint sample_places[2]; };\n" : " };\n";
    header +=
        /* (swvm) A viewport coordinate swizzle (MslDrawState::swizzle): each component, a component or its negation. */
        "inline float4 swvm_swizzle(float4 p, uint s) {\n"
        "  float4 r;\n"
        "  for (uint c = 0u; c < 4u; c++) {\n"
        "    uint k = (s >> (4u * c)) & 7u; r[c] = (k & 1u) ? -p[k >> 1] : p[k >> 1];\n"
        "  }\n"
        "  return r;\n"
        "}\n"
        /*
         * (swvm) A depth the console stores into a Z16 target: x (window depth, in [0, 1]) floored to 2^-20, then
         * ceil(t 65535 - 1/2) (depth_probe, clears and draws). Metal rounds x 65535 to the nearest; of the floored
         * values only 0.5 is a half step, so it goes one float lower: then Metal stores the console's step for every
         * float in [0, 1], rasterized or written by the shader (checked against all of them).
         */
        "inline float swvm_depth16(float d) {\n"
        "  if (!(d >= 0.0f && d <= 1.0f)) return d;\n"
        "  d = floor(d * 1048576.0f) * (1.0f / 1048576.0f);\n"
        "  return d == 0.5f ? 0.49999997f : d;\n"
        "}\n"
        /*
         * (swvm) The same for a vertex's clip z (as Metal clips and maps it: z / w in [0, 1], to z_near + z / w
         * z_range). Exact for depths constant over the primitive; others interpolate the vertices' floored depths
         * (the console floors each fragment's): either way within 2^-20.
         */
        "inline float swvm_depth16_clip(float z, float w, float z_near, float z_range) {\n"
        "  if (!(w > 0.0f) || !(z >= 0.0f) || !(z <= w) || z_range == 0.0f) return z;\n"
        "  return (swvm_depth16(fma(z / w, z_range, z_near)) - z_near) / z_range * w;\n"
        "}\n";
    if (stage == Stage::VertexA || stage == Stage::VertexB || stage == Stage::TessellationEval) {
        /*
         * (swvm) Conditional rendering (BuildPredicateCull): whether the renderer's predicate at @p holds, its
         * condition (2: x != 0, 3: x == y, 4: x != y) of operands each its base plus the visibility counts at its
         * slots' addresses, as a long report stores them (with a payload: it, then the count as 32 bits).
         */
        header += "static bool swvm_predicate(ulong p) {\n"
                  "  device const uint* h = reinterpret_cast<device const uint*>(p);\n"
                  "  device const ulong* q = reinterpret_cast<device const ulong*>(p + 32ul);\n"
                  "  ulong v[2]; uint at = 2u;\n"
                  "  for (uint k = 0u; k < 2u; k++) {\n"
                  "    ulong c = q[k];\n"
                  "    for (uint i = 0u; i < h[1u + k]; i++) c += *reinterpret_cast<device const ulong*>(q[at + i]);\n"
                  "    at += h[1u + k];\n"
                  "    v[k] = h[3u + k] != 0u ? ((ulong(uint(c)) << 32) | ulong(h[5u + k])) : c;\n"
                  "  }\n"
                  "  return h[0] == 2u ? v[0] != 0ul : h[0] == 3u ? v[0] == v[1] : v[0] != v[1];\n"
                  "}\n";
    }
    if (stage == Stage::Fragment) {
        header += UnormHelpers();
        /* The kind of conversion of each color output (BuildUnormStore), by its target, 4 bits each. */
        header += std::format("constant uint swvm_unorm_kinds [[function_constant({})]];\n", kUnormKindsConstant);
        header += std::format("constant uint swvm_kept_target [[function_constant({})]];\n", kKeptTargetConstant);
    }
    if (stage == Stage::Geometry) {
        /* (swvm) The geometry kernel's parameters (the renderer's GsParamsHost). */
        header += "struct GsParams { uint prim_count; uint vid_count; uint instance_count; uint prim_base; "
                  "uint ids_after; };\n";
    }
    if (stage == Stage::TessellationControl || stage == Stage::TessellationEval) {
        /*
         * (swvm) Tessellation's parameters (the renderer's TessParamsHost), and where input control point k of a
         * patch is: the control program's output (cp_direct), or the vertex capture's slot of the patch's vertex.
         */
        header += "struct TessParams { uint patch_count; uint vid_count; uint instance_count; uint patch_vertices;"
                  " uint cp_count; uint cp_direct; uint patch_stride; uint patch_base; };\n"
                  "inline uint tess_slot(constant TessParams& p, device const uint* verts, uint instance, uint patch,"
                  " uint k) {\n"
                  "  if (p.cp_direct != 0u) return (instance * p.patch_count + patch) * p.cp_count +"
                  " min(k, p.cp_count - 1u);\n"
                  "  return instance * p.vid_count + verts[patch * p.patch_vertices + min(k, p.patch_vertices - 1u)];\n"
                  "}\n";
    }

    const auto read_as = [&](auto&& is) {
        return std::ranges::any_of(info.texture_descriptors, [&](const auto& d) { return d.AnyRead(is); });
    };
    if (read_as([](u32 mask) { return (mask & 15) != 0; })) {
        header += SrgbReadHelpers();
    }
    if (std::ranges::any_of(info.texture_descriptors, [](const auto& d) { return (d.srgb_mask & 0x40) != 0; })) {
        /* (swvm) Normalized coordinates onto an image stored with a ring of border texels of size @s (stored). */
        header += "inline float swvm_tb(float u, float s) { return (u * (s - 2.0f) + 1.0f) / s; }\n"
                  "inline float2 swvm_tb(float2 u, float2 s) { return (u * (s - 2.0f) + 1.0f) / s; }\n";
    }
    if (rounded_products) {
        header += ROUNDED_PRODUCTS;
        header += "\n";
    }
    if (soft_floats) {
        header += SOFT_FLOATS;
        header += "\n";
    }
    if (places_samples) {
        /* (swvm) Where a pixel's samples are by default (PIXLD.OFFSET, TXQ), as measured: y and x in 4096ths. */
        header += "inline uint swvm_sample_at(uint count, uint n) { switch (n < count ? count + n : 0u) { "
                  "case 2u: return 0xfc00fc00u; case 3u: return 0x04000400u; "
                  "case 4u: return 0xfa00fe00u; case 5u: return 0xfe000600u; case 6u: return 0x0200fa00u; "
                  "case 7u: return 0x06000200u; "
                  "case 8u: return 0xff00f900u; case 9u: return 0xfb00fd00u; case 10u: return 0x0500fb00u; "
                  "case 11u: return 0x0300ff00u; case 12u: return 0xfd000100u; case 13u: return 0xf9000700u; "
                  "case 14u: return 0x07000300u; case 15u: return 0x01000500u; default: return 0u; } }\n";
    }
    if (places_inputs) {
        /* (swvm) Places in a pixel, y and x in 4096ths from its centre: as Metal's, from its corner, of the 16th;
         * that of the lowest sample of @mask. */
        header += "inline float2 swvm_ipa_at(uint o) { "
                  "return float2((int2(as_type<short2>(o)) << 20) >> 28) / 16.0f + 0.5f; }\n"
                  "inline uint swvm_centroid(uint mask) { if (mask == 0u) { return 0u; } "
                  "const float2 p = get_sample_position(ctz(mask)); "
                  "return as_type<uint>(short2(rint((p - 0.5f) * 4096.0f))); }\n";
    }
    if (reads_coverage && runtime_info.eight_samples) {
        /* (swvm) Of 8 samples, where sample @n is (MslDrawState::sample_places), from the pixel's centre. */
        header += "inline int2 swvm_place(constant uint* places, uint n) { "
                  "const uint p = (places[n >> 2] >> (8u * (n & 3u))) & 255u; "
                  "return int2(p & 15u, p >> 4) - 8; }\n"
                  "inline uint swvm_centroid(uint mask, constant uint* places) { if (mask == 0u) { return 0u; } "
                  "return as_type<uint>(short2(swvm_place(places, ctz(mask) & 7u) * 256)); }\n";
    }
    if (queries_lod) {
        /*
         * (swvm) TMML's: of a footprint whose sides are @dx and @dy (in texels), the level it takes (of @levels: clamped,
         * then as it is, at least -32) and where its longer side points, x and y in 64ths, a byte each. A cube's
         * are along the face, not divided by the major axis (which the console's drivers make 1 before).
         */
        header += "inline float4 swvm_footprint(float3 dx, float3 dy, uint levels) { "
                  "const float a = length(dx), b = length(dy), m = max(a, b); "
                  "const float lod = m > 0.0f ? max(log2(m), -32.0f) : -32.0f; "
                  "const float3 to = a >= b ? dx : dy; const float n = length(to); "
                  "const float2 d = n > 0.0f ? to.xy / n : float2(0.70710678f); "
                  "const uint2 q = uint2(int2(trunc(d * 64.0f))) & 0xffu; "
                  "return float4(clamp(lod, 0.0f, float(levels) - 1.0f), lod, as_type<float>(q.x | q.y << 8), 0.0f); }\n"
                  "inline float3 swvm_on_face(float3 v, float3 of) { const float3 a = abs(of); "
                  "return float3((a.z >= a.x && a.z >= a.y ? float2(of.z < 0.0f ? -v.x : v.x, -v.y) "
                  ": a.y >= a.x ? float2(v.x, of.y < 0.0f ? -v.z : v.z) "
                  ": float2(of.x < 0.0f ? v.z : -v.z, -v.y)) * 0.5f, 0.0f); }\n";
    }
    if (info.uses_fswzadd) {
        /* (swvm) a + b, b - a, a - b or b; the first lane's is in the word's top bits (measured on the console). */
        header += "inline float swvm_fswzadd(float a, float b, uint word, uint lane) { "
                  "uint op = (word >> (6u - 2u * (lane & 3u))) & 3u; "
                  "return op == 3u ? b : (op == 1u ? -a : a) + (op == 2u ? -b : b); }\n";
        if (soft_floats) {
            header += "inline float swvm_fswzadd(float a, float b, uint word, uint lane, uint mode, bool ftz) { "
                      "uint op = (word >> (6u - 2u * (lane & 3u))) & 3u; uint x = ftou(a), y = ftou(b); "
                      "return utof(swvm_fadd(op == 3u ? y & 0x80000000u : op == 1u ? x ^ 0x80000000u : x, "
                      "op == 2u ? y ^ 0x80000000u : y, mode, ftz)); }\n";
        }
    }
    header += "\n";
}

void EmitContext::SetupStageIO() {
    /* The outputs of the last program before rasterization, a vertex function's. */
    const auto vertex_out = [&] {
        has_stage_out = true;
        header += "struct StageOut {\n";
        header += "  float4 gl_Position [[position]];\n";
        /*
         * (swvm) Always: Metal leaves the size of points undefined when the vertex function writes none, where the
         * GPU takes it from its register (msl_state.point_size, set in the prologue).
         */
        stores_point_size = true;
        /* (swvm) Not in the layered variant (SWVM_RT_LAYER), only of triangles: Metal's then takes no point size. */
        header += "#ifdef SWVM_RT_LAYER\n  float gl_PointSize;\n#else\n  float gl_PointSize [[point_size]];\n#endif\n";
        if (info.stores.ClipDistances()) {
            stores_clip_distance = true;
            num_clip_distances = 8;
            header += "  float gl_ClipDistance [[clip_distance]] [8];\n";
        }
        /*
         * (swvm) The layer is not Metal's (the renderer draws each layer by itself, BuildLayerCull); the viewport
         * is.
         */
        if (info.stores[IR::Attribute::Layer]) {
            header += "  uint gl_Layer [[user(swvm_layer)]];\n";
        }
        if (info.stores[IR::Attribute::ViewportIndex]) {
            header += "  uint gl_ViewportIndex [[viewport_array_index]];\n";
        }
        /* (swvm) Compiled with SWVM_RT_LAYER (the renderer's layered passes): the layer of the array drawn to. */
        header += "#ifdef SWVM_RT_LAYER\n  uint swvm_rt_layer [[render_target_array_index]];\n#endif\n";
        for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
            if (!info.stores.Generic(i)) {
                continue;
            }
            generic_outputs[i] = true;
            header += std::format("  float4 out_attr{} [[user(locn{})]];\n", i, i);
        }
        header += "};\n\n";
    };
    if (stage == Stage::VertexA || stage == Stage::VertexB) {
        std::string in_struct, raw_struct, local_struct;
        /* (swvm) Streams past the buffer indices left: fetched from their table (RuntimeInfo::table_streams). */
        const bool stream_table = runtime_info.table_attributes != 0;
        if (stream_table) {
            header += "struct SwvmStream { ulong address; uint stride; uint divisor; };\n"
                      "static inline uint swvm_rd(device const uchar *p, uint n) {\n"
                      "  uint v = 0u; for (uint k = 0u; k < n; k++) v |= uint(p[k]) << (8u * k); return v;\n}\n"
                      "static inline float swvm_small_float(uint v, uint m) {\n"
                      "  const uint e = v >> m, f = v & ((1u << m) - 1u);\n"
                      "  if (e == 0u) return ldexp(float(f), -14 - int(m));\n"
                      "  if (e == 31u) return f ? NAN : INFINITY;\n"
                      "  return as_type<float>(((e + 112u) << 23) | (f << (23u - m)));\n}\n"
                      /*
                       * 32-bit normalized components: v / (2^32 - 1) and s / (2^31 - 1) (at least -1), rounded once
                       * (measured, gputest vertex_probe 2026-12-18). x 2^n of that is the integer plus a fraction in
                       * (0, 1], so past 24 bits it rounds half up.
                       */
                      "static inline float swvm_norm32(uint v, int n) {\n"
                      "  if (v < 0x1000000u) return ldexp(float(v), n);\n"
                      "  const uint sh = 8u - clz(v);\n"
                      "  const uint k = (v >> sh) + ((v & ((1u << sh) - 1u)) >= (1u << (sh - 1u)) ? 1u : 0u);\n"
                      "  return ldexp(float(k), int(sh) + n);\n}\n"
                      "static inline float swvm_unorm32(uint v) { return swvm_norm32(v, -32); }\n"
                      "static inline float swvm_snorm32(int s) {\n"
                      "  if (s == int(0x80000000u)) return -1.0f;\n"
                      "  const float m = swvm_norm32(uint(abs(s)), -31);\n"
                      "  return s < 0 ? -m : m;\n}\n\n";
            entry_params.push_back(std::format("constant SwvmStream *swvm_streams [[buffer({})]]",
                                               runtime_info.stream_table_slot));
            entry_params.push_back("uint swvm_base_instance [[base_instance]]");
        }
        for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
            if (!info.loads.Generic(i)) {
                continue;
            }
            generic_inputs[i] = true;
            const AttributeType type = runtime_info.generic_input_types[i];
            const auto ty = MslInputType(type);
            if (runtime_info.table_attributes & (1u << i)) {
                const u32 format = runtime_info.attribute_formats[i];
                const u32 stream = format & 0x1f;
                header += StreamFetch(i, format, type);
                local_struct += std::format("  {} in_attr{};\n", ty, i);
                stage_in_unpack += std::format(
                    "stage_in.in_attr{}=swvm_fetch{}(swvm_streams[{}],gl_VertexID,gl_InstanceIndex,swvm_base_instance);",
                    i, i, std::popcount(runtime_info.table_streams & ((1u << stream) - 1)));
                stage_in_unpacked = true;
                continue;
            }
            if (i >= 31) {
                /* (swvm) Past Metal's attributes, and not fetched: 0, as the renderer's attributes not fetched. */
                local_struct += std::format("  {} in_attr{};\n", ty, i);
                stage_in_unpack += std::format("stage_in.in_attr{}={}(0);", i, ty);
                stage_in_unpacked = true;
                continue;
            }
            in_struct += std::format("  {} in_attr{} [[attribute({})]];\n", ty, i, i);
            /*
             * (swvm) Those fetched as raw integers (AttributeFetch), converted at the start as the GPU's fetch
             * would: the components of 10_10_10_2 from the low bits up, signed ones sign extended; scaled ones to
             * floats.
             */
            const bool is_signed = type == AttributeType::SignedInt || type == AttributeType::SignedScaled;
            const bool scaled = type == AttributeType::SignedScaled || type == AttributeType::UnsignedScaled;
            const std::string raw = std::format("stage_in_raw.in_attr{}", i);
            std::string value;
            switch (runtime_info.attribute_fetch[i]) {
            case AttributeFetch::Direct:
                raw_struct += std::format("  {} in_attr{} [[attribute({})]];\n", ty, i, i);
                value = raw;
                break;
            case AttributeFetch::Scaled32:
                raw_struct += std::format("  {} in_attr{} [[attribute({})]];\n", is_signed ? "int4" : "uint4", i, i);
                value = std::format("float4({})", raw);
                break;
            case AttributeFetch::Packed1010102:
                raw_struct += std::format("  uint in_attr{} [[attribute({})]];\n", i, i);
                value = is_signed ? std::format("int4(int({0}<<22u)>>22,int({0}<<12u)>>22,int({0}<<2u)>>22,int({0})>>30)",
                                                raw)
                                  : std::format("uint4({0}&0x3ffu,({0}>>10u)&0x3ffu,({0}>>20u)&0x3ffu,{0}>>30u)", raw);
                if (scaled) {
                    value = std::format("float4({})", value);
                }
                break;
            }
            stage_in_unpacked |= runtime_info.attribute_fetch[i] != AttributeFetch::Direct;
            local_struct += std::format("  {} in_attr{};\n", ty, i);
            stage_in_unpack += std::format("stage_in.in_attr{}={};", i, value);
        }
        if (!local_struct.empty()) {
            has_stage_in = true;
            if (stage_in_unpacked) {
                header += "struct StageIn {\n" + local_struct + "};\n\n";
                if (!raw_struct.empty()) {
                    header += "struct StageInRaw {\n" + raw_struct + "};\n\n";
                    entry_params.push_back("StageInRaw stage_in_raw [[stage_in]]");
                }
            } else {
                header += "struct StageIn {\n" + in_struct + "};\n\n";
                entry_params.push_back("StageIn stage_in [[stage_in]]");
            }
        }
        if (info.loads[IR::Attribute::VertexId] || capture != VertexCapture::kNone || stream_table) {
            entry_params.push_back("uint gl_VertexID [[vertex_id]]");
        }
        if (capture != VertexCapture::kNone) {
            entry_params.push_back(
                std::format("device float* gs_capture [[buffer({})]]", kGsCaptureBufferIndex));
        }
        // (swvm) Metal's instance id counts from the base instance; Maxwell's (and GL's gl_InstanceID) from the
        // GPU's base instance (msl_state.instance_base). (Not Metal's: the renderer draws instances one by one with
        // it.)
        if (info.loads[IR::Attribute::InstanceId] || capture != VertexCapture::kNone || stream_table) {
            entry_params.push_back("uint gl_InstanceIndex [[instance_id]]");
        }
        if (info.loads[IR::Attribute::BaseVertex]) {
            entry_params.push_back("uint gl_BaseVertex [[base_vertex]]");
        }

        vertex_out();
    } else if (stage == Stage::Fragment) {
        std::string in_struct;
        for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
            if (!info.loads.Generic(i) || !runtime_info.previous_stage_stores.Generic(i)) {
                continue;
            }
            generic_inputs[i] = true;
            if (pulled_inputs[i]) {
                in_struct += std::format("  interpolant<float4, interpolation::{}> in_attr{} [[user(locn{})]];\n",
                                         info.interpolation[i] == Interpolation::Smooth ? "perspective"
                                                                                        : "no_perspective",
                                         i, i);
                continue;
            }
            const auto interp = MslInterpAttr(info.interpolation[i]);
            in_struct += std::format("  float4 in_attr{} [[user(locn{})]]{};\n", i, i, interp);
        }
        /* (swvm) The primitive id a geometry program wrote (its passthrough's), not the draw's own. */
        if (info.loads[IR::Attribute::PrimitiveId] &&
            runtime_info.previous_stage_stores[IR::Attribute::PrimitiveId]) {
            in_struct += "  uint gs_primitive_id [[user(swvm_primid)]] [[flat]];\n";
        }
        if (!in_struct.empty()) {
            has_stage_in = true;
            header += "struct StageIn {\n" + in_struct + "};\n\n";
            entry_params.push_back("StageIn stage_in [[stage_in]]");
        }
        if (info.loads.AnyComponent(IR::Attribute::PositionX) || runtime_info.alpha_to_coverage_dither ||
            runtime_info.sample_masks || runtime_info.polygon_stipple || runtime_info.depth_bounds ||
            runtime_info.window_clip || runtime_info.depth_bias || runtime_info.conservative ||
            runtime_info.raster_samples || runtime_info.smooth) {
            entry_params.push_back("float4 gl_FragCoord [[position]]");
        }
        if (runtime_info.conservative || runtime_info.raster_samples || runtime_info.smooth) {
            entry_params.push_back(
                std::format("texture2d<uint> swvm_cons [[texture({})]]", kConservativeTextureIndex));
        }
        if (runtime_info.depth_bounds) {
            entry_params.push_back(
                std::format("depth2d<float> swvm_zbounds [[texture({})]]", kDepthBoundsTextureIndex));
        }
        if (info.loads[IR::Attribute::FrontFace]) {
            entry_params.push_back("bool gl_FrontFacing [[front_facing]]");
        }
        if (info.loads[IR::Attribute::PointSpriteS] || info.loads[IR::Attribute::PointSpriteT]) {
            entry_params.push_back("float2 gl_PointCoord [[point_coord]]");
        }
        if (runtime_info.sample_passes > 1 &&
            (info.uses_sample_id || (runtime_info.centroid_per_pass && reads_centroid) || StoresToMemory())) {
            /* (its presence makes Metal run it for each sample: only where that shows) */
            entry_params.push_back("uint gl_SampleID [[sample_id]]");
        }
        if (reads_coverage) {
            entry_params.push_back(runtime_info.eight_samples ? "uint swvm_own [[sample_mask]]"
                                                              : "uint swvm_coverage [[sample_mask]]");
            if (runtime_info.eight_samples == 2) {
                entry_params.push_back("float3 swvm_bary [[barycentric_coord, center_no_perspective]]");
            }
        }
        if (info.loads[IR::Attribute::PrimitiveId] || runtime_info.conservative || runtime_info.raster_samples ||
            runtime_info.smooth) {
            entry_params.push_back("uint gl_PrimitiveID [[primitive_id]]");
        }
        /* (swvm) The viewport the primitive went to (0 unless the program before rasterization chose one). */
        if (info.loads[IR::Attribute::ViewportIndex]) {
            entry_params.push_back("uint gl_ViewportIndexIn [[viewport_array_index]]");
        }

        header += "struct StageOut {\n";
        bool any_out = false;
        /*
         * (swvm) Dual-source blending: color outputs 0 and 1, both to target 0 and of its type, a float's; Metal
         * wants both (1 is 0 unless the program stores it). No other target is attached (dual_source_blend).
         */
        second_source = runtime_info.dual_source_blend && info.stores_frag_color[0];
        stores_sample_mask = info.stores_sample_mask && !runtime_info.sample_mask_ignored;
        for (u32 rt = 0; rt < 8; ++rt) {
            if (second_source ? rt < 2 : info.stores_frag_color[rt]) {
                frag_colors[rt] = true;
                const AttributeType type = OutputType(rt);
                const char* name = type == AttributeType::SignedInt     ? "int4"
                                   : type == AttributeType::UnsignedInt ? "uint4"
                                                                        : "float4";
                header += std::format("  {} frag_color{} [[{}]];\n", name, rt,
                                      second_source && rt == 1 ? "color(0), index(1)" : std::format("color({})", rt));
                any_out = true;
                if (TargetOutputs()[rt] && ((runtime_info.logic_op && runtime_info.logic_op_bits[rt]) ||
                                            ((runtime_info.blend_ucode_targets | runtime_info.shader_blend_targets) >>
                                             rt) & 1)) {
                    entry_params.push_back(std::format("{} _dst{} [[color({})]]", name, rt, rt));
                } else if (!second_source && LeavesPixelsOut()) {
                    /* (swvm) What the target holds, in the pipelines that need it read (BuildUnormStore). That a
                       program has these also tells the renderer that it may leave pixels out (PipelineCache). */
                    keeps_target[rt] = true;
                    entry_params.push_back(
                        std::format("{0} swvm_kept{1} [[color({1}), function_constant(swvm_keeps{1})]]", name, rt));
                }
            }
        }
        /* (swvm) What a program that only puts out a depth has instead without it: of the target's type, or Metal
           refuses it; its colour mask is empty (GraphicsPipeline::colour_outputs). */
        const std::string_view only_colour = runtime_info.color_output_types[0] == AttributeType::SignedInt ? "int4"
                                             : runtime_info.color_output_types[0] == AttributeType::UnsignedInt
                                                 ? "uint4"
                                                 : "float4";
        if (info.stores_frag_depth || runtime_info.depth_bias) {
            stores_frag_depth = true;
            /*
             * (swvm) Left out if compiled with SWVM_NO_DEPTH (the renderer's, for draws into no depth buffer): the
             * console drops such a depth, Metal refuses the pipeline. Set with SWVM_SET_DEPTH.
             */
            header += "#ifndef SWVM_NO_DEPTH\n  float gl_FragDepth [[depth(any)]];\n";
            header += any_out || stores_sample_mask || runtime_info.sample_masks
                          ? "#endif\n"
                          : std::format("#else\n  {} frag_color0 [[color(0)]];\n#endif\n", only_colour);
            any_out = true;
        }
        if (stores_sample_mask || runtime_info.sample_masks) {
            header += "  uint gl_SampleMask [[sample_mask]];\n";
            any_out = true;
        }
        /* (swvm) None: the function returns nothing. */
        has_stage_out = any_out;
        header += "};\n\n";
        for (u32 rt = 0; rt < 8; ++rt) {
            if (keeps_target[rt]) {
                header += std::format("constant bool swvm_keeps{0} = swvm_kept_target == {0}u;\n", rt);
            }
        }
        if (stores_frag_depth) {
            header += "#ifdef SWVM_NO_DEPTH\n"
                      "#define SWVM_SET_DEPTH(z)\n"
                      "#else\n"
                      "#define SWVM_SET_DEPTH(z) stage_out.gl_FragDepth=msl_state.depth16!=0u?swvm_depth16(z):(z)\n"
                      "#endif\n\n";
        }
    } else if (stage == Stage::Geometry) {
        /*
         * (swvm) A compute kernel, a thread per input primitive, instance and invocation, as Ryujinx's
         * GeometryToCompute: it reads its input vertices from the vertex program's capture, and writes each vertex it
         * emits and its index (strips cut by restarts) to a part of its output of its own; the renderer draws them.
         */
        has_stage_out = true;
        std::string out_struct = "struct GsOut {\n  float4 gl_Position;\n  float gl_PointSize;\n"
                                 "  float gl_ClipDistance[8];\n  float gl_Layer;\n  float gl_ViewportIndex;\n"
                                 "  float gl_PrimitiveID;\n";
        for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
            if (info.stores.Generic(i)) {
                generic_outputs[i] = true;
                out_struct += std::format("  float4 out_attr{};\n", i);
            }
            if (info.loads.Generic(i)) {
                generic_inputs[i] = true;
            }
        }
        header += out_struct + "};\n\n";
        entry_params.push_back(std::format("device const float* gs_in [[buffer({})]]", kGsInputBufferIndex));
        entry_params.push_back(std::format("device float* gs_out [[buffer({})]]", kGsOutputBufferIndex));
        entry_params.push_back(std::format("device uint* gs_out_idx [[buffer({})]]", kGsOutputIndexBufferIndex));
        entry_params.push_back(std::format("constant GsParams& gs_params [[buffer({})]]", kGsParamsBufferIndex));
        entry_params.push_back(std::format("device const uint* gs_verts [[buffer({})]]", kGsPrimitiveBufferIndex));
        entry_params.push_back(std::format("device atomic_uint* gs_counter [[buffer({})]]", kGsCounterBufferIndex));
        entry_params.push_back("uint3 gs_tid [[thread_position_in_grid]]");
    } else if (stage == Stage::TessellationControl) {
        /*
         * (swvm) A compute kernel, a threadgroup per patch and instance, a thread per output control point: it reads
         * the input control points from the vertex program's capture, and writes its output control points and the
         * patch's values (the tessellation factors among them) to memory, for the evaluation program.
         */
        for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
            generic_inputs[i] = info.loads.Generic(i);
            generic_outputs[i] = info.stores.Generic(i);
        }
        entry_params.push_back(std::format("device const float* tess_in [[buffer({})]]", kTessInputBufferIndex));
        entry_params.push_back(std::format("device float* tess_out [[buffer({})]]", kTessOutputBufferIndex));
        entry_params.push_back(std::format("device float* tess_patch [[buffer({})]]", kTessPatchBufferIndex));
        entry_params.push_back(
            std::format("constant TessParams& tess_params [[buffer({})]]", kTessParamsBufferIndex));
        entry_params.push_back(std::format("device const uint* tess_verts [[buffer({})]]", kTessVertexBufferIndex));
        entry_params.push_back("uint3 tess_group [[threadgroup_position_in_grid]]");
        entry_params.push_back("uint tess_invocation [[thread_index_in_threadgroup]]");
    } else if (stage == Stage::TessellationEval) {
        /*
         * (swvm) A post-tessellation vertex function: its patch's control points and values read from memory (the
         * control program's, or the vertex capture's and the register levels), its outputs a vertex program's.
         */
        for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
            generic_inputs[i] = info.loads.Generic(i);
        }
        if (runtime_info.tess_software) {
            /* (swvm) Its domain point by vertex id (kTessDomainBufferIndex); captured as a vertex program's. */
            entry_params.push_back("uint gl_VertexID [[vertex_id]]");
            entry_params.push_back(
                std::format("device const float4* tess_domain [[buffer({})]]", kTessDomainBufferIndex));
            if (capture != VertexCapture::kNone) {
                entry_params.push_back(std::format("device float* gs_capture [[buffer({})]]", kGsCaptureBufferIndex));
            }
        } else {
            entry_params.push_back(
                std::format("{} tess_coord [[position_in_patch]]", tess_quads ? "float2" : "float3"));
            entry_params.push_back("uint tess_patch_id [[patch_id]]");
            entry_params.push_back("uint tess_instance [[instance_id]]");
        }
        entry_params.push_back(std::format("device const float* tess_in [[buffer({})]]", kTessInputBufferIndex));
        entry_params.push_back(std::format("device const float* tess_patch [[buffer({})]]", kTessPatchBufferIndex));
        entry_params.push_back(
            std::format("constant TessParams& tess_params [[buffer({})]]", kTessParamsBufferIndex));
        entry_params.push_back(std::format("device const uint* tess_verts [[buffer({})]]", kTessVertexBufferIndex));
        vertex_out();
    } else if (stage == Stage::Compute && large_shared) {
        /* (swvm) Of a part of the grid (kLargeSharedBufferIndex): the whole's IDs in BuildEntrySignature. */
        entry_params.push_back("uint3 swvm_wg [[threadgroup_position_in_grid]]");
        entry_params.push_back("uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]]");
        entry_params.push_back("uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]]");
        entry_params.push_back("uint3 swvm_ng [[threadgroups_per_grid]]");
        entry_params.push_back(std::format("device uint* swvm_smem [[buffer({})]]", kLargeSharedBufferIndex));
        entry_params.push_back(std::format("constant uint4* swvm_chunk [[buffer({})]]", kComputeChunkBufferIndex));
    } else if (stage == Stage::Compute) {
        entry_params.push_back("uint3 gl_WorkGroupID [[threadgroup_position_in_grid]]");
        entry_params.push_back("uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]]");
        entry_params.push_back("uint3 gl_GlobalInvocationID [[thread_position_in_grid]]");
        entry_params.push_back("uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]]");
        entry_params.push_back("uint3 gl_NumWorkGroups [[threadgroups_per_grid]]");
    }

    if (stage == Stage::VertexA || stage == Stage::VertexB || stage == Stage::TessellationEval ||
        stage == Stage::Fragment) {
        entry_params.push_back(
            std::format("constant MslDrawState& msl_state [[buffer({})]]", kStateBufferIndex));
    }
    if (info.uses_subgroup_invocation_id || info.uses_subgroup_mask || info.uses_fswzadd ||
        info.uses_subgroup_shuffles) {
        entry_params.push_back("uint gl_SubGroupInvocationARB [[thread_index_in_simdgroup]]");
    }
}

void EmitContext::SetupConstantBuffers(Bindings& bindings) {
    u32 local_slot = 0;
    /* (swvm) Those past kMaxUniformBuffers after the storage buffers (UniformBufferSlot). */
    u32 num_storage = 0, num_uniform = 0;
    for (const auto& desc : info.storage_buffers_descriptors) {
        num_storage += desc.count;
    }
    for (const auto& desc : info.constant_buffer_descriptors) {
        num_uniform += desc.count;
    }
    storage_table = StorageTable(stage, num_storage, num_uniform);
    num_storage = StorageSlots(stage, num_storage, num_uniform);
    for (const auto& desc : info.constant_buffer_descriptors) {
        const std::string name = std::format("{}_cbuf{}", stage_name, desc.index);
        if (desc.index < cbuf_names.size()) {
            cbuf_names[desc.index] = name;
        }
        const u32 slot = UniformBufferSlot(stage, local_slot, num_storage);
        if (slot == kNoBufferSlot) {
            throw NotImplementedException("{} constant buffers and {} storage buffers", local_slot + 1,
                                          num_storage);
        }
        entry_params.push_back(std::format("constant float4* {} [[buffer({})]]", name, slot));
        local_slot += desc.count;
        bindings.uniform_buffer += desc.count;
    }
}

void EmitContext::SetupStorageBuffers(Bindings& bindings) {
    u32 local_slot = 0;
    if (storage_table) {
        /* (swvm) Their addresses in a table (StorageTable). */
        u32 n = 0;
        for (const auto& desc : info.storage_buffers_descriptors) {
            n += desc.count;
        }
        header += std::format("struct SwvmStorage {{ device uint* b[{}]; }};\n", n);
        entry_params.push_back(std::format("constant SwvmStorage& swvm_storage [[buffer({})]]", kStorageBufferBase));
        for (const auto& desc : info.storage_buffers_descriptors) {
            ssbo_names.push_back(std::format("swvm_storage.b[{}]", local_slot));
            local_slot += desc.count;
            bindings.storage_buffer += desc.count;
        }
        return;
    }
    for (const auto& desc : info.storage_buffers_descriptors) {
        const std::string name = std::format("{}_ssbo{}", stage_name, local_slot);
        ssbo_names.push_back(name);
        /* (swvm) As far as the stage's other buffers leave room (StorageBufferSlot). */
        const u32 slot = StorageBufferSlot(stage, local_slot);
        if (slot == kNoBufferSlot) {
            throw NotImplementedException("{} storage buffers", local_slot + 1);
        }
        entry_params.push_back(std::format("device uint* {} [[buffer({})]]", name, slot));
        local_slot += desc.count;
        bindings.storage_buffer += desc.count;
    }
}

void EmitContext::SetupTextures(Bindings& bindings) {
    u32 local_tex = 0;
    /* (swvm) The textures of a descriptor, from slot local_tex on (TextureImageDefinition::Mixed: one by one). */
    const auto declare = [&](const TextureImageDefinition& def, TextureType type) {
        const auto declared = [&](u32 k) {
            return MslTextureType(type, def.is_depth, false, ComponentOf(def.components, k));
        };
        if (def.Mixed()) {
            for (u32 k = 0; k < def.count; ++k) {
                const u32 slot = local_tex + k;
                entry_params.push_back(std::format("{} tex{} [[texture({})]]", declared(k), slot, slot));
            }
        } else if (def.count > 1) {
            entry_params.push_back(
                std::format("array<{}, {}> tex{} [[texture({})]]", declared(0), def.count, local_tex, local_tex));
        } else {
            entry_params.push_back(std::format("{} tex{} [[texture({})]]", declared(0), local_tex, local_tex));
        }
    };
    texture_buffers.reserve(info.texture_buffer_descriptors.size());
    for (const auto& desc : info.texture_buffer_descriptors) {
        texture_buffers.push_back({local_tex, desc.count, false});
        texture_buffers.back().components = desc.components;
        declare(texture_buffers.back(), TextureType::Buffer);
        local_tex += desc.count;
        bindings.texture += desc.count;
    }
    textures.reserve(info.texture_descriptors.size());
    /*
     * (swvm) Past 16 sampler slots (Metal's limit, NVN's is 32): every texture's sampler from a table of them at
     * kSamplerTableIndex (an argument buffer of their IDs) instead. (The vertex program's has the last vertex
     * buffer's index, the renderer drawing one fewer vertex streams then.)
     */
    u32 end = local_tex;
    for (const auto& desc : info.texture_descriptors) {
        end += desc.count;
    }
    sampler_table = end > 16;
    u32 coverages = 0;
    for (const auto& desc : info.texture_descriptors) {
        coverages += desc.custom_border ? desc.count : 0;
    }
    coverage_table = CoverageTable(coverages);
    std::string table_fields = sampler_table ? std::format("array<sampler, {}> s; ", end) : "";
    bool element_compares = false;
    u32 coverage = 0;
    u32 unorm_compares = 0;
    for (const auto& desc : info.texture_descriptors) {
        textures.push_back({local_tex, desc.count, desc.is_depth});
        textures.back().depth_compare = desc.depth_compare;
        textures.back().srgb_mask = desc.srgb_mask;
        textures.back().levels = desc.levels;
        textures.back().element_reads = desc.element_reads;
        textures.back().components = desc.components;
        unorm_compares |= desc.depth_compare.bits;
        /* (swvm) Its coverage (kCoverageTextureBase, or in the table), of its type: of 1.0 where the texture is. */
        if (desc.custom_border) {
            auto& def = textures.back();
            def.coverage = int(coverage);
            def.border = desc.border_color;
            def.compare_func = desc.compare_func;
            const auto ctype = MslTextureType(desc.type, false, false, TextureComponent::Float);
            const std::string decl =
                desc.count > 1 ? std::format("array<{}, {}>", ctype, desc.count) : std::string(ctype);
            if (coverage_table) {
                table_fields += std::format("{} c{}; ", decl, coverage);
                def.cov = std::format("swvm_samplers.c{}", coverage);
            } else {
                entry_params.push_back(
                    std::format("{} cov{} [[texture({})]]", decl, coverage, kCoverageTextureBase + coverage));
                def.cov = std::format("cov{}", coverage);
            }
            if (desc.count > 1) {
                std::string borders, funcs;
                for (u32 k = 0; k < desc.count; ++k) {
                    const auto& c = k < desc.element_borders.size() ? desc.element_borders[k]
                                                                   : std::array<f32, 4>{};
                    borders += std::format("{}float4(as_type<float>({}u),as_type<float>({}u),as_type<float>({}u),"
                                           "as_type<float>({}u))",
                                           k ? "," : "", std::bit_cast<u32>(c[0]), std::bit_cast<u32>(c[1]),
                                           std::bit_cast<u32>(c[2]), std::bit_cast<u32>(c[3]));
                    funcs += std::format("{}{}u", k ? "," : "",
                                         k < desc.element_compare_funcs.size() ? desc.element_compare_funcs[k] : 0);
                }
                header += std::format("constant float4 swvm_border{}[{}] = {{{}}};\n", coverage, desc.count, borders);
                if (desc.is_depth) {
                    header += std::format("constant uint swvm_cmpf{}[{}] = {{{}}};\n", coverage, desc.count, funcs);
                    element_compares = true;
                }
            }
            coverage += desc.count;
        }
        /* (swvm) Multisampled as 2D: see IsMultisample. */
        declare(textures.back(), desc.type);
        if (!sampler_table && desc.count > 1) {
            entry_params.push_back(std::format("array<sampler, {}> samp{} [[sampler({})]]", desc.count, local_tex,
                                               local_tex & 15u));
        } else if (!sampler_table) {
            entry_params.push_back(std::format("sampler samp{} [[sampler({})]]", local_tex, local_tex & 15u));
        }
        local_tex += desc.count;
        bindings.texture += desc.count;
    }
    const auto mixed = [](const TextureImageDefinition& def) { return def.Mixed(); };
    if (std::ranges::any_of(textures, mixed) || std::ranges::any_of(texture_buffers, mixed)) {
        /* (swvm) A read as registers hold it, whatever the components of the texture (emit_msl_image.cpp ByElement). */
        header += "inline float4 swvm_bits(float4 v) { return v; }\ninline float swvm_bits(float v) { return v; }\n"
                  "inline float4 swvm_bits(uint4 v) { return as_type<float4>(v); }\n"
                  "inline float swvm_bits(uint v) { return as_type<float>(v); }\n"
                  "inline float4 swvm_bits(int4 v) { return as_type<float4>(v); }\n"
                  "inline float swvm_bits(int v) { return as_type<float>(v); }\n";
    }
    if (sampler_table || coverage_table) {
        header += std::format("struct SwvmSamplers {{ {}}};\n", table_fields);
        entry_params.push_back(
            std::format("constant SwvmSamplers& swvm_samplers [[buffer({})]]", kSamplerTableIndex));
    }
    if (coverage > 0) {
        /* (swvm) The border's share of a sample (coverage @c, in x) of what it adds (@b: shader_border's). */
        header += "inline float4 swvm_border_add(float4 c, float4 b) { return (1.0f - c.x) * b; }\n";
    }
    const bool q24 = std::ranges::any_of(info.texture_descriptors, [](const auto& d) {
        const auto& c = d.depth_compare;
        return d.AnyRead([](u32 mask) { return (mask & 0x10) != 0; }) || (c.bits == 24 && (c.func == 2 || c.func == 5) && (c.pcf || c.texels));
    });
    if (unorm_compares || q24) {
        /*
         * (swvm) surface.cc's depth_unorm24, a float as the depth target converts it to D24, in floats: x (2^24 - 1),
         * from 1/16 on to the nearest, halves up; below, x 2^24 to the nearest instead. The product with 2^24 and its
         * fraction are exact, and what is rounded of the fraction less x changes no step (checked for every float).
         * swvm_over24: k / (2^24 - 1) of a whole k, correctly rounded.
         */
        header += R"(inline float swvm_steps24(float x) {
  const float s = saturate(x), m = s * 16777216.0f, k = floor(m), d = (m - k) - (s < 0.0625f ? 0.0f : s);
  return k + (d >= 0.5f ? 1.0f : d < -0.5f ? -1.0f : 0.0f);
}
inline float swvm_over24(float k) { return fma(k * 0x1p-24f, 0x1.000002p-24f, k * 0x1p-24f); }
)";
    }
    if (q24) {
        /*
         * (swvm) A read of D24 depth (kept as floats, drawn ones unquantized) as the console's: the stored 24 bits'
         * k / 0xffffff, correctly rounded (gputest compare_probe: fetches, gathers). Values outside [0, 1] (none of
         * depth's) are kept.
         */
        header += R"(inline float swvm_q24_1(float x) {
  return x >= 0.0f && x <= 1.0f ? swvm_over24(swvm_steps24(x)) : x;
}
inline float4 swvm_q24(float4 v) { return float4(swvm_q24_1(v.x), swvm_q24_1(v.y), swvm_q24_1(v.z), swvm_q24_1(v.w)); }
inline float4 swvm_eq24(float4 t, float r, bool ne) { return float4((swvm_q24(t) == r) != ne); }
)";
    }
    if (unorm_compares) {
        /*
         * (swvm) The reference of a comparison with unorm depth: the GPU converts it as the depth target does its
         * writes (surface.cc's depth_unorm24, clear_unorm) and compares the integers; Metal compares floats with the
         * texel's. Z16's texels are k / 65535 (Metal's Depth16Unorm), so the reference's is. D24's are floats
         * (Depth32Float): k / 0xffffff if from a clear or memory, any if drawn; so the bound of the reference's step
         * that keeps the comparison's outcome for any texel (by NV compare function @f: less-equal and greater its
         * lowest float, less and greater-equal the float below the next step's), else k / 0xffffff.
         */
        header += R"(inline float swvm_lowest24(float k) {
  const float h = k - 0.5f;
  if (k <= 1048576.0f) return h * 0x1p-24f;
  return k > 8388608.0f ? (k + 1.0f) * 0x1p-24f : fma(h, 0x1p-24f, h * 0x1p-48f);
}
inline float swvm_dref24(float r, uint f) {
  const float k = swvm_steps24(r);
  switch (f) {
  case 3u: case 4u: return k == 0.0f ? -INFINITY : swvm_lowest24(k);
  case 1u: case 6u: return k == 16777215.0f ? INFINITY : as_type<float>(as_type<uint>(swvm_lowest24(k + 1.0f)) - 1u);
  default: return swvm_over24(k);
  }
}
inline float swvm_dref16(float r) {
  const uint k = uint(saturate(r) * 1048576.0f);
  const float s = float((k >> 4u) + uint((int((k & 15u) << 16u) - int(k) + 524287) >> 20));
  const float q = s * (1.0f / 65535.0f);
  return fma(fma(-65535.0f, q, s), 1.0f / 65535.0f, q);
}
)";
    }
    if (std::ranges::any_of(info.texture_descriptors, [](const auto& d) { return d.is_depth; })) {
        header += "inline float swvm_dref_ftz(float r) { return abs(r) < 0x1p-126f ? copysign(0.0f, r) : r; }\n";
    }
    const bool ifilt = std::ranges::any_of(info.texture_descriptors, [](const auto& d) {
        return d.AnyRead([](u32 mask) { return (mask & 0x280) == 0x280; });
    });
    if (ifilt || std::ranges::any_of(info.texture_descriptors, [](const auto& d) { return d.depth_compare.pcf; })) {
        /*
         * (swvm) Linear filtering of comparisons as the console's (measured, tools/gputest compare_probe): the
         * coordinates (@t, in texels, less a half) to 1/256 of a texel, the nearest; of the fractions fx and fy the
         * product in 1/256, to the nearest, halves up, and the other weights by the bilinear expansion from it (they
         * add up to 256). swvm_pcf_at: where to gather the 2x2 texels (their shared corner, by the texture's size
         * @size); swvm_pcf: their comparisons @g (gather's order) weighted.
         */
        header += R"(inline int2 swvm_pcf_fixed(float2 t) { return int2(floor(t * 256.0f + 0.5f)); }
inline float2 swvm_pcf_at(float2 c, float2 size) {
  const int2 q = swvm_pcf_fixed(c * size - 0.5f);
  return (floor(float2(q) / 256.0f) + 1.0f) / size;
}
inline float swvm_pcf(float4 g, float2 c, float2 size) {
  const int2 q = swvm_pcf_fixed(c * size - 0.5f);
  const int2 f = q - int2(floor(float2(q) / 256.0f)) * 256;
  const int w11 = (f.x * f.y + 128) >> 8;
  return (float(256 - f.x - f.y + w11) * g.w + float(f.x - w11) * g.z + float(f.y - w11) * g.x + float(w11) * g.y) /
         256.0f;
}
)";
    }
    if (ifilt) {
        /*
         * (swvm) Integers filtered bilinearly as the console filters them (measured, tools/gputest int_border_probe:
         * 8, 10, 16 and 32-bit, signed and not): swvm_pcf's position and weights; the sum of the weighted texels
         * (as 40-bit integers, signed ones sign-extended) plus 128, then down 8 bits; of 32-bit formats (@fl 4) not
         * rounded (floor). @fl 1: texels Metal took from its border (coverage @k under a half) are the border's
         * bits @b; 2: signed. The texture @t (of integers), coverage @k (@t if no border), coordinates @c, offset
         * @o.
         */
        header += R"(inline uint swvm_ifilt1(uint4 v, float4 k, float b, int2 f, uint fl) {
  if (fl & 1u) { v = select(v, uint4(as_type<uint>(b)), k < 0.5f); }
  const int w11 = (f.x * f.y + 128) >> 8;
  const long w[4] = { long(f.y - w11), long(w11), long(f.x - w11), long(256 - f.x - f.y + w11) };
  long s = 0;
  for (int i = 0; i < 4; i++) { s += w[i] * ((fl & 2u) ? long(as_type<int>(v[i])) : long(v[i])); }
  return uint((s + ((fl & 4u) ? 0l : 128l)) >> 8);
}
inline float4 swvm_ifilt4(uint4 gx, uint4 gy, uint4 gz, uint4 gw, float4 k, float4 b, int2 f, uint fl) {
  return as_type<float4>(uint4(swvm_ifilt1(gx, k, b.x, f, fl), swvm_ifilt1(gy, k, b.y, f, fl),
                               swvm_ifilt1(gz, k, b.z, f, fl), swvm_ifilt1(gw, k, b.w, f, fl)));
}
template <typename T, typename K>
inline float4 swvm_ifilt(texture2d<T> t, texture2d<K> k, sampler s, float2 c, int2 o, float4 b, uint fl) {
  const float2 sz = float2(t.get_width(0), t.get_height(0)), at = swvm_pcf_at(c, sz);
  const int2 f = swvm_pcf_fixed(c * sz - 0.5f) & 255;
  const float4 kk = (fl & 1u) ? float4(k.gather(s, at, o, component::x)) : float4(1.0f);
  return swvm_ifilt4(uint4(t.gather(s, at, o, component::x)), uint4(t.gather(s, at, o, component::y)),
                     uint4(t.gather(s, at, o, component::z)), uint4(t.gather(s, at, o, component::w)),
                     kk, b, f, fl);
}
template <typename T, typename K>
inline float4 swvm_ifilt(texture2d_array<T> t, texture2d_array<K> k, sampler s, float2 c, uint l, int2 o,
                         float4 b, uint fl) {
  const float2 sz = float2(t.get_width(0), t.get_height(0)), at = swvm_pcf_at(c, sz);
  const int2 f = swvm_pcf_fixed(c * sz - 0.5f) & 255;
  const float4 kk = (fl & 1u) ? float4(k.gather(s, at, l, o, component::x)) : float4(1.0f);
  return swvm_ifilt4(uint4(t.gather(s, at, l, o, component::x)), uint4(t.gather(s, at, l, o, component::y)),
                     uint4(t.gather(s, at, l, o, component::z)), uint4(t.gather(s, at, l, o, component::w)),
                     kk, b, f, fl);
}
)";
    }
    if (std::ranges::any_of(info.texture_descriptors, [](const auto& d) {
            return d.AnyRead([](u32 mask) { return (mask & 0x10080) == 0x10080; });
        })) {
#include "shader_recompiler/backend/msl/integer_filter.inc"
    }
    if (element_compares) {
        /* (swvm) A depth comparison of @r with @d by NV compare function @f (TextureDescriptor::compare_func). */
        header += "inline float swvm_cmp(float r, float d, uint f) { switch (f) { case 1u: return float(r < d); "
                  "case 2u: return float(r == d); case 3u: return float(r <= d); case 4u: return float(r > d); "
                  "case 5u: return float(r != d); case 6u: return float(r >= d); case 7u: return 1.0f; "
                  "default: return 0.0f; } }\n";
    }
}

void EmitContext::SetupImages(Bindings& bindings) {
    /* (swvm) After the textures, counting each element of arrays of them. */
    u32 local_img = 0;
    for (const auto& def : texture_buffers) {
        local_img += def.count;
    }
    for (const auto& def : textures) {
        local_img += def.count;
    }
    const auto declare = [&](const std::string& itype, u32 count) {
        if (count > 1) {
            entry_params.push_back(
                std::format("array<{}, {}> img{} [[texture({})]]", itype, count, local_img, local_img));
        } else {
            entry_params.push_back(std::format("{} img{} [[texture({})]]", itype, local_img, local_img));
        }
    };
    image_buffers.reserve(info.image_buffer_descriptors.size());
    for (const auto& desc : info.image_buffer_descriptors) {
        image_buffers.push_back({local_img, desc.count, false});
        declare(MslImageType(TextureType::Buffer, MslImageComponent(desc.format, desc.is_integer, desc.is_signed),
                             desc.is_written, desc.is_read),
                desc.count);
        local_img += desc.count;
        bindings.image += desc.count;
    }
    images.reserve(info.image_descriptors.size());
    for (const auto& desc : info.image_descriptors) {
        images.push_back({local_img, desc.count, false});
        declare(MslImageType(desc.type, MslImageComponent(desc.format, desc.is_integer, desc.is_signed),
                             desc.is_written, desc.is_read),
                desc.count);
        local_img += desc.count;
        bindings.image += desc.count;
    }
}

bool EmitContext::StoresToMemory() const {
    const auto written = [](const auto& descs) {
        return std::any_of(descs.begin(), descs.end(), [](const auto& d) { return d.is_written; });
    };
    return info.stores_global_memory || written(info.storage_buffers_descriptors) ||
           written(info.image_descriptors) || written(info.image_buffer_descriptors);
}

bool EmitContext::StateLeavesPixelsOut() const {
    const bool alpha = frag_colors[0] && (runtime_info.alpha_to_coverage_dither ||
                                          (runtime_info.alpha_test_func &&
                                           *runtime_info.alpha_test_func != CompareFunction::Always));
    return stores_sample_mask || alpha || runtime_info.sample_masks || runtime_info.polygon_stipple ||
           runtime_info.depth_bounds || runtime_info.window_clip || runtime_info.conservative ||
           runtime_info.raster_samples || runtime_info.smooth;
}

bool EmitContext::StateDiscards() const {
    return stores_frag_depth || StateLeavesPixelsOut();
}

bool EmitContext::LeavesPixelsOut() const {
    return StateLeavesPixelsOut() || info.uses_demote_to_helper_invocation ||
           (frag_colors[0] && runtime_info.alpha_to_coverage);
}

std::string_view EmitContext::Discard() const {
    /* (No layer has that number.) */
    return StoresToMemory() ? "if(msl_state.draw_layer!=0xffffffffu)discard_fragment();" : "discard_fragment();";
}

bool EmitContext::EarlyTestsUnchanged() const {
    return !StateDiscards() && !info.uses_demote_to_helper_invocation && !StoresToMemory();
}

std::string EmitContext::BuildEntrySignature(u32 shared_memory_size) const {
    std::string sig;
    if (stage == Stage::VertexA || stage == Stage::VertexB) {
        sig += capture == VertexCapture::kOnly ? "vertex void main0(\n" : "vertex StageOut main0(\n";
    } else if (stage == Stage::Fragment) {
        /* (swvm) Early depth tests forced: not of shaders writing depth, which Metal refuses (Vulkan ignores the
           depth they write). Or the console's own (tested_before), only asked for where stores show them and nothing
           after them leaves the fragment out. */
        const bool before = runtime_info.tested_before && StoresToMemory() && !StateDiscards() &&
                            !(frag_colors[0] && runtime_info.alpha_to_coverage);
        if ((runtime_info.force_early_z && !stores_frag_depth) || before) {
            sig += "[[early_fragment_tests]] ";
        } else if (EarlyTestsUnchanged()) {
            sig += "SWVM_EARLY_TESTS ";
        }
        sig += has_stage_out ? "fragment StageOut main0(\n" : "fragment void main0(\n";
    } else if (stage == Stage::TessellationEval && runtime_info.tess_software) {
        sig += capture == VertexCapture::kOnly ? "vertex void main0(\n" : "vertex StageOut main0(\n";
    } else if (stage == Stage::TessellationEval) {
        sig += std::format("[[patch({})]] vertex StageOut main0(\n", tess_quads ? "quad" : "triangle");
    } else if (stage == Stage::Compute || stage == Stage::Geometry || stage == Stage::TessellationControl) {
        sig += "kernel void main0(\n";
    } else {
        sig += "void main0(\n";
    }
    for (size_t i = 0; i < entry_params.size(); ++i) {
        sig += "  " + entry_params[i];
        if (i + 1 < entry_params.size()) {
            sig += ",";
        }
        sig += "\n";
    }
    sig += ") {\n";
    if (stage == Stage::TessellationControl) {
        /* (swvm) The patch's values, and its output control points. */
        sig += std::format("const uint tess_patch_id = tess_group.x, tess_instance = tess_group.y;\n"
                           "const uint tess_region = tess_instance * tess_params.patch_count + tess_patch_id;\n"
                           "device float* tess_pv = tess_patch + tess_region * {}u;\n"
                           "device float* tess_ov = tess_out + tess_region * {}u;\n",
                           kTessPatchWords, tess_output_vertices * tess_out_layout.words);
    } else if (stage == Stage::TessellationEval && runtime_info.tess_software) {
        sig += "const float4 tess_point = tess_domain[gl_VertexID];\n"
               "const float2 tess_coord = tess_point.xy;\n"
               "const uint tess_region = as_type<uint>(tess_point.z);\n"
               "const uint tess_patch_id = tess_region % max(tess_params.patch_count, 1u);\n"
               "const uint tess_instance = tess_region / max(tess_params.patch_count, 1u);\n"
               "const uint gl_InstanceIndex = 0u;\n"
               "device const float* tess_pv = tess_patch + tess_region * tess_params.patch_stride;\n";
    } else if (stage == Stage::TessellationEval) {
        sig += "const uint tess_region = tess_instance * tess_params.patch_count + tess_patch_id;\n"
               "device const float* tess_pv = tess_patch + tess_region * tess_params.patch_stride;\n";
    }
    if (stage == Stage::Geometry) {
        /*
         * (swvm) Thread (primitive, instance, invocation): its part of the output, gs_max_vertices vertices and
         * gs_indices indices; gs_iv: where its input vertices start in the capture.
         */
        sig += std::format("if (gs_tid.x >= gs_params.prim_count || gs_tid.y >= gs_params.instance_count || "
                           "gs_tid.z >= {}u) return;\n",
                           gs_invocations);
        sig += std::format("const uint gs_prim = gs_tid.x, gs_invocation = gs_tid.z;\n"
                           "const uint gs_prim_id = gs_params.ids_after ? gs_verts[gs_params.prim_count * {}u + "
                           "gs_prim] : gs_params.prim_base + gs_prim;\n"
                           "const uint gs_region = (gs_tid.y * gs_params.prim_count + gs_prim) * {}u + gs_invocation;\n"
                           "const uint gs_vbase = gs_region * {}u, gs_ibase = gs_region * {}u;\n",
                           gs_input_vertices, gs_invocations, gs_max_vertices, gs_indices);
        sig += std::format("uint gs_iv[{}];\n"
                           "for (uint _k = 0u; _k < {}u; ++_k) {{ gs_iv[_k] = (gs_tid.y * gs_params.vid_count + "
                           "gs_verts[gs_prim * {}u + _k]) * {}u; }}\n",
                           gs_input_vertices, gs_input_vertices, gs_input_vertices, gs_in_layout.words);
        sig += "uint gs_nv = 0u, gs_ni = 0u, gs_strip = 0u, gs_prims = 0u;\n"
               "GsOut stage_out{};\n";
        if (gs_streams) {
            /* The other streams' indices, past all regions' drawn ones; each stream's strip. */
            sig += std::format("const uint gs_sbase = gs_params.prim_count * gs_params.instance_count * {}u * {}u + "
                               "gs_ibase;\nuint gs_ns = 0u, gs_sstrip[4] = {{0u, 0u, 0u, 0u}};\n",
                               gs_invocations, gs_indices);
        }
    } else if (has_stage_out) {
        sig += "StageOut stage_out{};\n";
    }
    if (stage == Stage::Compute && large_shared) {
        sig += std::format("const uint3 gl_WorkGroupID = swvm_wg + swvm_chunk[0].xyz;\n"
                           "const uint3 gl_NumWorkGroups = swvm_chunk[1].xyz;\n"
                           "const uint3 gl_GlobalInvocationID = gl_WorkGroupID * uint3({}u, {}u, {}u) + "
                           "gl_LocalInvocationID;\n"
                           "device uint* smem = swvm_smem + ((swvm_wg.z * swvm_ng.y + swvm_wg.y) * swvm_ng.x + "
                           "swvm_wg.x) * {}u;\n",
                           workgroup_size[0], workgroup_size[1], workgroup_size[2],
                           Common::DivCeil(shared_memory_size, 4U));
    } else if (shared_memory_size > 0 && stage == Stage::Compute) {
        sig += std::format("threadgroup uint smem[{}];\n", Common::DivCeil(shared_memory_size, 4U));
    }
    if (reads_clock) {
        sig += "uint swvm_clock=0u;\n";
    }
    if (reduces_barriers) {
        sig += "uint swvm_bar_result=0u;\n";
        if (stage == Stage::Compute) {
            sig += "threadgroup atomic_uint swvm_bar_count;\n";
        }
    }
    return sig;
}

std::string EmitContext::BuildReturnStatement() const {
    if (stage == Stage::Geometry) {
        /* (swvm) The indices past those written, restarts; the primitives emitted counted. */
        const std::string streams =
            gs_streams ? std::format(" for (; gs_ns < {}u; ++gs_ns) {{ gs_out_idx[gs_sbase + gs_ns] = 0xffffffffu; }}",
                                     gs_indices)
                       : "";
        return std::format("{{ for (; gs_ni < {}u; ++gs_ni) {{ gs_out_idx[gs_ibase + gs_ni] = 0xffffffffu; }}{}"
                           " if (gs_prims != 0u) {{ atomic_fetch_add_explicit(gs_counter, gs_prims, "
                           "memory_order_relaxed); }} }} return;",
                           gs_indices, streams);
    }
    if (stage == Stage::VertexA || stage == Stage::VertexB || stage == Stage::TessellationEval) {
        std::string cap;
        if (capture != VertexCapture::kNone && (stage != Stage::TessellationEval || runtime_info.tess_software)) {
            /*
             * (swvm) The outputs as the shader wrote them, at the vertex's slot (VertexCapture): none for the
             * vertex ids past those the header has (Metal's restart index, in lists).
             */
            const CaptureLayout layout{info.stores, false};
            cap = std::format("{{ device const uint* _ch = reinterpret_cast<device const uint*>(gs_capture);"
                              " const uint _ci = gl_InstanceIndex - _ch[0], _cs = gl_VertexID - _ch[1];"
                              " if (_ci < _ch[3] && _cs < _ch[2]) {{"
                              " device float* _cv = gs_capture + {}u + (_ci * _ch[2] + _cs) * {}u;",
                              kCaptureHeaderWords, layout.words);
            const auto put = [&](IR::Attribute a, const std::string& value) {
                if (layout.Offset(a) >= 0) {
                    cap += std::format(" _cv[{}] = {};", layout.Offset(a), value);
                }
            };
            for (u32 c = 0; c < 4; ++c) {
                put(IR::Attribute::PositionX + c, std::format("stage_out.gl_Position.{}", "xyzw"[c]));
            }
            put(IR::Attribute::PointSize, "stage_out.gl_PointSize");
            for (u32 c = 0; c < 8 && stores_clip_distance; ++c) {
                put(IR::Attribute::ClipDistance0 + c, std::format("stage_out.gl_ClipDistance[{}]", c));
            }
            for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
                for (u32 c = 0; c < 4 && generic_outputs[i]; ++c) {
                    put(IR::Attribute::Generic0X + i * 4 + c, std::format("stage_out.out_attr{}.{}", i, "xyzw"[c]));
                }
            }
            cap += " } }";
            if (capture == VertexCapture::kOnly) {
                return cap + " return;";
            }
        }
        const std::string cull = info.stores[IR::Attribute::Layer] ? BuildLayerCull("stage_out", "stage_out.gl_Layer") : "";
        // (swvm) A viewport swizzle (RuntimeInfo::viewport_swizzle) only where one is set: the epilogue of every
        // other program as it was (a branch not taken still changed Metal's rounding).
        const std::string swizzle =
            runtime_info.viewport_swizzle
                ? " stage_out.gl_Position = swvm_swizzle(stage_out.gl_Position, msl_state.swizzle);"
                : "";
        // (swvm) Points with OpenGL's centre mode (RuntimeInfo::point_nudge): moved right a subpixel step.
        // (swvm) 1-pixel lines (RuntimeInfo::line_nudge): moved a subpixel step left and up.
        const std::string nudge =
            runtime_info.point_nudge ? " stage_out.gl_Position.x += msl_state.point_nudge * stage_out.gl_Position.w;"
            : runtime_info.line_nudge
                ? " stage_out.gl_Position.x -= msl_state.point_nudge * stage_out.gl_Position.w;"
                  " stage_out.gl_Position.y += msl_state.line_nudge_y * stage_out.gl_Position.w;"
                : "";
        return cap + cull + BuildPredicateCull("stage_out") +
               "\n#ifdef SWVM_RT_LAYER\nstage_out.swvm_rt_layer = msl_state.rt_layer;\n#endif\n"
               "{" + swizzle + nudge + " stage_out.gl_Position.y *= msl_state.clip_y_scale;"
               " stage_out.gl_Position.z = stage_out.gl_Position.z * msl_state.z_scale +"
               " stage_out.gl_Position.w * msl_state.z_bias;"
               " if (msl_state.depth16 != 0u) stage_out.gl_Position.z = swvm_depth16_clip(stage_out.gl_Position.z,"
               " stage_out.gl_Position.w, msl_state.z_near, msl_state.z_range); } return stage_out;";
    }
    if (stage == Stage::Fragment && ((frag_colors[0] && (runtime_info.alpha_test_func ||
                                                         runtime_info.alpha_to_coverage_dither)) ||
                                     runtime_info.sample_masks || runtime_info.logic_op ||
                                     (runtime_info.eight_samples && stores_sample_mask) ||
                                     runtime_info.blend_ucode_targets || runtime_info.shader_blend_targets ||
                                     (runtime_info.depth_bias && !info.stores_frag_depth) ||
                                     runtime_info.polygon_stipple ||
                                     runtime_info.depth_bounds || runtime_info.window_clip ||
                                     runtime_info.coverage_modulation)) {
        std::string test;
        if (runtime_info.window_clip) {
            // (swvm) Window clip rectangles: [min, max) each; inside any, as wclip_mode 0 (inclusive) draws, 1
            // (exclusive) does not; 2 (clip all) never draws.
            test += "{ uint2 _wp = uint2(gl_FragCoord.xy); bool _win = false;"
                    " for (uint _i = 0u; _i < 8u; _i++) {"
                    " uint _h = msl_state.wclip[2u * _i], _v = msl_state.wclip[2u * _i + 1u];"
                    " _win = _win || (_wp.x >= (_h & 0xffffu) && _wp.x < (_h >> 16) && _wp.y >= (_v & 0xffffu) &&"
                    " _wp.y < (_v >> 16)); }"
                    " if (msl_state.wclip_mode >= 2u || _win == (msl_state.wclip_mode == 1u)) discard_fragment(); } ";
        }
        if (runtime_info.depth_bounds) {
            // (swvm) The depth stored, in the format's steps if unorm (zb_scale), inside [zb_min, zb_max].
            test += "{ float _zb = swvm_zbounds.read(uint2(gl_FragCoord.xy));"
                    " if (msl_state.zb_scale != 0.0f) _zb = rint(_zb * msl_state.zb_scale);"
                    " if (!(_zb >= msl_state.zb_min && _zb <= msl_state.zb_max)) discard_fragment(); } ";
        }
        if (runtime_info.polygon_stipple) {
            // (swvm) SET_POLYGON_STIPPLE: the window position's bit of the pattern (RuntimeInfo::polygon_stipple).
            std::string words;
            for (const u32 w : *runtime_info.polygon_stipple) {
                words += std::format("{}{:#x}u", words.empty() ? "" : ", ", w);
            }
            // Of the window's own pixels (MslDrawState::window_*): less the window offset, rows from the bottom
            // with the origin there.
            test += std::format("{{ const uint _ps[32] = {{{}}};"
                                " const uint _x = uint(int(gl_FragCoord.x) - msl_state.window_x);"
                                " const uint _y = uint(msl_state.window_flip != 0u ?"
                                " msl_state.window_y - 1 - int(gl_FragCoord.y) : int(gl_FragCoord.y) - msl_state.window_y);"
                                " if (((_ps[_y & 31u] >> ((_x & 24u) | (7u - (_x & 7u)))) & 1u)"
                                " == 0u) {} }} ",
                                words, Discard());
        }
        if (frag_colors[0] && runtime_info.alpha_test_func) {
            // (swvm) The alpha test, as Ryujinx's: color 0's alpha against the reference, the fragment discarded if
            // false. (With Discard, here and below: Metal leaves out the stores of a program that it sees always
            // discards, as with an alpha that is a constant.)
            static constexpr std::array<const char*, 8> kOps{"false", "<", "==", "<=", ">", "!=", ">=", "true"};
            const auto f = static_cast<size_t>(*runtime_info.alpha_test_func);
            if (f == 0) {
                test = std::format("{} ", Discard());
            } else if (f != 7) {
                test += std::format("if (!(stage_out.frag_color0.w {} as_type<float>({}u))) {} ", kOps[f],
                                    std::bit_cast<u32>(runtime_info.alpha_test_reference), Discard());
            }
        }
        if (frag_colors[0] && runtime_info.alpha_to_coverage_dither) {
            // (swvm) Ryujinx's GenerateAlphaToCoverageDitherDiscard: alpha in eighths picks a 2x2 pattern of pixels.
            test += "{ uint _xy = (uint(gl_FragCoord.x) & 1u) | ((uint(gl_FragCoord.y) & 1u) << 1);"
                    " uint _qa = min(uint(saturate(stage_out.frag_color0.w) * 8.0f), 7u);"
                    " if (((0xfbb99110u >> ((_qa << 2) | _xy)) & 1u) == 0u) " +
                    std::string{Discard()} + " } ";
        }
        if (runtime_info.sample_masks) {
            // (swvm) SET_SAMPLE_MASK_X*_Y*: the samples each pixel of a 2x2 quad may cover, with what the shader
            // writes.
            const auto& m = *runtime_info.sample_masks;
            test += std::format("{{ const uint _sm[4] = {{{}u, {}u, {}u, {}u}}; stage_out.gl_SampleMask {}= "
                                "_sm[(uint(gl_FragCoord.x) & 1u) | ((uint(gl_FragCoord.y) & 1u) << 1)]; }} ",
                                m[0], m[1], m[2], m[3], stores_sample_mask ? "&" : "");
        }
        if (runtime_info.eight_samples && (stores_sample_mask || runtime_info.sample_masks)) {
            test += "stage_out.gl_SampleMask >>= msl_state.first_sample; ";
        }
        if (runtime_info.coverage_modulation) {
            // (swvm) Coverage modulation: each float colour output's RGB, alpha or both times the factor of the raster
            // samples covered (swvm_cov, the prologue's).
            std::string factors;
            for (const float f : runtime_info.coverage_factors) {
                factors += std::format("{}as_type<float>({:#x}u)", factors.empty() ? "" : ", ", std::bit_cast<u32>(f));
            }
            static constexpr std::array<const char*, 4> kParts{"", ".xyz", ".w", ""};
            test += std::format("{{ const float _cm[32] = {{{}}}; const float _cf = _cm[min(swvm_cov, 31u)];", factors);
            for (u32 rt = 0; rt < 8; ++rt) {
                const AttributeType type = OutputType(rt);
                if (frag_colors[rt] && type != AttributeType::SignedInt && type != AttributeType::UnsignedInt) {
                    test += std::format(" stage_out.frag_color{}{} *= _cf;", rt, kParts[runtime_info.coverage_modulation]);
                }
            }
            test += " } ";
        }
        if (runtime_info.logic_op) {
            test += BuildLogicOp();
        }
        if (runtime_info.blend_ucode_targets) {
            test += BuildBlendUcode();
        }
        if (runtime_info.shader_blend_targets) {
            test += BuildShaderBlend();
        }
        if (runtime_info.depth_bias && !info.stores_frag_depth) {
            // (swvm) Polygon offset as the console adds it (depth_probe): units in the format's steps, plus the
            // slope (max(|dz/dx|, |dz/dy|), swvm_zslope's) times its scale; a clamp of the offset's sign caps it.
            test += "{ float _zo = msl_state.zbias_units + msl_state.zbias_slope * swvm_zslope;"
                    " if (msl_state.zbias_clamp > 0.0f) _zo = min(_zo, msl_state.zbias_clamp);"
                    " else if (msl_state.zbias_clamp < 0.0f) _zo = max(_zo, msl_state.zbias_clamp);"
                    " const float _z = gl_FragCoord.z + _zo;"
                    " SWVM_SET_DEPTH(_z); } ";
        }
        return test + BuildUnormStore() + (has_stage_out ? "return stage_out;" : "return;");
    }
    if (has_stage_out) {
        return (stage == Stage::Fragment ? BuildUnormStore() : std::string{}) + "return stage_out;";
    }
    return "return;";
}

std::array<bool, 8> EmitContext::TargetOutputs() const {
    std::array<bool, 8> outputs = frag_colors;
    outputs[1] = outputs[1] && !second_source;
    return outputs;
}

AttributeType EmitContext::OutputType(u32 index) const {
    return runtime_info.color_output_types[second_source ? 0 : index];
}

/*
 * (swvm) Each float color output whose target stores it as it is (swvm_unorm_kinds, the renderer's: unorm, not
 * blended, no logic op): converted as the hardware converts it (swvm_unorm, as a clear colour), to the value Metal
 * stores exactly; Metal's own conversion rounds to the nearest, halves up, of all the bits. Not alpha to coverage's
 * alpha, which Metal takes the coverage from. A blended target's (blend_kind): converted as the hardware converts
 * blend inputs, before Metal blends.
 */
std::string EmitContext::BuildUnormStore() const {
    std::string out;
    for (u32 rt = 0; rt < 8; ++rt) {
        const AttributeType type = OutputType(rt);
        if (!frag_colors[rt] || type == AttributeType::SignedInt || type == AttributeType::UnsignedInt) {
            continue;
        }
        const u32 target = second_source ? 0 : rt;
        out += std::format("if (((swvm_unorm_kinds >> {0}u) & 15u) != 0u) {{ stage_out.frag_color{1}{2} ="
                           " swvm_unorm(stage_out.frag_color{1}, (swvm_unorm_kinds >> {0}u) & 15u){2}; }} ",
                           4 * target, rt, rt == 0 && runtime_info.alpha_to_coverage ? ".xyz" : "");
    }
    /* What the target holds that the program is to read (swvm_kept_target, the renderer's: read_targets), kept where
       the pixel is left out: it is there anyway. */
    for (u32 rt = 0; rt < 8; ++rt) {
        if (keeps_target[rt]) {
            out += std::format("if (swvm_keeps{0}) {{ if (simd_is_helper_thread()) stage_out.frag_color{0} ="
                               " swvm_kept{0}; }} ", rt);
        }
    }
    return out;
}

/*
 * (swvm) Advanced blending: the blend microcode, run on each color output of blend_ucode_targets (source) and what
 * its target holds (destination, premultiplied), as the hardware's (Ryujinx's UcodeAssembler names): RGB registers
 * Temp0-2 and PBR, each with an alpha lane; an instruction's result swizzled, then written (by its write mask, the
 * components its condition holds for, against the CC register) to its destination and PBR, the previous result; its
 * result in CC if it says. The output: Temp0's RGB, Temp1's alpha (RToA's), what it computes (blend_ucode_enable).
 */
std::string EmitContext::BuildBlendUcode() const {
    return MSL::BuildBlendUcode(runtime_info, TargetOutputs());
}

std::string BuildBlendUcode(const RuntimeInfo& runtime_info, const std::array<bool, 8>& frag_colors) {
    static constexpr std::array<const char*, 8> kAc{"_bs.rgb", "_bd.rgb", "float3(_bs.a)", "float3(_bd.a)",
                                                    "_t0",     "_t1",     "_t2",           "_pb"};
    static constexpr std::array<const char*, 4> kDst{"_t0", "_t1", "_t2", "_pb"};
    static constexpr std::array<const char*, 6> kSwizzle{"", ".yzx", ".xxx", ".yyy", ".zzz", ""};
    static constexpr std::array<const char*, 4> kMask{"bool3(true)", "bool3(true, false, false)",
                                                      "bool3(false, true, false)", "bool3(false, false, true)"};
    static constexpr std::array<const char*, 8> kCc{"bool3(false)", "bool3(true)", "(_cc == 0.0f)", "(_cc != 0.0f)",
                                                    "(_cc < 0.0f)", "(_cc <= 0.0f)", "(_cc > 0.0f)", "(_cc >= 0.0f)"};
    const auto bits = [](float v) { return std::format("as_type<float>(0x{:08x}u)", std::bit_cast<u32>(v)); };
    std::string program;
    for (u32 i = 0; i < runtime_info.blend_ucode_size; ++i) {
        const u32 w = runtime_info.blend_ucode[i];
        const u32 cc = w & 7, inst = (w >> 3) & 7, ci = (w >> 6) & 7;
        const u32 a = (w >> 9) & 7, b = (w >> 12) & 0xf, c = (w >> 16) & 7, d = (w >> 19) & 0xf;
        const u32 swizzle = (w >> 23) & 7, mask = (w >> 26) & 3, dst = (w >> 28) & 3;
        const auto& k = runtime_info.blend_ucode_constants[ci];
        const auto bd = [&](u32 x) -> std::string {
            switch (x) {
            case 0: return "float3(0.0f)";
            case 1: return "float3(1.0f)";
            case 2: return "_bs.rgb";
            case 3: return "float3(_bs.a)";
            case 4: return "float3(1.0f - _bs.a)";
            case 5: return "_bd.rgb";
            case 6: return "float3(_bd.a)";
            case 7: return "float3(1.0f - _bd.a)";
            case 9: return "_t0";
            case 10: return "_t1";
            case 11: return "_t2";
            case 12: return "_pb";
            case 13: return std::format("float3({}, {}, {})", bits(k[0]), bits(k[1]), bits(k[2]));
            default:
                LOG_WARNING(Shader, "Unknown blend microcode operand {}", x);
                return "float3(0.0f)";
            }
        };
        const std::string A = kAc[a], B = bd(b), C = kAc[c], D = bd(d);
        std::string r;
        switch (inst) {
        case 0: r = std::format("{} * {} + {} * {}", A, B, C, D); break;
        case 1: r = std::format("{} * {} - {} * {}", A, B, C, D); break;
        case 2: r = std::format("min({}, {})", A, B); break;
        case 3: r = std::format("max({}, {})", A, B); break;
        case 4: r = std::format("1.0f / {}", A); break;
        case 5: r = std::format("{} + {}", B, D); break;
        case 6: r = std::format("{} - {}", B, D); break;
        default:
            LOG_WARNING(Shader, "Unknown blend microcode instruction {}", inst);
            r = "float3(0.0f)";
            break;
        }
        if (swizzle > 5) {
            LOG_WARNING(Shader, "Unknown blend microcode swizzle {}", swizzle);
        }
        program += std::format("{{ float3 _r = float3({}){}; bool3 _m = {} & {};", r, kSwizzle[std::min(swizzle, 5u)],
                               kCc[cc], kMask[mask]);
        const std::array<u32, 2> targets{dst, 3};
        for (u32 t = 0; t < (dst == 3 ? 1u : 2u); ++t) {
            if (swizzle == 5) {
                program += std::format(" if (_m.x) {}a = _r.x;", kDst[targets[t]]);
            } else {
                program += std::format(" {0} = select({0}, _r, _m);", kDst[targets[t]]);
            }
        }
        program += (w >> 31) ? " _cc = _r; }\n" : " }\n";
    }
    std::string out;
    for (u32 rt = 0; rt < 8; ++rt) {
        if (!frag_colors[rt] || !((runtime_info.blend_ucode_targets >> rt) & 1)) {
            continue;
        }
        const bool clamp = (runtime_info.blend_ucode_clamp >> rt) & 1;
        out += std::format("{{ float4 _bs = {}(stage_out.frag_color{}); float4 _bd = _dst{};"
                           " float3 _t0 = 0.0f, _t1 = 0.0f, _t2 = 0.0f, _pb = 0.0f, _cc = 0.0f;"
                           " float _t0a = 0.0f, _t1a = 0.0f, _t2a = 0.0f, _pba = 0.0f;\n{}"
                           " stage_out.frag_color{} = float4({}, {}); }} ",
                           clamp ? "saturate" : "", rt, rt, program, rt,
                           runtime_info.blend_ucode_enable & 1 ? "_t0" : "_bs.rgb",
                           runtime_info.blend_ucode_enable & 2 ? "_t1a" : "_bs.a");
    }
    return out;
}

/*
 * (swvm) Blending in the fragment program, of each color output of shader_blend_targets (ShaderBlend), with what its
 * target holds (_dst), as the console blends (measured, tools/gputest blend_probe): the source, the constant and the
 * factors as blend inputs (fp16 truncated, unorm as unblended output at the channel's precision, RGB10A2's alpha at
 * 10 bits), the destination as stored; ONE_MINUS factors of fp16 rounded to the nearest; the exact result rounded once
 * (fp16 to the nearest even, unorm to the nearest, halves up; RGB10A2's alpha then as unblended 2-bit output). The
 * output is the stored value, which Metal stores exactly (no unorm conversion, no Metal blending).
 */
std::string EmitContext::BuildShaderBlend() const {
    return MSL::BuildShaderBlend(runtime_info, TargetOutputs());
}

std::string BuildShaderBlend(const RuntimeInfo& runtime_info, const std::array<bool, 8>& frag_colors) {
    std::string out;
    for (u32 rt = 0; rt < 8; ++rt) {
        if (!frag_colors[rt] || !((runtime_info.shader_blend_targets >> rt) & 1)) {
            continue;
        }
        const ShaderBlend& b = runtime_info.shader_blend[rt];
        const bool half = b.kind == 1, snorm = b.kind == 6 || b.kind == 7;
        /* RGB10A2, and 5- and 6-bit targets, blended as unorm8: steps as floats. */
        const bool rgb10 = b.kind == 3, low = b.kind == 4 || b.kind == 5, floats = half || rgb10 || low;
        const std::string vec3 = floats ? "float3" : snorm ? "int3" : "uint3";
        /* Factor @f of RGB (@alpha false) or alpha, of _S, _D, _K. */
        const auto factor = [&](u32 f, bool alpha) -> std::string {
            const char* c = alpha ? ".a" : ".rgb";
            const std::string one = half ? (alpha ? "1.0f" : "float3(1.0f)") : (alpha ? "_m" : vec3 + "(_m)");
            const auto om = [&](const std::string& x) {
                return half ? std::format("swvm_half_om({})", x) : std::format("(_m - {})", x);
            };
            const auto splat = [&](const std::string& x) {
                return alpha ? x : std::format("{}({})", vec3, x);
            };
            switch (f) {
            case 0: return alpha ? (floats ? "0.0f" : snorm ? "0" : "0u") : vec3 + (floats ? "(0.0f)" : "(0)");
            case 2: return std::format("_S{}", c);
            case 3: return om(std::format("_S{}", c));
            case 4: return splat("_S.a");
            case 5: return splat(om("_S.a"));
            case 6: return std::format("_D{}", c);
            case 7: return om(std::format("_D{}", c));
            case 8: return splat("_D.a");
            case 9: return splat(om("_D.a"));
            case 10: return alpha ? one : splat(std::format("min(_S.a, {})", om("_D.a")));
            case 11: return std::format("_K{}", c);
            case 12: return om(std::format("_K{}", c));
            case 13: return splat("_K.a");
            case 14: return splat(om("_K.a"));
            default: return one;
            }
        };
        const std::array<u32, 4> eq{b.rgb_eq, b.rgb_eq, b.rgb_eq, b.alpha_eq};
        std::string body;
        if (half) {
            body = std::format("const float4 _S = swvm_unorm(stage_out.frag_color{0}, 8u), _D = _dst{0},"
                               " _K = swvm_unorm({1}, 8u);"
                               " const float4 _fs = float4({2}, {3}), _fd = float4({4}, {5});"
                               " stage_out.frag_color{0} = float4(",
                               rt, runtime_info.shader_blend_constant, factor(b.rgb_src, false),
                               factor(b.alpha_src, true), factor(b.rgb_dst, false), factor(b.alpha_dst, true));
            for (u32 c = 0; c < 4; ++c) {
                body += std::format("{0}swvm_blend_half(_S[{1}], _fs[{1}], _D[{1}], _fd[{1}], {2}u)", c ? ", " : "", c,
                                    eq[c]);
            }
            body += ");";
        } else {
            const u32 bits = rgb10 ? 10 : low || b.kind == 6 ? 8 : 16;
            const u32 m = rgb10 ? 1023 : low ? 255 : b.kind == 6 ? 127 : b.kind == 7 ? 32767 : 65535;
            const char* ty = floats ? "float" : snorm ? "int" : "uint";
            std::string dst;
            if (rgb10) {
                dst = std::format("rint(_dst{} * float4(float3(1023.0f), 3.0f)) * float4(float3(1.0f), 341.0f)", rt);
            } else if (low) {
                /* The destination's bits repeated to 8. */
                dst = std::format("float4(_dk.xyz * float3(8.0f, {0}.0f, 8.0f) + floor(_dk.xyz * float3(0.25f, {1},"
                                  " 0.25f)), {2})",
                                  b.kind == 4 ? 4 : 8, b.kind == 4 ? "0.0625f" : "0.25f",
                                  b.kind == 5 ? "_dk.w * 255.0f" : "255.0f");
            } else if (snorm) {
                dst = std::format("int4(rint(clamp(_dst{}, -1.0f, 1.0f) * {}.0f))", rt, m);
            } else {
                dst = std::format("uint4(rint(saturate(_dst{}) * 65535.0f))", rt);
            }
            const auto in = [&](const std::string& x) {
                return std::format("{}4({}({}, {}u))", ty,
                                   snorm      ? "swvm_snorm_steps"
                                   : bits > 10 ? "swvm_steps16"
                                               : "swvm_steps",
                                   x, bits);
            };
            body = low ? std::format("const float4 _dk = rint(_dst{} * float4(31.0f, {}.0f, 31.0f, 1.0f));", rt,
                                     b.kind == 4 ? 63 : 31)
                       : std::string{};
            body += std::format("const {0} _m = {1}; const float4 _ks = {2}; const {0}4 _S = {3}, _D = {4}, _K = {5};"
                                " const {0}4 _fs = {0}4({6}, {7}), _fd = {0}4({8}, {9}); {0}4 _r;",
                                ty, std::to_string(m) + (floats ? ".0f" : snorm ? "" : "u"),
                                runtime_info.shader_blend_constant, in(std::format("stage_out.frag_color{}", rt)), dst,
                                in("_ks"), factor(b.rgb_src, false), factor(b.alpha_src, true),
                                factor(b.rgb_dst, false), factor(b.alpha_dst, true));
            for (u32 c = 0; c < 4; ++c) {
                body += std::format(" _r[{0}] = swvm_blend_{2}(_S[{0}], _fs[{0}], _D[{0}], _fd[{0}], {1}u, _m);", c,
                                    eq[c], floats ? "steps" : snorm ? "snorm" : "unorm");
            }
            if (rgb10) {
                body += std::format(" stage_out.frag_color{} = float4(_r.rgb * (1.0f / 1023.0f),"
                                    " swvm_alpha2_of10(_r.a));",
                                    rt);
            } else if (low) {
                /* The result's high bits. */
                body += std::format(" stage_out.frag_color{0} = float4(floor(_r.rgb * float3(0.125f, {1}, 0.125f)) *"
                                    " float3(1.0f / 31.0f, 1.0f / {2}.0f, 1.0f / 31.0f), {3});",
                                    rt, b.kind == 4 ? "0.25f" : "0.125f", b.kind == 4 ? 63 : 31,
                                    b.kind == 5 ? "_r.w >= 128.0f ? 1.0f : 0.0f" : "1.0f");
            } else {
                body += std::format(" stage_out.frag_color{} = float4(_r) / {}.0f;", rt, m);
            }
        }
        out += "{ " + body + " } ";
    }
    return out;
}

const std::string& FragmentHelpers() {
    return UnormHelpers();
}

/*
 * (swvm) The logic op, of each color output whose target it applies to (logic_op_bits): on the bits stored, of the
 * output and what the target holds (_dst), as GL's: unorm values as their integers, integers' low bits (signed ones
 * sign extended back).
 */
std::string EmitContext::BuildLogicOp() const {
    return MSL::BuildLogicOp(runtime_info, TargetOutputs());
}

std::string BuildLogicOp(const RuntimeInfo& runtime_info, const std::array<bool, 8>& frag_colors) {
    static constexpr std::array<const char*, 16> kOps{
        "uint4(0u)", "_ls & _ld",    "_ls & ~_ld", "_ls",         "~_ls & _ld", "_ld",         "_ls ^ _ld", "_ls | _ld",
        "~(_ls | _ld)", "~(_ls ^ _ld)", "~_ld",     "_ls | ~_ld", "~_ls",       "~_ls | _ld", "~(_ls & _ld)", "uint4(~0u)"};
    const char* op = kOps[*runtime_info.logic_op & 15];
    std::string out;
    for (u32 rt = 0; rt < 8; ++rt) {
        const u32 bits = runtime_info.logic_op_bits[rt];
        if (!frag_colors[rt] || !bits) {
            continue;
        }
        std::array<u32, 4> w;
        std::string mask, max, shift;
        for (u32 c = 0; c < 4; ++c) {
            w[c] = (bits >> (8 * c)) & 0xff;
            const u32 m = w[c] == 0 ? 1u : w[c] >= 32 ? 0xffffffffu : (1u << w[c]) - 1;
            mask += std::format("{}{}u", c ? ", " : "", m);
            max += std::format("{}{}.0f", c ? ", " : "", m);
            shift += std::format("{}{}u", c ? ", " : "", w[c] == 0 || w[c] >= 32 ? 0 : 32 - w[c]);
        }
        const AttributeType type = runtime_info.color_output_types[rt];
        const std::string o = std::format("stage_out.frag_color{}", rt);
        if (type == AttributeType::Float) {
            out += std::format("{{ const float4 _lm = float4({}); uint4 _ls = uint4(rint(saturate({}) * _lm));"
                               " uint4 _ld = uint4(rint(saturate(_dst{}) * _lm)); {} = float4(({}) & uint4({})) / _lm; }} ",
                               max, o, rt, o, op, mask);
        } else {
            const char* t = type == AttributeType::SignedInt ? "int4" : "uint4";
            out += std::format("{{ uint4 _ls = as_type<uint4>({}); uint4 _ld = as_type<uint4>(_dst{});"
                               " uint4 _lr = ({}) & uint4({});", o, rt, op, mask);
            if (type == AttributeType::SignedInt) {
                out += std::format(" const uint4 _lsh = uint4({}); _lr = as_type<uint4>(as_type<int4>(_lr << _lsh) >> int4(_lsh));",
                                   shift);
            }
            out += std::format(" {} = as_type<{}>(_lr); }} ", o, t);
        }
    }
    return out;
}

/*
 * (swvm) A vertex of a layer other than the one drawn (the renderer draws each by itself when the program selects
 * them), outside of clip space: what of its primitive the provoking vertex's layer puts on another layer is not drawn.
 */
std::string EmitContext::BuildLayerCull(std::string_view out, std::string_view layer) const {
    return std::format("if (msl_state.layer_cull != 0u && {} != msl_state.draw_layer) {{ {}.gl_Position = "
                       "float4(0.0f, 0.0f, 0.0f, -1.0f); }}",
                       layer, out);
}

/*
 * (swvm) A draw whose predicate does not hold (the renderer's conditional rendering, msl_state.predicate): each vertex
 * outside of clip space, so nothing of it is drawn.
 */
std::string EmitContext::BuildPredicateCull(std::string_view out) const {
    return std::format("if (msl_state.predicate != 0ul && !swvm_predicate(msl_state.predicate)) {{ {}.gl_Position = "
                       "float4(0.0f, 0.0f, 0.0f, -1.0f); }}",
                       out);
}

std::string EmitContext::TessInputSlot(std::string_view vertex) const {
    return std::format("tess_slot(tess_params, tess_verts, tess_instance, tess_patch_id, {})",
                       vertex.empty() ? std::string("0u") : std::format("uint({})", vertex));
}

std::string EmitContext::BuildTessFactors() const {
    /*
     * The levels as the hardware's (IR::Patch TessellationLodLeft..InteriorV: GL's outer 0-3 and inner 0-1), Metal's
     * edge and inside factors in the same order (of triangles, edges 0-2 and inside 0).
     */
    std::string f = std::format(
        "\nkernel void {}(device const float* tess_patch [[buffer({})]], device half* tess_factors_out [[buffer({})]],"
        " constant TessParams& tess_params [[buffer({})]], uint id [[thread_position_in_grid]]) {{\n"
        "  if (id >= tess_params.patch_count * tess_params.instance_count) return;\n"
        "  device const float* l = tess_patch + id * {}u;\n",
        kTessFactorsFunction, kTessPatchBufferIndex, kTessOutputBufferIndex, kTessParamsBufferIndex, kTessPatchWords);
    if (tess_quads) {
        f += "  device half* f = tess_factors_out + id * 6u;\n"
             "  f[0] = half(l[0]); f[1] = half(l[1]); f[2] = half(l[2]); f[3] = half(l[3]); f[4] = half(l[4]);"
             " f[5] = half(l[5]);\n";
    } else {
        f += "  device half* f = tess_factors_out + id * 4u;\n"
             "  f[0] = half(l[0]); f[1] = half(l[1]); f[2] = half(l[2]); f[3] = half(l[4]);\n";
    }
    return f + "}\n";
}

std::string EmitContext::BuildGsPassthrough(const CaptureLayout& l) const {
    /*
     * (swvm) A vertex function over the kernel's output vertices, drawn by index (restarts cut the strips): as the
     * vertex program's return would, the register's point size unless the program's is enabled, the clip distances
     * of planes not enabled clip nothing, and the position to Metal's clip space. An index of all ones (Metal runs
     * the vertex function for those of point lists) a point outside of clip space.
     */
    std::string out = "\nstruct GsPassOut {\n  float4 gl_Position [[position]];\n  float gl_PointSize [[point_size]];\n";
    const bool clip = info.stores.ClipDistances();
    if (clip) {
        out += "  float gl_ClipDistance [[clip_distance]] [8];\n";
    }
    for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
        if (info.stores.Generic(i)) {
            out += std::format("  float4 out_attr{} [[user(locn{})]];\n", i, i);
        }
    }
    if (l.Offset(IR::Attribute::PrimitiveId) >= 0) {
        out += "  uint gs_primitive_id [[user(swvm_primid)]];\n";
    }
    if (l.Offset(IR::Attribute::ViewportIndex) >= 0) {
        out += "  uint gl_ViewportIndex [[viewport_array_index]];\n";
    }
    out += "};\n\n";
    out += std::format("vertex GsPassOut {}(device const float* gs_v [[buffer({})]],\n"
                       "  constant MslDrawState& msl_state [[buffer({})]], uint vid [[vertex_id]]) {{\n"
                       "GsPassOut o{{}};\n"
                       "if (vid == 0xffffffffu) {{ o.gl_Position = float4(0.0f, 0.0f, 0.0f, -1.0f); "
                       "o.gl_PointSize = 1.0f; return o; }}\n"
                       "device const float* v = gs_v + vid * {}u;\n",
                       kGsPassthroughFunction, kGsPassthroughBufferIndex, kStateBufferIndex, l.words);
    const int pos = l.Offset(IR::Attribute::PositionX);
    out += std::format("o.gl_Position = float4(v[{}], v[{}], v[{}], v[{}]);\n", pos, pos + 1, pos + 2, pos + 3);
    if (const int ps = l.Offset(IR::Attribute::PointSize); ps >= 0) {
        out += std::format("o.gl_PointSize = msl_state.program_point_size != 0u ? v[{}] : msl_state.point_size;\n",
                           ps);
    } else {
        out += "o.gl_PointSize = msl_state.point_size;\n";
    }
    for (u32 c = 0; c < 8 && clip; ++c) {
        out += std::format("o.gl_ClipDistance[{}] = ((msl_state.clip_enable >> {}u) & 1u) != 0u ? v[{}] : 1.0f;\n", c,
                           c, l.Offset(IR::Attribute::ClipDistance0 + c));
    }
    for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
        if (info.stores.Generic(i)) {
            const int g = l.Offset(IR::Attribute::Generic0X + i * 4);
            out += std::format("o.out_attr{} = float4(v[{}], v[{}], v[{}], v[{}]);\n", i, g, g + 1, g + 2, g + 3);
        }
    }
    if (const int id = l.Offset(IR::Attribute::PrimitiveId); id >= 0) {
        out += std::format("o.gs_primitive_id = as_type<uint>(v[{}]);\n", id);
    }
    if (const int vi = l.Offset(IR::Attribute::ViewportIndex); vi >= 0) {
        out += std::format("o.gl_ViewportIndex = as_type<uint>(v[{}]);\n", vi);
    }
    if (const int layer = l.Offset(IR::Attribute::Layer); layer >= 0) {
        out += BuildLayerCull("o", std::format("as_type<uint>(v[{}])", layer)) + "\n";
    }
    if (runtime_info.viewport_swizzle) {
        out += "o.gl_Position = swvm_swizzle(o.gl_Position, msl_state.swizzle);\n";
    }
    if (runtime_info.point_nudge) {
        out += "o.gl_Position.x += msl_state.point_nudge * o.gl_Position.w;\n";
    } else if (runtime_info.line_nudge) {
        out += "o.gl_Position.x -= msl_state.point_nudge * o.gl_Position.w;\n"
               "o.gl_Position.y += msl_state.line_nudge_y * o.gl_Position.w;\n";
    }
    out += "o.gl_Position.y *= msl_state.clip_y_scale;\n"
           "o.gl_Position.z = o.gl_Position.z * msl_state.z_scale + o.gl_Position.w * msl_state.z_bias;\n"
           "if (msl_state.depth16 != 0u) o.gl_Position.z = swvm_depth16_clip(o.gl_Position.z, o.gl_Position.w,"
           " msl_state.z_near, msl_state.z_range);\n"
           "return o;\n}\n";
    return out;
}

} // namespace Shader::Backend::MSL
