// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <bit>
#include <format>
#include <optional>
#include <string>
#include <string_view>

#include "shader_recompiler/backend/msl/emit_msl_instructions.h"
#include "shader_recompiler/backend/msl/msl_emit_context.h"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Backend::MSL {
namespace {

/* (swvm) @slot, if given: the texture's binding slot, as an expression. */
std::pair<std::string, std::string> TexAndSamp(EmitContext& ctx, const IR::TextureInstInfo& flags,
                                               const IR::Value& index, std::string* slot = nullptr) {
    const auto& list = flags.type == TextureType::Buffer ? ctx.texture_buffers : ctx.textures;
    if (flags.descriptor_index < list.size()) {
        const auto& def = list[flags.descriptor_index];
        const bool table = ctx.sampler_table && flags.type != TextureType::Buffer;
        if (def.count > 1) {
            const auto dyn = ctx.var_alloc.Consume(index);
            if (slot) {
                *slot = std::format("{}u+uint({})", def.binding, dyn);
            }
            return {std::format("tex{}[{}]", def.binding, dyn),
                    table ? std::format("swvm_samplers.s[{}u+uint({})]", def.binding, dyn)
                          : std::format("samp{}[{}]", def.binding, dyn)};
        }
        if (slot) {
            *slot = std::format("{}u", def.binding);
        }
        return {std::format("tex{}", def.binding),
                table ? std::format("swvm_samplers.s[{}]", def.binding) : std::format("samp{}", def.binding)};
    }
    if (slot) {
        *slot = "0u";
    }
    return {"tex0", "samp0"};
}

/* (swvm) The definition of a texture whose border the shader adds (custom_border), null if not. */
const TextureImageDefinition* Coverage(EmitContext& ctx, const IR::TextureInstInfo& flags) {
    if (flags.type == TextureType::Buffer || flags.descriptor_index >= ctx.textures.size()) {
        return nullptr;
    }
    const auto& def = ctx.textures[flags.descriptor_index];
    return def.coverage >= 0 ? &def : nullptr;
}

/* (swvm) Of a texture of an array of them (TexAndSamp's "tex<n>[index]"): "[index]"; else nothing. */
std::string_view ElementIndex(const TextureImageDefinition* def, std::string_view tex) {
    const auto at = tex.find('[');
    return def && def->count > 1 && at != std::string_view::npos ? tex.substr(at) : std::string_view{};
}

/* (swvm) The definition of the texture an instruction takes. */
const TextureImageDefinition& Definition(EmitContext& ctx, const IR::TextureInstInfo& flags) {
    static const TextureImageDefinition none{};
    const auto& list = flags.type == TextureType::Buffer ? ctx.texture_buffers : ctx.textures;
    return flags.descriptor_index < list.size() ? list[flags.descriptor_index] : none;
}

/*
 * (swvm) A read of a texture (@read: Metal's, a vector of its components, or one if @scalar) as registers hold it: a
 * float, or an integer's bits (TextureComponent).
 */
std::string Bits(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view read, bool scalar = false) {
    const auto& def = Definition(ctx, flags);
    if (def.Mixed()) {
        return std::format("swvm_bits({})", read);
    }
    if (ComponentOf(def.components, 0) != TextureComponent::Float) {
        return std::format("as_type<float{}>({})", scalar ? "" : "4", read);
    }
    return scalar ? std::string(read) : std::format("float4({})", read);
}

/*
 * (swvm) What @value gives, an expression of texture @tex (TexAndSamp's): of an array of textures of different components
 * (TextureImageDefinition::Mixed), which are no array to Metal, or read differently (element_reads), the expression of
 * each, chosen by the index. (@value is asked once for each: it consumes no variables.)
 */
template <typename Value>
std::string ByElement(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view tex, Value&& value) {
    const bool mixed = Definition(ctx, flags).Mixed();
    const auto open = tex.find('[');
    auto* const def = flags.type != TextureType::Buffer && flags.descriptor_index < ctx.textures.size()
                          ? &ctx.textures[flags.descriptor_index]
                          : nullptr;
    const bool reads = def && !def->element_reads.empty();
    if ((!mixed && !reads) || open == std::string_view::npos) {
        return value();
    }
    const auto index = tex.substr(open + 1, tex.size() - open - 2);
    const u32 count = Definition(ctx, flags).count, binding = Definition(ctx, flags).binding;
    std::string chosen, same;
    bool differ = mixed;
    for (u32 k = 0; k < count; ++k) {
        std::string one;
        if (reads) {
            const std::array<u32, 2> all{def->srgb_mask, def->levels};
            def->srgb_mask = def->element_reads[k][0];
            def->levels = def->element_reads[k][1];
            one = value();
            def->srgb_mask = all[0];
            def->levels = all[1];
            differ = differ || (k != 0 && one != same);
            same = one;
        } else {
            one = k == 0 ? (same = value()) : same;
        }
        const auto name = std::format("tex{}", binding + k);
        for (size_t at = 0; mixed && (at = one.find(tex, at)) != std::string::npos; at += name.size()) {
            one.replace(at, tex.size(), name);
        }
        chosen += k + 1 < count ? std::format("uint({})=={}u?({}):", index, k, one) : std::format("({})", one);
    }
    return differ ? std::format("({})", chosen) : same;
}

/*
 * (swvm) The reference a depth comparison is made with: of unorm depth, converted (swvm_dref24, swvm_dref16); of
 * float depth, denormals flushed to zero (measured, compare_probe: 2^-149 less-equal 0 holds).
 */
std::string Dref(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view dref) {
    if (flags.type == TextureType::Buffer || flags.descriptor_index >= ctx.textures.size()) {
        return std::string(dref);
    }
    const auto& c = ctx.textures[flags.descriptor_index].depth_compare;
    switch (c.bits) {
    case 24: return std::format("swvm_dref24({},{}u)", dref, c.func);
    case 16: return std::format("swvm_dref16({})", dref);
    default: return ctx.textures[flags.descriptor_index].is_depth ? std::format("swvm_dref_ftz({})", dref)
                                                                  : std::string(dref);
    }
}

/* (swvm) The texture's read mask (TextureDescriptor::srgb_mask), 0 if none. */
u32 ReadMask(EmitContext& ctx, const IR::TextureInstInfo& flags) {
    return flags.type == TextureType::Buffer || flags.descriptor_index >= ctx.textures.size()
               ? 0
               : ctx.textures[flags.descriptor_index].srgb_mask;
}

/*
 * (swvm) Of a texture the host decodes as sRGB: @value (a float4) as the console decodes it (swvm_srgb_read). Of D24
 * depth: a fetch's, or a @sample's that is a texel (mask 0x30), quantized as the console reads (swvm_q24). Of
 * integers: the components the swizzle makes float 1 (ONE_FLOAT; mask 0xf000) its bits, where Metal gives 1.
 */
std::string SrgbRead(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string value, bool sample) {
    if (flags.type == TextureType::Buffer || flags.descriptor_index >= ctx.textures.size()) {
        return value;
    }
    const u32 mask = ctx.textures[flags.descriptor_index].srgb_mask;
    if (mask & 0x80) {
        const u32 ones = (mask >> 12) & 15;
        return ones ? std::format("select({},float4(1.0f),bool4({},{},{},{}))", value, ones & 1 ? "true" : "false",
                                  ones & 2 ? "true" : "false", ones & 4 ? "true" : "false",
                                  ones & 8 ? "true" : "false")
                    : value;
    }
    if (mask & 0x10) {
        return !sample || (mask & 0x20) ? std::format("swvm_q24({})", value) : value;
    }
    return (mask & 15) ? std::format("swvm_srgb_read({},{}u)", value, mask & 15) : value;
}

/*
 * (swvm) Of a gather of component @c of a texture: @read (Metal's, each texel's c; one texel's if @scalar) as registers
 * hold it (Bits), of such a texture as the console decodes it.
 */
std::string SrgbGather(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view read, bool scalar) {
    const auto value = Bits(ctx, flags, read, scalar);
    if (flags.type == TextureType::Buffer || flags.descriptor_index >= ctx.textures.size()) {
        return value;
    }
    const u32 mask = ctx.textures[flags.descriptor_index].srgb_mask;
    if (mask & 0x80) {
        return !((mask >> (12 + (flags.gather_component & 3))) & 1) ? value : scalar ? "1.0f" : "float4(1.0f)";
    }
    if (mask & 0x10) {
        return scalar ? std::format("swvm_q24_1({})", value) : std::format("swvm_q24({})", value);
    }
    if (!(mask >> (flags.gather_component & 3) & 1)) {
        return value;
    }
    return scalar ? std::format("swvm_srgb_read1({})", value) : std::format("swvm_srgb_read({},15u)", value);
}

/* (swvm) Of a texture whose border is texels (read mask 0x40: TIC BORDER_SIZE not 7). */
bool HasTexelBorder(EmitContext& ctx, const IR::TextureInstInfo& flags) {
    return flags.type != TextureType::Buffer && flags.descriptor_index < ctx.textures.size() &&
           (ctx.textures[flags.descriptor_index].srgb_mask & 0x40) != 0;
}

/* (swvm) The size of a rectangle texture (coordinates in texels), without the border's ring. */
std::string RectSize(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view tex) {
    return std::format("float2({}.get_width(0){},{}.get_height(0){})", tex, HasTexelBorder(ctx, flags) ? "-2" : "", tex,
                       HasTexelBorder(ctx, flags) ? "-2" : "");
}

/* (swvm) The coordinates normalized, as the host's samplers take them (Ryujinx's too): those of a rectangle texture. */
std::string Normalized(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view tex,
                       std::string_view coords) {
    return flags.type == TextureType::Color2DRect ? std::format("(({})/{})", coords, RectSize(ctx, flags, tex))
                                                  : std::string(coords);
}

/*
 * (swvm) The coordinates normalized, and of such a texture, onto its stored image: it is kept with a ring of border
 * texels, (w + 2) x (h + 2) (Tic::width, height), logical texel i the stored i + 1, coordinates clamped to it
 * (gputest compare_probe border_size*); else @coords. 1D and 2D (arrays too), as measured.
 */
std::string TexelBorderCoords(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view tex,
                              std::string_view given) {
    const auto coords = Normalized(ctx, flags, tex, given);
    if (!HasTexelBorder(ctx, flags)) {
        return coords;
    }
    const auto size2 = std::format("float2({}.get_width(0),{}.get_height(0))", tex, tex);
    switch (flags.type) {
    case TextureType::Color1D:
        return std::format("swvm_tb({},float({}.get_width(0)))", coords, tex);
    case TextureType::ColorArray1D:
        return std::format("float2(swvm_tb(({}).x,float({}.get_width(0))),({}).y)", coords, tex, coords);
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        return std::format("swvm_tb({},{})", coords, size2);
    case TextureType::ColorArray2D:
        return std::format("float3(swvm_tb(({}).xy,{}),({}).z)", coords, size2, coords);
    default:
        return coords;
    }
}

/* (swvm) A float as its exact bits. */
std::string ExactFloat(f32 value) {
    return std::format("as_type<float>({}u)", std::bit_cast<u32>(value));
}

/* (swvm) Of a texture whose border the shader adds: its colour (a float4, exact). */
std::string BorderColor(const TextureImageDefinition* def, std::string_view tex) {
    const auto& c = def->border;
    return def->count > 1 ? std::format("swvm_border{}{}", def->coverage, ElementIndex(def, tex))
                          : std::format("float4({},{},{},{})", ExactFloat(c[0]), ExactFloat(c[1]), ExactFloat(c[2]),
                                        ExactFloat(c[3]));
}

/*
 * (swvm) Of a texture whose border the shader adds: the border colour, added as much of it as the sample took
 * (kCoverageTextureBase), @call the sampling call after the texture's name; else nothing.
 */
std::string BorderTerm(const TextureImageDefinition* def, std::string_view tex, std::string_view call) {
    if (!def) {
        return {};
    }
    return std::format("+swvm_border_add({}{}{},{})", def->cov, ElementIndex(def, tex), call, BorderColor(def, tex));
}

std::string CoordsOnly(TextureType type, std::string_view coords);

/*
 * (swvm) A colour sample (@call: ".sample(...)" after @tex's name; @args its coordinates, @off its offset argument)
 * as the console reads it: SrgbRead's, the border the shader adds (BorderTerm). Of integer textures (read mask
 * 0x80): the border's bits where the sample took the border (its coverage under a half); with 0x200 (a linear
 * sampler, one level), of 1D and 2D textures and arrays, filtered bilinearly as the console filters integers
 * (swvm_ifilt); with 0x10000, of any but buffers, at level @lod of the coordinates @coords (swvm_ifilt_lod).
 */
std::string SampleValue(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view tex,
                        std::string_view samp, std::string_view args, std::string_view off, std::string_view call,
                        std::string_view coords, std::string_view lod) {
    const auto* cov = Coverage(ctx, flags);
    const u32 mask = ReadMask(ctx, flags);
    if (!(mask & 0x80)) {
        return SrgbRead(ctx, flags, Bits(ctx, flags, std::format("{}{}", tex, call)), true) +
               BorderTerm(cov, tex, call);
    }
    const auto border = cov ? BorderColor(cov, tex) : std::string("float4(0.0f)");
    const bool plane = flags.type == TextureType::Color1D || flags.type == TextureType::ColorArray1D ||
                       flags.type == TextureType::Color2D || flags.type == TextureType::Color2DRect ||
                       flags.type == TextureType::ColorArray2D;
    if ((mask & 0x200) && plane) {
        const u32 fl = (cov ? 1u : 0u) | (mask & 0x100 ? 2u : 0u) | (mask & 0x400 ? 4u : 0u);
        const auto ktex = cov ? std::format("{}{}", cov->cov, ElementIndex(cov, tex)) : std::string(tex);
        return SrgbRead(ctx, flags,
                        std::format("swvm_ifilt({},{},{},{}{},{},{}u)", tex, ktex, samp, args,
                                    off.empty() ? ", int2(0)" : off, border, fl),
                        true);
    }
    if (mask & 0x10000) {
        const u32 levels = ctx.textures[flags.descriptor_index].levels;
        const u32 fl = (cov ? 1u : 0u) | (mask & 0x100 ? 2u : 0u) | (mask & 0x400 ? 4u : 0u);
        const auto ktex = cov ? std::format("{}{}", cov->cov, ElementIndex(cov, tex)) : std::string(tex);
        const bool solid = flags.type == TextureType::Color3D || flags.type == TextureType::ColorCube ||
                           flags.type == TextureType::ColorArrayCube;
        const auto layer = flags.type == TextureType::ColorArray1D ? std::format("uint(round(({}).y))", coords)
                           : flags.type == TextureType::ColorArray2D ? std::format("uint(round(({}).z))", coords)
                           : flags.type == TextureType::ColorArrayCube ? std::format("uint(round(({}).w))", coords)
                                                                       : std::string("0u");
        const auto place = CoordsOnly(flags.type, coords);
        const std::string_view moved = off.empty() ? off : off.substr(2);
        return SrgbRead(ctx, flags,
                        std::format("swvm_ifilt_lod({},{},{},{},{},{},{},{}u,{}u,float2({},{})/256.0f,{})", tex, ktex, samp,
                                    solid ? place : std::format("float3({},0.0f)", place), layer,
                                    off.empty() ? "int3(0)" : solid ? std::string(moved) : std::format("int3({},0)", moved),
                                    border, fl, mask >> 17, levels & 0xfff, levels >> 12, lod),
                        true);
    }
    const auto value = SrgbRead(ctx, flags, Bits(ctx, flags, std::format("{}{}", tex, call)), true);
    return cov ? std::format("(({}{}{}.x<0.5f)?{}:{})", cov->cov, ElementIndex(cov, tex), call, border, value)
               : value;
}

/*
 * (swvm) Of a depth-comparing texture whose border the shader adds: the comparison of @dref with the border's depth
 * in place of that with Metal's (0, transparent black's), as much as the sample took of it (kCoverageTextureBase),
 * @call the sampling call after the coverage texture's name (@part its component(s)), or with @pcf (swvm_pcf's
 * arguments after the texels) its gather, weighted as swvm_pcf weights; else nothing.
 */
std::string DepthBorderTerm(const TextureImageDefinition* def, std::string_view tex, std::string_view call,
                            std::string_view part, std::string_view dref, std::string_view pcf) {
    if (!def) {
        return {};
    }
    const auto idx = ElementIndex(def, tex);
    const auto cov = pcf.empty() ? std::format("{}{}{}{}", def->cov, idx, call, part)
                                 : std::format("swvm_pcf({}{}{},{})", def->cov, idx, call, pcf);
    if (def->count > 1) {
        /* Each texture's own (swvm_cmp, by its compare function). */
        return std::format("+(1.0f-{})*(swvm_cmp({},swvm_border{}{}.x,swvm_cmpf{}{})-swvm_cmp({},0.0f,"
                           "swvm_cmpf{}{}))",
                           cov, dref, def->coverage, idx, def->coverage, idx, dref, def->coverage, idx);
    }
    /* NV's order: never, less, equal, less-equal, greater, not-equal, greater-equal, always (ref OP texel). */
    static constexpr const char* kOps[8] = {"", "<", "==", "<=", ">", "!=", ">=", ""};
    const u32 func = def->compare_func & 7;
    if (func == 0 || func == 7) {
        return {};
    }
    return std::format("+(1.0f-{})*(float(({}){}{})-float(({}){}0.0f))", cov, dref, kOps[func],
                       ExactFloat(def->border[0]), dref, kOps[func]);
}

/*
 * (swvm) Of D24 compared equal or not equal, by the shader with quantized texels (filtered or DepthCompare::texels):
 * whether not equal; else nothing.
 */
std::optional<bool> Equality24(EmitContext& ctx, const IR::TextureInstInfo& flags) {
    if (flags.type == TextureType::Buffer || flags.descriptor_index >= ctx.textures.size()) {
        return std::nullopt;
    }
    const auto& c = ctx.textures[flags.descriptor_index].depth_compare;
    if (c.bits != 24 || (c.func != 2 && c.func != 5) || !(c.pcf || c.texels)) {
        return std::nullopt;
    }
    return c.func == 5;
}

/*
 * (swvm) A depth comparison filtered as the console filters it (DepthCompare::pcf; of 2D textures and arrays of
 * them): a gather of the comparisons (of D24 equalities, of the texels, compared quantized), weighted (swvm_pcf),
 * with the border's comparison as DepthBorderTerm's; else nothing.
 */
std::string PcfCompare(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view tex,
                       std::string_view samp, std::string_view coords, std::string_view dref, std::string_view off) {
    if ((flags.type != TextureType::Color2D && flags.type != TextureType::Color2DRect &&
         flags.type != TextureType::ColorArray2D) ||
        flags.descriptor_index >= ctx.textures.size() || !ctx.textures[flags.descriptor_index].depth_compare.pcf) {
        return {};
    }
    const auto c = CoordsOnly(flags.type, coords);
    const auto size = std::format("float2({}.get_width(0),{}.get_height(0))", tex, tex);
    auto at = std::format("swvm_pcf_at({},{})", c, size);
    if (flags.type == TextureType::ColorArray2D) {
        at += std::format(", uint(round(({}).z))", coords);
    }
    const auto weights = std::format("{},{}", c, size);
    const auto eq = Equality24(ctx, flags);
    const auto compares = eq ? std::format("swvm_eq24({}.gather({}, {}{}),{},{})", tex, samp, at, off,
                                           Dref(ctx, flags, dref), *eq)
                             : std::format("{}.gather_compare({}, {}, {}{})", tex, samp, at, Dref(ctx, flags, dref),
                                           off);
    return std::format("swvm_pcf({},{}){}", compares, weights,
                       DepthBorderTerm(Coverage(ctx, flags), tex, std::format(".gather({}, {}{})", samp, at, off), "",
                                       dref, weights));
}

/*
 * (swvm) The sampler's LOD bias (TSC), which Metal's samplers have not: the renderer passes each fragment texture's
 * (msl_state.lod_bias, by slot); none elsewhere.
 */
std::string SamplerBias(EmitContext& ctx, std::string_view slot) {
    if (ctx.stage != Stage::Fragment) {
        return {};
    }
    return std::format("msl_state.lod_bias[min({}, 31u)]", slot);
}

std::string ImgName(EmitContext& ctx, const IR::TextureInstInfo& flags, const IR::Value& index) {
    const auto& list = flags.type == TextureType::Buffer ? ctx.image_buffers : ctx.images;
    if (flags.descriptor_index < list.size()) {
        const auto& def = list[flags.descriptor_index];
        if (def.count > 1) {
            return std::format("img{}[{}]", def.binding, ctx.var_alloc.Consume(index));
        }
        return std::format("img{}", def.binding);
    }
    return "img0";
}

/*
 * (swvm) An image access: the image, its coordinates as Metal takes them (1D as 2D of height 1, as declared)
 * and whether they are inside it (Maxwell skips accesses outside, where Metal's are undefined); the component
 * type it is declared with, and whether it is both read and written (each write then fenced, so that the thread's
 * later reads see it).
 */
struct ImageAccess {
    std::string img, args, in_bounds;
    std::string_view component;
    bool fence;
};

ImageAccess Access(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view given) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    ImageAccess a{ImgName(ctx, flags, index), {}, {}, "uint", false};
    if (flags.type == TextureType::Buffer) {
        if (flags.descriptor_index < ctx.info.image_buffer_descriptors.size()) {
            const auto& d = ctx.info.image_buffer_descriptors[flags.descriptor_index];
            a.component = MslImageComponent(d.format, d.is_integer, d.is_signed);
            a.fence = d.is_written && d.is_read;
        }
    } else if (flags.descriptor_index < ctx.info.image_descriptors.size()) {
        const auto& d = ctx.info.image_descriptors[flags.descriptor_index];
        a.component = MslImageComponent(d.format, d.is_integer, d.is_signed);
        a.fence = d.is_written && d.is_read;
    }
    const std::string& t = a.img;
    /* (swvm) Those of the edge for coordinates out of the image, if the access is to clamp them. */
    std::string c{given};
    if (flags.clamps_to_edge != 0) {
        switch (flags.type) {
        case TextureType::Buffer:
        case TextureType::Color1D:
            c = std::format("clamp(int({}),0,int({}.get_width())-1)", given, t);
            break;
        case TextureType::ColorArray1D:
            c = std::format("clamp(int2({}),int2(0),int2({}.get_width(),{}.get_array_size())-1)", given, t, t);
            break;
        case TextureType::ColorArray2D:
            c = std::format("clamp(int3({}),int3(0),int3({}.get_width(),{}.get_height(),{}.get_array_size())-1)", given,
                            t, t, t);
            break;
        case TextureType::Color3D:
            c = std::format("clamp(int3({}),int3(0),int3({}.get_width(),{}.get_height(),{}.get_depth())-1)", given, t,
                            t, t);
            break;
        default:
            c = std::format("clamp(int2({}),int2(0),int2({}.get_width(),{}.get_height())-1)", given, t, t);
            break;
        }
    }
    switch (flags.type) {
    case TextureType::Buffer:
        a.args = std::format("uint({})", c);
        a.in_bounds = std::format("uint({})<{}.get_width()", c, t);
        break;
    case TextureType::Color1D:
        a.args = std::format("uint2(uint({}),0u)", c);
        a.in_bounds = std::format("uint({})<{}.get_width()", c, t);
        break;
    case TextureType::ColorArray1D:
        a.args = std::format("uint2(uint(({}).x),0u),uint(({}).y)", c, c);
        a.in_bounds =
            std::format("uint(({}).x)<{}.get_width()&&uint(({}).y)<{}.get_array_size()", c, t, c, t);
        break;
    case TextureType::ColorArray2D:
        a.args = std::format("uint2(({}).xy),uint(({}).z)", c, c);
        a.in_bounds = std::format("all(uint2(({}).xy)<uint2({}.get_width(),{}.get_height()))&&"
                                  "uint(({}).z)<{}.get_array_size()",
                                  c, t, t, c, t);
        break;
    case TextureType::Color3D:
        a.args = std::format("uint3({})", c);
        a.in_bounds =
            std::format("all(uint3({})<uint3({}.get_width(),{}.get_height(),{}.get_depth()))", c, t, t, t);
        break;
    default:
        a.args = std::format("uint2({})", c);
        a.in_bounds = std::format("all(uint2({})<uint2({}.get_width(),{}.get_height()))", c, t, t);
        break;
    }
    return a;
}

/*
 * (swvm) An image atomic on 32-bit integers (the image declared of uint: R32_UINT): Metal's own @op, or else
 * (@update given: the new value of old value o_.x and operand v_) a compare-and-swap loop. The old value results.
 */
void ImageAtomic(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                 std::string_view value, std::string_view op, std::string_view update = {}) {
    const auto a = Access(ctx, inst, index, coords);
    if (update.empty()) {
        ctx.AddU32("{}=({})?{}.{}({},uint({})).x:0u;", inst, a.in_bounds, a.img, op, a.args, value);
        return;
    }
    const std::string def = ctx.var_alloc.AddDefine(inst, MslVarType::U32);
    ctx.Add("{{uint v_=uint({});uint4 o_=uint4(0u);if({}){{o_={}.atomic_load({});"
            "while(!{}.atomic_compare_exchange_weak({},&o_,uint4({}))){{}}}}{}}}",
            value, a.in_bounds, a.img, a.args, a.img, a.args, update,
            def.empty() ? std::string{} : std::format("{}=o_.x;", def));
}

/*
 * (swvm) The coordinates as Metal takes them, for a texture @tex: (uv, array slice). 1D textures are 2D ones of
 * height 1 (Metal's texture1d has no levels, LOD options or offsets).
 */
std::string SampleArgs(TextureType type, std::string_view coords) {
    switch (type) {
    case TextureType::Color1D:
        return std::format("float2({}, 0.5f)", coords);
    case TextureType::ColorArray1D:
        return std::format("float2(({}).x, 0.5f), uint(round(({}).y))", coords, coords);
    case TextureType::ColorArray2D:
        return std::format("({}).xy, uint(round(({}).z))", coords, coords);
    case TextureType::ColorArrayCube:
        return std::format("({}).xyz, uint(round(({}).w))", coords, coords);
    default:
        return std::format("{}", coords);
    }
}

/* (swvm) The coordinates alone (no array slice), as SampleArgs has them. */
std::string CoordsOnly(TextureType type, std::string_view coords) {
    switch (type) {
    case TextureType::Color1D:
        return std::format("float2({}, 0.5f)", coords);
    case TextureType::ColorArray1D:
        return std::format("float2(({}).x, 0.5f)", coords);
    case TextureType::ColorArray2D:
        return std::format("({}).xy", coords);
    case TextureType::ColorArrayCube:
        return std::format("({}).xyz", coords);
    default:
        return std::format("{}", coords);
    }
}

/* (swvm) A texel offset argument (", int2(...)"): of the coordinates' size; none for cubes (they take none). */
std::string OffsetArg(EmitContext& ctx, TextureType type, const IR::Value& offset) {
    if (offset.IsEmpty()) {
        return "";
    }
    const auto o = ctx.var_alloc.Consume(offset);
    switch (type) {
    case TextureType::Color1D:
    case TextureType::ColorArray1D:
        return std::format(", int2(int({}), 0)", o);
    case TextureType::Color2D:
    case TextureType::Color2DRect:
    case TextureType::ColorArray2D:
        return std::format(", int2({})", o);
    case TextureType::Color3D:
        return std::format(", int3({})", o);
    default:
        return "";
    }
}

/* (swvm) The bias and LOD clamp of @bias_lc (both: a pair), as the IR packs them. */
std::pair<std::string, std::string> BiasAndClamp(const IR::TextureInstInfo& flags, std::string_view bias_lc) {
    if (bias_lc.empty()) {
        return {};
    }
    if (flags.has_bias && flags.has_lod_clamp) {
        return {std::format("({}).x", bias_lc), std::format("({}).y", bias_lc)};
    }
    if (flags.has_bias) {
        return {std::string(bias_lc), {}};
    }
    if (flags.has_lod_clamp) {
        return {{}, std::string(bias_lc)};
    }
    return {};
}

/*
 * (swvm) A compute program's sample with .NDV: its gradient is across the threads of its quad (0 to 1, and 0 to 2),
 * 2^@bias as large. Empty of the others: they have none.
 */
std::string QuadGradient(EmitContext& ctx, const IR::TextureInstInfo& flags, std::string_view coords,
                         std::string_view bias) {
    if (ctx.stage != Stage::Compute || flags.ndv_is_active == 0) {
        return {};
    }
    std::string_view kind{"2d"};
    switch (flags.type) {
    case TextureType::Buffer:
        return {};
    case TextureType::Color3D:
        kind = "3d";
        break;
    case TextureType::ColorCube:
    case TextureType::ColorArrayCube:
        kind = "cube";
        break;
    default:
        break;
    }
    const auto c = CoordsOnly(flags.type, coords);
    const auto scale = bias.empty() ? std::string{} : std::format("*exp2({})", bias);
    return std::format(", gradient{}((quad_broadcast({},1)-quad_broadcast({},0)){},"
                       "(quad_broadcast({},2)-quad_broadcast({},0)){})",
                       kind, c, c, scale, c, c, scale);
}

/* (swvm) The level at which texture @tex is sampled where its coordinates change by @dx and @dy (swvm_ifilt_lod's). */
std::string GradientLevel(TextureType type, std::string_view tex, std::string_view dx, std::string_view dy) {
    switch (type) {
    case TextureType::Color3D:
        return std::format("swvm_ilevel({},{},swvm_isize({},0u))", dx, dy, tex);
    case TextureType::ColorCube:
    case TextureType::ColorArrayCube: /* (of directions a unit long: a face is 2 across) */
        return std::format("swvm_ilevel({},{},swvm_isize({},0u).xxx*0.5f)", dx, dy, tex);
    default:
        return std::format("swvm_ilevel(float3({},0.0f),float3({},0.0f),swvm_isize({},0u))", dx, dy, tex);
    }
}

std::string FetchArgs(TextureType type, std::string_view coords, std::string_view lod) {
    const bool has_lod = !lod.empty();
    switch (type) {
    case TextureType::Color1D:
        return has_lod ? std::format("uint2(uint({}), 0u), uint({})", coords, lod)
                       : std::format("uint2(uint({}), 0u)", coords);
    case TextureType::ColorArray1D:
        return has_lod ? std::format("uint2(uint(({}).x), 0u), uint(({}).y), uint({})", coords, coords, lod)
                       : std::format("uint2(uint(({}).x), 0u), uint(({}).y)", coords, coords);
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        return has_lod ? std::format("uint2({}), uint({})", coords, lod)
                       : std::format("uint2({})", coords);
    case TextureType::ColorArray2D:
        return has_lod ? std::format("uint2(({}).xy), uint(({}).z), uint({})", coords, coords, lod)
                       : std::format("uint2(({}).xy), uint(({}).z)", coords, coords);
    case TextureType::Color3D:
        return has_lod ? std::format("uint3({}), uint({})", coords, lod)
                       : std::format("uint3({})", coords);
    case TextureType::Buffer:
        return std::format("uint({})", coords);
    default:
        return std::format("uint2({})", coords);
    }
}

/*
 * (swvm) Never: the renderer keeps a multisampled target's pixels, one value each (Surface::ms_x/y), so its samples
 * are all that value and the texture is read as a 2D one.
 */
bool IsMultisample(EmitContext&, const IR::TextureInstInfo&) {
    return false;
}

} // namespace

/* (swvm) Whether all a sample took is in memory: always (nothing of sparse textures is left out). */
static void SetSparse(EmitContext& ctx, IR::Inst& inst) {
    if (IR::Inst* sp = inst.GetAssociatedPseudoOperation(IR::Opcode::GetSparseFromOp)) {
        ctx.AddU1("{}=true;", *sp);
        sp->Invalidate();
    }
}

void EmitImageSampleImplicitLod(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                                std::string_view coords, std::string_view bias_lc,
                                const IR::Value& offset) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    std::string slot;
    const auto [tex, samp] = TexAndSamp(ctx, flags, index, &slot);
    const auto mapped = TexelBorderCoords(ctx, flags, tex, coords);
    coords = mapped;
    const auto args = SampleArgs(flags.type, coords);
    const auto [bias, clamp] = BiasAndClamp(flags, bias_lc);
    std::string extra;
    const auto across = QuadGradient(ctx, flags, coords, bias);
    if (!across.empty()) {
        extra += across;
        if (!clamp.empty()) {
            extra += std::format(", min_lod_clamp({})", clamp);
        }
    } else if (ctx.stage != Stage::Fragment) {
        extra += std::format(", level({})", clamp.empty() ? "0.0f" : clamp);
    } else {
        const auto sbias = SamplerBias(ctx, slot);
        extra += std::format(", bias({}{}{})", sbias, bias.empty() ? "" : "+", bias);
        if (!clamp.empty()) {
            extra += std::format(", min_lod_clamp({})", clamp);
        }
    }
    const auto off = OffsetArg(ctx, flags.type, offset);
    extra += off;
    const auto call = std::format(".sample({}, {}{})", samp, args, extra);
    std::string level = clamp.empty() ? "0.0f" : clamp;
    if (!across.empty()) {
        const auto c = CoordsOnly(flags.type, coords);
        const auto lod = GradientLevel(flags.type, tex, std::format("(quad_broadcast({},1)-quad_broadcast({},0))", c, c),
                                       std::format("(quad_broadcast({},2)-quad_broadcast({},0))", c, c));
        level = std::format("max({}{}{},{})", lod, bias.empty() ? "" : "+", bias, level);
    } else if (ctx.stage == Stage::Fragment) {
        const auto sbias = SamplerBias(ctx, slot);
        level = std::format("max({}.calculate_unclamped_lod({}, {})+{}{}{},{})", tex, samp, CoordsOnly(flags.type, coords),
                            sbias, bias.empty() ? "" : "+", bias, level);
    }
    ctx.AddF32x4("{}={};", inst,
                 ByElement(ctx, flags, tex, [&] {
                     return SampleValue(ctx, flags, tex, samp, args, off, call, coords, level);
                 }));
    SetSparse(ctx, inst);
}

void EmitImageSampleExplicitLod(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                                std::string_view coords, std::string_view lod_lc,
                                const IR::Value& offset) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    std::string slot;
    const auto [tex, samp] = TexAndSamp(ctx, flags, index, &slot);
    const auto mapped = TexelBorderCoords(ctx, flags, tex, coords);
    coords = mapped;
    const auto args = SampleArgs(flags.type, coords);
    const auto sbias = SamplerBias(ctx, slot);
    std::string extra = std::format(", level({}{}{})", lod_lc.empty() ? "0.0f" : lod_lc, sbias.empty() ? "" : "+",
                                    sbias);
    const auto off = OffsetArg(ctx, flags.type, offset);
    extra += off;
    const auto call = std::format(".sample({}, {}{})", samp, args, extra);
    const auto level = std::format("({}{}{})", lod_lc.empty() ? "0.0f" : lod_lc, sbias.empty() ? "" : "+", sbias);
    ctx.AddF32x4("{}={};", inst,
                 ByElement(ctx, flags, tex, [&] {
                     return SampleValue(ctx, flags, tex, samp, args, off, call, coords, level);
                 }));
    SetSparse(ctx, inst);
}

void EmitImageSampleDrefImplicitLod(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                                    std::string_view coords, std::string_view dref,
                                    std::string_view bias_lc, const IR::Value& offset) {
    SetSparse(ctx, inst);
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    std::string slot;
    const auto [tex, samp] = TexAndSamp(ctx, flags, index, &slot);
    const auto mapped = TexelBorderCoords(ctx, flags, tex, coords);
    coords = mapped;
    const auto args = SampleArgs(flags.type, coords);
    const auto [bias, clamp] = BiasAndClamp(flags, bias_lc);
    std::string extra;
    if (const auto across = QuadGradient(ctx, flags, coords, bias); !across.empty()) {
        extra += across;
        if (!clamp.empty()) {
            extra += std::format(", min_lod_clamp({})", clamp);
        }
    } else if (ctx.stage != Stage::Fragment) {
        extra += std::format(", level({})", clamp.empty() ? "0.0f" : clamp);
    } else {
        const auto sbias = SamplerBias(ctx, slot);
        extra += std::format(", bias({}{}{})", sbias, bias.empty() ? "" : "+", bias);
        if (!clamp.empty()) {
            extra += std::format(", min_lod_clamp({})", clamp);
        }
    }
    const auto off = OffsetArg(ctx, flags.type, offset);
    extra += off;
    if (const auto pcf = PcfCompare(ctx, flags, tex, samp, coords, dref, off); !pcf.empty()) {
        ctx.AddF32("{}={};", inst, pcf);
        return;
    }
    const auto border =
        DepthBorderTerm(Coverage(ctx, flags), tex, std::format(".sample({}, {}{})", samp, args, extra), ".x", dref, {});
    if (const auto eq = Equality24(ctx, flags)) {
        ctx.AddF32("{}=float((swvm_q24_1({}.sample({}, {}{}))=={})!={}){};", inst, tex, samp, args, extra,
                   Dref(ctx, flags, dref), *eq, border);
        return;
    }
    ctx.AddF32("{}={}.sample_compare({}, {}, {}{}){};", inst, tex, samp, args, Dref(ctx, flags, dref), extra, border);
}

void EmitImageSampleDrefExplicitLod(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                                    std::string_view coords, std::string_view dref,
                                    std::string_view lod_lc, const IR::Value& offset) {
    SetSparse(ctx, inst);
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    std::string slot;
    const auto [tex, samp] = TexAndSamp(ctx, flags, index, &slot);
    const auto mapped = TexelBorderCoords(ctx, flags, tex, coords);
    coords = mapped;
    const auto args = SampleArgs(flags.type, coords);
    const auto off = OffsetArg(ctx, flags.type, offset);
    const auto sbias = SamplerBias(ctx, slot);
    const auto level = std::format("level({}{}{})", lod_lc.empty() ? "0.0f" : lod_lc, sbias.empty() ? "" : "+", sbias);
    if (const auto pcf = PcfCompare(ctx, flags, tex, samp, coords, dref, off); !pcf.empty()) {
        ctx.AddF32("{}={};", inst, pcf);
        return;
    }
    const auto border = DepthBorderTerm(Coverage(ctx, flags), tex,
                                        std::format(".sample({}, {}, {}{})", samp, args, level, off), ".x", dref, {});
    if (const auto eq = Equality24(ctx, flags)) {
        ctx.AddF32("{}=float((swvm_q24_1({}.sample({}, {}, {}{}))=={})!={}){};", inst, tex, samp, args, level, off,
                   Dref(ctx, flags, dref), *eq, border);
        return;
    }
    ctx.AddF32("{}={}.sample_compare({}, {}, {}, {}{}){};", inst, tex, samp, args, Dref(ctx, flags, dref), level,
               off, border);
}

/*
 * (swvm) Gathers. Four offsets (PTP, @offset2 set), which Metal has not: four gathers, each texel the i0j0 (w) of
 * its own, as GLSL's textureGatherOffsets defines them (and Ryujinx emulates them).
 */
void EmitImageGather(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                     std::string_view coords, const IR::Value& offset, const IR::Value& offset2) {
    SetSparse(ctx, inst);
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto mapped = TexelBorderCoords(ctx, flags, tex, coords);
    coords = mapped;
    const auto args = SampleArgs(flags.type, coords);
    static constexpr const char* kComp[4] = {"component::x", "component::y", "component::z",
                                             "component::w"};
    const char* comp = kComp[flags.gather_component & 3];
    const auto* cov = Coverage(ctx, flags);
    const auto idx = cov ? std::string(ElementIndex(cov, tex)) : std::string{};
    const u32 c = flags.gather_component & 3;
    const auto color = !cov             ? std::string{}
                       : cov->count > 1 ? std::format("swvm_border{}{}[{}]", cov->coverage, idx, c)
                                        : ExactFloat(cov->border[c]);
    /* (swvm) Of integers: each texel the border's bits where Metal took its border (coverage under a half). */
    const auto bits = [&] { return cov && (ReadMask(ctx, flags) & 0x80) != 0; };
    /* (swvm) A border the shader adds: each texel's share of it (coverage, in x), times that component's. */
    const auto border = [&](std::string_view call, std::string_view part) -> std::string {
        if (!cov) {
            return {};
        }
        return std::format("+(1.0f-{}{}{}{})*{}", cov->cov, idx, call, part, color);
    };
    if (!offset2.IsEmpty()) {
        const auto o1 = ctx.var_alloc.Consume(offset);
        const auto o2 = ctx.var_alloc.Consume(offset2);
        const std::string offs[4] = {std::format("({}).xy", o1), std::format("({}).zw", o1),
                                     std::format("({}).xy", o2), std::format("({}).zw", o2)};
        ctx.AddF32x4("{}={};", inst, ByElement(ctx, flags, tex, [&] {
            std::string texels;
            for (int i = 0; i < 4; i++) {
                const auto call = std::format(".gather({}, {}, int2({}), {})", samp, args, offs[i], comp);
                const auto cov_call = std::format(".gather({}, {}, int2({}), component::x)", samp, args, offs[i]);
                const auto texel = SrgbGather(ctx, flags, std::format("{}{}.w", tex, call), true);
                texels += i ? "," : "";
                texels += bits() ? std::format("(({}{}{}.w<0.5f)?{}:{})", cov->cov, idx, cov_call, color, texel)
                                 : texel + border(cov_call, ".w");
            }
            return std::format("float4({})", texels);
        }));
        return;
    }
    const auto off = OffsetArg(ctx, flags.type, offset);
    const bool cube = flags.type == TextureType::ColorCube || flags.type == TextureType::ColorArrayCube;
    const auto where = std::format("{}, {}{}", samp, args, cube ? "" : (off.empty() ? ", int2(0)" : off));
    ctx.AddF32x4("{}={};", inst, ByElement(ctx, flags, tex, [&] {
        const auto texels = SrgbGather(ctx, flags, std::format("{}.gather({}, {})", tex, where, comp), false);
        return bits() ? std::format("select({},float4({}),{}{}.gather({}, component::x)<0.5f)", texels, color, cov->cov,
                                    idx, where)
                      : texels + border(std::format(".gather({}, component::x)", where), "");
    }));
}

void EmitImageGatherDref(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                         std::string_view coords, const IR::Value& offset, const IR::Value& offset2,
                         std::string_view dref) {
    SetSparse(ctx, inst);
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto mapped = TexelBorderCoords(ctx, flags, tex, coords);
    coords = mapped;
    const auto args = SampleArgs(flags.type, coords);
    /* (swvm) A border the shader adds: each texel's share of it (coverage), as for a sample. */
    const auto* cov = Coverage(ctx, flags);
    if (!offset2.IsEmpty()) {
        const auto o1 = ctx.var_alloc.Consume(offset);
        const auto o2 = ctx.var_alloc.Consume(offset2);
        const std::string offs[4] = {std::format("({}).xy", o1), std::format("({}).zw", o1),
                                     std::format("({}).xy", o2), std::format("({}).zw", o2)};
        std::string texels;
        for (int i = 0; i < 4; i++) {
            texels += std::format("{}{}.gather_compare({}, {}, {}, int2({})).w{}", i ? "," : "", tex, samp, args,
                                  Dref(ctx, flags, dref), offs[i],
                                  DepthBorderTerm(cov, tex,
                                                  std::format(".gather({}, {}, int2({}))", samp, args, offs[i]),
                                                  ".w", dref, {}));
        }
        ctx.AddF32x4("{}=float4({});", inst, texels);
        return;
    }
    const auto off = OffsetArg(ctx, flags.type, offset);
    ctx.AddF32x4("{}=float4({}.gather_compare({}, {}, {}{})){};", inst, tex, samp, args, Dref(ctx, flags, dref), off,
                 DepthBorderTerm(cov, tex, std::format(".gather({}, {}{})", samp, args, off), "", dref, {}));
}

void EmitImageFetch(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                    std::string_view coords, const IR::Value& offset, std::string_view lod,
                    std::string_view ms) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, _] = TexAndSamp(ctx, flags, index);
    /* (swvm) The offset added to the coordinates, as texelFetchOffset's. */
    std::string c{coords};
    if (!offset.IsEmpty()) {
        const auto o = ctx.var_alloc.Consume(offset);
        switch (flags.type) {
        case TextureType::Color1D:
        case TextureType::Buffer:
            c = std::format("(int({})+int({}))", coords, o);
            break;
        case TextureType::ColorArray1D:
            c = std::format("int2(int(({}).x)+int({}),int(({}).y))", coords, o, coords);
            break;
        case TextureType::ColorArray2D:
            c = std::format("int3(int2(({}).xy)+int2({}),int(({}).z))", coords, o, coords);
            break;
        case TextureType::Color3D:
            c = std::format("(int3({})+int3({}))", coords, o);
            break;
        default:
            c = std::format("(int2({})+int2({}))", coords, o);
            break;
        }
    }
    if (HasTexelBorder(ctx, flags)) {
        /* (swvm) Logical texel i is the stored i + 1 (TexelBorderCoords). */
        switch (flags.type) {
        case TextureType::Color1D:
            c = std::format("(int({})+1)", c);
            break;
        case TextureType::ColorArray1D:
            c = std::format("int2(int(({}).x)+1,int(({}).y))", c, c);
            break;
        case TextureType::Color2D:
            c = std::format("(int2({})+1)", c);
            break;
        case TextureType::ColorArray2D:
            c = std::format("int3(int2(({}).xy)+1,int(({}).z))", c, c);
            break;
        default:
            break;
        }
    }
    if (IsMultisample(ctx, flags)) {
        const std::string sample = ms.empty() ? "0u" : std::format("uint({})", ms);
        if (flags.type == TextureType::ColorArray2D) {
            ctx.AddF32x4("{}={};", inst,
                         SrgbRead(ctx, flags,
                                  Bits(ctx, flags, std::format("{}.read(uint2(({}).xy), uint(({}).z), {})", tex, c, c,
                                                               sample)),
                                  false));
        } else {
            ctx.AddF32x4("{}={};", inst,
                         SrgbRead(ctx, flags, Bits(ctx, flags, std::format("{}.read(uint2({}), {})", tex, c, sample)),
                                  false));
        }
        SetSparse(ctx, inst);
        return;
    }
    const auto args = FetchArgs(flags.type, c, flags.type == TextureType::Buffer ? "" : lod);
    if (flags.type == TextureType::Buffer) {
        /* (swvm) Past the end reads zero (as Vulkan's robust texel buffers), which Metal leaves undefined. */
        ctx.AddF32x4("{}={};", inst,
                     ByElement(ctx, flags, tex, [&] {
                         return std::format("({})<{}.get_width()?{}:float4(0.0f)", args, tex,
                                            Bits(ctx, flags, std::format("{}.read({})", tex, args)));
                     }));
        SetSparse(ctx, inst);
        return;
    }
    ctx.AddF32x4("{}={};", inst,
                 ByElement(ctx, flags, tex, [&] {
                     return SrgbRead(ctx, flags, Bits(ctx, flags, std::format("{}.read({})", tex, args)), false);
                 }));
    SetSparse(ctx, inst);
}

void EmitImageQueryDimensions(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                              std::string_view lod, const IR::Value& skip_mips_val) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, _] = TexAndSamp(ctx, flags, index);
    const bool ms = IsMultisample(ctx, flags);
    const bool skip_mips = skip_mips_val.IsImmediate() && skip_mips_val.U1();
    /* As yuzu's GLSL backend's: (width, height or layers, depth or layers, levels); 1D as 2D (of height 1). */
    const std::string mips = skip_mips || ms || flags.type == TextureType::Buffer
                                 ? std::string("0u")
                                 : std::format("{}.get_num_mip_levels()", tex);
    if (ms) {
        if (flags.type == TextureType::ColorArray2D) {
            ctx.AddU32x4("{}=uint4({}.get_width(),{}.get_height(),{}.get_array_size(),0u);", inst, tex, tex, tex);
        } else {
            ctx.AddU32x4("{}=uint4({}.get_width(),{}.get_height(),0u,0u);", inst, tex, tex);
        }
        return;
    }
    const std::string l = lod.empty() ? "0u" : std::format("uint({})", lod);
    /* (swvm) Of a texture whose border is texels, its logical size (TexelBorderCoords): the stored less the ring. */
    const std::string_view ring = HasTexelBorder(ctx, flags) ? "-2u" : "";
    const bool two_d = flags.type == TextureType::Color2D || flags.type == TextureType::ColorArray2D;
    const std::string_view ring_h = two_d ? ring : "";
    /* (swvm) Of a level there is not, no size but the number of levels. */
    const bool any_level = lod.empty() || lod == "0u" || flags.type == TextureType::Buffer;
    const std::string first = any_level ? std::string{} : std::format("{}>={}.get_num_mip_levels()?uint4(0u,0u,0u,{}):", l, tex, mips);
    std::string size;
    switch (flags.type) {
    case TextureType::Color1D:
        size = std::format("{}uint4({}.get_width({}){},0u,0u,{})", first, tex, l, ring, mips);
        break;
    case TextureType::ColorArray1D:
        size = std::format("{}uint4({}.get_width({}){},{}.get_array_size(),0u,{})", first, tex, l, ring, tex, mips);
        break;
    case TextureType::Color2D:
    case TextureType::Color2DRect:
    case TextureType::ColorCube:
        size = std::format("{}uint4({}.get_width({}){},{}.get_height({}){},0u,{})", first, tex, l, ring_h, tex, l,
                           ring_h, mips);
        break;
    case TextureType::ColorArray2D:
    case TextureType::ColorArrayCube:
        size = std::format("{}uint4({}.get_width({}){},{}.get_height({}){},{}.get_array_size(),{})", first, tex, l,
                           ring_h, tex, l, ring_h, tex, mips);
        break;
    case TextureType::Color3D:
        size = std::format("{}uint4({}.get_width({}),{}.get_height({}),{}.get_depth({}),{})", first, tex, l, tex, l,
                           tex, l, mips);
        break;
    case TextureType::Buffer:
        size = std::format("uint4({}.get_width(),0u,0u,0u)", tex);
        break;
    }
    ctx.AddU32x4("{}={};", inst, ByElement(ctx, flags, tex, [&] { return size; }));
}

/*
 * (swvm) The LOD a sample would take (clamped to the levels, then not), as textureQueryLod, and where its footprint's
 * longer side points (swvm_footprint). Outside fragments the coordinates do not vary, but for a compute program's with
 * .NDV: across its quad.
 */
void EmitImageQueryLod(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const bool fragment = ctx.stage == Stage::Fragment;
    if ((!fragment && (ctx.stage != Stage::Compute || flags.ndv_is_active == 0)) || flags.type == TextureType::Buffer) {
        ctx.AddF32x4("{}=float4(0.0f,-32.0f,as_type<float>(0x2d2du),0.0f);", inst);
        return;
    }
    const auto c = CoordsOnly(flags.type, Normalized(ctx, flags, tex, coords));
    const auto from = fragment ? c : std::format("quad_broadcast({},0)", c);
    const auto side = [&](bool y) {
        const auto d = fragment ? std::format("{}({})", y ? "dfdy" : "dfdx", c)
                                : std::format("(quad_broadcast({},{})-quad_broadcast({},0))", c, y ? 2 : 1, c);
        switch (flags.type) {
        case TextureType::Color3D:
            return std::format("({}*float3({}.get_width(),{}.get_height(),{}.get_depth()))", d, tex, tex, tex);
        case TextureType::ColorCube:
        case TextureType::ColorArrayCube:
            return std::format("(swvm_on_face({},{})*float({}.get_width()))", d, from, tex);
        default:
            return std::format("float3({}*float2({}.get_width(),{}.get_height()),0.0f)", d, tex, tex);
        }
    };
    const auto footprint = std::format("swvm_footprint({},{},{}.get_num_mip_levels())", side(false), side(true), tex);
    if (!fragment) {
        ctx.AddF32x4("{}={};", inst, ByElement(ctx, flags, tex, [&] { return footprint; }));
        return;
    }
    const auto lod = std::format("float4({}.calculate_clamped_lod({}, {}),max({}.calculate_unclamped_lod({}, {}),"
                                 "-32.0f),{}.zw)",
                                 tex, samp, c, tex, samp, c, footprint);
    ctx.AddF32x4("{}={};", inst, ByElement(ctx, flags, tex, [&] { return lod; }));
}

/*
 * (swvm) Explicit derivatives, as Ryujinx reads them: dPdx then dPdy, each of the coordinates' size (1D: one each,
 * made 2D with 0); scaled as the coordinates for unnormalized ones.
 */
void EmitImageGradient(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                       std::string_view coords, const IR::Value& derivatives,
                       const IR::Value& offset, const IR::Value& lod_clamp) {
    SetSparse(ctx, inst);
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    std::string slot;
    const auto [tex, samp] = TexAndSamp(ctx, flags, index, &slot);
    const auto mapped = TexelBorderCoords(ctx, flags, tex, coords);
    coords = mapped;
    const auto args = SampleArgs(flags.type, coords);
    /* (swvm) The sampler's bias, as gradients 2^bias as large. */
    const auto sbias = SamplerBias(ctx, slot);
    const auto d = sbias.empty() ? ctx.var_alloc.Consume(derivatives)
                                 : std::format("(({})*exp2({}))", ctx.var_alloc.Consume(derivatives), sbias);
    std::string grad;
    switch (flags.type) {
    case TextureType::Color1D:
    case TextureType::ColorArray1D:
        grad = std::format("gradient2d(float2(({}).x,0.0f), float2(({}).y,0.0f))", d, d);
        break;
    case TextureType::Color2DRect: {
        const auto size = RectSize(ctx, flags, tex);
        grad = std::format("gradient2d(({}).xy/{}, ({}).zw/{})", d, size, d, size);
        break;
    }
    default: /* the hardware's are of 1D and 2D textures (and arrays) only */
        grad = std::format("gradient2d(({}).xy, ({}).zw)", d, d);
        break;
    }
    std::string extra, clamp;
    if (flags.has_lod_clamp && !lod_clamp.IsEmpty()) {
        clamp = ctx.var_alloc.Consume(lod_clamp);
        extra += std::format(", min_lod_clamp({})", clamp);
    }
    const auto off = OffsetArg(ctx, flags.type, offset);
    extra += off;
    const auto call = std::format(".sample({}, {}, {}{})", samp, args, grad, extra);
    const bool line = flags.type == TextureType::Color1D || flags.type == TextureType::ColorArray1D;
    const auto rect = flags.type == TextureType::Color2DRect ? "/" + RectSize(ctx, flags, tex) : std::string{};
    const auto level =
        std::format("max({},{})", GradientLevel(TextureType::Color2D, tex,
                                                line ? std::format("float2(({}).x,0.0f)", d) : std::format("(({}).xy{})", d, rect),
                                                line ? std::format("float2(({}).y,0.0f)", d) : std::format("(({}).zw{})", d, rect)),
                    clamp.empty() ? "0.0f" : clamp);
    ctx.AddF32x4("{}={};", inst,
                 ByElement(ctx, flags, tex, [&] {
                     return SampleValue(ctx, flags, tex, samp, args, off, call, coords, level);
                 }));
}

void EmitImageRead(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                   std::string_view coords) {
    const auto a = Access(ctx, inst, index, coords);
    /* (swvm) The texels' bits, as registers hold them (of floats, their bits; of 8 and 16-bit integers, those
       extended to 32 as the view's type is signed or not). */
    const bool no_alpha = inst.Flags<IR::TextureInstInfo>().no_alpha != 0; /* (where Metal's is 1) */
    ctx.AddU32x4("{}=({})?{}as_type<uint4>({}.read({})){}:uint4(0u);", inst, a.in_bounds, no_alpha ? "uint4(" : "",
                 a.img, a.args, no_alpha ? ".xyz,0u)" : "");
}

void EmitImageWrite(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                    std::string_view coords, std::string_view color) {
    const auto a = Access(ctx, inst, index, coords);
    ctx.Add("if({}){{{}.write(as_type<{}4>({}),{});{}}}", a.in_bounds, a.img, a.component, color, a.args,
            a.fence ? std::format("{}.fence();", a.img) : std::string{});
}

void EmitBindlessImageSampleImplicitLod(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageSampleExplicitLod(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageSampleDrefImplicitLod(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageSampleDrefExplicitLod(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageGather(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageGatherDref(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageFetch(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageQueryDimensions(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageQueryLod(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageGradient(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageRead(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageWrite(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageSampleImplicitLod(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageSampleExplicitLod(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageSampleDrefImplicitLod(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageSampleDrefExplicitLod(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageGather(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageGatherDref(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageFetch(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageQueryDimensions(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageQueryLod(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageGradient(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageRead(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageWrite(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicIAdd32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicSMin32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicUMin32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicSMax32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicUMax32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicInc32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicDec32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicAnd32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicOr32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicXor32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicExchange32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicIAdd32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicSMin32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicUMin32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicSMax32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicUMax32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicInc32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicDec32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicAnd32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicOr32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicXor32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicExchange32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicWord32(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicWord32(EmitContext&) { MslNotImplemented(); }
void EmitBindlessImageAtomicPair(EmitContext&) { MslNotImplemented(); }
void EmitBoundImageAtomicPair(EmitContext&) { MslNotImplemented(); }
void EmitImageAtomicIAdd32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                           std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, "atomic_fetch_add");
}
void EmitImageAtomicSMin32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                           std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, {}, "uint(min(int(o_.x),int(v_)))");
}
void EmitImageAtomicUMin32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                           std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, "atomic_fetch_min");
}
void EmitImageAtomicSMax32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                           std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, {}, "uint(max(int(o_.x),int(v_)))");
}
void EmitImageAtomicUMax32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                           std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, "atomic_fetch_max");
}
void EmitImageAtomicInc32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                          std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, {}, "o_.x>=v_?0u:o_.x+1u");
}
void EmitImageAtomicDec32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                          std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, {}, "(o_.x==0u||o_.x>v_)?v_:o_.x-1u");
}
void EmitImageAtomicAnd32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                          std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, "atomic_fetch_and");
}
void EmitImageAtomicOr32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                         std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, "atomic_fetch_or");
}
void EmitImageAtomicXor32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                          std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, "atomic_fetch_xor");
}
void EmitImageAtomicExchange32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                               std::string_view value) {
    ImageAtomic(ctx, inst, index, coords, value, "atomic_exchange");
}

/*
 * (swvm) The atomics of IR::ImageAtomicOp on a word: compare-and-swap (@value: compare value, new value), and
 * the float ones (as the console's: flushed denormals, NaN results 0x7fffffff, f16x2 halves 0x7fff).
 */
void EmitImageAtomicWord32(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                           std::string_view value, const IR::Value& op) {
    using Op = IR::ImageAtomicOp;
    switch (static_cast<Op>(op.U32())) {
    case Op::CompareExchange: {
        const auto a = Access(ctx, inst, index, coords);
        const std::string def = ctx.var_alloc.AddDefine(inst, MslVarType::U32);
        /* (weak: spurious failures, with the word still the compare value, tried again) */
        ctx.Add("{{uint2 v_=uint2({});uint4 o_=uint4(0u);if({}){{do{{o_=uint4(v_.x);}}while(!{}."
                "atomic_compare_exchange_weak({},&o_,uint4(v_.y))&&o_.x==v_.x);}}{}}}",
                value, a.in_bounds, a.img, a.args, def.empty() ? std::string{} : std::format("{}=o_.x;", def));
        return;
    }
    case Op::FAdd32:
        return ImageAtomic(ctx, inst, index, coords, value, {},
                           "swvm_f32out(swvm_f32ftz(as_type<float>(o_.x))+swvm_f32ftz(as_type<float>(v_)))");
    case Op::FAdd16x2:
        return ImageAtomic(ctx, inst, index, coords, value, {},
                           "swvm_h2out(swvm_h2ftz(as_type<half2>(o_.x))+swvm_h2ftz(as_type<half2>(v_)))");
    case Op::FMin16x2:
        return ImageAtomic(ctx, inst, index, coords, value, {},
                           "swvm_h2out(swvm_h2min(as_type<half2>(o_.x),as_type<half2>(v_)))");
    case Op::FMax16x2:
        return ImageAtomic(ctx, inst, index, coords, value, {},
                           "swvm_h2out(swvm_h2max(as_type<half2>(o_.x),as_type<half2>(v_)))");
    default:
        throw NotImplementedException("Image atomic word operation {}", op.U32());
    }
}

/*
 * (swvm) The atomics of IR::ImageAtomicOp on a pair of words (the image's R32 view: 64-bit atomics), as the
 * atom64_* helpers on memory: add (with the carry), and, or, xor and exchange word by word; min and max a
 * compare-and-swap of the low word with the high one read before (the high one exchanged after: textures have no atomic store); compare-and-swap
 * of the low word when the high one is the compare value's. The words may tear under contention. The old pair.
 */
void EmitImageAtomicPair(EmitContext& ctx, IR::Inst& inst, const IR::Value& index, std::string_view coords,
                         std::string_view value, const IR::Value& op) {
    using Op = IR::ImageAtomicOp;
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    /* The second word's coordinates: x one more. */
    std::string next;
    switch (flags.type) {
    case TextureType::Buffer:
    case TextureType::Color1D:
        next = std::format("(uint({})+1u)", coords);
        break;
    case TextureType::ColorArray1D:
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        next = std::format("(uint2({})+uint2(1u,0u))", coords);
        break;
    default:
        next = std::format("(uint3({})+uint3(1u,0u,0u))", coords);
        break;
    }
    const auto a = Access(ctx, inst, index, coords);
    const auto b = Access(ctx, inst, index, next);
    const std::string def = ctx.var_alloc.AddDefine(inst, MslVarType::U32x2);
    const std::string& t = a.img;
    std::string body;
    const auto words = [&](std::string_view fn) {
        return std::format("r_=uint2({}.{}({},v_.x).x,{}.{}({},v_.y).x);", t, fn, a.args, t, fn, b.args);
    };
    const auto cas = [&](std::string_view take) {
        return std::format("uint4 l_={}.atomic_load({});uint h_;bool g_;do{{h_={}.atomic_load({}).x;g_=({});}}"
                           "while(g_&&!{}.atomic_compare_exchange_weak({},&l_,uint4(v_.x)));"
                           "if(g_){{{}.atomic_exchange({},uint4(v_.y));}}r_=uint2(l_.x,h_);",
                           t, a.args, t, b.args, take, t, a.args, t, b.args);
    };
    std::string vtype = "uint2";
    switch (static_cast<Op>(op.U32())) {
    case Op::IAdd:
        body = std::format("uint l_={}.atomic_fetch_add({},v_.x).x;r_=uint2(l_,{}.atomic_fetch_add({},v_.y+"
                           "(l_+v_.x<l_?1u:0u)).x);",
                           t, a.args, t, b.args);
        break;
    case Op::And:
        body = words("atomic_fetch_and");
        break;
    case Op::Or:
        body = words("atomic_fetch_or");
        break;
    case Op::Xor:
        body = words("atomic_fetch_xor");
        break;
    case Op::Exchange:
        body = words("atomic_exchange");
        break;
    case Op::UMin:
        body = cas("v_.y<h_||(v_.y==h_&&v_.x<l_.x)");
        break;
    case Op::UMax:
        body = cas("v_.y>h_||(v_.y==h_&&v_.x>l_.x)");
        break;
    case Op::SMin:
        body = cas("int(v_.y)<int(h_)||(v_.y==h_&&v_.x<l_.x)");
        break;
    case Op::SMax:
        body = cas("int(v_.y)>int(h_)||(v_.y==h_&&v_.x>l_.x)");
        break;
    case Op::CompareExchange:
        vtype = "uint4";
        body = std::format("uint h_={}.atomic_load({}).x;uint4 l_;if(h_==v_.y){{bool ok_;do{{l_=uint4(v_.x);ok_={}."
                           "atomic_compare_exchange_weak({},&l_,uint4(v_.z));}}while(!ok_&&l_.x==v_.x);"
                           "if(ok_){{{}.atomic_exchange({},uint4(v_.w));}}}}else{{l_={}.atomic_load({});}}"
                           "r_=uint2(l_.x,h_);",
                           t, b.args, t, a.args, t, b.args, t, a.args);
        break;
    default:
        throw NotImplementedException("Image atomic pair operation {}", op.U32());
    }
    ctx.Add("{{{} v_={}({});uint2 r_=uint2(0u);if({}&&{}){{{}}}{}}}", vtype, vtype, value, a.in_bounds, b.in_bounds,
            body, def.empty() ? std::string{} : std::format("{}=r_;", def));
}

} // namespace Shader::Backend::MSL
