// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <format>
#include <string>
#include <string_view>

#include "shader_recompiler/backend/msl/emit_msl_instructions.h"
#include "shader_recompiler/backend/msl/msl_emit_context.h"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Backend::MSL {
namespace {

std::pair<std::string, std::string> TexAndSamp(EmitContext& ctx, const IR::TextureInstInfo& flags,
                                               const IR::Value& index) {
    const auto& list = flags.type == TextureType::Buffer ? ctx.texture_buffers : ctx.textures;
    if (flags.descriptor_index < list.size()) {
        const auto& def = list[flags.descriptor_index];
        if (def.count > 1) {
            const auto dyn = ctx.var_alloc.Consume(index);
            return {std::format("tex{}[{}]", def.binding, dyn),
                    std::format("samp{}[{}]", def.binding, dyn)};
        }
        return {std::format("tex{}", def.binding), std::format("samp{}", def.binding)};
    }
    return {"tex0", "samp0"};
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

/* Split packed coord vector into (uv, array_slice) for Metal's sample/read calls. */
std::string SampleArgs(TextureType type, std::string_view coords) {
    switch (type) {
    case TextureType::Color1D:
        return std::format("{}", coords);
    case TextureType::ColorArray1D:
        return std::format("({}).x, uint(round(({}).y))", coords, coords);
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        return std::format("{}", coords);
    case TextureType::ColorArray2D:
        return std::format("({}).xy, uint(round(({}).z))", coords, coords);
    case TextureType::Color3D:
    case TextureType::ColorCube:
        return std::format("{}", coords);
    case TextureType::ColorArrayCube:
        return std::format("({}).xyz, uint(round(({}).w))", coords, coords);
    default:
        return std::format("{}", coords);
    }
}

std::string FetchArgs(TextureType type, std::string_view coords, std::string_view lod) {
    const bool has_lod = !lod.empty();
    switch (type) {
    case TextureType::Color1D:
        return std::format("uint({})", coords);
    case TextureType::ColorArray1D:
        return std::format("uint(({}).x), uint(({}).y)", coords, coords);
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

} // namespace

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
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto args = SampleArgs(flags.type, coords);
    std::string extra;
    if (ctx.stage != Stage::Fragment) {
        extra += ", level(0.0f)";
    } else if (flags.has_bias && !bias_lc.empty()) {
        extra += std::format(", bias({})", bias_lc);
    }
    if (!offset.IsEmpty()) {
        extra += std::format(", int2({})", ctx.var_alloc.Consume(offset));
    }
    ctx.AddF32x4("{}=float4({}.sample({}, {}{}));", inst, tex, samp, args, extra);
    SetSparse(ctx, inst);
}

void EmitImageSampleExplicitLod(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                                std::string_view coords, std::string_view lod_lc,
                                const IR::Value& offset) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto args = SampleArgs(flags.type, coords);
    std::string extra = std::format(", level({})", lod_lc.empty() ? "0.0f" : lod_lc);
    if (!offset.IsEmpty()) {
        extra += std::format(", int2({})", ctx.var_alloc.Consume(offset));
    }
    ctx.AddF32x4("{}=float4({}.sample({}, {}{}));", inst, tex, samp, args, extra);
    SetSparse(ctx, inst);
}

void EmitImageSampleDrefImplicitLod(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                                    std::string_view coords, std::string_view dref,
                                    std::string_view, const IR::Value&) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto args = SampleArgs(flags.type, coords);
    const char* lvl = ctx.stage != Stage::Fragment ? ", level(0.0f)" : "";
    ctx.AddF32("{}={}.sample_compare({}, {}, {}{});", inst, tex, samp, args, dref, lvl);
}

void EmitImageSampleDrefExplicitLod(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                                    std::string_view coords, std::string_view dref,
                                    std::string_view lod_lc, const IR::Value&) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto args = SampleArgs(flags.type, coords);
    ctx.AddF32("{}={}.sample_compare({}, {}, {}, level({}));", inst, tex, samp, args, dref,
               lod_lc.empty() ? "0.0f" : lod_lc);
}

void EmitImageGather(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                     std::string_view coords, const IR::Value&, const IR::Value&) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto args = SampleArgs(flags.type, coords);
    static constexpr const char* kComp[4] = {"component::x", "component::y", "component::z",
                                             "component::w"};
    ctx.AddF32x4("{}=float4({}.gather({}, {}, int2(0), {}));", inst, tex, samp, args,
                 kComp[flags.gather_component & 3]);
}

void EmitImageGatherDref(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                         std::string_view coords, const IR::Value&, const IR::Value&,
                         std::string_view dref) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto args = SampleArgs(flags.type, coords);
    ctx.AddF32x4("{}=float4({}.gather_compare({}, {}, {}));", inst, tex, samp, args, dref);
}

void EmitImageFetch(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                    std::string_view coords, const IR::Value&, std::string_view lod,
                    std::string_view) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, _] = TexAndSamp(ctx, flags, index);
    const auto args = FetchArgs(flags.type, coords, lod);
    ctx.AddF32x4("{}=float4({}.read({}));", inst, tex, args);
    SetSparse(ctx, inst);
}

void EmitImageQueryDimensions(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                              std::string_view lod, const IR::Value&) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, _] = TexAndSamp(ctx, flags, index);
    const std::string l = lod.empty() ? "0u" : std::format("uint({})", lod);
    switch (flags.type) {
    case TextureType::Color1D:
        ctx.AddU32x4("{}=uint4({}.get_width(),0u,0u,1u);", inst, tex);
        break;
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        ctx.AddU32x4("{}=uint4({}.get_width({}),{}.get_height({}),0u,{}.get_num_mip_levels());",
                     inst, tex, l, tex, l, tex);
        break;
    case TextureType::ColorArray2D:
        ctx.AddU32x4("{}=uint4({}.get_width({}),{}.get_height({}),{}.get_array_size(),{}.get_num_mip_levels());",
                     inst, tex, l, tex, l, tex, tex);
        break;
    case TextureType::Color3D:
        ctx.AddU32x4("{}=uint4({}.get_width({}),{}.get_height({}),{}.get_depth({}),{}.get_num_mip_levels());",
                     inst, tex, l, tex, l, tex, l, tex);
        break;
    case TextureType::Buffer:
        ctx.AddU32x4("{}=uint4({}.get_width(),0u,0u,1u);", inst, tex);
        break;
    default:
        ctx.AddU32x4("{}=uint4({}.get_width({}),{}.get_height({}),1u,{}.get_num_mip_levels());",
                     inst, tex, l, tex, l, tex);
        break;
    }
}

void EmitImageQueryLod(EmitContext& ctx, IR::Inst& inst, const IR::Value&, std::string_view) {
    ctx.AddF32x4("{}=float4(0.0f);", inst);
}

void EmitImageGradient(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                       std::string_view coords, const IR::Value& derivatives,
                       const IR::Value&, const IR::Value&) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto [tex, samp] = TexAndSamp(ctx, flags, index);
    const auto args = SampleArgs(flags.type, coords);
    const auto d = ctx.var_alloc.Consume(derivatives);
    if (flags.type == TextureType::Color2D || flags.type == TextureType::Color2DRect ||
        flags.type == TextureType::ColorArray2D) {
        ctx.AddF32x4("{}=float4({}.sample({}, {}, gradient2d(({}).xy, ({}).zw)));",
                     inst, tex, samp, args, d, d);
    } else {
        ctx.AddF32x4("{}=float4({}.sample({}, {}));", inst, tex, samp, args);
    }
}

void EmitImageRead(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                   std::string_view coords) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto img = ImgName(ctx, flags, index);
    const auto args = FetchArgs(flags.type, coords, "");
    ctx.AddU32x4("{}=uint4({}.read({}));", inst, img, args);
}

void EmitImageWrite(EmitContext& ctx, IR::Inst& inst, const IR::Value& index,
                    std::string_view coords, std::string_view color) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto img = ImgName(ctx, flags, index);
    const auto args = FetchArgs(flags.type, coords, "");
    ctx.Add("{}.write(uint4({}), {});", img, color, args);
}

void EmitIsTextureScaled(EmitContext& ctx, IR::Inst& inst, const IR::Value&) {
    ctx.AddU1("{}=false;", inst);
}
void EmitIsImageScaled(EmitContext& ctx, IR::Inst& inst, const IR::Value&) {
    ctx.AddU1("{}=false;", inst);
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
void EmitImageAtomicIAdd32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicSMin32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicUMin32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicSMax32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicUMax32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicInc32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicDec32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicAnd32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicOr32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicXor32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitImageAtomicExchange32(EmitContext&, IR::Inst&, const IR::Value&, std::string_view, std::string_view) { MslNotImplemented(); }

} // namespace Shader::Backend::MSL
