// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <functional>

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class Size : u64 {
    B32,
    B64,
    B96,
    B128,
};

enum class InterpolationMode : u64 {
    Pass,
    Multiply,
    Constant,
    Sc,
};

enum class SampleMode : u64 {
    Default,
    Centroid,
    Offset,
};

u32 NumElements(Size size) {
    switch (size) {
    case Size::B32:
        return 1;
    case Size::B64:
        return 2;
    case Size::B96:
        return 3;
    case Size::B128:
        return 4;
    }
    throw InvalidArgument("Invalid size {}", size);
}

template <typename F>
void HandleIndexed(TranslatorVisitor& v, IR::Reg index_reg, s64 offset, u32 num_elements, F&& f) {
    const IR::U32 index_value{v.X(index_reg)};
    for (u32 element = 0; element < num_elements; ++element) {
        const u32 more{static_cast<u32>(offset) + element * 4U};
        const IR::U32 final_offset{more == 0 ? index_value : IR::U32{v.ir.IAdd(index_value, v.ir.Imm32(more))}};
        f(element, final_offset);
    }
}

/// (swvm) Whether the header has @attribute interpolated with perspective: a generic, a colour or a texture coordinate
bool IsPerspective(const ProgramHeader& sph, IR::Attribute attribute) {
    const u32 element{static_cast<u32>(attribute) % 4};
    if (IR::IsGeneric(attribute)) {
        return sph.ps.GenericInputMap(IR::GenericAttributeIndex(attribute))[element] == PixelImap::Perspective;
    }
    const auto mode{[&](u32 bits) { return static_cast<PixelImap>((bits >> (element * 2)) & 3); }};
    if (attribute >= IR::Attribute::ColorFrontDiffuseR && attribute <= IR::Attribute::ColorFrontSpecularA) {
        const bool specular{attribute >= IR::Attribute::ColorFrontSpecularR};
        return mode(sph.ps.imap_color >> (specular ? 8 : 0)) == PixelImap::Perspective;
    }
    if (attribute >= IR::Attribute::FixedFncTexture0S && attribute <= IR::Attribute::FixedFncTexture9Q) {
        const u32 index{(static_cast<u32>(attribute) - static_cast<u32>(IR::Attribute::FixedFncTexture0S)) / 4};
        return mode(sph.ps.imap_fixed_fnc_texture[index]) == PixelImap::Perspective;
    }
    return false;
}

} // Anonymous namespace

void TranslatorVisitor::ALD(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> index_reg;
        BitField<20, 10, u64> absolute_offset;
        BitField<20, 11, s64> relative_offset;
        BitField<39, 8, IR::Reg> vertex_reg;
        BitField<32, 1, u64> o;
        BitField<31, 1, u64> patch;
        BitField<47, 2, Size> size;
    } const ald{insn};

    const u64 offset{ald.absolute_offset.Value()};
    if (offset % 4 != 0) {
        throw NotImplementedException("Unaligned absolute offset {}", offset);
    }
    const IR::U32 vertex{X(ald.vertex_reg)};
    const bool output{ald.o != 0 && env.ShaderStage() == Stage::TessellationControl};
    const u32 num_elements{NumElements(ald.size)};
    if (ald.index_reg == IR::Reg::RZ) {
        for (u32 element = 0; element < num_elements; ++element) {
            if (ald.patch != 0) {
                const IR::Patch patch{offset / 4 + element};
                F(ald.dest_reg + static_cast<int>(element), ir.GetPatch(patch));
            } else {
                const IR::Attribute attr{offset / 4 + element};
                F(ald.dest_reg + static_cast<int>(element), ir.GetAttribute(attr, vertex, output));
            }
        }
        return;
    }
    HandleIndexed(*this, ald.index_reg, ald.relative_offset, num_elements, [&](u32 element, IR::U32 final_offset) {
        F(ald.dest_reg + static_cast<int>(element),
          ald.patch != 0 ? ir.GetPatchIndexed(final_offset) : ir.GetAttributeIndexed(final_offset, vertex, output));
    });
}

void TranslatorVisitor::AST(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> src_reg;
        BitField<8, 8, IR::Reg> index_reg;
        BitField<20, 10, u64> absolute_offset;
        BitField<20, 11, s64> relative_offset;
        BitField<31, 1, u64> patch;
        BitField<39, 8, IR::Reg> vertex_reg;
        BitField<47, 2, Size> size;
    } const ast{insn};

    const u64 offset{ast.absolute_offset.Value()};
    if (offset % 4 != 0) {
        throw NotImplementedException("Unaligned absolute offset {}", offset);
    }
    const IR::U32 vertex{X(ast.vertex_reg)};
    const u32 num_elements{NumElements(ast.size)};
    if (ast.index_reg == IR::Reg::RZ) {
        for (u32 element = 0; element < num_elements; ++element) {
            if (ast.patch != 0) {
                const IR::Patch patch{offset / 4 + element};
                ir.SetPatch(patch, F(ast.src_reg + static_cast<int>(element)));
            } else {
                const IR::Attribute attr{offset / 4 + element};
                ir.SetAttribute(attr, F(ast.src_reg + static_cast<int>(element)), vertex);
            }
        }
        return;
    }
    HandleIndexed(*this, ast.index_reg, ast.relative_offset, num_elements, [&](u32 element, IR::U32 final_offset) {
        const IR::F32 value{F(ast.src_reg + static_cast<int>(element))};
        if (ast.patch != 0) {
            ir.SetPatchIndexed(final_offset, value);
        } else {
            ir.SetAttributeIndexed(final_offset, value, vertex);
        }
    });
}

void TranslatorVisitor::IPA(u64 insn) {
    // IPA is the instruction used to read varyings from a fragment shader.
    // gl_FragCoord is mapped to the gl_Position attribute.
    // It yields unknown results when used outside of the fragment shader stage.
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> index_reg;
        BitField<20, 8, IR::Reg> multiplier;
        BitField<30, 8, IR::Attribute> attribute;
        BitField<38, 1, u64> idx;
        BitField<39, 8, IR::Reg> offset_reg;
        BitField<51, 1, u64> sat;
        BitField<52, 2, SampleMode> sample_mode;
        BitField<54, 2, InterpolationMode> interpolation_mode;
    } const ipa{insn};

    // Indexed IPAs are used for indexed varyings.
    // For example:
    //
    // in vec4 colors[4];
    // uniform int idx;
    // void main() {
    //     gl_FragColor = colors[idx];
    // }
    const bool is_indexed{ipa.idx != 0 && ipa.index_reg != IR::Reg::RZ};
    const IR::Attribute attribute{ipa.attribute};
    // (swvm) At a place of the pixel other than its centre (not modelled of indexed ones)
    const auto get{[&]() -> std::function<IR::F32(IR::Attribute)> {
        if (is_indexed || ipa.sample_mode == SampleMode::Default) {
            return [this](IR::Attribute attr) { return ir.GetAttribute(attr); };
        }
        const IR::U32 offset{ipa.sample_mode == SampleMode::Centroid ? ir.CentroidOffset() : X(ipa.offset_reg)};
        return [this, offset](IR::Attribute attr) { return ir.GetAttributeAt(attr, offset); };
    }()};
    IR::F32 value{is_indexed ? ir.GetAttributeIndexed(X(ipa.index_reg)) : get(attribute)};
    // (swvm) The host's varyings have their perspective already, which the program takes care of with the multiplier (an
    // indexed one's: EmitGetAttributeIndexed)
    if (!is_indexed && IsPerspective(env.SPH(), attribute)) {
        const IR::F32 position_w{get(IR::Attribute::PositionW)};
        value = ir.FPMul(value, position_w);
    }
    if (ipa.interpolation_mode == InterpolationMode::Multiply) {
        value = ir.FPMul(value, F(ipa.multiplier));
    }

    // Saturated IPAs are generally generated out of clamped varyings.
    // For example: clamp(some_varying, 0.0, 1.0)
    const bool is_saturated{ipa.sat != 0};
    if (is_saturated) {
        if (attribute == IR::Attribute::FrontFace) {
            throw NotImplementedException("IPA.SAT on FrontFace");
        }
        value = ir.FPSaturate(value);
    }

    F(ipa.dest_reg, value);
}

} // namespace Shader::Maxwell
