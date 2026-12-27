// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::IR {

enum class FmzMode : u8 {
    DontCare, // Not specified for this instruction
    FTZ,      // Flush denorms to zero, NAN is propagated (D3D11, NVN, GL, VK)
    FMZ,      // Flush denorms to zero, x * 0 == 0 (D3D9)
    None,     // Denorms are not flushed, NAN is propagated (nouveau)
};

enum class FpRounding : u8 {
    DontCare, // Not specified for this instruction
    RN,       // Round to nearest even,
    RM,       // Round towards negative infinity
    RP,       // Round towards positive infinity
    RZ,       // Round towards zero
};

struct FpControl {
    bool no_contraction{false};
    FpRounding rounding{FpRounding::DontCare};
    FmzMode fmz_mode{FmzMode::DontCare};
    /// (swvm) Of a product: the operands (bits 0 and 1) that may be infinite where the other is 0 (zero_product_pass.cpp)
    u8 zero_beats{0};
};
static_assert(sizeof(FpControl) <= sizeof(u32));

union TextureInstInfo {
    u32 raw;
    BitField<0, 16, u32> descriptor_index;
    BitField<16, 4, TextureType> type; // (swvm) 4 bits: Color2DRect is 8
    BitField<20, 1, u32> is_depth;
    BitField<21, 1, u32> has_bias;
    BitField<22, 1, u32> has_lod_clamp;
    // (swvm) Of images and queries, which have neither bias nor LOD clamp: coordinates out of the image are those of
    // its edge (else the access is skipped); a read's alpha is 0 (the texels have none); the query is of the samples
    BitField<21, 1, u32> clamps_to_edge;
    BitField<22, 1, u32> no_alpha;
    BitField<21, 1, u32> queries_samples;
    BitField<23, 1, u32> relaxed_precision;
    BitField<24, 2, u32> gather_component;
    BitField<26, 2, u32> num_derivatives;
    BitField<28, 3, ImageFormat> image_format;
    BitField<31, 1, u32> ndv_is_active;
};
static_assert(NUM_TEXTURE_TYPES <= 16);
static_assert(sizeof(TextureInstInfo) <= sizeof(u32));

/*
 * (swvm) Image atomics on a 32-bit word whose operations have no instruction of their own (ImageAtomicWord32:
 * compare-and-swap of a U32x2 (compare value, new value), float adds, f16x2 add/min/max), and on a pair of words
 * (ImageAtomicPair: the first word's coordinates, the second's x one more; the value a U32x2, or a U32x4
 * (compare pair, new pair) for compare-and-swap).
 */
enum class ImageAtomicOp : u32 {
    IAdd, SMin, UMin, SMax, UMax, And, Or, Xor, Exchange, CompareExchange, FAdd32, FAdd16x2, FMin16x2, FMax16x2,
};

/// (swvm) An attribute read: of the program's outputs (ALD.O), not its inputs
struct AttributeInstInfo {
    bool output;
};
static_assert(sizeof(AttributeInstInfo) <= sizeof(u32));

} // namespace Shader::IR
