// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cmath>
#include <limits>

#include "common/common_types.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/opcodes.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class DestFormat : u64 {
    Invalid,
    I16,
    I32,
    I64,
};
enum class SrcFormat : u64 {
    Invalid,
    F16,
    F32,
    F64,
};
enum class Rounding : u64 {
    Round,
    Floor,
    Ceil,
    Trunc,
};

union F2I {
    u64 raw;
    BitField<0, 8, IR::Reg> dest_reg;
    BitField<8, 2, DestFormat> dest_format;
    BitField<10, 2, SrcFormat> src_format;
    BitField<12, 1, u64> is_signed;
    BitField<39, 2, Rounding> rounding;
    BitField<41, 1, u64> half;
    BitField<44, 1, u64> ftz;
    BitField<45, 1, u64> neg;
    BitField<47, 1, u64> cc;
    BitField<49, 1, u64> abs;
};

size_t BitSize(DestFormat dest_format) {
    switch (dest_format) {
    case DestFormat::I16:
        return 16;
    case DestFormat::I32:
        return 32;
    case DestFormat::I64:
        return 64;
    default:
        throw NotImplementedException("Invalid destination format {}", dest_format);
    }
}

std::pair<f64, f64> ClampBounds(DestFormat format, bool is_signed) {
    if (is_signed) {
        switch (format) {
        case DestFormat::I16:
            return {static_cast<f64>(std::numeric_limits<s16>::max()),
                    static_cast<f64>(std::numeric_limits<s16>::min())};
        case DestFormat::I32:
            return {static_cast<f64>(std::numeric_limits<s32>::max()),
                    static_cast<f64>(std::numeric_limits<s32>::min())};
        case DestFormat::I64:
            return {static_cast<f64>(std::numeric_limits<s64>::max()),
                    static_cast<f64>(std::numeric_limits<s64>::min())};
        default:
            break;
        }
    } else {
        switch (format) {
        case DestFormat::I16:
            return {static_cast<f64>(std::numeric_limits<u16>::max()),
                    static_cast<f64>(std::numeric_limits<u16>::min())};
        case DestFormat::I32:
            return {static_cast<f64>(std::numeric_limits<u32>::max()),
                    static_cast<f64>(std::numeric_limits<u32>::min())};
        case DestFormat::I64:
            return {static_cast<f64>(std::numeric_limits<u64>::max()),
                    static_cast<f64>(std::numeric_limits<u64>::min())};
        default:
            break;
        }
    }
    throw NotImplementedException("Invalid destination format {}", format);
}

/// (swvm) @rounded converted, saturated. Metal's conversion of a value out of range is undefined (of a constant one, the
/// whole program from there on), and the last integer of 32 or 64 bits rounds up to the first past the range: @past.
IR::U32U64 Saturate(TranslatorVisitor& v, const IR::F32& rounded, size_t bitsize, bool is_signed, f64 max_bound,
                    f64 min_bound, const IR::U1& past) {
    const bool exact{max_bound < 65536.0};
    const f32 last{static_cast<f32>(max_bound)};
    const f32 limit{exact ? last : std::nextafter(last, 0.0f)};
    const IR::F32 clamped{v.ir.FPClamp(rounded, v.ir.Imm32(static_cast<f32>(min_bound)), v.ir.Imm32(limit))};
    const IR::U32U64 result{v.ir.ConvertFToI(bitsize, is_signed, clamped)};
    if (exact) {
        return result;
    }
    if (bitsize == 64) {
        const u64 most{is_signed ? u64{0x7fff'ffff'ffff'ffff} : ~u64{0}};
        return IR::U64{v.ir.Select(past, v.ir.Imm64(most), IR::U64{result})};
    }
    return IR::U32{v.ir.Select(past, v.ir.Imm32(is_signed ? 0x7fff'ffffU : ~0U), IR::U32{result})};
}

void TranslateF2I(TranslatorVisitor& v, u64 insn, const IR::F16F32F64& src_a) {
    // F2I is used to convert from a floating point value to an integer
    const F2I f2i{insn};
    if (f2i.dest_format == DestFormat::Invalid) {
        NoForm(v, "F2I to 8 bits");
        return;
    }

    const bool denorm_cares{f2i.src_format != SrcFormat::F16 && f2i.src_format != SrcFormat::F64 &&
                            f2i.dest_format != DestFormat::I64};
    IR::FmzMode fmz_mode{IR::FmzMode::DontCare};
    if (denorm_cares) {
        fmz_mode = f2i.ftz != 0 ? IR::FmzMode::FTZ : IR::FmzMode::None;
    }
    const IR::FpControl fp_control{
        .no_contraction = true,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = fmz_mode,
    };
    const IR::F16F32F64 op_a{v.ir.FPAbsNeg(src_a, f2i.abs != 0, f2i.neg != 0)};
    const IR::F16F32F64 rounded_value{[&] {
        switch (f2i.rounding) {
        case Rounding::Round:
            return v.ir.FPRoundEven(op_a, fp_control);
        case Rounding::Floor:
            return v.ir.FPFloor(op_a, fp_control);
        case Rounding::Ceil:
            return v.ir.FPCeil(op_a, fp_control);
        case Rounding::Trunc:
            return v.ir.FPTrunc(op_a, fp_control);
        default:
            throw NotImplementedException("Invalid F2I rounding {}", f2i.rounding.Value());
        }
    }()};
    const bool is_signed{f2i.is_signed != 0};
    const auto [max_bound, min_bound] = ClampBounds(f2i.dest_format, is_signed);

    const size_t bitsize{std::max<size_t>(32, BitSize(f2i.dest_format))};
    IR::U32U64 result;
    IR::U1 out_of_range; // unordered: of what is not a number too
    if (f2i.src_format == SrcFormat::F64) {
        // (swvm) Every bound but 64 bits' upper one is a double
        const f64 last{bitsize == 64 ? std::nextafter(max_bound, 0.0) : max_bound};
        const IR::F64 rounded{rounded_value};
        const IR::U1 past{v.ir.FPGreaterThanEqual(rounded, v.ir.Imm64(bitsize == 64 ? max_bound : max_bound + 1.0))};
        const IR::F64 clamped{v.ir.FPClamp(rounded, v.ir.Imm64(min_bound), v.ir.Imm64(last))};
        result = v.ir.ConvertFToI(bitsize, is_signed, clamped);
        if (bitsize == 64) {
            result = IR::U64{v.ir.Select(past, v.ir.Imm64(is_signed ? u64{0x7fff'ffff'ffff'ffff} : ~u64{0}), IR::U64{result})};
        }
        out_of_range = v.ir.LogicalOr(past, v.ir.FPLessThan(rounded, v.ir.Imm64(min_bound), {}, false));
    } else {
        const IR::F32 rounded{v.ir.FPConvert(32, rounded_value)};
        /* (The first integer past the range is a power of two: exact.) */
        const IR::U1 past{v.ir.FPGreaterThanEqual(rounded, v.ir.Imm32(static_cast<f32>(max_bound + 1.0)))};
        result = Saturate(v, rounded, bitsize, is_signed, max_bound, min_bound, past);
        out_of_range = v.ir.LogicalOr(past, v.ir.FPLessThan(rounded, v.ir.Imm32(static_cast<f32>(min_bound)), {}, false));
    }

    // (swvm) What is not a number, as measured: the top bit alone if either side has 64 bits, else 0
    const IR::U1 nan{v.ir.FPIsNan(op_a)};
    if (bitsize == 64) {
        result = IR::U64{v.ir.Select(nan, v.ir.Imm64(u64{0x8000'0000'0000'0000}), IR::U64{result})};
    } else if (f2i.src_format == SrcFormat::F64 && f2i.dest_format == DestFormat::I32) {
        result = IR::U32{v.ir.Select(nan, v.ir.Imm32(0x8000'0000U), IR::U32{result})};
    } else if (is_signed) {
        result = IR::U32{v.ir.Select(nan, v.ir.Imm32(0U), IR::U32{result})};
    }

    if (bitsize == 64) {
        v.L(f2i.dest_reg, IR::U64{result});
    } else {
        v.X(f2i.dest_reg, IR::U32{result});
    }
    if (f2i.cc == 0) {
        return;
    }
    // (swvm) As measured: O if past the range, as rounded, or not a number; S from the format's top bit
    if (bitsize == 64) {
        const IR::Value words{v.ir.UnpackUint2x32(IR::U64{result})};
        const IR::U32 low{v.ir.CompositeExtract(words, 0)};
        const IR::U32 high{v.ir.CompositeExtract(words, 1)};
        v.SetResultFlags(high);
        v.SetZFlag(v.ir.IEqual(v.ir.BitwiseOr(low, high), v.ir.Imm32(0)));
    } else {
        v.SetResultFlags(IR::U32{result});
        if (f2i.dest_format == DestFormat::I16) {
            v.SetSFlag(v.ir.INotEqual(v.ir.BitwiseAnd(IR::U32{result}, v.ir.Imm32(0x8000)), v.ir.Imm32(0)));
        }
    }
    v.SetOFlag(out_of_range);
}
} // Anonymous namespace

void TranslatorVisitor::F2I_reg(u64 insn) {
    union {
        u64 raw;
        F2I base;
        BitField<20, 8, IR::Reg> src_reg;
    } const f2i{insn};

    const IR::F16F32F64 op_a{[&]() -> IR::F16F32F64 {
        switch (f2i.base.src_format) {
        case SrcFormat::F16:
            return IR::F16{ir.CompositeExtract(ir.UnpackFloat2x16(X(f2i.src_reg)), f2i.base.half)};
        case SrcFormat::F32:
            return F(f2i.src_reg);
        case SrcFormat::F64:
            return ir.PackDouble2x32(ir.CompositeConstruct(X(f2i.src_reg), X(f2i.src_reg + 1)));
        default:
            throw NotImplementedException("Invalid F2I source format {}",
                                          f2i.base.src_format.Value());
        }
    }()};
    TranslateF2I(*this, insn, op_a);
}

void TranslatorVisitor::F2I_cbuf(u64 insn) {
    const F2I f2i{insn};
    const IR::F16F32F64 op_a{[&]() -> IR::F16F32F64 {
        switch (f2i.src_format) {
        case SrcFormat::F16:
            return IR::F16{ir.CompositeExtract(ir.UnpackFloat2x16(GetCbuf(insn)), f2i.half)};
        case SrcFormat::F32:
            return GetFloatCbuf(insn);
        case SrcFormat::F64:
            return GetDoubleCbuf(insn);
        default:
            throw NotImplementedException("Invalid F2I source format {}", f2i.src_format.Value());
        }
    }()};
    TranslateF2I(*this, insn, op_a);
}

void TranslatorVisitor::F2I_imm(u64 insn) {
    switch (F2I{insn}.src_format) {
    case SrcFormat::F32:
        return TranslateF2I(*this, insn, GetFloatImm20(insn));
    case SrcFormat::F64:
        return TranslateF2I(*this, insn, GetDoubleImm20(insn));
    default:
        throw NotImplementedException("F2I (imm) of format {}", F2I{insn}.src_format.Value());
    }
}

} // namespace Shader::Maxwell
