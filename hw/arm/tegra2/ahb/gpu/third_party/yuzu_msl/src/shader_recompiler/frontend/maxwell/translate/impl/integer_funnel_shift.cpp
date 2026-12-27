// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
// (swvm) The word of the 64-bit result, and whose flags it takes; measured with tools/gputest/probes/ops_probe.py
enum class XMode : u64 {
    None, // the low word to the right, the high one to the left
    HI,   // the high word (right only)
    X,    // as None, a further word
    XHI,  // the high word, the last of more words (right only)
};

enum class MaxShift : u64 {
    U32,
    Undefined,
    U64,
    S64,
};

IR::U64 PackedShift(IR::IREmitter& ir, const IR::U64& packed_int, const IR::U32& safe_shift,
                    bool right_shift, bool is_signed) {
    if (right_shift && is_signed) {
        // (swvm) By 63 is as good as by 64, which the host takes for 0
        return ir.ShiftRightArithmetic(packed_int, ir.UMin(safe_shift, ir.Imm32(63)));
    }
    const IR::U64 shifted{right_shift ? ir.ShiftRightLogical(packed_int, safe_shift)
                                      : ir.ShiftLeftLogical(packed_int, safe_shift)};
    return IR::U64{ir.Select(ir.IEqual(safe_shift, ir.Imm32(64)), ir.Imm64(u64{0}), shifted)};
}

void SHF(TranslatorVisitor& v, u64 insn, const IR::U32& shift, const IR::U32& high_bits,
         bool right_shift) {
    union {
        u64 insn;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> lo_bits_reg;
        BitField<37, 2, MaxShift> max_shift;
        BitField<47, 1, u64> cc;
        BitField<48, 2, XMode> x_mode;
        BitField<50, 1, u64> wrap;
    } const shf{insn};

    const bool high{shf.x_mode == XMode::HI || shf.x_mode == XMode::XHI};
    if (shf.max_shift == MaxShift::Undefined || (high && !right_shift)) {
        return NoForm(v, "SHF of this type or X mode");
    }
    const IR::U32 low_bits{v.X(shf.lo_bits_reg)};
    const IR::U64 packed_int{v.ir.PackUint2x32(v.ir.CompositeConstruct(low_bits, high_bits))};
    const IR::U32 max_shift{shf.max_shift == MaxShift::U32 ? v.ir.Imm32(32) : v.ir.Imm32(64)};
    const IR::U32 safe_shift{shf.wrap != 0
                                 ? v.ir.BitwiseAnd(shift, v.ir.ISub(max_shift, v.ir.Imm32(1)))
                                 : v.ir.UMin(shift, max_shift)};

    const bool is_signed{shf.max_shift == MaxShift::S64};
    const IR::U64 shifted_value{PackedShift(v.ir, packed_int, safe_shift, right_shift, is_signed)};
    const IR::Value unpacked_value{v.ir.UnpackUint2x32(shifted_value)};

    const IR::U32 result{v.ir.CompositeExtract(unpacked_value, right_shift && !high ? 0 : 1)};
    v.X(shf.dest_reg, result);
    if (shf.cc == 0) {
        return;
    }
    if (shf.x_mode == XMode::X) {
        SetFurtherFlags(v, result, false);
    } else if (shf.x_mode == XMode::XHI) {
        SetFurtherFlags(v, result, true);
        v.SetOFlag(v.ir.Imm1(false));
    } else {
        const IR::U32 zero{v.ir.Imm32(0)};
        const IR::U32 less{v.ir.ISub(safe_shift, v.ir.Imm32(1))};
        // .HI: the last bit out of the high word, by itself
        const IR::U32 above{is_signed ? IR::U32{v.ir.ShiftRightArithmetic(high_bits, v.ir.Imm32(31))} : zero};
        const IR::U64 source{high ? v.ir.PackUint2x32(v.ir.CompositeConstruct(high_bits, above)) : packed_int};
        const IR::U64 before{right_shift ? v.ir.ShiftRightLogical(source, less)
                                         : v.ir.ShiftLeftLogical(source, less)};
        const IR::U32 word{v.ir.CompositeExtract(v.ir.UnpackUint2x32(before), right_shift ? 0 : 1)};
        const IR::U1 last{right_shift ? v.ir.INotEqual(v.ir.BitwiseAnd(word, v.ir.Imm32(1)), zero)
                                      : v.ir.ILessThan(word, zero, true)};
        // After a shift by one: to the right the high word's sign, to the left a change of the low word's
        const IR::U32 signs{right_shift ? high_bits
                                        : IR::U32{v.ir.BitwiseXor(low_bits, v.ir.ShiftLeftLogical(low_bits, v.ir.Imm32(1)))}};
        const IR::U1 top{is_signed || high ? v.ir.Imm1(false) : v.ir.ILessThan(signs, zero, true)};
        SetShiftFlags(v, result, safe_shift, shf.max_shift == MaxShift::U32 ? 32 : 64, last, top);
    }
}

/// (swvm) Six bits only: the type is among those above them
IR::U32 ShiftImmediate(IR::IREmitter& ir, u64 insn) {
    return ir.Imm32(static_cast<u32>((insn >> 20) & 0x3f));
}
} // Anonymous namespace

void TranslatorVisitor::SHF_l_reg(u64 insn) {
    SHF(*this, insn, GetReg20(insn), GetReg39(insn), false);
}

void TranslatorVisitor::SHF_l_imm(u64 insn) {
    SHF(*this, insn, ShiftImmediate(ir, insn), GetReg39(insn), false);
}

void TranslatorVisitor::SHF_r_reg(u64 insn) {
    SHF(*this, insn, GetReg20(insn), GetReg39(insn), true);
}

void TranslatorVisitor::SHF_r_imm(u64 insn) {
    SHF(*this, insn, ShiftImmediate(ir, insn), GetReg39(insn), true);
}

} // namespace Shader::Maxwell
