// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
void SHR(TranslatorVisitor& v, u64 insn, const IR::U32& shift) {
    union {
        u64 insn;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg_a;
        BitField<39, 1, u64> is_wrapped;
        BitField<40, 1, u64> brev;
        BitField<43, 2, u64> xmode; // (swvm) 2 .X, 3 .XHI
        BitField<47, 1, u64> cc;
        BitField<48, 1, u64> is_signed;
    } const shr{insn};

    if (shr.xmode == 1) {
        return NoForm(v, "SHR's X mode 1");
    }
    IR::U32 base{v.X(shr.src_reg_a)};
    if (shr.brev == 1) {
        base = v.ir.BitReverse(base);
    }
    IR::U32 result;
    const IR::U32 safe_shift = shr.is_wrapped == 0 ? shift : v.ir.BitwiseAnd(shift, v.ir.Imm32(31));
    if (shr.is_signed == 1) {
        result = IR::U32{v.ir.ShiftRightArithmetic(base, safe_shift)};
    } else {
        result = IR::U32{v.ir.ShiftRightLogical(base, safe_shift)};
    }

    if (shr.is_wrapped == 0) {
        const IR::U32 zero{v.ir.Imm32(0)};
        const IR::U32 safe_bits{v.ir.Imm32(32)};

        const IR::U1 is_negative{v.ir.ILessThan(base, zero, true)};
        const IR::U1 is_safe{v.ir.ILessThan(shift, safe_bits, false)};
        const IR::U32 clamped_value{
            shr.is_signed == 1 ? IR::U32{v.ir.Select(is_negative, v.ir.Imm32(-1), zero)} : zero};
        result = IR::U32{v.ir.Select(is_safe, result, clamped_value)};
    }
    v.X(shr.dest_reg, result);
    if (shr.cc != 0 && shr.xmode == 2) {
        // (swvm) The X modes change only the flags (tools/gputest/probes/ops_probe.py)
        SetFurtherFlags(v, result, false);
    } else if (shr.cc != 0) {
        const IR::U32 before{v.ir.ShiftRightLogical(base, IR::U32{v.ir.ISub(safe_shift, v.ir.Imm32(1))})};
        const IR::U1 last{v.ir.INotEqual(v.ir.BitwiseAnd(before, v.ir.Imm32(1)), v.ir.Imm32(0))};
        const IR::U1 top{shr.is_signed != 0 ? v.ir.Imm1(false) : v.ir.ILessThan(base, v.ir.Imm32(0), true)};
        const IR::U1 zero_flag{v.ir.GetZFlag()};
        const IR::U1 carry_flag{v.ir.GetCFlag()};
        SetShiftFlags(v, result, safe_shift, 32, last, top);
        if (shr.xmode == 3) {
            v.SetZFlag(v.ir.LogicalAnd(zero_flag, v.ir.IEqual(result, v.ir.Imm32(0))));
            v.SetCFlag(carry_flag);
        }
    }
}
} // Anonymous namespace

void TranslatorVisitor::SHR_reg(u64 insn) {
    SHR(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::SHR_cbuf(u64 insn) {
    SHR(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::SHR_imm(u64 insn) {
    SHR(*this, insn, GetImm20(insn));
}
} // namespace Shader::Maxwell
