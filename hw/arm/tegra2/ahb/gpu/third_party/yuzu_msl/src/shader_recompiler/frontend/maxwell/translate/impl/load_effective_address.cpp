// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
/// (swvm) base + @scaled, or with @neg base - @scaled, as measured with gputest's iadd3_lea_probe: the sign inverts the
/// scaled word and carries one in, or with @x the carry flag. .CC always sets the overflow flag, but after a .HI.X
/// (@keep_overflow) with a result of 0, which keeps it.
void StoreSum(TranslatorVisitor& v, IR::Reg dest_reg, const IR::U32& base, const IR::U32& scaled, bool neg, bool x,
              bool cc, bool keep_overflow) {
    const IR::U32 op{neg ? v.ir.BitwiseNot(scaled) : scaled};
    IntegerSum sum{AddIntegers(v.ir, op, base, x ? v.ir.GetCFlag() : v.ir.Imm1(neg))};
    if (cc) {
        sum.overflow = keep_overflow
                           ? v.ir.LogicalOr(v.ir.GetOFlag(), v.ir.INotEqual(sum.value, v.ir.Imm32(0)))
                           : v.ir.Imm1(true);
        SetSumFlags(v, sum, x);
    }
    v.X(dest_reg, sum.value);
}

void LEA_hi(TranslatorVisitor& v, u64 insn, const IR::U32& base, IR::U32 offset_hi, u64 scale,
            bool neg, bool x) {
    union {
        u64 insn;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> offset_lo_reg;
        BitField<47, 1, u64> cc;
        // (swvm) Bits 48 to 50 name a predicate, which the console never writes (tools/gputest/probes/ops_probe.py)
    } const lea{insn};

    const IR::U32 offset_lo{v.X(lea.offset_lo_reg)};
    const IR::U64 packed_offset{v.ir.PackUint2x32(v.ir.CompositeConstruct(offset_lo, offset_hi))};
    const IR::U64 scaled{v.ir.ShiftLeftLogical(packed_offset, v.ir.Imm32(static_cast<u32>(scale)))};
    StoreSum(v, lea.dest_reg, base, IR::U32{v.ir.CompositeExtract(v.ir.UnpackUint2x32(scaled), 1)}, neg, x,
             lea.cc != 0, true);
}

void LEA_lo(TranslatorVisitor& v, u64 insn, const IR::U32& base) {
    union {
        u64 insn;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> offset_lo_reg;
        BitField<39, 5, u64> scale;
        BitField<45, 1, u64> neg;
        BitField<46, 1, u64> x;
        BitField<47, 1, u64> cc;
    } const lea{insn};
    const IR::U32 scaled{v.ir.ShiftLeftLogical(v.X(lea.offset_lo_reg), v.ir.Imm32(static_cast<u32>(lea.scale)))};
    StoreSum(v, lea.dest_reg, base, scaled, lea.neg != 0, lea.x != 0, lea.cc != 0, false);
}
} // Anonymous namespace

void TranslatorVisitor::LEA_hi_reg(u64 insn) {
    union {
        u64 insn;
        BitField<28, 5, u64> scale;
        BitField<37, 1, u64> neg;
        BitField<38, 1, u64> x;
    } const lea{insn};

    LEA_hi(*this, insn, GetReg20(insn), GetReg39(insn), lea.scale, lea.neg != 0, lea.x != 0);
}

void TranslatorVisitor::LEA_hi_cbuf(u64 insn) {
    union {
        u64 insn;
        BitField<51, 5, u64> scale;
        BitField<56, 1, u64> neg;
        BitField<57, 1, u64> x;
    } const lea{insn};

    LEA_hi(*this, insn, GetCbuf(insn), GetReg39(insn), lea.scale, lea.neg != 0, lea.x != 0);
}

void TranslatorVisitor::LEA_lo_reg(u64 insn) {
    LEA_lo(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::LEA_lo_cbuf(u64 insn) {
    LEA_lo(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::LEA_lo_imm(u64 insn) {
    LEA_lo(*this, insn, GetImm20(insn));
}

} // namespace Shader::Maxwell
