// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class Shift : u64 {
    None,
    Right,
    Left,
};
enum class Half : u64 {
    All,
    Lower,
    Upper,
};

[[nodiscard]] IR::U32 IntegerHalf(IR::IREmitter& ir, const IR::U32& value, Half half) {
    constexpr bool is_signed{false};
    switch (half) {
    case Half::All:
        return value;
    case Half::Lower:
        return ir.BitFieldExtract(value, ir.Imm32(0), ir.Imm32(16), is_signed);
    case Half::Upper:
        return ir.BitFieldExtract(value, ir.Imm32(16), ir.Imm32(16), is_signed);
    }
    throw NotImplementedException("Invalid half");
}

/// (swvm) Two adders, a + b and that + c, as measured on the console (tools/gputest/probes/iadd3_lea_probe.py): a sign
/// inverts its operand and carries one into its adder. With .X the flags are the carries instead: the overflow flag the
/// first adder's, the carry flag the second's, where .CC leaves theirs. .RS shifts the first sum with its carry, which
/// then goes to no flag, and has the signs' carry with .X too. The console has no form with both a and b negated.
void IADD3(TranslatorVisitor& v, u64 insn, IR::U32 op_a, IR::U32 op_b, IR::U32 op_c,
           Shift shift = Shift::None) {
    union {
        u64 insn;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<47, 1, u64> cc;
        BitField<48, 1, u64> x;
        BitField<49, 1, u64> neg_c;
        BitField<50, 1, u64> neg_b;
        BitField<51, 1, u64> neg_a;
    } iadd3{insn};

    const bool x{iadd3.x != 0};
    const bool neg_ab{iadd3.neg_a != 0 || iadd3.neg_b != 0};
    if (iadd3.neg_a != 0 && iadd3.neg_b != 0) {
        return NoForm(v, "IADD3 of -a and -b");
    }
    if (shift == Shift::Left) {
        op_a = v.ir.ShiftLeftLogical(op_a, v.ir.Imm32(16));
        op_b = v.ir.ShiftLeftLogical(op_b, v.ir.Imm32(16));
    }
    const auto word{[&](const IR::U32& op, bool neg) { return neg ? IR::U32{v.ir.BitwiseNot(op)} : op; }};
    IntegerSum first{AddIntegers(v.ir, word(op_a, iadd3.neg_a != 0), word(op_b, iadd3.neg_b != 0),
                                 x && shift != Shift::Right ? v.ir.GetOFlag() : v.ir.Imm1(neg_ab))};
    if (shift == Shift::Right) {
        const IR::U32 upper{v.ir.Select(first.carry, v.ir.Imm32(0x10000), v.ir.Imm32(0))};
        first.value = v.ir.IAdd(v.ir.ShiftRightLogical(first.value, v.ir.Imm32(16)), upper);
        first.carry = v.ir.Imm1(false);
    }
    IntegerSum sum{AddIntegers(v.ir, first.value, word(op_c, iadd3.neg_c != 0),
                               x ? v.ir.GetCFlag() : v.ir.Imm1(iadd3.neg_c != 0))};
    if (iadd3.cc != 0) {
        sum.overflow = first.carry;
        SetSumFlags(v, sum, x);
    }
    v.X(iadd3.dest_reg, sum.value);
}
} // Anonymous namespace

void TranslatorVisitor::IADD3_reg(u64 insn) {
    union {
        u64 insn;
        BitField<37, 2, Shift> shift;
        BitField<35, 2, Half> half_a;
        BitField<33, 2, Half> half_b;
        BitField<31, 2, Half> half_c;
    } const iadd3{insn};

    const auto op_a{IntegerHalf(ir, GetReg8(insn), iadd3.half_a)};
    const auto op_b{IntegerHalf(ir, GetReg20(insn), iadd3.half_b)};
    const auto op_c{IntegerHalf(ir, GetReg39(insn), iadd3.half_c)};
    IADD3(*this, insn, op_a, op_b, op_c, iadd3.shift);
}

void TranslatorVisitor::IADD3_cbuf(u64 insn) {
    IADD3(*this, insn, GetReg8(insn), GetCbuf(insn), GetReg39(insn));
}

void TranslatorVisitor::IADD3_imm(u64 insn) {
    IADD3(*this, insn, GetReg8(insn), GetImm20(insn), GetReg39(insn));
}

} // namespace Shader::Maxwell
