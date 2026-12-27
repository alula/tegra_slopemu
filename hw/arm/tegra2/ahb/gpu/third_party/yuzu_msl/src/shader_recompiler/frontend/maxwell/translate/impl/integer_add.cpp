// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
void IADD(TranslatorVisitor& v, u64 insn, IR::U32 op_b, bool neg_a, bool neg_b, bool sat, bool x,
          bool cc) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_a;
    } const iadd{insn};

    // Both signs are .PO, which adds one to the sum; with .X each inverts its operand
    const bool po{neg_a && neg_b && !x};
    const IR::U32 op_a{v.X(iadd.src_a)};
    const auto inverted{[&](const IR::U32& op, bool neg) { return neg && !po ? v.ir.BitwiseNot(op) : op; }};
    const auto negated{[&](const IR::U32& op, bool neg) { return neg && !po ? IR::U32{v.ir.INeg(op)} : op; }};

    IR::U32 result;
    if (x) {
        const IR::U32 carry{v.ir.Select(v.ir.GetCFlag(), v.ir.Imm32(1), v.ir.Imm32(0))};
        result = v.ir.IAdd(v.ir.IAdd(inverted(op_a, neg_a), inverted(op_b, neg_b)), carry);
    } else {
        result = v.ir.IAdd(negated(op_a, neg_a), negated(op_b, neg_b));
        if (po) {
            result = v.ir.IAdd(result, v.ir.Imm32(1));
        }
    }
    IR::U1 carry_out;
    IR::U1 overflow;
    if (x || neg_a || neg_b || sat) {
        const IR::U1 carry_in{x ? v.ir.GetCFlag() : v.ir.Imm1(neg_a || neg_b)};
        const IntegerSum sum{AddIntegers(v.ir, inverted(op_a, neg_a), inverted(op_b, neg_b), carry_in)};
        carry_out = sum.carry;
        overflow = sum.overflow;
        if (sat) {
            // An overflow's operands have the same sign, the one of the exact sum
            const IR::U1 negative{v.ir.ILessThan(inverted(op_a, neg_a), v.ir.Imm32(0), true)};
            const IR::U32 limit{v.ir.Select(negative, v.ir.Imm32(0x80000000U), v.ir.Imm32(0x7fffffffU))};
            result = IR::U32{v.ir.Select(overflow, limit, result)};
        }
    } else if (cc) {
        carry_out = v.ir.GetCarryFromOp(result);
        overflow = v.ir.GetOverflowFromOp(result);
    }
    if (cc) {
        // With .X the zero flag is that of all words so far
        const IR::U1 zero{v.ir.IEqual(result, v.ir.Imm32(0))};
        v.SetZFlag(x ? v.ir.LogicalAnd(zero, v.ir.GetZFlag()) : zero);
        v.SetSFlag(v.ir.ILessThan(result, v.ir.Imm32(0), true));
        v.SetCFlag(carry_out);
        v.SetOFlag(overflow);
    }
    // Store result
    v.X(iadd.dest_reg, result);
}

void IADD(TranslatorVisitor& v, u64 insn, const IR::U32& op_b) {
    union {
        u64 insn;
        BitField<43, 1, u64> x;
        BitField<47, 1, u64> cc;
        BitField<48, 1, u64> neg_b;
        BitField<49, 1, u64> neg_a;
        BitField<50, 1, u64> sat;
    } const iadd{insn};

    IADD(v, insn, op_b, iadd.neg_a != 0, iadd.neg_b != 0, iadd.sat != 0, iadd.x != 0, iadd.cc != 0);
}
} // Anonymous namespace

void TranslatorVisitor::IADD_reg(u64 insn) {
    IADD(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::IADD_cbuf(u64 insn) {
    IADD(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::IADD_imm(u64 insn) {
    IADD(*this, insn, GetImm20(insn));
}

void TranslatorVisitor::IADD32I(u64 insn) {
    union {
        u64 raw;
        BitField<52, 1, u64> cc;
        BitField<53, 1, u64> x;
        BitField<54, 1, u64> sat;
        BitField<55, 1, u64> neg_b; // (swvm) measured with tools/gputest/probes/ops_probe.py
        BitField<56, 1, u64> neg_a;
    } const iadd32i{insn};

    if (iadd32i.neg_a != 0 && iadd32i.neg_b != 0 && iadd32i.x != 0) {
        return NoForm(*this, "IADD32I.X.PO");
    }
    IADD(*this, insn, GetImm32(insn), iadd32i.neg_a != 0, iadd32i.neg_b != 0, iadd32i.sat != 0, iadd32i.x != 0,
         iadd32i.cc != 0);
}

} // namespace Shader::Maxwell
