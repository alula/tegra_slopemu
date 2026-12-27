// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"

namespace Shader::Maxwell {
IR::U1 IntegerCompare(IR::IREmitter& ir, const IR::U32& operand_1, const IR::U32& operand_2,
                      CompareOp compare_op, bool is_signed) {
    switch (compare_op) {
    case CompareOp::False:
        return ir.Imm1(false);
    case CompareOp::LessThan:
        return ir.ILessThan(operand_1, operand_2, is_signed);
    case CompareOp::Equal:
        return ir.IEqual(operand_1, operand_2);
    case CompareOp::LessThanEqual:
        return ir.ILessThanEqual(operand_1, operand_2, is_signed);
    case CompareOp::GreaterThan:
        return ir.IGreaterThan(operand_1, operand_2, is_signed);
    case CompareOp::NotEqual:
        return ir.INotEqual(operand_1, operand_2);
    case CompareOp::GreaterThanEqual:
        return ir.IGreaterThanEqual(operand_1, operand_2, is_signed);
    case CompareOp::True:
        return ir.Imm1(true);
    default:
        throw NotImplementedException("Invalid compare op {}", compare_op);
    }
}

IR::U1 ExtendedIntegerCompare(IR::IREmitter& ir, const IR::U32& operand_1, const IR::U32& operand_2,
                              CompareOp compare_op, bool is_signed) {
    /* (swvm) The high words, after a subtraction of the low ones: its flags say how those compare. */
    const IR::U1 carry{ir.GetCFlag()};
    const IR::U32 difference{ir.IAdd(ir.IAdd(operand_1, ir.BitwiseNot(operand_2)),
                                     IR::U32{ir.Select(carry, ir.Imm32(1), ir.Imm32(0))})};
    const IR::U1 equal{ir.LogicalAnd(ir.IEqual(difference, ir.Imm32(0)), ir.GetZFlag())};
    const IR::U1 less{ir.LogicalOr(
        ir.ILessThan(operand_1, operand_2, is_signed),
        ir.LogicalAnd(ir.IEqual(operand_1, operand_2), ir.LogicalNot(carry)))};
    switch (compare_op) {
    case CompareOp::False:
        return ir.Imm1(false);
    case CompareOp::LessThan:
        return less;
    case CompareOp::Equal:
        return equal;
    case CompareOp::LessThanEqual:
        return ir.LogicalOr(less, equal);
    case CompareOp::GreaterThan:
        return ir.LogicalNot(ir.LogicalOr(less, equal));
    case CompareOp::NotEqual:
        return ir.LogicalNot(equal);
    case CompareOp::GreaterThanEqual:
        return ir.LogicalNot(less);
    case CompareOp::True:
        return ir.Imm1(true);
    default:
        throw NotImplementedException("Invalid compare op {}", compare_op);
    }
}

IntegerSum AddIntegers(IR::IREmitter& ir, const IR::U32& a, const IR::U32& b, const IR::U1& carry) {
    const IR::U32 sum{ir.IAdd(a, b)};
    const IR::U32 value{ir.IAdd(sum, IR::U32{ir.Select(carry, ir.Imm32(1), ir.Imm32(0))})};
    const IR::U32 signs{ir.BitwiseAnd(ir.BitwiseXor(a, value), ir.BitwiseXor(b, value))};
    return {
        .value = value,
        .carry = ir.LogicalOr(ir.ILessThan(sum, a, false), ir.ILessThan(value, sum, false)),
        .overflow = ir.ILessThan(signs, ir.Imm32(0), true),
    };
}

void SetSumFlags(TranslatorVisitor& v, const IntegerSum& sum, bool extended) {
    const IR::U1 zero{v.ir.IEqual(sum.value, v.ir.Imm32(0))};
    v.SetZFlag(extended ? v.ir.LogicalAnd(zero, v.ir.GetZFlag()) : zero);
    v.SetSFlag(v.ir.ILessThan(sum.value, v.ir.Imm32(0), true));
    v.SetCFlag(sum.carry);
    v.SetOFlag(sum.overflow);
}

void SetShiftFlags(TranslatorVisitor& v, const IR::U32& result, const IR::U32& shift, u32 bits, const IR::U1& last,
                   const IR::U1& overflow) {
    const IR::U1 some{v.ir.LogicalAnd(v.ir.INotEqual(shift, v.ir.Imm32(0)),
                                      v.ir.ILessThan(shift, v.ir.Imm32(bits), false))};
    v.SetResultFlags(result);
    v.SetCFlag(v.ir.LogicalAnd(some, last));
    v.SetOFlag(v.ir.LogicalAnd(v.ir.IEqual(shift, v.ir.Imm32(1)), overflow));
}

void SetFurtherFlags(TranslatorVisitor& v, const IR::U32& result, bool last) {
    v.SetZFlag(v.ir.LogicalAnd(v.ir.GetZFlag(), v.ir.IEqual(result, v.ir.Imm32(0))));
    if (last) {
        v.SetSFlag(v.ir.ILessThan(result, v.ir.Imm32(0), true));
    }
}

void NoForm(TranslatorVisitor& v, const std::string& what) {
    LOG_WARNING(Shader, "{} (none on the console): ends the invocation", what);
    v.ir.DemoteToHelperInvocation();
}

IR::U32 MultiplyHigh(IR::IREmitter& ir, const IR::U32& a, const IR::U32& b, bool a_signed, bool b_signed) {
    const IR::U32 half{ir.Imm32(16)};
    const auto low{[&](const IR::U32& x) { return ir.BitwiseAnd(x, ir.Imm32(0xffff)); }};
    const auto high{[&](const IR::U32& x) { return IR::U32{ir.ShiftRightLogical(x, half)}; }};
    // By halves; none of these sums overflows
    const IR::U32 middle_1{ir.IAdd(ir.IMul(high(a), low(b)), high(ir.IMul(low(a), low(b))))};
    const IR::U32 middle_2{ir.IAdd(ir.IMul(low(a), high(b)), low(middle_1))};
    IR::U32 result{ir.IAdd(ir.IMul(high(a), high(b)), ir.IAdd(high(middle_1), high(middle_2)))};
    // A negative operand was taken for one 2^32 larger
    const auto correct{[&](const IR::U32& x, const IR::U32& other) {
        const IR::U1 negative{ir.ILessThan(x, ir.Imm32(0), true)};
        result = ir.ISub(result, IR::U32{ir.Select(negative, other, ir.Imm32(0))});
    }};
    if (a_signed) {
        correct(a, b);
    }
    if (b_signed) {
        correct(b, a);
    }
    return result;
}

IR::U1 PredicateCombine(IR::IREmitter& ir, const IR::U1& predicate_1, const IR::U1& predicate_2,
                        BooleanOp bop) {
    switch (bop) {
    case BooleanOp::AND:
        return ir.LogicalAnd(predicate_1, predicate_2);
    case BooleanOp::OR:
        return ir.LogicalOr(predicate_1, predicate_2);
    case BooleanOp::XOR:
        return ir.LogicalXor(predicate_1, predicate_2);
    default:
        throw NotImplementedException("Invalid bop {}", bop);
    }
}

IR::U1 PredicateOperation(IR::IREmitter& ir, const IR::U32& result, PredicateOp op) {
    switch (op) {
    case PredicateOp::False:
        return ir.Imm1(false);
    case PredicateOp::True:
        return ir.Imm1(true);
    case PredicateOp::Zero:
        return ir.IEqual(result, ir.Imm32(0));
    case PredicateOp::NonZero:
        return ir.INotEqual(result, ir.Imm32(0));
    default:
        throw NotImplementedException("Invalid Predicate operation {}", op);
    }
}

bool IsCompareOpOrdered(FPCompareOp op) {
    switch (op) {
    case FPCompareOp::LTU:
    case FPCompareOp::EQU:
    case FPCompareOp::LEU:
    case FPCompareOp::GTU:
    case FPCompareOp::NEU:
    case FPCompareOp::GEU:
        return false;
    default:
        return true;
    }
}

IR::U1 FloatingPointCompare(IR::IREmitter& ir, const IR::F16F32F64& operand_1,
                            const IR::F16F32F64& operand_2, FPCompareOp compare_op,
                            IR::FpControl control) {
    const bool ordered{IsCompareOpOrdered(compare_op)};
    switch (compare_op) {
    case FPCompareOp::F:
        return ir.Imm1(false);
    case FPCompareOp::LT:
    case FPCompareOp::LTU:
        return ir.FPLessThan(operand_1, operand_2, control, ordered);
    case FPCompareOp::EQ:
    case FPCompareOp::EQU:
        return ir.FPEqual(operand_1, operand_2, control, ordered);
    case FPCompareOp::LE:
    case FPCompareOp::LEU:
        return ir.FPLessThanEqual(operand_1, operand_2, control, ordered);
    case FPCompareOp::GT:
    case FPCompareOp::GTU:
        return ir.FPGreaterThan(operand_1, operand_2, control, ordered);
    case FPCompareOp::NE:
    case FPCompareOp::NEU:
        return ir.FPNotEqual(operand_1, operand_2, control, ordered);
    case FPCompareOp::GE:
    case FPCompareOp::GEU:
        return ir.FPGreaterThanEqual(operand_1, operand_2, control, ordered);
    case FPCompareOp::NUM:
        return ir.FPOrdered(operand_1, operand_2);
    case FPCompareOp::Nan:
        return ir.FPUnordered(operand_1, operand_2);
    case FPCompareOp::T:
        return ir.Imm1(true);
    default:
        throw NotImplementedException("Invalid FP compare op {}", compare_op);
    }
}
} // namespace Shader::Maxwell
