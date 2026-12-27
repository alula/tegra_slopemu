// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
[[nodiscard]] IR::U1 IntegerCompare(IR::IREmitter& ir, const IR::U32& operand_1,
                                    const IR::U32& operand_2, CompareOp compare_op, bool is_signed);

[[nodiscard]] IR::U1 ExtendedIntegerCompare(IR::IREmitter& ir, const IR::U32& operand_1,
                                            const IR::U32& operand_2, CompareOp compare_op,
                                            bool is_signed);

/// (swvm) a + b + carry as the hardware's adder gives it: a - b is a + ~b with a carry of 1 (no borrow is a carry, b = 0
/// too), and with .X, which adds the carry flag, the sign of an operand only inverts its bits
struct IntegerSum {
    IR::U32 value;
    IR::U1 carry;
    IR::U1 overflow;
};
[[nodiscard]] IntegerSum AddIntegers(IR::IREmitter& ir, const IR::U32& a, const IR::U32& b,
                                     const IR::U1& carry);

/// (swvm) .CC of a sum: with .X (@extended) the zero flag is that of all words so far
void SetSumFlags(TranslatorVisitor& v, const IntegerSum& sum, bool extended);

/// (swvm) .CC of a shift by @shift: the carry is the last bit shifted out (@last), none for a shift by 0 or by all
/// @bits; the overflow is @overflow after a shift by one, else none
void SetShiftFlags(TranslatorVisitor& v, const IR::U32& result, const IR::U32& shift, u32 bits, const IR::U1& last,
                   const IR::U1& overflow);

/// (swvm) .CC of an instruction on a further word of a larger value: the zero flag is that of all words so far, the
/// other flags stay, but for the sign flag where this is the last word (@last)
void SetFurtherFlags(TranslatorVisitor& v, const IR::U32& result, bool last);

/// (swvm) An encoding the console has no form for ends the invocation there: its stores before land, those after do not,
/// nor a fragment's outputs; a vertex keeps the outputs written before (measured with gputest's image_atomic_probe,
/// imad_probe and gaps_probe, of fragment, vertex and compute programs; the other stages are taken as the same).
void NoForm(TranslatorVisitor& v, const std::string& what);

/// (swvm) The upper 32 bits of a * b
[[nodiscard]] IR::U32 MultiplyHigh(IR::IREmitter& ir, const IR::U32& a, const IR::U32& b, bool a_signed,
                                   bool b_signed);

[[nodiscard]] IR::U1 PredicateCombine(IR::IREmitter& ir, const IR::U1& predicate_1,
                                      const IR::U1& predicate_2, BooleanOp bop);

[[nodiscard]] IR::U1 PredicateOperation(IR::IREmitter& ir, const IR::U32& result, PredicateOp op);

[[nodiscard]] bool IsCompareOpOrdered(FPCompareOp op);

[[nodiscard]] IR::U1 FloatingPointCompare(IR::IREmitter& ir, const IR::F16F32F64& operand_1,
                                          const IR::F16F32F64& operand_2, FPCompareOp compare_op,
                                          IR::FpControl control = {});
} // namespace Shader::Maxwell
