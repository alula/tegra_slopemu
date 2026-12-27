// SPDX-License-Identifier: GPL-2.0-or-later

// (swvm) The video instructions: parts of two words, added, compared, shifted or multiplied exactly, then saturated and
// combined with a third word. Measured on the console with tools/gputest/probes/ops_probe.py.

#include <array>

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
/// An exact value in two's complement: a product of two words, its sign and a word more fit
struct Wide {
    IR::U32 low;
    IR::U32 high;
    IR::U32 top; // 0 or -1
};

struct Operand {
    IR::U32 value;
    bool is_signed;
};

/// What becomes of the exact value and the third operand
enum class Combine : u64 {
    MRG_16H, // the value's low half replaces a part of the third operand
    MRG_16L,
    MRG_8B0,
    MRG_8B2,
    ACC, // their sum
    MIN,
    MAX,
    None,
};

struct Result {
    IR::U32 value;
    IR::U1 carry;
    IR::U1 overflow;
};

constexpr u32 WHOLE_WORD{6};

IR::U32 SignOf(IR::IREmitter& ir, const IR::U32& value) {
    return IR::U32{ir.ShiftRightArithmetic(value, ir.Imm32(31))};
}

IR::U1 IsNegative(IR::IREmitter& ir, const IR::U32& value) {
    return ir.ILessThan(value, ir.Imm32(0), true);
}

Wide Extend(IR::IREmitter& ir, const Operand& operand) {
    const IR::U32 fill{operand.is_signed ? SignOf(ir, operand.value) : ir.Imm32(0)};
    return {operand.value, fill, fill};
}

Wide Invert(IR::IREmitter& ir, const Wide& a) {
    return {ir.BitwiseNot(a.low), ir.BitwiseNot(a.high), ir.BitwiseNot(a.top)};
}

/// a + b, and one more with @plus_one
Wide Add(IR::IREmitter& ir, const Wide& a, const Wide& b, bool plus_one = false) {
    const IntegerSum low{AddIntegers(ir, a.low, b.low, ir.Imm1(plus_one))};
    const IntegerSum high{AddIntegers(ir, a.high, b.high, low.carry)};
    return {low.value, high.value, AddIntegers(ir, a.top, b.top, high.carry).value};
}

Wide Subtract(IR::IREmitter& ir, const Wide& a, const Wide& b) {
    return Add(ir, a, Invert(ir, b), true);
}

Wide Choose(IR::IREmitter& ir, const IR::U1& condition, const Wide& a, const Wide& b) {
    return {IR::U32{ir.Select(condition, a.low, b.low)}, IR::U32{ir.Select(condition, a.high, b.high)},
            IR::U32{ir.Select(condition, a.top, b.top)}};
}

IR::U1 Fits(IR::IREmitter& ir, const Wide& a, bool is_signed) {
    const IR::U32 fill{is_signed ? SignOf(ir, a.low) : ir.Imm32(0)};
    return ir.LogicalAnd(ir.IEqual(a.high, fill), ir.IEqual(a.top, fill));
}

/// The nearest value of @bits bits, signed or not, in a word
IR::U32 Saturate(IR::IREmitter& ir, const Wide& a, u32 bits, bool is_signed) {
    const IR::U1 negative{IsNegative(ir, a.top)};
    const IR::U32 least{ir.Imm32(is_signed ? 0x80000000U : 0U)};
    const IR::U32 greatest{ir.Imm32(is_signed ? 0x7fffffffU : 0xffffffffU)};
    const IR::U32 limit{ir.Select(negative, least, greatest)};
    const IR::U32 word{ir.Select(Fits(ir, a, is_signed), a.low, limit)};
    if (bits == 32) {
        return word;
    }
    if (!is_signed) {
        return IR::U32{ir.UMin(word, ir.Imm32((1U << bits) - 1))};
    }
    const s32 half{1 << (bits - 1)};
    return IR::U32{ir.SMax(IR::U32{ir.SMin(word, ir.Imm32(half - 1))}, ir.Imm32(-half))};
}

Result Finish(IR::IREmitter& ir, const Wide& exact, const IR::U32& third, Combine combine, bool is_signed, bool saturate) {
    const bool half{combine == Combine::MRG_16H || combine == Combine::MRG_16L};
    const bool byte{combine == Combine::MRG_8B0 || combine == Combine::MRG_8B2};
    const IR::U32 value{saturate ? Saturate(ir, exact, half ? 16 : byte ? 8 : 32, is_signed) : exact.low};
    const IR::U1 clear{ir.Imm1(false)};
    const auto insert{[&](const IR::U32& base, const IR::U32& part, u32 offset, u32 bits) {
        return Result{IR::U32{ir.BitFieldInsert(base, part, ir.Imm32(offset), ir.Imm32(bits))}, clear, clear};
    }};
    switch (combine) {
    case Combine::MRG_16H:
        return insert(third, value, 16, 16);
    case Combine::MRG_16L:
        return insert(third, value, 0, 16);
    case Combine::MRG_8B0:
        return insert(third, value, 0, 8);
    case Combine::MRG_8B2:
        return insert(third, value, 16, 8);
    case Combine::ACC: {
        const IntegerSum sum{AddIntegers(ir, value, third, clear)};
        return {sum.value, sum.carry, sum.overflow};
    }
    case Combine::MIN:
        return {IR::U32{ir.IMin(value, third, is_signed)}, clear, clear};
    case Combine::MAX:
        return {IR::U32{ir.IMax(value, third, is_signed)}, clear, clear};
    case Combine::None:
        return {value, clear, clear};
    }
    throw LogicError("Unreachable video operation");
}

void Store(TranslatorVisitor& v, u64 insn, const Result& result) {
    v.X(static_cast<IR::Reg>(insn & 0xff), result.value);
    if ((insn >> 47 & 1) != 0) {
        v.SetResultFlags(result.value);
        v.SetCFlag(result.carry);
        v.SetOFlag(result.overflow);
    }
}

/// @select: byte 0 to 3, half 4 or 5, or the whole word (6)
Operand Part(TranslatorVisitor& v, const IR::U32& word, u32 select, bool is_signed) {
    if (select == WHOLE_WORD) {
        return {word, is_signed};
    }
    const u32 bits{select < 4 ? 8U : 16U};
    const u32 offset{select < 4 ? select * 8 : (select - 4) * 16};
    return {IR::U32{v.ir.BitFieldExtract(word, v.ir.Imm32(offset), v.ir.Imm32(bits), is_signed)}, is_signed};
}

union Fields {
    u64 raw;
    BitField<20, 16, u64> imm_b;
    BitField<28, 3, u64> select_b;
    BitField<36, 3, u64> select_a;
    BitField<48, 1, u64> is_a_signed;
    BitField<49, 1, u64> is_b_signed;
    BitField<50, 1, u64> is_b_reg;
    BitField<51, 3, Combine> combine;
    BitField<54, 1, u64> is_signed;
    BitField<55, 1, u64> saturate;
};

/// Whether the console has this instruction; if not it ends the invocation
bool HasForm(TranslatorVisitor& v, const Fields& fields) {
    if (fields.select_a != 7 && (fields.is_b_reg == 0 || fields.select_b != 7)) {
        return true;
    }
    NoForm(v, "a video instruction of this select");
    return false;
}

Operand PartA(TranslatorVisitor& v, const Fields& fields) {
    return Part(v, v.GetReg8(fields.raw), static_cast<u32>(fields.select_a), fields.is_a_signed != 0);
}

Operand PartB(TranslatorVisitor& v, const Fields& fields, bool is_signed) {
    if (fields.is_b_reg == 0) {
        return Part(v, v.ir.Imm32(static_cast<u32>(fields.imm_b)), 4, is_signed);
    }
    return Part(v, v.GetReg20(fields.raw), static_cast<u32>(fields.select_b), is_signed);
}

void StoreCombined(TranslatorVisitor& v, const Fields& fields, const Wide& exact) {
    Store(v, fields.raw, Finish(v.ir, exact, v.GetReg39(fields.raw), fields.combine, fields.is_signed != 0,
                                fields.saturate != 0));
}

struct Order {
    IR::U1 less;
    IR::U1 equal;
};

/// Of the exact values, whatever their signs
Order Compare(IR::IREmitter& ir, const Operand& a, const Operand& b) {
    const IR::U1 same{ir.IEqual(a.value, b.value)};
    if (a.is_signed == b.is_signed) {
        return {ir.ILessThan(a.value, b.value, a.is_signed), same};
    }
    // A negative one is less than any of the other sign
    const IR::U1 negative{IsNegative(ir, a.is_signed ? a.value : b.value)};
    const IR::U1 less{ir.ILessThan(a.value, b.value, false)};
    return {a.is_signed ? ir.LogicalOr(negative, less) : ir.LogicalAnd(ir.LogicalNot(negative), less),
            ir.LogicalAnd(ir.LogicalNot(negative), same)};
}

/// @test: false, <, ==, <=, >, !=, >=, true
IR::U1 Test(IR::IREmitter& ir, const Order& order, u32 test) {
    const bool inverted{test >= 4};
    const std::array<IR::U1, 4> tests{ir.Imm1(false), order.less, order.equal, ir.LogicalOr(order.less, order.equal)};
    // > is not <=, != not ==, >= not <, true not false
    const IR::U1 result{tests[inverted ? 7 - test : test]};
    return inverted ? ir.LogicalNot(result) : result;
}

void Shift(TranslatorVisitor& v, u64 insn, bool left) {
    const Fields fields{insn};
    if (!HasForm(v, fields)) {
        return;
    }
    auto& ir{v.ir};
    const Operand a{PartA(v, fields)};
    const IR::U32 count{PartB(v, fields, false).value};
    const bool wrap{fields.is_b_signed != 0};
    const IR::U32 shift{wrap ? ir.BitwiseAnd(count, ir.Imm32(31)) : IR::U32{ir.UMin(count, ir.Imm32(32))}};
    const Wide whole{Extend(ir, a)};
    const IR::U64 pair{ir.PackUint2x32(ir.CompositeConstruct(whole.low, whole.high))};
    if (!left) {
        const IR::Value words{ir.UnpackUint2x32(IR::U64{ir.ShiftRightLogical(pair, shift)})};
        return StoreCombined(v, fields, Extend(ir, {IR::U32{ir.CompositeExtract(words, 0)}, a.is_signed}));
    }
    // Two bits past the word are kept, the upper one the sign
    const IR::Value words{ir.UnpackUint2x32(IR::U64{ir.ShiftLeftLogical(pair, shift)})};
    const IR::U32 high{ir.BitFieldExtract(IR::U32{ir.CompositeExtract(words, 1)}, ir.Imm32(0), ir.Imm32(2), true)};
    StoreCombined(v, fields, {IR::U32{ir.CompositeExtract(words, 0)}, high, SignOf(ir, high)});
}
} // Anonymous namespace

void TranslatorVisitor::VADD(u64 insn) {
    const Fields fields{insn};
    if (!HasForm(*this, fields)) {
        return;
    }
    const Wide a{Extend(ir, PartA(*this, fields))};
    const Wide b{Extend(ir, PartB(*this, fields, fields.is_b_signed != 0))};
    switch (insn >> 56 & 3) {
    case 0:
        return StoreCombined(*this, fields, Add(ir, a, b));
    case 1:
        return StoreCombined(*this, fields, Subtract(ir, a, b));
    case 2:
        return StoreCombined(*this, fields, Subtract(ir, b, a));
    case 3: // .PO
        return StoreCombined(*this, fields, Add(ir, a, b, true));
    }
}

void TranslatorVisitor::VABSDIFF(u64 insn) {
    const Fields fields{insn};
    if (!HasForm(*this, fields)) {
        return;
    }
    const Wide a{Extend(ir, PartA(*this, fields))};
    const Wide b{Extend(ir, PartB(*this, fields, fields.is_b_signed != 0))};
    const Wide difference{Subtract(ir, a, b)};
    StoreCombined(*this, fields, Choose(ir, IsNegative(ir, difference.top), Subtract(ir, b, a), difference));
}

void TranslatorVisitor::VMNMX(u64 insn) {
    const Fields fields{insn};
    if (!HasForm(*this, fields)) {
        return;
    }
    const Operand a{PartA(*this, fields)};
    const Operand b{PartB(*this, fields, fields.is_b_signed != 0)};
    const bool greatest{(insn >> 56 & 1) != 0};
    const IR::U1 less{Compare(ir, a, b).less};
    StoreCombined(*this, fields, Choose(ir, greatest ? ir.LogicalNot(less) : less, Extend(ir, a), Extend(ir, b)));
}

void TranslatorVisitor::VSHL(u64 insn) {
    Shift(*this, insn, true);
}

void TranslatorVisitor::VSHR(u64 insn) {
    Shift(*this, insn, false);
}

void TranslatorVisitor::VSET(u64 insn) {
    const Fields fields{insn};
    if (!HasForm(*this, fields)) {
        return;
    }
    const Order order{Compare(ir, PartA(*this, fields), PartB(*this, fields, fields.is_b_signed != 0))};
    const IR::U1 test{Test(ir, order, static_cast<u32>(insn >> 54 & 7))};
    const Operand one{IR::U32{ir.Select(test, ir.Imm32(1), ir.Imm32(0))}, false};
    const Result result{Finish(ir, Extend(ir, one), GetReg39(insn), fields.combine, false, false)};
    Store(*this, insn, result);
    if ((insn >> 47 & 1) != 0 && fields.combine != Combine::ACC) {
        // The sign flag is the lowest bit's
        SetSFlag(ir.INotEqual(ir.BitwiseAnd(result.value, ir.Imm32(1)), ir.Imm32(0)));
    }
}

void TranslatorVisitor::VSETP(u64 insn) {
    union {
        u64 raw;
        BitField<0, 3, IR::Pred> dest_pred_b;
        BitField<3, 3, IR::Pred> dest_pred_a;
        BitField<39, 3, IR::Pred> bop_pred;
        BitField<42, 1, u64> neg_bop_pred;
        BitField<43, 2, u64> test_low;
        BitField<45, 2, BooleanOp> bop;
        BitField<47, 1, u64> test_high;
    } const vsetp{insn};

    const Fields fields{insn};
    if (!HasForm(*this, fields)) {
        return;
    }
    const Order order{Compare(ir, PartA(*this, fields), PartB(*this, fields, fields.is_b_signed != 0))};
    const IR::U1 test{Test(ir, order, static_cast<u32>(vsetp.test_low | vsetp.test_high << 2))};
    const IR::U1 bop_pred{ir.GetPred(vsetp.bop_pred, vsetp.neg_bop_pred != 0)};
    const IR::U1 result_a{PredicateCombine(ir, test, bop_pred, vsetp.bop)};
    const IR::U1 result_b{PredicateCombine(ir, ir.LogicalNot(test), bop_pred, vsetp.bop)};
    ir.SetPred(vsetp.dest_pred_a, result_a);
    ir.SetPred(vsetp.dest_pred_b, result_b);
}

void TranslatorVisitor::VMAD(u64 insn) {
    union {
        u64 raw;
        BitField<51, 2, u64> scale;
        BitField<53, 1, u64> neg_c;
        BitField<54, 1, u64> neg_product;
    } const vmad{insn};

    const Fields fields{insn};
    if (!HasForm(*this, fields)) {
        return;
    }
    if (vmad.scale == 3) {
        return NoForm(*this, "VMAD of this scale");
    }
    const Operand a{PartA(*this, fields)};
    const Operand b{PartB(*this, fields, fields.is_b_signed != 0)};
    const bool parts_signed{a.is_signed || b.is_signed};
    // Both signs together are .PO, which adds one
    const bool po{vmad.neg_c != 0 && vmad.neg_product != 0};
    const bool neg_c{vmad.neg_c != 0 && !po};
    const bool neg_product{vmad.neg_product != 0 && !po};
    const bool is_signed{parts_signed || neg_c || neg_product};

    const IR::U32 high{MultiplyHigh(ir, a.value, b.value, a.is_signed, b.is_signed)};
    const Wide product{ir.IMul(a.value, b.value), high, parts_signed ? SignOf(ir, high) : ir.Imm32(0)};
    const Wide addend{Extend(ir, {GetReg39(insn), parts_signed || neg_product})};
    Wide sum{neg_c         ? Subtract(ir, product, addend)
             : neg_product ? Subtract(ir, addend, product)
                           : Add(ir, product, addend, po)};
    if (vmad.scale != 0) {
        const u32 bits{vmad.scale == 1 ? 7U : 15U};
        const auto shifted{[&](const IR::U32& word, const IR::U32& above) {
            return ir.BitwiseOr(IR::U32{ir.ShiftRightLogical(word, ir.Imm32(bits))},
                                IR::U32{ir.ShiftLeftLogical(above, ir.Imm32(32 - bits))});
        }};
        sum = {shifted(sum.low, sum.high), shifted(sum.high, sum.top), sum.top};
    }
    const IR::U32 result{fields.saturate != 0 ? Saturate(ir, sum, 32, is_signed) : sum.low};
    Store(*this, insn, {result, ir.Imm1(false), ir.LogicalNot(Fits(ir, sum, is_signed))});
}

/// The absolute differences of four pairs of bytes, or with .ACC their sum with the third operand. The console takes the
/// lane mask, the selects it has and the result's sign and saturation for the same, whatever they are
void TranslatorVisitor::VABSDIFF4(u64 insn) {
    union {
        u64 raw;
        BitField<20, 8, u64> imm_b;
        BitField<28, 4, u64> select_b;
        BitField<32, 4, u64> select_a;
        BitField<48, 1, u64> is_a_signed;
        BitField<49, 1, u64> is_b_signed;
        BitField<50, 1, u64> saturate;
        BitField<53, 2, u64> reduce;
    } const vabsdiff4{insn};

    const bool is_imm{vabsdiff4.select_b == 15};
    if (vabsdiff4.select_a >= 14 || (vabsdiff4.select_b >= 11 && !is_imm) || vabsdiff4.reduce >= 2 ||
        (vabsdiff4.reduce == 1 && vabsdiff4.saturate != 0)) {
        return NoForm(*this, "VABSDIFF4 of this kind");
    }
    const IR::U32 src_a{GetReg8(insn)};
    const IR::U32 src_b{is_imm ? ir.Imm32(static_cast<u32>(vabsdiff4.imm_b) * 0x01010101U) : GetReg20(insn)};
    IR::U32 bytes{ir.Imm32(0)};
    IR::U32 total{ir.Imm32(0)};
    for (u32 i = 0; i < 4; ++i) {
        const IR::U32 a{Part(*this, src_a, i, vabsdiff4.is_a_signed != 0).value};
        const IR::U32 b{Part(*this, src_b, i, vabsdiff4.is_b_signed != 0).value};
        const IR::U32 difference{ir.IAbs(IR::U32{ir.ISub(a, b)})};
        bytes = IR::U32{ir.BitFieldInsert(bytes, difference, ir.Imm32(i * 8), ir.Imm32(8))};
        total = ir.IAdd(total, difference);
    }
    if (vabsdiff4.reduce == 0) {
        return Store(*this, insn, {bytes, ir.Imm1(false), ir.Imm1(false)});
    }
    const IntegerSum sum{AddIntegers(ir, total, GetReg39(insn), ir.Imm1(false))};
    Store(*this, insn, {sum.value, sum.carry, sum.overflow});
}

} // namespace Shader::Maxwell
