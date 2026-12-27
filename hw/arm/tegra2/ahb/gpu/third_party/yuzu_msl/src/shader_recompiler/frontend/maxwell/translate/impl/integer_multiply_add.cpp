// SPDX-License-Identifier: GPL-2.0-or-later

// (swvm) IMUL and IMAD of whole words, which compilers for the console avoid (they are slow: XMAD does it in parts)

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
struct Multiply {
    bool high; // the product's upper word
    bool a_signed;
    bool b_signed;
};

IR::U32 Product(TranslatorVisitor& v, const IR::U32& a, const IR::U32& b, Multiply mode) {
    return mode.high ? MultiplyHigh(v.ir, a, b, mode.a_signed, mode.b_signed) : v.ir.IMul(a, b);
}

void IMUL(TranslatorVisitor& v, u64 insn, const IR::U32& src_b, Multiply mode, bool cc) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg_a;
    } const imul{insn};

    const IR::U32 result{Product(v, v.X(imul.src_reg_a), src_b, mode)};
    v.X(imul.dest_reg, result);
    if (cc) {
        v.SetResultFlags(result);
    }
}

void IMUL(TranslatorVisitor& v, u64 insn, const IR::U32& src_b) {
    union {
        u64 raw;
        BitField<39, 1, u64> high;
        BitField<40, 1, u64> is_a_signed;
        BitField<41, 1, u64> is_b_signed;
        BitField<47, 1, u64> cc;
    } const imul{insn};

    IMUL(v, insn, src_b, {imul.high != 0, imul.is_a_signed != 0, imul.is_b_signed != 0}, imul.cc != 0);
}

/// The two signs are bits of their own: the product's and the addend's; both together are .PO, which adds one.
/// One adder does it all, as measured on the console (tools/gputest/probes/imad_probe.py): a sign inverts its word (of
/// the product, the half that .HI chose) and carries one in, or the carry flag with .X. .SAT takes the limits of the
/// exact sum; its zero and sign flags are the result's, carry and overflow the adder's. The console has no .X with .PO,
/// and .SAT only of a .HI whose operands are both signed.
void IMAD(TranslatorVisitor& v, u64 insn, const IR::U32& src_b, const IR::U32& src_c, Multiply mode, bool neg_product,
          bool neg_c, bool x, bool sat, bool cc) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg_a;
    } const imad{insn};

    const bool po{neg_product && neg_c};
    if (x && po) {
        return NoForm(v, "IMAD.X.PO");
    }
    if (sat && !(mode.high && mode.a_signed && mode.b_signed)) {
        return NoForm(v, "IMAD.SAT but for a signed .HI");
    }
    const IR::U32 product{Product(v, v.X(imad.src_reg_a), src_b, mode)};
    const IR::U32 op_product{neg_product && !po ? v.ir.BitwiseNot(product) : product};
    const IR::U32 op_c{neg_c && !po ? v.ir.BitwiseNot(src_c) : src_c};
    IntegerSum sum{
        AddIntegers(v.ir, op_product, op_c, x ? v.ir.GetCFlag() : v.ir.Imm1(neg_product || neg_c))};
    if (sat) {
        const IR::U1 wrapped_negative{v.ir.ILessThan(sum.value, v.ir.Imm32(0), true)};
        const IR::U32 limit{v.ir.Select(wrapped_negative, v.ir.Imm32(0x7fffffff), v.ir.Imm32(0x80000000))};
        sum.value = IR::U32{v.ir.Select(sum.overflow, limit, sum.value)};
    }
    v.X(imad.dest_reg, sum.value);
    if (cc) {
        SetSumFlags(v, sum, x);
    }
}

/// Bit 51 is the addend's sign and bit 52 the product's, as on the console (imad_probe.py), and as Ryujinx and uam have
/// it; NAK has them the other way around
void IMAD(TranslatorVisitor& v, u64 insn, const IR::U32& src_b, const IR::U32& src_c) {
    union {
        u64 raw;
        BitField<47, 1, u64> cc;
        BitField<48, 1, u64> is_a_signed;
        BitField<49, 1, u64> x;
        BitField<50, 1, u64> sat;
        BitField<51, 1, u64> neg_c;
        BitField<52, 1, u64> neg_product;
        BitField<53, 1, u64> is_b_signed;
        BitField<54, 1, u64> high;
    } const imad{insn};

    IMAD(v, insn, src_b, src_c, {imad.high != 0, imad.is_a_signed != 0, imad.is_b_signed != 0},
         imad.neg_product != 0, imad.neg_c != 0, imad.x != 0, imad.sat != 0, imad.cc != 0);
}

/// IMADSP takes parts of its operands, @a_part, @b_part and @c_part; with 3 for the addend's (.SD) all the parts come
/// from the top bits of b. Measured with tools/gputest/probes/ops_probe.py.
void IMADSP(TranslatorVisitor& v, u64 insn, const IR::U32& src_b, const IR::U32& src_c, u32 b_part) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg_a;
        BitField<47, 1, u64> cc;
        BitField<48, 1, u64> is_a_signed;
        BitField<49, 2, u64> a_part; // the word, its low 24 bits, its low half, its high half
        BitField<51, 2, u64> c_part; // the word, its low 24 bits, its low half
    } const imadsp{insn};

    const auto low{[&](const IR::U32& value, u32 bits, bool is_signed) {
        return IR::U32{v.ir.BitFieldExtract(value, v.ir.Imm32(0), v.ir.Imm32(bits), is_signed)};
    }};
    const IR::U32 src_a{v.X(imadsp.src_reg_a)};
    IR::U32 op_a;
    IR::U32 op_b;
    IR::U32 op_c;
    bool a_signed{imadsp.is_a_signed != 0};
    bool b_signed{(b_part & 1) != 0};
    if (imadsp.c_part == 3) {
        a_signed = false;
        b_signed = false;
        const auto pick{[&](u32 bit, const IR::U32& if_set, const IR::U32& if_clear) {
            const IR::U32 test{v.ir.BitwiseAnd(src_b, v.ir.Imm32(1U << bit))};
            return IR::U32{v.ir.Select(v.ir.INotEqual(test, v.ir.Imm32(0)), if_set, if_clear)};
        }};
        op_a = pick(31, pick(30, v.ir.ShiftRightLogical(src_a, v.ir.Imm32(16)), low(src_a, 16, false)),
                    pick(30, low(src_a, 24, false), src_a));
        op_b = pick(28, low(src_b, 24, false), low(src_b, 16, false));
        op_c = pick(27, pick(26, src_c, low(src_c, 16, false)), pick(26, low(src_c, 24, false), src_c));
    } else {
        const bool c_signed{a_signed || b_signed};
        op_a = imadsp.a_part == 0   ? src_a
               : imadsp.a_part == 3 ? IR::U32{v.ir.BitFieldExtract(src_a, v.ir.Imm32(16), v.ir.Imm32(16), a_signed)}
                                    : low(src_a, imadsp.a_part == 1 ? 24 : 16, a_signed);
        op_b = low(src_b, (b_part & 2) != 0 ? 24 : 16, b_signed);
        op_c = imadsp.c_part == 0 ? src_c : low(src_c, imadsp.c_part == 1 ? 24 : 16, c_signed);
    }
    const IR::U32 product{v.ir.IMul(op_a, op_b)};
    IntegerSum sum{AddIntegers(v.ir, product, op_c, v.ir.Imm1(false))};
    v.X(imadsp.dest_reg, sum.value);
    if (imadsp.cc == 0) {
        return;
    }
    // The overflow flag is set where the exact sum does not fit a word; the carry flag never is
    const bool is_signed{a_signed || b_signed};
    const auto sign{[&](const IR::U32& word) {
        return is_signed ? IR::U32{v.ir.ShiftRightArithmetic(word, v.ir.Imm32(31))} : v.ir.Imm32(0);
    }};
    const IR::U32 upper{AddIntegers(v.ir, MultiplyHigh(v.ir, op_a, op_b, a_signed, b_signed), sign(op_c), sum.carry).value};
    sum.overflow = v.ir.INotEqual(upper, sign(sum.value));
    sum.carry = v.ir.Imm1(false);
    SetSumFlags(v, sum, false);
}
} // Anonymous namespace

void TranslatorVisitor::IMUL_reg(u64 insn) {
    IMUL(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::IMUL_cbuf(u64 insn) {
    IMUL(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::IMUL_imm(u64 insn) {
    IMUL(*this, insn, GetImm20(insn));
}

void TranslatorVisitor::IMUL32I(u64 insn) {
    union {
        u64 raw;
        BitField<52, 1, u64> cc;
        BitField<53, 1, u64> high;
        BitField<54, 1, u64> is_a_signed;
        BitField<55, 1, u64> is_b_signed;
    } const imul{insn};

    IMUL(*this, insn, GetImm32(insn), {imul.high != 0, imul.is_a_signed != 0, imul.is_b_signed != 0},
         imul.cc != 0);
}

void TranslatorVisitor::IMAD_reg(u64 insn) {
    IMAD(*this, insn, GetReg20(insn), GetReg39(insn));
}

void TranslatorVisitor::IMAD_rc(u64 insn) {
    IMAD(*this, insn, GetReg39(insn), GetCbuf(insn));
}

void TranslatorVisitor::IMAD_cr(u64 insn) {
    IMAD(*this, insn, GetCbuf(insn), GetReg39(insn));
}

void TranslatorVisitor::IMAD_imm(u64 insn) {
    IMAD(*this, insn, GetImm20(insn), GetReg39(insn));
}

void TranslatorVisitor::IMAD32I(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> src_c; // the destination
        BitField<52, 1, u64> cc;
        BitField<53, 1, u64> high;
        BitField<54, 1, u64> is_a_signed;
        BitField<55, 1, u64> neg_c;
        BitField<56, 1, u64> neg_product;
        BitField<57, 1, u64> is_b_signed;
    } const imad{insn};

    IMAD(*this, insn, GetImm32(insn), X(imad.src_c),
         {imad.high != 0, imad.is_a_signed != 0, imad.is_b_signed != 0}, imad.neg_product != 0, imad.neg_c != 0, false,
         false, imad.cc != 0);
}

void TranslatorVisitor::IMADSP_reg(u64 insn) {
    IMADSP(*this, insn, GetReg20(insn), GetReg39(insn), static_cast<u32>(insn >> 53) & 3);
}

void TranslatorVisitor::IMADSP_rc(u64 insn) {
    IMADSP(*this, insn, GetReg39(insn), GetCbuf(insn), static_cast<u32>(insn >> 53) & 3);
}

void TranslatorVisitor::IMADSP_cr(u64 insn) {
    IMADSP(*this, insn, GetCbuf(insn), GetReg39(insn), static_cast<u32>(insn >> 53) & 3);
}

void TranslatorVisitor::IMADSP_imm(u64 insn) {
    IMADSP(*this, insn, GetImm20(insn), GetReg39(insn), static_cast<u32>(insn >> 53) & 3);
}

} // namespace Shader::Maxwell
