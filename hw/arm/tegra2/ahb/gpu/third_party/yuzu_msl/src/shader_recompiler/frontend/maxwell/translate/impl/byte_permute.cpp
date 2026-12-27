// SPDX-License-Identifier: GPL-2.0-or-later

// (swvm) PRMT, measured on the console with tools/gputest/probes/ops_probe.py, and IDP, which it does not have

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class Mode : u64 {
    Index, // each byte of the result by a nibble: one of the 8 bytes, or its sign
    F4E,   // four bytes from the chosen one on
    B4E,   // the same backwards
    RPT,   // the chosen byte, four times
    ECL,   // the bytes before the chosen one become it
    ECR,   // the bytes after the chosen one become it
    RPT16, // the chosen half, twice
};

void PRMT(TranslatorVisitor& v, u64 insn, const IR::U32& selector, const IR::U32& high) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> low_reg;
        BitField<48, 4, Mode> mode;
    } const prmt{insn};

    if (prmt.mode > Mode::RPT16) {
        return NoForm(v, "PRMT of this mode");
    }
    auto& ir{v.ir};
    const IR::U32 low{v.X(prmt.low_reg)};
    const auto extract{[&](const IR::U32& word, const IR::U32& offset, u32 bits, bool is_signed = false) {
        return IR::U32{ir.BitFieldExtract(word, offset, ir.Imm32(bits), is_signed)};
    }};
    // The bit offset of byte @index, 0 to 3, of a word
    const auto offset_of{[&](const IR::U32& index) { return IR::U32{ir.ShiftLeftLogical(index, ir.Imm32(3))}; }};
    // Byte @index, 0 to 7, of the pair, 4 and up being those of @four_up
    const auto byte_of{[&](const IR::U32& index, const IR::U32& four_up, const IR::U32& first, bool is_signed = false) {
        const IR::U1 upper{ir.INotEqual(ir.BitwiseAnd(index, ir.Imm32(4)), ir.Imm32(0))};
        const IR::U32 word{ir.Select(upper, four_up, first)};
        return extract(word, offset_of(ir.BitwiseAnd(index, ir.Imm32(3))), 8, is_signed);
    }};
    const IR::U32 chosen{ir.BitwiseAnd(selector, ir.Imm32(3))};

    IR::U32 result{ir.Imm32(0)};
    for (u32 i = 0; i < 4; ++i) {
        const IR::U32 at{ir.Imm32(i)};
        const IR::U32 byte{[&]() -> IR::U32 {
            switch (prmt.mode) {
            case Mode::Index: {
                const IR::U32 index{extract(selector, ir.Imm32(i * 4), 3)};
                const IR::U32 sign_bit{extract(selector, ir.Imm32(i * 4 + 3), 1)};
                const IR::U32 value{byte_of(index, high, low, true)};
                return IR::U32{ir.Select(ir.INotEqual(sign_bit, ir.Imm32(0)),
                                         IR::U32{ir.ShiftRightArithmetic(value, ir.Imm32(31))}, value)};
            }
            case Mode::F4E:
                return byte_of(ir.IAdd(chosen, at), high, low);
            case Mode::B4E:
                return byte_of(IR::U32{ir.ISub(ir.IAdd(chosen, ir.Imm32(4)), at)}, low, high);
            case Mode::RPT:
                return extract(low, offset_of(chosen), 8);
            case Mode::ECL:
                return extract(low, offset_of(IR::U32{ir.UMax(chosen, at)}), 8);
            case Mode::ECR:
                return extract(low, offset_of(IR::U32{ir.UMin(chosen, at)}), 8);
            case Mode::RPT16:
                return extract(low, offset_of(ir.BitwiseOr(IR::U32{ir.ShiftLeftLogical(
                                                               ir.BitwiseAnd(chosen, ir.Imm32(1)), ir.Imm32(1))},
                                                           ir.Imm32(i & 1))), 8);
            }
            throw LogicError("Unreachable PRMT mode");
        }()};
        result = IR::U32{ir.BitFieldInsert(result, byte, ir.Imm32(i * 8), ir.Imm32(8))};
    }
    v.X(prmt.dest_reg, result);
}
} // Anonymous namespace

void TranslatorVisitor::PRMT_reg(u64 insn) {
    PRMT(*this, insn, GetReg20(insn), GetReg39(insn));
}

void TranslatorVisitor::PRMT_rc(u64 insn) {
    PRMT(*this, insn, GetReg39(insn), GetCbuf(insn));
}

void TranslatorVisitor::PRMT_cr(u64 insn) {
    PRMT(*this, insn, GetCbuf(insn), GetReg39(insn));
}

void TranslatorVisitor::PRMT_imm(u64 insn) {
    PRMT(*this, insn, GetImm20(insn), GetReg39(insn));
}

void TranslatorVisitor::IDP_reg(u64) {
    NoForm(*this, "IDP");
}

void TranslatorVisitor::IDP_imm(u64) {
    NoForm(*this, "IDP");
}

} // namespace Shader::Maxwell
