// SPDX-License-Identifier: GPL-2.0-or-later

// (swvm) FCHK: whether a / b needs more than the fast path, a product with b's reciprocal; measured on the console with
// tools/gputest/probes/ops_probe.py

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
/// Only the exponents count. The console takes any value of the mode field for the same, and its second predicate field
/// writes nothing.
void FCHK(TranslatorVisitor& v, u64 insn, const IR::U32& b) {
    union {
        u64 raw;
        BitField<3, 3, IR::Pred> dest_pred;
        BitField<8, 8, IR::Reg> src_reg_a;
    } const fchk{insn};

    auto& ir{v.ir};
    const auto exponent{[&](const IR::U32& value) {
        return IR::U32{ir.BitFieldExtract(value, ir.Imm32(23), ir.Imm32(8), false)};
    }};
    // @value outside [first, last]
    const auto outside{[&](const IR::U32& value, s32 first, s32 last) {
        return ir.IGreaterThan(IR::U32{ir.IAdd(value, ir.Imm32(-first))}, ir.Imm32(static_cast<u32>(last - first)),
                               false);
    }};
    const IR::U32 exponent_a{exponent(v.X(fchk.src_reg_a))};
    const IR::U32 exponent_b{exponent(b)};
    const IR::U32 difference{ir.ISub(exponent_a, exponent_b)};
    const IR::U1 special{ir.LogicalOr(ir.LogicalOr(outside(exponent_a, 25, 254), outside(exponent_b, 2, 251)),
                                      outside(difference, -124, 126))};
    ir.SetPred(fchk.dest_pred, special);
}
} // Anonymous namespace

void TranslatorVisitor::FCHK_reg(u64 insn) {
    FCHK(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::FCHK_cbuf(u64 insn) {
    FCHK(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::FCHK_imm(u64 insn) {
    FCHK(*this, insn, IR::U32{ir.BitCast<IR::U32>(GetFloatImm20(insn))});
}

} // namespace Shader::Maxwell
