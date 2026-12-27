// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class Mode : u64 {
    None,
    XLO,
    XMED,
    XHI,
};

/// (swvm) The least or greatest of two larger values, from their highest word down: the overflow flag says that a's was
/// taken so far, the carry flag that the words were alike and the next ones decide (tools/gputest/probes/ops_probe.py)
void ExtendedMinMax(TranslatorVisitor& v, IR::Reg dest_reg, const IR::U32& a, const IR::U32& b, const IR::U1& least,
                    bool is_signed, Mode mode, bool cc) {
    // Of equal words the least is b's, the greatest a's
    const IR::U1 of_words{v.ir.LogicalXor(v.ir.ILessThan(a, b, is_signed), v.ir.LogicalNot(least))};
    const IR::U1 undecided{v.ir.GetCFlag()};
    const IR::U1 take_a{mode == Mode::XHI ? of_words
                                          : IR::U1{v.ir.Select(undecided, of_words, v.ir.GetOFlag())}};
    const IR::U32 result{v.ir.Select(take_a, a, b)};
    v.X(dest_reg, result);
    if (!cc) {
        return;
    }
    if (mode == Mode::XHI) {
        v.SetResultFlags(result);
    } else {
        SetFurtherFlags(v, result, false);
    }
    const IR::U1 alike{v.ir.IEqual(a, b)};
    v.SetCFlag(mode == Mode::XLO ? v.ir.Imm1(false) : mode == Mode::XHI ? alike : v.ir.LogicalAnd(undecided, alike));
    v.SetOFlag(mode == Mode::XLO ? v.ir.Imm1(false) : take_a);
}

void IMNMX(TranslatorVisitor& v, u64 insn, const IR::U32& op_b) {
    union {
        u64 insn;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg;
        BitField<39, 3, IR::Pred> pred;
        BitField<42, 1, u64> neg_pred;
        BitField<43, 2, Mode> mode;
        BitField<47, 1, u64> cc;
        BitField<48, 1, u64> is_signed;
    } const imnmx{insn};

    if (imnmx.mode != Mode::None) {
        return ExtendedMinMax(v, imnmx.dest_reg, v.X(imnmx.src_reg), op_b,
                              v.ir.GetPred(imnmx.pred, imnmx.neg_pred != 0), imnmx.is_signed != 0, imnmx.mode,
                              imnmx.cc != 0);
    }

    const IR::U1 pred{v.ir.GetPred(imnmx.pred)};
    const IR::U32 op_a{v.X(imnmx.src_reg)};
    IR::U32 min;
    IR::U32 max;

    if (imnmx.is_signed != 0) {
        min = IR::U32{v.ir.SMin(op_a, op_b)};
        max = IR::U32{v.ir.SMax(op_a, op_b)};
    } else {
        min = IR::U32{v.ir.UMin(op_a, op_b)};
        max = IR::U32{v.ir.UMax(op_a, op_b)};
    }
    if (imnmx.neg_pred != 0) {
        std::swap(min, max);
    }

    const IR::U32 result{v.ir.Select(pred, min, max)};
    v.X(imnmx.dest_reg, result);
    if (imnmx.cc != 0) {
        v.SetResultFlags(result);
    }
}
} // Anonymous namespace

void TranslatorVisitor::IMNMX_reg(u64 insn) {
    IMNMX(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::IMNMX_cbuf(u64 insn) {
    IMNMX(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::IMNMX_imm(u64 insn) {
    IMNMX(*this, insn, GetImm20(insn));
}

} // namespace Shader::Maxwell
