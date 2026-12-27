// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
// Seems to be in CUDA terminology.
enum class LocalScope : u64 {
    CTA,
    GL,
    SYS,
    VC,
};
} // Anonymous namespace

void TranslatorVisitor::MEMBAR(u64 inst) {
    union {
        u64 raw;
        BitField<8, 2, LocalScope> scope;
    } const membar{inst};

    if (membar.scope == LocalScope::CTA) {
        ir.WorkgroupMemoryBarrier();
    } else {
        ir.DeviceMemoryBarrier();
    }
}

void TranslatorVisitor::DEPBAR() {
    // DEPBAR is a no-op
}

void TranslatorVisitor::BAR(u64 insn) {
    enum class Mode {
        RedPopc,
        Scan,
        RedAnd,
        RedOr,
        Sync,
        Arrive,
    };
    union {
        u64 raw;
        BitField<43, 1, u64> is_a_imm;
        BitField<44, 1, u64> is_b_imm;
        BitField<8, 8, u64> imm_a;
        BitField<20, 12, u64> imm_b;
        BitField<39, 3, IR::Pred> pred;
        BitField<42, 1, u64> neg_pred;
    } const bar{insn};

    const Mode mode{[insn] {
        switch (insn & 0x0000009B00000000ULL) {
        case 0x0000000200000000ULL:
            return Mode::RedPopc;
        case 0x0000000300000000ULL:
            return Mode::Scan;
        case 0x0000000A00000000ULL:
            return Mode::RedAnd;
        case 0x0000001200000000ULL:
            return Mode::RedOr;
        case 0x0000008000000000ULL:
            return Mode::Sync;
        case 0x0000008100000000ULL:
            return Mode::Arrive;
        }
        throw NotImplementedException("Invalid encoding");
    }()};
    if (mode == Mode::Scan || mode == Mode::Arrive) {
        throw NotImplementedException("BAR mode {}", mode);
    }
    if (bar.is_a_imm == 0) {
        throw NotImplementedException("Non-immediate input A");
    }
    if (bar.imm_a != 0) {
        throw NotImplementedException("Non-zero input A");
    }
    if (bar.is_b_imm == 0) {
        throw NotImplementedException("Non-immediate input B");
    }
    if (bar.imm_b != 0) {
        throw NotImplementedException("Non-zero input B");
    }
    // (swvm) The predicate is the reductions': over all of the group, B2R has the result. AND: none is false
    const auto pred{[&] { return ir.GetPred(bar.pred, bar.neg_pred != 0); }};
    const auto any{[&](const IR::U1& value) {
        return ir.Select(ir.INotEqual(ir.BarrierCount(value), ir.Imm32(0)), ir.Imm32(~0U), ir.Imm32(0));
    }};
    switch (mode) {
    case Mode::RedPopc:
        return ir.SetBarrierResult(ir.BarrierCount(pred()));
    case Mode::RedAnd:
        return ir.SetBarrierResult(ir.BitwiseNot(IR::U32{any(ir.LogicalNot(pred()))}));
    case Mode::RedOr:
        return ir.SetBarrierResult(IR::U32{any(pred())});
    default:
        return ir.Barrier();
    }
}

/// (swvm) The result of the last reduction, and whether it is not zero
void TranslatorVisitor::B2R(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<32, 2, u64> mode;
        BitField<45, 3, IR::Pred> dest_pred;
    } const b2r{insn};

    if (b2r.mode != 1) {
        throw NotImplementedException("B2R mode {}", b2r.mode.Value());
    }
    const IR::U32 result{ir.GetBarrierResult()};
    X(b2r.dest_reg, result);
    ir.SetPred(b2r.dest_pred, ir.INotEqual(result, ir.Imm32(0)));
}

} // namespace Shader::Maxwell
