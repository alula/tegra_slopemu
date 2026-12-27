// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class Mode : u64 {
    PR,
    CC,
};

/// (swvm) The predicates or flags chosen by the low byte of @mask replace those bits of a byte of the source; bit 7, and
/// bits 4 to 7 of the flags, are 0 (tools/gputest/probes/ops_probe.py)
void P2R(TranslatorVisitor& v, u64 insn, const IR::U32& mask) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src;
        BitField<40, 1, Mode> mode;
        BitField<41, 2, u64> byte_selector;
    } const p2r{insn};

    const bool pr_mode{p2r.mode == Mode::PR};
    const u32 num_items{pr_mode ? 7U : 4U};
    const IR::U32 offset{v.ir.Imm32(static_cast<u32>(p2r.byte_selector) * 8)};
    IR::U32 bits{v.ir.Imm32(0)};
    for (u32 index = 0; index < num_items; ++index) {
        if (mask.IsImmediate() && ((mask.U32() >> index) & 1) == 0) {
            continue;
        }
        const IR::U1 cond{[&v, index, pr_mode] {
            if (pr_mode) {
                return v.ir.GetPred(IR::Pred{index});
            }
            switch (index) {
            case 0:
                return v.ir.GetZFlag();
            case 1:
                return v.ir.GetSFlag();
            case 2:
                return v.ir.GetCFlag();
            case 3:
                return v.ir.GetOFlag();
            }
            throw LogicError("Unreachable P2R index");
        }()};
        bits = v.ir.BitwiseOr(bits, IR::U32{v.ir.Select(cond, v.ir.Imm32(1U << index), v.ir.Imm32(0))});
    }
    const IR::U32 chosen{v.ir.BitwiseAnd(mask, v.ir.Imm32(0xff))};
    const IR::U32 insert{v.ir.ShiftLeftLogical(v.ir.BitwiseAnd(bits, chosen), offset)};
    const IR::U32 kept{v.ir.BitwiseAnd(v.X(p2r.src), v.ir.BitwiseNot(v.ir.ShiftLeftLogical(chosen, offset)))};
    v.X(p2r.dest_reg, v.ir.BitwiseOr(kept, insert));
}
} // Anonymous namespace

void TranslatorVisitor::P2R_reg(u64 insn) {
    P2R(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::P2R_cbuf(u64 insn) {
    P2R(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::P2R_imm(u64 insn) {
    P2R(*this, insn, GetImm20(insn));
}

} // namespace Shader::Maxwell
