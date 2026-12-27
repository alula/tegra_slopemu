// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class Mode : u64 {
    Default,
    CovMask,
    Covered,
    Offset,
    CentroidOffset,
    MyIndex,
};
} // Anonymous namespace

void TranslatorVisitor::PIXLD(u64 insn) {
    union {
        u64 raw;
        BitField<31, 3, Mode> mode;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> addr_reg;
        BitField<20, 8, s64> addr_offset;
        BitField<45, 3, IR::Pred> dest_pred;
    } const pixld{insn};

    if (pixld.dest_pred != IR::Pred::PT && pixld.mode != Mode::Covered) {
        throw NotImplementedException("Destination predicate");
    }
    // (swvm) As measured on the console (ops_probe.py's ms* jobs)
    const IR::U32 sample{ir.IAdd(X(pixld.addr_reg), ir.Imm32(static_cast<s32>(pixld.addr_offset)))};
    switch (pixld.mode) {
    case Mode::CovMask:
        X(pixld.dest_reg, ir.SampleCoverage());
        break;
    case Mode::Covered: {
        const IR::U1 exists{ir.ILessThan(sample, ir.Imm32(32), false)};
        const IR::U32 bit{ir.BitFieldExtract(ir.SampleCoverage(), ir.BitwiseAnd(sample, ir.Imm32(31)), ir.Imm32(1))};
        const IR::U1 covered{ir.LogicalAnd(exists, ir.INotEqual(bit, ir.Imm32(0)))};
        X(pixld.dest_reg, IR::U32{ir.Select(covered, ir.Imm32(~0U), ir.Imm32(0))});
        ir.SetPred(pixld.dest_pred, covered);
        break;
    }
    case Mode::Offset:
        X(pixld.dest_reg, ir.SampleOffset(sample));
        break;
    case Mode::CentroidOffset:
        X(pixld.dest_reg, ir.CentroidOffset());
        break;
    case Mode::MyIndex:
        X(pixld.dest_reg, ir.SampleId());
        break;
    default:
        throw NotImplementedException("Mode {}", pixld.mode.Value());
    }
}

} // namespace Shader::Maxwell
