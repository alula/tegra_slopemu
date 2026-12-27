// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
void MOV(TranslatorVisitor& v, u64 insn, const IR::U32& src, bool is_mov32i = false) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<39, 4, u64> mask;
        BitField<12, 4, u64> mov32i_mask;
    } const mov{insn};

    u64 mask = is_mov32i ? mov.mov32i_mask : mov.mask;
    if (mask == 0xf) {
        return v.X(mov.dest_reg, src);
    }
    if (const Stage stage{v.env.ShaderStage()}; stage != Stage::Fragment && stage != Stage::Compute) {
        return v.X(mov.dest_reg, mask != 0 ? src : v.X(mov.dest_reg)); // no quads
    }
    // (swvm) One bit for each lane of the quad (tools/gputest/probes/ops_probe.py)
    const IR::U32 lane{v.ir.BitwiseAnd(v.ir.LaneId(), v.ir.Imm32(3))};
    const IR::U32 bit{v.ir.BitFieldExtract(v.ir.Imm32(static_cast<u32>(mask)), lane, v.ir.Imm32(1))};
    v.X(mov.dest_reg, IR::U32{v.ir.Select(v.ir.INotEqual(bit, v.ir.Imm32(0)), src, v.X(mov.dest_reg))});
}
} // Anonymous namespace

void TranslatorVisitor::MOV_reg(u64 insn) {
    MOV(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::MOV_cbuf(u64 insn) {
    MOV(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::MOV_imm(u64 insn) {
    MOV(*this, insn, GetImm20(insn));
}

void TranslatorVisitor::MOV32I(u64 insn) {
    MOV(*this, insn, GetImm32(insn), true);
}

} // namespace Shader::Maxwell
