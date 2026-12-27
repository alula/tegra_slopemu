// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/load_constant.h"

namespace Shader::Maxwell {
using namespace LDC;
namespace {
std::pair<IR::U32, IR::U32> Slot(IR::IREmitter& ir, Mode mode, const IR::U32& imm_index,
                                 const IR::U32& reg, const IR::U32& imm_offset) {
    // (swvm) Measured on the console: the register's upper half counts buffers. With .IL the immediate is added to all of
    // it, with .IS and .ISL to the lower half alone, past whose end there is nothing
    const IR::U32 half{ir.Imm32(16)};
    const IR::U32 zero{ir.Imm32(0)};
    switch (mode) {
    case Mode::Default:
        return {imm_index, ir.IAdd(reg, imm_offset)};
    case Mode::IL: {
        const IR::U32 address{ir.IAdd(reg, imm_offset)};
        return {ir.IAdd(ir.BitFieldExtract(address, half, half), imm_index), ir.BitFieldExtract(address, zero, half)};
    }
    case Mode::IS:
    case Mode::ISL:
        return {ir.IAdd(ir.BitFieldExtract(reg, half, half), imm_index),
                ir.IAdd(ir.BitFieldExtract(reg, zero, half), imm_offset)};
    }
    throw NotImplementedException("Mode {}", mode);
}
} // Anonymous namespace

void TranslatorVisitor::LDC(u64 insn) {
    const Encoding ldc{insn};
    const IR::U32 imm_index{ir.Imm32(static_cast<u32>(ldc.index))};
    // (swvm) The console reads the pair that holds the address. The sum comes last where it can: texture_pass.cpp finds
    // arrays of handles by it.
    const bool whole_pairs{ldc.offset % 8 == 0};
    const IR::U32 src{X(ldc.src_reg)};
    const IR::U32 reg{ldc.size == Size::B64 && whole_pairs ? IR::U32{ir.BitwiseAnd(src, ir.Imm32(~7U))} : src};
    const IR::U32 imm{ir.Imm32(static_cast<s32>(ldc.offset))};
    const auto [index, offset]{Slot(ir, ldc.mode, imm_index, reg, imm)};
    switch (ldc.size) {
    case Size::U8:
        X(ldc.dest_reg, IR::U32{ir.GetCbuf(index, offset, 8, false)});
        break;
    case Size::S8:
        X(ldc.dest_reg, IR::U32{ir.GetCbuf(index, offset, 8, true)});
        break;
    case Size::U16:
        X(ldc.dest_reg, IR::U32{ir.GetCbuf(index, offset, 16, false)});
        break;
    case Size::S16:
        X(ldc.dest_reg, IR::U32{ir.GetCbuf(index, offset, 16, true)});
        break;
    case Size::B32:
        X(ldc.dest_reg, IR::U32{ir.GetCbuf(index, offset, 32, false)});
        break;
    case Size::B64: {
        if (!IR::IsAligned(ldc.dest_reg, 2)) {
            throw NotImplementedException("Unaligned destination register");
        }
        const IR::U32 pair{whole_pairs ? offset : IR::U32{ir.BitwiseAnd(offset, ir.Imm32(~7U))}};
        const IR::Value vector{ir.GetCbuf(index, pair, 64, false)};
        for (int i = 0; i < 2; ++i) {
            X(ldc.dest_reg + i, IR::U32{ir.CompositeExtract(vector, static_cast<size_t>(i))});
        }
        break;
    }
    default:
        throw NotImplementedException("Invalid size {}", ldc.size.Value());
    }
}

} // namespace Shader::Maxwell
