// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <optional>

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class SpecialRegister : u64 {
    SR_LANEID = 0,
    SR_CLOCK = 1,
    SR_VIRTCFG = 2,
    SR_VIRTID = 3,
    SR_PM0 = 4,
    SR_PM1 = 5,
    SR_PM2 = 6,
    SR_PM3 = 7,
    SR_PM4 = 8,
    SR_PM5 = 9,
    SR_PM6 = 10,
    SR_PM7 = 11,
    SR12 = 12,
    SR13 = 13,
    SR14 = 14,
    SR_ORDERING_TICKET = 15,
    SR_PRIM_TYPE = 16,
    SR_INVOCATION_ID = 17,
    SR_Y_DIRECTION = 18,
    SR_THREAD_KILL = 19,
    SM_SHADER_TYPE = 20,
    SR_DIRECTCBEWRITEADDRESSLOW = 21,
    SR_DIRECTCBEWRITEADDRESSHIGH = 22,
    SR_DIRECTCBEWRITEENABLE = 23,
    SR_MACHINE_ID_0 = 24,
    SR_MACHINE_ID_1 = 25,
    SR_MACHINE_ID_2 = 26,
    SR_MACHINE_ID_3 = 27,
    SR_AFFINITY = 28,
    SR_INVOCATION_INFO = 29,
    SR_WSCALEFACTOR_XY = 30,
    SR_WSCALEFACTOR_Z = 31,
    SR_TID = 32,
    SR_TID_X = 33,
    SR_TID_Y = 34,
    SR_TID_Z = 35,
    SR_CTA_PARAM = 36,
    SR_CTAID_X = 37,
    SR_CTAID_Y = 38,
    SR_CTAID_Z = 39,
    SR_NTID = 40,
    SR_CirQueueIncrMinusOne = 41,
    SR_NLATC = 42,
    SR43 = 43,
    SR_SM_SPA_VERSION = 44,
    SR_MULTIPASSSHADERINFO = 45,
    SR_LWINHI = 46,
    SR_SWINHI = 47,
    SR_SWINLO = 48,
    SR_SWINSZ = 49,
    SR_SMEMSZ = 50,
    SR_SMEMBANKS = 51,
    SR_LWINLO = 52,
    SR_LWINSZ = 53,
    SR_LMEMLOSZ = 54,
    SR_LMEMHIOFF = 55,
    SR_EQMASK = 56,
    SR_LTMASK = 57,
    SR_LEMASK = 58,
    SR_GTMASK = 59,
    SR_GEMASK = 60,
    SR_REGALLOC = 61,
    SR_BARRIERALLOC = 62,
    SR63 = 63,
    SR_GLOBALERRORSTATUS = 64,
    SR65 = 65,
    SR_WARPERRORSTATUS = 66,
    SR_WARPERRORSTATUSCLEAR = 67,
    SR68 = 68,
    SR69 = 69,
    SR70 = 70,
    SR71 = 71,
    SR_PM_HI0 = 72,
    SR_PM_HI1 = 73,
    SR_PM_HI2 = 74,
    SR_PM_HI3 = 75,
    SR_PM_HI4 = 76,
    SR_PM_HI5 = 77,
    SR_PM_HI6 = 78,
    SR_PM_HI7 = 79,
    SR_CLOCKLO = 80,
    SR_CLOCKHI = 81,
    SR_GLOBALTIMERLO = 82,
    SR_GLOBALTIMERHI = 83,
    SR84 = 84,
    SR85 = 85,
    SR86 = 86,
    SR87 = 87,
    SR88 = 88,
    SR89 = 89,
    SR90 = 90,
    SR91 = 91,
    SR92 = 92,
    SR93 = 93,
    SR94 = 94,
    SR95 = 95,
    SR_HWTASKID = 96,
    SR_CIRCULARQUEUEENTRYINDEX = 97,
    SR_CIRCULARQUEUEENTRYADDRESSLOW = 98,
    SR_CIRCULARQUEUEENTRYADDRESSHIGH = 99,
};

/// (swvm) The number a program's header has for its type; compute, which has no header, 6
u32 ShaderType(Stage stage) {
    switch (stage) {
    case Stage::VertexA:
    case Stage::VertexB:
        return 1;
    case Stage::TessellationControl:
        return 2;
    case Stage::TessellationEval:
        return 3;
    case Stage::Geometry:
        return 4;
    case Stage::Fragment:
        return 5;
    case Stage::Compute:
        return 6;
    }
    return 0;
}

/// (swvm) Registers of compute programs, 0 in others; the constants are the console's
[[nodiscard]] std::optional<IR::U32> ReadCompute(TranslatorVisitor& v, SpecialRegister special_register) {
    IR::IREmitter& ir{v.ir};
    switch (special_register) {
    case SpecialRegister::SR_TID: {
        const IR::U32 xy{ir.BitFieldInsert(ir.LocalInvocationIdX(), ir.LocalInvocationIdY(), ir.Imm32(16), ir.Imm32(8))};
        return ir.BitFieldInsert(xy, ir.LocalInvocationIdZ(), ir.Imm32(26), ir.Imm32(6));
    }
    case SpecialRegister::SR_TID_X:
        return ir.LocalInvocationIdX();
    case SpecialRegister::SR_TID_Y:
        return ir.LocalInvocationIdY();
    case SpecialRegister::SR_TID_Z:
        return ir.LocalInvocationIdZ();
    case SpecialRegister::SR_CTAID_X:
        return ir.WorkgroupIdX();
    case SpecialRegister::SR_CTAID_Y:
        return ir.WorkgroupIdY();
    case SpecialRegister::SR_CTAID_Z:
        return ir.WorkgroupIdZ();
    case SpecialRegister::SR_NTID: { // (their count)
        const std::array<u32, 3> size{v.env.WorkgroupSize()};
        return ir.Imm32(size[0] * size[1] * size[2]);
    }
    case SpecialRegister::SR_NLATC:
    case SpecialRegister::SR_SMEMBANKS:
        return ir.Imm32(32);
    case SpecialRegister::SR_SWINSZ:
        return ir.Imm32(0x1000000);
    default:
        return std::nullopt;
    }
}

[[nodiscard]] IR::U32 Read(TranslatorVisitor& v, SpecialRegister special_register) {
    IR::IREmitter& ir{v.ir};
    const Stage stage{v.env.ShaderStage()};
    const bool is_compute{stage == Stage::Compute};
    if (is_compute) {
        if (const std::optional<IR::U32> value{ReadCompute(v, special_register)}) {
            return *value;
        }
    }
    switch (special_register) {
    case SpecialRegister::SR_INVOCATION_ID:
        return ir.InvocationId();
    case SpecialRegister::SR_THREAD_KILL:
        return IR::U32{ir.Select(ir.IsHelperInvocation(), ir.Imm32(-1), ir.Imm32(0))};
    case SpecialRegister::SR_INVOCATION_INFO:
        return is_compute || stage == Stage::Fragment ? ir.Imm32(0) : ir.InvocationInfo();
    case SpecialRegister::SR_LANEID:
    case SpecialRegister::SR_VIRTID: // (the warp's number, from bit 8 on, is not here)
        return ir.LaneId();
    case SpecialRegister::SR_VIRTCFG:
        return ir.Imm32(0x40200020);
    case SpecialRegister::SM_SHADER_TYPE:
        return ir.Imm32(ShaderType(stage));
    case SpecialRegister::SR_LWINSZ:
    case SpecialRegister::SR_LMEMHIOFF:
        return ir.Imm32(0x1000000);
    case SpecialRegister::SR_EQMASK:
        return ir.SubgroupEqMask();
    case SpecialRegister::SR_LTMASK:
        return ir.SubgroupLtMask();
    case SpecialRegister::SR_LEMASK:
        return ir.SubgroupLeMask();
    case SpecialRegister::SR_GTMASK:
        return ir.SubgroupGtMask();
    case SpecialRegister::SR_GEMASK:
        return ir.SubgroupGeMask();
    case SpecialRegister::SR_Y_DIRECTION:
        return is_compute ? ir.Imm32(0) : ir.BitCast<IR::U32>(ir.YDirection());
    case SpecialRegister::SR_CLOCKLO:
    case SpecialRegister::SR_GLOBALTIMERLO:
        return ir.ReadClock();
    default:
        // (0 on the console too, but for those listed in DIFFERENCES.md)
        return ir.Imm32(0);
    }
}
} // Anonymous namespace

void TranslatorVisitor::S2R(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<20, 8, SpecialRegister> src_reg;
    } const s2r{insn};

    X(s2r.dest_reg, Read(*this, s2r.src_reg));
}

/// (swvm) As S2R, of the clocks alone: any other gives 0
void TranslatorVisitor::CS2R(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<20, 8, SpecialRegister> src_reg;
    } const cs2r{insn};

    const bool is_clock{cs2r.src_reg >= SpecialRegister::SR_CLOCKLO && cs2r.src_reg <= SpecialRegister::SR_GLOBALTIMERHI};
    X(cs2r.dest_reg, is_clock ? Read(*this, cs2r.src_reg) : ir.Imm32(0));
}

/// (swvm) Its own address, from the start of the programs' memory
void TranslatorVisitor::LEPC(Location pc, u64 insn) {
    X(static_cast<IR::Reg>(insn & 0xff), ir.Imm32(pc.Offset()));
}

/// (swvm) The call stack's use in memory: calls are not followed, nothing of it is there
void TranslatorVisitor::GETCRSPTR(u64 insn) {
    X(static_cast<IR::Reg>(insn & 0xff), ir.Imm32(0));
}

} // namespace Shader::Maxwell
