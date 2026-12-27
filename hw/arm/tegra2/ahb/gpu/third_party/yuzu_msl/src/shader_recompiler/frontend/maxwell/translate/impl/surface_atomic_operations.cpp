// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class Type : u64 {
    _1D,
    BUFFER_1D,
    ARRAY_1D,
    _2D,
    ARRAY_2D,
    _3D,
};

/* (swvm) Ryujinx's numbering (SuatomSize), as the console's (gputest image_atomic_probe): 5 is S64, 3 F32. */
enum class Size : u64 {
    U32,
    S32,
    U64,
    F32FTZRN,
    F16x2FTZRN,
    S64,
    SD32,
    SD64,
};

enum class AtomicOp : u64 {
    ADD,
    MIN,
    MAX,
    INC,
    DEC,
    AND,
    OR,
    XOR,
    EXCH,
};

enum class Clamp : u64 {
    IGN,
    Near,
    TRAP,
};

TextureType GetType(Type type) {
    switch (type) {
    case Type::_1D:
        return TextureType::Color1D;
    case Type::BUFFER_1D:
        return TextureType::Buffer;
    case Type::ARRAY_1D:
        return TextureType::ColorArray1D;
    case Type::_2D:
        return TextureType::Color2D;
    case Type::ARRAY_2D:
        return TextureType::ColorArray2D;
    case Type::_3D:
        return TextureType::Color3D;
    }
    throw NotImplementedException("Invalid type {}", type);
}

/*
 * (swvm) @x_shift: of byte addressing (.BA), x is in bytes: shifted down to the access's units, as Ryujinx's.
 * @pair: a 64-bit access, x the first of two words of the image's R32 view.
 */
IR::Value MakeCoords(TranslatorVisitor& v, IR::Reg reg, Type type, int x_shift, bool pair = false) {
    IR::U32 x{x_shift ? IR::U32{v.ir.ShiftRightArithmetic(v.X(reg), v.ir.Imm32(x_shift))} : v.X(reg)};
    if (pair) {
        x = v.ir.ShiftLeftLogical(x, v.ir.Imm32(1));
    }
    switch (type) {
    case Type::_1D:
    case Type::BUFFER_1D:
        return x;
    case Type::_2D:
        return v.ir.CompositeConstruct(x, v.X(reg + 1));
    /* (swvm) The layer after the coordinates, as SULD's and SUST's (and Ryujinx's). */
    case Type::ARRAY_1D:
        return v.ir.CompositeConstruct(x, v.ir.BitFieldExtract(v.X(reg + 1), v.ir.Imm32(0), v.ir.Imm32(16)));
    case Type::ARRAY_2D:
        return v.ir.CompositeConstruct(x, v.X(reg + 1),
                                       v.ir.BitFieldExtract(v.X(reg + 2), v.ir.Imm32(0), v.ir.Imm32(16)));
    case Type::_3D:
        return v.ir.CompositeConstruct(x, v.X(reg + 1), v.X(reg + 2));
    default:
        break;
    }
    throw NotImplementedException("Invalid type {}", type);
}

IR::Value ApplyAtomicOp(IR::IREmitter& ir, const IR::U32& handle, const IR::Value& coords,
                        const IR::Value& op_b, IR::TextureInstInfo info, AtomicOp op,
                        bool is_signed) {
    switch (op) {
    case AtomicOp::ADD:
        return ir.ImageAtomicIAdd(handle, coords, op_b, info);
    case AtomicOp::MIN:
        return ir.ImageAtomicIMin(handle, coords, op_b, is_signed, info);
    case AtomicOp::MAX:
        return ir.ImageAtomicIMax(handle, coords, op_b, is_signed, info);
    case AtomicOp::INC:
        return ir.ImageAtomicInc(handle, coords, op_b, info);
    case AtomicOp::DEC:
        return ir.ImageAtomicDec(handle, coords, op_b, info);
    case AtomicOp::AND:
        return ir.ImageAtomicAnd(handle, coords, op_b, info);
    case AtomicOp::OR:
        return ir.ImageAtomicOr(handle, coords, op_b, info);
    case AtomicOp::XOR:
        return ir.ImageAtomicXor(handle, coords, op_b, info);
    case AtomicOp::EXCH:
        return ir.ImageAtomicExchange(handle, coords, op_b, info);
    default:
        throw NotImplementedException("Atomic Operation {}", op);
    }
}

/*
 * (swvm) As the console's (gputest image_atomic_probe): x counts the access's size, not the texels' (32-bit
 * atomics reach each word of a wider texel, 64-bit ones two words: the image is seen as 32-bit words, its R32
 * view), whatever the format; byte addressing (.BA) counts bytes. 64-bit sizes: U64 and SD64 unsigned, S64
 * signed (its add does nothing, on the console as here); the operand and the old value in register pairs, a
 * compare-and-swap's compare value then new value. F32 adds only, f16x2 add, min and max. INC and DEC have no
 * 64-bit or float form (NoForm).
 */
void ImageAtomOp(TranslatorVisitor& v, IR::Reg dest_reg, IR::Reg operand_reg, IR::Reg coord_reg,
                 IR::Reg bindless_reg, AtomicOp op, Clamp clamp, Size size, Type type,
                 u64 bound_offset, bool is_bindless, bool write_result, bool byte_address, bool cas = false) {
    const bool pair{size == Size::U64 || size == Size::S64 || size == Size::SD64};
    const IR::Value coords{MakeCoords(v, coord_reg, type, byte_address ? (pair ? 3 : 2) : 0, pair)};
    const IR::U32 handle{is_bindless != 0 ? v.X(bindless_reg)
                                          : v.ir.Imm32(static_cast<u32>(bound_offset * 4))};
    IR::TextureInstInfo info{};
    info.type.Assign(GetType(type));
    info.image_format.Assign(ImageFormat::R32_UINT);
    /* (swvm) As SULD's modes, but for pairs of words, skipped out of the image whatever the mode. */
    info.clamps_to_edge.Assign(clamp == Clamp::Near && !pair ? 1 : 0);
    using Op = IR::ImageAtomicOp;
    if (pair) {
        const bool is_signed{size == Size::S64};
        Op pop;
        switch (cas ? AtomicOp::EXCH : op) {
        case AtomicOp::ADD:
            if (is_signed) {
                return NoForm(v, "SUATOM.ADD.S64");
            }
            pop = Op::IAdd;
            break;
        case AtomicOp::MIN:
            pop = is_signed ? Op::SMin : Op::UMin;
            break;
        case AtomicOp::MAX:
            pop = is_signed ? Op::SMax : Op::UMax;
            break;
        case AtomicOp::AND:
            pop = Op::And;
            break;
        case AtomicOp::OR:
            pop = Op::Or;
            break;
        case AtomicOp::XOR:
            pop = Op::Xor;
            break;
        case AtomicOp::EXCH:
            pop = cas ? Op::CompareExchange : Op::Exchange;
            break;
        default:
            return NoForm(v, std::format("64-bit image atomic {}", op));
        }
        const IR::Value value{cas ? v.ir.CompositeConstruct(v.X(operand_reg), v.X(operand_reg + 1),
                                                           v.X(operand_reg + 2), v.X(operand_reg + 3))
                                  : v.ir.CompositeConstruct(v.X(operand_reg), v.X(operand_reg + 1))};
        const IR::Value old{v.ir.ImageAtomicPair(handle, coords, value, pop, info)};
        if (write_result) {
            v.X(dest_reg, IR::U32{v.ir.CompositeExtract(old, 0)});
            v.X(dest_reg + 1, IR::U32{v.ir.CompositeExtract(old, 1)});
        }
        return;
    }
    if (cas || size == Size::F32FTZRN || size == Size::F16x2FTZRN) {
        Op wop;
        if (cas) {
            wop = Op::CompareExchange;
        } else if (size == Size::F32FTZRN && op == AtomicOp::ADD) {
            wop = Op::FAdd32;
        } else if (size == Size::F16x2FTZRN && op == AtomicOp::ADD) {
            wop = Op::FAdd16x2;
        } else if (size == Size::F16x2FTZRN && op == AtomicOp::MIN) {
            wop = Op::FMin16x2;
        } else if (size == Size::F16x2FTZRN && op == AtomicOp::MAX) {
            wop = Op::FMax16x2;
        } else {
            return NoForm(v, std::format("Float image atomic {} of size {}", op, size));
        }
        const IR::Value value{cas ? v.ir.CompositeConstruct(v.X(operand_reg), v.X(operand_reg + 1))
                                  : IR::Value{v.X(operand_reg)}};
        const IR::U32 old{v.ir.ImageAtomicWord(handle, coords, value, wop, info)};
        if (write_result) {
            v.X(dest_reg, old);
        }
        return;
    }
    const bool is_signed{size == Size::S32};
    const IR::Value op_b{v.X(operand_reg)};
    const IR::Value color{ApplyAtomicOp(v.ir, handle, coords, op_b, info, op, is_signed)};
    if (write_result) {
        v.X(dest_reg, IR::U32{color});
    }
}
} // Anonymous namespace

void TranslatorVisitor::SUATOM(u64 insn) {
    union {
        u64 raw;
        BitField<54, 1, u64> is_bindless;
        BitField<51, 1, u64> no_form; /* (swvm) is_bindless: as Mesa has them (image_atomic_mesa_probe) */
        BitField<29, 4, AtomicOp> op;
        BitField<33, 3, Type> type;
        BitField<51, 3, Size> size;
        BitField<36, 3, Size> bindless_size; /* (swvm) as Ryujinx's SUATOM.B */
        BitField<28, 1, u64> ba;
        BitField<49, 2, Clamp> clamp;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> coord_reg;
        BitField<20, 8, IR::Reg> operand_reg;
        BitField<36, 13, u64> bound_offset;    // !is_bindless
        BitField<39, 8, IR::Reg> bindless_reg; // is_bindless
    } const suatom{insn};

    if (suatom.is_bindless != 0 && suatom.no_form != 0) {
        return NoForm(*this, "SUATOM.B with bit 51");
    }
    ImageAtomOp(*this, suatom.dest_reg, suatom.operand_reg, suatom.coord_reg, suatom.bindless_reg,
                suatom.op, suatom.clamp, suatom.is_bindless != 0 ? suatom.bindless_size : suatom.size,
                suatom.type, suatom.bound_offset, suatom.is_bindless != 0, true, suatom.ba != 0);
}

/* (swvm) As Ryujinx's SuatomCas/SuatomCasB: the bindless form's size at 36, its register at 39. */
void TranslatorVisitor::SUATOM_cas(u64 insn) {
    union {
        u64 raw;
        BitField<54, 1, u64> is_bindless;
        BitField<51, 1, u64> no_form; /* (swvm) is_bindless */
        BitField<33, 3, Type> type;
        BitField<51, 3, Size> size;
        BitField<36, 3, Size> bindless_size;
        BitField<28, 1, u64> ba;
        BitField<49, 2, Clamp> clamp;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> coord_reg;
        BitField<20, 8, IR::Reg> operand_reg;
        BitField<36, 13, u64> bound_offset;    // !is_bindless
        BitField<39, 8, IR::Reg> bindless_reg; // is_bindless
    } const cas{insn};
    if (cas.is_bindless != 0 && cas.no_form != 0) {
        return NoForm(*this, "SUATOM.CAS.B with bit 51");
    }
    ImageAtomOp(*this, cas.dest_reg, cas.operand_reg, cas.coord_reg, cas.bindless_reg, AtomicOp::EXCH, cas.clamp,
                cas.is_bindless != 0 ? cas.bindless_size : cas.size, cas.type, cas.bound_offset,
                cas.is_bindless != 0, true, cas.ba != 0, true);
}

void TranslatorVisitor::SURED(u64 insn) {
    /* (swvm) The offsets as Ryujinx's: the operation at 24, byte addressing at 23. */
    union {
        u64 raw;
        BitField<51, 1, u64> is_bound;
        BitField<24, 3, AtomicOp> op;
        BitField<23, 1, u64> ba;
        BitField<33, 3, Type> type;
        BitField<20, 3, Size> size;
        BitField<49, 2, Clamp> clamp;
        BitField<0, 8, IR::Reg> operand_reg;
        BitField<8, 8, IR::Reg> coord_reg;
        BitField<36, 13, u64> bound_offset;    // is_bound
        BitField<39, 8, IR::Reg> bindless_reg; // !is_bound
    } const sured{insn};
    ImageAtomOp(*this, IR::Reg::RZ, sured.operand_reg, sured.coord_reg, sured.bindless_reg,
                sured.op, sured.clamp, sured.size, sured.type, sured.bound_offset,
                sured.is_bound == 0, false, sured.ba != 0);
}

} // namespace Shader::Maxwell
