// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <optional>
#include <vector>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/breadth_first_search.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Optimization {
namespace {
struct ConstBufferAddr {
    u32 index;
    u32 offset;
    u32 part;
    u32 secondary_index;
    u32 secondary_offset;
    u32 secondary_part;
    IR::U32 dynamic_offset;
    u32 count;
    bool has_secondary;
};

struct TextureInst {
    ConstBufferAddr cbuf;
    IR::Inst* inst;
    IR::Block* block;
};

using TextureInstVector = std::vector<TextureInst>;

constexpr u32 DESCRIPTOR_SIZE = 8;
constexpr u32 DESCRIPTOR_SIZE_SHIFT = static_cast<u32>(std::countr_zero(DESCRIPTOR_SIZE));

IR::Opcode IndexedInstruction(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod:
    case IR::Opcode::BoundImageSampleImplicitLod:
        return IR::Opcode::ImageSampleImplicitLod;
    case IR::Opcode::BoundImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleExplicitLod:
        return IR::Opcode::ImageSampleExplicitLod;
    case IR::Opcode::BoundImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
        return IR::Opcode::ImageSampleDrefImplicitLod;
    case IR::Opcode::BoundImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
        return IR::Opcode::ImageSampleDrefExplicitLod;
    case IR::Opcode::BindlessImageGather:
    case IR::Opcode::BoundImageGather:
        return IR::Opcode::ImageGather;
    case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BoundImageGatherDref:
        return IR::Opcode::ImageGatherDref;
    case IR::Opcode::BindlessImageFetch:
    case IR::Opcode::BoundImageFetch:
        return IR::Opcode::ImageFetch;
    case IR::Opcode::BoundImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryDimensions:
        return IR::Opcode::ImageQueryDimensions;
    case IR::Opcode::BoundImageQueryLod:
    case IR::Opcode::BindlessImageQueryLod:
        return IR::Opcode::ImageQueryLod;
    case IR::Opcode::BoundImageGradient:
    case IR::Opcode::BindlessImageGradient:
        return IR::Opcode::ImageGradient;
    case IR::Opcode::BoundImageRead:
    case IR::Opcode::BindlessImageRead:
        return IR::Opcode::ImageRead;
    case IR::Opcode::BoundImageWrite:
    case IR::Opcode::BindlessImageWrite:
        return IR::Opcode::ImageWrite;
    case IR::Opcode::BoundImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicIAdd32:
        return IR::Opcode::ImageAtomicIAdd32;
    case IR::Opcode::BoundImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicSMin32:
        return IR::Opcode::ImageAtomicSMin32;
    case IR::Opcode::BoundImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
        return IR::Opcode::ImageAtomicUMin32;
    case IR::Opcode::BoundImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicSMax32:
        return IR::Opcode::ImageAtomicSMax32;
    case IR::Opcode::BoundImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
        return IR::Opcode::ImageAtomicUMax32;
    case IR::Opcode::BoundImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicInc32:
        return IR::Opcode::ImageAtomicInc32;
    case IR::Opcode::BoundImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicDec32:
        return IR::Opcode::ImageAtomicDec32;
    case IR::Opcode::BoundImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicAnd32:
        return IR::Opcode::ImageAtomicAnd32;
    case IR::Opcode::BoundImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicOr32:
        return IR::Opcode::ImageAtomicOr32;
    case IR::Opcode::BoundImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicXor32:
        return IR::Opcode::ImageAtomicXor32;
    case IR::Opcode::BoundImageAtomicExchange32:
    case IR::Opcode::BindlessImageAtomicExchange32:
        return IR::Opcode::ImageAtomicExchange32;
    case IR::Opcode::BoundImageAtomicWord32:
    case IR::Opcode::BindlessImageAtomicWord32:
        return IR::Opcode::ImageAtomicWord32;
    case IR::Opcode::BoundImageAtomicPair:
    case IR::Opcode::BindlessImageAtomicPair:
        return IR::Opcode::ImageAtomicPair;
    default:
        return IR::Opcode::Void;
    }
}

bool IsBindless(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod:
    case IR::Opcode::BindlessImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageGather:
    case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BindlessImageFetch:
    case IR::Opcode::BindlessImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryLod:
    case IR::Opcode::BindlessImageGradient:
    case IR::Opcode::BindlessImageRead:
    case IR::Opcode::BindlessImageWrite:
    case IR::Opcode::BindlessImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicExchange32:
    case IR::Opcode::BindlessImageAtomicWord32:
    case IR::Opcode::BindlessImageAtomicPair:
        return true;
    case IR::Opcode::BoundImageSampleImplicitLod:
    case IR::Opcode::BoundImageSampleExplicitLod:
    case IR::Opcode::BoundImageSampleDrefImplicitLod:
    case IR::Opcode::BoundImageSampleDrefExplicitLod:
    case IR::Opcode::BoundImageGather:
    case IR::Opcode::BoundImageGatherDref:
    case IR::Opcode::BoundImageFetch:
    case IR::Opcode::BoundImageQueryDimensions:
    case IR::Opcode::BoundImageQueryLod:
    case IR::Opcode::BoundImageGradient:
    case IR::Opcode::BoundImageRead:
    case IR::Opcode::BoundImageWrite:
    case IR::Opcode::BoundImageAtomicIAdd32:
    case IR::Opcode::BoundImageAtomicSMin32:
    case IR::Opcode::BoundImageAtomicUMin32:
    case IR::Opcode::BoundImageAtomicSMax32:
    case IR::Opcode::BoundImageAtomicUMax32:
    case IR::Opcode::BoundImageAtomicInc32:
    case IR::Opcode::BoundImageAtomicDec32:
    case IR::Opcode::BoundImageAtomicAnd32:
    case IR::Opcode::BoundImageAtomicOr32:
    case IR::Opcode::BoundImageAtomicXor32:
    case IR::Opcode::BoundImageAtomicExchange32:
    case IR::Opcode::BoundImageAtomicWord32:
    case IR::Opcode::BoundImageAtomicPair:
        return false;
    default:
        throw InvalidArgument("Invalid opcode {}", inst.GetOpcode());
    }
}

bool IsTextureInstruction(const IR::Inst& inst) {
    return IndexedInstruction(inst) != IR::Opcode::Void;
}

std::optional<ConstBufferAddr> TryGetConstBuffer(const IR::Inst* inst, Environment& env);

std::optional<ConstBufferAddr> Track(const IR::Value& value, Environment& env) {
    return IR::BreadthFirstSearch(
        value, [&env](const IR::Inst* inst) { return TryGetConstBuffer(inst, env); });
}

std::optional<u32> TryGetConstant(IR::Value& value, Environment& env) {
    const IR::Inst* inst = value.InstRecursive();
    if (inst->GetOpcode() != IR::Opcode::GetCbufU32) {
        return std::nullopt;
    }
    const IR::Value index{inst->Arg(0)};
    const IR::Value offset{inst->Arg(1)};
    if (!index.IsImmediate()) {
        return std::nullopt;
    }
    if (!offset.IsImmediate()) {
        return std::nullopt;
    }
    const auto index_number = index.U32();
    if (index_number != 1) {
        return std::nullopt;
    }
    const auto offset_number = offset.U32();
    return env.ReadCbufValue(index_number, offset_number);
}

/// (swvm) The part of a word that ends up in the bits @taken after a shift left by @shift, if they are one after another
std::optional<u32> PartOf(u32 taken, u32 shift) {
    const u32 first{static_cast<u32>(std::countr_zero(taken))};
    const u32 end{32 - static_cast<u32>(std::countl_zero(taken))};
    if (shift >= 32 || first < shift || first >= end || static_cast<u32>(std::popcount(taken)) != end - first) {
        return std::nullopt;
    }
    return MakePart(shift, first - shift, end == 32 ? 32 : end - shift);
}

/// (swvm) (@addr's handle & @mask) << @shift, if that is one still
std::optional<ConstBufferAddr> Narrowed(ConstBufferAddr addr, u32 mask, u32 shift) {
    const auto narrow{[&](u32& part) {
        const auto narrowed{PartOf((TakePart(~0U, part) & mask) << shift, (part & 31) + shift)};
        part = narrowed.value_or(0);
        return narrowed.has_value();
    }};
    if (!narrow(addr.part) || (addr.has_secondary && !narrow(addr.secondary_part))) {
        return std::nullopt;
    }
    return addr;
}

std::optional<ConstBufferAddr> TryGetConstBuffer(const IR::Inst* inst, Environment& env) {
    switch (inst->GetOpcode()) {
    default:
        return std::nullopt;
    case IR::Opcode::BitwiseOr32: {
        std::optional lhs{Track(inst->Arg(0), env)};
        std::optional rhs{Track(inst->Arg(1), env)};
        if (!lhs || !rhs) {
            return std::nullopt;
        }
        if (lhs->has_secondary || rhs->has_secondary) {
            return std::nullopt;
        }
        if (lhs->count > 1 || rhs->count > 1) {
            return std::nullopt;
        }
        /* (swvm) The texture's, with bit 0, first. */
        const auto lowest_bit{[](u32 part) { return std::countr_zero(TakePart(~0U, part)); }};
        const int lhs_bit{lowest_bit(lhs->part)}, rhs_bit{lowest_bit(rhs->part)};
        if (lhs_bit > rhs_bit ||
            (lhs_bit == rhs_bit && (lhs->index > rhs->index || lhs->offset > rhs->offset))) {
            std::swap(lhs, rhs);
        }
        return ConstBufferAddr{
            .index = lhs->index,
            .offset = lhs->offset,
            .part = lhs->part,
            .secondary_index = rhs->index,
            .secondary_offset = rhs->offset,
            .secondary_part = rhs->part,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = true,
        };
    }
    case IR::Opcode::ShiftLeftLogical32: {
        const IR::Value shift{inst->Arg(1)};
        if (!shift.IsImmediate()) {
            return std::nullopt;
        }
        std::optional lhs{Track(inst->Arg(0), env)};
        if (lhs) {
            return Narrowed(*lhs, ~0U, shift.U32() & 31);
        }
        return lhs;
        break;
    }
    case IR::Opcode::BitwiseAnd32: {
        IR::Value op1{inst->Arg(0)};
        IR::Value op2{inst->Arg(1)};
        if (op1.IsImmediate()) {
            std::swap(op1, op2);
        }
        if (!op2.IsImmediate() && !op1.IsImmediate()) {
            do {
                auto try_index = TryGetConstant(op1, env);
                if (try_index) {
                    op1 = op2;
                    op2 = IR::Value{*try_index};
                    break;
                }
                auto try_index_2 = TryGetConstant(op2, env);
                if (try_index_2) {
                    op2 = IR::Value{*try_index_2};
                    break;
                }
                return std::nullopt;
            } while (false);
        }
        std::optional lhs{Track(op1, env)};
        if (lhs) {
            return Narrowed(*lhs, op2.U32(), 0);
        }
        return lhs;
        break;
    }
    case IR::Opcode::GetCbufU32x2:
    case IR::Opcode::GetCbufU32:
        break;
    }
    const IR::Value index{inst->Arg(0)};
    const IR::Value offset{inst->Arg(1)};
    if (!index.IsImmediate()) {
        // Reading a bindless texture from variable indices is valid
        // but not supported here at the moment
        return std::nullopt;
    }
    if (offset.IsImmediate()) {
        return ConstBufferAddr{
            .index = index.U32(),
            .offset = offset.U32(),
            .part = 0,
            .secondary_index = 0,
            .secondary_offset = 0,
            .secondary_part = 0,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = false,
        };
    }
    IR::Inst* const offset_inst{offset.InstRecursive()};
    if (offset_inst->GetOpcode() != IR::Opcode::IAdd32) {
        return std::nullopt;
    }
    u32 base_offset{};
    IR::U32 dynamic_offset;
    if (offset_inst->Arg(0).IsImmediate()) {
        base_offset = offset_inst->Arg(0).U32();
        dynamic_offset = IR::U32{offset_inst->Arg(1)};
    } else if (offset_inst->Arg(1).IsImmediate()) {
        base_offset = offset_inst->Arg(1).U32();
        dynamic_offset = IR::U32{offset_inst->Arg(0)};
    } else {
        return std::nullopt;
    }
    return ConstBufferAddr{
        .index = index.U32(),
        .offset = base_offset,
        .part = 0,
        .secondary_index = 0,
        .secondary_offset = 0,
        .secondary_part = 0,
        .dynamic_offset = dynamic_offset,
        .count = 8,
        .has_secondary = false,
    };
}

TextureInst MakeInst(Environment& env, IR::Block* block, IR::Inst& inst) {
    ConstBufferAddr addr;
    if (IsBindless(inst)) {
        const std::optional<ConstBufferAddr> track_addr{Track(inst.Arg(0), env)};
        if (!track_addr) {
            throw NotImplementedException("Failed to track bindless texture constant buffer");
        }
        addr = *track_addr;
    } else {
        addr = ConstBufferAddr{
            .index = env.TextureBoundBuffer(),
            .offset = inst.Arg(0).U32(),
            .part = 0,
            .secondary_index = 0,
            .secondary_offset = 0,
            .secondary_part = 0,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = false,
        };
    }
    return TextureInst{
        .cbuf = addr,
        .inst = &inst,
        .block = block,
    };
}

u32 GetTextureHandle(Environment& env, const ConstBufferAddr& cbuf) {
    const u32 secondary_index{cbuf.has_secondary ? cbuf.secondary_index : cbuf.index};
    const u32 secondary_offset{cbuf.has_secondary ? cbuf.secondary_offset : cbuf.offset};
    return env.ReadTextureHandle(cbuf.index, cbuf.offset, cbuf.part, secondary_index, secondary_offset,
                                 cbuf.has_secondary ? cbuf.secondary_part : cbuf.part);
}

TextureType ReadTextureType(Environment& env, const ConstBufferAddr& cbuf) {
    return env.ReadTextureType(GetTextureHandle(env, cbuf));
}

/* (swvm) The type of an array of textures: its first element's that is a texture (else its first's). */
TextureType ReadArrayType(Environment& env, const ConstBufferAddr& cbuf) {
    for (u32 k = 0; cbuf.count > 1 && k < cbuf.count; ++k) {
        ConstBufferAddr element{cbuf};
        element.offset += k << DESCRIPTOR_SIZE_SHIFT;
        element.secondary_offset += k << DESCRIPTOR_SIZE_SHIFT;
        const u32 handle{GetTextureHandle(env, element)};
        if ((env.ReadTextureHeaderBits(handle) & Environment::NO_TEXTURE) == 0) {
            return env.ReadTextureType(handle);
        }
    }
    return ReadTextureType(env, cbuf);
}

/* (swvm) Border colours alike bit for bit (an integer texture's may hold a NaN's bits). */
bool SameBits(const std::array<f32, 4>& a, const std::array<f32, 4>& b) {
    return std::bit_cast<std::array<u32, 4>>(a) == std::bit_cast<std::array<u32, 4>>(b);
}

bool IsTexturePixelFormatInteger(Environment& env, const ConstBufferAddr& cbuf) {
    return env.IsTexturePixelFormatInteger(GetTextureHandle(env, cbuf));
}

/* (swvm) */
bool IsTexturePixelFormatSigned(Environment& env, const ConstBufferAddr& cbuf) {
    return env.IsTexturePixelFormatSigned(GetTextureHandle(env, cbuf));
}

class Descriptors {
public:
    explicit Descriptors(TextureBufferDescriptors& texture_buffer_descriptors_,
                         ImageBufferDescriptors& image_buffer_descriptors_,
                         TextureDescriptors& texture_descriptors_,
                         ImageDescriptors& image_descriptors_)
        : texture_buffer_descriptors{texture_buffer_descriptors_},
          image_buffer_descriptors{image_buffer_descriptors_},
          texture_descriptors{texture_descriptors_}, image_descriptors{image_descriptors_} {}

    u32 Add(const TextureBufferDescriptor& desc) {
        return Add(texture_buffer_descriptors, desc, [&desc](const auto& existing) {
            return desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset &&
                   desc.part == existing.part &&
                   desc.secondary_cbuf_index == existing.secondary_cbuf_index &&
                   desc.secondary_cbuf_offset == existing.secondary_cbuf_offset &&
                   desc.secondary_part == existing.secondary_part &&
                   desc.count == existing.count && desc.size_shift == existing.size_shift &&
                   desc.has_secondary == existing.has_secondary && desc.components == existing.components;
        });
    }

    u32 Add(const ImageBufferDescriptor& desc) {
        const u32 index{Add(image_buffer_descriptors, desc, [&desc](const auto& existing) {
            return desc.format == existing.format && desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.size_shift == existing.size_shift;
        })};
        image_buffer_descriptors[index].is_written |= desc.is_written;
        image_buffer_descriptors[index].is_read |= desc.is_read;
        image_buffer_descriptors[index].is_integer |= desc.is_integer;
        image_buffer_descriptors[index].is_signed |= desc.is_signed; /* (swvm) */
        image_buffer_descriptors[index].is_atomic |= desc.is_atomic;
        return index;
    }

    u32 Add(const TextureDescriptor& desc) {
        const u32 index{Add(texture_descriptors, desc, [&desc](const auto& existing) {
            return desc.type == existing.type && desc.is_depth == existing.is_depth &&
                   desc.has_secondary == existing.has_secondary &&
                   desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset &&
                   desc.part == existing.part &&
                   desc.secondary_cbuf_index == existing.secondary_cbuf_index &&
                   desc.secondary_cbuf_offset == existing.secondary_cbuf_offset &&
                   desc.secondary_part == existing.secondary_part &&
                   desc.count == existing.count && desc.size_shift == existing.size_shift &&
                   desc.custom_border == existing.custom_border && SameBits(desc.border_color, existing.border_color) &&
                   desc.compare_func == existing.compare_func &&
                   desc.element_borders.size() == existing.element_borders.size() &&
                   std::ranges::equal(desc.element_borders, existing.element_borders, SameBits) &&
                   desc.element_compare_funcs == existing.element_compare_funcs &&
                   desc.depth_compare == existing.depth_compare && desc.srgb_mask == existing.srgb_mask &&
                   desc.levels == existing.levels && desc.element_reads == existing.element_reads &&
                   desc.components == existing.components;
        })};
        // TODO: Read this from TIC
        texture_descriptors[index].is_multisample |= desc.is_multisample;
        texture_descriptors[index].past_sampler |= desc.past_sampler;
        texture_descriptors[index].gathered |= desc.gathered;
        return index;
    }

    u32 Add(const ImageDescriptor& desc) {
        const u32 index{Add(image_descriptors, desc, [&desc](const auto& existing) {
            return desc.type == existing.type && desc.format == existing.format &&
                   desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.size_shift == existing.size_shift;
        })};
        image_descriptors[index].is_written |= desc.is_written;
        image_descriptors[index].is_read |= desc.is_read;
        image_descriptors[index].is_integer |= desc.is_integer;
        image_descriptors[index].is_signed |= desc.is_signed; /* (swvm) */
        image_descriptors[index].is_atomic |= desc.is_atomic;
        return index;
    }

private:
    template <typename Descriptors, typename Descriptor, typename Func>
    static u32 Add(Descriptors& descriptors, const Descriptor& desc, Func&& pred) {
        // TODO: Handle arrays
        const auto it{std::ranges::find_if(descriptors, pred)};
        if (it != descriptors.end()) {
            return static_cast<u32>(std::distance(descriptors.begin(), it));
        }
        descriptors.push_back(desc);
        return static_cast<u32>(descriptors.size()) - 1;
    }

    TextureBufferDescriptors& texture_buffer_descriptors;
    ImageBufferDescriptors& image_buffer_descriptors;
    TextureDescriptors& texture_descriptors;
    ImageDescriptors& image_descriptors;
};

/*
 * (swvm) The components of an array of textures' elements (TextureComponent), from what each one's header says
 * (Environment::ReadTextureHeaderBits). An element that is no texture is as the others: whatever is bound then.
 */
class Components {
public:
    void Add(u32 header_bits) {
        if ((header_bits & Environment::NO_TEXTURE) == 0) {
            const auto component{(header_bits & Environment::STENCIL_TEXTURE) != 0 ? TextureComponent::Uint
                                 : (header_bits & 0x80) == 0                       ? TextureComponent::Float
                                 : (header_bits & 0x100) != 0                      ? TextureComponent::Int
                                                                                   : TextureComponent::Uint};
            packed |= static_cast<u32>(component) << (2 * count);
            if (known == 0) {
                first = component;
            }
            known |= 1U << count;
        }
        ++count;
    }

    [[nodiscard]] u32 Packed() const {
        u32 result{packed};
        for (u32 k = 0; k < count; ++k) {
            result |= (known & (1U << k)) == 0 ? static_cast<u32>(first) << (2 * k) : 0;
        }
        return result;
    }

private:
    static_assert(DESCRIPTOR_SIZE * 2 <= 32);
    u32 packed{};
    u32 known{};
    u32 count{};
    TextureComponent first{TextureComponent::Float};
};

} // Anonymous namespace

void TexturePass(Environment& env, IR::Program& program) {
    TextureInstVector to_replace;
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsTextureInstruction(inst)) {
                continue;
            }
            to_replace.push_back(MakeInst(env, block, inst));
        }
    }
    // Sort instructions to visit textures by constant buffer index, then by offset
    std::ranges::sort(to_replace, [](const auto& lhs, const auto& rhs) {
        return lhs.cbuf.offset < rhs.cbuf.offset;
    });
    std::stable_sort(to_replace.begin(), to_replace.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.cbuf.index < rhs.cbuf.index;
    });
    Descriptors descriptors{
        program.info.texture_buffer_descriptors,
        program.info.image_buffer_descriptors,
        program.info.texture_descriptors,
        program.info.image_descriptors,
    };
    for (TextureInst& texture_inst : to_replace) {
        // TODO: Handle arrays
        IR::Inst* const inst{texture_inst.inst};
        inst->ReplaceOpcode(IndexedInstruction(*inst));

        const auto& cbuf{texture_inst.cbuf};
        auto flags{inst->Flags<IR::TextureInstInfo>()};
        bool is_multisample{false};
        switch (inst->GetOpcode()) {
        case IR::Opcode::ImageQueryDimensions:
            if (flags.queries_samples != 0) {
                /* (swvm) (of an array of textures, its first's) */
                IR::IREmitter ir{*texture_inst.block, IR::Block::InstructionList::s_iterator_to(*inst)};
                const IR::U32 zero{ir.Imm32(0)};
                inst->ReplaceUsesWith(ir.CompositeConstruct(
                    zero, zero, ir.Imm32(env.ReadTextureSamples(GetTextureHandle(env, cbuf))), zero));
                continue;
            }
            flags.type.Assign(ReadArrayType(env, cbuf));
            inst->SetFlags(flags);
            break;
        case IR::Opcode::ImageSampleImplicitLod:
        case IR::Opcode::ImageSampleExplicitLod:
        case IR::Opcode::ImageSampleDrefImplicitLod:
        case IR::Opcode::ImageSampleDrefExplicitLod:
        case IR::Opcode::ImageGather:
        case IR::Opcode::ImageGatherDref:
        case IR::Opcode::ImageQueryLod:
        case IR::Opcode::ImageGradient:
            /* (swvm) Coordinates in texels: the backend divides them by the texture's size. */
            if (flags.type == TextureType::Color2D && ReadArrayType(env, cbuf) == TextureType::Color2DRect) {
                flags.type.Assign(TextureType::Color2DRect);
                inst->SetFlags(flags);
            }
            break;
        case IR::Opcode::ImageFetch:
            if (flags.type == TextureType::Color2D || flags.type == TextureType::Color2DRect ||
                flags.type == TextureType::ColorArray2D) {
                is_multisample = !inst->Arg(4).IsEmpty();
            } else {
                inst->SetArg(4, IR::U32{});
            }
            if (flags.type != TextureType::Color1D) {
                break;
            }
            if (ReadArrayType(env, cbuf) == TextureType::Buffer) {
                // Replace with the bound texture type only when it's a texture buffer
                // If the instruction is 1D and the bound type is 2D, don't change the code and let
                // the rasterizer robustness handle it
                // This happens on Fire Emblem: Three Houses
                flags.type.Assign(TextureType::Buffer);
            }
            break;
        default:
            break;
        }
        u32 index;
        switch (inst->GetOpcode()) {
        case IR::Opcode::ImageRead:
        case IR::Opcode::ImageAtomicIAdd32:
        case IR::Opcode::ImageAtomicSMin32:
        case IR::Opcode::ImageAtomicUMin32:
        case IR::Opcode::ImageAtomicSMax32:
        case IR::Opcode::ImageAtomicUMax32:
        case IR::Opcode::ImageAtomicInc32:
        case IR::Opcode::ImageAtomicDec32:
        case IR::Opcode::ImageAtomicAnd32:
        case IR::Opcode::ImageAtomicOr32:
        case IR::Opcode::ImageAtomicXor32:
        case IR::Opcode::ImageAtomicExchange32:
        case IR::Opcode::ImageAtomicWord32:
        case IR::Opcode::ImageAtomicPair:
        case IR::Opcode::ImageWrite: {
            if (cbuf.has_secondary) {
                throw NotImplementedException("Unexpected separate sampler");
            }
            const bool is_written{inst->GetOpcode() != IR::Opcode::ImageRead};
            const bool is_read{inst->GetOpcode() != IR::Opcode::ImageWrite};
            const bool is_integer{IsTexturePixelFormatInteger(env, cbuf)};
            /* (swvm) Typeless (formatted) access is of the texels' own component type. */
            const bool is_signed{flags.image_format == ImageFormat::Typeless && is_integer &&
                                 IsTexturePixelFormatSigned(env, cbuf)};
            const bool is_atomic{is_written && is_read};
            if (inst->GetOpcode() == IR::Opcode::ImageRead && flags.image_format == ImageFormat::Typeless) {
                flags.no_alpha.Assign(env.IsTextureWithoutAlpha(GetTextureHandle(env, cbuf)) ? 1 : 0);
            }
            if (flags.type == TextureType::Buffer) {
                index = descriptors.Add(ImageBufferDescriptor{
                    .format = flags.image_format,
                    .is_written = is_written,
                    .is_read = is_read,
                    .is_integer = is_integer,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .count = cbuf.count,
                    .size_shift = DESCRIPTOR_SIZE_SHIFT,
                    .is_signed = is_signed,
                    .is_atomic = is_atomic,
                });
            } else {
                index = descriptors.Add(ImageDescriptor{
                    .type = flags.type,
                    .format = flags.image_format,
                    .is_written = is_written,
                    .is_read = is_read,
                    .is_integer = is_integer,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .count = cbuf.count,
                    .size_shift = DESCRIPTOR_SIZE_SHIFT,
                    .is_signed = is_signed,
                    .is_atomic = is_atomic,
                });
            }
            break;
        }
        default:
            if (flags.type == TextureType::Buffer) {
                Components components;
                for (u32 k = 0; k < cbuf.count; ++k) {
                    ConstBufferAddr element{cbuf};
                    element.offset += k << DESCRIPTOR_SIZE_SHIFT;
                    element.secondary_offset += k << DESCRIPTOR_SIZE_SHIFT;
                    components.Add(env.ReadTextureHeaderBits(GetTextureHandle(env, element)));
                }
                index = descriptors.Add(TextureBufferDescriptor{
                    .has_secondary = cbuf.has_secondary,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .part = cbuf.part,
                    .secondary_cbuf_index = cbuf.secondary_index,
                    .secondary_cbuf_offset = cbuf.secondary_offset,
                    .secondary_part = cbuf.secondary_part,
                    .count = cbuf.count,
                    .size_shift = DESCRIPTOR_SIZE_SHIFT,
                    .components = components.Packed(),
                });
            } else {
                /* (swvm) A border the host's samplers have not: a colour, or the depth a comparison is against (its
                 * red); of an array of textures, each one's, if any is. */
                std::optional<std::array<f32, 4>> border;
                u32 compare_func{};
                std::vector<std::array<f32, 4>> element_borders;
                std::vector<u32> element_compare_funcs;
                if (cbuf.count == 1 && flags.is_depth == 0) {
                    border = env.ReadTextureBorder(GetTextureHandle(env, cbuf));
                } else if (cbuf.count == 1) {
                    if (const auto depth{env.ReadSamplerBorder(GetTextureHandle(env, cbuf), true)};
                        depth && depth->custom) {
                        border = depth->color;
                        compare_func = depth->compare_func;
                    }
                } else {
                    bool custom{};
                    for (u32 k = 0; k < cbuf.count; ++k) {
                        ConstBufferAddr element{cbuf};
                        element.offset += k << DESCRIPTOR_SIZE_SHIFT;
                        element.secondary_offset += k << DESCRIPTOR_SIZE_SHIFT;
                        const auto b{env.ReadSamplerBorder(GetTextureHandle(env, element), flags.is_depth != 0)};
                        custom |= b && b->custom;
                        element_borders.push_back(b ? b->color : std::array<f32, 4>{});
                        element_compare_funcs.push_back(b ? b->compare_func : 0);
                    }
                    if (custom) {
                        border = element_borders[0];
                        compare_func = element_compare_funcs[0];
                    } else {
                        element_borders.clear();
                        element_compare_funcs.clear();
                    }
                }
                /* (swvm) How it compares (of an array, its elements' if they agree: else as the host does). */
                DepthCompare depth_compare;
                for (u32 k = 0; flags.is_depth != 0 && k < cbuf.count; ++k) {
                    ConstBufferAddr element{cbuf};
                    element.offset += k << DESCRIPTOR_SIZE_SHIFT;
                    element.secondary_offset += k << DESCRIPTOR_SIZE_SHIFT;
                    const DepthCompare c{env.ReadDepthCompare(GetTextureHandle(env, element))};
                    if (k && c != depth_compare) {
                        depth_compare = {};
                        break;
                    }
                    depth_compare = c;
                }
                /*
                 * (swvm) How it is read, and the levels the shader filters between: of an array, each element (one that is
                 * no texture as the first that is, but for the ones of its swizzle: whatever is bound then is zeros).
                 */
                constexpr u32 COMPONENTS = Environment::STENCIL_TEXTURE | Environment::NO_TEXTURE;
                u32 srgb_mask = 0, levels = 0;
                std::vector<std::array<u32, 2>> element_reads;
                Components components;
                if (flags.is_depth == 0) {
                    u32 known = 0, first = cbuf.count;
                    for (u32 k = 0; k < cbuf.count; ++k) {
                        ConstBufferAddr element{cbuf};
                        element.offset += k << DESCRIPTOR_SIZE_SHIFT;
                        element.secondary_offset += k << DESCRIPTOR_SIZE_SHIFT;
                        const u32 handle{GetTextureHandle(env, element)};
                        const u32 bits{env.ReadTextureSrgb(handle)};
                        components.Add(bits);
                        /* (Stencil: integers, not filtered as those are.) */
                        const u32 m{(bits & ~COMPONENTS) | ((bits & Environment::STENCIL_TEXTURE) != 0 ? 0x80 : 0)};
                        element_reads.push_back({m, (m & 0x10000) != 0 ? env.ReadSamplerLevels(handle) : 0});
                        if ((bits & Environment::NO_TEXTURE) == 0) {
                            known |= 1U << k;
                            first = std::min(first, k);
                        }
                    }
                    bool agree{true};
                    u32 texel_border{0x40};
                    for (u32 k = 0; k < cbuf.count; ++k) {
                        if (first < cbuf.count && (known & (1U << k)) == 0) {
                            element_reads[k] = element_reads[first];
                            element_reads[k][0] &= ~0xf000U;
                        }
                        agree &= element_reads[k] == element_reads[0];
                        texel_border &= element_reads[k][0];
                    }
                    if (agree) {
                        srgb_mask = element_reads[0][0];
                        levels = element_reads[0][1];
                        element_reads.clear();
                    } else {
                        /* (The coordinates are the array's: a border of texels only if all have it.) */
                        srgb_mask = texel_border;
                        for (auto& read : element_reads) {
                            read[0] = (read[0] & ~0x40U) | texel_border;
                        }
                    }
                }
                if (depth_compare.texel_border) {
                    srgb_mask |= 0x40;
                }
                index = descriptors.Add(TextureDescriptor{
                    .type = flags.type,
                    .is_depth = flags.is_depth != 0,
                    .is_multisample = is_multisample,
                    .has_secondary = cbuf.has_secondary,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .part = cbuf.part,
                    .secondary_cbuf_index = cbuf.secondary_index,
                    .secondary_cbuf_offset = cbuf.secondary_offset,
                    .secondary_part = cbuf.secondary_part,
                    .count = cbuf.count,
                    .size_shift = DESCRIPTOR_SIZE_SHIFT,
                    .custom_border = border.has_value(),
                    .border_color = border.value_or(std::array<f32, 4>{}),
                    .compare_func = compare_func,
                    .element_borders = std::move(element_borders),
                    .element_compare_funcs = std::move(element_compare_funcs),
                    .depth_compare = depth_compare,
                    .srgb_mask = srgb_mask,
                    .levels = levels,
                    .element_reads = std::move(element_reads),
                    .past_sampler = inst->GetOpcode() == IR::Opcode::ImageFetch ||
                                    inst->GetOpcode() == IR::Opcode::ImageQueryDimensions ||
                                    inst->GetOpcode() == IR::Opcode::ImageQueryLod,
                    .gathered = inst->GetOpcode() == IR::Opcode::ImageGather ||
                                inst->GetOpcode() == IR::Opcode::ImageGatherDref,
                    .components = components.Packed(),
                });
            }
            break;
        }
        flags.descriptor_index.Assign(index);
        inst->SetFlags(flags);

        if (cbuf.count > 1) {
            const auto insert_point{IR::Block::InstructionList::s_iterator_to(*inst)};
            IR::IREmitter ir{*texture_inst.block, insert_point};
            const IR::U32 shift{ir.Imm32(std::countr_zero(DESCRIPTOR_SIZE))};
            inst->SetArg(0, ir.UMin(ir.ShiftRightArithmetic(cbuf.dynamic_offset, shift),
                                    ir.Imm32(DESCRIPTOR_SIZE - 1)));
        } else {
            inst->SetArg(0, IR::Value{});
        }
    }
}

void JoinTextureInfo(Info& base, Info& source) {
    Descriptors descriptors{
        base.texture_buffer_descriptors,
        base.image_buffer_descriptors,
        base.texture_descriptors,
        base.image_descriptors,
    };
    for (auto& desc : source.texture_buffer_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.image_buffer_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.texture_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.image_descriptors) {
        descriptors.Add(desc);
    }
}

} // namespace Shader::Optimization
