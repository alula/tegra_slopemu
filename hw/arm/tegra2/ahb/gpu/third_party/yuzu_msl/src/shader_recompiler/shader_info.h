// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <bitset>
#include <map>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ir/type.h"
#include "shader_recompiler/varying_state.h"

namespace Shader {

enum class ReplaceConstant : u32 {
    BaseInstance,
    BaseVertex,
    DrawID,
};

enum class TextureType : u32 {
    Color1D,
    ColorArray1D,
    Color2D,
    ColorArray2D,
    Color3D,
    ColorCube,
    ColorArrayCube,
    Buffer,
    Color2DRect,
};
constexpr u32 NUM_TEXTURE_TYPES = 9;

enum class ImageFormat : u32 {
    Typeless,
    R8_UINT,
    R8_SINT,
    R16_UINT,
    R16_SINT,
    R32_UINT,
    R32G32_UINT,
    R32G32B32A32_UINT,
};

enum class Interpolation {
    Smooth,
    Flat,
    NoPerspective,
};

struct ConstantBufferDescriptor {
    u32 index;
    u32 count;

    auto operator<=>(const ConstantBufferDescriptor&) const = default;
};

struct StorageBufferDescriptor {
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 count;
    bool is_written;
    bool is_read = true; /* (swvm) loaded from or atomics on: not only stored to */
    /* (swvm) Every store to it (written) stores 32 bits of @store_value, an immediate: stores of the same commute. */
    bool store_constant = false;
    u32 store_value = 0;

    auto operator<=>(const StorageBufferDescriptor&) const = default;
};

/// (swvm) What a constant buffer's word gives to a texture handle: its bits [first, end), shifted left. A program joins a
/// texture's handle and a sampler's, (texture & 0xfffff) | (sampler & 0xfff00000), or numbers, texture | (sampler << 20).
/// Bits 0-4 the shift, 5-9 the first bit, 10-14 how many of the last are left out: 0 is the whole word.
constexpr u32 MakePart(u32 shift, u32 first, u32 end) {
    return shift | first << 5 | (32 - end) << 10;
}
constexpr u32 TakePart(u32 word, u32 part) {
    const u32 shift{part & 31}, first{(part >> 5) & 31}, left_out{(part >> 10) & 31};
    return (word & (~0U >> left_out) & (~0U << first)) << shift;
}

/*
 * (swvm) What the components of a sampled texture are, as its header (TIC) has them: a sample's registers hold floats,
 * or integers' bits (sign-extended, of signed ones). An instruction does not say which (the hardware returns what the
 * header says), but the host's textures are declared as of the one or the other.
 */
enum class TextureComponent : u32 {
    Float,
    Uint,
    Int,
};

/* (swvm) That of element @k of an array of textures (of one texture: 0), two bits each in @components. */
constexpr TextureComponent ComponentOf(u32 components, u32 k) {
    return static_cast<TextureComponent>((components >> (2 * k)) & 3);
}

/* (swvm) Whether an array of @count textures has elements of different ones. */
constexpr bool ComponentsDiffer(u32 components, u32 count) {
    for (u32 k = 1; k < count; ++k) {
        if (ComponentOf(components, k) != ComponentOf(components, 0)) {
            return true;
        }
    }
    return false;
}

struct TextureBufferDescriptor {
    bool has_secondary;
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 part;
    u32 secondary_cbuf_index;
    u32 secondary_cbuf_offset;
    u32 secondary_part;
    u32 count;
    u32 size_shift;
    u32 components{}; /* (swvm) each element's TextureComponent (ComponentOf) */

    auto operator<=>(const TextureBufferDescriptor&) const = default;
};
using TextureBufferDescriptors = std::vector<TextureBufferDescriptor>;

struct ImageBufferDescriptor {
    ImageFormat format;
    bool is_written;
    bool is_read;
    bool is_integer;
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 count;
    u32 size_shift;
    /* (swvm) Its texels' components are signed integers (TIC); atomics access it. */
    bool is_signed{};
    bool is_atomic{};

    auto operator<=>(const ImageBufferDescriptor&) const = default;
};
using ImageBufferDescriptors = std::vector<ImageBufferDescriptor>;

/*
 * (swvm) The border a sampler clamps to: whether the host's samplers have it not (custom: the shader adds it), its colour
 * (of a depth-comparing one, the depth in red), and a depth-comparing one's compare function (NV numbering: never,
 * less, equal, less-equal, greater, not-equal, greater-equal, always).
 */
struct SamplerBorder {
    bool custom{};
    std::array<f32, 4> color{};
    u32 compare_func{};
};

/*
 * (swvm) Of a depth-comparing texture: the bits of its unorm depth (24, 16; 0 if float), which the GPU converts the
 * reference to before comparing (as the depth target its writes), and its sampler's compare function.
 */
struct DepthCompare {
    u32 bits{};
    u32 func{};
    /* (swvm) Filtered as the console filters comparisons (swvm_pcf): linear, of the base level alone. */
    bool pcf{};
    /*
     * (swvm) Of D24 compared equal or not equal: its samples are texels (nearest filters), compared by the shader
     * with the texel quantized (swvm_q24), as the console compares the stored 24 bits.
     */
    bool texels{};
    /* (swvm) Its border is texels (TIC BORDER_SIZE not 7): ReadTextureSrgb's 0x40. */
    bool texel_border{};
    auto operator<=>(const DepthCompare&) const = default;
};

struct TextureDescriptor {
    TextureType type;
    bool is_depth;
    bool is_multisample;
    bool has_secondary;
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 part;
    u32 secondary_cbuf_index;
    u32 secondary_cbuf_offset;
    u32 secondary_part;
    u32 count;
    u32 size_shift;
    /* (swvm) Its sampler's border of a colour the host's samplers have not (Environment::ReadTextureBorder). */
    bool custom_border{};
    std::array<f32, 4> border_color{};
    u32 compare_func{}; /* (swvm) of a depth-comparing one's border (SamplerBorder) */
    /* (swvm) Of an array of them (count > 1) one of whose borders the shader adds: each one's (SamplerBorder). */
    std::vector<std::array<f32, 4>> element_borders{};
    std::vector<u32> element_compare_funcs{};
    /* (swvm) Of a depth-comparing one (of an array, its elements' if they agree; else none). */
    DepthCompare depth_compare{};
    /*
     * (swvm) How it is read (ReadTextureSrgb; of an array, if all agree, else element_reads): of one the host decodes as sRGB, the
     * components to map (bits 0-3); of D24 depth, 0x10 or 0x30, its reads to quantize; 0x40, its border is texels
     * (the coordinates one texel in, as the console reads: of depth-compared ones too, from DepthCompare); of
     * integers, 0x80 with ReadTextureSrgb's further bits (signed, filtered, 32-bit, float ones).
     */
    u32 srgb_mask{};
    /* (swvm) Of one whose integers the shader filters between levels (srgb_mask's 0x10000): ReadSamplerLevels. */
    u32 levels{};
    /* (swvm) Of an array whose elements are read differently: each one's srgb_mask and levels. The array's srgb_mask then
     * has only 0x40, if all have it. */
    std::vector<std::array<u32, 2>> element_reads{};
    /* (swvm) Its texels are fetched, or its size or level asked for: not only what its sampler lets through. */
    bool past_sampler{};
    /* (swvm) Gathered from (Metal's gather is of level 0 whatever the sampler's clamps). */
    bool gathered{};
    /* (swvm) Each element's TextureComponent (ComponentOf): of a depth-comparing one, floats. */
    u32 components{};

    /* (swvm) Whether it, or an element of it, is read as @is says of a srgb_mask. */
    template <typename Is>
    [[nodiscard]] bool AnyRead(Is&& is) const {
        for (const auto& read : element_reads) {
            if (is(read[0])) {
                return true;
            }
        }
        return is(srgb_mask);
    }

    auto operator<=>(const TextureDescriptor&) const = default;
};
using TextureDescriptors = std::vector<TextureDescriptor>;

struct ImageDescriptor {
    TextureType type;
    ImageFormat format;
    bool is_written;
    bool is_read;
    bool is_integer;
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 count;
    u32 size_shift;
    /* (swvm) Its texels' components are signed integers (TIC); atomics access it. */
    bool is_signed{};
    bool is_atomic{};

    auto operator<=>(const ImageDescriptor&) const = default;
};
using ImageDescriptors = std::vector<ImageDescriptor>;

/// (swvm) What the host binds storage buffers aligned to: enough for any access, and no more than NVN aligns them to
/// (32), so that none starts in the bytes of what lies before it (its writes would count as writes there too)
constexpr u32 SSBO_ALIGNMENT = 16;

struct Info {
    static constexpr size_t MAX_INDIRECT_CBUFS{14};
    static constexpr size_t MAX_CBUFS{18};

    bool uses_sample_id{};
    bool uses_subgroup_invocation_id{};
    bool uses_subgroup_shuffles{};

    std::array<Interpolation, 32> interpolation{};
    /// (swvm) A fragment program's front diffuse, front specular colours and texture coordinates 0..9 as its header
    /// interpolates them (ImapColor, ImapFixedFncTexture), for the generics they are read through
    std::array<Interpolation, 12> legacy_interpolation{};
    /// (swvm) The fixed-function vectors the header declares (outputs of a vertex, tessellation or geometry program,
    /// inputs of a fragment program): bit 0 front diffuse, 1 front specular, 2 + i texture coordinate i
    u32 legacy_declared{};
    VaryingState loads;
    VaryingState stores;
    VaryingState passthrough;

    std::map<IR::Attribute, IR::Attribute> legacy_stores_mapping;

    bool loads_indexed_attributes{};

    std::array<bool, 8> stores_frag_color{};
    /// (swvm) Of each, the components the program writes (bit 0 red); the others are written as 0
    std::array<u8, 8> stores_frag_components{};
    bool stores_sample_mask{};
    bool stores_frag_depth{};

    bool stores_indexed_attributes{};

    bool stores_global_memory{};

    bool uses_demote_to_helper_invocation{};
    bool uses_subgroup_mask{};
    bool uses_fswzadd{};
    bool uses_global_memory{};

    u32 constant_buffer_mask{};
    std::array<u32, MAX_CBUFS> constant_buffer_used_sizes{};
    u32 nvn_buffer_base{};
    std::bitset<16> nvn_buffer_used{};

    std::vector<ConstantBufferDescriptor>
        constant_buffer_descriptors;
    std::vector<StorageBufferDescriptor> storage_buffers_descriptors;
    TextureBufferDescriptors texture_buffer_descriptors;
    ImageBufferDescriptors image_buffer_descriptors;
    TextureDescriptors texture_descriptors;
    ImageDescriptors image_descriptors;
};

template <typename Descriptors>
u32 NumDescriptors(const Descriptors& descriptors) {
    u32 num{};
    for (const auto& desc : descriptors) {
        num += desc.count;
    }
    return num;
}

} // namespace Shader
