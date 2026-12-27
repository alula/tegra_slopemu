/*
 * Tegra X1 GM20B GPU core: texture headers (TIC) and formats.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "surface.h"

namespace tegra_gpu {

/* Host formats textures are uploaded as; the renderer maps them. */
enum class HostFormat : uint32_t {
    RGBA8, RGBA8_SRGB, RGBA8_SNORM, RGBA8UI,
    B5G6R5, A1B5G5R5, A5B5G5R1, A4B4G4R4, RGB10A2,
    R8, R8_SNORM, R8UI, RG8, RG8_SNORM,
    RGBA16F, RGBA16, R16F, R16, RG16F, RG16,
    R11G11B10F, RGB9E5, RGBA32F, RGBA32UI, R32F, R32UI, RG32F, RG32UI,
    BC1, BC1_SRGB, BC2, BC2_SRGB, BC3, BC3_SRGB,
    BC4, BC4_SNORM, BC5, BC5_SNORM, BC6H_UF16, BC7, BC7_SRGB,
    D32F, D16, /* depth: sampled as depth, or compared against */
    RGBA16_SNORM, RG16_SNORM, R16_SNORM,
    /* The rest of Ryujinx's (FormatTable.cs) that Metal has. */
    RGBA8I, R8I, RG8UI, RG8I, RGBA16UI, RGBA16I, R16UI, R16I, RG16UI, RG16I, RGBA32I, R32I, RG32I, RGB10A2UI,
    BC6H_SF16,
    ETC2_RGB8, ETC2_RGB8_SRGB, ETC2_RGB8A1, ETC2_RGB8A1_SRGB, EAC_RGBA8, EAC_RGBA8_SRGB,
    EAC_R11, EAC_R11_SNORM, EAC_RG11, EAC_RG11_SNORM,
    /*
     * Depth and stencil, 24-bit depth or 32-bit float: sampled only from the depth targets the GPU drew
     * (which hold them as Depth32Float_Stencil8), as depth or as stencil (TextureData.stencil).
     */
    D24S8, D32FS8,
    /* ASTC, uploaded as its blocks (Metal's ASTC LDR formats): each block size, linear then sRGB. */
    ASTC_4x4, ASTC_4x4_SRGB, ASTC_5x4, ASTC_5x4_SRGB, ASTC_5x5, ASTC_5x5_SRGB, ASTC_6x5, ASTC_6x5_SRGB, ASTC_6x6,
    ASTC_6x6_SRGB, ASTC_8x5, ASTC_8x5_SRGB, ASTC_8x6, ASTC_8x6_SRGB, ASTC_8x8, ASTC_8x8_SRGB, ASTC_10x5,
    ASTC_10x5_SRGB, ASTC_10x6, ASTC_10x6_SRGB, ASTC_10x8, ASTC_10x8_SRGB, ASTC_10x10, ASTC_10x10_SRGB, ASTC_12x10,
    ASTC_12x10_SRGB, ASTC_12x12, ASTC_12x12_SRGB,
};

/* Whether @f is an ASTC format, and if so an sRGB one. */
inline bool is_astc_format(HostFormat f) { return f >= HostFormat::ASTC_4x4 && f <= HostFormat::ASTC_12x12_SRGB; }
inline bool is_astc_srgb(HostFormat f)
{
    return is_astc_format(f) && (uint32_t(f) - uint32_t(HostFormat::ASTC_4x4)) % 2;
}

/* Whether Metal decodes textures of @f as sRGB. */
inline bool is_srgb_format(HostFormat f)
{
    using H = HostFormat;
    return is_astc_srgb(f) || f == H::RGBA8_SRGB || f == H::BC1_SRGB || f == H::BC2_SRGB || f == H::BC3_SRGB ||
           f == H::BC7_SRGB || f == H::ETC2_RGB8_SRGB || f == H::ETC2_RGB8A1_SRGB || f == H::EAC_RGBA8_SRGB;
}

inline bool is_depth_format(HostFormat f)
{
    return f == HostFormat::D32F || f == HostFormat::D16 || f == HostFormat::D24S8 || f == HostFormat::D32FS8;
}

/* Whether @f has stencil besides depth (sampled from a depth target alone, never uploaded). */
inline bool is_depth_stencil_format(HostFormat f) { return f == HostFormat::D24S8 || f == HostFormat::D32FS8; }

enum : uint8_t {
    kExpandNone,
    kExpandRgb32, /* R32G32B32: to R32G32B32A32, alpha 1 */
    kExpandG4R4,  /* G4R4: to R8G8B8A8, blue and alpha 0 (as Ryujinx's ConvertR4G4ToR4G4B4A4) */
};

struct TextureFormat {
    HostFormat host;
    uint32_t block_width;  /* texels per block, 1 if uncompressed */
    uint32_t block_height;
    uint32_t block_bytes;
    bool compressed; /* uploaded as compressed blocks */
    bool astc;       /* ASTC: uploaded as its blocks; a 3D texture's decoded to RGBA8 first (gather_volume) */
    /* Of a format with no host format: converted before upload (expand_texels), to texels of @host. */
    uint8_t expand = kExpandNone;
    /*
     * Block formats decoded on upload as the console decodes them (BcKind, bc_decode.h: the detiler's tegra_decode_bc,
     * a 3D texture's in gather_volume), memory in blocks, @host what they decode to: BC1-BC3 RGBA8 (sRGB), BC4/BC5
     * and EAC R11/RG11 R16/RG16 (snorm), with gpu_exact; bc_fixed kinds (BC7, and BC2/BC3 without gpu_exact) kept native,
     * their blocks fixed (bc_fix_blocks).
     */
    uint8_t bc = 0;
};

/* A decoded texture header. */
struct Tic {
    uint32_t raw[8];

    uint32_t format() const { return raw[0] & 0x7f; }
    uint32_t r_type() const { return (raw[0] >> 7) & 7; }
    /* Swizzle source of component @c (0..3). */
    uint32_t swizzle(uint32_t c) const { return (raw[0] >> (19 + 3 * c)) & 7; }
    uint64_t address() const { return raw[1] | (uint64_t(raw[2] & 0xffff) << 32); }
    uint32_t header_version() const { return (raw[2] >> 21) & 7; }
    /* BORDER_SIZE: 7 the sampler's colour; else (0 and 3 measured) a stored border of texels around the image. */
    uint32_t border_size() const { return (raw[4] >> 29) & 7; }
    bool pitch_linear() const { return header_version() == 1 || header_version() == 2; }
    uint32_t pitch() const { return (raw[3] & 0xffff) << 5; }
    uint32_t block_height_log2() const { return (raw[3] >> 3) & 7; }
    uint32_t block_depth_log2() const { return (raw[3] >> 6) & 7; }
    uint32_t tile_width_spacing() const { return (raw[3] >> 10) & 7; }
    uint32_t levels() const { return pitch_linear() ? 1 : ((raw[3] >> 28) & 0xf) + 1; }
    bool cubes() const { return type() == 3 || type() == 8; } /* a cube, or an array of them: 6 layers each */
    /* The levels sampled, of those: from the base level to the max level, inclusive (Ryujinx's). */
    uint32_t base_level() const { return raw[7] & 0xf; }
    uint32_t max_level() const { return (raw[7] >> 4) & 0xf; }
    /* The MSAA mode (set_msaa's): width() x height() are pixels, of samples memory holds more. */
    uint32_t msaa_mode() const { return (raw[7] >> 8) & 0xf; }
    /*
     * The stored size: of a texture whose border is texels (texel_border), with that ring (2 more each way; logical
     * texel i is the stored i + 1: gputest compare_probe border_size*).
     */
    uint32_t width() const { return (raw[4] & 0xffff) + 1 + (texel_border() ? 2 : 0); }
    bool srgb() const { return (raw[4] >> 22) & 1; }
    uint32_t type() const { return (raw[4] >> 23) & 0xf; }
    uint32_t height() const { return (raw[5] & 0xffff) + 1 + (texel_border() && type() != 0 && type() != 4 ? 2 : 0); }
    /* Border texels (border_size not 7), as measured: of 1D and 2D textures and their arrays (not buffers). */
    bool texel_border() const
    {
        const uint32_t t = (raw[4] >> 23) & 0xf;
        return border_size() != 7 && header_version() != 0 && (t == 0 || t == 1 || t == 4 || t == 5 || t == 7);
    }
    uint32_t depth() const { return ((raw[5] >> 16) & 0x3fff) + 1; }
};

std::optional<TextureFormat> texture_format(const Tic &tic);

/*
 * Block height (log2, in GOBs) of level @level of a block linear texture:
 * levels of mipmapped textures use less than the header's when small.
 */
uint32_t texture_level_block_height(const Tic &tic, const TextureFormat &format, uint32_t level);
/* Level @level's rows padded to 2^n GOBs (Surface::tile_width_log2), as Ryujinx's SizeCalculator. */
uint32_t texture_level_tile_width(const Tic &tic, const TextureFormat &format, uint32_t level);

/* Block depth (log2, in GOBs) of level @level of a block linear 3D texture, as yuzu's AdjustMipBlockSize. */
uint32_t texture_level_block_depth(const Tic &tic, uint32_t level);
/*
 * Whether sampler (TSC) @tsc clamps to a border of a colour Metal's samplers have not (transparent black,
 * opaque black or white): the shader then adds it (Shader::TextureDescriptor::custom_border). @color: its colour.
 */
bool custom_border(const uint32_t tsc[8], float color[4]);
/* Whether sampler (TSC) @tsc clamps to its border on any axis (CLAMP_TO_BORDER or MIRROR_ONCE_BORDER). */
bool clamps_to_border(const uint32_t tsc[8]);
/*
 * What component @c (0-3) of a texture of header @tic held as @host samples, through the swizzle of the host's view
 * (metal/formats.h texture_swizzle): 0-3 that channel of the host texture, 4 a constant 0, 5 a constant 1.
 */
uint32_t view_source(const Tic &tic, HostFormat host, uint32_t c);
/* Whether host textures of @host have no alpha: sampled, 1 there (the host's border texels too). */
bool host_lacks_alpha(HostFormat host);
/*
 * Whether a texture of header @tic held as @host, a format of depth and stencil, is its stencil: as Ryujinx's
 * GetDepthStencilMode, the first component the swizzle takes from red or green says which (NVN's: depth in all but
 * alpha, or stencil in all); red is stencil in the formats whose stencil is the low byte, depth in the rest.
 */
bool samples_stencil(const Tic &tic, HostFormat host);
/* Whether the host format holds integers (Metal's Uint and Sint formats). */
bool host_integer(HostFormat host);
/*
 * SWVM_GPU_EXACT=1: the console's results where Metal's native feature differs only invisibly (a few /255 of
 * rounding), at their cost: BC/EAC decoded by the detiler, fp16/unorm16 blending, Z16/D24 polygon offset, PCF, D24
 * reads quantized and the sRGB read table in the programs (DIFFERENCES "deliberate"). Off by default: Metal's.
 */
bool gpu_exact();
/*
 * The border a colour texture of header @tic reads where its sampler @tsc clamps to it, as the console reads it
 * (measured, tools/gputest border_probe): the sampler's colour at the precision of the texture's format, then
 * through the header's swizzle (surface.cc). False if not modelled (integer and compressed formats).
 */
bool console_border(const Tic &tic, const uint32_t tsc[8], float color[4]);
/*
 * Of a colour texture of header @tic whose sampler @tsc clamps to its border: whether the shader adds the border, as
 * the console's (console_border) is not what the host's view gives of any of Metal's border colours; @add what it
 * adds, as much as a sample took of the border (the console's, less what Metal's transparent black, the sampler's
 * then, gives through the view).
 */
bool shader_border(const Tic &tic, const uint32_t tsc[8], float add[4]);
/*
 * Of a colour texture of header @tic whose sampler @tsc clamps to its border and the shader does not add it
 * (shader_border): which of Metal's border colours (transparent black, opaque black, opaque white) the host's view
 * gives the console's border with; -1 if not modelled (the sampler's colour is then exactly one of them).
 */
int metal_border(const Tic &tic, const uint32_t tsc[8]);
/* The depth a depth texture of format @format (TIC) reads as its border @border: at its precision (measured). */
float console_depth_border(uint32_t format, float border);

/* Where level @level of each layer of a block linear texture starts in it. */
uint64_t texture_level_offset(const Tic &tic, const TextureFormat &format, uint32_t level);

/* Bytes from one layer of a block linear texture to the next. */
uint64_t texture_layer_stride(const Tic &tic, const TextureFormat &format);

/*
 * Levels [0, @levels) of a block linear 3D texture: the bytes they cover, and their texels (blocks)
 * detiled into tightly packed rows, slice after slice, level after level (@offsets: where each starts in @out).
 */
uint64_t texture_volume_size(const Tic &tic, const TextureFormat &format, uint32_t levels);
void texture_volume_detile(const Tic &tic, const TextureFormat &format, uint32_t levels, const uint8_t *raw,
                           std::vector<uint8_t> &out, std::vector<size_t> &offsets);
/*
 * Level @level's layout, as texture_volume_detile has it: its slices as a surface (blocks for pixels; slice 0,
 * at @raw_offset of the levels' bytes), slice z's blocks (z >> its block depth) * @slab_bytes on from there; detiled
 * at @linear_offset of @out.
 */
struct TextureVolumeLevel {
    Surface surface;
    uint32_t depth;
    uint64_t raw_offset, slab_bytes, linear_offset;
};
std::vector<TextureVolumeLevel> texture_volume_levels(const Tic &tic, const TextureFormat &format, uint32_t levels);

} // namespace tegra_gpu
