/*
 * Tegra X1 GM20B GPU core: texture headers (TIC) and formats.
 *
 * Format mapping as in yuzu's video_core/texture_cache/format_lookup_table.cpp
 * (Copyright 2019 yuzu Emulator Project, GPL-2.0-or-later).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "texture.h"

#include <algorithm>

namespace tegra_gpu {

namespace {

enum : uint32_t {
    kSnorm = 1,
    kUnorm = 2,
    kSint = 3,
    kUint = 4,
    kFloat = 7,
};

constexpr TextureFormat plain(HostFormat host, uint32_t bytes)
{
    return { host, 1, 1, bytes, false, false };
}

constexpr TextureFormat bc(HostFormat host, uint32_t bytes)
{
    return { host, 4, 4, bytes, true, false };
}

constexpr TextureFormat astc(bool srgb, uint32_t w, uint32_t h)
{
    return { srgb ? HostFormat::RGBA8_SRGB : HostFormat::RGBA8, w, h, 16, false, true };
}

uint32_t div_ceil(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

/* yuzu's AdjustTileSize: shrink a block dimension that exceeds @dimension. */
uint32_t adjust_tile_size(uint32_t shift, uint32_t unit, uint32_t dimension)
{
    if (shift == 0) {
        return 0;
    }
    uint32_t x = unit << (shift - 1);
    if (x >= dimension) {
        while (--shift) {
            x >>= 1;
            if (x < dimension) {
                break;
            }
        }
    }
    return shift;
}

/* Rows of blocks in level @level. */
uint32_t level_rows(const Tic &tic, const TextureFormat &f, uint32_t level)
{
    return div_ceil(std::max(tic.height() >> level, 1u), f.block_height);
}

uint32_t log2_floor(uint32_t v)
{
    uint32_t r = 0;
    while (v >>= 1) {
        r++;
    }
    return r;
}

} // namespace

std::optional<TextureFormat> texture_format(const Tic &tic)
{
    using H = HostFormat;
    const uint32_t t = tic.r_type();
    const bool srgb = tic.srgb();

    switch (tic.format()) {
    case 0x07: /* X8B8G8R8 */
    case 0x08: /* A8B8G8R8 */
        switch (t) {
        case kUnorm: return plain(srgb ? H::RGBA8_SRGB : H::RGBA8, 4);
        case kSnorm: return plain(H::RGBA8_SNORM, 4);
        case kUint: return plain(H::RGBA8UI, 4);
        }
        break;
    case 0x15: return plain(H::B5G6R5, 2);
    case 0x14: return plain(H::A1B5G5R5, 2);
    case 0x13: return plain(H::A5B5G5R1, 2);
    case 0x12: return plain(H::A4B4G4R4, 2);
    case 0x09: return plain(H::RGB10A2, 4);
    case 0x1d: /* R8 */
        switch (t) {
        case kUnorm: return plain(H::R8, 1);
        case kSnorm: return plain(H::R8_SNORM, 1);
        case kUint: return plain(H::R8UI, 1);
        }
        break;
    case 0x18: /* G8R8 */
        return plain(t == kSnorm ? H::RG8_SNORM : H::RG8, 2);
    case 0x03: /* R16G16B16A16 */
        return plain(t == kFloat ? H::RGBA16F : H::RGBA16, 8);
    case 0x1b: /* R16 */
        return plain(t == kFloat ? H::R16F : H::R16, 2);
    case 0x0c: /* R16G16 */
        return plain(t == kFloat ? H::RG16F : H::RG16, 4);
    case 0x21: return plain(H::R11G11B10F, 4);
    case 0x20: return plain(H::RGB9E5, 4);
    case 0x01: /* R32G32B32A32 */
        return plain(t == kFloat ? H::RGBA32F : H::RGBA32UI, 16);
    case 0x0f: /* R32 */
        return plain(t == kFloat ? H::R32F : H::R32UI, 4);
    case 0x24: return bc(srgb ? H::BC1_SRGB : H::BC1, 8);
    case 0x25: return bc(srgb ? H::BC2_SRGB : H::BC2, 16);
    case 0x26: return bc(srgb ? H::BC3_SRGB : H::BC3, 16);
    case 0x27: return bc(t == kSnorm ? H::BC4_SNORM : H::BC4, 8);
    case 0x28: return bc(t == kSnorm ? H::BC5_SNORM : H::BC5, 16);
    case 0x11: return bc(H::BC6H_UF16, 16);
    case 0x17: return bc(srgb ? H::BC7_SRGB : H::BC7, 16);
    case 0x40: return astc(srgb, 4, 4);
    case 0x41: return astc(srgb, 5, 5);
    case 0x42: return astc(srgb, 6, 6);
    case 0x44: return astc(srgb, 8, 8);
    case 0x45: return astc(srgb, 10, 10);
    case 0x46: return astc(srgb, 12, 12);
    case 0x50: return astc(srgb, 5, 4);
    case 0x51: return astc(srgb, 6, 5);
    case 0x52: return astc(srgb, 8, 6);
    case 0x53: return astc(srgb, 10, 8);
    case 0x54: return astc(srgb, 12, 10);
    case 0x55: return astc(srgb, 8, 5);
    case 0x56: return astc(srgb, 10, 5);
    case 0x57: return astc(srgb, 10, 6);
    }
    return std::nullopt;
}

/*
 * Level and layer sizes as in yuzu's video_core/texture_cache/util.cpp, for
 * 2D textures without tile width spacing.
 */
uint32_t texture_level_block_height(const Tic &tic, const TextureFormat &format, uint32_t level)
{
    if (level == 0 && tic.levels() == 1) {
        return tic.block_height_log2();
    }
    return adjust_tile_size(tic.block_height_log2(), 8, level_rows(tic, format, level));
}

uint64_t texture_layer_stride(const Tic &tic, const TextureFormat &format)
{
    const uint32_t bpp_log2 = log2_floor(format.block_bytes);
    uint64_t size = 0;
    for (uint32_t level = 0; level < tic.levels(); level++) {
        const uint32_t row_bytes =
            div_ceil(std::max(tic.width() >> level, 1u), format.block_width) << bpp_log2;
        const uint32_t bh = texture_level_block_height(tic, format, level);
        const uint32_t gobs_x = div_ceil(row_bytes, 64);
        const uint32_t gobs_y = div_ceil(level_rows(tic, format, level), 8);
        const uint32_t tiles_y = div_ceil(gobs_y, 1u << bh);
        size += uint64_t(gobs_x) * tiles_y << (9 + bh);
    }
    /* Align to the block size the whole layer would use (yuzu's AlignLayerSize). */
    uint32_t bh = tic.block_height_log2();
    const uint32_t aligned_height =
        div_ceil(tic.height(), format.block_height) * format.block_height;
    while (bh != 0 && aligned_height <= (1u << (bh - 1)) * 8) {
        bh--;
    }
    const uint64_t block = 1ull << (9 + bh);
    return (size + block - 1) & ~(block - 1);
}

} // namespace tegra_gpu
