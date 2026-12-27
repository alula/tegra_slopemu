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
#include "bc_decode.h"
#include "settings.h"
#include "surface.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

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

/* Decoded on upload (TextureFormat::bc, BcKind): to what @kind decodes to. */
constexpr TextureFormat bc_decoded(bool srgb, uint8_t kind)
{
    using H = HostFormat;
    const H host = kind <= kBc3                          ? (srgb ? H::RGBA8_SRGB : H::RGBA8)
                   : kind == kBc4 || kind == kEacR11     ? H::R16
                   : kind == kBc4Snorm || kind == kEacR11Snorm ? H::R16_SNORM
                   : kind == kBc5 || kind == kEacRg11    ? H::RG16
                                                         : H::RG16_SNORM;
    return { host, 4, 4, bc_block_bytes(kind), true, false, kExpandNone, kind };
}

constexpr TextureFormat expand(HostFormat host, uint32_t bytes, uint8_t kind)
{
    return { host, 1, 1, bytes, false, false, kind };
}

/* The ASTC host format of blocks of @w x @h texels. */
constexpr HostFormat astc_host(bool srgb, uint32_t w, uint32_t h)
{
    switch (w * 16 + h) {
    case 68: return srgb ? HostFormat::ASTC_4x4_SRGB : HostFormat::ASTC_4x4;
    case 84: return srgb ? HostFormat::ASTC_5x4_SRGB : HostFormat::ASTC_5x4;
    case 85: return srgb ? HostFormat::ASTC_5x5_SRGB : HostFormat::ASTC_5x5;
    case 101: return srgb ? HostFormat::ASTC_6x5_SRGB : HostFormat::ASTC_6x5;
    case 102: return srgb ? HostFormat::ASTC_6x6_SRGB : HostFormat::ASTC_6x6;
    case 133: return srgb ? HostFormat::ASTC_8x5_SRGB : HostFormat::ASTC_8x5;
    case 134: return srgb ? HostFormat::ASTC_8x6_SRGB : HostFormat::ASTC_8x6;
    case 136: return srgb ? HostFormat::ASTC_8x8_SRGB : HostFormat::ASTC_8x8;
    case 165: return srgb ? HostFormat::ASTC_10x5_SRGB : HostFormat::ASTC_10x5;
    case 166: return srgb ? HostFormat::ASTC_10x6_SRGB : HostFormat::ASTC_10x6;
    case 168: return srgb ? HostFormat::ASTC_10x8_SRGB : HostFormat::ASTC_10x8;
    case 170: return srgb ? HostFormat::ASTC_10x10_SRGB : HostFormat::ASTC_10x10;
    case 202: return srgb ? HostFormat::ASTC_12x10_SRGB : HostFormat::ASTC_12x10;
    case 204: return srgb ? HostFormat::ASTC_12x12_SRGB : HostFormat::ASTC_12x12;
    default: return srgb ? HostFormat::RGBA8_SRGB : HostFormat::RGBA8;
    }
}

constexpr TextureFormat astc(bool srgb, uint32_t w, uint32_t h)
{
    return { astc_host(srgb, w, h), w, h, 16, true, true };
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

/* The size memory holds: a multisampled texture's samples (set_msaa). */
uint32_t sample_width(const Tic &tic)
{
    Surface s;
    set_msaa(s, tic.msaa_mode());
    return tic.width() << s.ms_x;
}
uint32_t sample_height(const Tic &tic)
{
    Surface s;
    set_msaa(s, tic.msaa_mode());
    return tic.height() << s.ms_y;
}

/* Rows of blocks in level @level. */
uint32_t level_rows(const Tic &tic, const TextureFormat &f, uint32_t level)
{
    return div_ceil(std::max(sample_height(tic) >> level, 1u), f.block_height);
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

bool gpu_exact()
{
    return setting_on(SET_GPU_EXACT);
}

std::optional<TextureFormat> texture_format(const Tic &tic)
{
    using H = HostFormat;
    const uint32_t t = tic.r_type();
    const bool srgb = tic.srgb();
    const uint32_t f = tic.format();
    const bool exact = gpu_exact();

    switch (f) {
    case 0x2f: return plain(H::D32F, 4); /* Z32 */
    case 0x3a: return plain(H::D16, 2);  /* Z16 */
    case 0x07: /* X8B8G8R8 */
    case 0x08: /* A8B8G8R8 */
        switch (t) {
        case kUnorm: return plain(srgb ? H::RGBA8_SRGB : H::RGBA8, 4);
        case kSnorm: return plain(H::RGBA8_SNORM, 4);
        case kUint: return plain(H::RGBA8UI, 4);
        case kSint: return plain(H::RGBA8I, 4);
        }
        break;
    case 0x15: return plain(H::B5G6R5, 2);
    case 0x14: return plain(H::A1B5G5R5, 2);
    case 0x13: return plain(H::A5B5G5R1, 2);
    case 0x12: return plain(H::A4B4G4R4, 2);
    case 0x09: return plain(t == kUint ? H::RGB10A2UI : H::RGB10A2, 4);
    case 0x1d: /* R8 */
        switch (t) {
        case kUnorm: return plain(H::R8, 1);
        case kSnorm: return plain(H::R8_SNORM, 1);
        case kUint: return plain(H::R8UI, 1);
        case kSint: return plain(H::R8I, 1);
        }
        break;
    case 0x18: /* G8R8 */
        return plain(t == kSnorm ? H::RG8_SNORM : t == kUint ? H::RG8UI : t == kSint ? H::RG8I : H::RG8, 2);
    case 0x03: /* R16G16B16A16 */
        return plain(t == kFloat   ? H::RGBA16F
                     : t == kSnorm ? H::RGBA16_SNORM
                     : t == kUint  ? H::RGBA16UI
                     : t == kSint  ? H::RGBA16I
                                   : H::RGBA16,
                     8);
    case 0x1b: /* R16 */
        return plain(t == kFloat   ? H::R16F
                     : t == kSnorm ? H::R16_SNORM
                     : t == kUint  ? H::R16UI
                     : t == kSint  ? H::R16I
                                   : H::R16,
                     2);
    case 0x0c: /* R16G16 */
        return plain(t == kFloat   ? H::RG16F
                     : t == kSnorm ? H::RG16_SNORM
                     : t == kUint  ? H::RG16UI
                     : t == kSint  ? H::RG16I
                                   : H::RG16,
                     4);
    case 0x21: return plain(H::R11G11B10F, 4);
    case 0x20: return plain(H::RGB9E5, 4);
    case 0x01: /* R32G32B32A32 */
        return plain(t == kFloat ? H::RGBA32F : t == kSint ? H::RGBA32I : H::RGBA32UI, 16);
    case 0x0f: /* R32 */
        return plain(t == kFloat ? H::R32F : t == kSint ? H::R32I : H::R32UI, 4);
    case 0x02: /* R32G32B32 */
        return expand(t == kFloat ? H::RGBA32F : t == kSint ? H::RGBA32I : H::RGBA32UI, 12, kExpandRgb32);
    case 0x1e: /* G4R4 */
        return expand(H::RGBA8, 1, kExpandG4R4);
    case 0x04: /* R32G32 */
        return plain(t == kFloat ? H::RG32F : t == kSint ? H::RG32I : H::RG32UI, 8);
    /* Depth with stencil; which of the two is sampled, the swizzle says (threed.cc). */
    case 0x0e: /* G24R8 */
    case 0x29: /* Z24S8 */
    case 0x2a: /* X8Z24 */
    case 0x2b: /* S8Z24 */
        return plain(H::D24S8, 4);
    case 0x05: /* R32B24G8 */
    case 0x30: /* ZF32_X24S8 */
        return plain(H::D32FS8, 8);
    case 0x10: return bc(H::BC6H_SF16, 16);
    case 0x06: return bc(srgb ? H::ETC2_RGB8_SRGB : H::ETC2_RGB8, 8);
    case 0x0a: return bc(srgb ? H::ETC2_RGB8A1_SRGB : H::ETC2_RGB8A1, 8);
    case 0x0b: return bc(srgb ? H::EAC_RGBA8_SRGB : H::EAC_RGBA8, 16);
    /* Metal's decoders (BC2/BC3's 3-colour blocks fixed: kBc23Fix), or the console's (gpu_exact). */
    case 0x19: /* EAC */
        return exact ? bc_decoded(false, t == kSnorm ? kEacR11Snorm : kEacR11)
                     : bc(t == kSnorm ? H::EAC_R11_SNORM : H::EAC_R11, 8);
    case 0x1a: /* EACX2 */
        return exact ? bc_decoded(false, t == kSnorm ? kEacRg11Snorm : kEacRg11)
                     : bc(t == kSnorm ? H::EAC_RG11_SNORM : H::EAC_RG11, 16);
    case 0x24: return exact ? bc_decoded(srgb, kBc1) : bc(srgb ? H::BC1_SRGB : H::BC1, 8);
    case 0x25:
    case 0x26: {
        if (exact) {
            return bc_decoded(srgb, f == 0x25 ? kBc2 : kBc3);
        }
        TextureFormat b = f == 0x25 ? bc(srgb ? H::BC2_SRGB : H::BC2, 16) : bc(srgb ? H::BC3_SRGB : H::BC3, 16);
        b.bc = kBc23Fix;
        return b;
    }
    case 0x27: return exact ? bc_decoded(false, t == kSnorm ? kBc4Snorm : kBc4) : bc(t == kSnorm ? H::BC4_SNORM : H::BC4, 8);
    case 0x28: return exact ? bc_decoded(false, t == kSnorm ? kBc5Snorm : kBc5) : bc(t == kSnorm ? H::BC5_SNORM : H::BC5, 16);
    case 0x11: return bc(H::BC6H_UF16, 16);
    case 0x17: {
        TextureFormat b = bc(srgb ? H::BC7_SRGB : H::BC7, 16);
        b.bc = kBc7Fix;
        return b;
    }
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
 * Level and layer sizes as in yuzu's video_core/texture_cache/util.cpp; with tile width spacing as in
 * Ryujinx's SizeCalculator.
 */
uint32_t texture_level_tile_width(const Tic &tic, const TextureFormat &format, uint32_t level)
{
    const uint32_t tile = tic.pitch_linear() ? 0 : tic.tile_width_spacing();
    if (tile == 0) {
        return 0;
    }
    /* Not for a level no wider than a tile, nor lower than a block, nor shallower than one. */
    const uint32_t w = div_ceil(std::max(sample_width(tic) >> level, 1u), format.block_width);
    const uint32_t h = level_rows(tic, format, level);
    const uint32_t d = tic.type() == 2 ? std::max(tic.depth() >> level, 1u) : 1; /* 3D: slices; else 1 */
    if (d < (1u << tic.block_depth_log2()) || w <= (64u / format.block_bytes) << tile ||
        h <= 8u << tic.block_height_log2()) {
        return 0;
    }
    return tile;
}

uint32_t texture_level_block_height(const Tic &tic, const TextureFormat &format, uint32_t level)
{
    if (level == 0 && tic.levels() == 1) {
        return tic.block_height_log2();
    }
    return adjust_tile_size(tic.block_height_log2(), 8, level_rows(tic, format, level));
}

bool clamps_to_border(const uint32_t tsc[8])
{
    bool border = false;
    for (uint32_t i = 0; i < 3; i++) {
        const uint32_t mode = (tsc[0] >> (3 * i)) & 7;
        border |= mode == 3 || mode == 6; /* CLAMP_TO_BORDER, MIRROR_ONCE_BORDER */
    }
    return border;
}

uint32_t view_source(const Tic &tic, HostFormat host, uint32_t c)
{
    /* The channel holding each component: Maxwell names packed formats from the top bits down (A1B5G5R5: red in
     * bits 0-4), Metal from the bottom bits up (BGR5A1Unorm: blue in bits 0-4). */
    uint32_t holds[4] = { 0, 1, 2, 3 };
    /*
     * Depth (sampled without comparison): one component, the format's depth one (green in Z24S8 and G24R8,
     * whose red is stencil: NVN samples them GGG1; red in the rest), which Metal's view has in red; the others 0,
     * alpha 1.
     */
    if (is_depth_format(host)) {
        const bool green = tic.format() == 0x29 || tic.format() == 0x0e;
        holds[0] = green ? 4 : 0;
        holds[1] = green ? 0 : 4;
        holds[2] = 4;
        holds[3] = 5;
    }
    switch (host) {
    case HostFormat::B5G6R5:   /* B5G6R5Unorm: red in bits 11-15 */
    case HostFormat::A1B5G5R5: /* BGR5A1Unorm: red in bits 10-14 */
        std::swap(holds[0], holds[2]);
        break;
    case HostFormat::A4B4G4R4: /* ABGR4Unorm: red, green, blue, alpha from the top bits down */
    case HostFormat::A5B5G5R1: /* A1BGR5Unorm: red in bits 11-15, ..., alpha in bit 0 */
        holds[0] = 3;
        holds[1] = 2;
        holds[2] = 1;
        holds[3] = 0;
        break;
    default:
        break;
    }
    const uint32_t source = tic.swizzle(c);
    /* Integer formats read 0 for the alpha they lack, as for their other missing components (measured,
     * int_border_probe r32i_rgba, r8ui_rgba); so do BC4, BC5, BC6H and EAC R11/RG11 (bc_probe). Metal's view would
     * give 1. */
    const uint32_t f = tic.format();
    const bool block_no_alpha = f == 0x27 || f == 0x28 || f == 0x10 || f == 0x11 || f == 0x19 || f == 0x1a;
    if (source == 5 && holds[3] == 3 && host_lacks_alpha(host) && (host_integer(host) || block_no_alpha)) {
        return 4;
    }
    return source >= 2 && source <= 5 ? holds[source - 2] : source == 0 ? 4 : 5;
}

bool samples_stencil(const Tic &tic, HostFormat host)
{
    if (!is_depth_stencil_format(host)) {
        return false;
    }
    uint32_t source = 0;
    for (uint32_t c = 0; c < 4 && source != 2 && source != 3; c++) {
        source = tic.swizzle(c);
    }
    const bool red_stencil = tic.format() == 0x0e || tic.format() == 0x29;
    return (source == 2 && red_stencil) || (source == 3 && !red_stencil);
}

bool host_integer(HostFormat host)
{
    using H = HostFormat;
    switch (host) {
    case H::RGBA8UI: case H::R8UI: case H::RGBA32UI: case H::R32UI: case H::RG32UI: case H::RGBA8I: case H::R8I:
    case H::RG8UI: case H::RG8I: case H::RGBA16UI: case H::RGBA16I: case H::R16UI: case H::R16I: case H::RG16UI:
    case H::RG16I: case H::RGBA32I: case H::R32I: case H::RG32I: case H::RGB10A2UI:
        return true;
    default:
        return false;
    }
}

bool host_lacks_alpha(HostFormat host)
{
    using H = HostFormat;
    switch (host) {
    case H::R8: case H::R8_SNORM: case H::R8UI: case H::R8I: case H::RG8: case H::RG8_SNORM: case H::RG8UI:
    case H::RG8I: case H::R16F: case H::R16: case H::R16_SNORM: case H::R16UI: case H::R16I: case H::RG16F:
    case H::RG16: case H::RG16_SNORM: case H::RG16UI: case H::RG16I: case H::R32F: case H::R32UI: case H::R32I:
    case H::RG32F: case H::RG32UI: case H::RG32I: case H::B5G6R5: case H::R11G11B10F: case H::RGB9E5: case H::BC4:
    case H::BC4_SNORM: case H::BC5: case H::BC5_SNORM: case H::BC6H_UF16: case H::BC6H_SF16: case H::EAC_R11:
    case H::EAC_R11_SNORM: case H::EAC_RG11: case H::EAC_RG11_SNORM: case H::ETC2_RGB8: case H::ETC2_RGB8_SRGB:
    case H::D16: case H::D32F: case H::D24S8: case H::D32FS8:
        return true;
    default:
        return false;
    }
}

namespace {

/*
 * shader_border (@add set either way, as an array of textures adds its elements' whether theirs is Metal's or
 * not), and of Metal's colours the one the view gives the console's border with (@metal; -1: none).
 */
bool border_choice(const Tic &tic, const uint32_t tsc[8], float add[4], int &metal)
{
    const auto format = texture_format(tic);
    float console[4];
    metal = -1;
    std::fill_n(add, 4, 0.0f);
    if (!clamps_to_border(tsc) || !format) {
        return false;
    }
    /* What the view gives of border colour @m (as Metal's: in the host texture's channels), component @c. */
    const auto of = [&](const float *m, uint32_t c) {
        const uint32_t s = view_source(tic, format->host, c);
        return s == 4 ? 0.0f : s == 5 || (s == 3 && host_lacks_alpha(format->host)) ? 1.0f : m[s];
    };
    Tic as = tic;
    const bool stencil = samples_stencil(tic, format->host);
    if (stencil) {
        as.raw[0] = (tic.raw[0] & ~(7u << 7)) | 4u << 7; /* (UINT, whatever the header calls its depth) */
    }
    if ((stencil || host_integer(format->host)) && console_border(as, tsc, console)) {
        /*
         * Integers: the shader selects the colour's bits (texels Metal took from its border read 0 in the coverage),
         * unless Metal's transparent black (as integers: 0 where the view does not give 1) is those bits already.
         */
        uint32_t want[4];
        std::memcpy(want, console, sizeof(want));
        std::memcpy(add, console, sizeof(want));
        bool same = true;
        for (uint32_t c = 0; c < 4; c++) {
            same &= want[c] == ((stencil ? tic.swizzle(c) >= 6 : view_source(tic, format->host, c) == 5) ? 1u : 0u);
        }
        metal = same ? 0 : -1;
        return !same;
    }
    if (!console_border(tic, tsc, console)) {
        /* Not modelled: the sampler's colour through the view, as Metal would give it. */
        float raw[4];
        std::memcpy(raw, &tsc[4], sizeof(raw));
        for (uint32_t c = 0; c < 4; c++) {
            console[c] = of(raw, c);
        }
    }
    static constexpr float kMetal[3][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 }, { 1, 1, 1, 1 } };
    for (uint32_t c = 0; c < 4; c++) {
        add[c] = console[c] - of(kMetal[0], c);
    }
    for (int m = 0; m < 3; m++) {
        bool same = true;
        for (uint32_t c = 0; c < 4; c++) {
            same &= console[c] == of(kMetal[m], c);
        }
        if (same) {
            metal = m;
            return false;
        }
    }
    return true;
}

} // namespace

bool shader_border(const Tic &tic, const uint32_t tsc[8], float add[4])
{
    int metal;
    return border_choice(tic, tsc, add, metal);
}

int metal_border(const Tic &tic, const uint32_t tsc[8])
{
    float add[4];
    int metal;
    border_choice(tic, tsc, add, metal);
    return metal;
}

bool custom_border(const uint32_t tsc[8], float color[4])
{
    std::memcpy(color, &tsc[4], 4 * sizeof(float));
    const bool border = clamps_to_border(tsc);
    static constexpr float kMetal[3][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 }, { 1, 1, 1, 1 } };
    for (const auto &m : kMetal) {
        if (std::memcmp(m, color, sizeof(m)) == 0) {
            return false;
        }
    }
    return border;
}

uint32_t texture_level_block_depth(const Tic &tic, uint32_t level)
{
    return level == 0 && tic.levels() == 1 ? tic.block_depth_log2()
                                           : adjust_tile_size(tic.block_depth_log2(), 1,
                                                              std::max(tic.depth() >> level, 1u));
}

namespace {

/* A level of a 3D texture, as yuzu's UnswizzleImage sees it (its block sizes as AdjustMipBlockSize's). */
struct VolumeLayout {
    uint32_t row_bytes, rows, depth, bh, bd, gobs_x;
    uint64_t block_bytes, slab_bytes; /* a block; a slab: the blocks of a block's slices */
    uint64_t size() const { return slab_bytes * div_ceil(depth, 1u << bd); }
};

VolumeLayout volume_layout(const Tic &tic, const TextureFormat &format, uint32_t level)
{
    VolumeLayout l;
    l.row_bytes = div_ceil(std::max(tic.width() >> level, 1u), format.block_width) * format.block_bytes;
    l.rows = level_rows(tic, format, level);
    l.depth = std::max(tic.depth() >> level, 1u);
    l.bh = texture_level_block_height(tic, format, level);
    l.bd = texture_level_block_depth(tic, level);
    const uint32_t tile = (1u << texture_level_tile_width(tic, format, level)) - 1;
    l.gobs_x = (div_ceil(l.row_bytes, 64) + tile) & ~tile;
    l.block_bytes = uint64_t(512) << (l.bh + l.bd);
    l.slab_bytes = l.block_bytes * l.gobs_x * div_ceil(l.rows, 8u << l.bh);
    return l;
}

} // namespace

uint64_t texture_volume_size(const Tic &tic, const TextureFormat &format, uint32_t levels)
{
    uint64_t size = 0;
    for (uint32_t level = 0; level < levels; level++) {
        size += volume_layout(tic, format, level).size();
    }
    return size;
}

void texture_volume_detile(const Tic &tic, const TextureFormat &format, uint32_t levels, const uint8_t *raw,
                           std::vector<uint8_t> &out, std::vector<size_t> &offsets)
{
    size_t total = 0;
    for (uint32_t level = 0; level < levels; level++) {
        const VolumeLayout l = volume_layout(tic, format, level);
        offsets.push_back(total);
        total += size_t(l.row_bytes) * l.rows * l.depth;
    }
    out.resize(total);
    for (uint32_t level = 0; level < levels; level++) {
        const VolumeLayout l = volume_layout(tic, format, level);
        uint8_t *dst = out.data() + offsets[level];
        for (uint32_t z = 0; z < l.depth; z++) {
            /* Within a block: its GOBs down, then its slices. */
            const uint64_t z_off = (z >> l.bd) * l.slab_bytes + (uint64_t(z & ((1u << l.bd) - 1)) << (9 + l.bh));
            for (uint32_t y = 0; y < l.rows; y++) {
                const uint64_t y_off = z_off + uint64_t(y >> (3 + l.bh)) * l.gobs_x * l.block_bytes +
                                       ((y >> 3) & ((1u << l.bh) - 1)) * 512 + ((y & 7) >> 1) * 64 + (y & 1) * 16;
                for (uint32_t x = 0; x < l.row_bytes; x += 16) {
                    const uint64_t off = y_off + uint64_t(x >> 6) * l.block_bytes + ((x & 63) >> 5) * 256 +
                                         ((x & 31) >> 4) * 32;
                    memcpy(dst, raw + off, std::min(16u, l.row_bytes - x));
                    dst += std::min(16u, l.row_bytes - x);
                }
            }
        }
        raw += l.size();
    }
}

std::vector<TextureVolumeLevel> texture_volume_levels(const Tic &tic, const TextureFormat &format, uint32_t levels)
{
    std::vector<TextureVolumeLevel> out;
    uint64_t raw = 0, linear = 0;
    for (uint32_t level = 0; level < levels; level++) {
        const VolumeLayout l = volume_layout(tic, format, level);
        TextureVolumeLevel v;
        v.surface.bytes_per_pixel = uint32_t(format.block_bytes);
        v.surface.width = l.row_bytes / v.surface.bytes_per_pixel;
        v.surface.height = l.rows;
        v.surface.block_height_log2 = l.bh;
        v.surface.block_depth_log2 = l.bd;
        v.surface.tile_width_log2 = texture_level_tile_width(tic, format, level);
        v.depth = l.depth;
        v.raw_offset = raw;
        v.slab_bytes = l.slab_bytes;
        v.linear_offset = linear;
        out.push_back(v);
        raw += l.size();
        linear += uint64_t(l.row_bytes) * l.rows * l.depth;
    }
    return out;
}

uint64_t texture_level_offset(const Tic &tic, const TextureFormat &format, uint32_t level)
{
    const uint32_t bpp_log2 = log2_floor(format.block_bytes);
    uint64_t size = 0;
    for (uint32_t l = 0; l < level; l++) {
        const uint32_t row_bytes =
            div_ceil(std::max(sample_width(tic) >> l, 1u), format.block_width) << bpp_log2;
        const uint32_t bh = texture_level_block_height(tic, format, l);
        const uint32_t tile = (1u << texture_level_tile_width(tic, format, l)) - 1;
        const uint32_t gobs_x = (div_ceil(row_bytes, 64) + tile) & ~tile;
        const uint32_t gobs_y = div_ceil(level_rows(tic, format, l), 8);
        const uint32_t tiles_y = div_ceil(gobs_y, 1u << bh);
        size += uint64_t(gobs_x) * tiles_y << (9 + bh);
    }
    return size;
}

uint64_t texture_layer_stride(const Tic &tic, const TextureFormat &format)
{
    const uint64_t size = texture_level_offset(tic, format, tic.levels());
    if (const uint32_t tile = tic.pitch_linear() ? 0 : tic.tile_width_spacing()) {
        /* Ryujinx's AlignLayerSize: to a tile of blocks. */
        const uint64_t block = uint64_t(512) << (tile + tic.block_height_log2() + tic.block_depth_log2());
        return (size + block - 1) / block * block;
    }
    /* Align to the block size the whole layer would use (yuzu's AlignLayerSize). */
    uint32_t bh = tic.block_height_log2();
    const uint32_t aligned_height =
        div_ceil(sample_height(tic), format.block_height) * format.block_height;
    while (bh != 0 && aligned_height <= (1u << (bh - 1)) * 8) {
        bh--;
    }
    const uint64_t block = 1ull << (9 + bh);
    return (size + block - 1) & ~(block - 1);
}

} // namespace tegra_gpu
