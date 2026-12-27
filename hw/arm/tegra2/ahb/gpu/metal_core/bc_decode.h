/*
 * Tegra X1 GM20B GPU core: BC1-BC5 and EAC R11/RG11 decoding as the console's texture unit does it (measured:
 * gputest bc_probe, FINDINGS "Block-compressed decoding"). Metal's decoders differ: BC1-BC3 colours interpolated
 * exactly, BC1's 3-colour mode kept in BC2/BC3, BC3 alpha in fifths/sevenths; BC4/BC5/EAC to 8 or 11 bits, where
 * the console returns 16.
 *
 * The GPU's copy of this is the detiler's tegra_decode_bc (metal/detiler.mm); the two must stay alike.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tegra_gpu {

/*
 * Colour interpolation: NVIDIA's integer formulas as rgbcx measured them (richgel999/bc7enc rgbcx.h interp_5_nv,
 * interp_6_nv, interp_half_5_nv, interp_half_6_nv; MIT or public domain): red and blue of their 5-bit endpoints,
 * green of its 8-bit expanded ones (divisions truncate toward zero).
 */
inline uint32_t bc_interp5(uint32_t a, uint32_t b) { return ((2 * a + b) * 22) / 8; }
inline uint32_t bc_half5(uint32_t a, uint32_t b) { return ((a + b) * 33) / 8; }
inline uint32_t bc_interp6(int32_t a, int32_t b)
{
    const int32_t d = b - a;
    return uint32_t((256 * a + d / 4 + 128 + d * 80) / 256);
}
inline uint32_t bc_half6(int32_t a, int32_t b)
{
    const int32_t d = b - a;
    return uint32_t((256 * a + d / 4 + 128 + d * 128) / 256);
}

/*
 * BC3 alpha: ((2048 - w) a0 + w a1 + 1024) >> 11, w the weight of a1 in 2048ths of palette entries 2.. (fitted to
 * the console: each the only one at 11 bits; not sevenths/fifths).
 */
inline constexpr uint16_t kBcAlphaW7[6] = { 289, 578, 892, 1156, 1470, 1759 };
inline constexpr uint16_t kBcAlphaW6[4] = { 385, 770, 1278, 1663 };

/* Decoded kinds (TextureFormat::bc): what bc_decode_block takes and what each texel it gives holds. */
enum BcKind : uint8_t {
    kBcNone,
    kBc1, kBc2, kBc3,             /* RGBA8 (sRGB too) */
    kBc4, kBc4Snorm,              /* R16 / R16 snorm: a texel's low 16 bits */
    kBc5, kBc5Snorm,              /* RG16 / RG16 snorm: red low, green high */
    kEacR11, kEacR11Snorm,        /* R16 / R16 snorm */
    kEacRg11, kEacRg11Snorm,      /* RG16 / RG16 snorm */
    /*
     * BC7, kept native, its reserved-mode blocks (first byte 0: no mode bit) made all-zero mode 6 ones (0x40, then
     * zeros: endpoints and alpha 0): the console reads them (0, 0, 0, 0), Metal alpha 1 (bc_fix_blocks).
     */
    kBc7Fix,
    /*
     * BC2/BC3, kept native (without SWVM_GPU_EXACT): their colour blocks with c0 <= c1, which Metal decodes in BC1's
     * 3-colour mode (an entry black), rewritten as the 4-colour ones the console reads them as: c0 < c1 swapped,
     * their indices with them (0 <-> 1, 2 <-> 3); c0 == c1 all index 0 (every entry is that colour) (bc_fix_blocks).
     */
    kBc23Fix,
};

/* Kept native, their blocks fixed before Metal decodes them (bc_fix_blocks): not decoded. */
constexpr bool bc_fixed(uint32_t kind) { return kind >= kBc7Fix; }

/* The blocks of fixed @kind (16 bytes each), @n of them at @blocks, fixed (kBc7Fix, kBc23Fix). */
inline void bc_fix_blocks(uint32_t kind, uint8_t *blocks, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        uint8_t *b = blocks + 16 * i;
        if (kind == kBc7Fix) {
            if (b[0] == 0) {
                std::memset(b, 0, 16);
                b[0] = 0x40;
            }
            continue;
        }
        const uint32_t c0 = b[8] | b[9] << 8, c1 = b[10] | b[11] << 8;
        if (c0 < c1) {
            b[8] = uint8_t(c1), b[9] = uint8_t(c1 >> 8), b[10] = uint8_t(c0), b[11] = uint8_t(c0 >> 8);
            b[12] ^= 0x55, b[13] ^= 0x55, b[14] ^= 0x55, b[15] ^= 0x55;
        } else if (c0 == c1) {
            std::memset(b + 12, 0, 4);
        }
    }
}

/* Bytes of a block of @kind; bytes of a texel it decodes to. */
constexpr uint32_t bc_block_bytes(uint32_t kind)
{
    return kind == kBc1 || kind == kBc4 || kind == kBc4Snorm || kind == kEacR11 || kind == kEacR11Snorm ? 8 : 16;
}
constexpr uint32_t bc_texel_bytes(uint32_t kind)
{
    return kind == kBc4 || kind == kBc4Snorm || kind == kEacR11 || kind == kEacR11Snorm ? 2 : 4;
}

/*
 * BC4 (and BC5's channels): 16 bits, each palette entry from its nearer endpoint, the offset scaled by 256 (not 257):
 * near * 257 + (far - near) * w * 4, w in 64ths. Index 2..7 of the 8-value mode (a0 > a1): near a0, a0, a1, a0, a1,
 * a1 with w 9, 18, 36, 36, 18, 9; of the 6-value mode 2..5: a0, a0, a1, a1 with 12, 24, 24, 12, then 0 and the
 * maximum. Snorm: endpoints -128 read as -127, expanded by bit replication (= round(m * 32767 / 127)).
 */
inline constexpr uint8_t kBc4Near7[6] = { 0, 0, 1, 0, 1, 1 }, kBc4W7[6] = { 9, 18, 36, 36, 18, 9 };
inline constexpr uint8_t kBc4Near5[4] = { 0, 0, 1, 1 }, kBc4W5[4] = { 12, 24, 24, 12 };

/* The 16-bit value (snorm: two's complement) of texel @t of a BC4 channel block at @blk. */
inline uint32_t bc4_texel(const uint8_t *blk, uint32_t t, bool snorm)
{
    const uint64_t bits = uint64_t(blk[2]) | uint64_t(blk[3]) << 8 | uint64_t(blk[4]) << 16 | uint64_t(blk[5]) << 24 |
                          uint64_t(blk[6]) << 32 | uint64_t(blk[7]) << 40;
    const uint32_t i = uint32_t(bits >> (3 * t)) & 7;
    int32_t a0 = blk[0], a1 = blk[1];
    if (snorm) {
        a0 = std::max<int32_t>(int8_t(blk[0]), -127);
        a1 = std::max<int32_t>(int8_t(blk[1]), -127);
    }
    const auto expand = [snorm](int32_t v) {
        if (!snorm) {
            return v * 257;
        }
        const int32_t m = v < 0 ? -v : v, e = (m << 8) | (m << 1) | (m >> 6);
        return v < 0 ? -e : e;
    };
    /* (the 8-value mode as the bytes compare: signed for snorm) */
    const bool eight = a0 > a1;
    int32_t v;
    if (i < 2) {
        v = expand(i ? a1 : a0);
    } else if (!eight && i >= 6) {
        v = i == 6 ? (snorm ? -32767 : 0) : (snorm ? 32767 : 65535);
    } else {
        const bool from_a1 = eight ? kBc4Near7[i - 2] : kBc4Near5[i - 2];
        const int32_t w = eight ? kBc4W7[i - 2] : kBc4W5[i - 2];
        const int32_t near = from_a1 ? a1 : a0, far = from_a1 ? a0 : a1;
        v = expand(near) + (far - near) * w * 4;
    }
    return uint32_t(v) & 0xffff;
}

/* EAC modifier tables (Khronos Data Format Specification, EAC). */
inline constexpr int8_t kEacModifiers[16][8] = {
    { -3, -6, -9, -15, 2, 5, 8, 14 }, { -3, -7, -10, -13, 2, 6, 9, 12 }, { -2, -5, -8, -13, 1, 4, 7, 12 },
    { -2, -4, -6, -13, 1, 3, 5, 12 }, { -3, -6, -8, -12, 2, 5, 7, 11 },  { -3, -7, -9, -11, 2, 6, 8, 10 },
    { -4, -7, -8, -11, 3, 6, 7, 10 }, { -3, -5, -8, -11, 2, 4, 7, 10 },  { -2, -6, -8, -10, 1, 5, 7, 9 },
    { -2, -5, -8, -10, 1, 4, 7, 9 },  { -2, -4, -8, -10, 1, 3, 7, 9 },   { -2, -5, -7, -10, 1, 4, 6, 9 },
    { -3, -4, -7, -10, 2, 3, 6, 9 },  { -1, -2, -3, -10, 0, 1, 2, 9 },   { -4, -6, -8, -9, 3, 5, 7, 8 },
    { -3, -5, -7, -9, 2, 4, 6, 8 },
};

/*
 * The 16-bit value of texel @t (row by row) of an EAC R11 channel block at @blk: the 11-bit result bit-replicated
 * (unsigned (v << 5) | (v >> 6); signed, of the magnitude, (m << 5) | (m >> 5)), as the console returns it.
 */
inline uint32_t eac11_texel(const uint8_t *blk, uint32_t t, bool snorm)
{
    uint64_t q = 0;
    for (int b = 0; b < 8; b++) {
        q = q << 8 | blk[b];
    }
    const uint32_t mult = uint32_t(q >> 52) & 15, table = uint32_t(q >> 48) & 15;
    const uint32_t k = (t & 3) * 4 + (t >> 2); /* (indices go down the columns) */
    const int32_t m = kEacModifiers[table][(q >> (45 - 3 * k)) & 7];
    const int32_t mod = mult ? m * int32_t(mult) * 8 : m;
    if (!snorm) {
        const int32_t v = std::clamp(int32_t(q >> 56) * 8 + 4 + mod, 0, 2047);
        return uint32_t((v << 5) | (v >> 6));
    }
    const int32_t base = std::max<int32_t>(int8_t(q >> 56), -127);
    const int32_t v = std::clamp(base * 8 + mod, -1023, 1023), a = v < 0 ? -v : v, e = (a << 5) | (a >> 5);
    return uint32_t(v < 0 ? -e : e) & 0xffff;
}

inline void bc_decode_block(uint32_t kind, const uint8_t *blk, uint32_t out[16]);

/* The 16 texels (row by row) of a block of a 16-bit-channel @kind (kBc4..kEacRg11Snorm) at @blk. */
inline void bc_decode_block16(uint32_t kind, const uint8_t *blk, uint32_t out[16])
{
    const bool snorm = kind == kBc4Snorm || kind == kBc5Snorm || kind == kEacR11Snorm || kind == kEacRg11Snorm;
    const bool eac = kind >= kEacR11, two = kind == kBc5 || kind == kBc5Snorm || kind == kEacRg11 ||
                                            kind == kEacRg11Snorm;
    for (uint32_t t = 0; t < 16; t++) {
        uint32_t v = eac ? eac11_texel(blk, t, snorm) : bc4_texel(blk, t, snorm);
        if (two) {
            v |= (eac ? eac11_texel(blk + 8, t, snorm) : bc4_texel(blk + 8, t, snorm)) << 16;
        }
        out[t] = v;
    }
}

/*
 * The 16 texels (row by row) of a block of @kind at @blk (bc_block_bytes): BC1-BC3 RGBA8 (red in the low byte), the
 * others as bc_decode_block16.
 */
inline void bc_decode_block(uint32_t kind, const uint8_t *blk, uint32_t out[16])
{
    if (kind >= kBc4) {
        bc_decode_block16(kind, blk, out);
        return;
    }
    uint64_t alpha_bits = 0, colour_bits;
    if (kind == 1) {
        std::memcpy(&colour_bits, blk, 8);
    } else {
        std::memcpy(&alpha_bits, blk, 8);
        std::memcpy(&colour_bits, blk + 8, 8);
    }
    const uint32_t c0 = uint32_t(colour_bits & 0xffff), c1 = uint32_t((colour_bits >> 16) & 0xffff);
    const uint32_t idx = uint32_t(colour_bits >> 32);
    const uint32_t r0 = c0 >> 11, g0 = (c0 >> 5) & 63, b0 = c0 & 31;
    const uint32_t r1 = c1 >> 11, g1 = (c1 >> 5) & 63, b1 = c1 & 31;
    const uint32_t g0e = (g0 << 2) | (g0 >> 4), g1e = (g1 << 2) | (g1 >> 4);
    uint32_t pal[4];
    pal[0] = ((r0 << 3) | (r0 >> 2)) | g0e << 8 | ((b0 << 3) | (b0 >> 2)) << 16 | 0xffu << 24;
    pal[1] = ((r1 << 3) | (r1 >> 2)) | g1e << 8 | ((b1 << 3) | (b1 >> 2)) << 16 | 0xffu << 24;
    /* BC1 alone has the 3-colour mode: BC2's and BC3's colour blocks are always 4-colour. */
    if (kind != 1 || c0 > c1) {
        pal[2] = bc_interp5(r0, r1) | bc_interp6(int32_t(g0e), int32_t(g1e)) << 8 | bc_interp5(b0, b1) << 16 |
                 0xffu << 24;
        pal[3] = bc_interp5(r1, r0) | bc_interp6(int32_t(g1e), int32_t(g0e)) << 8 | bc_interp5(b1, b0) << 16 |
                 0xffu << 24;
    } else {
        pal[2] = bc_half5(r0, r1) | bc_half6(int32_t(g0e), int32_t(g1e)) << 8 | bc_half5(b0, b1) << 16 | 0xffu << 24;
        pal[3] = 0; /* transparent black */
    }
    uint32_t apal[8] = {};
    if (kind == 3) {
        const uint32_t a0 = uint32_t(alpha_bits & 0xff), a1 = uint32_t((alpha_bits >> 8) & 0xff);
        apal[0] = a0;
        apal[1] = a1;
        if (a0 > a1) {
            for (int i = 0; i < 6; i++) {
                apal[2 + i] = ((2048 - kBcAlphaW7[i]) * a0 + kBcAlphaW7[i] * a1 + 1024) >> 11;
            }
        } else {
            for (int i = 0; i < 4; i++) {
                apal[2 + i] = ((2048 - kBcAlphaW6[i]) * a0 + kBcAlphaW6[i] * a1 + 1024) >> 11;
            }
            apal[6] = 0;
            apal[7] = 255;
        }
    }
    for (uint32_t t = 0; t < 16; t++) {
        uint32_t texel = pal[(idx >> (2 * t)) & 3];
        if (kind == 2) {
            texel = (texel & 0xffffffu) | uint32_t((alpha_bits >> (4 * t)) & 15) * 17 << 24;
        } else if (kind == 3) {
            texel = (texel & 0xffffffu) | apal[(alpha_bits >> (16 + 3 * t)) & 7] << 24;
        }
        out[t] = texel;
    }
}

/*
 * @w x @h x @d texels (bc_texel_bytes each) at @dst from blocks at @src: each slice's rows of blocks
 * (bc_block_bytes each).
 */
inline void bc_decode_image(uint32_t kind, const uint8_t *src, uint32_t w, uint32_t h, uint32_t d, uint8_t *dst)
{
    const uint32_t bw = (w + 3) / 4, bh = (h + 3) / 4, bytes = bc_block_bytes(kind), tb = bc_texel_bytes(kind);
    uint32_t texels[16];
    for (uint32_t z = 0; z < d; z++) {
        for (uint32_t by = 0; by < bh; by++) {
            for (uint32_t bx = 0; bx < bw; bx++) {
                bc_decode_block(kind, src + ((size_t(z) * bh + by) * bw + bx) * bytes, texels);
                for (uint32_t y = 0; y < 4 && by * 4 + y < h; y++) {
                    for (uint32_t x = 0; x < 4 && bx * 4 + x < w; x++) {
                        std::memcpy(dst + ((size_t(z) * h + by * 4 + y) * w + bx * 4 + x) * tb, &texels[y * 4 + x], tb);
                    }
                }
            }
        }
    }
}

} // namespace tegra_gpu
