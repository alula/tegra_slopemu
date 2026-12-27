/*
 * Tegra X1 GM20B GPU core: Metal compute detiler for Tegra block-linear
 * and pitch-linear surfaces.
 *
 * Block linear layout as in yuzu's video_core/textures/decoders.cpp
 * (Copyright 2018 yuzu Emulator Project, GPL-2.0-or-later).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "detiler.h"
#include "formats.h"

#include <algorithm>
#include <optional>
#include <vector>

#include "../bc_decode.h"
#include "../core.h"

namespace tegra_gpu::metal {

namespace {

struct DetileParams {
    uint32_t mode;        /* 0: raw -> linear, 1: linear -> raw */
    uint32_t row;         /* bytes of pixels per row */
    uint32_t height;
    uint32_t pitch;       /* 0: block linear */
    uint32_t gobs_x;
    uint32_t bh;          /* block height, log2 of GOBs */
    uint32_t bytes;       /* output bytes */
    uint32_t raw_size;
    uint32_t layer_bytes; /* raw bytes per layer */
    /* Multisampled (Surface::ms_x/y): linear has a pixel's sample 0, raw each sample its pixel's value. */
    uint32_t bpp;
    uint32_t ms_x, ms_y;
    uint32_t lin_row; /* bytes per linear row */
    uint32_t lin_height;
    /* Of a 3D surface's slice (Surface::block_depth_log2, z): its blocks' depth, log2 of GOBs; the slice's
     * GOBs in them (z mod their depth). Raw bytes of the other slices are not the surface's. */
    uint32_t bd;
    uint32_t zs;
    uint32_t above; /* a texture read's: its rows above the surface's (Surface::beside) */
};

struct DecodeParams {
    uint32_t kind;
    uint32_t width, height;
    uint32_t bpr, bpi;
};

static NSString *const kDetilerMslSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct DetileParams {
    uint mode;
    uint row;
    uint height;
    uint pitch;
    uint gobs_x;
    uint bh;
    uint bytes;
    uint raw_size;
    uint layer_bytes;
    uint bpp;
    uint ms_x, ms_y;
    uint lin_row;
    uint lin_height;
    uint bd;
    uint zs;
    uint above;
};

static inline uint raw_offset(constant DetileParams& p, uint x, uint y) {
    if (p.pitch != 0u) {
        return y * p.pitch + x;
    }
    uint shift = 9u + p.bh, full = shift + p.bd;
    uint gob = (x & 15u) | ((y & 1u) << 4) | ((x & 16u) << 1) | ((y & 6u) << 5) |
               ((x & 32u) << 3);
    return (y >> (3u + p.bh)) * (p.gobs_x << full) + ((x >> 6) << full) + (p.zs << shift) +
           (((y >> 3) & ((1u << p.bh) - 1u)) << 9) + gob;
}

/* Of raw byte @off, the pixel byte (x, y); x past any row if another slice's. */
static inline void raw_position(constant DetileParams& p, uint off, thread uint& x, thread uint& y) {
    if (p.pitch != 0u) {
        y = off / p.pitch;
        x = off % p.pitch;
        return;
    }
    uint shift = 9u + p.bh, full = shift + p.bd;
    uint block_size = p.gobs_x << full;
    uint rem = off % block_size;
    uint in_block = rem & ((1u << full) - 1u);
    if ((in_block >> shift) != p.zs) {
        x = 0xffffffffu;
        y = 0u;
        return;
    }
    in_block &= (1u << shift) - 1u;
    uint gob = in_block & 511u;
    x = ((rem >> full) << 6) | (gob & 15u) | ((gob >> 1) & 16u) | ((gob >> 3) & 32u);
    y = ((off / block_size) << (3u + p.bh)) + ((in_block >> 9) << 3) +
        (((gob >> 4) & 1u) | ((gob >> 5) & 6u));
}

static inline uint byte_at(device const uint* buf, uint index) {
    return (buf[index >> 2] >> ((index & 3u) * 8u)) & 0xffu;
}

kernel void tegra_detile(
    device uint* raw [[buffer(0)]],
    device uint* lin [[buffer(1)]],
    constant DetileParams& p [[buffer(2)]],
    uint w [[thread_position_in_grid]])
{
    if (w * 4u >= p.bytes) {
        return;
    }
    /*
     * (swvm) A word's bytes are next to each other on both sides when rows are of whole words and a pixel is a
     * sample (a GOB's 16-byte rows are, as pitch rows): one word moved, not four bytes looked for one by one.
     */
    if (p.ms_x == 0u && p.ms_y == 0u && (p.lin_row & 3u) == 0u && (p.row & 3u) == 0u && (p.pitch & 3u) == 0u &&
        w * 4u + 4u <= p.bytes) {
        if (p.mode == 0u) {
            uint plane = p.lin_row * p.lin_height;
            uint r = (w * 4u) % plane;
            uint off = (w * 4u / plane) * p.layer_bytes + raw_offset(p, r % p.lin_row, r / p.lin_row);
            if (off + 4u <= p.raw_size && (off & 3u) == 0u) {
                lin[w] = raw[off >> 2];
                return;
            }
        } else {
            uint x, y;
            raw_position(p, w * 4u, x, y);
            if (x >= p.row || y >= p.height) {
                return;
            }
            raw[w] = lin[(y * p.lin_row + x) >> 2];
            return;
        }
    }
    uint value = p.mode == 0u ? 0u : raw[w];
    bool covered = false;
    for (uint k = 0u; k < 4u; k++) {
        uint i = w * 4u + k;
        if (i >= p.bytes) {
            break;
        }
        if (p.mode == 0u) {
            uint plane = p.lin_row * p.lin_height;
            uint r = i % plane;
            uint lx = r % p.lin_row, ly = r / p.lin_row;
            uint rx = (((lx / p.bpp) << p.ms_x) * p.bpp) + lx % p.bpp;
            uint off = (i / plane) * p.layer_bytes + raw_offset(p, rx, ly << p.ms_y);
            if (off < p.raw_size) {
                value |= byte_at(raw, off) << (k * 8u);
            }
        } else {
            uint x, y;
            raw_position(p, i, x, y);
            if (x < p.row && y < p.height) {
                covered = true;
                uint b = byte_at(lin, (y >> p.ms_y) * p.lin_row + ((x / p.bpp) >> p.ms_x) * p.bpp + x % p.bpp);
                value = (value & ~(0xffu << (k * 8u))) | (b << (k * 8u));
            }
        }
    }
    if (p.mode == 0u) {
        lin[w] = value;
    } else if (covered) {
        /* (swvm) Words of no pixel are left alone: raw may be memory itself (Renderer::ReadInPlace). */
        raw[w] = value;
    }
}

/* (swvm) A texel of a format's own channels: channel c in @bits[c] bits (0: none) from bit @at[c] of its bytes. */
struct TexelLayout {
    uint4 bits, at;
};

/* (Of floats: 32 bits a channel are a float's own, unorm has at most 16; halves are floats' 16.) */
static inline uint4 channel_values(float4 v, uint4 most)
{
    return select(uint4(rint(saturate(v) * float4(most))), as_type<uint4>(v), most == ~0u);
}
static inline uint4 channel_values(half4 v, uint4 most) { return uint4(as_type<ushort4>(v)) & most; }
static inline uint4 channel_values(uint4 v, uint4 most) { return v & most; }
static inline uint4 channel_values(int4 v, uint4 most) { return uint4(v) & most; }

/* A texel read, as the words of its bytes: as it is if the texture is viewed as them, else (@own) put together. */
template <typename T, bool own>
static inline uint4 texel_words(vec<T, 4> v, constant TexelLayout* l)
{
    if (!own) {
        return uint4(v);
    }
    uint4 q = channel_values(v, select((uint4(1u) << (l->bits & 31u)) - 1u, uint4(~0u), l->bits == 32u));
    uint4 words = uint4(0u);
    for (uint c = 0u; c < 4u; c++) {
        words[l->at[c] >> 5] |= q[c] << (l->at[c] & 31u);
    }
    return words;
}

/*
 * (swvm) tegra_detile's two steps with the copy between left out: raw's words from (mode 1), or the texels of (mode 0),
 * a texture viewed as the words of its bytes (R8/R16/R32/RG32/RGBA32Uint, bpp 1/2/4/8/16). Of one image, a pixel a
 * sample, rows of whole words in raw (Detiler::word_format).
 */
template <typename T, bool own>
static inline void tile_texture(device uint* raw, constant DetileParams& p, texture2d<T, access::read> tex,
                                constant TexelLayout* own_layout, uint row)
{
    /* Four words a thread: 16 bytes of a GOB are next to each other in the picture, found once (by divisions). */
    uint x = 0u, y = 0u, shift = ctz(p.bpp);
    if (p.pitch == 0u) {
        raw_position(p, row * 16u, x, y);
        if (x >= p.row || y >= p.height) {
            return;
        }
    }
    uint4 texel = uint4(0u);
    for (uint i = 0u; i < 4u; i++) {
        uint w = row * 4u + i;
        if (w * 4u >= p.bytes) {
            return;
        }
        if (p.pitch != 0u) {
            raw_position(p, w * 4u, x, y);
        } else if (i != 0u) {
            x += 4u;
        }
        if (x >= p.row || y >= p.height) {
            continue;
        }
        if (p.bpp >= 4u) {
            uint in_texel = x & (p.bpp - 1u);
            if (in_texel == 0u || p.pitch != 0u) {
                texel = texel_words<T, own>(tex.read(uint2(x >> shift, y + p.above)), own_layout);
            }
            raw[w] = texel[in_texel >> 2];
            continue;
        }
        /* Bytes past the row are left alone, as tegra_detile leaves them. */
        uint value = x + 4u <= p.row ? 0u : raw[w];
        uint mask = p.bpp == 1u ? 0xffu : 0xffffu;
        for (uint n = 0u; n < 4u; n++) {
            uint k = n * p.bpp;
            if (k < 4u && x + k < p.row) {
                uint t = texel_words<T, own>(tex.read(uint2((x + k) >> shift, y + p.above)), own_layout).x & mask;
                value = (value & ~(mask << (k * 8u))) | (t << (k * 8u));
            }
        }
        raw[w] = value;
    }
}

kernel void tegra_tile_texture(
    device uint* raw [[buffer(0)]],
    constant DetileParams& p [[buffer(2)]],
    texture2d<uint, access::read> tex [[texture(0)]],
    uint row [[thread_position_in_grid]])
{
    tile_texture<uint, false>(raw, p, tex, nullptr, row);
}

/* Likewise from a texture in its own format (own_texels), its texels put together as memory has them (@l). */
template <typename T>
kernel void tegra_tile_own(
    device uint* raw [[buffer(0)]],
    constant DetileParams& p [[buffer(2)]],
    constant TexelLayout& l [[buffer(3)]],
    texture2d<T, access::read> tex [[texture(0)]],
    uint row [[thread_position_in_grid]])
{
    tile_texture<T, true>(raw, p, tex, &l, row);
}
template [[host_name("tegra_tile_float")]] kernel void tegra_tile_own<float>(
    device uint*, constant DetileParams&, constant TexelLayout&, texture2d<float, access::read>, uint);
template [[host_name("tegra_tile_half")]] kernel void tegra_tile_own<half>(
    device uint*, constant DetileParams&, constant TexelLayout&, texture2d<half, access::read>, uint);
template [[host_name("tegra_tile_uint")]] kernel void tegra_tile_own<uint>(
    device uint*, constant DetileParams&, constant TexelLayout&, texture2d<uint, access::read>, uint);
template [[host_name("tegra_tile_int")]] kernel void tegra_tile_own<int>(
    device uint*, constant DetileParams&, constant TexelLayout&, texture2d<int, access::read>, uint);

kernel void tegra_detile_texture(
    device uint* raw [[buffer(0)]],
    constant DetileParams& p [[buffer(2)]],
    texture2d<uint, access::write> tex [[texture(0)]],
    uint2 t [[thread_position_in_grid]])
{
    if (t.x * p.bpp >= p.row || t.y >= p.height) {
        return;
    }
    uint4 v = uint4(0u);
    uint off = raw_offset(p, t.x * p.bpp, t.y);
    if (p.bpp >= 4u && off + p.bpp <= p.raw_size) {
        /* A texel's bytes are next to each other (a GOB's 16-byte rows, or a pitch row). */
        for (uint c = 0u; c < p.bpp / 4u; c++) {
            v[c] = raw[(off >> 2) + c];
        }
    } else {
        for (uint k = 0u; k < p.bpp; k++) {
            uint o = raw_offset(p, t.x * p.bpp + k, t.y);
            if (o < p.raw_size) {
                v[k >> 2] |= byte_at(raw, o) << ((k & 3u) * 8u);
            }
        }
    }
    tex.write(v, t);
}

/*
 * (swvm) Block formats (an upload's lin: each layer's rows of blocks) decoded as the console does (bc_decode.h, whose
 * copy this is): BC1-BC3 to RGBA8, BC4/BC5/EAC R11/RG11 to 16-bit channels; @tex an R32Uint (R16Uint: one channel)
 * view of the texture's level, a texel a thread.
 */
struct DecodeParams {
    uint kind;
    uint width, height;
    uint bpr, bpi;
};

constant ushort kAlphaW7[6] = { 289, 578, 892, 1156, 1470, 1759 };
constant ushort kAlphaW6[4] = { 385, 770, 1278, 1663 };

static inline uint interp5(uint a, uint b) { return ((2u * a + b) * 22u) / 8u; }
static inline uint half5(uint a, uint b) { return ((a + b) * 33u) / 8u; }
static inline uint interp6(int a, int b) { int d = b - a; return uint((256 * a + d / 4 + 128 + d * 80) / 256); }
static inline uint half6(int a, int b) { int d = b - a; return uint((256 * a + d / 4 + 128 + d * 128) / 256); }

constant uchar kBc4Near7[6] = { 0, 0, 1, 0, 1, 1 };
constant uchar kBc4W7[6] = { 9, 18, 36, 36, 18, 9 };
constant uchar kBc4Near5[4] = { 0, 0, 1, 1 };
constant uchar kBc4W5[4] = { 12, 24, 24, 12 };
constant char kEacModifiers[16][8] = {
    { -3, -6, -9, -15, 2, 5, 8, 14 }, { -3, -7, -10, -13, 2, 6, 9, 12 }, { -2, -5, -8, -13, 1, 4, 7, 12 },
    { -2, -4, -6, -13, 1, 3, 5, 12 }, { -3, -6, -8, -12, 2, 5, 7, 11 },  { -3, -7, -9, -11, 2, 6, 8, 10 },
    { -4, -7, -8, -11, 3, 6, 7, 10 }, { -3, -5, -8, -11, 2, 4, 7, 10 },  { -2, -6, -8, -10, 1, 5, 7, 9 },
    { -2, -5, -8, -10, 1, 4, 7, 9 },  { -2, -4, -8, -10, 1, 3, 7, 9 },   { -2, -5, -7, -10, 1, 4, 6, 9 },
    { -3, -4, -7, -10, 2, 3, 6, 9 },  { -1, -2, -3, -10, 0, 1, 2, 9 },   { -4, -6, -8, -9, 3, 5, 7, 8 },
    { -3, -5, -7, -9, 2, 4, 6, 8 },
};

static inline int sbyte(uint b) { return int(b ^ 0x80u) - 128; }
static inline int expand4(int v, bool snorm)
{
    int m = abs(v), e = (m << 8) | (m << 1) | (m >> 6);
    return snorm ? (v < 0 ? -e : e) : v * 257;
}

/* BC4 channel block @b (its 8 bytes as two words): texel @t's 16 bits (bc4_texel). */
static inline uint bc4_texel(uint2 b, uint t, bool snorm)
{
    int a0 = snorm ? max(sbyte(b.x & 0xffu), -127) : int(b.x & 0xffu);
    int a1 = snorm ? max(sbyte((b.x >> 8) & 0xffu), -127) : int((b.x >> 8) & 0xffu);
    ulong bits = ulong(b.x >> 16) | (ulong(b.y) << 16);
    uint i = uint(bits >> (3u * t)) & 7u;
    bool eight = a0 > a1;
    int v;
    if (i < 2u) {
        v = expand4(i == 0u ? a0 : a1, snorm);
    } else if (!eight && i >= 6u) {
        v = i == 6u ? (snorm ? -32767 : 0) : (snorm ? 32767 : 65535);
    } else {
        bool from_a1 = eight ? kBc4Near7[i - 2u] != 0 : kBc4Near5[i - 2u] != 0;
        int w = eight ? int(kBc4W7[i - 2u]) : int(kBc4W5[i - 2u]);
        int near = from_a1 ? a1 : a0, far = from_a1 ? a0 : a1;
        v = expand4(near, snorm) + (far - near) * w * 4;
    }
    return uint(v) & 0xffffu;
}

static inline uint bswap32(uint x)
{
    return (x << 24) | ((x & 0xff00u) << 8) | ((x >> 8) & 0xff00u) | (x >> 24);
}

/* EAC R11 channel block @b: texel @t's 16 bits (eac11_texel). */
static inline uint eac11_texel(uint2 b, uint t, bool snorm)
{
    ulong q = (ulong(bswap32(b.x)) << 32) | ulong(bswap32(b.y));
    uint mult = uint(q >> 52) & 15u, table = uint(q >> 48) & 15u;
    uint k = (t & 3u) * 4u + (t >> 2);
    int m = int(kEacModifiers[table][uint(q >> (45u - 3u * k)) & 7u]);
    int mod = mult != 0u ? m * int(mult) * 8 : m;
    if (!snorm) {
        int v = clamp(int(uint(q >> 56)) * 8 + 4 + mod, 0, 2047);
        return uint((v << 5) | (v >> 6));
    }
    int base = max(sbyte(uint(q >> 56)), -127);
    int v = clamp(base * 8 + mod, -1023, 1023), a = abs(v), e = (a << 5) | (a >> 5);
    return uint(v < 0 ? -e : e) & 0xffffu;
}

kernel void tegra_decode_bc(
    device const uint* lin [[buffer(1)]],
    constant DecodeParams& p [[buffer(2)]],
    texture2d_array<uint, access::write> tex [[texture(0)]],
    uint3 t [[thread_position_in_grid]])
{
    if (t.x >= p.width || t.y >= p.height) {
        return;
    }
    bool eight_bytes = p.kind == 1u || p.kind == 4u || p.kind == 5u || p.kind == 8u || p.kind == 9u;
    uint bytes = eight_bytes ? 8u : 16u;
    uint at = (t.z * p.bpi + (t.y >> 2) * p.bpr + (t.x >> 2) * bytes) >> 2;
    if (p.kind >= 4u) {
        /* 4-7 BC4, BC4 snorm, BC5, BC5 snorm; 8-11 EAC R11, R11 snorm, RG11, RG11 snorm */
        bool snorm = (p.kind & 1u) != 0u, eac = p.kind >= 8u, two = !eight_bytes;
        uint texel = (t.y & 3u) * 4u + (t.x & 3u);
        uint2 c0 = uint2(lin[at], lin[at + 1u]);
        uint v = eac ? eac11_texel(c0, texel, snorm) : bc4_texel(c0, texel, snorm);
        if (two) {
            uint2 c1 = uint2(lin[at + 2u], lin[at + 3u]);
            v |= (eac ? eac11_texel(c1, texel, snorm) : bc4_texel(c1, texel, snorm)) << 16;
        }
        tex.write(uint4(v, 0u, 0u, 0u), t.xy, t.z);
        return;
    }
    uint2 alpha = p.kind == 1u ? uint2(0u) : uint2(lin[at], lin[at + 1u]);
    uint2 colour = p.kind == 1u ? uint2(lin[at], lin[at + 1u]) : uint2(lin[at + 2u], lin[at + 3u]);
    uint texel = (t.y & 3u) * 4u + (t.x & 3u);
    uint c0 = colour.x & 0xffffu, c1 = colour.x >> 16;
    uint i = (colour.y >> (2u * texel)) & 3u;
    uint r0 = c0 >> 11, g0 = (c0 >> 5) & 63u, b0 = c0 & 31u;
    uint r1 = c1 >> 11, g1 = (c1 >> 5) & 63u, b1 = c1 & 31u;
    uint g0e = (g0 << 2) | (g0 >> 4), g1e = (g1 << 2) | (g1 >> 4);
    uint v;
    if (i == 0u) {
        v = ((r0 << 3) | (r0 >> 2)) | g0e << 8 | ((b0 << 3) | (b0 >> 2)) << 16 | 0xff000000u;
    } else if (i == 1u) {
        v = ((r1 << 3) | (r1 >> 2)) | g1e << 8 | ((b1 << 3) | (b1 >> 2)) << 16 | 0xff000000u;
    } else if (p.kind != 1u || c0 > c1) {
        /* BC2's and BC3's colour blocks are always 4-colour. */
        v = i == 2u ? interp5(r0, r1) | interp6(int(g0e), int(g1e)) << 8 | interp5(b0, b1) << 16 | 0xff000000u
                    : interp5(r1, r0) | interp6(int(g1e), int(g0e)) << 8 | interp5(b1, b0) << 16 | 0xff000000u;
    } else {
        v = i == 2u ? half5(r0, r1) | half6(int(g0e), int(g1e)) << 8 | half5(b0, b1) << 16 | 0xff000000u : 0u;
    }
    if (p.kind == 2u) {
        uint nib = ((texel < 8u ? alpha.x : alpha.y) >> (4u * (texel & 7u))) & 15u;
        v = (v & 0xffffffu) | (nib * 17u) << 24;
    } else if (p.kind == 3u) {
        uint a0 = alpha.x & 0xffu, a1 = (alpha.x >> 8) & 0xffu;
        ulong bits = ulong(alpha.x >> 16) | (ulong(alpha.y) << 16);
        uint ai = uint(bits >> (3u * texel)) & 7u;
        uint a;
        if (ai == 0u) {
            a = a0;
        } else if (ai == 1u) {
            a = a1;
        } else if (a0 > a1) {
            uint w = kAlphaW7[ai - 2u];
            a = ((2048u - w) * a0 + w * a1 + 1024u) >> 11;
        } else if (ai < 6u) {
            uint w = kAlphaW6[ai - 2u];
            a = ((2048u - w) * a0 + w * a1 + 1024u) >> 11;
        } else {
            a = ai == 6u ? 0u : 255u;
        }
        v = (v & 0xffffffu) | a << 24;
    }
    tex.write(uint4(v, 0u, 0u, 0u), t.xy, t.z);
}

/*
 * (swvm) Blocks kept native, fixed before Metal decodes them (bc_decode.h bc_fix_blocks, whose copy this is), @n of
 * @kind in @lin: BC7's reserved-mode ones (first byte 0) made all-zero mode 6 ones; BC2/BC3's colour blocks with
 * c0 <= c1 made the 4-colour ones the console reads them as.
 */
struct FixParams {
    uint n, kind;
};

kernel void tegra_fix_blocks(
    device uint4* lin [[buffer(1)]],
    constant FixParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) {
        return;
    }
    uint4 b = lin[i];
    if (p.kind == 12u) {
        if ((b.x & 0xffu) == 0u) {
            lin[i] = uint4(0x40u, 0u, 0u, 0u);
        }
        return;
    }
    uint c0 = b.z & 0xffffu, c1 = b.z >> 16;
    if (c0 < c1) {
        lin[i] = uint4(b.x, b.y, c1 | c0 << 16, b.w ^ 0x55555555u);
    } else if (c0 == c1) {
        lin[i] = uint4(b.x, b.y, b.z, 0u);
    }
}

/* Detiler::copy. */
kernel void tegra_copy_words(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    dst[i] = src[i];
}

/* Detiler::copy_image: views of both as the words of their texels. */
kernel void tegra_copy_image(
    texture2d<uint, access::read> src [[texture(0)]],
    texture2d<uint, access::write> dst [[texture(1)]],
    uint2 t [[thread_position_in_grid]])
{
    dst.write(src.read(t), t);
}
)";

/* As the shader's TexelLayout. */
struct TexelLayout {
    uint32_t bits[4], at[4];
};

/* What a shader reads the texels of a format as, exactly: their bytes are put together from it again. */
struct OwnTexels {
    MTLPixelFormat view; /* the format, without sRGB (a view that needs no usage of its own) */
    enum Kind : uint8_t { kFloat, kHalf, kUint, kInt } kind;
    TexelLayout layout;
};

/* Whether @f is one a texel's bytes are viewed as (word_format). */
bool is_words(MTLPixelFormat f)
{
    return f == MTLPixelFormatR8Uint || f == MTLPixelFormatR16Uint || f == MTLPixelFormatR32Uint ||
           f == MTLPixelFormatRG32Uint || f == MTLPixelFormatRGBA32Uint;
}

/*
 * Of the formats whose every value a read gives exactly: integers, unorm (k / most, which rounds back to k), and floats
 * (Metal does not say so, but measured: read as halves or floats they keep all their bits, a NaN's too).
 * Not snorm (-128 and -127 are both -1), nor RG11B10F.
 */
std::optional<OwnTexels> own_texels(MTLPixelFormat format)
{
    const auto of = [](MTLPixelFormat view, OwnTexels::Kind kind, uint32_t channels, uint32_t bits) {
        OwnTexels t{ view, kind, {} };
        for (uint32_t c = 0; c < channels; c++) {
            t.layout.bits[c] = bits;
            t.layout.at[c] = c * bits;
        }
        return t;
    };
    constexpr auto kFloat = OwnTexels::kFloat;
    constexpr auto kUint = OwnTexels::kUint, kInt = OwnTexels::kInt;
    switch (format) {
    case MTLPixelFormatR8Unorm: return of(format, kFloat, 1, 8);
    case MTLPixelFormatRG8Unorm: return of(format, kFloat, 2, 8);
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB:
        return of(MTLPixelFormatRGBA8Unorm, kFloat, 4, 8);
    case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB:
        return OwnTexels{ MTLPixelFormatBGRA8Unorm, kFloat, { { 8, 8, 8, 8 }, { 16, 8, 0, 24 } } };
    case MTLPixelFormatR16Unorm: return of(format, kFloat, 1, 16);
    case MTLPixelFormatRG16Unorm: return of(format, kFloat, 2, 16);
    case MTLPixelFormatRGBA16Unorm: return of(format, kFloat, 4, 16);
    case MTLPixelFormatR16Float: return of(format, OwnTexels::kHalf, 1, 16);
    case MTLPixelFormatRG16Float: return of(format, OwnTexels::kHalf, 2, 16);
    case MTLPixelFormatRGBA16Float: return of(format, OwnTexels::kHalf, 4, 16);
    case MTLPixelFormatR32Float: return of(format, kFloat, 1, 32);
    case MTLPixelFormatRG32Float: return of(format, kFloat, 2, 32);
    case MTLPixelFormatRGBA32Float: return of(format, kFloat, 4, 32);
    case MTLPixelFormatRGB10A2Unorm:
        return OwnTexels{ format, kFloat, { { 10, 10, 10, 2 }, { 0, 10, 20, 30 } } };
    case MTLPixelFormatRGB10A2Uint:
        return OwnTexels{ format, kUint, { { 10, 10, 10, 2 }, { 0, 10, 20, 30 } } };
    case MTLPixelFormatRG8Uint: return of(format, kUint, 2, 8);
    case MTLPixelFormatRGBA8Uint: return of(format, kUint, 4, 8);
    case MTLPixelFormatRG16Uint: return of(format, kUint, 2, 16);
    case MTLPixelFormatRGBA16Uint: return of(format, kUint, 4, 16);
    case MTLPixelFormatR8Sint: return of(format, kInt, 1, 8);
    case MTLPixelFormatRG8Sint: return of(format, kInt, 2, 8);
    case MTLPixelFormatRGBA8Sint: return of(format, kInt, 4, 8);
    case MTLPixelFormatR16Sint: return of(format, kInt, 1, 16);
    case MTLPixelFormatRG16Sint: return of(format, kInt, 2, 16);
    case MTLPixelFormatRGBA16Sint: return of(format, kInt, 4, 16);
    case MTLPixelFormatR32Sint: return of(format, kInt, 1, 32);
    case MTLPixelFormatRG32Sint: return of(format, kInt, 2, 32);
    case MTLPixelFormatRGBA32Sint: return of(format, kInt, 4, 32);
    default: return std::nullopt;
    }
}

size_t round_up4(size_t size)
{
    return (size + 3) & ~size_t(3);
}

DetileParams detile_params(const Surface &s, uint32_t mode, size_t bytes, size_t raw_size, size_t layer_bytes);

} // namespace

id<MTLComputeCommandEncoder> PassEncoders::compute()
{
    if (!compute_) {
        id<MTLCommandBuffer> cmd = begin();
        compute_ = [[cmd computeCommandEncoder] retain];
    }
    return compute_;
}

id<MTLBlitCommandEncoder> PassEncoders::blit()
{
    if (!blit_) {
        id<MTLCommandBuffer> cmd = begin();
        blit_ = [[cmd blitCommandEncoder] retain];
    }
    return blit_;
}

void PassEncoders::end_encoders()
{
    [compute_ endEncoding];
    [compute_ release];
    compute_ = nil;
    [blit_ endEncoding];
    [blit_ release];
    blit_ = nil;
}

Detiler::Detiler(Core &core, id<MTLDevice> device)
    : device_([device retain])
{
    @autoreleasepool {
        NSError *err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:kDetilerMslSource
                                                   options:nil
                                                     error:&err];
        if (!lib) {
            core.log("gpu: metal: detiler library failed: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
            return;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"tegra_detile"];
        pipeline_ = [device_ newComputePipelineStateWithFunction:fn error:&err];
        [fn release];
        /* Without them (failed to build), through the copies as before. */
        fn = [lib newFunctionWithName:@"tegra_tile_texture"];
        tile_texture_ = [device_ newComputePipelineStateWithFunction:fn error:nil];
        [fn release];
        fn = [lib newFunctionWithName:@"tegra_detile_texture"];
        detile_texture_ = [device_ newComputePipelineStateWithFunction:fn error:nil];
        [fn release];
        fn = [lib newFunctionWithName:@"tegra_decode_bc"];
        decode_bc_ = [device_ newComputePipelineStateWithFunction:fn error:&err];
        [fn release];
        fn = [lib newFunctionWithName:@"tegra_fix_blocks"];
        fix_blocks_ = [device_ newComputePipelineStateWithFunction:fn error:nil];
        [fn release];
        fn = [lib newFunctionWithName:@"tegra_copy_words"];
        copy_words_ = [device_ newComputePipelineStateWithFunction:fn error:nil];
        [fn release];
        fn = [lib newFunctionWithName:@"tegra_copy_image"];
        copy_image_ = [device_ newComputePipelineStateWithFunction:fn error:nil];
        [fn release];
        for (const auto &[kind, name] : { std::pair(OwnTexels::kFloat, @"tegra_tile_float"),
                                          std::pair(OwnTexels::kHalf, @"tegra_tile_half"),
                                          std::pair(OwnTexels::kUint, @"tegra_tile_uint"),
                                          std::pair(OwnTexels::kInt, @"tegra_tile_int") }) {
            fn = [lib newFunctionWithName:name];
            tile_own_[kind] = [device_ newComputePipelineStateWithFunction:fn error:nil];
            [fn release];
        }
        if (!decode_bc_) {
            core.log("gpu: metal: BC decode pipeline failed: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        [lib release];
        if (!pipeline_) {
            core.log("gpu: metal: detiler pipeline failed: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }
}

Detiler::~Detiler()
{
    [tile_texture_ release];
    [detile_texture_ release];
    [decode_bc_ release];
    [fix_blocks_ release];
    [copy_words_ release];
    [copy_image_ release];
    for (id<MTLComputePipelineState> pso : tile_own_) {
        [pso release];
    }
    [pipeline_ release];
    [device_ release];
}

void Detiler::encode(id<MTLComputeCommandEncoder> enc, const Surface &s, uint32_t mode, size_t bytes,
                     size_t raw_size, size_t layer_bytes, id<MTLBuffer> raw_buf, size_t raw_offset,
                     id<MTLBuffer> lin_buf, size_t lin_offset)
{
    if (!pipeline_ || bytes == 0) {
        return;
    }
    const DetileParams params = detile_params(s, mode, bytes, raw_size, layer_bytes);
    [enc setComputePipelineState:pipeline_];
    [enc setBuffer:raw_buf offset:raw_offset atIndex:0];
    [enc setBuffer:lin_buf offset:lin_offset atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];

    const NSUInteger words = round_up4(bytes) / 4;
    const NSUInteger tg = std::min<NSUInteger>(pipeline_.maxTotalThreadsPerThreadgroup, 256);
    [enc dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

namespace {

DetileParams detile_params(const Surface &s, uint32_t mode, size_t bytes, size_t raw_size, size_t layer_bytes)
{
    const uint32_t row = s.width * s.bytes_per_pixel;
    DetileParams params{};
    params.mode = mode;
    params.row = row;
    params.height = s.height;
    params.pitch = s.pitch_linear ? s.pitch : 0;
    params.gobs_x = s.pitch_linear ? (row + 63) / 64 : s.gobs_x();
    params.bh = s.block_height_log2;
    params.bytes = static_cast<uint32_t>(bytes);
    params.raw_size = static_cast<uint32_t>(raw_size);
    params.layer_bytes = static_cast<uint32_t>(layer_bytes);
    params.bpp = std::max(s.bytes_per_pixel, 1u);
    params.ms_x = s.ms_x;
    params.ms_y = s.ms_y;
    params.lin_row = s.host_width() * s.bytes_per_pixel;
    params.lin_height = s.host_height();
    params.bd = s.pitch_linear ? 0 : s.block_depth_log2;
    params.zs = s.pitch_linear ? 0 : s.z & ((1u << s.block_depth_log2) - 1);
    params.above = s.beside.above;
    return params;
}

} // namespace

MTLPixelFormat Detiler::word_format(id<MTLTexture> tex, const Surface &s, uint32_t bytes_per_row, uint32_t layers,
                                    uint32_t level, bool write) const
{
    const uint32_t bpp = s.bytes_per_pixel;
    /*
     * One image of the texture, all of it (or some rows: Surface::beside), rows of its texels' bytes (no format
     * expanded), a pixel a sample; rows of whole words in raw. A colour format not compressed (below the
     * block-compressed ones): one of a size its words view (Metal's reinterpretation of a size class), from or into
     * which a shader reads or writes.
     */
    MTLPixelFormat f;
    switch (bpp) {
    case 1: f = MTLPixelFormatR8Uint; break;
    case 2: f = MTLPixelFormatR16Uint; break;
    case 4: f = MTLPixelFormatR32Uint; break;
    case 8: f = MTLPixelFormatRG32Uint; break;
    case 16: f = MTLPixelFormatRGBA32Uint; break;
    default: return MTLPixelFormatInvalid;
    }
    const MTLTextureUsage need = write ? MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead;
    if (!pipeline_ || !(write ? detile_texture_ : tile_texture_) || layers != 1 || level != 0 || s.ms_x || s.ms_y ||
        (s.pitch_linear && (s.pitch & 3)) || [tex textureType] != MTLTextureType2D ||
        [tex width] != s.host_width() || read_rows(tex, s) != s.host_height() ||
        bytes_per_row != s.host_width() * bpp || [tex pixelFormat] == MTLPixelFormatInvalid || [tex pixelFormat] >= MTLPixelFormatBC1_RGBA ||
        ([tex usage] & need) != need) {
        return MTLPixelFormatInvalid;
    }
    if ([tex pixelFormat] == f || ([tex usage] & MTLTextureUsagePixelFormatView)) {
        return f;
    }
    /* Not made to be viewed as words (TargetCache::target_usage): read in its own format, if that is exact. */
    const auto own = own_texels([tex pixelFormat]);
    return own && !write && tile_own_[own->kind] ? own->view : MTLPixelFormatInvalid;
}

id<MTLTexture> Detiler::kept_view(id<MTLTexture> tex, MTLPixelFormat words, id<MTLTexture> &kept)
{
    if ([tex pixelFormat] == words) {
        return nil;
    }
    if (!kept) {
        impl::check_usage(tex, words);
        kept = [tex newTextureViewWithPixelFormat:words];
    }
    return [kept pixelFormat] == words ? kept : nil;
}

void Detiler::encode_texture(id<MTLComputeCommandEncoder> enc, id<MTLTexture> tex, id<MTLTexture> kept,
                             MTLPixelFormat words, const Surface &s, bool write, size_t raw_size, id<MTLBuffer> raw_buf,
                             size_t raw_offset)
{
    const DetileParams params = detile_params(s, write ? 0 : 1, raw_size, raw_size, raw_size);
    impl::check_usage(tex, words, write ? MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead);
    id<MTLTexture> view = kept                          ? [kept retain]
                          : [tex pixelFormat] == words ? [tex retain]
                                                       : [tex newTextureViewWithPixelFormat:words];
    const auto own = is_words(words) ? std::nullopt : own_texels(words);
    id<MTLComputePipelineState> pso = own ? tile_own_[own->kind] : write ? detile_texture_ : tile_texture_;
    [enc setComputePipelineState:pso];
    if (own) {
        [enc setBytes:&own->layout length:sizeof(own->layout) atIndex:3];
    }
    [enc setBuffer:raw_buf offset:raw_offset atIndex:0];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc setTexture:view atIndex:0];
    if (write) {
        [enc dispatchThreads:MTLSizeMake(s.host_width(), s.host_height(), 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    } else {
        const NSUInteger tg = std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, 256);
        [enc dispatchThreads:MTLSizeMake((raw_size + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    [view release]; /* (the command buffer holds it) */
}

void Detiler::copy_to_texture(id<MTLBlitCommandEncoder> blit, const Upload &u)
{
    const NSUInteger w = std::max<NSUInteger>([u.texture width] >> u.level, 1);
    const NSUInteger h = std::max<NSUInteger>([u.texture height] >> u.level, 1);
    for (uint32_t layer = 0; layer < u.layers; layer++) {
        [blit copyFromBuffer:u.lin
                sourceOffset:size_t(layer) * u.bytes_per_image
           sourceBytesPerRow:u.bytes_per_row
         sourceBytesPerImage:u.bytes_per_image
                  sourceSize:MTLSizeMake(w, h, 1)
                   toTexture:u.texture
            destinationSlice:layer
            destinationLevel:u.level
           destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
}

void Detiler::copy(PassEncoders &x, const Copy *copies, size_t n, id<MTLBuffer> dst)
{
    constexpr size_t kMost = 16; /* (each waits for the one before) */
    bool words = copy_words_ && n <= kMost;
    for (size_t i = 0; i < n && words; i++) {
        words = !((copies[i].from | copies[i].to | copies[i].size) & 3) && copies[i].src != dst;
    }
    if (!words) {
        for (size_t i = 0; i < n; i++) {
            [x.blit() copyFromBuffer:copies[i].src
                        sourceOffset:copies[i].from
                            toBuffer:dst
                   destinationOffset:copies[i].to
                                size:copies[i].size];
        }
        return;
    }
    id<MTLComputeCommandEncoder> enc = x.compute();
    [enc setComputePipelineState:copy_words_];
    for (size_t i = 0; i < n; i++) {
        if (!copies[i].size) {
            continue;
        }
        [enc setBuffer:copies[i].src offset:copies[i].from atIndex:0];
        [enc setBuffer:dst offset:copies[i].to atIndex:1];
        [enc dispatchThreads:MTLSizeMake(copies[i].size / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

MTLPixelFormat Detiler::image_words(id<MTLTexture> src) const
{
    if (!copy_image_ || [src textureType] != MTLTextureType2D || [src sampleCount] != 1 ||
        ([src usage] & (MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView)) !=
            (MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView)) {
        return MTLPixelFormatInvalid;
    }
    switch ([src pixelFormat]) {
    case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Snorm: case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint:
        return MTLPixelFormatR8Uint;
    case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
    case MTLPixelFormatR16Float: case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Snorm: case MTLPixelFormatRG8Uint:
    case MTLPixelFormatRG8Sint:
        return MTLPixelFormatR16Uint;
    case MTLPixelFormatR32Float: case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatRG16Unorm:
    case MTLPixelFormatRG16Snorm: case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRG16Float:
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatRGBA8Snorm:
    case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA8Sint: case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB: case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatRGB10A2Uint:
    case MTLPixelFormatRG11B10Float:
        return MTLPixelFormatR32Uint;
    case MTLPixelFormatRG32Float: case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint:
    case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGBA16Snorm: case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatRGBA16Sint: case MTLPixelFormatRGBA16Float:
        return MTLPixelFormatRG32Uint;
    case MTLPixelFormatRGBA32Float: case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint:
        return MTLPixelFormatRGBA32Uint;
    default:
        return MTLPixelFormatInvalid;
    }
}

void Detiler::copy_image(PassEncoders &x, id<MTLTexture> src, id<MTLTexture> view, id<MTLTexture> dst,
                         MTLPixelFormat words, uint32_t level, uint32_t layer, uint32_t w, uint32_t h)
{
    impl::check_usage(src, words, MTLTextureUsageShaderRead);
    impl::check_usage(dst, words, MTLTextureUsageShaderWrite);
    id<MTLTexture> from = view ? [view retain] : [src newTextureViewWithPixelFormat:words];
    id<MTLTexture> to = [dst newTextureViewWithPixelFormat:words
                                               textureType:MTLTextureType2D
                                                    levels:NSMakeRange(level, 1)
                                                    slices:NSMakeRange(layer, 1)];
    id<MTLComputeCommandEncoder> enc = x.compute();
    [enc setComputePipelineState:copy_image_];
    [enc setTexture:from atIndex:0];
    [enc setTexture:to atIndex:1];
    [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [from release]; /* (the command buffer holds them) */
    [to release];
}

void Detiler::upload_to_textures(PassEncoders &x, const Upload *ups, size_t n)
{
    /*
     * Those without @lin into the texture by the shader (word_format): not through a copy. A texture that
     * one before copies into, after those copies (the rest's, after all of these).
     */
    size_t copied = 0; /* (those before it copied) */
    const auto copy_to = [&](size_t end) {
        for (; copied < end; copied++) {
            if (ups[copied].lin && (!ups[copied].bc || bc_fixed(ups[copied].bc))) {
                copy_to_texture(x.blit(), ups[copied]);
            }
        }
    };
    if (pipeline_) {
        for (size_t i = 0; i < n; i++) {
            const Upload &u = ups[i];
            const size_t total_lin = upload_bytes(u.layers, u.bytes_per_image);
            if (total_lin && !u.lin) {
                for (size_t j = copied; j < i; j++) {
                    if (ups[j].lin && ups[j].texture == u.texture) {
                        copy_to(i);
                        break;
                    }
                }
                const MTLPixelFormat words = word_format(u.texture, u.s, u.bytes_per_row, u.layers, u.level, true);
                encode_texture(x.compute(), u.texture, u.view, words, u.s, true, u.raw_size, u.raw, u.raw_offset);
            } else if (total_lin) {
                id<MTLComputeCommandEncoder> enc = x.compute();
                encode(enc, u.s, 0, total_lin, u.raw_size, u.layer_bytes, u.raw, u.raw_offset, u.lin, 0);
                if (bc_fixed(u.bc) && fix_blocks_) {
                    /* (after the detile into lin: the encoder runs its dispatches in order) */
                    static_assert(kBc7Fix == 12, "tegra_fix_blocks's kind");
                    const uint32_t blocks = uint32_t(total_lin / 16);
                    const uint32_t params[2] = { blocks, u.bc };
                    [enc setComputePipelineState:fix_blocks_];
                    [enc setBuffer:u.lin offset:0 atIndex:1];
                    [enc setBytes:params length:sizeof(params) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
        }
    }
    copy_to(n);
    /* Decoded block formats: their blocks (detiled above) decoded into the texture. */
    for (size_t i = 0; i < n && pipeline_ && decode_bc_; i++) {
        if (ups[i].bc && !bc_fixed(ups[i].bc) && ups[i].lin) {
            encode_decode_bc(x.compute(), ups[i]);
        }
    }
}

void Detiler::encode_decode_bc(id<MTLComputeCommandEncoder> enc, const Upload &u)
{
    const uint32_t w = std::max<uint32_t>(uint32_t([u.texture width]) >> u.level, 1);
    const uint32_t h = std::max<uint32_t>(uint32_t([u.texture height]) >> u.level, 1);
    const DecodeParams params{ u.bc, w, h, u.bytes_per_row, u.bytes_per_image };
    id<MTLTexture> view = [u.texture newTextureViewWithPixelFormat:bc_texel_bytes(u.bc) == 2 ? MTLPixelFormatR16Uint
                                                                                         : MTLPixelFormatR32Uint
                                                       textureType:MTLTextureType2DArray
                                                            levels:NSMakeRange(u.level, 1)
                                                            slices:NSMakeRange(0, u.layers)];
    [enc setComputePipelineState:decode_bc_];
    [enc setBuffer:u.lin offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc setTexture:view atIndex:0];
    [enc dispatchThreads:MTLSizeMake(w, h, u.layers) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [view release]; /* (the command buffer holds it) */
}

void Detiler::copy_from_texture(id<MTLBlitCommandEncoder> blit, const Read &r)
{
    [blit copyFromTexture:r.texture
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, r.s.beside.above, 0)
               sourceSize:MTLSizeMake([r.texture width], read_rows(r.texture, r.s), 1)
                 toBuffer:r.lin
        destinationOffset:0
   destinationBytesPerRow:r.bytes_per_row
 destinationBytesPerImage:read_bytes(r.texture, r.s, r.bytes_per_row)];
}

void Detiler::read_from_textures(PassEncoders &x, const Read *reads, size_t n)
{
    /* Those without @lin from the texture by the shader (word_format): not through a copy. */
    for (size_t i = 0; i < n; i++) {
        if (reads[i].lin) {
            copy_from_texture(x.blit(), reads[i]);
        }
    }
    if (!pipeline_) {
        return;
    }
    for (size_t i = 0; i < n; i++) {
        const Read &r = reads[i];
        if (r.raw_size && !r.lin) {
            const MTLPixelFormat words = word_format(r.texture, r.s, r.bytes_per_row, 1, 0, false);
            encode_texture(x.compute(), r.texture, r.view, words, r.s, false, r.raw_size, r.raw, r.raw_offset);
        } else if (r.raw_size) {
            encode(x.compute(), r.s, 1, r.raw_size, r.raw_size, r.raw_size, r.raw, r.raw_offset, r.lin, 0);
        }
    }
}

} // namespace tegra_gpu::metal
