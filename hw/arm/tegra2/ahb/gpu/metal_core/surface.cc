/*
 * Tegra X1 GM20B GPU core: surfaces in GPU memory.
 *
 * Block linear layout as in yuzu's video_core/textures/decoders.cpp
 * (Copyright 2018 yuzu Emulator Project, GPL-2.0-or-later).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "surface.h"
#include "texture.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "memory.h"
#include "unorm_tables.h"

namespace tegra_gpu {

namespace {

/* A GOB is 64 bytes by 8 rows. */
constexpr uint32_t kGobWidthShift = 6;
constexpr uint32_t kGobHeightShift = 3;
constexpr uint32_t kGobShift = kGobWidthShift + kGobHeightShift;

/* Scatter the low bits of @value into the set bits of @mask. */
constexpr uint32_t pdep(uint32_t value, uint32_t mask)
{
    uint32_t result = 0;
    for (uint32_t bit = 1; mask; bit <<= 1) {
        const uint32_t lowest = mask & -mask;
        if (value & bit) {
            result |= lowest;
        }
        mask &= mask - 1;
    }
    return result;
}

constexpr uint32_t kSwizzleXBits = 0b100101111;
constexpr uint32_t kSwizzleYBits = 0b011010000;

uint32_t div_ceil_shift(uint32_t value, uint32_t shift)
{
    return (value + (1u << shift) - 1) >> shift;
}

uint8_t unorm8(float f)
{
    return uint8_t(std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f));
}

uint16_t unorm16(float f)
{
    return uint16_t(std::lround(std::clamp(f, 0.0f, 1.0f) * 65535.0f));
}

int8_t snorm8(float f)
{
    return int8_t(std::lround(std::clamp(f, -1.0f, 1.0f) * 127.0f));
}

int16_t snorm16(float f)
{
    return int16_t(std::lround(std::clamp(f, -1.0f, 1.0f) * 32767.0f));
}

float linear_to_srgb(float f)
{
    f = std::clamp(f, 0.0f, 1.0f);
    return f <= 0.0031308f ? f * 12.92f : 1.055f * std::pow(f, 1.0f / 2.4f) - 0.055f;
}

/*
 * A float of 5 bits of exponent and @mantissa_bits of mantissa, as the hardware stores fp32 in float render
 * targets, by draws and clears alike (measured): truncated toward zero, denormals too; past the largest finite value
 * that value (infinities stay); a NaN the top bits of its payload, at least 1. @is_signed: a sign bit above (fp16);
 * without it (R11G11B10F's 11 and 10 bits) negatives are 0.
 */
uint32_t to_small_float(float f, uint32_t mantissa_bits, bool is_signed)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = is_signed ? (bits >> 31) << (5 + mantissa_bits) : 0;
    const uint32_t exponent = (bits >> 23) & 0xff, mantissa = bits & 0x7fffff;
    const uint32_t inf = 31u << mantissa_bits, shift = 23 - mantissa_bits;
    if (exponent == 0xff && mantissa) {
        return sign | inf | std::max(mantissa >> shift, 1u);
    }
    if ((bits >> 31) && !is_signed) {
        return 0;
    }
    if (exponent == 0xff) {
        return sign | inf;
    }
    const int32_t e = int32_t(exponent) - 127 + 15;
    if (e >= 31) {
        return sign | (inf - 1);
    }
    if (e <= 0) {                                   /* a denormal: (1.m) >> (1 - e), truncated */
        const uint32_t s = shift + uint32_t(1 - e);
        return sign | (s < 32 ? (mantissa | 0x800000) >> s : 0);
    }
    return sign | uint32_t(e) << mantissa_bits | mantissa >> shift;
}

uint16_t to_half(float f)
{
    return uint16_t(to_small_float(f, 10, true));
}

template <typename T> void put(std::array<uint8_t, 16> &pixel, uint32_t offset, T value)
{
    std::memcpy(pixel.data() + offset, &value, sizeof(T));
}

void mask_bytes(PackedColor &c, uint32_t channel, uint32_t offset, uint32_t size)
{
    std::fill_n(c.channel_mask[channel].begin() + offset, size, 0xff);
}

/* The NaN whose top @bits payload bits are @m. */
float nan_of(uint32_t m, uint32_t bits)
{
    const uint32_t v = 0x7f800000 | m << (23 - bits);
    float f;
    std::memcpy(&f, &v, sizeof f);
    return f;
}

float from_half(uint16_t h)
{
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    const float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? nan_of(m, 10) : INFINITY) : std::ldexp(float(m | 0x400),
                                                                                                     int(e) - 25);
    return h & 0x8000 ? -v : v;
}

/* An unsigned float of @mantissa_bits bits of mantissa and 5 of exponent (R11G11B10F's). */
float from_small_float(uint32_t v, uint32_t mantissa_bits)
{
    const uint32_t e = v >> mantissa_bits, m = v & ((1u << mantissa_bits) - 1);
    if (e == 31) {
        return m ? nan_of(m, mantissa_bits) : INFINITY;
    }
    return e == 0 ? std::ldexp(float(m), -14 - int(mantissa_bits))
                  : std::ldexp(float(m | (1u << mantissa_bits)), int(e) - 15 - int(mantissa_bits));
}


/*
 * A clear's component as the hardware stores it in @bits bits: truncated to bits + 4 fractional bits, then
 * rounded to the nearest value, halves down. NaN, negatives and denormals 0, past 1 the largest.
 */
uint32_t clear_unorm(float x, uint32_t bits)
{
    if (!(x > 0)) {
        return 0;
    }
    const uint32_t max = (1u << bits) - 1;
    if (x >= 1) {
        return max;
    }
    const double scale = std::ldexp(1.0, int(bits) + 4);
    const double t = std::floor(double(x) * scale) / scale;
    return uint32_t(std::max(0.0, std::ceil(t * max - 0.5)));
}

/* Of the measured thresholds @t (in 1/@one, ascending): how many are at or below x. */
template <size_t N>
uint32_t clear_steps(float x, const uint16_t (&t)[N], double one)
{
    if (!(x > 0)) {
        return 0;
    }
    const double key = std::floor(std::min(double(x), 1.0) * one);
    return uint32_t(std::upper_bound(t, t + N, key, [](double k, uint16_t v) { return k < v; }) - t);
}

} // namespace

float console_depth_border(uint32_t format, float border)
{
    switch (format) {
    case 0x3a: return float(clear_unorm(border, 16)) / 65535.0f;                         /* Z16 */
    case 0x0e: case 0x29: case 0x2a: case 0x2b: return float(double(clear_unorm(border, 24)) / 16777215.0);
    default: return border;
    }
}

/*
 * console_border (texture.h): the sampler's colour at the precision of the texture's format, by its widest
 * component: unorm and snorm of 8 bits or fewer at 8 bits (snorm8 then read as its 16-bit expansion, the
 * magnitude's bits repeated), of more at 16 (converted as clears are: clear_unorm); float of 16 bits or fewer as
 * fp16, truncated (R11G11B10F's keep their sign), 32-bit as it is; depth as console_depth_border. An sRGB texture
 * whose sampler converts takes red, green and blue from the sampler's 8-bit sRGB border (TSC 2 31:24, 3 19:12, 3
 * 27:20) through the console's table (kSrgbReadConsole), alpha as unorm8. Then the header's swizzle: its constants,
 * and each other component the converted colour's of the first component reading the same source (the colour is
 * laid out as the swizzled texel: of RGBA8 swizzled B, 1, 0, R, red and alpha stay where they are).
 * Integer textures (measured, int_border_probe): each word's low bits by the widest component (8 bits or fewer: 8,
 * 10 and 16: 16, else 32), sign-extended if signed; 0 for components the format lacks (alpha too); a swizzle's
 * ONE_INT integer 1, ONE_FLOAT float 1's bits. The colour then holds those bits (to be selected, not added).
 */
bool console_border(const Tic &tic, const uint32_t tsc[8], float color[4])
{
    uint32_t bits, components = 4;
    bool depth = false;
    switch (tic.format()) {
    case 0x07: case 0x08: bits = 8; break;
    case 0x18: bits = 8; components = 2; break;
    case 0x1d: bits = 8; components = 1; break;
    case 0x15: bits = 6; break;
    case 0x14: case 0x13: bits = 5; break;
    case 0x12: case 0x1e: bits = 4; break;
    case 0x09: bits = 10; break;
    case 0x03: bits = 16; break;
    case 0x0c: bits = 16; components = 2; break;
    case 0x1b: bits = 16; components = 1; break;
    case 0x21: bits = 11; break;
    case 0x01: bits = 32; break;
    case 0x02: bits = 32; components = 3; break;
    case 0x04: bits = 32; components = 2; break;
    case 0x0f: bits = 32; components = 1; break;
    case 0x3a: case 0x0e: case 0x29: case 0x2a: case 0x2b: case 0x2f: case 0x30: bits = 32; depth = true; break;
    default: return false;
    }
    const uint32_t type = tic.r_type();
    if (type == 3 || type == 4) { /* SINT, UINT */
        const uint32_t taken = bits <= 8 ? 8 : bits <= 16 ? 16 : 32;
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t source = tic.swizzle(c);
            uint32_t v = source == 6 ? 1u : source == 7 ? 0x3f800000u : 0u;
            if (source >= 2 && source <= 5 && source - 2 < components) {
                uint32_t first = 0;
                while (tic.swizzle(first) != source) {
                    first++;
                }
                v = taken == 32 ? tsc[4 + first] : tsc[4 + first] & ((1u << taken) - 1);
                if (type == 3 && taken < 32 && (v >> (taken - 1)) & 1) {
                    v |= ~0u << taken;
                }
            }
            std::memcpy(&color[c], &v, sizeof(v));
        }
        return true;
    }
    float border[4], converted[4];
    std::memcpy(border, &tsc[4], sizeof(border));
    const bool srgb = tic.srgb() && ((tsc[0] >> 13) & 1) && type == 2;
    const uint32_t srgb_border[3] = { tsc[2] >> 24, (tsc[3] >> 12) & 0xff, (tsc[3] >> 20) & 0xff };
    for (uint32_t c = 0; c < 4; c++) {
        const float x = border[c];
        if (depth) {
            converted[c] = console_depth_border(tic.format(), x);
            continue;
        }
        if (srgb && c < 3) {
            converted[c] = float(kSrgbReadConsole[srgb_border[c]]) / 16384.0f;
            continue;
        }
        switch (type) {
        case 7: /* FLOAT */
            converted[c] = bits <= 16 ? from_half(to_half(x)) : x;
            break;
        case 1: case 5: { /* SNORM, SNORM_FORCE_FP16 */
            const uint32_t m = clear_unorm(std::fabs(x), bits <= 8 ? 7 : 15);
            const float v = bits <= 8 ? float(m << 8 | m << 1 | m >> 6) / 32767.0f : float(m) / 32767.0f;
            converted[c] = m == 0 ? 0.0f : x < 0 ? -v : v;
            break;
        }
        case 2: case 6: /* UNORM, UNORM_FORCE_FP16 */
            converted[c] = bits <= 8 ? float(clear_unorm(x, 8)) / 255.0f : float(clear_unorm(x, 16)) / 65535.0f;
            break;
        default:
            return false;
        }
    }
    for (uint32_t c = 0; c < 4; c++) {
        const uint32_t source = tic.swizzle(c);
        if (source < 2 || source > 5) {
            color[c] = source == 0 ? 0.0f : 1.0f;
            continue;
        }
        uint32_t first = 0;
        while (tic.swizzle(first) != source) {
            first++;
        }
        color[c] = converted[first];
    }
    return true;
}

/*
 * A depth as the hardware stores it in 24 bits (clears and draws alike; measured, tools/gputest depth_probe):
 * x (2^24 - 1) rounded to the nearest, halves up, but below 1/16 x 2^24 (the - x dropped). NaN, negatives and
 * denormals 0, from 1 on the largest. In integers: x = m 2^(e - 23).
 */
uint32_t depth_unorm24(float x)
{
    if (!(x > 0)) {
        return 0;
    }
    if (x >= 1) {
        return 0xffffff;
    }
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    const int e = int(b >> 23) - 127;
    const uint64_t m = (b & 0x7fffff) | 0x800000;
    if (e == -127) {
        return 0;
    }
    if (e >= -4) {
        return uint32_t((m * 0xffffff + (uint64_t(1) << (22 - e))) >> (23 - e));
    }
    const int shift = -e - 1; /* x 2^24 = m / 2^shift */
    return shift >= 26 ? 0 : uint32_t((m + (uint64_t(1) << (shift - 1))) >> shift);
}

void clear_color_stored(uint32_t f, float c[4])
{
    /* Float formats: truncated (to_small_float), not rounded as the renderer's clear would. */
    switch (f) {
    case 0xca: case 0xce: case 0xde: case 0xf2:                  /* R16G16B16A16, R16G16B16X16, R16G16, R16_FLOAT */
        for (uint32_t i = 0; i < 4; i++) {
            c[i] = from_half(to_half(c[i]));
        }
        return;
    case 0xe0:                                                   /* B10G11R11_FLOAT */
        for (uint32_t i = 0; i < 3; i++) {
            c[i] = from_small_float(to_small_float(c[i], i < 2 ? 6 : 5, false), i < 2 ? 6 : 5);
        }
        return;
    default: break;
    }
    const UnormKind kind = unorm_kind(f);
    if (kind == kUnormNone) {
        return;
    }
    for (uint32_t i = 0; i < 4; i++) {
        const float x = c[i];
        switch (kind) {
        case kUnorm8: c[i] = float(clear_unorm(x, 8)) / 255.0f; break;
        case kUnorm16: c[i] = float(clear_unorm(x, 16)) / 65535.0f; break;
        case kUnormSrgb:
            c[i] = i < 3 ? srgb_to_linear(float(clear_steps(x, kSrgbThresholds, 65536.0)) / 255.0f)
                         : float(clear_steps(x, kSrgbAlphaThresholds, 65536.0)) / 255.0f;
            break;
        case kUnormRgb10a2:
            c[i] = i < 3 ? float(clear_unorm(x, 10)) / 1023.0f : float(clear_steps(x, kAlpha2Thresholds,
                                                                                   16384.0)) / 3.0f;
            break;
        /* 5 and 6 bits: the high bits of the 8-bit value (measured of R5G6B5; A1R5G5B5's taken as the same). */
        case kUnormR5g6b5: {
            const uint32_t bits = i == 1 ? 6 : 5;
            c[i] = float(clear_unorm(x, 8) >> (8 - bits)) / float((1u << bits) - 1);
            break;
        }
        case kUnormA1r5g5b5:
            c[i] = i < 3 ? float(clear_unorm(x, 8) >> 3) / 31.0f : float(clear_unorm(x, 8) >> 7);
            break;
        /* snorm: the magnitude as unorm's of one bit less, then the sign (measured of draws, blend_probe; clears
           taken as the same, as all others measured are) */
        case kSnorm8: case kSnorm16: {
            const uint32_t bits = kind == kSnorm8 ? 7 : 15;
            c[i] = std::copysign(float(clear_unorm(std::fabs(x), bits)) / float((1u << bits) - 1), x);
            break;
        }
        default: break;
        }
    }
}

void clear_integer_stored(uint32_t f, uint32_t raw[4])
{
    uint32_t bits;
    bool is_signed = false;
    switch (f) {
    case 0xd8: case 0xec: case 0xf5: bits = 8; is_signed = true; break;     /* RGBA8, RG8, R8_SINT */
    case 0xd9: case 0xed: case 0xf6: bits = 8; break;                       /* ... UINT */
    case 0xc8: case 0xdc: case 0xf0: bits = 16; is_signed = true; break;    /* RGBA16, RG16, R16_SINT */
    case 0xc9: case 0xdd: case 0xf1: bits = 16; break;                      /* ... UINT */
    case 0xd2: bits = 10; break;                                            /* A2B10G10R10_UINT */
    default: return;
    }
    for (uint32_t i = 0; i < 4; i++) {
        if (is_signed) {
            const int32_t top = int32_t(1u << (bits - 1)) - 1;
            raw[i] = uint32_t(std::clamp(int32_t(raw[i]), -top - 1, top));
        } else {
            raw[i] = std::min(raw[i], (1u << (f == 0xd2 && i == 3 ? 2 : bits)) - 1);
        }
    }
}

void blend_input_stored(uint32_t f, float c[4])
{
    switch (blend_kind(f)) {
    case kBlendUnorm8: case kUnorm16: case kBlendHalf: case kSnorm8: case kSnorm16:
        clear_color_stored(f, c);
        break;
    case kBlendRgb10:
        for (uint32_t i = 0; i < 4; i++) {
            c[i] = float(clear_unorm(c[i], 10)) / 1023.0f;
        }
        break;
    default:
        break;
    }
}

/*
 * The weights are of 256: fx fy rounded, the others less it. Unorm components are widened to 16 bits (the bits repeated;
 * of 5 and 6 by way of 8), the sum rounded to 16. Float ones share the exponent of the largest that has a weight, with
 * 15 bits from there, the rest dropped; the sum is rounded to fp16, halves up. sRGB's (the console's decoding) likewise,
 * with 8 bits: 96% of the values measured are the console's, the rest one level above (four of them two). The others
 * match all measured, signed ones too (by magnitude). Infinities and NaN are summed as IEEE has them, over all texels
 * whose weight before rounding is not 0; a NaN is stored with all bits of its payload set. fp32 ones go as fp16's, with
 * 28 bits, rounded to fp32.
 */
bool filter_texels(uint32_t f, const uint8_t *const texels[4], uint32_t fx, uint32_t fy, float c[4])
{
    const uint32_t both = (fx * fy + 128) >> 8;
    const uint32_t w[4] = { 256 - fx - fy + both, fx - both, fy - both, both };
    float t[4][4];
    uint32_t raw[4];
    for (int i = 0; i < 4; i++) {
        if (!unpack_color(f, texels[i], t[i], raw)) {
            return false;
        }
    }
    const auto unorm = [&](int k, uint32_t bits) {
        const float top = float((1u << bits) - 1);
        uint32_t sum = 128;
        for (int i = 0; i < 4; i++) {
            uint32_t v = uint32_t(std::lround(t[i][k] * top));
            switch (bits) {
            case 1: v *= 0xffff; break;
            case 2: v *= 0x5555; break;
            case 5: v = (v << 3 | v >> 2) * 0x101; break;
            case 6: v = (v << 2 | v >> 4) * 0x101; break;
            case 8: v *= 0x101; break;
            case 10: v = v << 6 | v >> 4; break;
            default: break;
            }
            sum += w[i] * v;
        }
        /* (Down: up, some would reach the fp16 or 10-bit value above.) */
        const double q = (sum >> 8) / 65535.0;
        const float v = float(q);
        return v > q ? std::nextafter(v, 0.0f) : v;
    };
    const bool has[4] = { true, fx != 0, fy != 0, fx && fy };
    const auto summed = [&](int k) {
        double sum = -0.0;
        for (int i = 0; i < 4; i++) {
            sum += has[i] ? double(w[i]) * t[i][k] : -0.0;
        }
        static const uint32_t kNan = 0x7fffffff; /* (the console's) */
        float nan;
        std::memcpy(&nan, &kNan, sizeof nan);
        return std::isnan(sum) ? double(nan) : sum / 256;
    };
    const auto aligned = [&](int k, int bits, int stored = 11, int least = -24) {
        float most = 0;
        for (int i = 0; i < 4; i++) {
            most = w[i] ? std::max(most, std::fabs(t[i][k])) : most;
        }
        const double plain = summed(k);
        if (most == 0 || !std::isfinite(plain)) {
            return float(plain);
        }
        const auto step = [](double x, int n) { return std::ldexp(1.0, std::ilogb(x) - n + 1); };
        const double g = step(most, bits);
        double sum = 0;
        for (int i = 0; i < 4; i++) {
            sum += w[i] ? w[i] * std::trunc(t[i][k] / g) * g : 0;
        }
        sum /= 256;
        if (sum == 0) {
            return 0.0f;
        }
        const double h = std::max(step(sum, stored), std::ldexp(1.0, least));
        return float(std::copysign(std::floor(std::fabs(sum) / h + 0.5) * h, sum));
    };
    const UnormKind kind = unorm_kind(f);
    for (int k = 0; k < 4; k++) {
        switch (kind) {
        case kUnorm8: c[k] = unorm(k, 8); break;
        case kUnorm16: c[k] = unorm(k, 16); break;
        case kUnormRgb10a2: c[k] = unorm(k, k < 3 ? 10 : 2); break;
        case kUnormR5g6b5: c[k] = unorm(k, k == 1 ? 6 : 5); break;
        case kUnormA1r5g5b5: c[k] = unorm(k, k < 3 ? 5 : 1); break;
        case kUnormSrgb:
            if (k == 3) {
                c[k] = unorm(k, 8);
                break;
            }
            for (int i = 0; i < 4; i++) {
                t[i][k] = float(kSrgbReadConsole[std::lround(linear_to_srgb(t[i][k]) * 255.0f)]) / 16384.0f;
            }
            c[k] = aligned(k, 8);
            break;
        default:
            if (f == 0xca || f == 0xce || f == 0xde || f == 0xf2 || f == 0xe0) {
                c[k] = aligned(k, 15);
                break;
            }
            c[k] = f == 0xe5 || f == 0xcb || f == 0xc0 || f == 0xc3 ? aligned(k, 28, 24, -149) : float(summed(k));
            break;
        }
    }
    return true;
}

bool unpack_color(uint32_t f, const uint8_t *p, float c[4], uint32_t raw[4], bool *integer)
{
    for (int i = 0; i < 4; i++) {
        c[i] = i == 3 ? 1.0f : 0.0f;
        raw[i] = i == 3 ? 1 : 0;
    }
    bool is_int = false;
    static const uint32_t rgba[4] = { 0, 1, 2, 3 };
    static const uint32_t bgra[4] = { 2, 1, 0, 3 };
    enum Kind { F32, I32, U32, UN16, SN16, I16, U16, F16, UN8, SRGB8, SN8, I8, U8 };
    auto get = [&](const uint32_t order[4], uint32_t n, Kind k) {
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t o = order[i];
            switch (k) {
            case F32: std::memcpy(&c[o], p + 4 * i, 4); break;
            case I32: case U32: std::memcpy(&raw[o], p + 4 * i, 4); break;
            case UN16: case SN16: case I16: case U16: case F16: {
                uint16_t v;
                std::memcpy(&v, p + 2 * i, 2);
                if (k == UN16) c[o] = v / 65535.0f;
                else if (k == SN16) c[o] = std::max(int16_t(v) / 32767.0f, -1.0f);
                else if (k == F16) c[o] = from_half(v);
                else raw[o] = k == I16 ? uint32_t(int32_t(int16_t(v))) : v;
                break;
            }
            default: {
                const uint8_t v = p[i];
                if (k == UN8) c[o] = v / 255.0f;
                else if (k == SRGB8) c[o] = o == 3 ? v / 255.0f : srgb_to_linear(v / 255.0f);
                else if (k == SN8) c[o] = std::max(int8_t(v) / 127.0f, -1.0f);
                else raw[o] = k == I8 ? uint32_t(int32_t(int8_t(v))) : v;
                break;
            }
            }
        }
        if (k == I32 || k == U32 || k == I16 || k == U16 || k == I8 || k == U8) {
            is_int = true;
            for (uint32_t i = 0; i < 4; i++) {
                c[i] = k == I32 || k == I16 || k == I8 ? float(int32_t(raw[i])) : float(raw[i]);
            }
        }
    };
    uint32_t w = 0;
    std::memcpy(&w, p, std::min(rt_format_bytes(f), 4u));
    switch (f) {
    case 0xc0: case 0xc3: get(rgba, 4, F32); break;
    case 0xc1: case 0xc4: get(rgba, 4, I32); break;
    case 0xc2: case 0xc5: get(rgba, 4, U32); break;
    case 0xc6: get(rgba, 4, UN16); break;
    case 0xc7: get(rgba, 4, SN16); break;
    case 0xc8: get(rgba, 4, I16); break;
    case 0xc9: get(rgba, 4, U16); break;
    case 0xca: case 0xce: get(rgba, 4, F16); break;
    case 0xcb: get(rgba, 2, F32); break;
    case 0xcc: get(rgba, 2, I32); break;
    case 0xcd: get(rgba, 2, U32); break;
    case 0xcf: case 0xe6: get(bgra, 4, UN8); break;
    case 0xfd: case 0xfe: get(bgra, 3, UN8); c[3] = f == 0xfe ? 1.0f : 0.0f; break;
    case 0xd0: case 0xe7: get(bgra, 4, SRGB8); break;
    case 0xd5: case 0xf9: get(rgba, 4, UN8); break;
    case 0xd6: case 0xfa: get(rgba, 4, SRGB8); break;
    case 0xd7: get(rgba, 4, SN8); break;
    case 0xd8: get(rgba, 4, I8); break;
    case 0xd9: get(rgba, 4, U8); break;
    case 0xda: get(rgba, 2, UN16); break;
    case 0xdb: get(rgba, 2, SN16); break;
    case 0xdc: get(rgba, 2, I16); break;
    case 0xdd: get(rgba, 2, U16); break;
    case 0xde: get(rgba, 2, F16); break;
    case 0xe3: get(rgba, 1, I32); break;
    case 0xe4: get(rgba, 1, U32); break;
    case 0xe5: get(rgba, 1, F32); break;
    case 0xea: get(rgba, 2, UN8); break;
    case 0xeb: get(rgba, 2, SN8); break;
    case 0xec: get(rgba, 2, I8); break;
    case 0xed: get(rgba, 2, U8); break;
    case 0xee: get(rgba, 1, UN16); break;
    case 0xef: get(rgba, 1, SN16); break;
    case 0xf0: get(rgba, 1, I16); break;
    case 0xf1: get(rgba, 1, U16); break;
    case 0xf2: get(rgba, 1, F16); break;
    case 0xf3: get(rgba, 1, UN8); break;
    case 0xf4: get(rgba, 1, SN8); break;
    case 0xf5: get(rgba, 1, I8); break;
    case 0xf6: get(rgba, 1, U8); break;
    case 0xd1:                                                   /* A2B10G10R10_UNORM */
        for (int i = 0; i < 3; i++) c[i] = ((w >> (10 * i)) & 0x3ff) / 1023.0f;
        c[3] = (w >> 30) / 3.0f;
        break;
    case 0xd2:                                                   /* A2B10G10R10_UINT */
        for (int i = 0; i < 3; i++) raw[i] = (w >> (10 * i)) & 0x3ff;
        raw[3] = w >> 30;
        for (int i = 0; i < 4; i++) c[i] = float(raw[i]);
        is_int = true;
        break;
    case 0xe0:                                                   /* B10G11R11_FLOAT */
        c[0] = from_small_float(w & 0x7ff, 6);
        c[1] = from_small_float((w >> 11) & 0x7ff, 6);
        c[2] = from_small_float(w >> 22, 5);
        break;
    case 0xe8:                                                   /* R5G6B5_UNORM */
        c[0] = ((w >> 11) & 31) / 31.0f;
        c[1] = ((w >> 5) & 63) / 63.0f;
        c[2] = (w & 31) / 31.0f;
        break;
    case 0xe9: case 0xf8: case 0xfb: case 0xfc:                  /* A1R5G5B5_UNORM, X1, Z1 (alpha 0), O1 (1) */
        c[0] = ((w >> 10) & 31) / 31.0f;
        c[1] = ((w >> 5) & 31) / 31.0f;
        c[2] = (w & 31) / 31.0f;
        c[3] = f == 0xf8 || f == 0xfc ? 1.0f : f == 0xfb ? 0.0f : float((w >> 15) & 1);
        break;
    default:
        return false;
    }
    if (integer) {
        *integer = is_int;
    }
    return true;
}

uint64_t Surface::size() const
{
    if (pitch_linear) {
        return uint64_t(pitch) * height;
    }
    const uint32_t gobs_x = this->gobs_x();
    const uint32_t blocks_y = div_ceil_shift(height, kGobHeightShift + block_height_log2);
    return (uint64_t(gobs_x) << (kGobShift + block_height_log2)) * blocks_y;
}

uint64_t Surface::offset_bytes(uint32_t xb, uint32_t y) const
{
    if (pitch_linear) {
        return uint64_t(y) * pitch + xb;
    }
    const uint32_t gobs_x = this->gobs_x();
    const uint32_t bh = block_height_log2, bd = block_depth_log2;
    const uint64_t block_row = uint64_t(gobs_x) << (kGobShift + bh + bd);
    const uint32_t block_y = y >> (kGobHeightShift + bh);
    const uint32_t gob_y = (y >> kGobHeightShift) & ((1u << bh) - 1);
    /* Blocks of 2^bd GOBs deep: a block's GOBs down, then its slices (as yuzu's 3D swizzle). */
    const uint64_t slab = (z >> bd) * (uint64_t(div_ceil_shift(height, kGobHeightShift + bh)) * block_row);

    return slab + block_y * block_row + (uint64_t(xb >> kGobWidthShift) << (kGobShift + bh + bd)) +
           (uint64_t(z & ((1u << bd) - 1)) << (kGobShift + bh)) + (uint64_t(gob_y) << kGobShift) +
           pdep(xb, kSwizzleXBits) + pdep(y, kSwizzleYBits);
}

bool Surface::covers_all_bytes() const
{
    const uint32_t row = width * bytes_per_pixel;
    /* A 3D surface's slice, of blocks deeper than a GOB, shares its blocks with the other slices. */
    return pitch_linear ? pitch == row
                        : row % 64 == 0 && gobs_x() == row / 64 && height % (8u << block_height_log2) == 0 &&
                              block_depth_log2 == 0;
}

bool Surface::slices_apart(const Surface &other) const
{
    if (pitch_linear || other.pitch_linear || !block_depth_log2 || block_depth_log2 != other.block_depth_log2 ||
        block_height_log2 != other.block_height_log2) {
        return false;
    }
    /* Where each slice's run is in a block (blocks start at each surface's address), apart by a run at least. */
    const uint64_t run = uint64_t(1) << (kGobShift + block_height_log2);
    const uint64_t block = run << block_depth_log2;
    const auto at = [&](const Surface &s) {
        return (s.address + (s.z & ((1u << block_depth_log2) - 1)) * run) % block;
    };
    const uint64_t a = at(*this), b = at(other);
    return (a - b + block) % block >= run && (b - a + block) % block >= run;
}

std::optional<Surface> Surface::part(const Rect &r) const
{
    if (r.empty() || r.x1 > width || r.y1 > height || ms_x || ms_y) {
        return std::nullopt;
    }
    Surface s = *this;
    s.width = r.x1 - r.x0;
    s.height = r.y1 - r.y0;
    if (!pitch_linear) {
        const uint32_t rows = 1u << (kGobHeightShift + block_height_log2);
        if (block_depth_log2 || r.x0 != 0 || r.x1 != width || r.y0 % rows || (r.y1 % rows && r.y1 != height)) {
            return std::nullopt;
        }
        s.z = 0; /* (its slice is in the offset) */
    }
    s.address += offset(r.x0, r.y0);
    return s;
}

void Surface::row_span(uint32_t xb_end, uint32_t y0, uint32_t y1, uint64_t &begin,
                       uint64_t &end) const
{
    if (y0 >= y1) {
        begin = end = 0;
        return;
    }
    if (pitch_linear) {
        begin = uint64_t(y0) * pitch;
        end = uint64_t(y1 - 1) * pitch + xb_end;
        return;
    }
    const uint32_t gobs_x = this->gobs_x();
    const uint64_t block_row = uint64_t(gobs_x) << (kGobShift + block_height_log2 + block_depth_log2);
    const uint32_t shift = kGobHeightShift + block_height_log2;
    const uint64_t slab = (z >> block_depth_log2) * (uint64_t(div_ceil_shift(height, shift)) * block_row);
    begin = slab + (y0 >> shift) * block_row;
    /*
     * To the end of this slice's GOBs in the last block (offset_bytes' last byte), not of the block: past them
     * are only the other slices' (blocks deeper than a GOB), and after the last slice's, the next surface. A slice
     * drawn as its own target at its GOBs' address (base + its run) would else reach into the surface after it.
     * Without block depth, a whole row of blocks, as before.
     */
    const uint32_t bd = block_depth_log2;
    end = slab + ((y1 - 1) >> shift) * block_row + (uint64_t(gobs_x - 1) << (kGobShift + block_height_log2 + bd)) +
          (uint64_t((z & ((1u << bd) - 1)) + 1) << (kGobShift + block_height_log2));
}

bool SurfaceWindow::load(GpuMemory &memory, const Surface &surface, uint32_t xb_end,
                         uint32_t y0, uint32_t y1, bool read)
{
    uint64_t end;
    surface_ = surface;
    surface.row_span(xb_end, y0, y1, begin_, end);
    if (end - begin_ > kMaxSurfaceSize) {
        return false;
    }
    if (read) {
        /* Every byte is read: not zeroed first (resize zeroes only what it adds). */
        buf_.resize(end - begin_);
        return memory.read(surface.address + begin_, buf_.data(), buf_.size());
    }
    buf_.assign(end - begin_, 0);
    return true;
}

bool SurfaceWindow::place(const Surface &surface, uint32_t xb_end, uint32_t y0, uint32_t y1)
{
    uint64_t end;
    surface_ = surface;
    surface.row_span(xb_end, y0, y1, begin_, end);
    if (end - begin_ > kMaxSurfaceSize) {
        return false;
    }
    buf_.resize(end - begin_);
    return true;
}

bool SurfaceWindow::store(GpuMemory &memory) const
{
    return store(memory, buf_.data());
}

bool SurfaceWindow::store(GpuMemory &memory, const uint8_t *data) const
{
    const Surface &s = surface_;
    if (s.covers_all_bytes()) {
        return memory.write(s.address + begin_, data, buf_.size());
    }
    return store_rect(memory, data, 0, s.width * s.bytes_per_pixel, 0, s.height);
}

template <typename Add>
void Surface::rect_runs(uint32_t xb0, uint32_t xb1, uint32_t y0, uint32_t y1, const Add &add) const
{
    if (xb0 >= xb1 || y0 >= y1) {
        return;
    }
    uint64_t at = 0, len = 0;
    const auto put = [&](uint64_t offset, uint64_t n) {
        if (len && offset == at + len) {
            len += n;
            return true;
        }
        if (len && !add(at, len)) {
            return false;
        }
        at = offset;
        len = n;
        return true;
    };
    if (pitch_linear) {
        for (uint32_t y = y0; y < y1; y++) {
            if (!put(offset_bytes(xb0, y), xb1 - xb0)) {
                return;
            }
        }
        add(at, len);
        return;
    }
    /* GOB by GOB as they are in memory: down each block, then across. */
    const uint32_t bh = block_height_log2, gob_y1 = ((y1 - 1) >> kGobHeightShift) + 1;
    const uint32_t gob_x0 = xb0 >> kGobWidthShift, gob_x1 = ((xb1 - 1) >> kGobWidthShift) + 1;
    for (uint32_t gob_y0 = y0 >> kGobHeightShift; gob_y0 < gob_y1;) {
        const uint32_t block_y1 = std::min(((gob_y0 >> bh) + 1) << bh, gob_y1);
        for (uint32_t gx = gob_x0; gx < gob_x1; gx++) {
            for (uint32_t gy = gob_y0; gy < block_y1; gy++) {
                const uint32_t x = gx << kGobWidthShift, y = gy << kGobHeightShift;
                const uint64_t gob = offset_bytes(x, y);
                const uint32_t left = std::max(xb0, x) - x, right = std::min(xb1 - x, 64u);
                const uint32_t top = std::max(y0, y) - y, bottom = std::min(y1 - y, 8u);
                if (left == 0 && right == 64 && top == 0 && bottom == 8) {
                    if (!put(gob, 1u << kGobShift)) {
                        return;
                    }
                    continue;
                }
                /* Its sectors of 16 bytes (x5 y2 y1 x4 y0 of offset_bytes' swizzle). */
                for (uint32_t k = 0; k < 32; k++) {
                    const uint32_t sx = (k & 16) << 1 | (k & 2) << 3, sy = (k & 12) >> 1 | (k & 1);
                    const uint32_t from = std::max(sx, left), to = std::min(sx + 16, right);
                    if (sy >= top && sy < bottom && from < to && !put(gob + 16 * k + (from - sx), to - from)) {
                        return;
                    }
                }
            }
        }
        gob_y0 = block_y1;
    }
    add(at, len);
}

bool Surface::pixel_runs(size_t most, std::vector<std::pair<uint64_t, uint64_t>> &runs) const
{
    runs.clear();
    bool all = true;
    rect_runs(0, width * bytes_per_pixel, 0, height, [&](uint64_t at, uint64_t len) {
        all = runs.size() < most;
        if (all) {
            runs.push_back({ at, at + len });
        }
        return all;
    });
    return all;
}

bool SurfaceWindow::store_rect(GpuMemory &memory, uint32_t xb0, uint32_t xb1, uint32_t y0, uint32_t y1) const
{
    return store_rect(memory, buf_.data(), xb0, xb1, y0, y1);
}

bool SurfaceWindow::store_rect(GpuMemory &memory, const uint8_t *data, uint32_t xb0, uint32_t xb1, uint32_t y0,
                               uint32_t y1) const
{
    bool ok = true;
    surface_.rect_runs(xb0, xb1, y0, y1, [&](uint64_t at, uint64_t len) {
        /* (What of it is in the window.) */
        const uint64_t from = std::max(at, begin_), to = std::min(at + len, begin_ + buf_.size());
        if (from < to) {
            ok = memory.write(surface_.address + from, data + (from - begin_), to - from) && ok;
        }
        return true;
    });
    return ok;
}

void window_to_linear(SurfaceWindow &window, std::vector<uint8_t> &out)
{
    const Surface &s = window.surface();
    const uint32_t row = s.width * s.bytes_per_pixel;
    out.resize(size_t(row) * s.height);
    for (uint32_t y = 0; y < s.height; y++) {
        uint8_t *line = out.data() + size_t(y) * row;
        for (uint32_t xb = 0; xb < row;) {
            const uint32_t n = std::min(s.run_bytes(xb), row - xb);
            if (const uint8_t *p = window.at(xb, y)) {
                std::memcpy(line + xb, p, n);
            }
            xb += n;
        }
    }
}

bool fill_surface(GpuMemory &memory, const Surface &s, const Rect &rect, const uint8_t *pixel,
                  const uint8_t *byte_mask)
{
    const uint32_t bpp = s.bytes_per_pixel;
    if (bpp == 0 || uint64_t(s.width) * bpp > UINT32_MAX) {
        return false;
    }
    Rect r = { rect.x0, rect.y0, std::min(rect.x1, s.width), std::min(rect.y1, s.height) };
    if (r.empty()) {
        return true;
    }

    const bool all_bytes = std::all_of(byte_mask, byte_mask + bpp, [](uint8_t b) { return b == 0xff; });
    SurfaceWindow window;
    if (!window.place(s, r.x1 * bpp, r.y0, r.y1)) {
        return false;
    }
    std::vector<uint8_t> &buf = window.raw();
    if (all_bytes && (!s.pitch_linear || s.pitch % bpp == 0)) {
        /* Every pixel gets the same value, so the layout does not matter. */
        for (uint64_t i = 0; i < buf.size(); i += bpp) {
            std::memcpy(&buf[i], pixel, std::min<uint64_t>(bpp, buf.size() - i));
        }
        return window.store_rect(memory, r.x0 * bpp, r.x1 * bpp, r.y0, r.y1);
    }
    /* (The bits kept: memory's of now, not of the work's submit.) */
    if (!memory.read_live(window.address(), buf.data(), buf.size())) {
        return false;
    }
    for (uint32_t y = r.y0; y < r.y1; y++) {
        for (uint32_t x = r.x0; x < r.x1; x++) {
            uint8_t *dst = window.at(x * bpp, y);
            for (uint32_t b = 0; dst && b < bpp; b++) {
                dst[b] = (dst[b] & ~byte_mask[b]) | (pixel[b] & byte_mask[b]);
            }
        }
    }
    return window.store_rect(memory, r.x0 * bpp, r.x1 * bpp, r.y0, r.y1);
}

uint64_t hash_bytes(const void *data, size_t len, uint64_t hash)
{
    const uint8_t *p = static_cast<const uint8_t *>(data);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        hash = (hash ^ w) * 0xff51afd7ed558ccdull;
        hash ^= hash >> 32;
    }
    for (; i < len; i++) {
        hash = (hash ^ p[i]) * 0x100000001b3ull;
    }
    return hash;
}

uint32_t rt_format_bytes(uint32_t f)
{
    switch (f) {
    case 0xc0: case 0xc1: case 0xc2: case 0xc3: case 0xc4: case 0xc5:
        return 16;
    case 0xc6: case 0xc7: case 0xc8: case 0xc9: case 0xca: case 0xcb: case 0xcc: case 0xcd:
    case 0xce:
        return 8;
    case 0xcf: case 0xd0: case 0xd1: case 0xd2: case 0xd5: case 0xd6: case 0xd7: case 0xd8:
    case 0xd9: case 0xda: case 0xdb: case 0xdc: case 0xdd: case 0xde: case 0xdf: case 0xe0:
    case 0xe3: case 0xe4: case 0xe5: case 0xe6: case 0xe7: case 0xf9: case 0xfa: case 0xfd:
    case 0xfe: case 0xff:
        return 4;
    case 0xe8: case 0xe9: case 0xea: case 0xeb: case 0xec: case 0xed: case 0xee: case 0xef:
    case 0xf0: case 0xf1: case 0xf2: case 0xf8: case 0xfb: case 0xfc:
        return 2;
    case 0xf3: case 0xf4: case 0xf5: case 0xf6:
        return 1;
    default:
        return 0;
    }
}

std::optional<PackedColor> pack_color(uint32_t f, const float c[4], const uint32_t raw[4])
{
    PackedColor p{};
    p.bytes_per_pixel = rt_format_bytes(f);
    if (p.bytes_per_pixel == 0) {
        return std::nullopt;
    }
    auto bytes = [&](const uint32_t order[4], uint32_t channels, auto convert, uint32_t size) {
        for (uint32_t i = 0; i < channels; i++) {
            put(p.pixel, i * size, convert(c[order[i]], raw[order[i]]));
            mask_bytes(p, order[i], i * size, size);
        }
    };
    static const uint32_t rgba[4] = { 0, 1, 2, 3 };
    static const uint32_t bgra[4] = { 2, 1, 0, 3 };
    auto u8n = [](float v, uint32_t) { return unorm8(v); };
    auto u8s = [](float v, uint32_t) { return unorm8(linear_to_srgb(v)); };
    auto u8i = [](float, uint32_t r) { return uint8_t(r); };
    auto s8n = [](float v, uint32_t) { return snorm8(v); };
    auto u16n = [](float v, uint32_t) { return unorm16(v); };
    auto s16n = [](float v, uint32_t) { return snorm16(v); };
    auto f16 = [](float v, uint32_t) { return to_half(v); };
    auto u16i = [](float, uint32_t r) { return uint16_t(r); };
    auto f32 = [](float v, uint32_t) { return v; };
    auto u32i = [](float, uint32_t r) { return r; };

    switch (f) {
    case 0xc0: case 0xc3: bytes(rgba, 4, f32, 4); break;        /* R32G32B32A32_FLOAT */
    case 0xc1: case 0xc2: case 0xc4: case 0xc5:
        bytes(rgba, 4, u32i, 4); break;                          /* R32G32B32A32_[SU]INT */
    case 0xc6: bytes(rgba, 4, u16n, 2); break;                   /* R16G16B16A16_UNORM */
    case 0xc7: bytes(rgba, 4, s16n, 2); break;                   /* R16G16B16X16_SNORM */
    case 0xc8: case 0xc9: bytes(rgba, 4, u16i, 2); break;        /* R16G16B16A16_[SU]INT */
    case 0xca: case 0xce: bytes(rgba, 4, f16, 2); break;         /* R16G16B16A16_FLOAT */
    case 0xcb: bytes(rgba, 2, f32, 4); break;                    /* R32G32_FLOAT */
    case 0xcc: case 0xcd: bytes(rgba, 2, u32i, 4); break;        /* R32G32_[SU]INT */
    case 0xcf: case 0xe6: bytes(bgra, 4, u8n, 1); break;         /* A8R8G8B8_UNORM */
    case 0xfd: case 0xfe:                                        /* Z8R8G8B8 (alpha 0), O8R8G8B8 (1) */
        bytes(bgra, 3, u8n, 1);
        put(p.pixel, 3, uint8_t(f == 0xfe ? 0xff : 0));
        mask_bytes(p, 3, 3, 1);
        break;
    case 0xd0: case 0xe7:                                        /* A8R8G8B8_SRGB */
        bytes(bgra, 3, u8s, 1);
        put(p.pixel, 3, unorm8(c[3]));
        mask_bytes(p, 3, 3, 1);
        break;
    case 0xd5: case 0xf9: bytes(rgba, 4, u8n, 1); break;         /* A8B8G8R8_UNORM */
    case 0xd6: case 0xfa:                                        /* A8B8G8R8_SRGB */
        bytes(rgba, 3, u8s, 1);
        put(p.pixel, 3, unorm8(c[3]));
        mask_bytes(p, 3, 3, 1);
        break;
    case 0xd7: bytes(rgba, 4, s8n, 1); break;                    /* A8B8G8R8_SNORM */
    case 0xd8: case 0xd9: bytes(rgba, 4, u8i, 1); break;         /* A8B8G8R8_[SU]INT */
    case 0xda: bytes(rgba, 2, u16n, 2); break;                   /* R16G16_UNORM */
    case 0xdb: bytes(rgba, 2, s16n, 2); break;                   /* R16G16_SNORM */
    case 0xdc: case 0xdd: bytes(rgba, 2, u16i, 2); break;        /* R16G16_[SU]INT */
    case 0xde: bytes(rgba, 2, f16, 2); break;                    /* R16G16_FLOAT */
    case 0xe3: case 0xe4: bytes(rgba, 1, u32i, 4); break;        /* R32_[SU]INT */
    case 0xe5: bytes(rgba, 1, f32, 4); break;                    /* R32_FLOAT */
    case 0xea: bytes(rgba, 2, u8n, 1); break;                    /* R8G8_UNORM */
    case 0xeb: bytes(rgba, 2, s8n, 1); break;                    /* R8G8_SNORM */
    case 0xec: case 0xed: bytes(rgba, 2, u8i, 1); break;         /* R8G8_[SU]INT */
    case 0xee: bytes(rgba, 1, u16n, 2); break;                   /* R16_UNORM */
    case 0xef: bytes(rgba, 1, s16n, 2); break;                   /* R16_SNORM */
    case 0xf0: case 0xf1: bytes(rgba, 1, u16i, 2); break;        /* R16_[SU]INT */
    case 0xf2: bytes(rgba, 1, f16, 2); break;                    /* R16_FLOAT */
    case 0xf3: bytes(rgba, 1, u8n, 1); break;                    /* R8_UNORM */
    case 0xf4: bytes(rgba, 1, s8n, 1); break;                    /* R8_SNORM */
    case 0xf5: case 0xf6: bytes(rgba, 1, u8i, 1); break;         /* R8_[SU]INT */
    case 0xd1: {                                                 /* A2B10G10R10_UNORM */
        auto u10 = [](float v) { return uint32_t(std::lround(std::clamp(v, 0.0f, 1.0f) * 1023.0f)); };
        const uint32_t a = uint32_t(std::lround(std::clamp(c[3], 0.0f, 1.0f) * 3.0f));
        put(p.pixel, 0, u10(c[0]) | (u10(c[1]) << 10) | (u10(c[2]) << 20) | (a << 30));
        for (auto &m : p.channel_mask) {
            std::fill_n(m.begin(), 4, 0xff);
        }
        break;
    }
    case 0xe0:                                                   /* B10G11R11_FLOAT */
        put(p.pixel, 0, to_small_float(c[0], 6, false) | to_small_float(c[1], 6, false) << 11 |
                            to_small_float(c[2], 5, false) << 22);
        for (uint32_t i = 0; i < 3; i++) {
            mask_bytes(p, i, 0, 4);
        }
        break;
    case 0xe8: {                                                 /* R5G6B5_UNORM */
        auto un = [](float v, float max) { return uint32_t(std::lround(std::clamp(v, 0.0f, 1.0f) * max)); };
        put(p.pixel, 0, uint16_t((un(c[0], 31) << 11) | (un(c[1], 63) << 5) | un(c[2], 31)));
        for (auto &m : p.channel_mask) {
            std::fill_n(m.begin(), 2, 0xff);
        }
        break;
    }
    case 0xe9: case 0xf8: case 0xfb: case 0xfc: {                /* A1R5G5B5_UNORM, X1, Z1 (alpha 0), O1 (1) */
        auto un = [](float v, float max) { return uint32_t(std::lround(std::clamp(v, 0.0f, 1.0f) * max)); };
        const uint32_t a = f == 0xf8 || f == 0xfc ? 1 : f == 0xfb ? 0 : un(c[3], 1);
        put(p.pixel, 0, uint16_t((a << 15) | (un(c[0], 31) << 10) | (un(c[1], 31) << 5) | un(c[2], 31)));
        for (auto &m : p.channel_mask) {
            std::fill_n(m.begin(), 2, 0xff);
        }
        break;
    }
    default:
        return std::nullopt;
    }
    return p;
}

float clear_depth_stored(uint32_t zeta_format, float depth)
{
    switch (zeta_format) {
    case 0x13: return float(clear_unorm(depth, 16)) / 65535.0f;
    case 0x14: case 0x15: case 0x16: case 0x18: case 0x1d: return float(depth_unorm24(depth)) / 16777215.0f;
    default: return depth;
    }
}

std::optional<PackedDepth> pack_depth(uint32_t f, float depth, uint8_t stencil)
{
    PackedDepth p{};
    const uint32_t d24 = depth_unorm24(depth);
    auto put32 = [&](uint32_t offset, uint32_t value) {
        std::memcpy(p.pixel.data() + offset, &value, sizeof(value));
    };

    switch (f) {
    case 0x0a: /* Z32_FLOAT */
        p.bytes_per_pixel = 4;
        std::memcpy(p.pixel.data(), &depth, sizeof(depth));
        std::fill_n(p.depth_mask.begin(), 4, 0xff);
        break;
    case 0x13: { /* Z16_UNORM */
        p.bytes_per_pixel = 2;
        const uint16_t d16 = uint16_t(clear_unorm(depth, 16)); /* as a colour's (measured) */
        std::memcpy(p.pixel.data(), &d16, sizeof(d16));
        std::fill_n(p.depth_mask.begin(), 2, 0xff);
        break;
    }
    case 0x14: /* Z24_UNORM_S8_UINT: stencil in bits 0-7, depth in 8-31 */
        p.bytes_per_pixel = 4;
        put32(0, (d24 << 8) | stencil);
        p.stencil_mask[0] = 0xff;
        std::fill_n(p.depth_mask.begin() + 1, 3, 0xff);
        break;
    case 0x15: /* X8Z24_UNORM */
    case 0x16: /* S8Z24_UNORM: depth in bits 0-23, stencil in 24-31 */
        p.bytes_per_pixel = 4;
        put32(0, d24 | (uint32_t(stencil) << 24));
        std::fill_n(p.depth_mask.begin(), 3, 0xff);
        if (f == 0x16) {
            p.stencil_mask[3] = 0xff;
        }
        break;
    case 0x17: /* S8_UINT */
        p.bytes_per_pixel = 1;
        p.pixel[0] = stencil;
        p.stencil_mask[0] = 0xff;
        break;
    case 0x19: /* Z32_FLOAT_X24S8_UINT */
        p.bytes_per_pixel = 8;
        std::memcpy(p.pixel.data(), &depth, sizeof(depth));
        p.pixel[4] = stencil;
        std::fill_n(p.depth_mask.begin(), 4, 0xff);
        p.stencil_mask[4] = 0xff;
        break;
    default:
        return std::nullopt;
    }
    return p;
}

} // namespace tegra_gpu
