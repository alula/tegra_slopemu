/*
 * Tegra X1 GM20B GPU core: Metal renderer. The GPU's formats and states as Metal's: render target, depth,
 * texture and vertex formats, texture swizzles, wrap modes, primitive types, compare, stencil and blend
 * functions.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../draw.h"
#include "../texture.h"

#include <cstdio>
#include <cstdlib>
#include <optional>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

struct MtlRtFormat {
    MTLPixelFormat pixel_format;
    bool is_integer;
};

inline std::optional<MtlRtFormat> render_target_format(uint32_t format)
{
    /* The X formats (alpha unused) as their A ones, as Ryujinx's ColorFormat table. */
    switch (format) {
    case 0xc0: case 0xc3: return MtlRtFormat{ MTLPixelFormatRGBA32Float, false };
    case 0xc1: case 0xc4: return MtlRtFormat{ MTLPixelFormatRGBA32Sint, true };
    case 0xc2: case 0xc5: return MtlRtFormat{ MTLPixelFormatRGBA32Uint, true };
    case 0xc6: return MtlRtFormat{ MTLPixelFormatRGBA16Unorm, false };
    case 0xc7: return MtlRtFormat{ MTLPixelFormatRGBA16Snorm, false };
    case 0xc8: return MtlRtFormat{ MTLPixelFormatRGBA16Sint, true };
    case 0xc9: return MtlRtFormat{ MTLPixelFormatRGBA16Uint, true };
    case 0xca: case 0xce: return MtlRtFormat{ MTLPixelFormatRGBA16Float, false };
    case 0xcb: return MtlRtFormat{ MTLPixelFormatRG32Float, false };
    case 0xcc: return MtlRtFormat{ MTLPixelFormatRG32Sint, true };
    case 0xcd: return MtlRtFormat{ MTLPixelFormatRG32Uint, true };
    case 0xcf: case 0xe6: return MtlRtFormat{ MTLPixelFormatBGRA8Unorm, false };
    case 0xd0: case 0xe7: return MtlRtFormat{ MTLPixelFormatBGRA8Unorm_sRGB, false };
    case 0xd1: return MtlRtFormat{ MTLPixelFormatRGB10A2Unorm, false };
    case 0xd2: return MtlRtFormat{ MTLPixelFormatRGB10A2Uint, true };
    case 0xd5: case 0xf9: return MtlRtFormat{ MTLPixelFormatRGBA8Unorm, false };
    case 0xd6: case 0xfa: return MtlRtFormat{ MTLPixelFormatRGBA8Unorm_sRGB, false };
    case 0xd7: return MtlRtFormat{ MTLPixelFormatRGBA8Snorm, false };
    case 0xd8: return MtlRtFormat{ MTLPixelFormatRGBA8Sint, true };
    case 0xd9: return MtlRtFormat{ MTLPixelFormatRGBA8Uint, true };
    case 0xda: return MtlRtFormat{ MTLPixelFormatRG16Unorm, false };
    case 0xdb: return MtlRtFormat{ MTLPixelFormatRG16Snorm, false };
    case 0xdc: return MtlRtFormat{ MTLPixelFormatRG16Sint, true };
    case 0xdd: return MtlRtFormat{ MTLPixelFormatRG16Uint, true };
    case 0xde: return MtlRtFormat{ MTLPixelFormatRG16Float, false };
    case 0xdf: return MtlRtFormat{ MTLPixelFormatBGR10A2Unorm, false };
    case 0xe0: return MtlRtFormat{ MTLPixelFormatRG11B10Float, false };
    case 0xe3: return MtlRtFormat{ MTLPixelFormatR32Sint, true };
    case 0xe4: return MtlRtFormat{ MTLPixelFormatR32Uint, true };
    case 0xe5: return MtlRtFormat{ MTLPixelFormatR32Float, false };
    case 0xe8: return MtlRtFormat{ MTLPixelFormatB5G6R5Unorm, false };
    case 0xe9: case 0xf8: case 0xfb: case 0xfc: return MtlRtFormat{ MTLPixelFormatBGR5A1Unorm, false };
    case 0xfd: case 0xfe: return MtlRtFormat{ MTLPixelFormatBGRA8Unorm, false }; /* Z8R8G8B8, O8R8G8B8 */
    case 0xea: return MtlRtFormat{ MTLPixelFormatRG8Unorm, false };
    case 0xeb: return MtlRtFormat{ MTLPixelFormatRG8Snorm, false };
    case 0xec: return MtlRtFormat{ MTLPixelFormatRG8Sint, true };
    case 0xed: return MtlRtFormat{ MTLPixelFormatRG8Uint, true };
    case 0xee: return MtlRtFormat{ MTLPixelFormatR16Unorm, false };
    case 0xef: return MtlRtFormat{ MTLPixelFormatR16Snorm, false };
    case 0xf0: return MtlRtFormat{ MTLPixelFormatR16Sint, true };
    case 0xf1: return MtlRtFormat{ MTLPixelFormatR16Uint, true };
    case 0xf2: return MtlRtFormat{ MTLPixelFormatR16Float, false };
    case 0xf3: return MtlRtFormat{ MTLPixelFormatR8Unorm, false };
    case 0xf4: return MtlRtFormat{ MTLPixelFormatR8Snorm, false };
    case 0xf5: return MtlRtFormat{ MTLPixelFormatR8Sint, true };
    case 0xf6: return MtlRtFormat{ MTLPixelFormatR8Uint, true };
    default: return std::nullopt;
    }
}

inline MTLPixelFormat texture_mtl_format(HostFormat f)
{
    using H = HostFormat;
    switch (f) {
    case H::RGBA8: return MTLPixelFormatRGBA8Unorm;
    case H::RGBA8_SRGB: return MTLPixelFormatRGBA8Unorm_sRGB;
    case H::RGBA8_SNORM: return MTLPixelFormatRGBA8Snorm;
    case H::RGBA8UI: return MTLPixelFormatRGBA8Uint;
    case H::B5G6R5: return MTLPixelFormatB5G6R5Unorm;
    case H::A1B5G5R5: return MTLPixelFormatBGR5A1Unorm;
    case H::A5B5G5R1: return MTLPixelFormatA1BGR5Unorm;
    case H::A4B4G4R4: return MTLPixelFormatABGR4Unorm;
    case H::RGB10A2: return MTLPixelFormatRGB10A2Unorm;
    case H::R8: return MTLPixelFormatR8Unorm;
    case H::R8_SNORM: return MTLPixelFormatR8Snorm;
    case H::R8UI: return MTLPixelFormatR8Uint;
    case H::RG8: return MTLPixelFormatRG8Unorm;
    case H::RG8_SNORM: return MTLPixelFormatRG8Snorm;
    case H::RGBA16F: return MTLPixelFormatRGBA16Float;
    case H::RGBA16: return MTLPixelFormatRGBA16Unorm;
    case H::R16F: return MTLPixelFormatR16Float;
    case H::R16: return MTLPixelFormatR16Unorm;
    case H::RG16F: return MTLPixelFormatRG16Float;
    case H::RG16: return MTLPixelFormatRG16Unorm;
    case H::RG16_SNORM: return MTLPixelFormatRG16Snorm;
    case H::RGBA16_SNORM: return MTLPixelFormatRGBA16Snorm;
    case H::R16_SNORM: return MTLPixelFormatR16Snorm;
    case H::R11G11B10F: return MTLPixelFormatRG11B10Float;
    case H::RGB9E5: return MTLPixelFormatRGB9E5Float;
    case H::RGBA32F: return MTLPixelFormatRGBA32Float;
    case H::RGBA32UI: return MTLPixelFormatRGBA32Uint;
    case H::R32F: return MTLPixelFormatR32Float;
    case H::RG32F: return MTLPixelFormatRG32Float;
    case H::RG32UI: return MTLPixelFormatRG32Uint;
    case H::D32F: return MTLPixelFormatDepth32Float;
    case H::D16: return MTLPixelFormatDepth16Unorm;
    case H::R32UI: return MTLPixelFormatR32Uint;
    case H::BC1: return MTLPixelFormatBC1_RGBA;
    case H::BC1_SRGB: return MTLPixelFormatBC1_RGBA_sRGB;
    case H::BC2: return MTLPixelFormatBC2_RGBA;
    case H::BC2_SRGB: return MTLPixelFormatBC2_RGBA_sRGB;
    case H::BC3: return MTLPixelFormatBC3_RGBA;
    case H::BC3_SRGB: return MTLPixelFormatBC3_RGBA_sRGB;
    case H::BC4: return MTLPixelFormatBC4_RUnorm;
    case H::BC4_SNORM: return MTLPixelFormatBC4_RSnorm;
    case H::BC5: return MTLPixelFormatBC5_RGUnorm;
    case H::BC5_SNORM: return MTLPixelFormatBC5_RGSnorm;
    case H::BC6H_UF16: return MTLPixelFormatBC6H_RGBUfloat;
    case H::BC7: return MTLPixelFormatBC7_RGBAUnorm;
    case H::BC7_SRGB: return MTLPixelFormatBC7_RGBAUnorm_sRGB;
    case H::RGBA8I: return MTLPixelFormatRGBA8Sint;
    case H::R8I: return MTLPixelFormatR8Sint;
    case H::RG8UI: return MTLPixelFormatRG8Uint;
    case H::RG8I: return MTLPixelFormatRG8Sint;
    case H::RGBA16UI: return MTLPixelFormatRGBA16Uint;
    case H::RGBA16I: return MTLPixelFormatRGBA16Sint;
    case H::R16UI: return MTLPixelFormatR16Uint;
    case H::R16I: return MTLPixelFormatR16Sint;
    case H::RG16UI: return MTLPixelFormatRG16Uint;
    case H::RG16I: return MTLPixelFormatRG16Sint;
    case H::RGBA32I: return MTLPixelFormatRGBA32Sint;
    case H::R32I: return MTLPixelFormatR32Sint;
    case H::RG32I: return MTLPixelFormatRG32Sint;
    case H::RGB10A2UI: return MTLPixelFormatRGB10A2Uint;
    case H::BC6H_SF16: return MTLPixelFormatBC6H_RGBFloat;
    case H::ETC2_RGB8: return MTLPixelFormatETC2_RGB8;
    case H::ETC2_RGB8_SRGB: return MTLPixelFormatETC2_RGB8_sRGB;
    case H::ETC2_RGB8A1: return MTLPixelFormatETC2_RGB8A1;
    case H::ETC2_RGB8A1_SRGB: return MTLPixelFormatETC2_RGB8A1_sRGB;
    case H::EAC_RGBA8: return MTLPixelFormatEAC_RGBA8;
    case H::EAC_RGBA8_SRGB: return MTLPixelFormatEAC_RGBA8_sRGB;
    case H::EAC_R11: return MTLPixelFormatEAC_R11Unorm;
    case H::EAC_R11_SNORM: return MTLPixelFormatEAC_R11Snorm;
    case H::EAC_RG11: return MTLPixelFormatEAC_RG11Unorm;
    case H::EAC_RG11_SNORM: return MTLPixelFormatEAC_RG11Snorm;
    case H::D24S8:
    case H::D32FS8: return MTLPixelFormatDepth32Float_Stencil8;
    case H::ASTC_4x4: return MTLPixelFormatASTC_4x4_LDR;
    case H::ASTC_4x4_SRGB: return MTLPixelFormatASTC_4x4_sRGB;
    case H::ASTC_5x4: return MTLPixelFormatASTC_5x4_LDR;
    case H::ASTC_5x4_SRGB: return MTLPixelFormatASTC_5x4_sRGB;
    case H::ASTC_5x5: return MTLPixelFormatASTC_5x5_LDR;
    case H::ASTC_5x5_SRGB: return MTLPixelFormatASTC_5x5_sRGB;
    case H::ASTC_6x5: return MTLPixelFormatASTC_6x5_LDR;
    case H::ASTC_6x5_SRGB: return MTLPixelFormatASTC_6x5_sRGB;
    case H::ASTC_6x6: return MTLPixelFormatASTC_6x6_LDR;
    case H::ASTC_6x6_SRGB: return MTLPixelFormatASTC_6x6_sRGB;
    case H::ASTC_8x5: return MTLPixelFormatASTC_8x5_LDR;
    case H::ASTC_8x5_SRGB: return MTLPixelFormatASTC_8x5_sRGB;
    case H::ASTC_8x6: return MTLPixelFormatASTC_8x6_LDR;
    case H::ASTC_8x6_SRGB: return MTLPixelFormatASTC_8x6_sRGB;
    case H::ASTC_8x8: return MTLPixelFormatASTC_8x8_LDR;
    case H::ASTC_8x8_SRGB: return MTLPixelFormatASTC_8x8_sRGB;
    case H::ASTC_10x5: return MTLPixelFormatASTC_10x5_LDR;
    case H::ASTC_10x5_SRGB: return MTLPixelFormatASTC_10x5_sRGB;
    case H::ASTC_10x6: return MTLPixelFormatASTC_10x6_LDR;
    case H::ASTC_10x6_SRGB: return MTLPixelFormatASTC_10x6_sRGB;
    case H::ASTC_10x8: return MTLPixelFormatASTC_10x8_LDR;
    case H::ASTC_10x8_SRGB: return MTLPixelFormatASTC_10x8_sRGB;
    case H::ASTC_10x10: return MTLPixelFormatASTC_10x10_LDR;
    case H::ASTC_10x10_SRGB: return MTLPixelFormatASTC_10x10_sRGB;
    case H::ASTC_12x10: return MTLPixelFormatASTC_12x10_LDR;
    case H::ASTC_12x10_SRGB: return MTLPixelFormatASTC_12x10_sRGB;
    case H::ASTC_12x12: return MTLPixelFormatASTC_12x12_LDR;
    case H::ASTC_12x12_SRGB: return MTLPixelFormatASTC_12x12_sRGB;
    }
    return MTLPixelFormatRGBA8Unorm;
}

/* @f without its sRGB curve: views of a texture with and without it need no usage of their own (PixelFormatView). */
inline MTLPixelFormat without_srgb(MTLPixelFormat f)
{
    return f == MTLPixelFormatRGBA8Unorm_sRGB   ? MTLPixelFormatRGBA8Unorm
           : f == MTLPixelFormatBGRA8Unorm_sRGB ? MTLPixelFormatBGRA8Unorm
                                                : f;
}

/* @f in its channels' other order, red and blue exchanged, if Metal has that; else @f. */
inline MTLPixelFormat exchanged(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatRGBA8Unorm: return MTLPixelFormatBGRA8Unorm;
    case MTLPixelFormatBGRA8Unorm: return MTLPixelFormatRGBA8Unorm;
    case MTLPixelFormatRGBA8Unorm_sRGB: return MTLPixelFormatBGRA8Unorm_sRGB;
    case MTLPixelFormatBGRA8Unorm_sRGB: return MTLPixelFormatRGBA8Unorm_sRGB;
    case MTLPixelFormatRGB10A2Unorm: return MTLPixelFormatBGR10A2Unorm;
    case MTLPixelFormatBGR10A2Unorm: return MTLPixelFormatRGB10A2Unorm;
    default: return f;
    }
}

/* Whether a view of a texture of format @own as @viewed needs PixelFormatView. */
inline bool apart(MTLPixelFormat own, MTLPixelFormat viewed)
{
    return without_srgb(own) != without_srgb(viewed);
}

/*
 * (GPU_BUILD_FLAGS=-DSWVM_CHECK_USAGE, for tests) Ends the program where @tex, viewed as @viewed or used as @use, was not
 * made for it: Metal says so only under MTL_DEBUG_LAYER, and need not show it.
 */
inline void check_usage(id<MTLTexture> tex, MTLPixelFormat viewed, MTLTextureUsage use = 0)
{
#ifdef SWVM_CHECK_USAGE
    if (tex && apart(tex.pixelFormat, viewed)) {
        use |= MTLTextureUsagePixelFormatView;
    }
    if (tex && (tex.usage & use) != use) {
        std::fprintf(stderr, "gpu: metal: a texture of format %lu and usage %#lx viewed as %lu, used as %#lx\n",
                     (unsigned long)tex.pixelFormat, (unsigned long)tex.usage, (unsigned long)viewed,
                     (unsigned long)use);
        std::abort();
    }
#endif
}

/*
 * How a texture of format @own is sampled as @viewed: where the order of red and blue is all that sets them apart, in
 * @own's order with the two exchanged in the view's swizzle, which needs no PixelFormatView.
 */
struct SampledAs {
    MTLPixelFormat format;
    bool exchange;

    SampledAs(MTLPixelFormat own, MTLPixelFormat viewed)
        : format(viewed), exchange(apart(own, viewed) && !apart(own, exchanged(viewed)))
    {
        format = exchange ? exchanged(viewed) : viewed;
    }
    MTLTextureSwizzle of(MTLTextureSwizzle s) const
    {
        return !exchange                      ? s
               : s == MTLTextureSwizzleRed    ? MTLTextureSwizzleBlue
               : s == MTLTextureSwizzleBlue   ? MTLTextureSwizzleRed
                                              : s;
    }
    MTLTextureSwizzleChannels of(MTLTextureSwizzleChannels c) const
    {
        return MTLTextureSwizzleChannelsMake(of(c.red), of(c.green), of(c.blue), of(c.alpha));
    }
};

inline MTLTextureSwizzle swizzle_source(uint32_t source)
{
    switch (source) {
    case 0: return MTLTextureSwizzleZero;
    case 2: return MTLTextureSwizzleRed;
    case 3: return MTLTextureSwizzleGreen;
    case 4: return MTLTextureSwizzleBlue;
    case 5: return MTLTextureSwizzleAlpha;
    default: return MTLTextureSwizzleOne;
    }
}

/*
 * The swizzle of a texture uploaded from memory: the header's, through the channel of the Metal format that holds
 * each component (view_source, texture.cc).
 */
inline MTLTextureSwizzleChannels texture_swizzle(const Tic &tic, HostFormat host)
{
    static constexpr MTLTextureSwizzle kOf[6] = { MTLTextureSwizzleRed,  MTLTextureSwizzleGreen,
                                                  MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha,
                                                  MTLTextureSwizzleZero, MTLTextureSwizzleOne };
    return MTLTextureSwizzleChannelsMake(kOf[view_source(tic, host, 0)], kOf[view_source(tic, host, 1)],
                                         kOf[view_source(tic, host, 2)], kOf[view_source(tic, host, 3)]);
}

/*
 * The swizzle of the stencil of @tic (samples_stencil), copied into red: in every component (NVN's), but for those the
 * header makes constant.
 */
inline MTLTextureSwizzleChannels stencil_swizzle(const Tic &tic)
{
    const auto of = [&](uint32_t c) {
        return tic.swizzle(c) == 0   ? MTLTextureSwizzleZero
               : tic.swizzle(c) >= 6 ? MTLTextureSwizzleOne
                                     : MTLTextureSwizzleRed;
    };
    return MTLTextureSwizzleChannelsMake(of(0), of(1), of(2), of(3));
}

/* The channels a colour target of @f stores (as a write mask). */
inline MTLColorWriteMask stored_channels(MTLPixelFormat f)
{
    const MTLColorWriteMask r = MTLColorWriteMaskRed, rg = r | MTLColorWriteMaskGreen;
    switch (f) {
    case MTLPixelFormatInvalid: return MTLColorWriteMaskNone;
    case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Snorm: case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint:
    case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
    case MTLPixelFormatR16Float: case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatR32Float:
        return r;
    case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Snorm: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
    case MTLPixelFormatRG16Unorm: case MTLPixelFormatRG16Snorm: case MTLPixelFormatRG16Uint:
    case MTLPixelFormatRG16Sint: case MTLPixelFormatRG16Float: case MTLPixelFormatRG32Uint:
    case MTLPixelFormatRG32Sint: case MTLPixelFormatRG32Float:
        return rg;
    case MTLPixelFormatB5G6R5Unorm: case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGB9E5Float:
        return rg | MTLColorWriteMaskBlue;
    default: return MTLColorWriteMaskAll;
    }
}

/* Whether a colour target of @f has integer components (Metal does not blend it). */
inline bool stores_integers(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
    case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
    case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRG32Uint:
    case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA8Sint:
    case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRGBA16Sint: case MTLPixelFormatRGBA32Uint:
    case MTLPixelFormatRGBA32Sint: case MTLPixelFormatRGB10A2Uint:
        return true;
    default: return false;
    }
}

/* Whether a colour target of @f has unorm components (sRGB too): what is stored times 0 is 0. */
inline bool stores_unorm(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatR8Unorm: case MTLPixelFormatRG8Unorm: case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatR16Unorm: case MTLPixelFormatRG16Unorm: case MTLPixelFormatRGBA16Unorm:
    case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatBGR10A2Unorm: case MTLPixelFormatB5G6R5Unorm:
    case MTLPixelFormatBGR5A1Unorm:
        return true;
    default: return false;
    }
}

/* Whether textures of @f have no alpha: sampled, 1 there (Metal's border texels' too). */
inline bool lacks_alpha(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Unorm_sRGB: case MTLPixelFormatR8Snorm: case MTLPixelFormatR8Uint:
    case MTLPixelFormatR8Sint: case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Uint:
    case MTLPixelFormatR16Sint: case MTLPixelFormatR16Float: case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint:
    case MTLPixelFormatR32Float: case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Unorm_sRGB:
    case MTLPixelFormatRG8Snorm: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRG16Unorm:
    case MTLPixelFormatRG16Snorm: case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint:
    case MTLPixelFormatRG16Float: case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint:
    case MTLPixelFormatRG32Float: case MTLPixelFormatB5G6R5Unorm: case MTLPixelFormatRG11B10Float:
    case MTLPixelFormatRGB9E5Float: case MTLPixelFormatBC4_RUnorm: case MTLPixelFormatBC4_RSnorm:
    case MTLPixelFormatBC5_RGUnorm: case MTLPixelFormatBC5_RGSnorm: case MTLPixelFormatBC6H_RGBFloat:
    case MTLPixelFormatBC6H_RGBUfloat: case MTLPixelFormatEAC_R11Unorm: case MTLPixelFormatEAC_R11Snorm:
    case MTLPixelFormatEAC_RG11Unorm: case MTLPixelFormatEAC_RG11Snorm: case MTLPixelFormatETC2_RGB8:
    case MTLPixelFormatETC2_RGB8_sRGB: case MTLPixelFormatDepth16Unorm: case MTLPixelFormatDepth32Float:
    case MTLPixelFormatDepth32Float_Stencil8: case MTLPixelFormatStencil8: case MTLPixelFormatX32_Stencil8:
        return true;
    default:
        return false;
    }
}

inline MTLSamplerAddressMode wrap_mode(uint32_t mode)
{
    switch (mode) {
    case 0: return MTLSamplerAddressModeRepeat;
    case 1: return MTLSamplerAddressModeMirrorRepeat;
    case 3: case 6: return MTLSamplerAddressModeClampToBorderColor;
    case 5: case 7: return MTLSamplerAddressModeMirrorClampToEdge;
    default: return MTLSamplerAddressModeClampToEdge;
    }
}

inline std::optional<MTLPrimitiveType> primitive_mode(Topology topology)
{
    switch (topology) {
    case Topology::Points: return MTLPrimitiveTypePoint;
    case Topology::Lines: return MTLPrimitiveTypeLine;
    case Topology::LineLoop:
    case Topology::LineStrip: return MTLPrimitiveTypeLineStrip;
    case Topology::Triangles:
    case Topology::TriangleFan:
    case Topology::Quads:
    case Topology::Polygon: return MTLPrimitiveTypeTriangle;
    case Topology::TriangleStrip:
    case Topology::QuadStrip: return MTLPrimitiveTypeTriangleStrip;
    /* Without a geometry program, only their primitives' own vertices drawn (assemble_primitives). */
    case Topology::LinesAdjacency:
    case Topology::LineStripAdjacency: return MTLPrimitiveTypeLine;
    case Topology::TrianglesAdjacency:
    case Topology::TriangleStripAdjacency: return MTLPrimitiveTypeTriangle;
    default: return std::nullopt;
    }
}

struct MtlDepthFormat {
    MTLPixelFormat pixel_format;
    bool has_depth;
    bool has_stencil;
};

inline std::optional<MtlDepthFormat> depth_target_format(uint32_t format)
{
    switch (format) {
    case 0x0a: return MtlDepthFormat{ MTLPixelFormatDepth32Float, true, false };
    case 0x13: return MtlDepthFormat{ MTLPixelFormatDepth16Unorm, true, false };
    case 0x14:
    case 0x15:
    case 0x16:
    case 0x19: return MtlDepthFormat{ MTLPixelFormatDepth32Float_Stencil8, true, true };
    case 0x17: return MtlDepthFormat{ MTLPixelFormatStencil8, false, true };
    default: return std::nullopt;
    }
}

inline MTLCompareFunction compare_func(uint32_t f)
{
    switch (f) {
    case 1: case 0x200: return MTLCompareFunctionNever;
    case 2: case 0x201: return MTLCompareFunctionLess;
    case 3: case 0x202: return MTLCompareFunctionEqual;
    case 4: case 0x203: return MTLCompareFunctionLessEqual;
    case 5: case 0x204: return MTLCompareFunctionGreater;
    case 6: case 0x205: return MTLCompareFunctionNotEqual;
    case 7: case 0x206: return MTLCompareFunctionGreaterEqual;
    default: return MTLCompareFunctionAlways;
    }
}

inline MTLStencilOperation stencil_op(uint32_t op)
{
    switch (op) {
    case 2: case 0x0000: return MTLStencilOperationZero;
    case 3: case 0x1e01: return MTLStencilOperationReplace;
    case 4: case 0x1e02: return MTLStencilOperationIncrementClamp;
    case 5: case 0x1e03: return MTLStencilOperationDecrementClamp;
    case 6: case 0x150a: return MTLStencilOperationInvert;
    case 7: case 0x8507: return MTLStencilOperationIncrementWrap;
    case 8: case 0x8508: return MTLStencilOperationDecrementWrap;
    default: return MTLStencilOperationKeep;
    }
}

/* Whether render target format @format (0: none) holds integers. */
inline bool integer_target(uint32_t format)
{
    const auto f = render_target_format(format);
    return f && f->is_integer;
}

inline MTLBlendOperation blend_equation(uint32_t eq)
{
    switch (eq) {
    case 2: case 0x800a: return MTLBlendOperationSubtract;
    case 3: case 0x800b: return MTLBlendOperationReverseSubtract;
    case 4: case 0x8007: return MTLBlendOperationMin;
    case 5: case 0x8008: return MTLBlendOperationMax;
    default: return MTLBlendOperationAdd;
    }
}

inline MTLBlendFactor blend_factor(uint32_t f)
{
    switch (f) {
    case 0x1: case 0x4000: return MTLBlendFactorZero;
    case 0x2: case 0x4001: return MTLBlendFactorOne;
    case 0x3: case 0x4300: return MTLBlendFactorSourceColor;
    case 0x4: case 0x4301: return MTLBlendFactorOneMinusSourceColor;
    case 0x5: case 0x4302: return MTLBlendFactorSourceAlpha;
    case 0x6: case 0x4303: return MTLBlendFactorOneMinusSourceAlpha;
    case 0x7: case 0x4304: return MTLBlendFactorDestinationAlpha;
    case 0x8: case 0x4305: return MTLBlendFactorOneMinusDestinationAlpha;
    case 0x9: case 0x4306: return MTLBlendFactorDestinationColor;
    case 0xa: case 0x4307: return MTLBlendFactorOneMinusDestinationColor;
    case 0xb: case 0x4308: return MTLBlendFactorSourceAlphaSaturated;
    case 0xe: case 0xc001: return MTLBlendFactorBlendColor;
    case 0xf: case 0xc002: return MTLBlendFactorOneMinusBlendColor;
    case 0xc003: return MTLBlendFactorBlendAlpha;
    case 0xc004: return MTLBlendFactorOneMinusBlendAlpha;
    case 0x10: case 0xc900: return MTLBlendFactorSource1Color;
    case 0x11: case 0xc901: return MTLBlendFactorOneMinusSource1Color;
    case 0x12: case 0xc902: return MTLBlendFactorSource1Alpha;
    case 0x13: case 0xc903: return MTLBlendFactorOneMinusSource1Alpha;
    default: return MTLBlendFactorOne;
    }
}

/* Factor @f of a target without a second source: as if it were 0. */
inline MTLBlendFactor without_second_source(MTLBlendFactor f)
{
    switch (f) {
    case MTLBlendFactorSource1Color: case MTLBlendFactorSource1Alpha: return MTLBlendFactorZero;
    case MTLBlendFactorOneMinusSource1Color: case MTLBlendFactorOneMinusSource1Alpha: return MTLBlendFactorOne;
    default: return f;
    }
}

inline std::optional<MTLVertexFormat> vertex_format(uint32_t format)
{
    const uint32_t size = (format >> 21) & 0x3f;
    const uint32_t type = (format >> 27) & 7;
    const bool bgra = format >> 31;
    const bool is_signed = type == 1 || type == 3 || type == 6;
    const bool is_norm = type == 1 || type == 2;
    const bool is_float = type == 7;

    switch (size) {
    case 0x01: return is_float ? MTLVertexFormatFloat4 : is_signed ? MTLVertexFormatInt4 : MTLVertexFormatUInt4;
    case 0x02: return is_float ? MTLVertexFormatFloat3 : is_signed ? MTLVertexFormatInt3 : MTLVertexFormatUInt3;
    case 0x04: return is_float ? MTLVertexFormatFloat2 : is_signed ? MTLVertexFormatInt2 : MTLVertexFormatUInt2;
    case 0x12: return is_float ? MTLVertexFormatFloat : is_signed ? MTLVertexFormatInt : MTLVertexFormatUInt;
    case 0x03:
        return is_float  ? MTLVertexFormatHalf4
               : is_norm ? (is_signed ? MTLVertexFormatShort4Normalized : MTLVertexFormatUShort4Normalized)
                         : (is_signed ? MTLVertexFormatShort4 : MTLVertexFormatUShort4);
    case 0x05:
        return is_float  ? MTLVertexFormatHalf3
               : is_norm ? (is_signed ? MTLVertexFormatShort3Normalized : MTLVertexFormatUShort3Normalized)
                         : (is_signed ? MTLVertexFormatShort3 : MTLVertexFormatUShort3);
    case 0x0f:
        return is_float  ? MTLVertexFormatHalf2
               : is_norm ? (is_signed ? MTLVertexFormatShort2Normalized : MTLVertexFormatUShort2Normalized)
                         : (is_signed ? MTLVertexFormatShort2 : MTLVertexFormatUShort2);
    case 0x1b:
        return is_float  ? MTLVertexFormatHalf
               : is_norm ? (is_signed ? MTLVertexFormatShortNormalized : MTLVertexFormatUShortNormalized)
                         : (is_signed ? MTLVertexFormatShort : MTLVertexFormatUShort);
    case 0x0a: case 0x33:
    case 0x2f: /* A8B8G8R8, packed: red in the low byte, so R8G8B8A8's bytes (as Ryujinx's) */
        if (bgra && is_norm && !is_signed) return MTLVertexFormatUChar4Normalized_BGRA;
        return is_norm ? (is_signed ? MTLVertexFormatChar4Normalized : MTLVertexFormatUChar4Normalized)
                       : (is_signed ? MTLVertexFormatChar4 : MTLVertexFormatUChar4);
    case 0x13:
        return is_norm ? (is_signed ? MTLVertexFormatChar3Normalized : MTLVertexFormatUChar3Normalized)
                       : (is_signed ? MTLVertexFormatChar3 : MTLVertexFormatUChar3);
    case 0x18:
        return is_norm ? (is_signed ? MTLVertexFormatChar2Normalized : MTLVertexFormatUChar2Normalized)
                       : (is_signed ? MTLVertexFormatChar2 : MTLVertexFormatUChar2);
    case 0x1d: case 0x34:
        return is_norm ? (is_signed ? MTLVertexFormatCharNormalized : MTLVertexFormatUCharNormalized)
                       : (is_signed ? MTLVertexFormatChar : MTLVertexFormatUChar);
    case 0x30:
        /* Integer and scaled ones as a word, unpacked by the vertex program (AttributeFetch). */
        if (type >= 3 && type <= 6) return MTLVertexFormatUInt;
        return is_signed ? MTLVertexFormatInt1010102Normalized : MTLVertexFormatUInt1010102Normalized;
    case 0x31:
        return MTLVertexFormatFloatRG11B10;
    default:
        return std::nullopt;
    }
}

inline bool signed_integer(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint:
    case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint:
    case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint:
        return true;
    default:
        return false;
    }
}

} // namespace tegra_gpu::metal::impl
