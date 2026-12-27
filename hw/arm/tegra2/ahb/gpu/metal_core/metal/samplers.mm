/*
 * Tegra X1 GM20B GPU core: the Metal renderer's sampler states (Samplers).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

Samplers::~Samplers()
{
    for (auto &[k, s] : states_) {
        [s release];
    }
}

id<MTLSamplerState> Samplers::get(const Tic &tic, const uint32_t tsc[8], bool shader_border)
{
    const bool compare = (tsc[0] >> 9) & 1;
    /* (A colour texture clamping to a border the shader does not add: the colour the console's comes from.) */
    const int metal = !shader_border && !compare && clamps_to_border(tsc) ? metal_border(tic, tsc) : -1;
    /* (Of a texture whose border is texels: clamped to its stored image, the sampler's border unused.) */
    const bool edge = tic.texel_border();
    /*
     * Integers a shader filters between levels (its swvm_ifilt_lod, which keeps to the sampler's levels) are sampled at
     * whole levels: those around a fraction of a level too.
     */
    uint32_t lowest = tsc[2] & 0xfff, highest = (tsc[2] >> 12) & 0xfff;
    if (((lowest & 0xff) || (highest & 0xff && highest < 0xf00)) && !compare && !((tsc[0] >> 20) & 7) &&
        ((tsc[1] & 3) == 2 || ((tsc[1] >> 4) & 3) == 2 || ((tsc[1] >> 6) & 3) == 3)) {
        const auto format = texture_format(tic);
        if (format && host_integer(format->host)) {
            lowest &= 0xf00;
            highest = std::min((highest + 0xff) & 0xf00, 0xfffu);
        }
    }
    const uint64_t key = hash_bytes(tsc, sizeof(uint32_t) * 8) ^ uint64_t(shader_border) ^ uint64_t(metal + 1) << 1 ^
                         uint64_t(edge) << 8 ^ uint64_t(lowest | highest << 12) << 16;
    auto it = states_.find(key);
    if (it != states_.end()) {
        return it->second;
    }
    MTLSamplerDescriptor *desc = [[MTLSamplerDescriptor alloc] init];
    desc.supportArgumentBuffers = YES; /* in sampler tables (sampler_table) */
    desc.sAddressMode = wrap_mode(tsc[0] & 7);
    desc.tAddressMode = wrap_mode((tsc[0] >> 3) & 7);
    desc.rAddressMode = wrap_mode((tsc[0] >> 6) & 7);
    if (edge) {
        const auto to_edge = [](MTLSamplerAddressMode m) {
            return m == MTLSamplerAddressModeClampToBorderColor ? MTLSamplerAddressModeClampToEdge : m;
        };
        desc.sAddressMode = to_edge(desc.sAddressMode);
        desc.tAddressMode = to_edge(desc.tAddressMode);
        desc.rAddressMode = to_edge(desc.rAddressMode);
    }
    /*
     * The border colour, TSC words 4-7 (RGBA floats): Metal has only these three. Left as
     * Metal's (transparent black), shadow maps compared against their border (opaque white) shadowed everything
     * outside them (a race: the track beyond the cascades' reach dark).
     */
    float border[4];
    std::memcpy(border, &tsc[4], sizeof(border));
    static constexpr float kBorders[3][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 }, { 1, 1, 1, 1 } };
    static constexpr MTLSamplerBorderColor kBorderColors[3] = {
        MTLSamplerBorderColorTransparentBlack, MTLSamplerBorderColorOpaqueBlack, MTLSamplerBorderColorOpaqueWhite,
    };
    /*
     * Compared against depth (TSC word 0 bit 9), only its red is: the depth of the texels past the edges.
     * Transparent black's or opaque white's then, exactly unless between them.
     */
    const int channels = compare ? 1 : 4;
    int nearest = 0;
    float best = 1e30f;
    for (int b = 0; b < 3; b += compare ? 2 : 1) {
        float d = 0;
        for (int c = 0; c < channels; c++) {
            d += (border[c] - kBorders[b][c]) * (border[c] - kBorders[b][c]);
        }
        if (d < best) {
            best = d;
            nearest = b;
        }
    }
    /* One not exactly of them: opaque black, as Ryujinx's GetConstrainedBorderColor, unless the shader
     * adds it. */
    if (shader_border) {
        nearest = 0;
    } else if (metal >= 0) {
        nearest = metal;
    } else if (best > 0 && compare) {
        core_.log_once("gpu: metal: unimplemented: depth compare border %g (taken as %g)", border[0],
                       kBorders[nearest][0]);
    } else if (best > 0) {
        core_.log_once("gpu: metal: unimplemented: border colour (%g, %g, %g, %g)", border[0], border[1],
                       border[2], border[3]);
        nearest = 1;
    }
    desc.borderColor = kBorderColors[nearest];
    desc.magFilter = (tsc[1] & 3) == 2 ? MTLSamplerMinMagFilterLinear
                                       : MTLSamplerMinMagFilterNearest;
    desc.minFilter = ((tsc[1] >> 4) & 3) == 2 ? MTLSamplerMinMagFilterLinear
                                              : MTLSamplerMinMagFilterNearest;
    /* Mipmap filter: 1 none, 2 nearest, 3 linear; level clamps in 4.8 fixed point. */
    const uint32_t mip_filter = (tsc[1] >> 6) & 3;
    desc.mipFilter = mip_filter == 3   ? MTLSamplerMipFilterLinear
                     : mip_filter == 2 ? MTLSamplerMipFilterNearest
                                       : MTLSamplerMipFilterNotMipmapped;
    desc.lodMinClamp = float(lowest) / 256.0f;
    desc.lodMaxClamp = float(highest) / 256.0f;
    static constexpr NSUInteger kAnisotropy[8] = { 1, 2, 4, 6, 8, 10, 12, 16 }; /* Ryujinx's */
    desc.maxAnisotropy = kAnisotropy[(tsc[0] >> 20) & 7];
    if (tsc[0] & (1u << 9)) {
        /* Depth comparison: Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always. */
        static constexpr MTLCompareFunction kCompare[8] = {
            MTLCompareFunctionNever,   MTLCompareFunctionLess,     MTLCompareFunctionEqual,
            MTLCompareFunctionLessEqual, MTLCompareFunctionGreater, MTLCompareFunctionNotEqual,
            MTLCompareFunctionGreaterEqual, MTLCompareFunctionAlways,
        };
        desc.compareFunction = kCompare[(tsc[0] >> 10) & 7];
    }
    id<MTLSamplerState> samp = [device_ newSamplerStateWithDescriptor:desc];
    [desc release];
    states_[key] = samp;
    return samp;
}

} // namespace tegra_gpu::metal::impl
