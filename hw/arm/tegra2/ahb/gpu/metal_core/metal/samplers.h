/*
 * Tegra X1 GM20B GPU core: the Metal renderer's sampler states, by the texture sampler control words they are
 * made of (Samplers).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../core.h"

#include <cstdint>
#include <unordered_map>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

class Samplers {
public:
    Samplers(Core &core, id<MTLDevice> device) : core_(core), device_(device) {}

    ~Samplers();

    Samplers(const Samplers &) = delete;
    Samplers &operator=(const Samplers &) = delete;

    /*
     * The sampler state of TSC @tsc (its 8 words) for a texture of header @tic, made once. @shader_border: the
     * shader adds its border (TextureData::coverage): a transparent black one; else the one that gives the console's
     * (metal_border).
     */
    id<MTLSamplerState> get(const Tic &tic, const uint32_t tsc[8], bool shader_border);

private:
    Core &core_;
    id<MTLDevice> device_;
    std::unordered_map<uint64_t, id<MTLSamplerState>> states_;
};

} // namespace tegra_gpu::metal::impl
