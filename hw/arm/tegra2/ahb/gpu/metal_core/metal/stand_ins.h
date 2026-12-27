/*
 * Tegra X1 GM20B GPU core: what the Metal renderer binds where a draw or dispatch has nothing (StandIns).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../renderer.h"

#include <cstddef>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

class StandIns {
public:
    /* All made (but the images' stand-ins: when first asked for); the depth textures cleared through @queue. */
    StandIns(id<MTLDevice> device, id<MTLCommandQueue> queue);

    ~StandIns();

    StandIns(const StandIns &) = delete;
    StandIns &operator=(const StandIns &) = delete;

    /* What is bound where texture @t cannot be: of the type and component the shader declares. */
    id<MTLTexture> texture(const TextureData &t);

    /* The stand-in for images of @img's kind and component type nothing can be bound as: one texel. */
    id<MTLTexture> image(const ImageData &img);

    id<MTLSamplerState> sampler() const { return dummy_sampler_; }

    /* Bound where a buffer has no data: kZeroBufSize zeros. */
    id<MTLBuffer> zero_buf() const { return zero_buf_; }

    /* Four zero words: the constant zeros of vertex attributes not fetched (need_zero_vbuf); a capture's
     * header of no vertices (kCaptureHeaderWords). */
    id<MTLBuffer> zero_vbuf() const { return zero_vbuf_; }

    /* A uniform buffer's most. */
    static constexpr size_t kZeroBufSize = 64 * 1024;

private:
    id<MTLDevice> device_ = nil;
    id<MTLBuffer> zero_vbuf_ = nil;
    id<MTLBuffer> zero_buf_ = nil;
    /* Of each component type (Shader::TextureComponent). */
    static constexpr size_t kComponents = 3;
    id<MTLTexture> dummy_tex_2d_[kComponents] = {};
    id<MTLTexture> dummy_tex_2d_array_[kComponents] = {};
    id<MTLTexture> dummy_tex_cube_[kComponents] = {};
    id<MTLTexture> dummy_tex_cube_array_[kComponents] = {};
    id<MTLTexture> dummy_tex_3d_[kComponents] = {};
    id<MTLTexture> dummy_tex_buffer_[kComponents] = {};
    static constexpr size_t kDepthKinds = 4; /* 2D, its array, cube, its array: an array's 1, a cube's 2 */
    id<MTLTexture> dummy_depth_[kDepthKinds] = {};
    id<MTLSamplerState> dummy_sampler_ = nil;
    id<MTLTexture> image_stand_ins_[4 * 3] = {}; /* image()'s, by kind and component type */
};

} // namespace tegra_gpu::metal::impl
