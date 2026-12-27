/*
 * Tegra X1 GM20B GPU core: the Metal renderer's own shaders (FixedPipelines): clears of part of a target,
 * multisample copies and resolves, layer uploads, depth targets packed to and unpacked from their words.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../core.h"

#include <cstdint>
#include <future>
#include <unordered_map>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

class FixedPipelines {
public:
    /* The clear and multisample libraries compiled; the depth one when first needed (depth_pipeline). */
    FixedPipelines(Core &core, id<MTLDevice> device);

    ~FixedPipelines();

    FixedPipelines(const FixedPipelines &) = delete;
    FixedPipelines &operator=(const FixedPipelines &) = delete;

    id<MTLRenderPipelineState> clear_pipeline(MTLPixelFormat fmt, uint32_t color_mask, NSString *fs_name,
                                              uint32_t samples = 1);

    /* For a depth (and stencil) clear of part of a target of format @fmt: its depth from clear_depth_vs. */
    id<MTLRenderPipelineState> depth_clear_pipeline(MTLPixelFormat fmt, bool has_depth, bool has_stencil,
                                                    uint32_t samples = 1);

    /* Its state: what the clear writes, everywhere it draws. */
    id<MTLDepthStencilState> depth_clear_state(bool depth, bool stencil);

    /* Whether a multisample texture of @fmt and @samples can be made (tried once). */
    bool ms_supported(MTLPixelFormat fmt, uint32_t samples);

    id<MTLTexture> new_ms_texture(MTLPixelFormat fmt, uint32_t width, uint32_t height, uint32_t samples);

    /*
     * A pipeline making a multisample copy (kMsMslSource): @kind 0 color, 1 depth, 2 depth and stencil,
     * 3 stencil, 4 unsigned integer color, 5 signed; or resolving one: 6 unsigned integer, 7 signed; or its samples
     * laid out as memory holds them (ms_samples, single-sample): 8 color, 9 unsigned integer, 10 signed; the
     * average of 8 samples (single-sample): 11. From its samples in memory: kMsLoadColor, unsigned, signed; then depth,
     * depth and stencil, stencil.
     */
    static constexpr uint32_t kMsLoadColor = 12, kMsLoadDepth = 15;
    id<MTLRenderPipelineState> ms_copy_pipeline(MTLPixelFormat fmt, uint32_t samples, uint32_t kind);

    /* Whether layers can be uploaded in a pass (layer_upload_pipeline): its library compiled. */
    bool layer_uploads() const { return ms_lib_ != nil; }

    /*
     * The shader that redraws a texel of @fmt unchanged (layer_upload_*): read and written as the same type,
     * so unorm values come back as stored, half and float ones without conversion; nil where that is not certain
     * (sRGB, snorm's two -1s, packed floats).
     */
    static NSString *layer_upload_fragment(MTLPixelFormat fmt);

    /* The pipeline drawing an upload into a layer of format @fmt, with fragment function @fs_name; nil if none. */
    id<MTLRenderPipelineState> layer_upload_pipeline(MTLPixelFormat fmt, NSString *fs_name);

    /* The kernels of kDepthMslSource (depth_pack...); nil if their library failed. */
    enum DepthKernel { kDepthPack, kDepthUnpack, kDepthSamples, kStencilSamples, kByteSamples, kDepthKernels };
    id<MTLComputePipelineState> depth_pipeline(DepthKernel kernel);

    /*
     * Wide lines without a stipple, as MetalRenderer::wide_lines makes them, on the GPU (kWideLineMslSource): of
     * each line (thread x) of each instance (y), its one quad, from the vertex program's capture. Its
     * parameters: WideLineParams. nil if its library failed.
     */
    struct WideLineParams {
        uint32_t words, px, py, pz, pw; /* a vertex's words, its position's */
        uint32_t lines, vid_count, last; /* (last: the last vertex provoking) */
        float sx, sy, ox, oy, half_width; /* window coordinates of normalized ones */
    };
    id<MTLComputePipelineState> wide_line_pipeline();

    /*
     * A TargetBlit from a colour target of format @from to one of @to: its fragment function (nil if there is none: of
     * integers into another format, or filtered; formats of constant alpha), its pipeline (nil too if that could not be
     * made), and how it converts its colours, a UnormKind: as the console stores them (clear_color_stored), unchanged
     * ones as they are.
     */
    static NSString *blit_fragment(uint32_t from, uint32_t to, bool filter);
    id<MTLRenderPipelineState> blit_pipeline(uint32_t from, uint32_t to, bool filter);
    static uint32_t blit_kind(uint32_t from, uint32_t to, bool filter);

private:
    Core &core_;
    id<MTLDevice> device_ = nil;
    id<MTLLibrary> clear_lib_ = nil;
    id<MTLFunction> clear_vs_ = nil;
    id<MTLFunction> clear_depth_vs_ = nil; /* a depth clear of part of a target */
    id<MTLLibrary> ms_lib_ = nil;          /* kMsMslSource */
    id<MTLLibrary> depth_lib_ = nil;       /* kDepthMslSource */
    id<MTLComputePipelineState> depth_pso_[kDepthKernels] = {};
    id<MTLLibrary> wide_line_lib_ = nil;   /* kWideLineMslSource */
    id<MTLComputePipelineState> wide_line_pso_ = nil;
    std::future<id<MTLLibrary>> blit_lib_made_; /* blit_lib_, until it is first used */
    id<MTLLibrary> blit_lib_ = nil;        /* kBlitMslSource */
    std::unordered_map<uint64_t, id<MTLRenderPipelineState>> blit_pipelines_; /* blit_pipeline's, by the two formats */
    std::unordered_map<uint64_t, id<MTLRenderPipelineState>> ms_pipelines_; /* ms_copy_pipeline's */
    std::unordered_map<uint64_t, id<MTLDepthStencilState>> clear_depth_states_;
    std::unordered_map<uint64_t, bool> ms_supported_;
    /* clear_pipeline's, depth_clear_pipeline's and layer_upload_pipeline's */
    std::unordered_map<uint64_t, id<MTLRenderPipelineState>> clear_pipelines_;
};

} // namespace tegra_gpu::metal::impl
