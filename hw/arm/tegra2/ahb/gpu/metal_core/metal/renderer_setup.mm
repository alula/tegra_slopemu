/*
 * Tegra X1 GM20B GPU core: Metal renderer. Setting up and tearing down the renderer, GPU memory, the host-visible
 * registers.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

MetalRenderer::MetalRenderer(Core &core, id<MTLDevice> device, id<MTLCommandQueue> queue)
    : core_(core), device_([device retain]), queue_([queue retain]),
      pool_(device_), detiler_(core, device_), pipelines_(core, device_), fixed_(core, device_),
      stand_ins_(device_, queue_), queries_(*this, core, device_, pool_)
{
    encoder_ = std::thread([this] { encode_loop(); });
}

MetalRenderer::~MetalRenderer()
{
    flush_cmd(true);
    while (!readbacks_.async_reads_.empty()) {
        readbacks_.finish_reads(readbacks_.async_reads_.front().ticket);
    }
    queries_.finish_all_samples();
    hand_off();
    {
        std::lock_guard lock(enc_mutex_);
        enc_stop_ = true;
    }
    enc_cv_.notify_one();
    encoder_.join();
    if (@available(macOS 15.0, *)) {
        if (gpu_ram_residency_) {
            [queue_ removeResidencySet:gpu_ram_residency_];
            [gpu_ram_residency_ endResidency];
            [gpu_ram_residency_ release];
        }
    }
    for (id<MTLBuffer> b : gpu_ram_) {
        [b release];
    }
    [args_pso_ release];
    [indices_pso_ release];
    [stream_out_pso_ release];
    [quad_indices_ release];
    for (auto &[id, g] : uniform_regions_) {
        release_region(g);
    }
    for (auto &[key, m] : mirrors_) {
        [m.buffer release];
    }
    for (auto &[k, p] : compute_pipelines_) {
        [p release];
    }
    for (auto &[k, e] : expected_compute_) { /* (none of them dispatched) */
        if (e->taken.exchange(true)) {
            [e->made.get_future().get() release];
        }
    }
    for (auto &[k, f] : fragment_variants_) {
        [f.fn release];
        [f.lib release];
    }
    [queue_ release];
    [device_ release];
}

uint64_t MetalRenderer::set_gpu_ram(void *base, uint64_t size)
{
    if (!gpu_ram_.empty() || !base || kGpuRamStride == 0 || kGpuRamStride % 0x4000 != 0) {
        return 0;
    }
    for (uint64_t at = 0; at < size; at += kGpuRamStride) {
        id<MTLBuffer> b = [device_ newBufferWithBytesNoCopy:static_cast<uint8_t *>(base) + at
                                                     length:std::min(kGpuRamStride, size - at)
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
        if (!b) {
            for (id<MTLBuffer> x : gpu_ram_) {
                [x release];
            }
            gpu_ram_.clear();
            return 0;
        }
        gpu_ram_.push_back(b);
    }
    gpu_ram_base_ = static_cast<const uint8_t *>(base);
    /*
     * Kept resident: else a buffer unused for ~2 s is unwired (IOGPU's wired collector), and the next use
     * wires it whole again, ~30-55 us per MB of GPU time, for a write of a few bytes.
     */
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"gpu ram";
        desc.initialCapacity = gpu_ram_.size();
        NSError *error = nil;
        id<MTLResidencySet> set = [device_ newResidencySetWithDescriptor:desc error:&error];
        [desc release];
        if (set) {
            for (id<MTLBuffer> b : gpu_ram_) {
                [set addAllocation:b];
            }
            [set commit];
            [set requestResidency];
            [queue_ addResidencySet:set];
            gpu_ram_residency_ = set;
        } else {
            core_.log("gpu: metal: no residency set for GPU RAM");
        }
    }
    return kGpuRamStride;
}

void MetalRenderer::host_registers(std::vector<std::pair<uint32_t, uint32_t>> &out) const
{
    constexpr uint32_t kTessellationLodEnd = kTessellationLod0 + 5, kBlendUcodeRam = 0x100,
                       kBlendUcodeEnable = 0xdd0 / 4, kBlendUcodeSize = 0xdd4 / 4, kBlendUcodeConstants = 0x1480 / 4,
                       kRtControl = 0x487, kLogicOpFunc = 0x19c8 / 4;
    out.insert(out.end(), {
        { kRasterizeEnable, kRasterizeEnable },
        { kTessellationParameters, kTessellationLodEnd },
        { kBlendUcodeRam, kBlendUcodeRam + 127 },
        { kRenderTarget0, kRenderTarget0 + 8 * 0x10 - 1 },
        { kViewportTransform0, kViewportTransform0 + 16 * 8 - 1 },
        { kViewportExtents0, kViewportExtents0 + 16 * 4 - 1 },
        { kDepthMode, kDepthMode },
        { kPolygonModeFront, kPolygonModeFront + 1 },
        { kPolyOffsetPointEnable, kPolyOffsetPointEnable + 2 },
        { kPatchSize, kPatchSize },
        { kBlendUcodeEnable, kBlendUcodeSize },
        { kScissor0, kScissor0 + 16 * 4 - 1 },
        { kColorMaskCommon, kColorMaskCommon },
        { kSurfaceClip, kSurfaceClip + 1 },
        { kBlendPerFormat, kBlendPerFormat },
        { kVertexAttribFormat0, kVertexAttribFormat0 + 31 },
        { kRtControl, kRtControl },
        { kDepthTestEnable, kDepthTestEnable },
        { kBlendPerTargetEnabled, kDepthWriteEnable },
        { kDepthTestFunc, kDepthTestFunc },
        { kBlendColor, kBlendColor + 3 },
        { kBlend, kBlend + 7 },
        { kBlendEnable0, kBlendEnable0 + 7 },
        { kStencilEnable, kStencilFrontWriteMask },
        { kWindowOrigin, kWindowOrigin },
        { kWindowOffsetX, kWindowOffsetX + 1 },
        { kPointCenterMode, kPointCenterMode },
        { kGlobalBaseInstance, kGlobalBaseInstance },
        { kBlendUcodeConstants, kBlendUcodeConstants + 31 },
        { kUserClipEnable, kPointSize },
        { kAntiAliasEnable, kAntiAliasEnable },
        { kSampleLocations, kSampleLocations + 1 },
        { kZetaEnable, kZetaEnable },
        { 0x3fa, 0x3fa }, /* SET_ZT_FORMAT (shader_depth_bias) */
        { kAntiAliasAlphaControl, kAntiAliasAlphaControl },
        { 0x4bb, 0x4bb }, /* SET_ALPHA_TEST (PS_INVOCATIONS' prepass) */
        { 0x4c5, 0x4c5 }, /* SET_ALPHA_FUNC */
        { 0x547, 0x547 }, /* SET_ZCULL_STATS (ZCULL_STATS0's prepass) */
        { kSlopeScaleDepthBias, kSlopeScaleDepthBias },
        { kStencilTwoSideEnable, kStencilBackFunc },
        { kFramebufferSrgb, kDepthBias },
        { kAntiAlias, kAntiAlias },
        { kPrimitiveRestartEnable, kPrimitiveRestartIndex },
        { kLineSmoothParameters, kLineStippleEnable }, /* (smoothed lines' falloff) */
        { kLineStippleParameters, kProvokingVertexLast },
        { 0x083, 0x083 }, /* SET_ALIASED_LINE_WIDTH_ENABLE */
        { 0x4ec, 0x4ed }, /* SET_SMOOTH_LINE_WIDTH, SET_ALIASED_LINE_WIDTH */
        { kDepthBiasClamp, kDepthBiasClamp },
        { kPointSizeAttribute, kPointSizeAttribute },
        { kCullEnable, kCullFace },
        { kViewportPixelCenter, kViewportPixelCenter },
        { kDepthBoundsMin, kDepthBoundsMin + 1 },
        { kDepthBoundsEnable, kDepthBoundsEnable },
        { kWindowClipHorizontal0, kWindowClipHorizontal0 + 15 },
        { kWindowClipEnable, kWindowClipType },
        { kViewportScaleOffsetEnabled, kViewportScaleOffsetEnabled },
        { kViewVolumeClipControl, kViewVolumeClipControl },
        { kStencilBackRef, kStencilBackFuncMask },
        { kLogicOpEnable, kLogicOpFunc },
        { kColorMask0, kColorMask0 + 7 },
        { kBlendPerTarget0, kBlendPerTarget0 + 8 * 8 - 1 },
    });
}

} // namespace tegra_gpu::metal::impl
