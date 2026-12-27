/*
 * Tegra X1 GM20B GPU core: Metal renderer. Depth targets, render pipeline descriptions, multisample copies,
 * dynamic state, prepare() (the pipeline cache itself: pipeline_cache.mm; the clear and multisample pipelines:
 * fixed_pipelines.mm).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

bool MetalRenderer::writes_color(const DrawInput &in, uint32_t i)
{
    const uint32_t *r = in.regs->data();
    return ((in.pipeline->colour_outputs >> i) & 1) &&
           ((r[kColorMaskCommon] ? r[kColorMask0] : r[kColorMask0 + i]) & 0x1111) != 0;
}

bool MetalRenderer::writes_nothing_over_another(const DrawInput &in, uint32_t i)
{
    if (writes_color(in, i)) {
        return false;
    }
    for (uint32_t j = 0; j < kNumRenderTargets; j++) {
        if (j != i && in.targets[j].id == in.targets[i].id) {
            return true;
        }
    }
    return std::any_of(in.images.begin(), in.images.end(), [&](const ImageData &image) {
        return image.written && image.target && image.target == in.targets[i].id;
    });
}

void MetalRenderer::fill_targets(PipelineDesc &d, const MTLPixelFormat rt_formats[kNumRenderTargets],
                                 const uint32_t rt_guest_formats[kNumRenderTargets], MTLPixelFormat depth_fmt,
                                 MTLPixelFormat stencil_fmt, const EngineRegs &r, uint32_t outputs)
{
    d.depth_format = uint32_t(depth_fmt);
    d.stencil_format = uint32_t(stencil_fmt);
    /*
     * As Ryujinx's UpdateMultisampleState; alpha to coverage with an output for target 0, as the alpha test. Neither of
     * a target 0 of integers (Metal ends the process if asked to).
     */
    const bool integers = rt_formats[0] != MTLPixelFormatInvalid && integer_target(rt_guest_formats[0]);
    d.multisample = (d.multisample & 0xff) | (outputs & uint32_t(alpha_to_coverage(r) && !integers)) << 8 |
                    ((r[kAntiAliasAlphaControl] >> 4) & 1 & uint32_t(!integers)) << 9;
    const bool per_target = r[kBlendPerTargetEnabled] != 0;
    const uint32_t ucode = blend_ucode_enable(r), ucode_targets = blend_ucode_targets(r);
    const uint32_t shader_blended = shader_blend_targets(r);
    /*
     * Target 0 may have a second source (dual_source_blend), if alone, as it is but in a vertex capture: Metal ends the
     * process at such a factor of any other target, or with others attached.
     */
    const bool second_source = dual_source_blend(r) && std::all_of(rt_formats + 1, rt_formats + kNumRenderTargets,
                                                                   [](MTLPixelFormat f) { return !f; });
    d.unorm_kinds = 0;
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        d.color_format[i] = uint32_t(rt_formats[i]);
        if (rt_formats[i] == MTLPixelFormatInvalid) {
            continue;
        }
        PipelineDesc::Color &c = d.color[i];
        /* Without an output the target is left alone: by the mask, as Metal does not say what it writes else. */
        if (!((outputs >> i) & 1)) {
            c = {};
            continue;
        }
        const uint32_t m = r[kColorMaskCommon] ? r[kColorMask0] : r[kColorMask0 + i];
        MTLColorWriteMask mask = MTLColorWriteMaskNone;
        if (m & 1) mask |= MTLColorWriteMaskRed;
        if ((m >> 4) & 1) mask |= MTLColorWriteMaskGreen;
        if ((m >> 8) & 1) mask |= MTLColorWriteMaskBlue;
        if ((m >> 12) & 1) mask |= MTLColorWriteMaskAlpha;
        c.write_mask = uint32_t(mask);
        /*
         * The fragment program's output converted as the hardware converts it (measured, tools/gputest),
         * no logic op: to unorm targets that store it as it is (as a clear colour), and to blended targets as the
         * blend's inputs (blend_kind) before Metal blends; not alpha to coverage's alpha
         * (RuntimeInfo::alpha_to_coverage). Not of targets the fragment program blends (shader_blend_targets): its
         * output is what they store.
         */
        if (d.fragment && mask && !(r[kLogicOpEnable] & 1) && !((shader_blended >> i) & 1)) {
            const uint32_t f = rt_guest_formats[i];
            d.unorm_kinds |= uint32_t(target_blends(r, i, f) ? blend_kind(f) : unorm_kind(f)) << (4 * i);
        }
        /* A logic op replaces blending on the targets it applies to (the fragment program's, logic_op_bits), as
           the fragment program's own blending does (shader_blend_targets). */
        if (target_blends(r, i, rt_guest_formats[i]) &&
            !((r[kLogicOpEnable] & 1) && logic_op_bits(rt_guest_formats[i])) && !((shader_blended >> i) & 1)) {
            uint32_t b[7];
            if (per_target) {
                for (uint32_t k = 0; k < 7; k++) b[k] = r[kBlendPerTarget0 + 8 * i + k];
            } else {
                for (uint32_t k = 0; k < 6; k++) b[k] = r[kBlend + k];
                b[6] = r[kBlend + 7];
            }
            c.blend = 1;
            c.rgb_op = uint32_t(blend_equation(b[1]));
            const uint32_t f = rt_guest_formats[i];
            const auto factor = [&](uint32_t guest) {
                const MTLBlendFactor mtl = blend_factor(filter_blend_factor(guest, f));
                return uint32_t(i == 0 && second_source ? mtl : without_second_source(mtl));
            };
            c.rgb_src = factor(b[2]);
            c.rgb_dst = factor(b[3]);
            c.alpha_op = uint32_t(blend_equation(b[4]));
            c.alpha_src = factor(b[5]);
            c.alpha_dst = factor(b[6]);
            /* Advanced blending: what the fragment program's microcode computes, as it is. */
            if ((ucode_targets >> i) & 1) {
                if (ucode & 1) {
                    c.rgb_op = uint32_t(MTLBlendOperationAdd);
                    c.rgb_src = uint32_t(MTLBlendFactorOne);
                    c.rgb_dst = uint32_t(MTLBlendFactorZero);
                }
                if (ucode & 2) {
                    c.alpha_op = uint32_t(MTLBlendOperationAdd);
                    c.alpha_src = uint32_t(MTLBlendFactorOne);
                    c.alpha_dst = uint32_t(MTLBlendFactorZero);
                }
            }
        }
    }
}

uint32_t MetalRenderer::tessellation_bits(const EngineRegs &regs, bool control_program)
{
    const uint32_t tess = regs[kTessellationParameters];
    const uint32_t spacing = (tess >> 4) & 3;
    const MTLTessellationPartitionMode partition = spacing == 1 ? MTLTessellationPartitionModeFractionalOdd
                                                   : spacing == 2 ? MTLTessellationPartitionModeFractionalEven
                                                                  : MTLTessellationPartitionModeInteger;
    const MTLWinding winding = (tess >> 8) & 1 ? MTLWindingClockwise : MTLWindingCounterClockwise;
    const MTLTessellationFactorStepFunction step = control_program
                                                       ? MTLTessellationFactorStepFunctionPerPatchAndPerInstance
                                                       : MTLTessellationFactorStepFunctionConstant;
    return 2 | uint32_t(partition) << 8 | uint32_t(winding) << 10 | uint32_t(step) << 12;
}

void MetalRenderer::prepare(const std::vector<const GraphicsPipeline *> &pipelines,
                            const std::vector<std::vector<uint8_t>> &states, std::vector<bool> &used)
{
    pipelines_.prepare_modules(pipelines);

    /* The layered variants of vertex functions (layered_vertex) the states have. */
    std::unordered_map<uint64_t, const GraphicsPipeline *> by_id;
    for (const GraphicsPipeline *p : pipelines) {
        by_id.emplace(p->id, p);
    }
    std::vector<const GraphicsPipeline *> layered;
    for (const auto &st : states) {
        PipelineDesc d{};
        if (st.size() != sizeof(PipelineDesc)) {
            continue;
        }
        std::memcpy(&d, st.data(), sizeof(PipelineDesc));
        auto p = by_id.find(d.pipeline_id);
        if (d.version == kPipelineDescVersion && (d.vertex_function & 0xff) == 4 && p != by_id.end() &&
            layered_vertices_.try_emplace(d.pipeline_id, nil).second) {
            layered.push_back(p->second);
        }
    }
    std::vector<id<MTLFunction>> layered_fns(layered.size());
    id<MTLFunction> *layered_fn = layered_fns.data();
    const GraphicsPipeline *const *layered_of = layered.data();
    dispatch_apply(layered.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        layered_fn[i] = compile_layered_vertex(*layered_of[i]);
    });
    for (size_t i = 0; i < layered.size(); i++) {
        layered_vertices_[layered[i]->id] = layered_fns[i];
    }

    pipelines_.prepare_states(states, used, layered_vertices_);
}

uint32_t MetalRenderer::pass_samples(const DrawInput &in)
{
    const EngineRegs &r = *in.regs;
    const uint32_t guest = (r[kAntiAliasEnable] & 1) ? target_samples(r) : 1;
    if (guest <= 1 || r[kRasterizeEnable] == 0) { /* (what is not rasterized has no samples, and is drawn once) */
        return 1;
    }
    /* Integer targets too (resolved by end_pass), in as many samples as their formats allow. */
    std::vector<MTLPixelFormat> integer;
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        auto it = in.targets[i].id ? target_cache_.targets_.find(in.targets[i].id) : target_cache_.targets_.end();
        if (it != target_cache_.targets_.end() && it->second.texture && it->second.is_integer) {
            integer.push_back(it->second.pixel_format);
        }
    }
    const uint32_t most = [device_ areProgrammableSamplePositionsSupported] ? 2 * kMetalSamples : kMetalSamples;
    for (uint32_t n = std::min(guest, most); n > 1; n >>= 1) {
        const uint32_t in_pass = std::min(n, kMetalSamples);
        bool ok = [device_ supportsTextureSampleCount:in_pass];
        for (MTLPixelFormat f : integer) {
            ok = ok && fixed_.ms_supported(f, in_pass);
        }
        if (ok) {
            return n;
        }
    }
    return 1;
}

id<MTLTexture> MetalRenderer::ms_samples(Target &t, uint32_t ms_x, uint32_t ms_y)
{
    if (!t.ms || t.ms_generation != t.generation ||
        (t.ms_later ? 2 : 1) * t.ms.sampleCount != (1u << (ms_x + ms_y))) {
        return nil;
    }
    id<MTLRenderPipelineState> pso =
        fixed_.ms_copy_pipeline(t.pixel_format, 1, t.is_integer ? (signed_integer(t.pixel_format) ? 10 : 9) : 8);
    if (!pso) {
        return nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixel_format
                                                                                 width:t.width << ms_x
                                                                                height:t.height << ms_y
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    id<MTLTexture> dst = [device_ newTextureWithDescriptor:d];
    if (!dst) {
        return nil;
    }
    ensure_cmd();
    const uint32_t shift[2] = { ms_x, ms_y };
    rec([pso, src = t.ms, later = t.ms_later ? t.ms_later : t.ms, dst, sx = shift[0], sy = shift[1]](EncCtx &x) {
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = dst;
        rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:pso];
        [enc setFragmentTexture:src atIndex:0];
        [enc setFragmentTexture:later atIndex:1];
        const uint32_t s[2] = { sx, sy };
        [enc setFragmentBytes:s length:sizeof(s) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    });
    return dst;
}

id<MTLTexture> MetalRenderer::target_ms(Target &t, uint32_t samples)
{
    if (!make_ms(t, samples)) {
        return nil;
    }
    samples = std::min(samples, kMetalSamples);
    if (t.ms_generation == t.generation) {
        return t.ms;
    }
    id<MTLRenderPipelineState> pso =
        fixed_.ms_copy_pipeline(t.pixel_format, samples, t.is_integer ? (signed_integer(t.pixel_format) ? 5 : 4) : 0);
    if (!pso) {
        return nil;
    }
    ensure_cmd();
    for (id<MTLTexture> to : { t.ms, t.ms_later }) {
        if (!to) {
            break;
        }
        rec([pso, src = t.texture, dst = to](EncCtx &x) {
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = dst;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
            [enc setRenderPipelineState:pso];
            [enc setFragmentTexture:src atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        });
    }
    t.ms_generation = t.generation;
    return t.ms;
}

id<MTLTexture> MetalRenderer::depth_ms(DepthTarget &dt, uint32_t samples)
{
    if (!make_ms(dt, samples)) {
        return nil;
    }
    samples = std::min(samples, kMetalSamples);
    if (dt.ms_generation == dt.generation) {
        return dt.ms;
    }
    const uint32_t kind = dt.has_depth ? (dt.has_stencil ? 2 : 1) : 3;
    id<MTLRenderPipelineState> pso = fixed_.ms_copy_pipeline(dt.pixel_format, samples, kind);
    id<MTLDepthStencilState> state = fixed_.depth_clear_state(dt.has_depth, dt.has_stencil);
    if (!pso || !state) {
        return nil;
    }
    id<MTLBuffer> stencil = nil;
    if (dt.has_stencil) {
        stencil = pool_.acquire_shared(uint64_t(dt.width) * dt.height);
        pending_bufs_.push_back(stencil);
    }
    ensure_cmd();
    rec([pso, state, src = dt.texture, to = dt.ms, later = dt.ms_later, stencil, has_depth = dt.has_depth,
         has_stencil = dt.has_stencil, w = dt.width, h = dt.height](EncCtx &x) {
        if (stencil) {
            id<MTLBlitCommandEncoder> blit = x.blit();
            [blit copyFromTexture:src
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(w, h, 1)
                                toBuffer:stencil
                       destinationOffset:0
                  destinationBytesPerRow:w
                destinationBytesPerImage:uint64_t(w) * h
                                 options:has_depth ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionNone];
        }
        for (id<MTLTexture> dst : { to, later }) {
            if (!dst) {
                break;
            }
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            if (has_depth) {
                rpd.depthAttachment.texture = dst;
                rpd.depthAttachment.loadAction = MTLLoadActionDontCare;
                rpd.depthAttachment.storeAction = MTLStoreActionStore;
            }
            if (has_stencil) {
                rpd.stencilAttachment.texture = dst;
                rpd.stencilAttachment.loadAction = MTLLoadActionDontCare;
                rpd.stencilAttachment.storeAction = MTLStoreActionStore;
            }
            id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
            [enc setRenderPipelineState:pso];
            [enc setDepthStencilState:state];
            if (has_depth) {
                [enc setFragmentTexture:src atIndex:0];
            }
            if (stencil) {
                const uint32_t row = w;
                [enc setFragmentBuffer:stencil offset:0 atIndex:0];
                [enc setFragmentBytes:&row length:sizeof(row) atIndex:1];
            }
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
    });
    dt.ms_generation = dt.generation;
    return dt.ms;
}

void MetalRenderer::viewport_depth_range(const EngineRegs &r, uint32_t v, double &znear, double &zfar)
{
    double near = reg_float(r, kViewportExtents0 + 4 * v + 2), far = reg_float(r, kViewportExtents0 + 4 * v + 3);
    if (reg_float(r, kViewportTransform0 + 8 * v + 2) < 0.0f) {
        std::swap(near, far);
    }
    znear = std::clamp(near, 0.0, 1.0);
    zfar = std::clamp(far, 0.0, 1.0);
}

void MetalRenderer::dynamic_state(DynamicState &s, const EngineRegs &r, uint32_t target_width, uint32_t target_height,
                                  uint32_t pass_width, uint32_t pass_height, bool has_depth, bool has_stencil,
                                  Topology topology,
                                  const uint32_t rt_guest_formats[kNumRenderTargets], bool depth_attached)
{
    pass_width = std::min(pass_width, target_width);
    pass_height = std::min(pass_height, target_height);
    static const DynamicState kNew{};
    std::memcpy(&s, &kNew, offsetof(DynamicState, viewport));
    /* A depth buffer attached but neither tested nor written (attach_pass_depth): its state off. */
    if (has_depth || has_stencil || depth_attached) {
        s.depth_stencil = true;
        s.depth_stencil_state = pipelines_.depth_stencil_state(r, has_depth, has_stencil);
        if (has_stencil && r[kStencilEnable]) {
            s.stencil_ref = true;
            s.front_ref = r[kStencilFrontRef] & 0xffu;
            s.back_ref = r[kStencilTwoSideEnable] ? (r[kStencilBackRef] & 0xffu) : s.front_ref;
        }
    }
    /* Polygon offset, of the kind of primitive drawn. The units are halved for the host, as in
     * yuzu and Ryujinx. */
    const bool points = topology == Topology::Points;
    const bool lines = topology == Topology::Lines || topology == Topology::LineStrip ||
                       topology == Topology::LineLoop;
    /* Draws share a render pass, so what one sets stays for the next: 0 if none. */
    s.depth_bias = has_depth;
    if (has_depth && (r[kPolyOffsetPointEnable + (points ? 0 : lines ? 1 : 2)] & 1) &&
        !shader_depth_bias(r, topology)) { /* (into Z16 and D24: the fragment program's) */
        /* Not halved (as Ryujinx's for Vulkan): one unit adds one step (measured, depth_probe). */
        s.bias = reg_float(r, kDepthBias);
        s.slope = reg_float(r, kSlopeScaleDepthBias);
        s.clamp = reg_float(r, kDepthBiasClamp);
    }
    const uint32_t vt = kViewportTransform0;
    const bool lower_left = r[kWindowOrigin] & 1;

    /*
     * The window coordinates are the GPU's (the vertex shader and the viewport
     * reproduce its image, flips included), and Metal finds the winding in
     * them as the GPU does: only the triangle flip bit inverts it. (Not the
     * viewport's sign: that flips the image, and the winding with it.)
     */
    const bool flip_faces = r[kWindowOrigin] & (1u << 4);
    const bool cw = (r[kFrontFace] == 0x0900) != flip_faces;
    s.winding = cw ? MTLWindingClockwise : MTLWindingCounterClockwise;

    if (r[kCullEnable]) {
        const uint32_t cf = r[kCullFace];
        s.cull = cf == 0x0404 ? MTLCullModeFront : MTLCullModeBack;
    } else {
        s.cull = MTLCullModeNone;
    }

    /*
     * VIEW_VOLUME_CLIP_CTRL: depth is clipped only by the FRUSTUM_XYZ / FRUSTUM_Z geometry clip modes (bit
     * 11 set), and otherwise clamped, as Ryujinx's DepthClampDisabled (bit 11) has it. Geometry past the far
     * plane drawn with clamping (a sky, a backdrop) was lost.
     */
    s.depth_clip = (r[kViewVolumeClipControl] & (1u << 11)) ? MTLDepthClipModeClip : MTLDepthClipModeClamp;

    /*
     * The polygon mode: the face drawn's (draw() draws faces of different modes one by one); points are
     * drawn as such by draw() (here filled, if not).
     */
    const bool back_only = r[kCullEnable] && r[kCullFace] == 0x0404;
    const uint32_t mode = r[kPolygonModeFront + (back_only ? 1 : 0)];
    if (mode == 0x1b01) {
        s.fill = MTLTriangleFillModeLines;
    }

    /* Each viewport and scissor the draw selects among (ViewportIndex), else the first. */
    s.viewports = draw_viewports_;
    for (uint32_t v = 0; v < s.viewports; v++) {
        MTLViewport &vp = s.viewport[v];
        if (r[kViewportScaleOffsetEnabled]) {
            const float scale_x = reg_float(r, vt + 8 * v);
            float x = float(window_x(r, reg_float(r, vt + 8 * v + 3))) - scale_x;
            /* (the swizzle the shader's, MslDrawState; the lower left origin's flip its clip_y_scale) */
            const float scale_yv = reg_float(r, vt + 8 * v + 1);
            float y = float(window_y(r, reg_float(r, vt + 8 * v + 4))) - scale_yv;
            float width = scale_x * 2.0f;
            float height = scale_yv * 2.0f;
            if (height < 0.0f) {
                y += height;
                height = -height;
            }
            /*
             * Integer pixel centres: coverage found at the host's pixels' corners (the fragment program's window
             * position made up for, RuntimeInfo::integer_pixel_centers).
             */
            const float centre = (r[kViewportPixelCenter] & 1) ? 0.5f : 0.0f;
            vp.originX = x + centre;
            vp.originY = y + centre;
            /* A scale of 0: everything at the offset (triangles cover nothing: measured, raster_probe zero_clip). */
            vp.width = width != 0.0f ? width : 0x1p-16;
            vp.height = height != 0.0f ? height : 0x1p-16;
            viewport_depth_range(r, v, vp.znear, vp.zfar);
        } else {
            /* Window coordinates, from the target's corner to SURFACE_CLIP's end, as Ryujinx's (render_area: the same). */
            const uint32_t h = r[kSurfaceClip], v = r[kSurfaceClip + 1];
            vp.originX = 0;
            vp.originY = 0;
            vp.width = (h >> 16) ? (h & 0xffff) + (h >> 16) : target_width;
            vp.height = (v >> 16) ? (v & 0xffff) + (v >> 16) : target_height;
            vp.znear = 0.0;
            vp.zfar = 1.0;
        }

        /*
         * The scissor and the viewport's extents (SET_VIEWPORT_CLIP), rectangles in the window's coordinates
         * (window_x, window_y), and SURFACE_CLIP in the targets' pixels (measured, raster_probe window_bounds).
         * Extents or a surface clip of no width or height clip everything (measured, raster_probe zero_clip).
         */
        int32_t x0 = 0, y0 = 0, x1 = pass_width, y1 = pass_height;
        const auto clip = [&](int32_t ax, int32_t ay, int32_t bx, int32_t by) {
            x0 = std::max(x0, ax);
            y0 = std::max(y0, ay);
            x1 = std::min(x1, bx);
            y1 = std::min(y1, by);
        };
        const int32_t wy = window_offset(r, 1), wx = window_offset(r, 0);
        const auto clip_window = [&](int32_t ax, int32_t ay, int32_t bx, int32_t by) {
            if (lower_left) {
                clip(ax + wx, wy - by, bx + wx, wy - ay);
            } else {
                clip(ax + wx, ay + wy, bx + wx, by + wy);
            }
        };
        if (r[kScissor0 + 4 * v] & 1) {
            const uint32_t h = r[kScissor0 + 4 * v + 1], vs = r[kScissor0 + 4 * v + 2];
            clip_window(h & 0xffff, vs & 0xffff, h >> 16, vs >> 16);
        }
        {
            const uint32_t h = r[kViewportExtents0 + 4 * v], vs = r[kViewportExtents0 + 4 * v + 1];
            clip_window(h & 0xffff, vs & 0xffff, (h & 0xffff) + (h >> 16), (vs & 0xffff) + (vs >> 16));
        }
        {
            const uint32_t h = r[kSurfaceClip], vs = r[kSurfaceClip + 1];
            clip(h & 0xffff, vs & 0xffff, (h & 0xffff) + (h >> 16), (vs & 0xffff) + (vs >> 16));
        }
        x0 = std::clamp<int32_t>(x0, 0, pass_width);
        y0 = std::clamp<int32_t>(y0, 0, pass_height);
        x1 = std::clamp<int32_t>(x1, x0, pass_width);
        y1 = std::clamp<int32_t>(y1, y0, pass_height);
        s.scissor[v] = { NSUInteger(x0), NSUInteger(y0), NSUInteger(x1 - x0), NSUInteger(y1 - y0) };
    }

    for (uint32_t c = 0; c < 4; c++) {
        s.blend[c] = reg_float(r, kBlendColor + c);
    }
    /*
     * The blend constant as a blend input of the first blended target (blend_input_stored; Metal has one
     * for every target), of those Metal blends and something is written of.
     */
    const uint32_t shader_blended = shader_blend_targets(r);
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        const uint32_t mask = r[kColorMask0 + (r[kColorMaskCommon] ? 0 : i)] & 0x1111;
        if (mask && rt_guest_formats[i] && target_blends(r, i, rt_guest_formats[i]) && !((shader_blended >> i) & 1)) {
            blend_input_stored(rt_guest_formats[i], s.blend);
            break;
        }
    }
}

void MetalRenderer::apply_dynamic_state(id<MTLRenderCommandEncoder> enc, PassState &have, const DynamicState &s)
{
    using P = PassState;
    if (s.depth_stencil && have.change(P::kDepthStencil, have.depth_stencil, uintptr_t(s.depth_stencil_state))) {
        [enc setDepthStencilState:s.depth_stencil_state];
    }
    if (s.stencil_ref && have.change(P::kStencilRef, have.stencil_ref, { s.front_ref, s.back_ref })) {
        [enc setStencilFrontReferenceValue:s.front_ref backReferenceValue:s.back_ref];
    }
    if (s.depth_bias && have.change(P::kDepthBias, have.depth_bias, { s.bias, s.slope, s.clamp })) {
        [enc setDepthBias:s.bias slopeScale:s.slope clamp:s.clamp];
    }
    if (have.change(P::kWinding, have.winding, s.winding)) {
        [enc setFrontFacingWinding:s.winding];
    }
    if (have.change(P::kCull, have.cull, s.cull)) {
        [enc setCullMode:s.cull];
    }
    if (have.change(P::kDepthClip, have.depth_clip, s.depth_clip)) {
        [enc setDepthClipMode:s.depth_clip];
    }
    if (have.change(P::kFill, have.fill, s.fill)) {
        [enc setTriangleFillMode:s.fill];
    }
    const size_t views = s.viewports * sizeof(s.viewport[0]), rects = s.viewports * sizeof(s.scissor[0]);
    if (!(have.known & P::kViewports) || have.viewports != s.viewports ||
        std::memcmp(have.viewport, s.viewport, views) || std::memcmp(have.scissor, s.scissor, rects)) {
        have.known |= P::kViewports;
        have.viewports = s.viewports;
        std::memcpy(have.viewport, s.viewport, views);
        std::memcpy(have.scissor, s.scissor, rects);
        if (s.viewports > 1) {
            [enc setViewports:s.viewport count:s.viewports];
            [enc setScissorRects:s.scissor count:s.viewports];
        } else {
            [enc setViewport:s.viewport[0]];
            [enc setScissorRect:s.scissor[0]];
        }
    }
    if (have.change(P::kBlend, have.blend, s.blend)) {
        [enc setBlendColorRed:s.blend[0] green:s.blend[1] blue:s.blend[2] alpha:s.blend[3]];
    }
}

} // namespace tegra_gpu::metal::impl
