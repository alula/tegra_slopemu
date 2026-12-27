/*
 * Tegra X1 GM20B GPU core: the Metal renderer's render targets (TargetCache): color and depth targets by
 * id, made, uploaded to, read, copied and cleared; spare textures, layer arrays, depth words; presenting.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

TargetCache::~TargetCache()
{
    for (id<MTLTexture> t : spare_words_) {
        [t release];
    }
    for (id<MTLTexture> t : pending_words_) {
        [t release];
    }
    for (auto &[tid, t] : targets_) {
        release_target(t, false);
    }
    for (const SpareTarget &sp : spare_targets_) {
        for (auto &[k, v] : sp.views) {
            [v release];
        }
        [sp.words release];
        [sp.texture release];
    }
    for (LayerArray &a : spare_runs_) {
        release_run(a, false);
    }
    for (auto &[k, l] : layered_) {
        for (auto &[f, v] : l.views) {
            [v release];
        }
        [l.texture release];
    }
    for (auto &[k, dt] : depth_targets_) {
        [dt.texture release];
        [dt.ms release];
        [dt.ms_later release];
        [dt.x_bytes release];
    }
}

void TargetCache::release_target(Target &t, bool deferred)
{
    if (t.array && t.run && deferred) {
        /* (As a spare target's: commands that use them come before those of the next one there.) */
        LayerArray::Layer &kept = layer_arrays_.at(uintptr_t(t.array)).kept[t.layer];
        kept = { std::exchange(t.texture, nil), std::exchange(t.words, nil), std::exchange(t.views, {}) };
    }
    for (auto &[k, v] : t.views) {
        deferred ? renderer_.retire(v) : [v release];
    }
    t.views.clear();
    deferred ? renderer_.retire(t.words) : [t.words release];
    t.words = nil;
    deferred ? renderer_.retire(t.texture) : [t.texture release];
    t.texture = nil;
    deferred ? renderer_.retire(t.ms) : [t.ms release];
    deferred ? renderer_.retire(t.ms_later) : [t.ms_later release];
    t.ms = t.ms_later = nil;
    if (t.array) {
        release_layer(t, deferred);
    }
    if (t.chain) {
        leave_chain(t, deferred);
    }
}

DepthTarget *TargetCache::get_depth_target(uint64_t key, uint32_t width, uint32_t height,
                                           uint32_t format, uint64_t layout, bool filled)
{
    const auto fmt = depth_target_format(format);
    if (!fmt || width == 0 || height == 0 || std::max(width, height) > kMaxTextureSize) {
        return nullptr;
    }
    DepthTarget &dt = depth_targets_[key];
    dt.last_use = frames_shown_;
    /* Its layout changed alone (a target of the cache's, made with none): kept. */
    if (!dt.texture || dt.format != format || dt.width != width || dt.height != height) {
        id<MTLTexture> old = dt.texture;
        const bool keep = old && dt.format == format && layout && dt.layout == layout;
        const uint32_t keep_width = std::min(width, dt.width), keep_height = std::min(height, dt.height);
        MTLTextureDescriptor *desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt->pixel_format
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        dt.texture = filled && !keep ? spare_target(fmt->pixel_format, desc.usage, width, height) : nil;
        if (!dt.texture) {
            dt.texture = [device_ newTextureWithDescriptor:desc];
        }
        if (dt.x_bytes && !(keep && width == dt.width && height == dt.height)) {
            renderer_.retire(dt.x_bytes);
            dt.x_bytes = nil;
        }
        dt.format = format;
        dt.pixel_format = fmt->pixel_format;
        dt.has_depth = fmt->has_depth;
        dt.has_stencil = fmt->has_stencil;
        dt.width = width;
        dt.height = height;
        dt.layout = layout;
        dt.generation = ++depth_generation_;
        {
            std::lock_guard lock(renderer_.res_mutex_);
            depth_res_[key] = dt.texture && dt.has_depth;
        }
        if (keep) {
            renderer_.end_pass();
            renderer_.rec([old, tex = dt.texture, keep_width, keep_height](EncCtx &x) {
                id<MTLBlitCommandEncoder> blit = x.blit();
                [blit copyFromTexture:old
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(keep_width, keep_height, 1)
                            toTexture:tex
                     destinationSlice:0
                     destinationLevel:0
                    destinationOrigin:MTLOriginMake(0, 0, 0)];
            });
        }
        renderer_.retire(old);
    }
    return &dt;
}

bool TargetCache::supports_target(uint32_t format) const
{
    return render_target_format(format).has_value() || depth_target_format(format).has_value();
}

uint32_t TargetCache::target_pixel_format(uint32_t format) const
{
    const auto fmt = render_target_format(format);
    return fmt ? uint32_t(fmt->pixel_format) : 0;
}

uint32_t TargetCache::zeta_bytes(uint32_t format)
{
    const auto packed = pack_depth(format, 1.0f, 0);
    return packed ? packed->bytes_per_pixel : 0;
}

bool TargetCache::depth_is_words(uint32_t format)
{
    return format == 0x0a || format == 0x13; /* 32-bit float, 16-bit unorm */
}

id<MTLTexture> TargetCache::depth_words(uint32_t format, uint32_t width, uint32_t height)
{
    const uint32_t bpp = zeta_bytes(format);
    const MTLPixelFormat pf = bpp == 1   ? MTLPixelFormatR8Uint
                              : bpp == 2 ? MTLPixelFormatR16Uint
                              : bpp == 4 ? MTLPixelFormatR32Uint
                                         : MTLPixelFormatRG32Uint;
    for (auto it = spare_words_.begin(); it != spare_words_.end(); ++it) {
        id<MTLTexture> t = *it;
        if (t.pixelFormat == pf && t.width == width && t.height == height) {
            spare_words_bytes_ -= words_bytes(t);
            spare_words_.erase(it);
            return t;
        }
    }
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                    width:width
                                                                                   height:height
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [device_ newTextureWithDescriptor:desc];
}

uint64_t TargetCache::words_bytes(id<MTLTexture> t)
{
    const MTLPixelFormat pf = t.pixelFormat;
    const uint64_t bpp = pf == MTLPixelFormatR8Uint    ? 1
                         : pf == MTLPixelFormatR16Uint ? 2
                         : pf == MTLPixelFormatR32Uint ? 4
                                                       : 8;
    return uint64_t(t.width) * t.height * bpp;
}

void TargetCache::retire_words(id<MTLTexture> words)
{
    if (words) {
        pending_words_.push_back(words);
    }
}

void TargetCache::spare_words(id<MTLTexture> words)
{
    spare_words_.push_back(words);
    spare_words_bytes_ += words_bytes(words);
    while (spare_words_bytes_ > kSpareWordsBytes) {
        spare_words_bytes_ -= words_bytes(spare_words_.front());
        [spare_words_.front() release];
        spare_words_.erase(spare_words_.begin());
    }
}

static MTLBlitOption depth_option(const DepthConvert &d)
{
    return d.has_stencil ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;
}

static MTLBlitOption stencil_option(const DepthConvert &d)
{
    return d.has_depth ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionNone;
}

static void encode_depth_kernel(id<MTLComputeCommandEncoder> enc, const DepthConvert &d)
{
    [enc setComputePipelineState:d.pso];
    const uint32_t params[4] = { d.format, d.width, d.height, 0 };
    [enc setBytes:params length:sizeof(params) atIndex:0];
    [enc setBuffer:d.buf offset:0 atIndex:1];
    [enc setBuffer:d.buf offset:0 atIndex:2];
    [enc setBuffer:d.buf offset:d.stencil_at atIndex:3];
    [enc setTexture:d.words atIndex:0];
    [enc dispatchThreads:MTLSizeMake(d.width, d.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

/* depth_pack's buffer from the multisample copy (kDepthMslSource depth_samples). */
static void encode_depth_samples(id<MTLComputeCommandEncoder> enc, const DepthConvert &d)
{
    const struct {
        uint32_t width, height, shift[2], d16, pad;
    } params = { d.width, d.height, { d.ms_x, d.ms_y }, d.depth_bpp == 2, 0 };
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    id<MTLTexture> later = d.ms_later ? d.ms_later : d.ms;
    const auto run = [&](id<MTLComputePipelineState> pso) {
        [enc setComputePipelineState:pso];
        [enc dispatchThreads:MTLSizeMake(d.width, d.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    };
    if (d.has_depth) {
        [enc setBuffer:d.buf offset:0 atIndex:1];
        [enc setBuffer:d.buf offset:0 atIndex:2];
        [enc setTexture:d.ms atIndex:0];
        [enc setTexture:later atIndex:1];
        run(d.depth_samples);
    }
    if (d.x_bytes) {
        [enc setBuffer:d.buf offset:d.stencil_at atIndex:1];
        [enc setBuffer:d.x_bytes offset:0 atIndex:2];
        run(d.byte_samples);
    } else if (d.has_stencil && !d.has_depth) {
        [enc setBuffer:d.buf offset:d.stencil_at atIndex:1];
        [enc setTexture:d.ms atIndex:0];
        [enc setTexture:later atIndex:1];
        run(d.stencil_samples);
    }
}

void TargetCache::encode_depth_packs(PassEncoders &x, const std::vector<DepthConvert> &packs)
{
    for (const DepthConvert &d : packs) {
        id<MTLBlitCommandEncoder> blit = x.blit();
        const MTLSize size = MTLSizeMake(d.width, d.height, 1);
        const uint64_t texels = uint64_t(d.width) * d.height;
        if (d.ms) {
            if (d.texture) {
                const uint32_t w = d.width >> d.ms_x, h = d.height >> d.ms_y;
                [blit copyFromTexture:d.texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(w, h, 1) toBuffer:d.x_bytes destinationOffset:0
               destinationBytesPerRow:w destinationBytesPerImage:uint64_t(w) * h options:stencil_option(d)];
            } else if (d.format == 0x15 && !d.x_bytes) {
                [blit fillBuffer:d.buf range:NSMakeRange(d.stencil_at, texels) value:0];
            }
            continue;
        }
        if (d.has_depth) {
            [blit copyFromTexture:d.texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, d.above, 0)
                       sourceSize:size toBuffer:d.buf destinationOffset:0
           destinationBytesPerRow:d.width * d.depth_bpp destinationBytesPerImage:texels * d.depth_bpp
                          options:depth_option(d)];
        }
        if (d.has_stencil) {
            [blit copyFromTexture:d.texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, d.above, 0)
                       sourceSize:size toBuffer:d.buf destinationOffset:d.stencil_at
           destinationBytesPerRow:d.width destinationBytesPerImage:texels
                          options:stencil_option(d)];
        }
        if (d.x_bytes) {
            [blit copyFromBuffer:d.x_bytes sourceOffset:uint64_t(d.above) * d.width toBuffer:d.buf
              destinationOffset:d.stencil_at size:texels];
        } else if (d.format == 0x15) {
            [blit fillBuffer:d.buf range:NSMakeRange(d.stencil_at, texels) value:0];
        }
    }
    for (const DepthConvert &d : packs) {
        if (d.ms) {
            encode_depth_samples(x.compute(), d);
        }
        encode_depth_kernel(x.compute(), d);
    }
}

void TargetCache::encode_depth_unpacks(PassEncoders &x, const std::vector<DepthConvert> &unpacks)
{
    for (const DepthConvert &d : unpacks) {
        encode_depth_kernel(x.compute(), d);
    }
    for (const DepthConvert &d : unpacks) {
        id<MTLBlitCommandEncoder> blit = x.blit();
        const MTLSize size = MTLSizeMake(d.width, d.height, 1);
        const uint64_t texels = uint64_t(d.width) * d.height;
        if (d.x_bytes) {
            [blit copyFromBuffer:d.buf sourceOffset:d.stencil_at toBuffer:d.x_bytes destinationOffset:0 size:texels];
        }
        if (!d.texture) {
            continue; /* (upload_samples goes on from the buffer) */
        }
        if (d.has_depth) {
            [blit copyFromBuffer:d.buf sourceOffset:0 sourceBytesPerRow:d.width * d.depth_bpp
             sourceBytesPerImage:texels * d.depth_bpp sourceSize:size toTexture:d.texture
                destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                         options:depth_option(d)];
        }
        if (d.has_stencil) {
            [blit copyFromBuffer:d.buf sourceOffset:d.stencil_at sourceBytesPerRow:d.width
             sourceBytesPerImage:texels sourceSize:size toTexture:d.texture
                destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                         options:stencil_option(d)];
        }
    }
}

void TargetCache::depth_convert(DepthTarget &dt, id<MTLTexture> words, bool pack, uint32_t above)
{
    id<MTLComputePipelineState> pso = renderer_.fixed_.depth_pipeline(pack ? FixedPipelines::kDepthPack
                                                                           : FixedPipelines::kDepthUnpack);
    if (!pso || !words || !dt.texture) {
        return;
    }
    const uint32_t w = dt.width, h = pack ? uint32_t([words height]) : dt.height, format = dt.format;
    const uint32_t depth_bpp = dt.pixel_format == MTLPixelFormatDepth16Unorm ? 2 : 4;
    const uint64_t stencil_at = (uint64_t(w) * h * depth_bpp + 255) & ~uint64_t(255);
    id<MTLBuffer> buf = pool_.acquire_shared(stencil_at + uint64_t(w) * h);
    renderer_.pending_bufs_.push_back(buf);
    /* X8Z24's X bytes: kept from the unpack, put back by the pack (0 if never unpacked). */
    const bool x_bytes = format == 0x15;
    if (x_bytes && !pack && !dt.x_bytes) {
        dt.x_bytes = [device_ newBufferWithLength:uint64_t(w) * dt.height options:MTLResourceStorageModePrivate];
    }
    renderer_.ensure_cmd();
    renderer_.hold_depth({ pso, words, dt.texture, buf, x_bytes ? dt.x_bytes : nil, w, h, format, depth_bpp, stencil_at,
                           dt.has_depth, dt.has_stencil, above },
                         pack);
    if (!pack) {
        dt.generation = ++depth_generation_; /* copies of it are stale */
    }
}

id<MTLTexture> TargetCache::depth_sample_words(DepthTarget &dt, uint32_t ms_x, uint32_t ms_y)
{
    FixedPipelines &fixed = renderer_.fixed_;
    DepthConvert d{};
    d.pso = fixed.depth_pipeline(FixedPipelines::kDepthPack);
    d.depth_samples = fixed.depth_pipeline(FixedPipelines::kDepthSamples);
    d.stencil_samples = fixed.depth_pipeline(FixedPipelines::kStencilSamples);
    d.byte_samples = fixed.depth_pipeline(FixedPipelines::kByteSamples);
    if (!dt.ms || dt.ms_generation != dt.generation ||
        (dt.ms_later ? 2 : 1) * dt.ms.sampleCount != (1u << (ms_x + ms_y)) || !d.pso || !d.depth_samples ||
        !d.stencil_samples || !d.byte_samples) {
        return nil;
    }
    d.ms = dt.ms;
    d.ms_later = dt.ms_later;
    d.ms_x = ms_x;
    d.ms_y = ms_y;
    d.width = dt.width << ms_x;
    d.height = dt.height << ms_y;
    d.format = dt.format;
    d.has_depth = dt.has_depth;
    d.has_stencil = dt.has_stencil;
    d.depth_bpp = dt.pixel_format == MTLPixelFormatDepth16Unorm ? 2 : 4;
    const uint64_t texels = uint64_t(d.width) * d.height;
    d.stencil_at = (texels * d.depth_bpp + 255) & ~uint64_t(255);
    d.buf = pool_.acquire_shared(d.stencil_at + texels);
    renderer_.pending_bufs_.push_back(d.buf);
    if (dt.format == 0x15) {
        d.x_bytes = dt.x_bytes;
    } else if (dt.has_depth && dt.has_stencil) {
        /* Sample 0's stencil for all: a view of the copy's stencil would want a usage that all its passes pay for. */
        d.texture = dt.texture;
        d.x_bytes = pool_.acquire_shared(uint64_t(dt.width) * dt.height);
        renderer_.pending_bufs_.push_back(d.x_bytes);
    }
    d.words = depth_words(dt.format, d.width, d.height);
    renderer_.ensure_cmd();
    renderer_.hold_depth(d, true);
    return d.words;
}

id<MTLTexture> TargetCache::upload_dest(uint64_t target_id, uint32_t format, const Surface &surface, uint32_t &bpr,
                                        bool words)
{
    const uint32_t w = surface.host_width(), h = surface.host_height();
    if (depth_target_format(format)) {
        /* All of it set (from the words, or by the caller: upload_target): a spare texture will do. */
        DepthTarget *dt = get_depth_target(target_id, w, h, format, 0, true);
        if (!dt) {
            return nil;
        }
        dt->cached = true;
        bpr = w * zeta_bytes(format);
        return !words ? nil : depth_is_words(format) ? dt->texture : depth_words(format, w, h);
    }
    upload_target(target_id, format, surface, nullptr);
    bpr = w * rt_format_bytes(format);
    return targets_[target_id].texture;
}

id<MTLTexture> *TargetCache::kept_words(uint64_t target_id, id<MTLTexture> dest)
{
    auto it = targets_.find(target_id);
    return it != targets_.end() && it->second.texture == dest ? &it->second.words : nullptr;
}

void TargetCache::end_upload(uint64_t target_id, id<MTLTexture> dest)
{
    auto it = depth_targets_.find(target_id);
    if (it == depth_targets_.end()) {
        return;
    }
    if (dest != it->second.texture) {
        depth_convert(it->second, dest, false);
        retire_words(dest);
    } else {
        /* As depth_convert, counted too: batches end where they would with one. */
        renderer_.ensure_cmd();
        it->second.generation = ++depth_generation_;
    }
}

void TargetCache::upload_samples(uint64_t target_id, const Surface &surface, id<MTLBuffer> raw, uint64_t offset,
                                 uint64_t size)
{
    const uint32_t samples = 1u << (surface.ms_x + surface.ms_y);
    const uint32_t in_pass = std::min(samples, MetalRenderer::kMetalSamples);
    if (samples == 1 || samples > 2 * MetalRenderer::kMetalSamples || ![device_ supportsTextureSampleCount:in_pass]) {
        return;
    }
    FixedPipelines &fixed = renderer_.fixed_;
    Surface s = surface; /* (one of @surface's texels for each sample) */
    s.ms_x = s.ms_y = 0;
    const uint32_t wide[4] = { surface.ms_x, surface.ms_y, 0, 0 };
    if (auto it = targets_.find(target_id); it != targets_.end() && it->second.texture) {
        Target &t = it->second;
        const uint32_t kind = FixedPipelines::kMsLoadColor +
                              (!t.is_integer ? 0 : signed_integer(t.pixel_format) ? 2 : 1);
        if (s.width != t.width << surface.ms_x || s.height != t.height << surface.ms_y ||
            !fixed.ms_supported(t.pixel_format, in_pass) || !renderer_.make_ms(t, samples)) {
            return;
        }
        id<MTLRenderPipelineState> pso = fixed.ms_copy_pipeline(t.pixel_format, in_pass, kind);
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixel_format
                                                                                        width:s.width
                                                                                       height:s.height
                                                                                    mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
        id<MTLTexture> src = pso ? [device_ newTextureWithDescriptor:desc] : nil;
        if (!src) {
            return;
        }
        const uint32_t bpr = s.width * s.bytes_per_pixel;
        renderer_.ensure_cmd();
        renderer_.upload_surface(s, 1, raw, offset, size, size, src, bpr, bpr * s.height);
        /* Its texture resolved, as passes end (end_pass); integers: sample 0, as it is. */
        id<MTLRenderPipelineState> average = t.ms_later && !t.is_integer
                                                 ? fixed.ms_copy_pipeline(t.pixel_format, 1, 11) : nil;
        renderer_.rec([pso, src, to = t.ms, later = t.ms_later, wide, average,
                       pixels = t.is_integer ? nil : t.texture](EncCtx &x) {
            for (id<MTLTexture> dst : { to, later }) {
                if (!dst) {
                    break;
                }
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = dst;
                rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (pixels && !later) {
                    rpd.colorAttachments[0].resolveTexture = pixels;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                }
                id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
                [enc setRenderPipelineState:pso];
                [enc setFragmentTexture:src atIndex:0];
                const uint32_t p[4] = { wide[0], wide[1], dst == later ? 4u : 0u, 0 };
                [enc setFragmentBytes:p length:sizeof(p) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc endEncoding];
            }
            if (average) {
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = pixels;
                rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
                [enc setRenderPipelineState:average];
                [enc setFragmentTexture:to atIndex:0];
                [enc setFragmentTexture:later atIndex:1];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc endEncoding];
            }
        });
        renderer_.retire(src);
        t.ms_generation = t.generation;
        return;
    }
    auto it = depth_targets_.find(target_id);
    if (it == depth_targets_.end() || !it->second.texture) {
        return;
    }
    DepthTarget &dt = it->second;
    const uint32_t kind = FixedPipelines::kMsLoadDepth + (dt.has_depth ? dt.has_stencil : 2);
    if (s.width != dt.width << surface.ms_x || s.height != dt.height << surface.ms_y ||
        !fixed.ms_supported(dt.pixel_format, in_pass) || !renderer_.make_ms(dt, samples)) {
        return;
    }
    id<MTLRenderPipelineState> pso = fixed.ms_copy_pipeline(dt.pixel_format, in_pass, kind);
    id<MTLDepthStencilState> state = fixed.depth_clear_state(dt.has_depth, dt.has_stencil);
    DepthConvert d{};
    d.pso = fixed.depth_pipeline(FixedPipelines::kDepthUnpack);
    if (!pso || !state || !d.pso) {
        return;
    }
    d.width = s.width;
    d.height = s.height;
    d.format = dt.format;
    d.has_depth = dt.has_depth;
    d.has_stencil = dt.has_stencil;
    d.depth_bpp = dt.pixel_format == MTLPixelFormatDepth16Unorm ? 2 : 4;
    const uint64_t texels = uint64_t(d.width) * d.height;
    d.stencil_at = (texels * d.depth_bpp + 255) & ~uint64_t(255);
    d.buf = pool_.acquire_shared(d.stencil_at + texels);
    renderer_.pending_bufs_.push_back(d.buf);
    d.words = depth_words(dt.format, d.width, d.height);
    const uint32_t bpr = d.width * zeta_bytes(dt.format);
    renderer_.ensure_cmd();
    renderer_.upload_surface(s, 1, raw, offset, size, size, d.words, bpr, bpr * d.height);
    renderer_.hold_depth(d, false);
    renderer_.rec([pso, state, d, to = dt.ms, later = dt.ms_later, wide](EncCtx &x) {
        for (id<MTLTexture> dst : { to, later }) {
            if (!dst) {
                break;
            }
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            if (d.has_depth) {
                rpd.depthAttachment.texture = dst;
                rpd.depthAttachment.loadAction = MTLLoadActionDontCare;
                rpd.depthAttachment.storeAction = MTLStoreActionStore;
            }
            if (d.has_stencil) {
                rpd.stencilAttachment.texture = dst;
                rpd.stencilAttachment.loadAction = MTLLoadActionDontCare;
                rpd.stencilAttachment.storeAction = MTLStoreActionStore;
            }
            id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
            [enc setRenderPipelineState:pso];
            [enc setDepthStencilState:state];
            const uint32_t p[4] = { wide[0], wide[1], dst == later ? 4u : 0u, d.width << 1 | (d.depth_bpp == 2) };
            [enc setFragmentBytes:p length:sizeof(p) atIndex:0];
            [enc setFragmentBuffer:d.buf offset:0 atIndex:1];
            [enc setFragmentBuffer:d.buf offset:0 atIndex:2];
            [enc setFragmentBuffer:d.buf offset:d.stencil_at atIndex:3];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
    });
    retire_words(d.words);
    dt.ms_generation = dt.generation;
}

void TargetCache::upload_target(uint64_t target_id, uint32_t format, const Surface &surface,
                                const std::vector<uint8_t> *raw)
{
    @autoreleasepool {
        if (depth_target_format(format)) {
            uint32_t bpr = 0;
            /* No words to unpack when there are none (the caller sets it all). */
            id<MTLTexture> dest = upload_dest(target_id, format, surface, bpr, raw && !raw->empty());
            if (dest && raw && !raw->empty()) {
                UmaSlice raw_slice = pool_.stage_shared(raw->data(), raw->size());
                renderer_.ensure_cmd();
                renderer_.upload_surface(surface, 1, raw_slice.buffer, raw_slice.offset, raw->size(), raw->size(), dest,
                                         bpr, bpr * surface.host_height());
                renderer_.pending_slices_.push_back(raw_slice);
                end_upload(target_id, dest);
                upload_samples(target_id, surface, raw_slice.buffer, raw_slice.offset, raw->size());
                renderer_.maybe_flush_batch();
            } else {
                [dest release];
            }
            return;
        }
        const auto fmt = render_target_format(format);
        if (!fmt) {
            return;
        }
        const uint32_t w = surface.host_width(), h = surface.host_height(); /* a pixel's samples as one */
        Target &t = targets_[target_id];
        t.generation = ++depth_generation_;
        t.newest = 0; /* (all of it replaced) */
        if (!t.texture || t.format != format || t.width != w || t.height != h) {
            release_target(t);
            /* (without sRGB: whether an image is found as a target with it or made without may be up to the pace) */
            const uint64_t where[] = { surface.address, surface.z, uint64_t(without_srgb(fmt->pixel_format)) };
            t.place = hash_bytes(where, sizeof(where));
            const MTLTextureUsage usage = target_usage(fmt->pixel_format, open_at(t.place, w, h));
            t.texture = layer_target(t, fmt->pixel_format, rt_format_bytes(format), surface, w, h);
            if (!t.texture) {
                t.texture = run_layer(target_id, t, fmt->pixel_format, rt_format_bytes(format), surface, w, h);
            }
            if (!t.texture) {
                t.texture = spare_target(fmt->pixel_format, usage, w, h, &t);
            }
            if (!t.texture) {
                MTLTextureDescriptor *desc =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt->pixel_format
                                                                       width:w
                                                                      height:h
                                                                   mipmapped:NO];
                desc.storageMode = MTLStorageModePrivate;
                desc.usage = usage;
                t.texture = [device_ newTextureWithDescriptor:desc];
            }
            t.format = format;
            t.pixel_format = fmt->pixel_format;
            t.is_integer = fmt->is_integer;
            t.width = w;
            t.height = h;
            std::lock_guard lock(renderer_.res_mutex_);
            if (t.texture) {
                target_res_[target_id] = { t.pixel_format, rt_format_bytes(format) };
            } else {
                target_res_.erase(target_id);
            }
        }
        if (raw && !raw->empty() && upload_in_pass(t, surface, rt_format_bytes(format), raw->data(), raw->size())) {
            return;
        }
        if (raw && !raw->empty()) {
            UmaSlice raw_slice = pool_.stage_shared(raw->data(), raw->size());
            const uint32_t bpr = w * rt_format_bytes(format);
            renderer_.ensure_cmd();
            renderer_.upload_surface(surface, 1, raw_slice.buffer, raw_slice.offset, raw->size(), raw->size(),
                                     t.texture, bpr, bpr * h, 0, 0, &t.words);
            upload_samples(target_id, surface, raw_slice.buffer, raw_slice.offset, raw->size());
            renderer_.pending_slices_.push_back(raw_slice);
            renderer_.maybe_flush_batch();
        }
    }
}

bool TargetCache::read_target(uint64_t target_id, const Surface &surface, std::vector<uint8_t> &raw)
{
    bool ok;
    std::vector<uint8_t> *raws[1] = { &raw };
    read_targets(1, &target_id, &surface, raws, &ok);
    return ok;
}

void TargetCache::read_targets(size_t n, const uint64_t *ids, const Surface *surfaces,
                               std::vector<uint8_t> *const *raws, bool *ok)
{
    renderer_.readbacks_.finish_reads(
        renderer_.readbacks_.read_targets_async(n, ids, surfaces, raws, ok, nullptr, nullptr, nullptr, 0));
}

bool TargetCache::present_target(uint64_t target_id, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                 uint32_t transform,
                                 uint32_t layer, void (*fn)(void *, void *, uint32_t, uint32_t), void *ctx)
{
    if (renderer_.pass_log()) {
        std::fprintf(stderr, "present %llu: draw %llu\n", (unsigned long long)frames_shown_ + 1,
                     (unsigned long long)renderer_.draw_serial_);
    }
    if (++frames_shown_ % 60 == 0) {
        renderer_.texture_cache_.evict_depth();
    }
    auto it = targets_.find(target_id);
    if (it == targets_.end() || !it->second.texture || x + w > it->second.width || y + h > it->second.height) {
        return false;
    }
    settle(it->second);
    const MTLPixelFormat pf = it->second.pixel_format;
    const MTLPixelFormat shown = pf == MTLPixelFormatRGBA8Unorm_sRGB   ? MTLPixelFormatRGBA8Unorm
                                 : pf == MTLPixelFormatBGRA8Unorm_sRGB ? MTLPixelFormatBGRA8Unorm
                                                                       : pf;
    if (shown != MTLPixelFormatRGBA8Unorm && shown != MTLPixelFormatBGRA8Unorm && shown != MTLPixelFormatRGB10A2Unorm) {
        return false;
    }
    if (layer >= TEGRA_GPU_PRESENT_LAYERS) {
        layer = TEGRA_GPU_PRESENT_LAYERS - 1;
    }
    /* As the layer has it (a flip shows all its windows again): not copied again, once that copy is made. */
    ShownLayer &now = shown_[layer];
    const std::array<uint64_t, 6> what{ target_id, it->second.generation, x, y, w, h };
    if (now.done && now.what == what && now.done->load(std::memory_order_acquire)) {
        fn(ctx, now.view, transform, layer);
        return true;
    }
    PresentTexture &p = present_[layer][present_next_[layer]++ % kPresentRing];
    if (!p.texture || p.width != w || p.height != h || p.format != pf) {
        renderer_.retire(p.view);
        renderer_.retire(p.texture);
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h
                                                                                 mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead; /* (a view without sRGB needs no more, and more costs its compression) */
        d.storageMode = MTLStorageModePrivate;
        p.texture = [device_ newTextureWithDescriptor:d];
        p.view = [p.texture newTextureViewWithPixelFormat:shown];
        p.width = w;
        p.height = h;
        p.format = pf;
    }
    renderer_.ensure_cmd();
    id<MTLTexture> src = it->second.texture, dst = p.texture, view = p.view;
    now = { what, view, std::make_shared<std::atomic<bool>>(false) };
    renderer_.rec([src, dst, view, x, y, w, h, transform, layer, fn, ctx, done = now.done](EncCtx &e) {
        id<MTLCommandBuffer> cmd = e.cmd();
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(x, y, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:dst destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [view retain];
        const std::shared_ptr<std::atomic<bool>> made = done; /* (the block's own) */
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> ended) {
            fn(ctx, view, transform, layer);
            /* (after: what shows it again comes later; not one that failed, which is copied again) */
            made->store(ended.status == MTLCommandBufferStatusCompleted, std::memory_order_release);
            [view release];
        }];
    });
    return true;
}

/* @raw to @to, but the bytes @pieces go over. */
static void copy_between(const std::vector<uint8_t> &raw, const std::vector<ReadPiece> &pieces, uint8_t *to)
{
    std::vector<std::pair<uint64_t, uint64_t>> covered;
    covered.reserve(pieces.size());
    for (const ReadPiece &piece : pieces) {
        covered.push_back({ piece.to, piece.to + piece.size });
    }
    std::sort(covered.begin(), covered.end());
    uint64_t at = 0;
    for (const auto &[c0, c1] : covered) {
        if (c0 > at) {
            std::memcpy(to + at, raw.data() + at, c0 - at);
        }
        at = std::max(at, c1);
    }
    if (at < raw.size()) {
        std::memcpy(to + at, raw.data() + at, raw.size() - at);
    }
}

bool TargetCache::upload_target_over_reads(uint64_t target_id, uint32_t format, const Surface &surface,
                                           const std::vector<uint8_t> &raw, uint64_t size,
                                           const std::vector<ReadPiece> &pieces)
{
    @autoreleasepool {
        /* All there, and copies of whole words, or nothing. */
        for (const ReadPiece &piece : pieces) {
            AsyncRead *r = nullptr;
            const ReadBuf *src = renderer_.readbacks_.read_buffer(piece.ticket, piece.index, r);
            if (!src || piece.from + piece.size > src->size || piece.to + piece.size > size ||
                (piece.from | piece.to | piece.size) & 3) {
                return false;
            }
        }
        uint32_t bpr = 0;
        id<MTLTexture> dest = upload_dest(target_id, format, surface, bpr);
        if (!dest) {
            return false;
        }
        /*
         * In a layered pass, not ending it (upload_in_pass): memory alone, if no piece is over the target's
         * own bytes. With pieces, after their reads on the GPU, whether or not they are done here (that depends on
         * how fast the GPU went, and where passes end changes a few pixels: flush_at_pass_change).
         */
        if (renderer_.pass_layers_ && pieces.empty() && !raw.empty() &&
            upload_in_pass(target_id, format, surface, raw.data(), raw.size())) {
            return true;
        }
        /*
         * Of @raw only what no piece goes over (none of it without @raw): the rest is not set here, the GPU does. A
         * large target drawn where others were is nearly all theirs.
         */
        UmaSlice slice = pool_.stage_unset(size);
        if (slice.buffer && !raw.empty()) {
            copy_between(raw, pieces, static_cast<uint8_t *>([slice.buffer contents]) + slice.offset);
        }
        if (!slice.buffer) {
            if (depth_target_format(format) && !depth_is_words(format)) {
                retire_words(dest);
            }
            return false;
        }
        renderer_.ensure_cmd();
        /* After the reads on the same queue: their buffers then have what they brought. */
        renderer_.copy_pieces(pieces, slice.buffer, slice.offset);
        renderer_.upload_surface(surface, 1, slice.buffer, slice.offset, size, size, dest, bpr,
                                 bpr * surface.host_height(), 0, 0, kept_words(target_id, dest));
        end_upload(target_id, dest);
        upload_samples(target_id, surface, slice.buffer, slice.offset, size);
        renderer_.pending_slices_.push_back(slice);
        renderer_.maybe_flush_batch();
        return true;
    }
}

bool TargetCache::upload_volume_over_reads(const TextureData &t, const ReadBytes &raw,
                                           const std::vector<ReadPiece> &pieces,
                                           const std::vector<TextureVolumeLevel> &levels)
{
    @autoreleasepool {
        if (!t.volume || levels.size() != 1 + t.mips.size() || !renderer_.detiler_.valid()) {
            return false;
        }
        /* All there, and copies of whole words, or nothing. */
        for (const ReadPiece &piece : pieces) {
            AsyncRead *r = nullptr;
            const ReadBuf *src = renderer_.readbacks_.read_buffer(piece.ticket, piece.index, r);
            if (!src || piece.from + piece.size > src->size || piece.to + piece.size > raw.size() ||
                (piece.from | piece.to | piece.size) & 3) {
                return false;
            }
        }
        /* Rows padded to 16 bytes (within their GOBs: the same blocks), so that each slice starts at a word. */
        std::vector<VolumeLinear> linear;
        std::vector<Surface> surfaces;
        uint64_t bytes = 0;
        for (const TextureVolumeLevel &l : levels) {
            Surface s = l.surface;
            const uint32_t bpr = (s.width * s.bytes_per_pixel + 15) & ~15u;
            s.width = bpr / s.bytes_per_pixel;
            surfaces.push_back(s);
            linear.push_back({ bytes, bpr, bpr * s.height });
            bytes += uint64_t(bpr) * s.height * l.depth;
        }
        UmaSlice slice = pool_.stage_shared(raw.data(), raw.size());
        id<MTLBuffer> lin = pool_.acquire_shared(bytes);
        renderer_.ensure_cmd();
        /* After the reads on the same queue: their buffers then have what they brought. */
        renderer_.copy_pieces(pieces, slice.buffer, slice.offset);
        renderer_.rec([this, levels, surfaces, linear, src = slice.buffer, base = slice.offset, size = raw.size(),
                       lin](EncCtx &x) {
            for (size_t i = 0; i < levels.size(); i++) {
                Surface s = surfaces[i];
                for (uint32_t z = 0; z < levels[i].depth; z++) {
                    s.z = z;
                    const uint64_t from = levels[i].raw_offset + (z >> s.block_depth_log2) * levels[i].slab_bytes;
                    if (from < size) {
                        renderer_.detiler_.detile(x, s, src, base + from, size - from, lin,
                                                  linear[i].offset + uint64_t(z) * linear[i].bpi, linear[i].bpi);
                    }
                }
            }
        });
        renderer_.texture_cache_.upload_texture(t, lin, &linear);
        renderer_.pending_slices_.push_back(slice);
        renderer_.pending_bufs_.push_back(lin);
        renderer_.maybe_flush_batch();
        return true;
    }
}

bool TargetCache::upload_target_from_read(uint64_t target_id, uint32_t format, const Surface &surface,
                                          uint64_t ticket, size_t index, uint64_t offset, uint64_t size)
{
    @autoreleasepool {
        for (AsyncRead &r : renderer_.readbacks_.async_reads_) {
            if (r.ticket != ticket) {
                continue;
            }
            for (const ReadBuf &b : r.bufs) {
                if (b.index != index || offset + size > b.size) {
                    continue;
                }
                uint32_t bpr = 0;
                id<MTLTexture> dest = upload_dest(target_id, format, surface, bpr);
                if (!dest) {
                    return false;
                }
                /*
                 * Always after the read, on the GPU: not from its bytes here into a layered pass still
                 * open (upload_in_pass) when it happens to be done, as whether it is depends on how fast the
                 * GPU went, and where passes end changes a few pixels (flush_at_pass_change).
                 */
                renderer_.ensure_cmd();
                /* After the read on the same queue: the buffer then has what it brought. */
                renderer_.upload_surface(surface, 1, b.buf, b.base + offset, size, size, dest, bpr,
                                         bpr * surface.host_height(), 0, 0, kept_words(target_id, dest));
                end_upload(target_id, dest);
                upload_samples(target_id, surface, b.buf, b.base + offset, size);
                r.user = renderer_.batch_;
                renderer_.readbacks_.publish_read(r);
                return true;
            }
            return false;
        }
        return false;
    }
}

void TargetCache::clear_target(uint64_t target_id, const TargetClear &c)
{
    @autoreleasepool {
        auto it = targets_.find(target_id);
        if (it == targets_.end() || !it->second.texture) {
            return;
        }
        Target &t = it->second;
        const bool ms_current = t.ms && t.ms_generation == t.generation;
        t.generation = ++depth_generation_;
        const bool full = (c.x0 == 0 && c.y0 == 0 && c.x1 >= t.width && c.y1 >= t.height &&
                           (c.color_mask & 0xf) == 0xf);
        t.newest = full ? 0 : t.newest;
        settle(t);
        t.cleared = full ? renderer_.pass_serial_ : ~0ull;
        const bool is_signed = t.is_integer && signed_integer(t.pixel_format);
        NSString *fs_name = !t.is_integer ? @"clear_fs" : is_signed ? @"clear_int_fs" : @"clear_uint_fs";
        id<MTLRenderPipelineState> pso =
            full ? nil : renderer_.fixed_.clear_pipeline(t.pixel_format, c.color_mask, fs_name);
        id<MTLRenderPipelineState> ms_pso =
            full || !ms_current ? nil : renderer_.fixed_.clear_pipeline(t.pixel_format, c.color_mask, fs_name,
                                                                        uint32_t(t.ms.sampleCount));
        /* For the shader as it is (float, uint or int), and for Metal's whole clear. */
        std::array<uint32_t, 4> value;
        MTLClearColor whole_value = MTLClearColorMake(c.color[0], c.color[1], c.color[2], c.color[3]);
        if (t.is_integer) {
            std::copy_n(c.raw, 4, value.begin());   /* (clear_integer_stored) */
            const auto number = [&](size_t i) { return is_signed ? double(int32_t(value[i])) : double(value[i]); };
            whole_value = MTLClearColorMake(number(0), number(1), number(2), number(3));
        } else {
            std::memcpy(value.data(), c.color, sizeof(value));
        }
        /*
         * The multisample copy cleared too, if all of it is or it is of the target as it was: it is then of the target
         * as it is.
         */
        id<MTLTexture> ms = (full || ms_pso) && t.ms && t.ms.width == t.width && t.ms.height == t.height ? t.ms : nil;
        if (ms) {
            t.ms_generation = t.generation;
        }
        renderer_.ensure_cmd();
        renderer_.rec([tex = t.texture, width = t.width, height = t.height, c, full, pso, ms_pso, ms,
                       later = ms ? t.ms_later : nil, value, whole_value, is_integer = t.is_integer](EncCtx &x) {
            if (full && (!ms || is_integer || later)) { /* (Metal resolves no integers: each cleared by itself) */
                EncCtx::Clear whole;
                whole.texture = tex;
                whole.color = true;
                whole.value = whole_value;
                x.clear(whole);
                if (ms) {
                    whole.texture = ms;
                    x.clear(whole);
                }
                if (later) {
                    whole.texture = later;
                    x.clear(whole);
                }
                return;
            }
            if (full) {
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = ms;
                rpd.colorAttachments[0].resolveTexture = tex;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                rpd.colorAttachments[0].clearColor = whole_value;
                [[x.cmd() renderCommandEncoderWithDescriptor:rpd] endEncoding];
                return;
            }
            if (!pso) {
                return;
            }
            const uint32_t sx = std::min(c.x0, width), sy = std::min(c.y0, height);
            const uint32_t sw = std::min(c.x1, width) - sx, sh = std::min(c.y1, height) - sy;
            if (sw == 0 || sh == 0) {
                return;
            }
            for (id<MTLTexture> dst : { tex, ms, later }) {
                if (!dst) {
                    continue;
                }
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = dst;
                rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
                [enc setRenderPipelineState:dst == tex ? pso : ms_pso];
                [enc setScissorRect:{ sx, sy, sw, sh }];
                [enc setFragmentBytes:value.data() length:sizeof(value) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc endEncoding];
            }
        });
        renderer_.maybe_flush_batch();
    }
}

bool TargetCache::copy_target(uint64_t src, uint64_t dst, uint32_t sx, uint32_t sy, uint32_t dx, uint32_t dy,
                              uint32_t w, uint32_t h)
{
    auto s = targets_.find(src), d = targets_.find(dst);
    if (src == dst || s == targets_.end() || d == targets_.end() || !s->second.texture || !d->second.texture ||
        s->second.pixel_format != d->second.pixel_format || !w || !h || sx + w > s->second.width ||
        sy + h > s->second.height || dx + w > d->second.width || dy + h > d->second.height) {
        return false;
    }
    Target &t = d->second;
    settle(s->second);
    settle(t);
    t.generation = ++depth_generation_; /* its multisample copy, if any, no longer of it */
    renderer_.ensure_cmd();
    renderer_.rec([from = s->second.texture, to = t.texture, sx, sy, dx, dy, w, h](EncCtx &x) {
        id<MTLBlitCommandEncoder> enc = x.blit();
        [enc copyFromTexture:from
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:MTLOriginMake(sx, sy, 0)
                  sourceSize:MTLSizeMake(w, h, 1)
                   toTexture:to
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:MTLOriginMake(dx, dy, 0)];
    });
    renderer_.maybe_flush_batch();
    return true;
}

bool TargetCache::blit_target(uint64_t src, uint64_t dst, const TargetBlit &b)
{
    @autoreleasepool {
        auto s = targets_.find(src), d = targets_.find(dst);
        if (src == dst || s == targets_.end() || d == targets_.end() || !s->second.texture || !d->second.texture) {
            return false;
        }
        Target &t = d->second;
        id<MTLRenderPipelineState> pso = renderer_.fixed_.blit_pipeline(s->second.format, t.format, b.filter);
        if (!pso) {
            return false;
        }
        settle(s->second);
        settle(t);
        t.generation = ++depth_generation_; /* its multisample copy, if any, no longer of it */
        const bool whole = b.x0 == 0 && b.y0 == 0 && b.x1 >= t.width && b.y1 >= t.height;
        const uint32_t kind = FixedPipelines::blit_kind(s->second.format, t.format, b.filter);
        renderer_.ensure_cmd();
        renderer_.rec([from = s->second.texture, to = t.texture, pso, b, kind, whole,
                       rect = MTLScissorRect{ b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0 }](EncCtx &x) {
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = to;
            rpd.colorAttachments[0].loadAction = whole ? MTLLoadActionDontCare : MTLLoadActionLoad;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
            [enc setRenderPipelineState:pso];
            [enc setScissorRect:rect];
            [enc setFragmentTexture:from atIndex:0];
            [enc setFragmentBytes:&b length:sizeof(b) atIndex:0];
            [enc setFragmentBytes:&kind length:sizeof(kind) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        });
        renderer_.maybe_flush_batch();
        return true;
    }
}

int TargetCache::depth_format(uint32_t format) const
{
    const auto fmt = depth_target_format(format);
    return fmt ? fmt->has_depth : -1;
}

/*
 * A ZF32 clear stores the value's bits as they are (depth_probe: -0, past 1, negative, NaN, inf); Metal's clears and
 * depth writes clamp to [0, 1]: those values copied in after, from a buffer of them (of a single-sample target: its
 * multisample copy keeps Metal's).
 */
bool TargetCache::clear_depth_target(const DepthClear &clear)
{
    const bool raw = clear.clear_depth && (clear.format == 0x0a || clear.format == 0x19) &&
                     !(clear.depth >= 0.0f && clear.depth <= 1.0f && !std::signbit(clear.depth));
    if (!clear_depth_metal(clear)) {
        return false;
    }
    if (!raw) {
        return true;
    }
    @autoreleasepool {
        DepthTarget *dt = get_depth_target(clear.key, clear.width, clear.height, clear.format, clear.layout);
        if (!dt || !dt->texture || !dt->has_depth) {
            return true;
        }
        /*
         * The multisample copy cannot have it (no copy from a buffer into one). All of the target cleared, that copy is
         * let go, until a multisampled draw makes it from the texture again; else the clear stays Metal's.
         */
        if (dt->ms && dt->ms_generation == dt->generation) {
            if (clear.x0 || clear.y0 || clear.x1 < dt->width || clear.y1 < dt->height ||
                (dt->has_stencil && !clear.clear_stencil)) {
                return true;
            }
            dt->ms_generation = 0;
        }
        const uint32_t sx = std::min(clear.x0, dt->width), sy = std::min(clear.y0, dt->height);
        const uint32_t sw = std::min(clear.x1, dt->width) - sx, sh = std::min(clear.y1, dt->height) - sy;
        if (sw == 0 || sh == 0) {
            return true;
        }
        id<MTLBuffer> values = [device_ newBufferWithLength:size_t(sw) * sh * 4 options:MTLResourceStorageModeShared];
        if (!values) {
            return true;
        }
        uint32_t bits;
        std::memcpy(&bits, &clear.depth, sizeof(bits));
        std::fill_n(static_cast<uint32_t *>(values.contents), size_t(sw) * sh, bits);
        renderer_.ensure_cmd();
        renderer_.rec([tex = dt->texture, values, sx, sy, sw, sh, stencil = dt->has_stencil](EncCtx &x) {
            id<MTLBlitCommandEncoder> enc = x.blit();
            [enc copyFromBuffer:values
                       sourceOffset:0
                  sourceBytesPerRow:sw * 4
                sourceBytesPerImage:size_t(sw) * sh * 4
                         sourceSize:MTLSizeMake(sw, sh, 1)
                          toTexture:tex
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(sx, sy, 0)
                            options:stencil ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone];
        });
        renderer_.retire(values);
        renderer_.maybe_flush_batch();
        return true;
    }
}

bool TargetCache::clear_depth_metal(const DepthClear &clear)
{
    @autoreleasepool {
        /*
         * The step the hardware stores. Into Depth16Unorm Metal stores k / 65535 as k - 1 at half the steps
         * (it does not round up to k): so a quarter step above, which either way stores k.
         */
        DepthClear c = clear;
        c.depth = clear_depth_stored(c.format, c.depth);
        if (c.format == 0x13 && c.depth > 0.0f && c.depth < 1.0f) {
            c.depth += 0.25f / 65535.0f;
        }
        /*
         * A float in [0, 1] (NaN as 0): a pass descriptor may have no other clearDepth, and a triangle at another
         * depth is clipped away.
         */
        c.depth = c.depth >= 0.0f ? std::min(c.depth, 1.0f) : 0.0f;
        DepthTarget *dt = get_depth_target(c.key, c.width, c.height, c.format, c.layout);
        if (!dt || !dt->texture) {
            return false;
        }
        const bool ms_current = dt->ms && dt->ms_generation == dt->generation;
        const uint64_t before = std::exchange(dt->generation, ++depth_generation_);
        /*
         * Part of it (a smaller image in a larger target, with dynamic resolution; a viewport of a
         * split screen): drawn over that part only, the rest kept.
         */
        const bool full = c.x0 == 0 && c.y0 == 0 && c.x1 >= dt->width && c.y1 >= dt->height;
        if (!full) {
            const bool depth = c.clear_depth && dt->has_depth, stencil = c.clear_stencil && dt->has_stencil;
            id<MTLRenderPipelineState> pso = renderer_.fixed_.depth_clear_pipeline(dt->pixel_format, dt->has_depth,
                                                                                   dt->has_stencil);
            id<MTLDepthStencilState> state = renderer_.fixed_.depth_clear_state(depth, stencil);
            if (!pso || !state) {
                return false;
            }
            const uint32_t sx = std::min(c.x0, dt->width), sy = std::min(c.y0, dt->height);
            const uint32_t sw = std::min(c.x1, dt->width) - sx, sh = std::min(c.y1, dt->height) - sy;
            if (sw == 0 || sh == 0 || (!depth && !stencil)) {
                dt->generation = before; /* (nothing written) */
                return true;
            }
            /* The multisample copy cleared too, if of the target as it was. */
            id<MTLRenderPipelineState> ms_pso =
                ms_current ? renderer_.fixed_.depth_clear_pipeline(dt->pixel_format, dt->has_depth, dt->has_stencil,
                                                                   uint32_t(dt->ms.sampleCount))
                           : nil;
            if (ms_pso) {
                dt->ms_generation = dt->generation;
            }
            renderer_.ensure_cmd();
            renderer_.rec([tex = dt->texture, ms = ms_pso ? dt->ms : nil, later = ms_pso ? dt->ms_later : nil,
                           has_depth = dt->has_depth, has_stencil = dt->has_stencil, c, pso, ms_pso, state, sx, sy, sw,
                           sh](EncCtx &x) {
                for (id<MTLTexture> dst : { tex, ms, later }) {
                    if (!dst) {
                        continue;
                    }
                    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    if (has_depth) {
                        rpd.depthAttachment.texture = dst;
                        rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                        rpd.depthAttachment.storeAction = MTLStoreActionStore;
                    }
                    if (has_stencil) {
                        rpd.stencilAttachment.texture = dst;
                        rpd.stencilAttachment.loadAction = MTLLoadActionLoad;
                        rpd.stencilAttachment.storeAction = MTLStoreActionStore;
                    }
                    id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
                    [enc setRenderPipelineState:dst == tex ? pso : ms_pso];
                    [enc setDepthStencilState:state];
                    [enc setStencilReferenceValue:c.stencil];
                    [enc setScissorRect:{ sx, sy, sw, sh }];
                    const float depth_value = c.depth;
                    [enc setVertexBytes:&depth_value length:sizeof(depth_value) atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [enc endEncoding];
                }
            });
            renderer_.maybe_flush_batch();
            return true;
        }
        /*
         * The multisample copy cleared too, if of the target as it was, or all of it is cleared: it is then
         * of the target as it is.
         */
        id<MTLTexture> ms = dt->ms && dt->ms.width == dt->width && dt->ms.height == dt->height &&
                                    (ms_current || ((c.clear_depth || !dt->has_depth) &&
                                                    (c.clear_stencil || !dt->has_stencil)))
                                ? dt->ms
                                : nil;
        if (ms) {
            dt->ms_generation = dt->generation;
        }
        renderer_.ensure_cmd();
        renderer_.rec([tex = dt->texture, has_depth = dt->has_depth, has_stencil = dt->has_stencil, c, ms,
                       later = ms ? dt->ms_later : nil](EncCtx &x) {
            if (!ms || later) {
                EncCtx::Clear whole;
                whole.texture = tex;
                whole.has_depth = has_depth;
                whole.has_stencil = has_stencil;
                whole.depth = has_depth && c.clear_depth;
                whole.stencil = has_stencil && c.clear_stencil;
                whole.depth_value = c.depth;
                whole.stencil_value = c.stencil;
                x.clear(whole);
                for (id<MTLTexture> t : { later ? ms : nil, later }) {
                    if (t) {
                        whole.texture = t;
                        x.clear(whole);
                    }
                }
                return;
            }
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            const MTLStoreAction store = ms ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionStore;
            if (has_depth) {
                rpd.depthAttachment.texture = ms ? ms : tex;
                rpd.depthAttachment.resolveTexture = ms ? tex : nil;
                rpd.depthAttachment.loadAction = c.clear_depth ? MTLLoadActionClear : MTLLoadActionLoad;
                rpd.depthAttachment.storeAction = store;
                rpd.depthAttachment.clearDepth = c.depth;
            }
            if (has_stencil) {
                rpd.stencilAttachment.texture = ms ? ms : tex;
                rpd.stencilAttachment.resolveTexture = ms ? tex : nil;
                rpd.stencilAttachment.loadAction = c.clear_stencil ? MTLLoadActionClear : MTLLoadActionLoad;
                rpd.stencilAttachment.storeAction = store;
                rpd.stencilAttachment.clearStencil = c.stencil;
            }
            [[x.cmd() renderCommandEncoderWithDescriptor:rpd] endEncoding];
        });
        renderer_.maybe_flush_batch();
        return true;
    }
}

id<MTLTexture> TargetCache::layer_target(Target &t, MTLPixelFormat pixel_format, uint32_t bpp, const Surface &surface,
                                         uint32_t w, uint32_t h)
{
    if (surface.pitch_linear || surface.block_depth_log2 == 0) {
        return nil;
    }
    const uint32_t step = 512u << surface.block_height_log2; /* a slice's GOBs in a block (pieces_in) */
    const uint32_t slices = 1u << std::min(surface.block_depth_log2, 5u);
    if (uint64_t(w) * h * bpp * slices > kMaxLayerArrayBytes) {
        return nil;
    }
    ArrayTail &tail = array_tail_;
    id<MTLTexture> array = nil;
    uint32_t layer = 0;
    const bool next_slice = (surface.z == 0 && tail.z == 0 && surface.address == tail.address + tail.step) ||
                            (surface.z == tail.z + 1 && surface.address == tail.address);
    if (tail.array && next_slice && tail.step == step && tail.array.pixelFormat == pixel_format &&
        tail.array.width == w && tail.array.height == h && tail.layer + 1 < tail.array.arrayLength &&
        !layer_arrays_[uintptr_t(tail.array)].taken[tail.layer + 1]) {
        array = tail.array;
        layer = tail.layer + 1;
    } else {
        array = new_layers(pixel_format, w, h, slices);
        if (!array) {
            return nil;
        }
        layer_arrays_[uintptr_t(array)] = { array, std::vector<bool>(slices), 0, false, {} };
    }
    id<MTLTexture> view = [array newTextureViewWithPixelFormat:pixel_format
                                                   textureType:MTLTextureType2D
                                                        levels:NSMakeRange(0, 1)
                                                        slices:NSMakeRange(layer, 1)];
    LayerArray &a = layer_arrays_[uintptr_t(array)];
    if (!view) {
        if (a.used == 0) {
            [array release];
            layer_arrays_.erase(uintptr_t(array));
        }
        return nil;
    }
    a.taken[layer] = true;
    a.used++;
    t.array = array;
    t.layer = layer;
    tail = { array, layer, surface.address, surface.z, step };
    return view;
}

id<MTLTexture> TargetCache::new_layers(MTLPixelFormat pixel_format, uint32_t w, uint32_t h, uint32_t layers)
{
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixel_format
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = layers;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = target_usage(pixel_format, true); /* (open: a layer cannot be opened by itself) */
    return [device_ newTextureWithDescriptor:desc];
}

id<MTLTexture> TargetCache::run_layer(uint64_t target_id, Target &t, MTLPixelFormat pixel_format, uint32_t bpp,
                                      const Surface &surface, uint32_t w, uint32_t h)
{
    const uint64_t step = surface.layer_step.bytes;
    if (!step || surface.pitch_linear || surface.block_depth_log2 || surface.ms_x || surface.ms_y ||
        uint64_t(w) * h * bpp * kRunLayers > kMaxRunBytes) {
        return nil;
    }
    const auto first = [&](uint64_t address) {
        const uint64_t key[] = { address, step, uint64_t(pixel_format), uint64_t(w) << 32 | h };
        return hash_bytes(key, sizeof(key));
    };
    auto at = std::find_if(run_tails_.begin(), run_tails_.end(), [&](const RunTail &r) {
        return surface.address == r.address + step && r.step == step && r.pixel_format == pixel_format &&
               r.width == w && r.height == h;
    });
    const bool next = at != run_tails_.end();
    const RunTail last = next ? *at : RunTail{};
    std::rotate(run_tails_.begin(), next ? at : run_tails_.end() - 1, next ? at + 1 : run_tails_.end());
    RunTail &tail = run_tails_[0];
    tail = { surface.address, step, pixel_format, w, h, target_id, nil, 0 };
    const bool found = next && !last.array;
    if (found) {
        if (runs_.size() >= kMaxRuns) {
            runs_.clear();
        }
        runs_.insert(first(last.address));
    } else if (!next && !runs_.count(first(surface.address))) {
        return nil;
    }
    id<MTLTexture> array = nil;
    uint32_t layer = 0;
    if (next && last.array && last.layer + 1 < kRunLayers &&
        !layer_arrays_.at(uintptr_t(last.array)).taken[last.layer + 1]) {
        array = last.array;
        layer = last.layer + 1;
    } else if (!(array = run_array(pixel_format, w, h))) {
        return nil;
    }
    id<MTLTexture> texture = take_layer(t, array, found ? 1 : layer);
    if (!texture) {
        release_layer(t, true);
        return nil;
    }
    tail.array = array;
    tail.layer = t.layer;
    /* Its first target, drawn before it was seen to be one: moved into it, once (they often stay for good). */
    const auto it = found ? targets_.find(last.target) : targets_.end();
    if (it != targets_.end() && it->second.texture && !it->second.array && !it->second.chain &&
        it->second.pixel_format == pixel_format && it->second.width == w && it->second.height == h) {
        Target &f = it->second;
        const Target old = f;
        f.words = nil;
        f.views.clear();
        if (id<MTLTexture> to = take_layer(f, array, 0)) {
            renderer_.ensure_cmd();
            renderer_.end_pass();
            renderer_.rec([from = old.texture, to](EncCtx &x) { [x.blit() copyFromTexture:from toTexture:to]; });
            f.texture = to;
            /* (Its contents, and so its generation, stay; what was made of the old texture goes with it.) */
            for (auto &[k, v] : old.views) {
                renderer_.retire(v);
            }
            renderer_.retire(old.words);
            renderer_.retire(old.texture);
        } else {
            release_layer(f, true);
            f.words = old.words;
            f.views = old.views;
        }
    }
    return texture;
}

id<MTLTexture> TargetCache::run_array(MTLPixelFormat pixel_format, uint32_t w, uint32_t h)
{
    LayerArray a;
    for (size_t i = spare_runs_.size(); i-- > 0 && !a.texture;) {
        id<MTLTexture> tex = spare_runs_[i].texture;
        if (tex.pixelFormat == pixel_format && tex.width == w && tex.height == h) {
            a = std::move(spare_runs_[i]);
            spare_runs_.erase(spare_runs_.begin() + i);
        }
    }
    if (!a.texture) {
        a = { new_layers(pixel_format, w, h, kRunLayers), std::vector<bool>(kRunLayers), 0, true, {} };
        a.kept.resize(kRunLayers);
    }
    id<MTLTexture> array = a.texture;
    if (array) {
        layer_arrays_[uintptr_t(array)] = std::move(a);
    }
    return array;
}

id<MTLTexture> TargetCache::take_layer(Target &t, id<MTLTexture> array, uint32_t layer)
{
    LayerArray &a = layer_arrays_.at(uintptr_t(array));
    LayerArray::Layer kept = std::exchange(a.kept[layer], {});
    if (!kept.texture) {
        kept.texture = [array newTextureViewWithPixelFormat:array.pixelFormat
                                                textureType:MTLTextureType2D
                                                     levels:NSMakeRange(0, 1)
                                                     slices:NSMakeRange(layer, 1)];
    }
    a.taken[layer] = true;
    a.used++;
    t.array = array;
    t.layer = layer;
    t.run = true;
    t.words = kept.words;
    t.views = std::move(kept.views);
    return kept.texture;
}

void TargetCache::release_run(LayerArray &a, bool deferred)
{
    const auto let_go = [&](id<MTLTexture> tex) { deferred ? renderer_.retire(tex) : [tex release]; };
    for (LayerArray::Layer &l : a.kept) {
        for (auto &[k, v] : l.views) {
            let_go(v);
        }
        let_go(l.words);
        let_go(l.texture);
    }
    a.kept.clear();
    let_go(std::exchange(a.texture, nil));
}

bool TargetCache::upload_in_pass(uint64_t target_id, uint32_t format, const Surface &s, const uint8_t *raw,
                                 size_t raw_size)
{
    if (depth_target_format(format) || !renderer_.pass_layers_) {
        return false;
    }
    auto it = targets_.find(target_id);
    return it != targets_.end() && it->second.texture &&
           upload_in_pass(it->second, s, rt_format_bytes(format), raw, raw_size);
}

bool TargetCache::upload_in_pass(const Target &t, const Surface &s, uint32_t bpp, const uint8_t *raw, size_t raw_size)
{
    /* (Not of a run: 2D targets' uploads come either from memory or from a read on the GPU, by how fast it went.) */
    if (!t.array || t.run || !renderer_.pass_open_ || !renderer_.pass_layers_ ||
        renderer_.pass_color_array_[0] != t.array || renderer_.pass_depth_ || renderer_.pass_stencil_ || s.ms_x ||
        s.ms_y || s.pitch_linear || !renderer_.fixed_.layer_uploads()) {
        return false;
    }
    for (uint32_t i = 1; i < kNumRenderTargets; i++) {
        if (renderer_.pass_color_[i]) {
            return false;
        }
    }
    renderer_.pass_serial_++; /* not what feedback copies were made of (FeedbackCopy::pass) */
    renderer_.pass_barriers_ = ~0ull; /* (nor what an image of it would load: images_behind) */
    const MTLPixelFormat fmt = t.texture.pixelFormat;
    NSString *fs_name = FixedPipelines::layer_upload_fragment(fmt);
    if (!fs_name) {
        return false;
    }
    id<MTLRenderPipelineState> pso = renderer_.fixed_.layer_upload_pipeline(fmt, fs_name);
    if (!pso) {
        return false;
    }
    const uint32_t w = t.width, h = t.height, row = w * bpp;
    uint64_t begin, end;
    s.row_span(row, 0, h, begin, end);
    if (end - begin != raw_size) {
        return false;
    }
    const NSUInteger align = std::max<NSUInteger>([device_ minimumLinearTextureAlignmentForPixelFormat:fmt], 1);
    const uint32_t bpr = uint32_t((row + align - 1) / align * align);
    std::vector<uint8_t> lin(size_t(bpr) * h);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t xb = 0; xb < row;) {
            const uint32_t n = std::min(s.run_bytes(xb), row - xb);
            const uint64_t at = s.offset_bytes(xb, y) - begin;
            if (at + n > raw_size) {
                return false;
            }
            std::memcpy(&lin[size_t(y) * bpr + xb], &raw[at], n);
            xb += n;
        }
    }
    UmaSlice slice = pool_.stage_shared(lin.data(), lin.size());
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> src = [slice.buffer newTextureWithDescriptor:d offset:slice.offset bytesPerRow:bpr];
    renderer_.pending_slices_.push_back(slice);
    if (!src) {
        return false;
    }
    const uint32_t layer = t.layer;
    renderer_.last_visibility_counting_ = false;
    renderer_.rec([pso, src, layer, w, h, vis = renderer_.pass_visibility_ != nil](EncCtx &x) {
        id<MTLRenderCommandEncoder> enc = x.pass;
        if (vis) {
            [enc setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
        }
        [enc setRenderPipelineState:pso];
        [enc setCullMode:MTLCullModeNone];
        [enc setTriangleFillMode:MTLTriangleFillModeFill];
        [enc setViewport:{ 0, 0, double(w), double(h), 0, 1 }];
        [enc setScissorRect:{ 0, 0, w, h }];
        [enc setVertexBytes:&layer length:sizeof(layer) atIndex:Shader::Backend::MSL::kStateBufferIndex];
        [enc setFragmentTexture:src atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        x.state.forget();
    });
    renderer_.retire(src);
    return true;
}

void TargetCache::release_layer(Target &t, bool deferred)
{
    auto it = layer_arrays_.find(uintptr_t(t.array));
    t.array = nil;
    t.run = false;
    if (it == layer_arrays_.end()) {
        return;
    }
    LayerArray &a = it->second;
    a.taken[t.layer] = false;
    if (--a.used == 0) {
        if (a.run) {
            for (RunTail &r : run_tails_) {
                r = r.array == a.texture ? RunTail{} : r;
            }
            if (deferred) {
                spare_runs_.push_back(std::move(a));
                if (spare_runs_.size() > kMaxSpareRuns) {
                    release_run(spare_runs_.front(), true);
                    spare_runs_.pop_front();
                }
            } else {
                release_run(a, false);
            }
            layer_arrays_.erase(it);
            return;
        }
        if (array_tail_.array == a.texture) {
            array_tail_ = {};
        }
        deferred ? renderer_.retire(a.texture) : [a.texture release];
        layer_arrays_.erase(it);
    }
}

void TargetCache::leave_chain(Target &t, bool deferred)
{
    auto it = chains_.find(uintptr_t(std::exchange(t.chain, nil)));
    if (it == chains_.end() || --it->second.used) {
        return;
    }
    for (auto &[k, v] : it->second.views) {
        deferred ? renderer_.retire(v) : [v release];
    }
    deferred ? renderer_.retire(it->second.texture) : [it->second.texture release];
    chains_.erase(it);
}

void TargetCache::drop_target(uint64_t target_id)
{
    if (auto d = depth_targets_.find(target_id); d != depth_targets_.end()) {
        /* Its texture kept as a color target's is (no color format is a depth one). */
        renderer_.texture_cache_.drop_depth_views(d->second.texture);
        keep_spare(d->second.texture);
        renderer_.retire(d->second.texture);
        renderer_.retire(d->second.ms);
        renderer_.retire(d->second.ms_later);
        renderer_.retire(d->second.x_bytes);
        depth_targets_.erase(d);
        std::lock_guard lock(renderer_.res_mutex_);
        depth_res_.erase(target_id);
        return;
    }
    auto it = targets_.find(target_id);
    if (it != targets_.end()) {
        /* Command buffers that still use it hold it. Its texture is kept for the next target like it. */
        Target &t = it->second;
        if (!t.array && !t.chain) {
            keep_spare(t.texture, std::exchange(t.words, nil), std::exchange(t.views, {}));
        }
        release_target(t);
        targets_.erase(it);
        std::lock_guard lock(renderer_.res_mutex_);
        target_res_.erase(target_id);
    }
}

MTLTextureUsage TargetCache::target_usage(MTLPixelFormat pixel_format, bool open)
{
    MTLTextureUsage usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    if (open) {
        usage |= MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
        /* Images' atomics are on these (Metal's are on no other format). */
        if (pixel_format == MTLPixelFormatR32Uint || pixel_format == MTLPixelFormatR32Sint) {
            usage |= MTLTextureUsageShaderAtomic;
        }
    }
    return usage;
}

bool TargetCache::open_targets(const std::vector<TextureData> &textures, const std::vector<ImageData> &images)
{
    for (const TextureData &t : textures) {
        const auto it = t.target ? targets_.find(t.target) : targets_.end();
        if (it != targets_.end() && it->second.texture) {
            settle(it->second);
            const MTLPixelFormat own = it->second.pixel_format;
            if (compress_ && apart(own, sampled_as(own, texture_mtl_format(t.format.host)).format) &&
                !is_open(it->second.texture) && !open_target(it->second)) {
                return false;
            }
        }
    }
    for (const ImageData &img : images) {
        const auto it = img.target ? targets_.find(img.target) : targets_.end();
        const auto fmt = render_target_format(img.format);
        if (it != targets_.end() && it->second.texture) {
            settle(it->second);
        }
        if (it != targets_.end() && it->second.texture && fmt && compress_ &&
            (img.written || img.atomic || apart(it->second.pixel_format, fmt->pixel_format)) &&
            !is_open(it->second.texture) && !open_target(it->second)) {
            return false;
        }
        if (!img.parts.empty() && !open_parts(img.parts, img.kind == ImageData::k3D, true)) {
            return false;
        }
    }
    for (const TextureData &t : textures) {
        if (!t.parts.empty() && !layered_.empty() && !open_parts(t.parts, t.volume, false)) {
            return false;
        }
    }
    return true;
}

bool TargetCache::fits(const LayeredImage &l, const Target &t)
{
    return l.texel_bytes == rt_format_bytes(t.format) && l.texture.width == t.width && l.texture.height == t.height;
}

bool TargetCache::open_parts(const std::vector<uint64_t> &parts, bool volume, bool make)
{
    const auto first = targets_.find(parts[0]);
    const LayeredImage *l = find_layered(parts, volume);
    if (first == targets_.end() || !first->second.texture || (!l && !make)) {
        return true;
    }
    l = l && fits(*l, first->second) ? l : nullptr;
    const MTLPixelFormat format = l ? l->texture.pixelFormat : first->second.pixel_format;
    for (size_t i = 0; i < parts.size(); i++) {
        const auto t = targets_.find(parts[i]);
        if (t != targets_.end() && t->second.texture && t->second.pixel_format != format &&
            !(l && l->parts[i].second == t->second.generation) && !is_open(t->second.texture) &&
            !open_target(t->second)) {
            return false;
        }
    }
    return true;
}

id<MTLTexture> TargetCache::view_as(id<MTLTexture> texture, TargetViews &views, MTLPixelFormat format)
{
    if (format == texture.pixelFormat) {
        return texture;
    }
    const uint64_t key = uint64_t(format) << 16 | 1u << 15; /* apart from texture_of's */
    auto v = views.find(key);
    if (v == views.end()) {
        v = views.emplace(key, [texture newTextureViewWithPixelFormat:format]).first;
    }
    return v->second;
}

TargetCache::Layer TargetCache::layer_of(Target &t, MTLPixelFormat format)
{
    if (!t.newest) {
        return { view_as(t.texture, t.views, format) };
    }
    LayeredImage &l = layered_.at(t.newest);
    return layer_of(view_as(l.texture, l.views, format), l.volume, t.newest_layer);
}

void TargetCache::settle_newest(Target &t)
{
    renderer_.ensure_cmd();
    renderer_.end_pass();
    renderer_.rec([from = layer_of(t, t.pixel_format), to = Layer{ t.texture }, w = t.width, h = t.height](EncCtx &x) {
        from.copy(x.blit(), to, 0, w, h);
    });
    t.newest = 0; /* (its generation stays: both have it) */
}

LayeredImage *TargetCache::find_layered(const std::vector<uint64_t> &parts, bool volume)
{
    const auto it = layered_.find(layered_key(parts, volume));
    return it != layered_.end() ? &it->second : nullptr;
}

LayeredImage *TargetCache::layered_image(const std::vector<uint64_t> &parts, bool volume, bool make)
{
    if (layered_.empty() && !make) {
        return nullptr;
    }
    const uint64_t key = layered_key(parts, volume);
    auto it = layered_.find(key);
    if (it == layered_.end() && !make) {
        return nullptr;
    }
    std::vector<Target *> targets;
    for (const uint64_t id : parts) {
        const auto t = targets_.find(id);
        if (t == targets_.end() || !t->second.texture ||
            (!targets.empty() && (t->second.width != targets[0]->width || t->second.height != targets[0]->height))) {
            return nullptr;
        }
        targets.push_back(&t->second);
    }
    if (it != layered_.end() && !fits(it->second, *targets[0])) {
        release_layered(it->second);
        it = layered_.end();
        if (!make) {
            return nullptr;
        }
    }
    if (it == layered_.end()) {
        LayeredImage made;
        made.key = key;
        made.volume = volume;
        made.texel_bytes = rt_format_bytes(targets[0]->format);
        for (const uint64_t id : parts) {
            made.parts.push_back({ id, 0 });
        }
        const Target &t = *targets[0];
        /* That of one whose targets are gone, if alike (an image's memory may be other things' in between, each frame). */
        const auto gone = std::ranges::find_if(layered_, [&](const auto &k) {
            const LayeredImage &l = k.second;
            return l.volume == volume && l.parts.size() == parts.size() && l.texture.pixelFormat == t.pixel_format &&
                   l.texture.width == t.width && l.texture.height == t.height &&
                   std::ranges::none_of(l.parts, [&](const auto &p) { return targets_.count(p.first); });
        });
        if (gone != layered_.end()) {
            made.texture = [gone->second.texture retain];
            made.views = std::move(gone->second.views);
            gone->second.views.clear();
            release_layered(gone->second);
        } else {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixel_format
                                                                                         width:t.width
                                                                                        height:t.height
                                                                                     mipmapped:NO];
            d.textureType = volume ? MTLTextureType3D : MTLTextureType2DArray;
            d.depth = volume ? parts.size() : 1;
            d.arrayLength = volume ? 1 : parts.size();
            d.storageMode = MTLStorageModePrivate;
            d.usage = target_usage(t.pixel_format, true) & ~MTLTextureUsageRenderTarget;
            made.texture = [device_ newTextureWithDescriptor:d];
        }
        if (!made.texture) {
            return nullptr;
        }
        made.bytes = [made.texture allocatedSize];
        layered_bytes_ += made.bytes;
        /* Room for it: the least recently used go. */
        while (layered_bytes_ > kMaxLayeredBytes && !layered_.empty()) {
            const auto used = [](const auto &k) { return k.second.last_use; };
            LayeredImage &l = std::ranges::min_element(layered_, {}, used)->second;
            if (l.last_use == renderer_.draw_serial_) {
                break;
            }
            release_layered(l);
        }
        it = layered_.emplace(key, std::move(made)).first;
    }
    LayeredImage &l = it->second;
    l.last_use = renderer_.draw_serial_;
    l.last_shown = frames_shown_;
    const MTLPixelFormat format = l.texture.pixelFormat; /* (those of another are open: open_parts) */
    std::vector<std::pair<Layer, Layer>> copies;
    for (uint32_t i = 0; i < targets.size(); i++) {
        if (l.parts[i].second != targets[i]->generation) {
            Target &t = *targets[i];
            l.parts[i].second = t.generation;
            copies.push_back({ layer_of(t, format), layer_of(l.texture, volume, i) });
        }
    }
    if (!copies.empty()) {
        renderer_.ensure_cmd();
        renderer_.end_pass();
        renderer_.rec([copies = std::move(copies), w = targets[0]->width, h = targets[0]->height](EncCtx &x) {
            for (const auto &[from, to] : copies) {
                from.copy(x.blit(), to, 0, w, h);
            }
        });
    }
    return &l;
}

void TargetCache::layered_written(LayeredImage &l)
{
    for (uint32_t i = 0; i < l.parts.size(); i++) {
        Target &t = targets_.at(l.parts[i].first);
        l.parts[i].second = t.generation = ++depth_generation_;
        t.newest = l.key;
        t.newest_layer = i;
    }
}

void TargetCache::release_layered(LayeredImage &l)
{
    for (const auto &[id, generation] : l.parts) {
        const auto t = targets_.find(id);
        if (t != targets_.end() && t->second.newest == l.key) {
            settle_newest(t->second);
        }
    }
    for (auto &[k, v] : l.views) {
        renderer_.retire(v);
    }
    renderer_.retire(l.texture);
    layered_bytes_ -= l.bytes;
    layered_.erase(uint64_t(l.key));
}

void TargetCache::evict_layered(uint64_t idle)
{
    for (auto it = layered_.begin(); it != layered_.end();) {
        LayeredImage &l = (it++)->second;
        if (l.last_shown + idle < frames_shown_) {
            release_layered(l);
        }
    }
}

bool TargetCache::opens_target(uint32_t target_format, const TextureFormat &format) const
{
    const auto own = render_target_format(target_format);
    const MTLPixelFormat viewed = texture_mtl_format(format.host);
    return compress_ && own &&
           apart(own->pixel_format, sampled_as(own->pixel_format, viewed).format);
}

bool TargetCache::open_target(Target &t)
{
    if (open_places_.size() >= kMaxOpenPlaces) {
        open_places_.clear();
    }
    open_places_.insert(t.place);
    /* (Those of a run or a slices' array are open: never here.) */
    Target made;
    const MTLTextureUsage usage = target_usage(t.pixel_format, true);
    made.texture = spare_target(t.pixel_format, usage, t.width, t.height, &made);
    if (!made.texture) {
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixel_format
                                                                                        width:t.width
                                                                                       height:t.height
                                                                                    mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = usage;
        made.texture = [device_ newTextureWithDescriptor:desc];
    }
    if (!made.texture) {
        core_.log_once("gpu: metal: no texture of %ux%u to open a target with", t.width, t.height);
        return false;
    }
    if (renderer_.pass_log()) {
        std::fprintf(stderr, "open %ux%u of format %lu: draw %llu\n", t.width, t.height, (unsigned long)t.pixel_format,
                     (unsigned long long)renderer_.draw_serial_);
    }
    renderer_.ensure_cmd();
    renderer_.end_pass();
    renderer_.rec([from = t.texture, to = made.texture](EncCtx &x) { [x.blit() copyFromTexture:from toTexture:to]; });
    /* Its contents, and so its generation, stay; what was made of the old texture goes with it. */
    if (t.chain) {
        for (auto &[k, v] : t.views) {
            renderer_.retire(v);
        }
        renderer_.retire(t.words);
        leave_chain(t, true);
    } else {
        keep_spare(t.texture, t.words, std::move(t.views));
    }
    renderer_.retire(t.texture);
    t.texture = made.texture;
    t.words = made.words;
    t.views = std::move(made.views);
    return true;
}

void TargetCache::keep_spare(id<MTLTexture> tex, id<MTLTexture> words, TargetViews views)
{
    if (!tex) {
        return;
    }
    spare_targets_.push_back({ [tex retain], words, std::move(views), tex.pixelFormat, tex.usage,
                               uint32_t(tex.width), uint32_t(tex.height), uint64_t([tex allocatedSize]) });
    spare_target_bytes_ += spare_targets_.back().bytes;
    while (spare_targets_.size() > kMaxSpareTargets || spare_target_bytes_ > kMaxSpareTargetBytes) {
        const SpareTarget &sp = spare_targets_.front();
        spare_target_bytes_ -= sp.bytes;
        retire_views(sp);
        renderer_.retire(sp.texture);
        spare_targets_.pop_front();
    }
}

void TargetCache::retire_views(const SpareTarget &sp)
{
    for (auto &[k, v] : sp.views) {
        renderer_.retire(v);
    }
    renderer_.retire(sp.words);
}

id<MTLTexture> TargetCache::spare_target(MTLPixelFormat pixel_format, MTLTextureUsage usage, uint32_t width,
                                         uint32_t height, Target *views_of)
{
    for (size_t i = spare_targets_.size(); i-- > 0;) {
        SpareTarget &sp = spare_targets_[i];
        if (sp.pixel_format == pixel_format && sp.usage == usage && sp.width == width && sp.height == height) {
            id<MTLTexture> tex = sp.texture;
            if (views_of) {
                views_of->words = sp.words;
                views_of->views = std::move(sp.views);
            } else {
                retire_views(sp);
            }
            spare_target_bytes_ -= sp.bytes;
            spare_targets_.erase(spare_targets_.begin() + i);
            return tex;
        }
    }
    return nil;
}

/* Whether a target of @bytes a texel can be viewed as @format: of the same bits, none unpacked, blocks or depth. */
static bool viewed_as(const TextureFormat &format, MTLPixelFormat own, uint32_t bytes)
{
    const MTLPixelFormat fmt = texture_mtl_format(format.host);
    return fmt != MTLPixelFormatInvalid && format.block_width == 1 && format.block_height == 1 && !format.expand &&
           !is_depth_format(format.host) && (fmt == own || format.block_bytes == bytes);
}

int TargetCache::can_sample_made_target(uint32_t target_format, const TextureFormat &format) const
{
    if (depth_target_format(target_format)) {
        return -1;
    }
    const auto rt = render_target_format(target_format);
    return rt && viewed_as(format, rt->pixel_format, rt_format_bytes(target_format));
}

bool TargetCache::can_sample_target(uint64_t target_id, const TextureFormat &format) const
{
    std::lock_guard lock(renderer_.res_mutex_);
    auto it = target_res_.find(target_id);
    return it != target_res_.end() && viewed_as(format, it->second.pixel_format, it->second.bytes);
}

} // namespace tegra_gpu::metal::impl
