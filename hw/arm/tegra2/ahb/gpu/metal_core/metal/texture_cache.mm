/*
 * Tegra X1 GM20B GPU core: the Metal renderer's textures (TextureCache): those draws sample, kept by key
 * and evicted past a budget, made of targets where they are drawn to; depth targets sampled; images staged.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"
#include "../bc_decode.h"

namespace tegra_gpu::metal::impl {

TextureCache::~TextureCache()
{
    for (auto &[k, da] : depth_arrays_) {
        [da.texture release];
    }
    for (auto &[k, c] : textures_) {
        [c.view release];
        [c.texture release];
    }
    for (auto &[k, tex] : buffer_textures_) {
        [tex release];
    }
    for (auto &[v, e] : buffer_views_) {
        [e.texture release];
        [v.buffer release];
    }
    for (auto &[k, e] : coverages_) {
        [e.texture release];
    }
    for (auto &[k, e] : depth_views_) {
        [e.texture release];
    }
    for (const CopyTexture &c : spare_copies_) {
        for (const CopyTexture::View &v : c.views) {
            [v.texture release];
        }
        [c.texture release];
    }
}

/* What Metal's texture of @t is, as the shader has it. */
static MTLTextureType texture_type(const TextureData &t)
{
    return t.volume ? MTLTextureType3D
           : t.cube ? (t.array ? MTLTextureTypeCubeArray : MTLTextureTypeCube)
           : t.array ? MTLTextureType2DArray : MTLTextureType2D;
}

bool TextureCache::has_texture(uint64_t key, uint64_t seq) const
{
    std::lock_guard lock(renderer_.res_mutex_);
    auto it = tex_res_.find(key);
    const bool has =
        it != tex_res_.end() && ((it->second.seq | seq) >> 63 ? it->second.seq == seq : it->second.seq >= seq);
    if (has) {
        it->second.pin = renderer_.pin_gen_;
    }
    return has;
}

bool TextureCache::revalidate_texture(uint64_t key, uint64_t seq, uint64_t hash)
{
    auto it = textures_.find(key);
    if (it == textures_.end() || !hash || it->second.hash != hash) {
        return false;
    }
    if ((it->second.seq | seq) >> 63 && it->second.seq != seq) {
        return false;
    }
    it->second.seq = std::max(it->second.seq, seq);
    std::lock_guard lock(renderer_.res_mutex_);
    TexRes &r = tex_res_[key];
    r.seq = it->second.seq;
    r.pin = renderer_.pin_gen_;
    return true;
}

int TextureCache::draw_depth_target(const DrawInput &in) const
{
    /* As draw() makes it (get_depth_target). */
    const EngineRegs &r = *in.regs;
    if (!in.depth_target.key || !r[kRasterizeEnable] || !(r[kDepthTestEnable] || r[kStencilEnable])) {
        return -1;
    }
    const auto fmt = depth_target_format(in.depth_target.format);
    return fmt && in.depth_target.width && in.depth_target.height && fmt->has_depth;
}

bool TextureCache::has_depth_target(uint64_t key, uint32_t width, uint32_t height) const
{
    (void)width;
    (void)height;
    std::lock_guard lock(renderer_.res_mutex_);
    auto it = target_cache_.depth_res_.find(key);
    return it != target_cache_.depth_res_.end() && it->second;
}

template <typename Map> void TextureCache::make_room(Map &cache, size_t most)
{
    if (cache.size() < most) {
        return;
    }
    for (auto it = cache.begin(); it != cache.end();) {
        if (it->second.last_use == renderer_.draw_serial_) {
            ++it;
        } else {
            renderer_.retire(it->second.texture);
            it = cache.erase(it);
        }
    }
}

void TextureCache::drop_depth_views(id<MTLTexture> tex)
{
    if (!tex) {
        return;
    }
    const uintptr_t key = uintptr_t(tex);
    for (auto it = depth_views_.lower_bound({ key, 0 }); it != depth_views_.end() && it->first.first == key;) {
        renderer_.retire(it->second.texture);
        it = depth_views_.erase(it);
    }
}

id<MTLTexture> TextureCache::depth_swizzled(const TextureData &t, id<MTLTexture> tex)
{
    if (t.compare) {
        return tex;
    }
    const MTLTextureSwizzleChannels swz =
        t.stencil ? stencil_swizzle(t.tic) : texture_swizzle(t.tic, t.format.host);
    const uint32_t channels = uint32_t(swz.red) | uint32_t(swz.green) << 8 | uint32_t(swz.blue) << 16 |
                              uint32_t(swz.alpha) << 24;
    const auto key = std::make_pair(uintptr_t(tex), channels);
    if (auto it = depth_views_.find(key); it != depth_views_.end()) {
        it->second.last_use = renderer_.draw_serial_;
        return it->second.texture;
    }
    make_room(depth_views_, kMaxDepthViews);
    id<MTLTexture> view = [tex newTextureViewWithPixelFormat:tex.pixelFormat
                                                 textureType:tex.textureType
                                                      levels:NSMakeRange(0, tex.mipmapLevelCount)
                                                      slices:NSMakeRange(0, tex.arrayLength *
                                                                                (tex.textureType == MTLTextureTypeCube ||
                                                                                 tex.textureType == MTLTextureTypeCubeArray
                                                                             ? 6
                                                                             : 1))
                                                     swizzle:swz];
    if (!view) {
        return tex;
    }
    depth_views_[key] = { view, renderer_.draw_serial_ };
    return view;
}

id<MTLTexture> TextureCache::texture_of(const TextureData &t)
{
    if (t.buffer) {
        if (buffer_textures_draw_ == renderer_.draw_serial_) {
            for (const auto &[key, tex] : buffer_textures_) {
                if (key == t.key) {
                    return tex;
                }
            }
        }
        return nil;
    }
    if (t.depth_target && t.stencil) {
        auto it = stencil_copies_.find(depth_copy_key(t));
        if (it == stencil_copies_.end()) {
            return nil;
        }
        it->second.last_use = target_cache_.frames_shown_;
        return depth_swizzled(t, it->second.texture);
    }
    if (t.depth_target) {
        auto it = target_cache_.depth_targets_.find(t.depth_target);
        if (it == target_cache_.depth_targets_.end() || !it->second.texture) {
            return nil;
        }
        it->second.last_use = target_cache_.frames_shown_;
        if (!depth_copied(t, it->second)) {
            return depth_swizzled(t, it->second.texture);
        }
        auto a = depth_arrays_.find(depth_copy_key(t));
        if (a == depth_arrays_.end()) {
            return nil;
        }
        a->second.last_use = target_cache_.frames_shown_;
        return depth_swizzled(t, a->second.texture);
    }
    if (!t.target) {
        if (id<MTLTexture> view = chain_view(t)) {
            return view;
        }
        auto it = textures_.find(t.key);
        if (it == textures_.end()) {
            return nil;
        }
        it->second.last_use = renderer_.draw_serial_;
        return it->second.view ? it->second.view : it->second.texture;
    }
    auto it = target_cache_.targets_.find(t.target);
    if (it == target_cache_.targets_.end() || !it->second.texture) {
        return nil;
    }
    return target_view(it->second, t);
}

id<MTLTexture> TextureCache::target_view(Target &target, const TextureData &t)
{
    const MTLPixelFormat fmt = texture_mtl_format(t.format.host);
    uint64_t key = uint64_t(fmt) << 16;
    for (uint32_t c = 0; c < 4; c++) {
        key |= uint64_t(t.tic.swizzle(c) & 7) << (c * 3);
    }
    auto v = target.views.find(key);
    if (v != target.views.end()) {
        return v->second;
    }
    MTLTextureSwizzleChannels swz = MTLTextureSwizzleChannelsMake(
        swizzle_source(t.tic.swizzle(0)), swizzle_source(t.tic.swizzle(1)),
        swizzle_source(t.tic.swizzle(2)), swizzle_source(t.tic.swizzle(3)));
    const SampledAs as = target_cache_.sampled_as(target.pixel_format, fmt);
    check_usage(target.texture, as.format);
    id<MTLTexture> view = [target.texture newTextureViewWithPixelFormat:as.format
                                                            textureType:MTLTextureType2D
                                                                 levels:NSMakeRange(0, 1)
                                                                 slices:NSMakeRange(0, 1)
                                                                swizzle:as.of(swz)];
    target.views.emplace(key, view);
    return view;
}

TextureCache::Attachable TextureCache::attachable_of(const TextureData &t)
{
    Attachable a;
    if (!t.key || t.buffer || (t.depth_target ? t.stencil : !t.target)) {
        return a;
    }
    if (t.depth_target) {
        auto it = target_cache_.depth_targets_.find(t.depth_target);
        if (it == target_cache_.depth_targets_.end() || !it->second.texture || depth_copied(t, it->second)) {
            return a;
        }
        it->second.last_use = target_cache_.frames_shown_;
        a = { depth_swizzled(t, it->second.texture), it->second.texture, 0 };
    } else {
        auto it = target_cache_.targets_.find(t.target);
        if (it == target_cache_.targets_.end() || !it->second.texture) {
            return a;
        }
        const Target &target = it->second;
        a = { target_view(it->second, t), target.root(), target.array && !target.run ? target.layer : 0,
              target.run ? target.array : nil };
    }
#ifdef SWVM_CHECK_ROOTS /* (GPU_BUILD_FLAGS=-DSWVM_CHECK_ROOTS, for tests: as Metal has them) */
    NSUInteger slice = 0;
    const auto color = target_cache_.targets_.find(t.target);
    const bool chained = !t.depth_target && color != target_cache_.targets_.end() &&
                         (color->second.chain || color->second.run);
    if (a.texture && !chained && (MetalRenderer::root_texture(a.texture, &slice) != a.root || slice != a.slice)) {
        std::fprintf(stderr, "gpu: metal: a texture's root is not its target's\n");
        std::abort();
    }
#endif
    return a;
}

id<MTLTexture> TextureCache::sampled(id<MTLTexture> tex) const
{
    auto it = renderer_.feedback_views_.find(uintptr_t(tex));
    return it == renderer_.feedback_views_.end() ? tex : it->second;
}

bool TextureCache::feedback_current(uint64_t pass, uint64_t barriers, const DrawInput &in) const
{
    return renderer_.pass_open_ && pass == renderer_.pass_serial_ && barriers == in.texture_barriers;
}

CopyTexture TextureCache::copy_texture(id<MTLTexture> base)
{
    /* Viewed in other formats only where its source is: Metal compresses no texture made for that. */
    const CopyTexture::Kind kind{ base.textureType, base.pixelFormat, base.width, base.height, base.depth,
                                  base.arrayLength, base.mipmapLevelCount, base.sampleCount,
                                  MTLTextureUsageShaderRead | (base.usage & MTLTextureUsagePixelFormatView) };
    /* The one let go longest ago: the GPU is likeliest done with it. */
    for (auto it = spare_copies_.begin(); it != spare_copies_.end(); ++it) {
        if (it->kind == kind) {
            CopyTexture c = std::move(*it);
            spare_copy_bytes_ -= c.bytes;
            spare_copies_.erase(it);
            return c;
        }
    }
    MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
    d.textureType = kind.type;
    d.pixelFormat = kind.format;
    d.width = kind.width;
    d.height = kind.height;
    d.depth = kind.depth;
    d.arrayLength = kind.layers;
    d.mipmapLevelCount = kind.levels;
    d.sampleCount = kind.samples;
    d.storageMode = MTLStorageModePrivate;
    d.usage = kind.usage;
    CopyTexture c{ kind, [device_ newTextureWithDescriptor:d], {} };
    [d release];
    c.bytes = [c.texture allocatedSize];
    return c;
}

id<MTLTexture> TextureCache::copy_view(CopyTexture &c, id<MTLTexture> tex, NSUInteger slice)
{
    /* (Of what is attached, which has one level: a chain's target is a view of one, its copy has it as level 0.) */
    const CopyTexture::View want{ tex.pixelFormat, tex.textureType, 0, tex.mipmapLevelCount,
                                  slice, tex.arrayLength, tex.swizzle, nil };
    for (const CopyTexture::View &v : c.views) {
        if (v.format == want.format && v.type == want.type && v.level == want.level && v.levels == want.levels &&
            v.slice == want.slice && v.slices == want.slices && v.swizzle.red == want.swizzle.red &&
            v.swizzle.green == want.swizzle.green && v.swizzle.blue == want.swizzle.blue &&
            v.swizzle.alpha == want.swizzle.alpha) {
            return v.texture;
        }
    }
    check_usage(c.texture, want.format);
    id<MTLTexture> made = [c.texture newTextureViewWithPixelFormat:want.format
                                                       textureType:want.type
                                                            levels:NSMakeRange(want.level, want.levels)
                                                            slices:NSMakeRange(want.slice, want.slices)
                                                           swizzle:want.swizzle];
    if (made) {
        c.views.push_back(want);
        c.views.back().texture = made;
    }
    return made;
}

void TextureCache::keep_copy(CopyTexture &&c)
{
    c.last_use = target_cache_.frames_shown_;
    spare_copy_bytes_ += c.bytes;
    spare_copies_.push_back(std::move(c));
    while (spare_copies_.size() > kMaxSpareCopies || spare_copy_bytes_ > kMaxSpareCopyBytes) {
        retire_copy(spare_copies_.front());
        spare_copies_.erase(spare_copies_.begin());
    }
}

void TextureCache::retire_copy(CopyTexture &c)
{
    for (const CopyTexture::View &v : c.views) {
        renderer_.retire(v.texture);
    }
    renderer_.retire(c.texture);
    spare_copy_bytes_ -= c.bytes;
}

void TextureCache::copy_sampled_targets(const DrawInput &in, const PassTargets &pt, const TargetsBefore &before)
{
    /*
     * A part of a draw samples the copies made for the draw's first part (feedback_views_ kept). Dropped before
     * a draw only: retired, they go after what was recorded before.
     */
    if (renderer_.draw_depth_ == 1 && renderer_.feedback_copies_.size() >= MetalRenderer::kMaxFeedbackCopies) {
        /* In the order last taken up (FeedbackCopy::pass): the first taken again (copy_texture) is unused longest. */
        std::vector<uintptr_t> let_go;
        for (const auto &[k, c] : renderer_.feedback_copies_) {
            /* (Not one that is as it is without a barrier since: made again it would have what was drawn since.) */
            if (!feedback_current(c.pass, c.barriers, in)) {
                let_go.push_back(k);
            }
        }
        auto &copies = renderer_.feedback_copies_;
        std::sort(let_go.begin(), let_go.end(),
                  [&](uintptr_t a, uintptr_t b) { return copies.at(a).pass < copies.at(b).pass; });
        for (uintptr_t k : let_go) {
            FeedbackCopy &c = copies.at(k);
            for (auto &[v, views] : c.views) {
                renderer_.retire(views.first);
            }
            renderer_.retire(c.source);
            keep_copy(std::move(c.copy));
            copies.erase(k);
        }
    }
    bool ended = false;
    std::vector<uintptr_t> copied; /* or as if: made now, or their targets not written since */
    std::vector<uintptr_t> carried; /* those of the pass ended here */
    const auto has = [](const std::vector<uintptr_t> &list, id<MTLTexture> base) {
        return std::find(list.begin(), list.end(), uintptr_t(base)) != list.end();
    };
    /* @base's copy, made again unless as it is (FeedbackCopy); null if it cannot be made. */
    const auto copy_of = [&](id<MTLTexture> base, bool depth, uint64_t generation) -> FeedbackCopy * {
        auto it = renderer_.feedback_copies_.find(uintptr_t(base));
        if (it == renderer_.feedback_copies_.end()) {
            CopyTexture copy = copy_texture(base);
            if (!copy.texture) {
                return nullptr;
            }
            it = renderer_.feedback_copies_.emplace(uintptr_t(base), FeedbackCopy{ [base retain], std::move(copy), {} })
                     .first;
        }
        FeedbackCopy &fc = it->second;
        const bool current = (feedback_current(fc.pass, fc.barriers, in) || has(carried, base)) &&
                             (!depth || fc.depth_writes == renderer_.depth_writes_);
        if (current || has(copied, base)) {
            return &fc;
        }
        if (generation && generation == fc.generation) {
            fc.pass = renderer_.pass_serial_; /* (of the pass open; of the next, if the draw begins one) */
        } else {
            if (!ended) {
                for (const auto &[k, c] : renderer_.feedback_copies_) {
                    if (feedback_current(c.pass, c.barriers, in)) {
                        carried.push_back(k);
                    }
                }
                renderer_.end_pass();
                ended = true;
            }
            renderer_.rec([src = base, dst = fc.copy.texture](EncCtx &x) {
                id<MTLBlitCommandEncoder> blit = x.blit();
                [blit copyFromTexture:src toTexture:dst];
            });
            fc.generation = generation;
        }
        copied.push_back(uintptr_t(base));
        fc.barriers = in.texture_barriers;
        fc.depth_writes = renderer_.depth_writes_;
        return &fc;
    };
    for (const TextureData &t : in.textures) {
        /* What it views (a layered target's array): copied whole, @tex a view of its part of the copy. */
        const auto [tex, base, slice, run] = attachable_of(t); /* (a draw in a run's array samples none of it) */
        if (!tex || renderer_.feedback_views_.count(uintptr_t(tex))) {
            continue;
        }
        const bool depth = t.depth_target;
        bool attached = false;
        uint64_t generation = 0;
        for (uint32_t i = 0; i < kNumRenderTargets && !attached && !depth; i++) {
            attached = base == pt.color_root[i] || base == pt.color_resolve[i] || base == pt.color_array[i];
            generation = attached ? before.color[i] : 0;
        }
        /* A depth buffer attached, as its draws test it or for others (attach_pass_depth). */
        attached = attached || (depth && (base == pt.depth || base == pt.stencil || base == pt.depth_resolve));
        generation = depth ? before.depth : generation;
        if (!attached) {
            continue;
        }
        FeedbackCopy *made = copy_of(base, depth, generation);
        if (!made) {
            continue;
        }
        FeedbackCopy &fc = *made;
        id<MTLTexture> view = fc.copy.texture;
        if (tex != base) {
            auto v = fc.views.find(uintptr_t(tex));
            if (v == fc.views.end()) {
                id<MTLTexture> made = copy_view(fc.copy, tex, slice);
                if (!made) {
                    continue;
                }
                v = fc.views.emplace(uintptr_t(tex), std::make_pair([tex retain], made)).first;
            }
            view = v->second.second;
        }
        renderer_.feedback_views_[uintptr_t(tex)] = view;
    }
    /* Depth bounds: the fragment program reads the depth target's copy (GraphicsPipeline::depth_bounds). */
    renderer_.depth_bounds_copy_ = nil;
    if (in.pipeline && in.pipeline->depth_bounds && pt.depth) {
        id<MTLTexture> base = pt.depth; /* (no view: DepthTarget's own) */
        if (base.textureType == MTLTextureType2D && base.sampleCount == 1) {
            if (FeedbackCopy *fc = copy_of(base, true, before.depth)) {
                renderer_.depth_bounds_copy_ = fc->copy.texture;
            }
        }
    }
    /* The copies' pass: the one the draw begins next, if it does (render_encoder). */
    copied.insert(copied.end(), carried.begin(), carried.end());
    renderer_.fresh_copies_ = std::move(copied);
}

id<MTLTexture> TextureCache::image_of(const ImageData &img)
{
    auto it = target_cache_.targets_.find(img.target);
    const auto fmt = render_target_format(img.format);
    if (!img.target || it == target_cache_.targets_.end() || !it->second.texture || !fmt) {
        return nil;
    }
    Target &target = it->second;
    check_usage(target.texture, fmt->pixel_format, img.written || img.atomic ? MTLTextureUsageShaderWrite : 0);
    return TargetCache::view_as(target.texture, target.views, fmt->pixel_format);
}

std::vector<id<MTLTexture>> TextureCache::stage_images(const std::vector<ImageData> &images,
                                                       const std::vector<StorageBind> &storage,
                                                       std::vector<id<MTLResource>> &staged,
                                                       std::vector<id<MTLTexture>> &temps,
                                                       std::vector<AtomicCopy> *atomic_copies)
{
    std::vector<id<MTLTexture>> out(images.size(), nil);
    staged.assign(images.size(), nil);
    for (size_t i = 0; i < images.size(); i++) {
        const ImageData &img = images[i];
        id<MTLTexture> tex = nil;
        const auto fmt = render_target_format(img.format);
        /*
         * Atomics (Metal's on R32 integer textures only, the programs' on uint ones): on the 32-bit words of
         * the texels whatever their format, as the GPU's (and Ryujinx's R32 view of an atomic image); wider
         * texels' words side by side, as the console's atomics count them.
         */
        const bool atomic_bits = img.atomic && rt_format_bytes(img.format) % 4 == 0;
        const bool own = img.buffer && img.storage < 0; /* (not in a storage buffer: texels of its own) */
        const uint64_t bytes = own ? img.data.size() : img.size;
        if (img.buffer && fmt && bytes) {
            const NSUInteger bpp = atomic_bits ? 4 : rt_format_bytes(img.format);
            const NSUInteger texels = bytes / bpp;
            StorageBind at;
            if (own) {
                at.buf = pool_.acquire_shared(bytes);
                std::memcpy([at.buf contents], img.data.data(), bytes);
            } else {
                at = storage[img.storage];
            }
            const MTLPixelFormat pf = atomic_bits && fmt->pixel_format != MTLPixelFormatR32Sint
                                          ? MTLPixelFormatR32Uint : fmt->pixel_format;
            const bool atomic_format = pf == MTLPixelFormatR32Uint || pf == MTLPixelFormatR32Sint;
            MTLTextureDescriptor *d = [MTLTextureDescriptor
                textureBufferDescriptorWithPixelFormat:pf
                                                 width:texels
                                       resourceOptions:at.buf.resourceOptions
                                                 usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                                       (atomic_format ? MTLTextureUsageShaderAtomic : 0)];
            tex = texels ? [at.buf newTextureWithDescriptor:d offset:at.offset bytesPerRow:texels * bpp] : nil;
            if (tex) {
                temps.push_back(tex);
            }
            if (own && tex) {
                staged[i] = at.buf;
            } else if (own) {
                pool_.recycle(at.buf);
            }
        } else if (!img.parts.empty() && fmt) {
            LayeredImage *l = target_cache_.find_layered(img.parts, img.kind == ImageData::k3D);
            if (l && l->last_use == renderer_.draw_serial_) { /* (else prepare_textures could not make it current) */
                check_usage(l->texture, fmt->pixel_format, MTLTextureUsageShaderWrite);
                tex = TargetCache::view_as(l->texture, l->views, fmt->pixel_format);
            }
        } else if (!img.layers.empty() && fmt) {
            tex = stage_texels(img, atomic_bits && fmt->pixel_format != MTLPixelFormatR32Sint ? MTLPixelFormatR32Uint
                                                                                               : fmt->pixel_format);
            staged[i] = tex;
        } else if (!img.buffer) {
            tex = image_of(img);
            if (tex && img.written) {
                /* copies of it are stale */
                target_cache_.targets_[img.target].generation = ++target_cache_.depth_generation_;
            }
        }
        const bool r32 = tex && (tex.pixelFormat == MTLPixelFormatR32Uint || tex.pixelFormat == MTLPixelFormatR32Sint);
        /* (One over a buffer doesn't tell that it was made for them.) */
        if (tex && img.atomic && !(img.buffer ? r32 : bool(tex.usage & MTLTextureUsageShaderAtomic))) {
            const MTLTextureType type = tex.textureType;
            /* (As many texels across: too many for Metal of an image of wide ones, up to 4096 of 16 bytes.) */
            const NSUInteger words = r32 ? 1 : rt_format_bytes(img.format) / 4;
            if (atomic_copies && (r32 || atomic_bits) &&
                tex.width * words <= (type == MTLTextureType3D ? kMaxVolumeSize : kMaxTextureSize) &&
                (type == MTLTextureType2D || type == MTLTextureType2DArray || type == MTLTextureType3D)) {
                /* A copy made for them, of the same bits, copied back after (through a buffer, if not R32). */
                MTLTextureDescriptor *d = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:r32 ? tex.pixelFormat : MTLPixelFormatR32Uint
                                                 width:tex.width * words
                                                height:tex.height
                                             mipmapped:NO];
                d.textureType = type;
                d.depth = tex.depth;
                d.arrayLength = tex.arrayLength;
                d.storageMode = MTLStorageModePrivate;
                d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic;
                AtomicCopy c{ tex, [device_ newTextureWithDescriptor:d], nil, NSUInteger(tex.width) * words * 4,
                              NSUInteger(tex.width) * words * 4 * tex.height };
                if (!r32) {
                    c.via = pool_.acquire_shared(c.image * tex.depth * tex.arrayLength);
                    renderer_.pending_bufs_.push_back(c.via);
                }
                atomic_copies->push_back(c);
                temps.push_back(c.copy);
                tex = c.copy;
            } else {
                core_.log_once("gpu: metal: unimplemented: image atomics on a texture of format %lu, %lu texels wide",
                               (unsigned long)tex.pixelFormat, (unsigned long)tex.width);
                tex = nil;
            }
        }
        out[i] = tex ? tex : renderer_.stand_ins_.image(img);
    }
    return out;
}

void TextureCache::encode_atomic_copies(EncCtx &x, const std::vector<AtomicCopy> &copies, bool back)
{
    if (copies.empty()) {
        return;
    }
    id<MTLBlitCommandEncoder> b = x.blit();
    for (const AtomicCopy &c : copies) {
        id<MTLTexture> from = back ? c.copy : c.from, to = back ? c.from : c.copy;
        if (!c.via) {
            [b copyFromTexture:from toTexture:to];
            continue;
        }
        /* (the same bytes: the R32 copy of wider texels as many times wider) */
        const MTLSize from_size = MTLSizeMake(from.width, from.height, from.depth);
        const MTLSize to_size = MTLSizeMake(to.width, to.height, to.depth);
        for (NSUInteger s = 0; s < c.copy.arrayLength; s++) {
            [b copyFromTexture:from sourceSlice:s sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:from_size toBuffer:c.via destinationOffset:s * c.image * c.copy.depth
        destinationBytesPerRow:c.row destinationBytesPerImage:c.image];
            [b copyFromBuffer:c.via sourceOffset:s * c.image * c.copy.depth sourceBytesPerRow:c.row
             sourceBytesPerImage:c.image sourceSize:to_size toTexture:to destinationSlice:s destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    }
}

/* All of a layer of @t, or of all its slices. */
static MTLRegion staged_region(id<MTLTexture> t)
{
    return MTLRegionMake3D(0, 0, 0, t.width, t.height, t.depth);
}

id<MTLTexture> TextureCache::stage_texels(const ImageData &img, MTLPixelFormat pf)
{
    const Surface &s = img.layers[0];
    const bool volume = img.kind == ImageData::k3D, words = pf == MTLPixelFormatR32Uint || pf == MTLPixelFormatR32Sint;
    const NSUInteger n = img.layers.size(), row = NSUInteger(s.width) * s.bytes_per_pixel, image = row * s.height;
    if (words && row / 4 > (volume ? kMaxVolumeSize : kMaxTextureSize)) {
        renderer_.core_.log_once("gpu: metal: unimplemented: image atomics on %u texels of %u bytes a row", s.width,
                                 s.bytes_per_pixel);
        return nil;
    }
    /* (an R32 view of wider texels: their words side by side) */
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                 width:words ? row / 4 : s.width
                                                                                height:s.height
                                                                             mipmapped:NO];
    d.textureType = volume ? MTLTextureType3D
                    : img.kind == ImageData::k2DArray ? MTLTextureType2DArray : MTLTextureType2D;
    d.depth = volume ? n : 1;
    d.arrayLength = volume ? 1 : n;
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | (words ? MTLTextureUsageShaderAtomic : 0);
    id<MTLTexture> tex = [device_ newTextureWithDescriptor:d];
    if (!tex) {
        renderer_.core_.log_once("gpu: metal: no texture for an image of %u x %u x %lu: its stores are lost", s.width,
                                 s.height, (unsigned long)n);
    }
    for (NSUInteger l = 0; l < tex.arrayLength; l++) {
        [tex replaceRegion:staged_region(tex)
               mipmapLevel:0
                     slice:l
                 withBytes:img.data.data() + l * image
               bytesPerRow:row
             bytesPerImage:image];
    }
    return tex;
}

void TextureCache::unstage_images(std::vector<ImageData> &images, const std::vector<id<MTLResource>> &staged, bool done)
{
    for (size_t i = 0; i < staged.size(); i++) {
        ImageData &img = images[i];
        if (img.written && !img.parts.empty()) {
            /* (Not before: what else the draw samples was bound as of before it.) */
            LayeredImage *l = target_cache_.find_layered(img.parts, img.kind == ImageData::k3D);
            if (l && l->last_use == renderer_.draw_serial_) {
                target_cache_.layered_written(*l);
            }
        }
        if (!staged[i]) {
            continue;
        }
        if (!img.layers.empty()) {
            id<MTLTexture> t = id<MTLTexture>(staged[i]);
            const NSUInteger row = NSUInteger(img.layers[0].width) * img.layers[0].bytes_per_pixel;
            const NSUInteger image = row * t.height;
            for (NSUInteger l = 0; done && img.written && l < t.arrayLength; l++) {
                [t getBytes:img.data.data() + l * image
                    bytesPerRow:row
                  bytesPerImage:image
                     fromRegion:staged_region(t)
                    mipmapLevel:0
                          slice:l];
            }
            renderer_.retire(t);
            continue;
        }
        id<MTLBuffer> buffer = id<MTLBuffer>(staged[i]);
        if (!done) {
            renderer_.pending_bufs_.push_back(buffer);
            continue;
        }
        if (img.written) {
            std::memcpy(img.data.data(), [buffer contents], img.data.size());
        }
        pool_.recycle(buffer);
    }
}

void TextureCache::prepare_textures(const std::vector<TextureData> &textures, const std::vector<ImageData> &images)
{
    /* (First the images: a texture of the same layers is then that image.) */
    for (const ImageData &img : images) {
        if (!img.parts.empty()) {
            target_cache_.layered_image(img.parts, img.kind == ImageData::k3D, true);
        }
    }
    for (const TextureData &t : textures) {
        if (t.buffer) {
            if (t.key) {
                bind_texture_buffer(t);
            }
            continue;
        }
        if (t.key && !t.data.empty()) {
            renderer_.end_pass();
            upload_texture(t);
        }
        if (t.key && !t.parts.empty()) {
            if (chain_view(t)) {
                if (chain_stored_) {
                    renderer_.end_pass();
                }
                sampling_ = true;
            } else if (!assembled_current(t) && !view_layered(t)) {
                renderer_.end_pass();
                assemble_texture(t);
            }
        }
        if (t.depth_target && !depth_array_current(t) &&
            (depth_layered(t) || [&] {
                auto it = target_cache_.depth_targets_.find(t.depth_target);
                return it != target_cache_.depth_targets_.end() && depth_copied(t, it->second);
            }())) {
            renderer_.end_pass();
            assemble_depth_array(t);
        }
        if (t.depth_target && t.stencil && !stencil_current(t)) {
            renderer_.end_pass();
            copy_stencil(t);
        }
    }
}

void TextureCache::evict_depth()
{
    for (auto it = target_cache_.depth_targets_.begin(); it != target_cache_.depth_targets_.end();) {
        if (!it->second.cached && it->second.last_use + kDepthIdleFrames < target_cache_.frames_shown_) {
            drop_depth_views(it->second.texture);
            renderer_.retire(it->second.texture);
            renderer_.retire(it->second.ms);
            renderer_.retire(it->second.ms_later);
            renderer_.retire(it->second.x_bytes);
            {
                std::lock_guard lock(renderer_.res_mutex_);
                target_cache_.depth_res_.erase(it->first);
            }
            it = target_cache_.depth_targets_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = depth_arrays_.begin(); it != depth_arrays_.end();) {
        if (it->second.last_use + kDepthIdleFrames < target_cache_.frames_shown_) {
            drop_depth_views(it->second.texture);
            renderer_.retire(it->second.texture);
            it = depth_arrays_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = stencil_copies_.begin(); it != stencil_copies_.end();) {
        if (it->second.last_use + kDepthIdleFrames < target_cache_.frames_shown_) {
            drop_depth_views(it->second.texture);
            renderer_.retire(it->second.texture);
            renderer_.retire(it->second.buffer);
            it = stencil_copies_.erase(it);
        } else {
            ++it;
        }
    }
    target_cache_.evict_layered(kDepthIdleFrames);
    while (!spare_copies_.empty() &&
           spare_copies_.front().last_use + kDepthIdleFrames < target_cache_.frames_shown_) {
        retire_copy(spare_copies_.front());
        spare_copies_.erase(spare_copies_.begin());
    }
}

id<MTLTexture> TextureCache::depth_texture_of(const TextureData &t, uint64_t &generation)
{
    auto it = target_cache_.depth_targets_.find(t.depth_target);
    if (it == target_cache_.depth_targets_.end() || !it->second.texture) {
        return nil;
    }
    if (!depth_copied(t, it->second)) {
        generation = it->second.generation;
        return it->second.texture;
    }
    auto a = depth_arrays_.find(depth_copy_key(t));
    if (a == depth_arrays_.end() || !a->second.texture) {
        return nil;
    }
    generation = hash_bytes(a->second.generations.data(), a->second.generations.size() * sizeof(uint64_t));
    return a->second.texture;
}

bool TextureCache::stencil_current(const TextureData &t)
{
    uint64_t generation = 0;
    id<MTLTexture> source = depth_texture_of(t, generation);
    auto it = stencil_copies_.find(depth_copy_key(t));
    return !source || (it != stencil_copies_.end() && it->second.source == source &&
                       it->second.generation == generation);
}

void TextureCache::copy_stencil(const TextureData &t)
{
    uint64_t generation = 0;
    id<MTLTexture> source = depth_texture_of(t, generation);
    if (!source || [source pixelFormat] != MTLPixelFormatDepth32Float_Stencil8) {
        return;
    }
    StencilCopy &sc = stencil_copies_[depth_copy_key(t)];
    const NSUInteger w = [source width], h = [source height], layers = [source arrayLength];
    const bool cube = [source textureType] == MTLTextureTypeCube || [source textureType] == MTLTextureTypeCubeArray;
    const NSUInteger slices = layers * (cube ? 6 : 1);
    if (!sc.texture || [sc.texture width] != w || [sc.texture height] != h || [sc.texture arrayLength] != layers ||
        [sc.texture textureType] != [source textureType]) {
        drop_depth_views(sc.texture);
        renderer_.retire(sc.texture);
        renderer_.retire(sc.buffer);
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Uint
                                                                                     width:w
                                                                                    height:h
                                                                                 mipmapped:NO];
        d.textureType = [source textureType];
        d.arrayLength = layers;
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead; /* (viewed in its own format) */
        sc.texture = [device_ newTextureWithDescriptor:d];
        sc.buffer = [device_ newBufferWithLength:w * h * slices options:MTLResourceStorageModePrivate];
    }
    sc.source = source;
    sc.generation = generation;
    sc.last_use = target_cache_.frames_shown_;
    renderer_.rec([source, tex = sc.texture, buf = sc.buffer, w, h, slices](EncCtx &x) {
        id<MTLBlitCommandEncoder> blit = x.blit();
        for (NSUInteger i = 0; i < slices; i++) {
            [blit copyFromTexture:source
                             sourceSlice:i
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(w, h, 1)
                                toBuffer:buf
                       destinationOffset:i * w * h
                  destinationBytesPerRow:w
                destinationBytesPerImage:w * h
                                 options:MTLBlitOptionStencilFromDepthStencil];
            [blit copyFromBuffer:buf
                       sourceOffset:i * w * h
                  sourceBytesPerRow:w
                sourceBytesPerImage:w * h
                         sourceSize:MTLSizeMake(w, h, 1)
                          toTexture:tex
                   destinationSlice:i
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    });
}

bool TextureCache::assembled_current(const TextureData &t)
{
    auto cached = textures_.find(t.key);
    if (cached == textures_.end() || !cached->second.assembled || cached->second.parts.size() != t.parts.size()) {
        return false;
    }
    for (size_t i = 0; i < t.parts.size(); i++) {
        auto it = target_cache_.targets_.find(t.parts[i]);
        if (it == target_cache_.targets_.end() ||
            cached->second.parts[i] != std::make_pair(t.parts[i], it->second.generation)) {
            return false;
        }
    }
    return true;
}

bool TextureCache::depth_layered(const TextureData &t)
{
    return (t.array || t.cube) && !t.depth_layers.empty();
}

bool TextureCache::depth_copied(const TextureData &t, const DepthTarget &base)
{
    return depth_layered(t) || base.width != t.tic.width() || base.height != t.tic.height();
}

uint64_t TextureCache::depth_copy_key(const TextureData &t)
{
    /*
     * All it is made of, hashed as data: a target's id as the seed goes in by xor with the first word, so that a copy
     * of one target and an array of others (their count the first word) had the same key and replaced each other.
     */
    const std::vector<uint64_t> sources = depth_sources(t);
    const uint64_t shape[2] = { uint64_t(t.array) << 2 | uint64_t(t.cube) << 1 | uint64_t(depth_layered(t)),
                                t.tic.width() | uint64_t(t.tic.height()) << 32 };
    return hash_bytes(sources.data(), sources.size() * sizeof(uint64_t), hash_bytes(shape, sizeof(shape))) | 1;
}

std::vector<uint64_t> TextureCache::depth_sources(const TextureData &t)
{
    return depth_layered(t) ? t.depth_layers : std::vector<uint64_t>{ t.depth_target };
}

bool TextureCache::depth_source_fits(const DepthTarget &dt, const TextureData &t, MTLPixelFormat fmt)
{
    (void)t;
    return dt.texture && dt.pixel_format == fmt;
}

bool TextureCache::depth_array_current(const TextureData &t)
{
    auto base = target_cache_.depth_targets_.find(t.depth_target);
    auto da = depth_arrays_.find(depth_copy_key(t));
    const std::vector<uint64_t> sources = depth_sources(t);
    if (base == target_cache_.depth_targets_.end() || da == depth_arrays_.end() || !da->second.texture ||
        [da->second.texture width] != t.tic.width() || [da->second.texture height] != t.tic.height() ||
        [da->second.texture arrayLength] != (t.cube ? std::max<size_t>(sources.size() / 6, 1) : sources.size()) ||
        [da->second.texture pixelFormat] != base->second.pixel_format) {
        return false;
    }
    for (size_t i = 0; i < sources.size(); i++) {
        auto it = target_cache_.depth_targets_.find(sources[i]);
        if (it != target_cache_.depth_targets_.end() && depth_source_fits(it->second, t, base->second.pixel_format) &&
            it->second.generation != da->second.generations[i]) {
            return false;
        }
    }
    return true;
}

uint32_t TextureCache::highest_level(const TextureData &t, uint32_t levels)
{
    if (t.past_sampler || t.base_level || t.coverage >= 0 || host_integer(t.format.host)) {
        return levels - 1;  /* (integers: the shader filters some itself, between levels it works out) */
    }
    /* Clamped to these levels (4.8 fixed point), whatever level is asked for; between two, both are read. */
    const uint32_t clamp = std::max(t.tsc[2] & 0xfff, (t.tsc[2] >> 12) & 0xfff);
    return std::min((clamp + 0xff) >> 8, levels - 1);
}

bool TextureCache::draws_past_read(const TextureData &t) const
{
    if (t.volume) {
        return false; /* (no TargetChain: its slices are no layers) */
    }
    const uint32_t levels = uint32_t(t.parts.size()) / t.layers;
    const uint32_t highest = highest_level(t, levels);
    bool any = false;
    for (size_t i = 0; i < t.parts.size(); i++) {
        for (uint32_t k = 0; k < drawn_count_; k++) {
            if (drawn_[k].target_id == t.parts[i]) {
                if (i / t.layers <= highest) {
                    return false;
                }
                any = true;
            }
        }
    }
    return any;
}

void TextureCache::drawing_images(const std::vector<ImageData> &images)
{
    for (const ImageData &img : images) {
        const auto it = img.written && img.target ? target_cache_.targets_.find(img.target)
                                                  : target_cache_.targets_.end();
        if (it != target_cache_.targets_.end() && it->second.chain) {
            if (chain_sampled_) {
                renderer_.end_pass();
            }
            drawn_chain_ = false;
            storing_ = true;
        }
    }
}

id<MTLTexture> TextureCache::chain_view(const TextureData &t)
{
    if (!drawn_chain_ || t.parts.empty()) {
        return nil;
    }
    const auto first = target_cache_.targets_.find(t.parts[0]);
    if (first == target_cache_.targets_.end() || !first->second.chain || first->second.chain_level != 0 ||
        !draws_past_read(t)) {
        return nil;
    }
    /* (Targets may be larger than the texture, all alike: then only its part of them is sampled, as assembled.) */
    if (first->second.width != t.tic.width() || first->second.height != t.tic.height()) {
        return nil;
    }
    id<MTLTexture> chain = first->second.chain;
    const uint32_t from = first->second.layer;
    for (size_t i = 0; i < t.parts.size(); i++) {
        const auto it = target_cache_.targets_.find(t.parts[i]);
        if (it == target_cache_.targets_.end() || it->second.chain != chain || it->second.newest ||
            it->second.chain_level != i / t.layers || it->second.layer != from + i % t.layers) {
            return nil;
        }
    }
    const uint32_t highest = highest_level(t, uint32_t(t.parts.size()) / t.layers);
    /* (A level drawn to that is in the chain by another texture's parts, not of these: a layer of its own.) */
    for (uint32_t k = 0; k < drawn_count_; k++) {
        if (drawn_[k].chain == chain && drawn_[k].level <= highest) {
            return nil;
        }
    }
    const MTLPixelFormat fmt = texture_mtl_format(t.format.host);
    const SampledAs as = target_cache_.sampled_as(chain.pixelFormat, fmt);
    if (!TargetCache::is_open(chain) && apart(chain.pixelFormat, as.format)) {
        return nil; /* (assembled; an open one is asked for there) */
    }
    uint64_t key = uint64_t(fmt) << 48 | uint64_t(t.cube) << 47 | uint64_t(t.array) << 46 | uint64_t(highest) << 40 |
                   uint64_t(from) << 26 | uint64_t(t.layers) << 12;
    for (uint32_t c = 0; c < 4; c++) {
        key |= uint64_t(t.tic.swizzle(c) & 7) << (c * 3);
    }
    id<MTLTexture> &view = target_cache_.chains_.at(uintptr_t(chain)).views[key];
    if (!view) {
        check_usage(chain, as.format);
        view = [chain newTextureViewWithPixelFormat:as.format
                                        textureType:texture_type(t)
                                             levels:NSMakeRange(0, highest + 1)
                                             slices:NSMakeRange(from, t.layers)
                                            swizzle:as.of(texture_swizzle(t.tic, t.format.host))];
    }
    return view;
}

void TextureCache::make_wanted_chains()
{
    for (const ChainWanted &c : chains_wanted_) {
        make_chain(c.parts, c.layers, c.open);
    }
    chains_wanted_.clear();
}

void TextureCache::make_chain(const std::vector<uint64_t> &parts, uint32_t layers, bool open)
{
    const uint32_t levels = uint32_t(parts.size()) / layers;
    std::vector<Target *> targets;
    bool there = true;  /* (wanted twice, by draws before the first was made) */
    for (size_t i = 0; i < parts.size(); i++) {
        const auto it = target_cache_.targets_.find(parts[i]);
        if (it == target_cache_.targets_.end()) {
            return;
        }
        Target &t = it->second;
        const Target &base = targets.empty() ? t : *targets[0];
        const uint32_t level = uint32_t(i / layers), layer = uint32_t(i % layers);
        /* (Each a level's size exactly: one in a larger target stays apart. Each once.) */
        if (t.chained_at + kChainedFrames < target_cache_.frames_shown_) {
            t.chained = 0;
        }
        if (!t.texture || (t.array && !t.run) || t.chained >= kMostChained || t.pixel_format != base.pixel_format ||
            t.width != std::max(base.width >> level, 1u) || t.height != std::max(base.height >> level, 1u) ||
            std::find(targets.begin(), targets.end(), &t) != targets.end()) {
            return;
        }
        there = there && t.chain && t.chain == base.chain && t.chain_level == level && t.layer == base.layer + layer;
        targets.push_back(&t);
    }
    /* Open if its largest level or any other's place is to be (not for its small levels alone: TargetCache). */
    for (const Target *t : targets) {
        open = open || target_cache_.open_at(t->place, targets[0]->width, targets[0]->height);
    }
    if (there && (!open || TargetCache::is_open(targets[0]->chain))) {
        return;
    }
    const Target &base = *targets[0];
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:base.pixel_format
                                                                                    width:base.width
                                                                                   height:base.height
                                                                                mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = layers;
    desc.mipmapLevelCount = levels;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = TargetCache::target_usage(base.pixel_format, open);
    id<MTLTexture> chain = [device_ newTextureWithDescriptor:desc];
    std::vector<id<MTLTexture>> from, to;
    for (size_t i = 0; chain && i < parts.size(); i++) {
        id<MTLTexture> view = [chain newTextureViewWithPixelFormat:base.pixel_format
                                                       textureType:MTLTextureType2D
                                                            levels:NSMakeRange(i / layers, 1)
                                                            slices:NSMakeRange(i % layers, 1)];
        if (!view) {
            break;
        }
        from.push_back(targets[i]->texture);
        to.push_back(view);
    }
    if (to.size() != parts.size()) {
        for (id<MTLTexture> view : to) {
            [view release];
        }
        [chain release];
        return;
    }
    renderer_.ensure_cmd();
    renderer_.end_pass();
    renderer_.rec([from, to](EncCtx &x) {
        id<MTLBlitCommandEncoder> blit = x.blit();
        for (size_t i = 0; i < from.size(); i++) {
            [blit copyFromTexture:from[i] toTexture:to[i]];
        }
    });
    TargetChain &made = target_cache_.chains_[uintptr_t(chain)];
    made.texture = chain;
    made.used = uint32_t(parts.size());
    for (size_t i = 0; i < parts.size(); i++) {
        Target &t = *targets[i];
        /* Its contents, and so its generation, stay; what was made of the old texture goes with it. */
        for (auto &[k, v] : t.views) {
            renderer_.retire(v);
        }
        t.views.clear();
        renderer_.retire(std::exchange(t.words, nil));
        renderer_.retire(std::exchange(t.texture, to[i]));
        if (t.chain) {
            target_cache_.leave_chain(t, true);
        }
        if (t.array) {
            target_cache_.release_layer(t, true);
        }
        t.chain = chain;
        t.chain_level = uint32_t(i / layers);
        t.layer = uint32_t(i % layers);
        t.chained++;
        t.chained_at = target_cache_.frames_shown_;
    }
}

void TextureCache::assemble_texture(const TextureData &t)
{
    std::vector<Target *> parts;
    for (uint64_t id : t.parts) {
        auto it = target_cache_.targets_.find(id);
        if (it == target_cache_.targets_.end() || !it->second.texture ||
            (!parts.empty() && it->second.pixel_format != parts[0]->pixel_format)) {
            return;
        }
        parts.push_back(&it->second);
    }
    /* In the targets' format, then viewed as the texture's (can_sample_target allowed that). */
    const MTLPixelFormat fmt = texture_mtl_format(t.format.host), own = parts[0]->pixel_format;
    const SampledAs as = target_cache_.sampled_as(own, fmt);
    const uint32_t w = t.part_width(), h = t.part_height();
    /* Of each part, its level and layer. */
    std::vector<std::pair<uint32_t, uint32_t>> places;
    uint32_t levels = 0;
    for (; places.size() < parts.size(); levels++) {
        for (uint32_t layer = 0; layer < t.part_layers(levels); layer++) {
            places.push_back({ levels, layer });
        }
    }
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:own
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.textureType = texture_type(t);
    desc.depth = t.volume ? t.part_layers(0) : 1;
    desc.arrayLength = t.cube ? (t.array ? t.layers / 6 : 1) : t.array ? t.layers : 1;
    desc.mipmapLevelCount = levels;
    desc.storageMode = MTLStorageModePrivate;
    /*
     * A small one by the shader when a compute pass is open at that point (Detiler::copy_image): of a chain of passes
     * each drawing one level from those before, the detile of the next level's target is just before.
     */
    const MTLPixelFormat words = !t.volume && w * h <= TargetCache::kMostOpenPixels
                                     ? renderer_.detiler_.image_words(parts[0]->texture)
                                     : MTLPixelFormatInvalid;
    desc.usage = MTLTextureUsageShaderRead | (apart(own, as.format) ? MTLTextureUsagePixelFormatView : 0) |
                 (words != MTLPixelFormatInvalid ? Detiler::kImageUsage : 0);
    /* The last one assembled for this texture, if alike: copied into again (after the draws that read it). */
    auto cached = textures_.find(t.key);
    id<MTLTexture> tex = nil;
    if (cached != textures_.end() && cached->second.assembled && cached->second.view && !cached->second.layered) {
        id<MTLTexture> c = cached->second.texture;
        if (c.width == w && c.height == h && c.depth == desc.depth && c.pixelFormat == own &&
            c.textureType == desc.textureType &&
            c.arrayLength == desc.arrayLength && c.mipmapLevelCount == levels && c.usage == desc.usage) {
            tex = c;
        }
    }
    const bool reused = tex != nil;
    /*
     * Copied again and again for draws to other levels of it: worth a chain, for the next such draws. More often than
     * one draw to each takes (targets made anew each frame seldom see more: moved, they would cost more), and asked
     * for again now and then if they did not fit.
     */
    if (reused && w == parts[0]->width && h == parts[0]->height && draws_past_read(t)) {
        CachedTexture &c = cached->second;
        const bool same = c.parts.size() == t.parts.size() &&
                          std::equal(t.parts.begin(), t.parts.end(), c.parts.begin(),
                                     [](uint64_t id, const auto &p) { return id == p.first; });
        c.past_reads = same ? c.past_reads + 1 : 1;
        if (c.past_reads > parts.size() && (c.past_reads - parts.size()) % 64 == 1) {
            chains_wanted_.push_back({ t.parts, t.layers, apart(own, as.format) });
        }
    }
    if (!tex) {
        tex = [device_ newTextureWithDescriptor:desc];
    }
    if (!tex) {
        return;
    }
    std::vector<std::pair<uint64_t, uint64_t>> gens;
    for (size_t i = 0; i < t.parts.size(); i++) {
        gens.push_back({ t.parts[i], parts[i]->generation });
    }
    /* Those that changed since it was assembled last (of a mipmap chain drawn level by level, the last one). */
    struct Copy {
        TargetCache::Layer from, to;
        uint32_t level;
        id<MTLTexture> view; /* (Target::words, for the shader) */
    };
    std::vector<Copy> copies;
    bool shader = words != MTLPixelFormatInvalid;
    for (size_t i = 0; i < parts.size(); i++) {
        if (!(reused && cached->second.parts.size() == gens.size() && cached->second.parts[i] == gens[i])) {
            copies.push_back({ target_cache_.layer_of(*parts[i], own),
                               TargetCache::layer_of(tex, t.volume, places[i].second), places[i].first, nil });
            shader = shader && !parts[i]->newest && renderer_.detiler_.image_words(parts[i]->texture) == words;
        }
    }
    for (size_t i = 0, k = 0; i < parts.size() && shader && k < copies.size(); i++) {
        if (copies[k].from.texture == parts[i]->texture) {
            copies[k++].view = Detiler::kept_view(parts[i]->texture, words, parts[i]->words);
        }
    }
    renderer_.rec([this, copies = std::move(copies), w, h, shader, words](EncCtx &x) {
        constexpr size_t kMostDispatches = 8; /* (each waits for the one before) */
        const bool compute = shader && x.computing() && copies.size() <= kMostDispatches;
        for (const Copy &c : copies) {
            const uint32_t cw = std::max(w >> c.level, 1u), ch = std::max(h >> c.level, 1u);
            if (compute) {
                renderer_.detiler_.copy_image(x, c.from.texture, c.view, c.to.texture, words, c.level,
                                              uint32_t(c.to.slice), cw, ch);
            } else {
                c.from.copy(x.blit(), c.to, c.level, cw, ch);
            }
        }
    });
    if (reused) {
        cached->second.parts = std::move(gens);
        return; /* its view too: the key, and so the swizzle, is the same */
    }
    cache_assembled(t, tex, as, levels, std::move(gens), false);
}

bool TextureCache::view_layered(const TextureData &t)
{
    const auto first = target_cache_.targets_.find(t.parts[0]);
    if (t.parts.size() != t.part_layers(0) || first == target_cache_.targets_.end() ||
        first->second.width != t.part_width() || first->second.height != t.part_height()) {
        return false; /* (more than a level, or part of larger ones) */
    }
    const LayeredImage *l = target_cache_.layered_image(t.parts, t.volume, false);
    if (!l) {
        return false;
    }
    const auto cached = textures_.find(t.key);
    if (cached != textures_.end() && cached->second.texture == l->texture) {
        cached->second.parts = l->parts;
        return true;
    }
    const SampledAs as = target_cache_.sampled_as(l->texture.pixelFormat, texture_mtl_format(t.format.host));
    cache_assembled(t, [l->texture retain], as, 1, l->parts, true);
    return true;
}

void TextureCache::cache_assembled(const TextureData &t, id<MTLTexture> tex, const SampledAs &as, uint32_t levels,
                                   std::vector<std::pair<uint64_t, uint64_t>> parts, bool layered)
{
    check_usage(tex, as.format);
    id<MTLTexture> view = [tex newTextureViewWithPixelFormat:as.format
                                                 textureType:texture_type(t)
                                                      levels:NSMakeRange(0, levels)
                                                      slices:NSMakeRange(0, t.volume ? 1 : t.layers)
                                                     swizzle:as.of(texture_swizzle(t.tic, t.format.host))];
    /* Stale at once (seq 0): the targets go on changing without memory knowing. */
    CachedTexture c{ tex, view, 0, 0, true, std::move(parts) };
    c.layered = layered;
    cache_texture(t.key, std::move(c));
}

void TextureCache::cache_texture(uint64_t key, CachedTexture &&c)
{
    c.bytes = c.texture ? [c.texture allocatedSize] : 0;
    texture_bytes_ += c.bytes;
    {
        std::lock_guard lock(renderer_.res_mutex_);
        tex_res_[key].seq = c.seq;
    }
    auto it = textures_.find(key);
    if (it != textures_.end()) {
        texture_bytes_ -= it->second.bytes;
        renderer_.retire(it->second.view);
        renderer_.retire(it->second.texture);
        it->second = std::move(c);
    } else {
        textures_.emplace(key, std::move(c));
    }
}

void TextureCache::assemble_depth_array(const TextureData &t)
{
    auto base = target_cache_.depth_targets_.find(t.depth_target);
    if (base == target_cache_.depth_targets_.end() || !base->second.texture) {
        return;
    }
    const DepthTarget &b = base->second;
    DepthArray &da = depth_arrays_[depth_copy_key(t)];
    da.last_use = target_cache_.frames_shown_; /* (not taken for another of the same draw) */
    const std::vector<uint64_t> sources = depth_sources(t);
    const uint32_t layers = uint32_t(sources.size());
    const uint32_t width = t.tic.width(), height = t.tic.height();
    /* A cube's faces are its slices (of a cube array, 6 a layer). */
    const uint32_t array_length = t.cube ? std::max(layers / 6, 1u) : layers;
    const MTLTextureType type = t.cube ? (t.array ? MTLTextureTypeCubeArray : MTLTextureTypeCube)
                                : t.array ? MTLTextureType2DArray : MTLTextureType2D;
    const auto fits = [&](id<MTLTexture> tex) {
        return tex && [tex width] == width && [tex height] == height && [tex arrayLength] == array_length &&
               [tex pixelFormat] == b.pixel_format && [tex textureType] == type;
    };
    const bool fresh = !fits(da.texture);
    if (fresh) {
        drop_depth_views(da.texture);
        renderer_.retire(da.texture);
        da.texture = nil;
        da.generations.assign(layers, 0);
        /*
         * One like it not sampled in this frame or the last, if any: targets dropped and made anew each frame (their
         * memory drawn as other targets between) have other ids, and so another array, each time.
         */
        for (auto it = depth_arrays_.begin(); it != depth_arrays_.end(); ++it) {
            if (&it->second != &da && it->second.last_use + 1 < target_cache_.frames_shown_ &&
                fits(it->second.texture)) {
                da.texture = it->second.texture;
                depth_arrays_.erase(it);
                break;
            }
        }
    }
    if (!da.texture) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:b.pixel_format
                                                                                     width:width
                                                                                    height:height
                                                                                 mipmapped:NO];
        d.textureType = type;
        d.arrayLength = array_length;
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        da.texture = [device_ newTextureWithDescriptor:d];
    }
    struct Copy {
        id<MTLTexture> source;
        uint32_t slice, width, height;
    };
    std::vector<Copy> copies;
    std::vector<uint32_t> clears; /* the layers of a new one not wholly copied into */
    for (uint32_t i = 0; i < layers; i++) {
        auto it = target_cache_.depth_targets_.find(sources[i]);
        if (it == target_cache_.depth_targets_.end() || !depth_source_fits(it->second, t, b.pixel_format) ||
            it->second.generation == da.generations[i]) {
            if (fresh) {
                clears.push_back(i);
            }
            continue;
        }
        copies.push_back({ it->second.texture, i, std::min(width, it->second.width),
                           std::min(height, it->second.height) });
        if (fresh && (copies.back().width < width || copies.back().height < height)) {
            clears.push_back(i);
        }
        da.generations[i] = it->second.generation;
        it->second.last_use = target_cache_.frames_shown_;
    }
    if (!clears.empty()) {
        renderer_.rec([tex = da.texture, clears = std::move(clears), stencil = b.has_stencil](EncCtx &x) {
            for (const uint32_t i : clears) {
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.depthAttachment.texture = tex;
                rpd.depthAttachment.slice = i;
                rpd.depthAttachment.loadAction = MTLLoadActionClear;
                rpd.depthAttachment.storeAction = MTLStoreActionStore;
                rpd.depthAttachment.clearDepth = 1.0;
                if (stencil) {
                    rpd.stencilAttachment.texture = tex;
                    rpd.stencilAttachment.slice = i;
                    rpd.stencilAttachment.loadAction = MTLLoadActionClear;
                    rpd.stencilAttachment.storeAction = MTLStoreActionStore;
                }
                [[x.cmd() renderCommandEncoderWithDescriptor:rpd] endEncoding];
            }
        });
    }
    if (copies.empty()) {
        return;
    }
    renderer_.rec([copies = std::move(copies), tex = da.texture](EncCtx &x) {
        id<MTLBlitCommandEncoder> blit = x.blit();
        for (const Copy &c : copies) {
            [blit copyFromTexture:c.source
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(c.width, c.height, 1)
                        toTexture:tex
                 destinationSlice:c.slice
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    });
}

void TextureCache::drop_buffer_textures()
{
    if (buffer_textures_draw_ != renderer_.draw_serial_) {
        for (auto &[key, tex] : buffer_textures_) {
            renderer_.retire(tex);
        }
        buffer_textures_.clear();
        buffer_textures_draw_ = renderer_.draw_serial_;
    }
    if (views_swept_ != renderer_.batch_) {
        views_swept_ = renderer_.batch_;
        std::erase_if(buffer_views_, [&](const auto &e) {
            if (e.second.batch + kViewBatches > renderer_.batch_) {
                return false;
            }
            renderer_.retire(e.second.texture);
            renderer_.retire(e.first.buffer);
            return true;
        });
    }
}

id<MTLTexture> TextureCache::buffer_view(const TextureData &t, const UmaSlice &slice, bool keep)
{
    const BufferView is{ slice.buffer, slice.offset, t.texels, texture_mtl_format(t.format.host) };
    if (keep) {
        auto it = buffer_views_.find(is);
        if (it != buffer_views_.end()) {
            it->second.batch = renderer_.batch_;
            return [it->second.texture retain];
        }
    }
    MTLTextureDescriptor *desc =
        [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:is.format
                                                               width:t.texels
                                                     resourceOptions:MTLResourceStorageModeShared
                                                               usage:MTLTextureUsageShaderRead];
    id<MTLTexture> tex = [slice.buffer newTextureWithDescriptor:desc
                                                         offset:slice.offset
                                                    bytesPerRow:size_t(t.texels) * t.format.block_bytes];
    if (keep && tex) {
        [slice.buffer retain];
        buffer_views_.emplace(is, KeptView{ [tex retain], renderer_.batch_ });
    }
    return tex;
}

void TextureCache::bind_texture_buffer(const TextureData &t)
{
    const size_t bytes = size_t(t.texels) * t.format.block_bytes;
    drop_buffer_textures();
    if (texture_of(t) || texture_mtl_format(t.format.host) == MTLPixelFormatInvalid || !t.texels) {
        return;
    }
    UmaSlice slice{};
    if (t.region) {
        slice = renderer_.region_slice(t.region, t.region_offset, uint32_t(bytes));
    } else if (t.from_ticket) {
        if (id<MTLBuffer> buf = renderer_.readbacks_.claimed(t.from_ticket, t.from_index)) {
            slice = UmaSlice{ [buf retain], size_t(t.from_offset), bytes, true, SIZE_MAX };
        } else {
            renderer_.core_.log_once("gpu: metal: claimed buffer texture gone");
        }
    } else if (bytes <= t.data.size()) {
        slice = pool_.stage_shared(t.data.data(), bytes);
        if (!t.pieces.empty() && !renderer_.merge_pieces(t.pieces, slice.buffer, slice.offset)) {
            /* Memory with the pieces copied over it before the draw's render pass (after the reads). */
            renderer_.ensure_cmd();
            renderer_.copy_pieces(t.pieces, slice.buffer, slice.offset);
        }
    }
    if (!slice.buffer) {
        return;
    }
    if (id<MTLTexture> tex = buffer_view(t, slice, t.region || t.from_ticket)) {
        buffer_textures_.emplace_back(t.key, tex);
    }
    renderer_.pending_slices_.push_back(slice);
}

void TextureCache::upload_texture(const TextureData &t, id<MTLBuffer> lin, const std::vector<VolumeLinear> *levels)
{
    const MTLPixelFormat fmt = texture_mtl_format(t.format.host);
    const uint32_t w = t.tic.width(), h = t.tic.height();
    MTLTextureDescriptor *desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                           width:w
                                                          height:h
                                                       mipmapped:NO];
    desc.textureType = texture_type(t);
    desc.arrayLength = t.cube ? (t.array ? t.layers / 6 : 1) : t.array ? t.layers : 1;
    desc.depth = t.volume ? t.layers : 1;
    desc.mipmapLevelCount = 1 + t.mips.size();
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead;
    if (t.format.bc && !bc_fixed(t.format.bc) && !t.linear) {
        /* (Detiler::encode_decode_bc writes an R32Uint view.) */
        desc.usage |= MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    }

    id<MTLTexture> tex = [device_ newTextureWithDescriptor:desc];
    if (!tex) {
        return;
    }

    /* Linear: expanded texels (TextureData::linear_bpp), or a 3D texture's own texels (ASTC decoded: RGBA8). */
    const uint32_t bpr = t.linear ? w * (t.volume ? t.format.block_bytes : t.linear_bpp)
                                  : t.layout.host_width() * t.layout.bytes_per_pixel;
    const uint32_t bpi = bpr * (t.linear ? h : t.layout.host_height());

    UmaSlice raw_slice = lin ? UmaSlice{} : pool_.stage_shared(t.data.data(), t.data.size());
    if (!lin && !t.pieces.empty()) {
        renderer_.copy_pieces(t.pieces, raw_slice.buffer, raw_slice.offset);
    }
    id<MTLBuffer> raw = lin ? lin : raw_slice.buffer;
    const size_t base = lin ? 0 : raw_slice.offset;
    if (t.volume && lin) {
        for (uint32_t level = 0; level < levels->size(); level++) {
            const VolumeLinear &v = (*levels)[level];
            const uint32_t lw = std::max(w >> level, 1u), lh = std::max(h >> level, 1u);
            const uint32_t ld = std::max(t.layers >> level, 1u);
            renderer_.rec([raw, v, lw, lh, ld, level, tex](EncCtx &x) {
                id<MTLBlitCommandEncoder> blit = x.blit();
                [blit copyFromBuffer:raw
                        sourceOffset:v.offset
                   sourceBytesPerRow:v.bpr
                 sourceBytesPerImage:v.bpi
                          sourceSize:MTLSizeMake(lw, lh, ld)
                           toTexture:tex
                    destinationSlice:0
                    destinationLevel:level
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
            });
        }
    } else if (t.volume) {
        /* Each level: its blocks in rows, slices after; levels after level 0 at their offsets. */
        const uint32_t bw = t.format.block_width, bh = t.format.block_height, bb = t.format.block_bytes;
        for (uint32_t level = 0; level <= t.mips.size(); level++) {
            const uint32_t lw = std::max(w >> level, 1u), lh = std::max(h >> level, 1u);
            const uint32_t ld = std::max(t.layers >> level, 1u);
            const uint32_t lbpr = (lw + bw - 1) / bw * bb, lbpi = lbpr * ((lh + bh - 1) / bh);
            const size_t from = base + (level ? t.mips[level - 1].offset : 0);
            renderer_.rec([raw, from, lbpr, lbpi, lw, lh, ld, level, tex](EncCtx &x) {
                id<MTLBlitCommandEncoder> blit = x.blit();
                [blit copyFromBuffer:raw
                        sourceOffset:from
                   sourceBytesPerRow:lbpr
                 sourceBytesPerImage:lbpi
                          sourceSize:MTLSizeMake(lw, lh, ld)
                           toTexture:tex
                    destinationSlice:0
                    destinationLevel:level
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
            });
        }
    } else if (t.linear) {
        renderer_.rec([raw, base, bpr, bpi, w, h, layers = t.layers, tex](EncCtx &x) {
            id<MTLBlitCommandEncoder> blit = x.blit();
            for (uint32_t layer = 0; layer < layers; layer++) {
                [blit copyFromBuffer:raw
                        sourceOffset:base + size_t(layer) * bpi
                   sourceBytesPerRow:bpr
                 sourceBytesPerImage:bpi
                          sourceSize:MTLSizeMake(w, h, 1)
                           toTexture:tex
                    destinationSlice:layer
                    destinationLevel:0
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
        });
    } else {
        renderer_.upload_surface(t.layout, t.layers, raw, base, t.data.size(), t.layer_bytes, tex, bpr, bpi, 0,
                                 t.format.bc);
    }
    /* The mipmaps, likewise (a 3D texture's are above). */
    for (size_t i = 0; i < t.mips.size() && !t.volume; i++) {
        const TextureData::Level &m = t.mips[i];
        const uint32_t level = uint32_t(i + 1);
        const uint32_t lw = std::max(w >> level, 1u), lh = std::max(h >> level, 1u);
        const uint32_t lbpr = t.linear ? lw * t.linear_bpp : m.layout.width * m.layout.bytes_per_pixel;
        const uint32_t lbpi = lbpr * (t.linear ? lh : m.layout.height);
        if (t.linear) {
            renderer_.rec([raw, from = base + m.offset, layer_bytes = m.layer_bytes, lbpr, lbpi, lw, lh, level,
                           layers = t.layers, tex](EncCtx &x) {
                id<MTLBlitCommandEncoder> blit = x.blit();
                for (uint32_t layer = 0; layer < layers; layer++) {
                    [blit copyFromBuffer:raw
                            sourceOffset:from + size_t(layer) * layer_bytes
                       sourceBytesPerRow:lbpr
                     sourceBytesPerImage:lbpi
                              sourceSize:MTLSizeMake(lw, lh, 1)
                               toTexture:tex
                        destinationSlice:layer
                        destinationLevel:level
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                }
            });
        } else {
            renderer_.upload_surface(m.layout, t.layers, raw, base + m.offset, m.layer_bytes * t.layers,
                                     m.layer_bytes, tex, lbpr, lbpi, level, t.format.bc);
        }
    }
    if (!lin) {
        renderer_.pending_slices_.push_back(raw_slice);
    }

    const MTLTextureSwizzleChannels swz = texture_swizzle(t.tic, t.format.host);
    /* (Depth is sampled as it is: depth formats take no swizzle.) */
    id<MTLTexture> view = is_depth_format(t.format.host)
        ? nil
        : [tex newTextureViewWithPixelFormat:fmt
                                 textureType:desc.textureType
                                      levels:NSMakeRange(t.base_level, 1 + t.mips.size() - t.base_level)
                                      slices:NSMakeRange(0, t.volume ? 1 : t.layers)
                                     swizzle:swz];

    cache_texture(t.key, CachedTexture{ tex, view, t.seq, t.hash });
}

id<MTLTexture> TextureCache::coverage_of(id<MTLTexture> tex)
{
    const uint64_t shape[6] = { uint64_t(tex.textureType), tex.width, tex.height, tex.depth, tex.arrayLength,
                                tex.mipmapLevelCount };
    const uint64_t key = hash_bytes(shape, sizeof(shape));
    if (auto it = coverages_.find(key); it != coverages_.end()) {
        it->second.last_use = renderer_.draw_serial_;
        return it->second.texture;
    }
    make_room(coverages_, kMaxCoverages);
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = tex.textureType;
    desc.pixelFormat = MTLPixelFormatR8Unorm;
    desc.width = tex.width;
    desc.height = tex.height;
    desc.depth = tex.depth;
    desc.arrayLength = tex.arrayLength;
    desc.mipmapLevelCount = tex.mipmapLevelCount;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> cov = [device_ newTextureWithDescriptor:desc];
    [desc release];
    const bool cube = tex.textureType == MTLTextureTypeCube || tex.textureType == MTLTextureTypeCubeArray;
    const NSUInteger slices = tex.arrayLength * (cube ? 6 : 1);
    const std::vector<uint8_t> ones(size_t(tex.width) * tex.height * tex.depth, 0xff);
    for (NSUInteger level = 0; level < tex.mipmapLevelCount; level++) {
        const NSUInteger w = std::max<NSUInteger>(tex.width >> level, 1),
        h = std::max<NSUInteger>(tex.height >> level, 1),
                         d = std::max<NSUInteger>(tex.depth >> level, 1);
        for (NSUInteger slice = 0; slice < slices; slice++) {
            [cov replaceRegion:MTLRegionMake3D(0, 0, 0, w, h, d)
                   mipmapLevel:level
                         slice:slice
                     withBytes:ones.data()
                   bytesPerRow:w
                 bytesPerImage:w * h];
        }
    }
    coverages_[key] = { cov, renderer_.draw_serial_ };
    return cov;
}

void TextureCache::evict_textures()
{
    drop_buffer_textures();
    constexpr size_t kMaxTextures = 4096;
    if (textures_.size() <= kMaxTextures && texture_bytes_ <= max_texture_bytes_) {
        return;
    }
    std::vector<std::pair<uint64_t, uint64_t>> by_use;
    by_use.reserve(textures_.size());
    for (const auto &[k, c] : textures_) {
        by_use.push_back({ c.last_use, k });
    }
    const size_t n = by_use.size() / 4;
    std::nth_element(by_use.begin(), by_use.begin() + n, by_use.end());
    for (size_t i = 0; i < n; i++) {
        auto it = textures_.find(by_use[i].second);
        if (it->second.last_use >= renderer_.draw_serial_) {
            continue;
        }
        {
            std::lock_guard lock(renderer_.res_mutex_);
            auto r = tex_res_.find(it->first);
            if (r != tex_res_.end() && r->second.pin > renderer_.unpinned_) {
                continue;
            }
            tex_res_.erase(it->first);
        }
        texture_bytes_ -= it->second.bytes;
        renderer_.retire(it->second.view);
        renderer_.retire(it->second.texture);
        textures_.erase(it);
    }
}

} // namespace tegra_gpu::metal::impl
