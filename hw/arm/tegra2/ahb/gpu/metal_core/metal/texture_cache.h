/*
 * Tegra X1 GM20B GPU core: the Metal renderer's textures (TextureCache): those draws sample, kept by key
 * and evicted past a budget, made of targets where they are drawn to; depth targets sampled; images staged.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../core.h"
#include "../renderer.h"
#include "flat_map.h"
#include "renderer_types.h"
#include "settings.h"
#include "uma_buffer.h"

#include <cstdint>
#include <map>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

class MetalRenderer;
class TargetCache;

/*
 * The textures draws sample and the images they write. The targets and depth targets they are made of are
 * the target cache's (target_cache_); when their work is recorded and done, the renderer's (renderer_, whose
 * friend this is).
 */
class TextureCache {
public:
    TextureCache(MetalRenderer &renderer, Core &core, id<MTLDevice> device, UmaBufferPool &pool,
                 TargetCache &target_cache)
        : renderer_(renderer), core_(core), device_(device), pool_(pool), target_cache_(target_cache)
    {
    }

    ~TextureCache();

    TextureCache(const TextureCache &) = delete;
    TextureCache &operator=(const TextureCache &) = delete;

    /* A seq with the top bit set is of memory with reads over it (upload_volume_over_reads): that one only. */
    bool has_texture(uint64_t key, uint64_t seq) const;

    bool revalidate_texture(uint64_t key, uint64_t seq, uint64_t hash);

    int draw_depth_target(const DrawInput &in) const;

    /* From depth_res_, kept apart from what draws touch: asked between them, without RenderLock. */
    bool has_depth_target(uint64_t key, uint32_t width, uint32_t height) const;

    /* What texture @t samples: a cached upload, or a view of the render target it is; nil if none. */
    id<MTLTexture> texture_of(const TextureData &t);

    /*
     * Of a texture a pass may be drawing to, a target or a depth target sampled as it is: the texture (texture_of),
     * the one it is a view of, which is what passes attach, and its slice there (as root_texture finds them, asking
     * Metal). None (nil) of any other: those are textures of the renderer's own (of memory, or copies), never attached.
     * @run: the array it is a layer of, which layered passes attach (LayerArray::run; @root is then the layer).
     */
    struct Attachable {
        id<MTLTexture> texture = nil, root = nil;
        NSUInteger slice = 0;
        id<MTLTexture> run = nil;
    };
    Attachable attachable_of(const TextureData &t);

    /* What the current draw samples for @tex: its copy, if copy_sampled_targets made one. */
    id<MTLTexture> sampled(id<MTLTexture> tex) const;

    /* Whether a copy made for pass @pass with @barriers texture barriers is sampled as it is (FeedbackCopy). */
    bool feedback_current(uint64_t pass, uint64_t barriers, const DrawInput &in) const;

    /*
     * A draw sampling a target it draws into (or its resolve) samples a copy of it made before the draw: the
     * hardware's texture reads see what was there before (a pixel read before it is drawn), Metal's reads of a
     * pass's attachment are undefined (they changed from run to run). Ends the pass, if a copy is made.
     *
     * A copy made for the pass still open is sampled again, without a texture barrier since (Core::texture_barrier):
     * reads see the pass's earlier draws only after one. In a field, ~92% of the copies made before draws sampling
     * what they draw into (a pass ended for each) came with no barrier since the last.
     *
     * Nor is one made again while nothing has written its target since, whatever passes and barriers came, where
     * @before tells the target's generation (a target of its own, one sample a pixel); nor because the pass ended for a
     * copy of another target.
     */
    void copy_sampled_targets(const DrawInput &in, const PassTargets &pt, const TargetsBefore &before);

    /*
     * The textures of feedback copies dropped, oldest first, for the next copies: a frame copying more targets than
     * are kept made and freed each copy's texture and views, wired and unwired by the kernel each time. What a copy
     * holds is of the pass open only, and Metal orders the copying into it after the passes that sampled it before.
     */
    CopyTexture copy_texture(id<MTLTexture> base);
    /* @c's view as @tex, a view of what it is a copy of from its slice @slice on. */
    static id<MTLTexture> copy_view(CopyTexture &c, id<MTLTexture> tex, NSUInteger slice);
    void keep_copy(CopyTexture &&c);
    void retire_copy(CopyTexture &c);

    /*
     * What @images are bound as, by image: their targets, textures over what is bound of the draw's or dispatch's
     * storage buffers (@storage, by storage buffer) for image buffers (without one, over new buffers holding their
     * texels: @staged, by image, else nil), retired once encoded (@temps), (array and 3D images) LayeredImages, or new
     * textures of their texels (ImageData::layers: in @staged); a stand-in for those nothing can be bound as. Atomics
     * need a texture made for them (of an R32 integer format): on another, given @atomic_copies, a copy made for them,
     * copied back after (the caller's); else a stand-in.
     */
    std::vector<id<MTLTexture>> stage_images(const std::vector<ImageData> &images,
                                             const std::vector<StorageBind> &storage,
                                             std::vector<id<MTLResource>> &staged,
                                             std::vector<id<MTLTexture>> &temps,
                                             std::vector<AtomicCopy> *atomic_copies);

    /* Copies @copies made for atomics (stage_images) in (from their textures), or back. */
    static void encode_atomic_copies(EncCtx &x, const std::vector<AtomicCopy> &copies, bool back);

    /*
     * After the draw or dispatch of @images (stage_images): those of layers are what it stored from now on. Of those in
     * @staged, once @done: the written ones' texels, and @staged's back; else (none written) only that.
     */
    void unstage_images(std::vector<ImageData> &images, const std::vector<id<MTLResource>> &staged, bool done);

    /*
     * What @textures sample, made current on the renderer first: uploaded, or assembled from the targets
     * and depth targets that hold them (each ending the render pass open). And @images of layers, likewise.
     */
    void prepare_textures(const std::vector<TextureData> &textures, const std::vector<ImageData> &images);

    /*
     * The colour targets the draw being recorded draws to, before its textures are prepared: none (a dispatch's, or a
     * draw's before they are known), then each. A TargetChain is sampled where it is only by draws to it (chain_view).
     */
    void drawing_none()
    {
        drawn_count_ = 0;
        drawn_chain_ = false;
        /* (What the draw before did: in the pass its recording left open.) */
        chain_sampled_ |= std::exchange(sampling_, false);
        chain_stored_ |= std::exchange(storing_, false);
    }
    /*
     * The draw's images, after its targets: one that stores to a chain samples none where it is (it reads what was
     * there before it), and is not in a pass with a draw that did (fragments of two draws have no order).
     */
    void drawing_images(const std::vector<ImageData> &images);

    /* A pass ended: what it sampled of chains or stored to them is in order with what follows. */
    void pass_ended() { chain_sampled_ = chain_stored_ = false; }

    void drawing(uint64_t target_id, const Target &t)
    {
        drawn_[drawn_count_++] = { target_id, t.chain, t.chain_level };
        drawn_chain_ |= t.chain != nil;
    }

    /* Before a draw's targets are looked up: the chains found worth it since the last (assemble_texture) made. */
    void make_chains()
    {
        if (!chains_wanted_.empty()) {
            make_wanted_chains();
        }
    }

    void evict_depth();

    /* The swizzled views of depth texture @tex are no longer needed. */
    void drop_depth_views(id<MTLTexture> tex);

    /* @lin: a 3D texture's texels, already detiled there (@levels), not @t's data. */
    void upload_texture(const TextureData &t, id<MTLBuffer> lin = nil,
                        const std::vector<VolumeLinear> *levels = nullptr);

    /*
     * A texture of @tex's type and size (each level, layer and slice), all 1.0: sampled as @tex is, how much
     * of the sample was of it, not its border (MSL::kCoverageTextureBase). Kept by shape.
     */
    id<MTLTexture> coverage_of(id<MTLTexture> tex);

    /*
     * Too many textures, or too large (max_texture_bytes_): the quarter least recently sampled go (not this
     * draw's). All but this draw's went before: the next frames uploaded hundreds again, stalling the GPU for a few
     * frames each time (a race: every few seconds, as it reached 1 GiB).
     */
    void evict_textures();

private:
    MetalRenderer &renderer_;
    Core &core_;
    id<MTLDevice> device_;
    UmaBufferPool &pool_;
    TargetCache &target_cache_;

    /*
     * Depth @tex sampled without comparison: a view with its TIC's swizzle (texture_swizzle), kept by texture
     * and swizzle; with comparison, @tex (as it is compared).
     */
    id<MTLTexture> depth_swizzled(const TextureData &t, id<MTLTexture> tex);

    /* Image @img's target, seen as its format (a view of it, unless of that format); nil if none. */
    id<MTLTexture> image_of(const ImageData &img);
    /* A shared texture of @img's texels (ImageData::layers), as @pf; the caller's to release. */
    id<MTLTexture> stage_texels(const ImageData &img, MTLPixelFormat pf);

    /*
     * Depth targets and their copies not drawn to or sampled for kDepthIdleFrames shown: dropped. With a
     * dynamic resolution a game's depth buffers move about memory as they change size, each address a target
     * that would otherwise stay.
     */
    static constexpr uint64_t kDepthIdleFrames = 300;

    /*
     * The depth texture @t samples, the target itself or its DepthArray (nil if none yet), and a number that
     * changes whenever what it holds may have.
     */
    id<MTLTexture> depth_texture_of(const TextureData &t, uint64_t &generation);
    /* @target as texture @t (its format and swizzle): a view, made when first asked for. */
    id<MTLTexture> target_view(Target &target, const TextureData &t);

    /* Whether copy_stencil would copy nothing for @t. */
    bool stencil_current(const TextureData &t);

    /* @t's StencilCopy made again from its depth texture. */
    void copy_stencil(const TextureData &t);

    /* A texture whose levels and layers are render targets (TextureData.parts), copied from them. */
    /* Whether the texture assemble_texture last made for @t is of its parts as they are now. */
    bool assembled_current(const TextureData &t);

    /* Whether depth texture @t is of layers (an array or a cube: faces), each a depth target (depth_layers). */
    static bool depth_layered(const TextureData &t);

    /* Whether @t, of depth target @base, is sampled from a copy (DepthArray): layered, or smaller. */
    static bool depth_copied(const TextureData &t, const DepthTarget &base);

    /*
     * The DepthArray of @t: by its target and its layers, not its size (which a dynamic resolution changes
     * all the time: one copy, made again at the new size, not one more each time).
     */
    static uint64_t depth_copy_key(const TextureData &t);

    /* The depth targets copied into @t's DepthArray, a slice each. */
    static std::vector<uint64_t> depth_sources(const TextureData &t);

    /*
     * Whether depth target @dt can be a slice's source for @t (of format @fmt): of any size, its corner
     * copied (a texture larger than it reads depth 1 past it, or what an earlier copy left there).
     */
    static bool depth_source_fits(const DepthTarget &dt, const TextureData &t, MTLPixelFormat fmt);

    /* Whether assemble_depth_array would copy nothing for @t. */
    bool depth_array_current(const TextureData &t);

    void assemble_texture(const TextureData &t);
    /* If @t.parts are a LayeredImage's: that, as @t samples it, its texture. Else false (assemble_texture then). */
    bool view_layered(const TextureData &t);

    /* The highest level of @t (of @levels) that is read: by its sampler's clamps, unless read past it. */
    static uint32_t highest_level(const TextureData &t, uint32_t levels);

    /*
     * A texture of @t.parts whose targets are a TargetChain, for a draw to a level of it past those it reads: the
     * chain's levels it reads, where they are. Else nil: sampled as assembled. (Not by draws to other targets: Metal
     * compresses the copy, not a chain that images are stored to, and it is made once for all of them.)
     */
    id<MTLTexture> chain_view(const TextureData &t);

    /* Whether the draw being recorded draws to levels of @t.parts, and only to such as it does not read. */
    bool draws_past_read(const TextureData &t) const;

    /*
     * The targets @parts, the levels of @layers layers each, moved into one texture (TargetChain), if they fit; open
     * (TargetCache::target_usage) if @open or any of them is.
     */
    void make_chain(const std::vector<uint64_t> &parts, uint32_t layers, bool open);

    void make_wanted_chains();

    /* @tex (the reference its), of @parts, as @t samples it: @t's texture. */
    void cache_assembled(const TextureData &t, id<MTLTexture> tex, const SampledAs &as, uint32_t levels,
                         std::vector<std::pair<uint64_t, uint64_t>> parts, bool layered);

    /* @c as @key's texture (the one it replaces released), counted in texture_bytes_. */
    void cache_texture(uint64_t key, CachedTexture &&c);

    void assemble_depth_array(const TextureData &t);

    /*
     * A buffer texture: a view of the buffer that has its bytes (a region's, a claimed read's, else staged), as
     * @t.key's texture of this draw (in buffer_textures_). Formats Metal cannot view a buffer as bind
     * nothing.
     */
    void bind_texture_buffer(const TextureData &t);
    /* The view of @slice's buffer that is @t, a reference for the caller; kept for the next draws if @keep. */
    id<MTLTexture> buffer_view(const TextureData &t, const UmaSlice &slice, bool keep);

    mutable FlatMap<TexRes> tex_res_;

    uint64_t texture_bytes_ = 0; /* of textures_ (CachedTexture.bytes) */

    /*
     * Their most, SWVM_TEXTURE_CACHE_MB (default 1 GiB; 3 GiB with gpu_exact, whose decoded block formats are
     * 2-8 times their blocks' size: BotW's no longer fit 1 GiB, and evicting them each frame cost a third of its
     * frame rate). A race caches ~350 MB, of which 110-160 MB are sampled in any few seconds; uploads all but stop
     * once it has started.
     */
    uint64_t max_texture_bytes_ = [] {
        const uint64_t mb = uint64_t(setting_number(SET_TEXTURE_CACHE_MB));
        return (mb ? mb : gpu_exact() ? 3072ull : 1024ull) << 20;
    }();

    /* A texture of the small caches below, and the last draw or dispatch it was for (draw_serial_). */
    struct SmallEntry {
        id<MTLTexture> texture = nil;
        uint64_t last_use = 0;
    };

    /* Room for one more in @cache: once it has @most, all go but those the draw being recorded has looked up. */
    template <typename Map> void make_room(Map &cache, size_t most);

    /* bind_texture_buffer's, by key: those of draw or dispatch buffer_textures_draw_. */
    std::vector<std::pair<uint64_t, id<MTLTexture>>> buffer_textures_;
    uint64_t buffer_textures_draw_ = 0;

    /*
     * Views of buffers that stay for more than a draw (buffer_view), a reference to the buffer held with each, so that
     * one at its address is that one. Those the last kViewBatches batches have not used go: a buffer let go of
     * elsewhere is kept no longer than about as long as the GPU may still use it.
     */
    struct BufferView {
        id<MTLBuffer> buffer;
        uint64_t offset;
        uint32_t texels;
        MTLPixelFormat format;
        bool operator==(const BufferView &) const = default;
        struct Hash {
            size_t operator()(const BufferView &v) const
            {
                return ((uint64_t(uintptr_t(v.buffer)) >> 4) ^ v.offset * 0x9e3779b97f4a7c15ull ^
                        uint64_t(v.texels) << 20 ^ uint64_t(v.format)) * 0xff51afd7ed558ccdull >> 7;
            }
        };
    };
    struct KeptView {
        id<MTLTexture> texture;
        uint64_t batch; /* last used in */
    };
    std::unordered_map<BufferView, KeptView, BufferView::Hash> buffer_views_;
    static constexpr uint64_t kViewBatches = 2;
    uint64_t views_swept_ = 0; /* (batch_ then) */
    /* The buffer textures of draws before this one, and views as above, let go of. */
    void drop_buffer_textures();

    std::unordered_map<uint64_t, DepthArray> depth_arrays_;

    std::unordered_map<uint64_t, StencilCopy> stencil_copies_; /* by depth_copy_key */

    std::unordered_map<uint64_t, CachedTexture> textures_;

    struct Drawn {
        uint64_t target_id;
        id<MTLTexture> chain;
        uint32_t level;
    };
    Drawn drawn_[kNumRenderTargets];
    uint32_t drawn_count_ = 0;
    bool drawn_chain_ = false; /* any of a chain */
    bool sampling_ = false, storing_ = false; /* the draw being recorded: a chain_view, an image of a chain's level */
    bool chain_sampled_ = false, chain_stored_ = false; /* the draws before it in the pass open (or the one before) */

    struct ChainWanted {
        std::vector<uint64_t> parts;
        uint32_t layers;
        bool open; /* to be viewed in a format of another layout */
    };
    std::vector<ChainWanted> chains_wanted_; /* make_chain's */
    /* A target moved this often, each within so many frames of the last, is of textures that share it: left a while. */
    static constexpr uint32_t kMostChained = 4;
    static constexpr uint64_t kChainedFrames = 1800;

    std::unordered_map<uint64_t, SmallEntry> coverages_; /* coverage_of */

    /* depth_swizzled's views, by texture and swizzle (each keeps its texture: drop_depth_views). */
    static constexpr size_t kMaxDepthViews = 64;

    std::map<std::pair<uintptr_t, uint32_t>, SmallEntry> depth_views_;

    static constexpr size_t kMaxCoverages = 64;

    std::vector<CopyTexture> spare_copies_; /* oldest first */
    uint64_t spare_copy_bytes_ = 0;
    static constexpr size_t kMaxSpareCopies = 64;
    static constexpr uint64_t kMaxSpareCopyBytes = 128ull << 20;
};

} // namespace tegra_gpu::metal::impl
