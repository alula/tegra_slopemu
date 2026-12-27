/*
 * Tegra X1 GM20B GPU core: the Metal renderer's render targets (TargetCache): color and depth targets by
 * id, made, uploaded to, read, copied and cleared; spare textures, layer arrays, depth words; presenting.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../core.h"
#include "../renderer.h"
#include "formats.h"
#include "renderer_types.h"
#include "settings.h"
#include "uma_buffer.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

class MetalRenderer;

/*
 * The color and depth targets draws draw to, by id. When their work is recorded and done is the renderer's:
 * a reference to it (renderer_), whose friend this is.
 */
class TargetCache {
public:
    TargetCache(MetalRenderer &renderer, Core &core, id<MTLDevice> device, UmaBufferPool &pool)
        : renderer_(renderer), core_(core), device_(device), pool_(pool)
    {
    }

    ~TargetCache();

    TargetCache(const TargetCache &) = delete;
    TargetCache &operator=(const TargetCache &) = delete;

    bool supports_target(uint32_t format) const;

    uint32_t target_pixel_format(uint32_t format) const;

    /* Bytes per texel of zeta format @format in memory (0 if unknown). */
    static uint32_t zeta_bytes(uint32_t format);

    /*
     * Depth targets in memory, as colour targets are (RenderTargetCache, by its ids): through a texture of
     * their texels as memory has them (depth_words), packed from or unpacked to the target (depth_convert). A spare
     * one of the size if any (retire_words), as each read or upload of a depth target needs one.
     */
    id<MTLTexture> depth_words(uint32_t format, uint32_t width, uint32_t height);
    /* Whether memory has the texels as Metal does: blits copy them, no depth_words nor depth_convert. */
    static bool depth_is_words(uint32_t format);

    /* Done with @words (depth_words) once what is recorded so far has run: spare from then on (spare_words). */
    void retire_words(id<MTLTexture> words);

    /* @words spare, the oldest let go past kSpareWordsBytes. */
    void spare_words(id<MTLTexture> words);

    /*
     * Encodes depth target @dt into @words (@pack), or @words into it, with those next to it (hold_depth). A pack may be
     * of some of its rows (@words has as many), those from @above.
     */
    void depth_convert(DepthTarget &dt, id<MTLTexture> words, bool pack, uint32_t above = 0);
    /*
     * Its samples as memory holds them (Surface::ms_x/y @ms_x, @ms_y), as MetalRenderer::ms_samples: a depth_words
     * packed from its multisample copy; nil if that is not the target as it is or not of those samples. (Measured of
     * ZF32 with 4 samples, no_output_probe m4_on_*; the other formats and counts by analogy, and as colour's.)
     */
    id<MTLTexture> depth_sample_words(DepthTarget &dt, uint32_t ms_x, uint32_t ms_y);

    /*
     * Several depth_convert's together: all their copies in one blit pass, all their kernels in one compute pass. In
     * order, but each kind before (packs) or after (unpacks) the other's.
     */
    static void encode_depth_packs(PassEncoders &x, const std::vector<DepthConvert> &packs);
    static void encode_depth_unpacks(PassEncoders &x, const std::vector<DepthConvert> &unpacks);

    void upload_target(uint64_t target_id, uint32_t format, const Surface &surface,
                       const std::vector<uint8_t> *raw);

    /*
     * A colour target's usage. Metal compresses a texture only if it is made neither for shaders to write nor to be
     * viewed in formats of another layout: only an @open one is made for both (and for atomics, where Metal has them).
     */
    static MTLTextureUsage target_usage(MTLPixelFormat pixel_format, bool open);

    /*
     * Open from the start up to so many pixels: loads and copies of a small target by the shader, in the compute pass
     * open at that point, save more than compression can (each encoder of its own leaves the GPU idle for 15-40 us).
     */
    static constexpr uint32_t kMostOpenPixels = 1u << 17;

    /* Whether a target of @width x @height at @place (Target::place) is to be open. */
    bool open_at(uint64_t place, uint32_t width, uint32_t height) const
    {
        return !compress_ || width * height <= kMostOpenPixels || open_places_.count(place);
    }

    static bool is_open(id<MTLTexture> texture) { return texture.usage & MTLTextureUsagePixelFormatView; }

    /* How a target of format @own is sampled as @viewed (SampledAs; with COMPRESS_TARGETS off as it says itself). */
    SampledAs sampled_as(MTLPixelFormat own, MTLPixelFormat viewed) const
    {
        return SampledAs(compress_ ? own : viewed, viewed);
    }

    /*
     * Before a draw or dispatch looks them up: the targets it stores to as images, or views in a format of another
     * layout, made anew as open ones if they are not (open_target). By what it binds alone, not by the GPU's pace: for
     * such a use a target written back is found whether that has landed or not (RenderTargetCache::find_texture). False
     * if one cannot be made: the draw or dispatch is to be left out.
     */
    bool open_targets(const std::vector<TextureData> &textures, const std::vector<ImageData> &images);

    /*
     * The LayeredImage of targets @parts (@volume: slices of a 3D texture, else layers of an array), if there is one or
     * @make, as they are now: those changed since are copied into it, which ends the pass open. Null if none.
     */
    LayeredImage *layered_image(const std::vector<uint64_t> &parts, bool volume, bool make);
    /* What that is to copy as another format opened, before a draw takes its attachments. False if one cannot be. */
    bool open_parts(const std::vector<uint64_t> &parts, bool volume, bool make);
    /* That as layered_image left it before the draw or dispatch at hand. */
    LayeredImage *find_layered(const std::vector<uint64_t> &parts, bool volume);
    static uint64_t layered_key(const std::vector<uint64_t> &parts, bool volume)
    {
        /* (All hashed as data: TextureCache::depth_copy_key.) */
        const uint64_t shape[2] = { volume, parts.size() };
        return hash_bytes(parts.data(), parts.size() * sizeof(parts[0]), hash_bytes(shape, sizeof(shape))) | 1;
    }
    /* A program is to store to @l: it is what its targets are from now on. */
    void layered_written(LayeredImage &l);
    /* Before @t's own texture is used (or a part of it replaced): what a LayeredImage has of it copied there. */
    void settle(Target &t)
    {
        if (t.newest) {
            settle_newest(t);
        }
    }
    /* Where target @t is as it is now, to be copied from. */
    struct Layer {
        id<MTLTexture> texture = nil;
        NSUInteger slice = 0, z = 0;
        /* @w x @h of it to @to, of level @level. */
        void copy(id<MTLBlitCommandEncoder> blit, const Layer &to, uint32_t level, uint32_t w, uint32_t h) const
        {
            [blit copyFromTexture:texture sourceSlice:slice sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, z)
                       sourceSize:MTLSizeMake(w, h, 1) toTexture:to.texture destinationSlice:to.slice
                 destinationLevel:level destinationOrigin:MTLOriginMake(0, 0, to.z)];
        }
    };
    static Layer layer_of(id<MTLTexture> texture, bool volume, uint32_t layer)
    {
        return { texture, volume ? 0 : layer, volume ? layer : 0 };
    }
    /* (Seen as @format, of as many bytes, to be copied to a texture of that; its own is to be open, if of another.) */
    Layer layer_of(Target &t, MTLPixelFormat format);
    /* @texture as @format: itself, or a view of it kept in @views (apart from the sampled ones'). */
    static id<MTLTexture> view_as(id<MTLTexture> texture, TargetViews &views, MTLPixelFormat format);
    /* LayeredImages not used for @idle frames shown let go. */
    void evict_layered(uint64_t idle);

    bool read_target(uint64_t target_id, const Surface &surface, std::vector<uint8_t> &raw);

    void read_targets(size_t n, const uint64_t *ids, const Surface *surfaces, std::vector<uint8_t> *const *raws,
                      bool *ok);

    /*
     * Showing a frame: the target's region copied to one of its layer's kPresentRing textures of its format,
     * then handed on (as a view without sRGB: the display shows the stored bytes) when the command buffer has run.
     * Each layer has textures of its own: the window keeps showing a layer's last frame while others present.
     */
    bool present_target(uint64_t target_id, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t transform,
                        uint32_t layer, void (*fn)(void *, void *, uint32_t, uint32_t), void *ctx);

    bool upload_target_over_reads(uint64_t target_id, uint32_t format, const Surface &surface,
                                  const std::vector<uint8_t> &raw, uint64_t size,
                                  const std::vector<ReadPiece> &pieces);

    bool upload_volume_over_reads(const TextureData &t, const ReadBytes &raw,
                                  const std::vector<ReadPiece> &pieces,
                                  const std::vector<TextureVolumeLevel> &levels);

    bool upload_target_from_read(uint64_t target_id, uint32_t format, const Surface &surface, uint64_t ticket,
                                 size_t index, uint64_t offset, uint64_t size);

    void clear_target(uint64_t target_id, const TargetClear &c);

    bool copy_target(uint64_t src, uint64_t dst, uint32_t sx, uint32_t sy, uint32_t dx, uint32_t dy, uint32_t w,
                     uint32_t h);

    bool blit_target(uint64_t src, uint64_t dst, const TargetBlit &blit);

    int depth_format(uint32_t format) const;

    bool clear_depth_target(const DepthClear &clear);
    /* clear_depth_target's, with what Metal can store ([0, 1]). */
    bool clear_depth_metal(const DepthClear &clear);

    void drop_target(uint64_t target_id);

    /* @t no longer in its TargetChain (release_target), which goes with the last. */
    void leave_chain(Target &t, bool deferred);

    /* @t's layer given back (release_target); its array, once none is taken (a run's kept: spare_runs_). */
    void release_layer(Target &t, bool deferred);

    /* As upload_target makes targets: depth ones not known (get_depth_target). */
    int can_sample_made_target(uint32_t target_format, const TextureFormat &format) const;

    /* Renderer::opens_target. */
    bool opens_target(uint32_t target_format, const TextureFormat &format) const;

    /* From target_res_, kept apart from what draws touch: asked between them, without RenderLock. */
    bool can_sample_target(uint64_t target_id, const TextureFormat &format) const;

    /*
     * The depth target at @key, made @width x @height (@layout: depth_row_layout). Resized (a dynamic
     * resolution) with its format and layout kept, it keeps the pixels both sizes hold, as memory would.
     */
    /* @filled: the caller sets all of a texture made anew, so a spare one (spare_target) will do. */
    DepthTarget *get_depth_target(uint64_t key, uint32_t width, uint32_t height, uint32_t format, uint64_t layout,
                                  bool filled = false);

    std::unordered_map<uintptr_t, LayerArray> layer_arrays_;
    std::unordered_map<uintptr_t, TargetChain> chains_; /* by their texture */

    /* Depth words (depth_words) the batch recorded uses, and those spare, oldest first. */
    std::vector<id<MTLTexture>> pending_words_, spare_words_;

    std::unordered_map<uint64_t, bool> depth_res_; /* has_depth_target's answer of each depth target */

    uint64_t frames_shown_ = 0; /* present_target's calls */

    std::unordered_map<uint64_t, Target> targets_;

    std::unordered_map<uint64_t, DepthTarget> depth_targets_;

    uint64_t depth_generation_ = 0;

private:
    MetalRenderer &renderer_;
    Core &core_;
    id<MTLDevice> device_;
    UmaBufferPool &pool_;

    static uint64_t words_bytes(id<MTLTexture> t);

    void settle_newest(Target &t);
    /* Whether @l can still have targets like @t (else they were made anew as something else). */
    static bool fits(const LayeredImage &l, const Target &t);
    /* Its targets settled, then its texture and views let go. */
    void release_layered(LayeredImage &l);
    std::unordered_map<uint64_t, LayeredImage> layered_; /* by a hash of their parts and kind */
    uint64_t layered_bytes_ = 0;
    /* More are let go, but for those of the draw or dispatch at hand. */
    static constexpr uint64_t kMaxLayeredBytes = 256ull << 20;

    /*
     * Where an upload to target @target_id of @format goes, made if need be: its texture, or a depth
     * target's words (end_upload unpacks them into it, and lets them go); nil if none. @bpr: its bytes per row.
     */
    id<MTLTexture> upload_dest(uint64_t target_id, uint32_t format, const Surface &surface, uint32_t &bpr,
                               bool words = true);

    void end_upload(uint64_t target_id, id<MTLTexture> dest);

    /*
     * After an upload of the target, of @size bytes at @offset of @raw: if @surface is multisampled, its multisample
     * copy (Target::ms), each sample as memory has it (its texture resolved from them), as ms_samples and
     * depth_sample_words write them back. Else a draw over some of the samples would lose the others' own.
     */
    void upload_samples(uint64_t target_id, const Surface &surface, id<MTLBuffer> raw, uint64_t offset, uint64_t size);

    /* Where @dest, if the colour target's own texture, has its view as words (Target::words); else null. */
    id<MTLTexture> *kept_words(uint64_t target_id, id<MTLTexture> dest);

    /*
     * @t's texture as a layer of a LayerArray, for @surface (of @w x @h, @bpp bytes a pixel), if it is a slice
     * of a 3D layout: the slice after the last target made (array_tail_) goes in the next layer of its array, else in
     * the first of a new one of as many layers as a block has slices. Nil if not (or too large).
     */
    id<MTLTexture> layer_target(Target &t, MTLPixelFormat pixel_format, uint32_t bpp, const Surface &surface,
                                uint32_t w, uint32_t h);

    /*
     * @t's memory (@raw, its row span as SurfaceWindow loads it) put in its layer by a draw in the render pass
     * open, which has its array attached (a layered pass): the pass goes on. A blit would end it, and a slice made as
     * the game draws it (each new, so each uploaded) would again be a pass of its own. Detiled here, into a linear
     * texture of the layer's format, drawn over the layer as it is. Only in a pass of that array alone (no other
     * attachment, so no other format and no depth state to keep), not multisampled.
     */
    bool upload_in_pass(uint64_t target_id, uint32_t format, const Surface &s, const uint8_t *raw, size_t raw_size);

    bool upload_in_pass(const Target &t, const Surface &s, uint32_t bpp, const uint8_t *raw, size_t raw_size);

    /*
     * As layer_target, for a target of a 2D layout (LayerArray::run): the one after the last made, as far away as the
     * registers say its texture's layers are, of its format and size, goes in the next layer of its array. The first of
     * such a run looks like any other target: it is moved in when the second comes, and gets its layer at once when it
     * is made again (runs_). Nil if in none, or too large. @t has no texture, words or views then.
     */
    id<MTLTexture> run_layer(uint64_t target_id, Target &t, MTLPixelFormat pixel_format, uint32_t bpp,
                             const Surface &surface, uint32_t w, uint32_t h);

    /* An array for a run of such targets, a spare one or new, in layer_arrays_; null if it cannot be made. */
    id<MTLTexture> run_array(MTLPixelFormat pixel_format, uint32_t w, uint32_t h);

    /* Gives @t layer @layer of run @array, with the words and views kept of it: its texture (nil: none made). */
    id<MTLTexture> take_layer(Target &t, id<MTLTexture> array, uint32_t layer);

    /* An array of @layers targets' textures; null if it cannot be made. */
    id<MTLTexture> new_layers(MTLPixelFormat pixel_format, uint32_t w, uint32_t h, uint32_t layers);

    /* What a run's array keeps, once encoded (@deferred) or now, and the array. */
    void release_run(LayerArray &a, bool deferred);

    /*
     * @tex (if any) kept for a target like it (spare_target), with its Target::words and views (it is sampled as
     * the same formats again: they were made and freed with each target); the oldest let go past the limits.
     */
    void keep_spare(id<MTLTexture> tex, id<MTLTexture> words = nil, TargetViews views = {});

    /* The words and views of @sp, once encoded. */
    void retire_views(const SpareTarget &sp);

    /*
     * A dropped target's texture of @pixel_format, @usage and size, if one is kept (spare_targets_): making a new
     * one costs more than many draws, and targets are often dropped and made again each frame. Its contents are
     * those of the old target; the caller sets them all. (Commands that used it before are ordered before those
     * after: one queue, tracked textures.) Its words and views into @views_of, a colour target's.
     */
    id<MTLTexture> spare_target(MTLPixelFormat pixel_format, MTLTextureUsage usage, uint32_t width, uint32_t height,
                                Target *views_of = nullptr);

    /*
     * @t's texture replaced by an open one with its contents; targets made at its place from then on are open. False,
     * and @t as it was, if none can be made.
     */
    bool open_target(Target &t);

    /* Releases @t's texture and views: once encoded (retire), unless @now (the encoder stopped). */
    void release_target(Target &t, bool deferred = true);

    static constexpr size_t kPresentRing = 3;

    PresentTexture present_[TEGRA_GPU_PRESENT_LAYERS][kPresentRing];

    size_t present_next_[TEGRA_GPU_PRESENT_LAYERS] = {};

    /* What each layer shows (present_target): the target, its generation and the part of it; and its copy. */
    struct ShownLayer {
        std::array<uint64_t, 6> what{};
        id<MTLTexture> view = nil; /* the last of present_'s: there until the next copy */
        std::shared_ptr<std::atomic<bool>> done; /* the copy is made, and given */
    };
    ShownLayer shown_[TEGRA_GPU_PRESENT_LAYERS];

    /* The array the last target made went into, and where the next slice after it is: what joins it. */
    ArrayTail array_tail_;

    static constexpr uint64_t kMaxLayerArrayBytes = 8ull << 20;

    /*
     * The latest first. A few: the levels of a texture a run's draws sample, made targets in between
     * (ResourceGatherer::target_parts), are runs of their own.
     */
    std::array<RunTail, 4> run_tails_;

    /* The first targets of runs seen (a hash of address, step and shape). */
    std::unordered_set<uint64_t> runs_;

    static constexpr size_t kMaxRuns = 4096; /* (what was forgotten is found again) */

    /*
     * A run's array has this many layers (a cube's faces fit; a longer run goes on in another), loaded and stored with
     * each pass, drawn or not: so only as large as that costs less than the passes it saves.
     */
    static constexpr uint32_t kRunLayers = 8;

    static constexpr uint64_t kMaxRunBytes = 512ull << 10;

    std::deque<LayerArray> spare_runs_; /* arrays of runs none is taken of, for the next like them, oldest first */

    static constexpr size_t kMaxSpareRuns = 32;

    std::deque<SpareTarget> spare_targets_; /* oldest first */

    const bool compress_ = setting_on(SET_COMPRESS_TARGETS);

    /* Where targets were once opened (Target::place): those made there again are open from the start. */
    std::unordered_set<uint64_t> open_places_;

    static constexpr size_t kMaxOpenPlaces = 4096; /* (what was forgotten is found again) */

    uint64_t spare_target_bytes_ = 0;

    /* Bounded by bytes: a frame drops and makes hundreds of small ones (64 let a third go and made anew). */
    static constexpr size_t kMaxSpareTargets = 1024;

    static constexpr uint64_t kMaxSpareTargetBytes = 256ull << 20;

    uint64_t spare_words_bytes_ = 0;

    static constexpr uint64_t kSpareWordsBytes = 64ull << 20;

    std::unordered_map<uint64_t, TargetRes> target_res_; /* can_sample_target's: targets with a texture */
};

} // namespace tegra_gpu::metal::impl
