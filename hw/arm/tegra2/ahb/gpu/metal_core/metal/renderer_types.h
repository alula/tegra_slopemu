/*
 * Tegra X1 GM20B GPU core: the Metal renderer's data of textures, render targets and reads, and its encoder
 * thread's context (EncCtx, Op): for the renderer and the classes it is made of.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../renderer.h"
#include "detiler.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

struct PresentTexture {
    id<MTLTexture> texture = nil, view = nil;
    uint32_t width = 0, height = 0;
    MTLPixelFormat format = MTLPixelFormatInvalid;
};

/* A texture's copy for atomics on it (stage_images), through @via if not of its format. */
struct AtomicCopy {
    id<MTLTexture> from = nil, copy = nil;
    id<MTLBuffer> via = nil;
    NSUInteger row = 0, image = 0;
};

/* A draw's attachments (each loaded and stored): a descriptor of them is made only for a new pass. */
struct PassTargets {
    id<MTLTexture> color[kNumRenderTargets] = {};
    /* What @color are views of (Target::root), or they themselves. */
    id<MTLTexture> color_root[kNumRenderTargets] = {};
    id<MTLTexture> depth = nil, stencil = nil;
    /* With multisample attachments (Target::ms), the textures they are resolved into. */
    id<MTLTexture> color_resolve[kNumRenderTargets] = {};
    id<MTLTexture> depth_resolve = nil;
    /* Of integer targets, resolved by end_pass (Metal resolves none). */
    bool integer_resolve[kNumRenderTargets] = {};
    /*
     * Of 8 samples, the later four's (Target::ms_later; Metal has 4 at most here): the pass is drawn a second time
     * into these as it ends (EncCtx::later), with those samples' locations; end_pass resolves the colours of both.
     */
    id<MTLTexture> color_later[kNumRenderTargets] = {};
    id<MTLTexture> depth_later = nil; /* (and stencil) */
    /* With no attachment: the pass's size and samples. */
    uint32_t width = 0, height = 0, samples = 1;
    /*
     * A layered pass (LayerArray): @color's array attached whole (@layers of it), the draw's layer chosen
     * by its vertex function (layered_vertex); else nil, 0.
     */
    id<MTLTexture> color_array[kNumRenderTargets] = {};
    uint32_t layers = 0;
    /*
     * Multisampled: the samples' locations (SET_MULTISAMPLE_SAMPLE_LOCATIONS' first two words: sample i's x in bits
     * 8i + 3..8i, y in 8i + 7..8i + 4, in sixteenths of the pixel) and how many there are; else 0, 0.
     */
    uint64_t sample_locations = 0;
    uint32_t location_samples = 0;
    /*
     * The console's samples for each of Metal's that passes: more than one of 16 samples, or with SET_ANTI_ALIAS_ENABLE
     * off, when a pixel is drawn with one and counts as all the target's (measured of 4, no_output_probe m4_off_*).
     */
    uint32_t counted_samples = 1;
    /* What the draw replaces all of (replaced_attachments), not loaded by a pass it begins: as DrawInput::replaced. */
    uint32_t replaced = 0;
};

/*
 * The generations of a draw's targets before it (Target::generation); 0: not told, of multisampled and layered targets,
 * and of those in a run or a chain, whose texture other targets write too.
 */
struct TargetsBefore {
    uint64_t color[kNumRenderTargets] = {}, depth = 0;
};

/* The draws counting samples a pass takes (MetalRenderer::render_encoder). */
constexpr uint32_t kVisibilitySlots = 512;

/*
 * What is set in a render pass (encode_draw), so that a draw sets only what differs from the ones before it: most
 * repeat their pipeline, state and textures, and Metal looks for no such repeats (a set costs the same again, and
 * makes the draw emit all of its kind again). Whatever sets anything there other than through this forgets it.
 * Objects by address: none that may be set here is released before the pass has ended (EncCtx::release_after_pass; its
 * buffers before their batch is done), so no new one has an address known here.
 */
struct PassState {
    static constexpr uint32_t kBuffers = 31, kTextures = 128, kSamplers = 16; /* Metal's, of a stage */
    struct Stage {
        uintptr_t buffers[kBuffers], textures[kTextures], samplers[kSamplers];
        NSUInteger offsets[kBuffers];
    };
    Stage vertex, fragment;

    /* The rest, each as last set if its bit of @known is. */
    enum Kind : uint32_t {
        kPipeline = 1, kDepthStencil = 2, kStencilRef = 4, kDepthBias = 8, kWinding = 16, kCull = 32, kDepthClip = 64,
        kFill = 128, kViewports = 256, kBlend = 512, kDrawState = 1024,
    };
    uint32_t known;
    uintptr_t pipeline, depth_stencil;
    uint32_t stencil_ref[2];
    float depth_bias[3], blend[4];
    MTLWinding winding;
    MTLCullMode cull;
    MTLDepthClipMode depth_clip;
    MTLTriangleFillMode fill;
    uint32_t viewports; /* how many, of both */
    MTLViewport viewport[16];
    MTLScissorRect scissor[16];
    alignas(16) uint8_t draw_state[512]; /* MslDrawState's bytes, of both stages (encode_draw) */

    PassState() { forget(); }

    void forget()
    {
        /* (all bits set: no object's address) */
        std::memset(&vertex, 0xff, sizeof(vertex));
        std::memset(&fragment, 0xff, sizeof(fragment));
        known = 0;
    }

    /* Whether @want, of kind @k, is to be set: @have is it then. By its bytes. */
    template <typename T> bool change(Kind k, T &have, const T &want)
    {
        if ((known & k) && !std::memcmp(&have, &want, sizeof(T))) {
            return false;
        }
        known |= k;
        std::memcpy(&have, &want, sizeof(T));
        return true;
    }

    static bool change(uintptr_t &have, id want)
    {
        return std::exchange(have, uintptr_t(want)) != uintptr_t(want);
    }
};

/* The encoder thread's: recorded operations encode on it in order. */
struct EncCtx final : PassEncoders {
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> cmd_ = nil;
    id<MTLRenderCommandEncoder> pass = nil; /* the render pass open (render_encoder) */
    /* Of 8 samples: the pass of the later four (PassTargets::color_later), retained, and what it is to draw. */
    MTLRenderPassDescriptor *later = nil;
    std::vector<std::function<void(EncCtx &)>> later_ops;
    uint32_t first_sample = 0; /* of the pass open: 4 as the later four are drawn */
    PassState state; /* what @pass has set */
    /* The open pass counts the samples of the draws to come at @offset of its visibility buffer, or none. */
    void count_samples(bool counting, NSUInteger offset);
    void end_pass();
    /*
     * @obj released, once the pass open has ended: PassState compares by address, and Metal does not say that a command
     * buffer keeps a binding replaced since, or one no draw used (it does: measured).
     */
    void release_after_pass(id obj)
    {
        if (pass) {
            released_.push_back(obj);
        } else {
            [obj release];
        }
    }
    std::vector<id> released_;

    id<MTLSharedEvent> chain = nil; /* SWVM_GPU_CHAIN: signalled with each batch's number once it is done */
    uint64_t chain_n = 0;
    /*
     * What goes before all of the batch being recorded (merge_pieces): in a command buffer of its own, committed just
     * before the batch's, so that no pass of that ends for it.
     */
    struct Before final : PassEncoders {
        EncCtx &x;
        id<MTLCommandBuffer> cmd = nil;
        explicit Before(EncCtx &ctx) : x(ctx) {}
        /* It, whole, retained; nil if there is nothing. */
        id<MTLCommandBuffer> take()
        {
            end_encoders();
            return std::exchange(cmd, nil);
        }

    private:
        id<MTLCommandBuffer> begin() override
        {
            end_encoders();
            if (!cmd) {
                cmd = [[x.queue commandBuffer] retain];
                if (x.chain) {
                    [cmd encodeWaitForEvent:x.chain value:x.chain_n];
                }
            }
            return cmd;
        }
    } before{ *this };
    /* The command buffer, for anything but compute() and blit(): their passes ended, the clears encoded. */
    id<MTLCommandBuffer> cmd()
    {
        end_encoders();
        if (!clears_.empty()) {
            encode_clears();
        }
        return buffer();
    }

    /*
     * All of a target cleared: held back, for the render pass that comes next to clear it as it loads it
     * (render_pass), as the GM20B's clear is no pass of its own either. If something else comes next, it is a pass
     * first (cmd).
     */
    struct Clear {
        id<MTLTexture> texture = nil; /* (retained while held back: its target may be dropped meanwhile) */
        bool color = false, depth = false, stencil = false;
        /* Whether a pass of its own has the other of depth and stencil attached too (kept). */
        bool has_depth = false, has_stencil = false;
        MTLClearColor value{};
        double depth_value = 1.0;
        uint32_t stencil_value = 0;
    };
    void clear(const Clear &c)
    {
        end_encoders();
        [c.texture retain];
        clears_.push_back(c);
    }

    ~EncCtx()
    {
        for (const Clear &c : clears_) {
            [c.texture release];
        }
    }

    /* A render pass of @rpd, the clears held back of what it loads its load actions, retained. */
    id<MTLRenderCommandEncoder> render_pass(MTLRenderPassDescriptor *rpd);

private:
    id<MTLCommandBuffer> begin() override { return cmd(); }
    id<MTLCommandBuffer> buffer()
    {
        if (!cmd_) {
            cmd_ = [[queue commandBuffer] retain];
            if (chain) {
                [cmd_ encodeWaitForEvent:chain value:chain_n];
            }
        }
        return cmd_;
    }
    void encode_clears();
    std::vector<Clear> clears_;
};
using Op = std::function<void(EncCtx &)>;

/* A storage buffer bound: at @offset of @buf (a pending write's, StorageBufferData::from_offset). */
struct StorageBind {
    id<MTLBuffer> buf = nil;
    uint64_t offset = 0;
};

struct CachedTexture {
    id<MTLTexture> texture = nil;
    id<MTLTexture> view = nil;
    uint64_t seq = 0;
    uint64_t hash = 0; /* TextureData.hash of what was uploaded; 0 if none */
    bool assembled = false; /* by assemble_texture */
    std::vector<std::pair<uint64_t, uint64_t>> parts; /* assembled from: target ids, generations */
    uint32_t past_reads = 0; /* times it was, of the same targets, for a draw to another level (make_chain) */
    uint64_t last_use = 0; /* draw_serial_ of the last draw that sampled it (texture_of) */
    uint64_t bytes = 0; /* its allocated size, in texture_bytes_ */
    bool layered = false; /* @texture is a LayeredImage's: never copied into here */
};

/* Views of a target as textures and images see it, by pixel format and swizzle (TextureCache::target_view). */
using TargetViews = std::unordered_map<uint64_t, id<MTLTexture>>;

struct Target {
    id<MTLTexture> texture = nil;
    id<MTLTexture> words = nil; /* its view as words, once needed (Detiler::kept_view): goes with it, spare too */
    uint64_t generation = 0; /* changes whenever it may have been written (as DepthTarget's) */
    uint32_t format = 0;
    MTLPixelFormat pixel_format = MTLPixelFormatInvalid;
    bool is_integer = false;
    uint32_t width = 0;
    uint32_t height = 0;
    /*
     * Its multisample copy, which antialiased passes draw into, resolved into @texture as they end: of
     * @texture as it is while @ms_generation is @generation (else made again from it, ms_copy).
     */
    id<MTLTexture> ms = nil;
    id<MTLTexture> ms_later = nil; /* samples 4 to 7 of 8, @ms the first four; else nil */
    uint64_t ms_generation = 0;
    TargetViews views; /* these go with it, spare too, as @words */
    /* Of a LayerArray: that array (@texture a 2D view of its layer @layer), else nil. @run: LayerArray's. */
    id<MTLTexture> array = nil;
    uint32_t layer = 0;
    bool run = false;
    uint64_t cleared = ~0ull; /* the last pass (pass_serial_) before its last whole clear */
    /* Of a TargetChain: its texture (@texture a 2D view of its level @chain_level, layer @layer), else nil. */
    id<MTLTexture> chain = nil;
    uint32_t chain_level = 0;
    uint32_t chained = 0; /* the times it was moved into one, lately (kChainedFrames) */
    uint64_t chained_at = 0; /* frames_shown_ when last moved */
    uint64_t place = 0; /* a hash of where it is and its format (TargetCache::open_places_) */
    /* Not 0: it is as layer @newest_layer of that LayeredImage (its key), stored to there, not as @texture. */
    uint64_t newest = 0;
    uint32_t newest_layer = 0;
    /*
     * What passes that draw to @texture attach, whole or a layer of: no view itself, but of a chain, whose levels are
     * attached each on its own, or of a run, whose array is only attached for draws that read none of it.
     */
    id<MTLTexture> root() const { return array && !run ? array : texture; }
};

/*
 * Targets that are the levels and layers of one texture (TextureData::parts), as levels and layers of one of Metal's
 * (TextureCache::make_chain): a level drawn from the one before samples that where it is, where it would be copied into
 * a texture of all of them first, a blit between each two passes (measured: a game's ground, 8 layers of 4 levels
 * made anew one after another, 90 to 230 such copies in one frame of ten).
 */
struct TargetChain {
    id<MTLTexture> texture = nil;
    uint32_t used = 0; /* the targets in it */
    std::unordered_map<uint64_t, id<MTLTexture>> views; /* it as textures sample it (TextureCache::chain_view) */
};

/*
 * An array or 3D image's targets (ImageData::parts) as the layers or slices of one texture, which programs load from
 * and store to. What they stored stays here (Target::newest) until something uses that target by itself
 * (TargetCache::settle): the next dispatch on the image, and draws that sample it, copy nothing.
 */
struct LayeredImage {
    uint64_t key = 0; /* (TargetCache::layered_'s) */
    id<MTLTexture> texture = nil;
    std::vector<std::pair<uint64_t, uint64_t>> parts; /* its targets, and their generations as it has them */
    bool volume = false;
    TargetViews views; /* it as images see it, by pixel format */
    uint32_t texel_bytes = 0;
    uint64_t bytes = 0;
    uint64_t last_use = 0, last_shown = 0; /* draw_serial_, frames_shown_ */
};

/*
 * Targets that are consecutive slices of one 3D block-linear layout (2D targets a GOB run apart in a block
 * of depth, as games draw a volume slice by slice; or a volume target's slices), as the layers of one 2D array:
 * draws to them one after another go in one layered pass (render_encoder), where each would be a pass of its
 * own, which costs a small target's draw many times its pixels' work (measured: 176 draws of a 64x32 target,
 * 233 ms as passes, 15 ms as one layered pass). Each target is its own layer (a view of it), so which targets
 * share an array changes no contents: only how they are drawn.
 *
 * Or (@run) small targets that are consecutive layers of one 2D layout, each as far from the last as the registers say
 * the layers are, as games blur a cube map: face after face, a draw each (TargetCache::run_layer). Unlike slices,
 * they are also drawn one from another: those draws attach their one layer (MetalRenderer::layered_draw).
 */
struct LayerArray {
    id<MTLTexture> texture = nil;
    std::vector<bool> taken;
    uint32_t used = 0;
    bool run = false;
    /* A run's layers not taken: what the target last there had (Target::texture, words, views), for the next. */
    struct Layer {
        id<MTLTexture> texture = nil, words = nil;
        TargetViews views;
    };
    std::vector<Layer> kept;
};

/* A target a run may go on from, the last made of it: where it is, its layers' distance, its shape, its id, its layer if any. */
struct RunTail {
    uint64_t address = 0, step = 0;
    MTLPixelFormat pixel_format = MTLPixelFormatInvalid;
    uint32_t width = 0, height = 0;
    uint64_t target = 0;
    id<MTLTexture> array = nil;
    uint32_t layer = 0;
};

struct ArrayTail {
    id<MTLTexture> array = nil;
    uint32_t layer = 0;
    uint64_t address = 0;
    uint32_t z = 0;
    uint32_t step = 0;
};

/* Its texture's format, size and bytes as plain values: looked through without asking Metal. */
struct SpareTarget {
    id<MTLTexture> texture, words; /* (Target's) */
    TargetViews views;
    MTLPixelFormat pixel_format;
    MTLTextureUsage usage;
    uint32_t width, height;
    uint64_t bytes;
};

struct DepthTarget {
    id<MTLTexture> texture = nil;
    uint64_t generation = 0; /* changes whenever it may have been written */
    uint32_t format = 0;
    MTLPixelFormat pixel_format = MTLPixelFormatInvalid;
    bool has_depth = false;
    bool has_stencil = false;
    uint32_t width = 0;
    uint32_t height = 0;
    id<MTLTexture> ms = nil, ms_later = nil; /* as Target's */
    uint64_t ms_generation = 0;
    uint64_t layout = 0; /* depth_row_layout */
    uint64_t last_use = 0; /* frames_shown_ when last drawn to or sampled (evict_depth) */
    bool cached = false;   /* one of RenderTargetCache's, which drops it (not evict_depth) */
    /* X8Z24's X bytes (a byte a texel) as memory had them when unpacked: draws and clears leave them as they are
     * on the console (measured), so they go back with the depth (depth_convert). */
    id<MTLBuffer> x_bytes = nil;
};

/* A depth target's texels to or from its words, through @buf (TargetCache::depth_convert). */
struct DepthConvert {
    id<MTLComputePipelineState> pso;
    id<MTLTexture> words, texture;
    id<MTLBuffer> buf, x_bytes; /* DepthTarget::x_bytes, nil if none */
    uint32_t width, height, format, depth_bpp;
    uint64_t stencil_at; /* the stencil's (X8Z24: the X bytes') place in @buf */
    bool has_depth, has_stencil;
    uint32_t above = 0; /* of a pack of some rows, @height of them: those of @texture above */
    /* Packed from a multisample copy (DepthTarget::ms, ms_later), each sample: @width and @height count those. Its
     * pixels' @x_bytes for each of their samples; of depth with stencil, @texture's stencil goes through there. */
    id<MTLTexture> ms = nil, ms_later = nil;
    uint32_t ms_x = 0, ms_y = 0;
    id<MTLComputePipelineState> depth_samples = nil, stencil_samples = nil, byte_samples = nil;
};

/*
 * A depth array, sampled: the depth targets of its layers, copied into the slices of one array
 * texture (those changed since the last copy). Slices with no target yet read as depth 1.
 * Also a depth texture smaller than its target (dynamic resolution): the corner it is, copied
 * into a texture of its size, so that its coordinates are its own. Keyed by depth_copy_key.
 */
struct DepthArray {
    id<MTLTexture> texture = nil;
    std::vector<uint64_t> generations;
    uint64_t last_use = 0; /* as DepthTarget's */
};

/*
 * The stencil of a depth texture, sampled (TextureData.stencil): copied out of it when it changed, as
 * Metal views the stencil only of textures made viewable, which would cost every depth target its compression.
 * Keyed by depth_copy_key; @source and @generation, what it was copied from (depth_texture_of).
 */
struct StencilCopy {
    id<MTLTexture> texture = nil; /* (viewed through the headers' swizzles: depth_swizzled) */
    id<MTLBuffer> buffer = nil;
    id<MTLTexture> source = nil;
    uint64_t generation = 0;
    uint64_t last_use = 0;
};

/*
 * A volume level's texels as upload_volume_over_reads detiles them: @offset in its buffer, rows @bpr
 * apart, slices @bpi.
 */
struct VolumeLinear {
    uint64_t offset;
    uint32_t bpr, bpi;
};

/* Of an AsyncRead, per read: its index, the buffer it goes to and where (gpu_ram_'s if in place), its raws. */
struct ReadBuf {
    size_t index;
    id<MTLBuffer> buf;
    uint64_t base, size;
    std::vector<uint8_t> *raw; /* null if in place */
    bool storage = false;      /* a dispatch's storage buffer (StorageBufferData::ticket): its own */
    bool shared = false;       /* draws hold it too (claim_read): released, not given back to the pool */
    bool superseded = false;   /* a later write-back's buffer too, which lands it all: not stored */
    bool owned = false;        /* in place, through a buffer of its own (ReadInPlace's pieces): released */
};

/* Target reads sent without waiting (read_targets_async). */
struct AsyncRead {
    uint64_t ticket = 0;
    uint64_t batch = 0; /* batches: its own, */
    uint64_t user = 0;  /* the last that uploads from its buffers (upload_target_from_read); 0 if none */
    /* The last that copies from those of its own (merge_pieces): not given back before; its landing need not wait. */
    uint64_t copied = 0;
    std::vector<ReadBuf> bufs;
};

/* Buffers of reads claimed (claim_read) for the next draw or dispatch, a reference held each. */
struct Claim {
    uint64_t ticket;
    size_t index;
    id<MTLBuffer> buf;
    uint64_t serial; /* the draw's or dispatch's (ShaderResources::serial) */
};

struct TexRes {
    uint64_t seq = 0, pin = 0;
};

/* Each read's batch and user, and what its buffers bring (finish_reads_to's uses: take_reads). */
struct ReadRes {
    uint64_t batch = 0, user = 0;
    std::vector<std::pair<size_t, const uint8_t *>> stores;
    bool taken = false;
};

struct TargetRes {
    MTLPixelFormat pixel_format;
    uint32_t bytes; /* of a texel */
};

/* The texture a feedback copy is made in: of any target of its @kind, one after another (spare_copies_). */
struct CopyTexture {
    /* What a copy of a target has of it (its descriptor). */
    struct Kind {
        MTLTextureType type;
        MTLPixelFormat format;
        NSUInteger width, height, depth, layers, levels, samples;
        MTLTextureUsage usage;
        bool operator==(const Kind &) const = default;
    };
    struct View {
        MTLPixelFormat format;
        MTLTextureType type;
        NSUInteger level, levels, slice, slices;
        MTLTextureSwizzleChannels swizzle;
        id<MTLTexture> texture;
    };
    Kind kind;
    id<MTLTexture> texture;
    std::vector<View> views; /* made of it, whichever target it was a copy of */
    uint64_t bytes = 0, last_use = 0; /* (last_use: frames_shown_ when let go) */
};

struct FeedbackCopy {
    id<MTLTexture> source;
    CopyTexture copy;
    std::map<uintptr_t, std::pair<id<MTLTexture>, id<MTLTexture>>> views; /* sampled view: it, @copy's */
    /*
     * Last taken up for the pass @pass (pass_serial_: that open, or the one opened right after) with @barriers the
     * texture barriers then, made there or before (copy_sampled_targets): while that pass stays open and no barrier
     * comes, its draws sample the copy as it is, what their reads may see.
     */
    uint64_t pass = 0, barriers = 0;
    /* Of a depth buffer: depth_writes_ then (the copy is as it is only until a draw writes it). */
    uint64_t depth_writes = 0;
    /* The source's generation then (TargetsBefore; 0: not known): while it is that, the copy is as one made now. */
    uint64_t generation = 0;
};

} // namespace tegra_gpu::metal::impl
