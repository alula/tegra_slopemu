/*
 * Tegra X1 GM20B GPU core: Metal renderer, its class (MetalRenderer) and the helpers it uses.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "renderer.h"
#include "gpu_core.h"
#include "stall_log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cctype>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <os/lock.h>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <deque>
#include <tuple>
#include <vector>

#include <pthread.h>

#import <Metal/Metal.h>

#include "shader_recompiler/backend/msl/emit_msl.h"

#include "../core.h"
#include "../tessellate.h"
#include "../unorm_tables.h"
#include "detiler.h"
#include "uma_buffer.h"
#include "renderer_types.h"
#include "formats.h"
#include "pipeline_cache.h"
#include "fixed_pipelines.h"
#include "stand_ins.h"
#include "kept_buffers.h"
#include "samplers.h"
#include "readbacks.h"
#include "target_cache.h"
#include "texture_cache.h"
#include "queries.h"

namespace tegra_gpu::metal::impl {

/* Word offsets of 3D engine registers (matching gl/renderer.cc). */
enum : uint32_t {
    kRenderTarget0 = 0x200,
    kViewportTransform0 = 0x280,
    kViewportExtents0 = 0x300, /* 16 viewports, 4 words each: x/width, y/height, depth near, depth far */
    kDepthMode = 0x35f,
    kRasterizeEnable = 0xdf,
    /* SET_TESSELLATION_PARAMETERS; SET_TESSELLATION_LOD_U0_OR_DENSITY..V1 (GL's outer 0-3, inner 0-1) */
    kTessellationParameters = 0x0320 / 4,
    kTessellationLod0 = 0x0324 / 4,
    kPatchSize = 0x0dcc / 4, /* SET_PATCH: bits 7:0 its control points */
    kAntiAliasEnable = 0x1534 / 4, /* SET_ANTI_ALIAS_ENABLE */
    kSampleLocations = 0x11e0 / 4, /* SET_MULTISAMPLE_SAMPLE_LOCATIONS (4 words) */
    kAntiAlias = 0x15d0 / 4,       /* SET_ANTI_ALIAS: bits 3:0 the targets' samples (MSAA mode) */
    kScissor0 = 0x380,
    kSurfaceClip = 0x3fd,
    kColorMaskCommon = 0x3e4,
    kVertexAttribFormat0 = 0x458,
    kDepthTestEnable = 0x4b3,
    kBlendPerTargetEnabled = 0x4b9,
    kAntiAliasAlphaControl = 0x153c / 4, /* SET_ANTI_ALIAS_ALPHA_CONTROL: bit 0 alpha to coverage, 4 alpha to one */
    kDepthWriteEnable = 0x4ba,
    kDepthTestFunc = 0x4c3,
    kBlendColor = 0x4c7,
    kBlend = 0x4cf,
    kBlendEnable0 = 0x4d8,
    kBlendPerFormat = 0x1140 / 4,  /* SET_BLEND_PER_FORMAT_ENABLE: bit 4 SNORM8_UNORM16_SNORM16 */
    kLogicOpEnable = 0x19c4 / 4,
    kStencilEnable = 0x4e0,
    kStencilFrontOpFail = 0x4e1,
    kStencilFrontOpZFail = 0x4e2,
    kStencilFrontOpZPass = 0x4e3,
    kStencilFrontFunc = 0x4e4,
    kStencilFrontRef = 0x4e5,
    kStencilFrontFuncMask = 0x4e6,
    kStencilFrontWriteMask = 0x4e7,
    kWindowOrigin = 0x4eb,
    kZPassPixelCountEnable = 0x545,
    kPointSize = 0x546,
    kPolyOffsetPointEnable = 0x370, /* then line, fill */
    kSlopeScaleDepthBias = 0x55b,
    kDepthBias = 0x56f,
    kDepthBiasClamp = 0x61f,
    kZetaEnable = 0x54e,
    kStencilTwoSideEnable = 0x565,
    kStencilBackOpFail = 0x566,
    kStencilBackOpZFail = 0x567,
    kStencilBackOpZPass = 0x568,
    kStencilBackFunc = 0x569,
    kFramebufferSrgb = 0x56e,
    kPrimitiveRestartEnable = 0x591,
    kPrimitiveRestartIndex = 0x592,
    kLineSmoothParameters = 0x59a, /* SET_LINE_SMOOTH_PARAMETERS: falloff 1, 1.33, 1.6 */
    kLineStippleEnable = 0x59b,
    kLineStippleParameters = 0x5a0, /* factor - 1 in 7:0, pattern in 23:8 */
    kProvokingVertexLast = 0x5a1,
    kVertexStreamInstanced0 = 0x620,
    kCullEnable = 0x646,
    kFrontFace = 0x647,
    kCullFace = 0x648,
    kViewVolumeClipControl = 0x193c / 4,
    kPolygonModeFront = 0xdac / 4, /* then back: 0x1b00 points, 0x1b01 lines, 0x1b02 fill */
    kViewportScaleOffsetEnabled = 0x64b,
    kViewportPixelCenter = 0x649, /* bit 0: pixel centres at integers (the viewport moved half a pixel) */
    kDepthBoundsMin = 0x3e7,      /* then max: SET_DEPTH_BOUNDS_MIN, MAX */
    kDepthBoundsEnable = 0x66f,
    kWindowClipHorizontal0 = 0x340, /* then vertical, of 8 rectangles: SET_WINDOW_CLIP_HORIZONTAL/VERTICAL */
    kWindowClipEnable = 0x653,
    kWindowClipType = 0x654,
    kWindowOffsetX = 0x37e,     /* SET_WINDOW_OFFSET_X, _Y */
    kPointCenterMode = 0x597,
    kStencilBackRef = 0x3d5,       /* SET_BACK_STENCIL_FUNC_REF, _MASK (writes), _FUNC_MASK */
    kStencilBackWriteMask = 0x3d6,
    kStencilBackFuncMask = 0x3d7,
    kPointSizeAttribute = 0x644, /* bit 0: the shader's point size, not kPointSize */
    kColorMask0 = 0x680,
    kVertexStream0 = 0x700,
    kGlobalBaseInstance = 0x50e,
    kUserClipEnable = 0x1510 / 4,
    kBlendPerTarget0 = 0x780,
};

/* Aligned as MSL aligns it (float4 render_area): a size rounded to 16 bytes, as the shader reads it. */
struct alignas(16) MslDrawState {
    float y_direction;
    float clip_y_scale;
    float z_scale;
    float z_bias;
    float render_area[4];
    float point_size;
    uint32_t program_point_size;
    uint32_t instance_base; /* the GPU's base instance, which its instance ids do not count */
    uint32_t clip_enable;   /* the user clip distances that clip (SET_USER_CLIP_ENABLE) */
    float lod_bias[32];     /* each fragment texture slot's sampler LOD bias (TSC), which the shader adds */
    uint32_t draw_layer;    /* DrawInput's layer and layer_cull */
    uint32_t layer_cull;
    uint64_t fragment_counter; /* where SWVM_COUNT_FRAGMENTS counts (fragment_counter_) */
    uint64_t predicate;        /* a vertex predicate's block (make_predicate), else 0 */
    uint32_t rt_layer;         /* the layer a layered pass's draw goes to (layered_vertex) */
    float z_near;              /* viewport 0's depth range (Metal's znear, zfar - znear) */
    float z_range;
    uint32_t depth16;          /* a Z16 depth target: depths stored as the console stores them (swvm_depth16) */
    uint32_t swizzle;          /* viewport 0's coordinate swizzle (SET_VIEWPORT_COORDINATE_SWIZZLE), which the last
                                  program before rasterization applies (swvm_swizzle); 0 none (+X +Y +Z +W, or the
                                  word never set: all +X) */
    float zb_min;              /* depth bounds (GraphicsPipeline::depth_bounds): inclusive, in the format's steps */
    float zb_max;              /* (unorm, zb_scale them: 2^bits - 1; else 0, as floats) */
    float zb_scale;
    uint32_t wclip[16];        /* window clip rectangles (RuntimeInfo::window_clip): x, y as min | max << 16 each, */
    uint32_t wclip_mode;       /* in the pass's pixels; SET_WINDOW_CLIP_TYPE */
    int32_t window_x;          /* the window's coordinates (window_x, window_y): SET_WINDOW_OFFSET_X/Y, and the */
    int32_t window_y;          /* origin at the lower left (y = window_y - the pixel's); the fragment program's */
    uint32_t window_flip;      /* window position (RuntimeInfo::window_transform), the polygon stipple's rows */
    float point_nudge;         /* RuntimeInfo::point_nudge's: a subpixel step in viewport 0's clip X */
    float line_nudge_y;        /* RuntimeInfo::line_nudge's: a subpixel step to a smaller viewport 0 Y, in clip Y */
    float blend_color[4];      /* the blend constant, of targets the fragment program blends (shader_blend_targets) */
    float zbias_units;         /* polygon offset the fragment program adds (shader_depth_bias): units in the depth's */
    float zbias_slope;         /* steps, the slope scale and the clamp */
    float zbias_clamp;
    uint32_t first_sample;     /* RuntimeInfo::eight_samples: 0 or 4, the host's first sample's number (EncCtx) */
    uint32_t total_samples;    /* and the samples of both passes, */
    uint32_t sample_places[2]; /* and where they are (PassTargets::sample_locations) */
};

/*
 * Whether target @i, of guest format @format, blends: its enable (target 0's without independent blending, as
 * Ryujinx's), and for snorm8, unorm16 and snorm16 SET_BLEND_PER_FORMAT_ENABLE too (blend_per_format: without it the
 * console stores the output as unblended). Integer targets never do (Metal ends the process if asked to).
 */
inline bool target_blends(const EngineRegs &r, uint32_t i, uint32_t format)
{
    return r[kBlendEnable0 + (r[kBlendPerTargetEnabled] ? i : 0)] &&
           !(blend_per_format(format) && !((r[kBlendPerFormat] >> 4) & 1)) && !integer_target(format);
}

inline float reg_float(const EngineRegs &regs, uint32_t method)
{
    float f;
    std::memcpy(&f, &regs[method], sizeof(f));
    return f;
}

/*
 * Viewport 0's Y scale, a -Y swizzle's flip in it: of what the vertex program writes, before the swizzle (which the
 * shader applies, MslDrawState::swizzle) when it is only that (the others are taken as +X +Y +Z +W).
 */
inline float viewport_scale_y(const EngineRegs &r)
{
    const float scale_y = reg_float(r, kViewportTransform0 + 1);
    return ((r[kViewportTransform0 + 6] >> 4) & 7) == 3 ? -scale_y : scale_y;
}

/*
 * Window coordinates as pixels of the targets (measured, raster_probe window_origin): SET_WINDOW_OFFSET_X/Y added,
 * and with the origin at the lower left (SET_WINDOW_ORIGIN bit 0) Y the offset less it, the image mirrored about
 * it. Viewports, scissors, window clip rectangles and the polygon stipple's rows go through it.
 */
inline int32_t window_offset(const EngineRegs &r, uint32_t i)
{
    return int32_t(r[kWindowOffsetX + i]);
}

inline double window_x(const EngineRegs &r, double x)
{
    return x + window_offset(r, 0);
}

inline double window_y(const EngineRegs &r, double y)
{
    return (r[kWindowOrigin] & 1) ? window_offset(r, 1) - y : y + window_offset(r, 1);
}

/* Of a draw's elements (draw_elements): a primitive restart. */
constexpr uint32_t kRestartElement = 0xffffffffu;

class MetalRenderer final : public Renderer {
    friend class Queries; /* counts by the batches recorded: batch_, flush_cmd, wait_batch, rec, ... */
    friend class SpareBuffers; /* batch_done */
    friend class Readbacks;
    friend class TargetCache;
    friend class TextureCache;

public:
    MetalRenderer(Core &core, id<MTLDevice> device, id<MTLCommandQueue> queue);

    ~MetalRenderer() override;

    /* The render targets (target_cache_), as the renderer's. */
    bool supports_target(uint32_t format) const override { return target_cache_.supports_target(format); }

    uint32_t target_pixel_format(uint32_t format) const override { return target_cache_.target_pixel_format(format); }

    void upload_target(uint64_t target_id, uint32_t format, const Surface &surface,
                       const std::vector<uint8_t> *raw) override
    {
        target_cache_.upload_target(target_id, format, surface, raw);
    }

    bool read_target(uint64_t target_id, const Surface &surface, std::vector<uint8_t> &raw) override
    {
        return target_cache_.read_target(target_id, surface, raw);
    }

    void read_targets(size_t n, const uint64_t *ids, const Surface *surfaces, std::vector<uint8_t> *const *raws,
                      bool *ok) override
    {
        target_cache_.read_targets(n, ids, surfaces, raws, ok);
    }

    bool reads_over_reads() const override { return true; }
    bool reads_as_ticket() const override { return true; }

    bool present_target(uint64_t target_id, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t transform,
                        uint32_t layer, void (*fn)(void *, void *, uint32_t, uint32_t), void *ctx) override
    {
        return target_cache_.present_target(target_id, x, y, w, h, transform, layer, fn, ctx);
    }

    uint64_t set_gpu_ram(void *base, uint64_t size) override;

    /* Copies of @pieces into @dst at @dst_offset, after those reads: in this batch, before what follows. */
    void copy_pieces(const std::vector<ReadPiece> &pieces, id<MTLBuffer> dst, uint64_t dst_offset);
    /*
     * Or, all of them reads of batches already sent, into @dst (shared, not used yet) without ending the pass: here if
     * those are done (waited for, if not all from the reads' own buffers), else by the GPU before this batch. Then the
     * bytes [first, second) from @dst_offset of each of @zero cleared. False (nothing copied) if one is of the batch
     * being recorded, or gone.
     */
    bool merge_pieces(const std::vector<ReadPiece> &pieces, id<MTLBuffer> dst, uint64_t dst_offset,
                      const std::vector<std::pair<uint32_t, uint32_t>> &zero = {});

    /*
     * Detiler::read_from_texture, encoded in order: its linear buffer recycled with this batch. Reads (or
     * uploads) one after another are recorded as one op with the next other one (rec_surfaces). @kept: where @tex's
     * owner keeps its view as words (Detiler::kept_view), null if it keeps none.
     */
    void read_surface(id<MTLTexture> tex, const Surface &s, id<MTLBuffer> dst, uint64_t dst_offset, uint64_t size,
                      uint32_t bpr, id<MTLTexture> *kept = nullptr);

    /* Detiler::upload_to_texture, likewise. */
    void upload_surface(const Surface &s, uint32_t layers, id<MTLBuffer> raw, uint64_t offset, uint64_t size,
                        uint64_t layer_bytes, id<MTLTexture> tex, uint32_t bpr, uint32_t bpi, uint32_t level = 0,
                        uint8_t bc = 0, id<MTLTexture> *kept = nullptr);

    /*
     * A depth target's pack before its words are read (read_surface), or unpack after they are uploaded: held back
     * with them, as each alone is a blit pass and a compute pass.
     */
    void hold_depth(const DepthConvert &d, bool pack);

    /* What read_surface, upload_surface and hold_depth have, as one op of each. */
    void rec_surfaces();
    bool holds_reads() const { return !surface_reads_.empty() || !depth_packs_.empty(); }
    bool holds_uploads() const { return !surface_uploads_.empty() || !depth_unpacks_.empty(); }

    /* The reads by ticket (readbacks_), as the renderer's. */
    uint64_t read_targets_async(size_t n, const uint64_t *ids, const Surface *surfaces,
                                std::vector<uint8_t> *const *raws, bool *ok,
                                const std::vector<ReadPiece> *pieces, const ReadFill *fill,
                                const ReadInPlace *in_place, uint64_t ticket) override
    {
        return readbacks_.read_targets_async(n, ids, surfaces, raws, ok, pieces, fill, in_place, ticket);
    }

    bool reads_done(uint64_t ticket) override { return readbacks_.reads_done(ticket); }

    bool take_reads(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use) override
    {
        return readbacks_.take_reads(ticket, use);
    }

    void release_reads(uint64_t ticket) override { readbacks_.release_reads(ticket); }

    void release_reads(uint64_t ticket, const std::vector<ReadAdopt> &adopts) override
    {
        readbacks_.release_reads(ticket, adopts);
    }

    uint64_t reads_progress() const override;

    bool draws_from_read(uint64_t ticket, size_t index) override { return readbacks_.draws_from_read(ticket, index); }

    bool claim_read(uint64_t ticket, size_t index, uint64_t offset, uint64_t size, bool whole,
                    uint64_t serial) override
    {
        return readbacks_.claim_read(ticket, index, offset, size, whole, serial);
    }

    uint64_t reads_started(uint64_t ticket) override { return readbacks_.reads_started(ticket); }

    uint64_t samples_started(uint64_t ticket) override { return queries_.samples_started(ticket); }

    bool wait_done(uint64_t token, uint64_t ns) override;

    void finish_reads(uint64_t ticket) override { readbacks_.finish_reads(ticket); }

    bool finish_reads_to(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use) override
    {
        return readbacks_.finish_reads_to(ticket, use);
    }

    bool upload_target_over_reads(uint64_t target_id, uint32_t format, const Surface &surface,
                                  const std::vector<uint8_t> &raw, uint64_t size,
                                  const std::vector<ReadPiece> &pieces) override
    {
        return target_cache_.upload_target_over_reads(target_id, format, surface, raw, size, pieces);
    }

    bool upload_volume_over_reads(const TextureData &t, const ReadBytes &raw,
                                  const std::vector<ReadPiece> &pieces,
                                  const std::vector<TextureVolumeLevel> &levels) override
    {
        return target_cache_.upload_volume_over_reads(t, raw, pieces, levels);
    }

    bool upload_target_from_read(uint64_t target_id, uint32_t format, const Surface &surface, uint64_t ticket,
                                 size_t index, uint64_t offset, uint64_t size) override
    {
        return target_cache_.upload_target_from_read(target_id, format, surface, ticket, index, offset, size);
    }

    void clear_target(uint64_t target_id, const TargetClear &c) override { target_cache_.clear_target(target_id, c); }

    bool copy_target(uint64_t src, uint64_t dst, uint32_t sx, uint32_t sy, uint32_t dx, uint32_t dy, uint32_t w,
                     uint32_t h) override
    {
        return target_cache_.copy_target(src, dst, sx, sy, dx, dy, w, h);
    }

    bool can_blit_target(uint32_t from, uint32_t to, bool filter) const override
    {
        return FixedPipelines::blit_fragment(from, to, filter) != nil;
    }

    bool blit_target(uint64_t src, uint64_t dst, const TargetBlit &blit) override
    {
        return target_cache_.blit_target(src, dst, blit);
    }

    int depth_format(uint32_t format) const override { return target_cache_.depth_format(format); }

    bool clear_depth_target(const DepthClear &clear) override { return target_cache_.clear_depth_target(clear); }

    void drop_target(uint64_t target_id) override { target_cache_.drop_target(target_id); }

    int can_sample_made_target(uint32_t target_format, const TextureFormat &format) const override
    {
        return target_cache_.can_sample_made_target(target_format, format);
    }
    bool opens_target(uint32_t target_format, const TextureFormat &format) const override
    {
        return target_cache_.opens_target(target_format, format);
    }

    bool can_sample_target(uint64_t target_id, const TextureFormat &format) const override
    {
        return target_cache_.can_sample_target(target_id, format);
    }

    void flush() override;

    void flush_async() override;

    uint64_t end_pins() override;

    void flush_async_to(uint64_t pins) override;

    /* Of the largest vertex capture or geometry program output a draw makes (larger ones are not drawn). */
    static constexpr size_t kMaxCaptureBytes = size_t(256) << 20;

    /*
     * Transform feedback: @count primitives of @vpp vertices each, vertex(p, k) the words of primitive p's
     * vertex k as @layout has them, to the buffers: whole primitives, in order, while every buffer enabled has room
     * for the next. Attribute words not written are 0.
     */
    template <typename Vertex>
    static void stream_out(DrawInput &in, const Shader::Backend::MSL::CaptureLayout &layout, uint32_t vpp,
                           size_t count, Vertex &&vertex, uint32_t stream = 0)
    {
        in.stream_out_needed[stream] = count;
        for (const StreamOutData &d : in.stream_out_buffers) {
            if (d.enabled && d.stream == stream) {
                count = std::min(count, d.stride ? d.data.size() / (size_t(vpp) * d.stride) : 0);
            }
        }
        for (StreamOutData &d : in.stream_out_buffers) {
            if (!d.enabled || d.stream != stream) {
                continue;
            }
            const size_t words = std::min<size_t>(d.attributes.size(), d.stride / 4);
            for (size_t p = 0; p < count; p++) {
                for (uint32_t k = 0; k < vpp; k++) {
                    const float *v = vertex(p, k);
                    uint8_t *dst = d.data.data() + (p * vpp + k) * d.stride;
                    for (size_t w = 0; w < words; w++) {
                        if (d.attributes[w] == 0xff) {
                            continue;
                        }
                        const int offset = layout.Offset(Shader::IR::Attribute(d.attributes[w]));
                        const float value = offset >= 0 ? v[offset] : 0.0f;
                        std::memcpy(dst + w * 4, &value, 4);
                    }
                }
            }
            d.written = count * vpp * d.stride;
        }
        in.stream_out_primitives[stream] = count;
    }

    /*
     * Transform feedback of what a geometry program wrote (@out, @indices: @per_region indices for each of
     * @regions, in order): its strips, as lists of primitives (a triangle strip's odd ones' first two swapped). Of
     * streams past 0 too, if it emits to them (the indices past those, MSL::UsesGeometryStreams).
     */
    void stream_out_geometry(DrawInput &in, const Shader::Backend::MSL::CaptureLayout &layout, uint32_t regions,
                             size_t per_region, id<MTLBuffer> out, id<MTLBuffer> indices);

    std::map<std::pair<uint64_t, uint32_t>, FragmentFunction> fragment_variants_; /* fragment_variant's */
    stall::Why stall_why_ = stall::kUnknown; /* the draw's new pipeline states', as DrawOp::stall_why */

    /*
     * @pipeline's fragment function compiled otherwise (@how, of FragmentVariant); nil if it would not compile.
     * kCounting: counting its invocations; kCountingEarly: also with the early tests that change nothing;
     * kNoDepth: without the depth it writes, for draws into no depth buffer; kNotRun: without the program itself,
     * for draws the console does not run it in (fragment_runs).
     */
    enum FragmentVariant : uint32_t { kCounting = 1, kCountingEarly = 2, kNoDepth = 4, kNotRun = 8 };
    FragmentFunction fragment_variant(const GraphicsPipeline &pipeline, uint32_t how);

    /*
     * PS_INVOCATIONS' prepass (DrawPlan::count_prepass): a fragment function counting each fragment past the early
     * tests, then discarding it; nil if it would not compile.
     */
    id<MTLFunction> count_only_fragment();
    id<MTLFunction> count_only_fragment_ = nil;
    bool count_only_tried_ = false;
    /*
     * ZCULL_STATS0's prepass (DrawPlan::tile_prepass): a fragment function marking each fragment's 8x8 tile in the
     * draw's bitmap (fragment buffer 0: the counter's address, the tiles a row, then a bit a tile), counting the
     * tiles newly marked, then discarding; nil if it would not compile. Drawn with every test passing.
     */
    id<MTLFunction> tile_count_fragment();
    id<MTLFunction> tile_count_fragment_ = nil;
    bool tile_count_tried_ = false;
    id<MTLDepthStencilState> no_tests_ = nil; /* (tile_count_fragment's: no depth or stencil test, nothing written) */
    /* The visibility counting render_encoder last set for the pass (its slot's offset), for the prepass to restore. */
    bool last_visibility_counting_ = false;
    NSUInteger last_visibility_offset_ = 0;
    uint32_t last_counted_samples_ = 1; /* (PassTargets::counted_samples) */

    /*
     * The target @in draws to in a layered pass (LayerArray), if it can: its one target, a layer, and nothing a
     * layered pass would change: no depth or stencil tested, one sample, no images; its vertex function the last
     * before rasterization (no geometry program or tessellation, no capture), not choosing a layer itself; triangles,
     * drawn as such. Else null.
     */
    const Target *layered_draw(const DrawInput &in, MTLPrimitiveType prim, bool points_by_face_draw);

    /*
     * Whether a draw to @target, of a run (LayerArray::run), goes in a pass of the whole array: not where its layer
     * alone was attached and is still, or that takes a pass less, nor where the array would be read or the draw differ.
     */
    bool joins_run(const DrawInput &in, const Target &target);

    /* @pipeline's vertex function choosing the layer drawn, msl_state.rt_layer (SWVM_RT_LAYER); nil if none. */
    id<MTLFunction> layered_vertex(const GraphicsPipeline &pipeline);

    /* layered_vertex's compile: of the renderer's own, reads only shader_options_ (prepare() runs it too). */
    id<MTLFunction> compile_layered_vertex(const GraphicsPipeline &pipeline);
    std::unordered_map<uint64_t, id<MTLFunction>> layered_vertices_;

    /* The queries (queries_): counters, sample counts, predicates. */
    void reset_counter(Counter c) override { queries_.reset_counter(c); }
    bool counter(Counter c, uint64_t &count) override { return queries_.counter(c, count); }
    void count_counter(Counter c, uint64_t n) override
    {
        if (queries_.counting(c)) {
            queries_.count(c, n);
        }
    }
    void reset_samples() override { queries_.reset_samples(); }
    bool samples_passed(uint64_t &count) override { return queries_.samples_passed(count); }
    uint64_t samples_passed_async() override { return queries_.samples_passed_async(); }
    bool async_samples_as() const override { return true; }
    void samples_passed_async_as(uint64_t ticket) override { queries_.samples_passed_async_as(ticket); }
    bool samples_done(uint64_t ticket) override { return queries_.samples_done(ticket); }
    uint64_t finish_samples(uint64_t ticket) override { return queries_.finish_samples(ticket); }
    uint64_t make_predicate(uint32_t condition, const uint64_t tickets[2], const std::optional<uint32_t> payloads[2],
                            const uint64_t values[2]) override
    {
        return queries_.make_predicate(condition, tickets, payloads, values);
    }
    bool predicates_as() override { return queries_.predicate_pipeline() != nil; }
    bool make_predicate_as(uint64_t as, uint32_t condition, const uint64_t tickets[2],
                           const std::optional<uint32_t> payloads[2], const uint64_t values[2]) override
    {
        return queries_.make_predicate_as(as, condition, tickets, payloads, values);
    }
    bool predicate_value(uint64_t pred) override { return queries_.predicate_value(pred); }

    struct DrawOp;

    /*
     * Draw @d (made with predicate @pred) drawn only if it holds: as kPlain or kIndexed, from its arguments in
     * the predicate's buffer, made again in this batch if not of it yet; else (or the predicate retired) as its value,
     * waited for. Whether to draw it.
     */
    bool predicated(DrawOp &d, uint64_t pred, const DrawInput &in);

    /*
     * The encoder for a draw with @rpd: the render pass open, if it draws to the same and the draw samples
     * none of that, else a new one (a tile-based GPU loads and stores a pass's attachments whole, each pass). Draws
     * that count samples (kZPassPixelCountEnable) each have a slot of the pass's visibility buffer. Not too much
     * geometry in one (below).
     */

    /*
     * The texture @t is a view of (through its views' views), and where in it @t's first slice is: what a
     * pass attaching that texture draws into.
     */
    static id<MTLTexture> root_texture(id<MTLTexture> t, NSUInteger *slice = nullptr);

    /* A draw's dynamic state, from its registers (dynamic_state), as encoded (apply_dynamic_state). */
    struct DynamicState {
        bool depth_stencil = false; /* set, with: */
        id<MTLDepthStencilState> depth_stencil_state = nil;
        bool stencil_ref = false;
        uint32_t front_ref = 0, back_ref = 0;
        bool depth_bias = false;
        float bias = 0, slope = 0, clamp = 0;
        MTLWinding winding = MTLWindingClockwise;
        MTLCullMode cull = MTLCullModeNone;
        MTLDepthClipMode depth_clip = MTLDepthClipModeClip;
        MTLTriangleFillMode fill = MTLTriangleFillModeFill;
        uint32_t viewports = 1;
        float blend[4] = {};
        /* Those of [0, viewports) set (dynamic_state), the rest left as they were. */
        MTLViewport viewport[16]{};
        MTLScissorRect scissor[16]{};
    };
    static_assert(std::is_trivially_copyable_v<DynamicState>);

    /* A buffer or a texture (and its sampler) a draw's op binds, at @index of its stage. */
    struct Bind {
        enum Kind : uint8_t {
            kVertexBuffer, kFragmentBuffer, kComputeBuffer,
            kVertexTexture, kFragmentTexture, kComputeTexture,
            /*
             * A buffer a stage reaches through a table (MSL::StorageTable): made resident (useResource); a
             * texture, read (written, if @written).
             */
            kVertexUse, kFragmentUse, kComputeUse,
        };
        Kind kind;
        uint32_t index;
        id<MTLBuffer> buffer;
        NSUInteger offset;
        id<MTLTexture> texture;
        id<MTLSamplerState> sampler; /* at index & 15; none for images (not to unset a texture's) */
        bool written = false;

        static Bind of_buffer(Kind kind, size_t index, id<MTLBuffer> buffer, NSUInteger offset)
        {
            return { kind, uint32_t(index), buffer, offset, nil, nil };
        }
        static Bind of_texture(Kind kind, size_t index, id<MTLTexture> texture, id<MTLSamplerState> sampler)
        {
            return { kind, uint32_t(index), nil, 0, texture, sampler };
        }
    };

    /* @have: what @enc has set (PassState). */
    static void encode_binds(id<MTLRenderCommandEncoder> enc, PassState &have, const std::vector<Bind> &binds);

    /*
     * An image with atomics on it, declared written: Metal orders texture atomics before an encoder of another
     * kind only so (measured: fragment ones before a blit or compute, compute ones before a render pass).
     */
    static Bind atomic_use(Bind::Kind use, id<MTLTexture> image)
    {
        Bind b = Bind::of_texture(use, 0, image, nil);
        b.written = true;
        return b;
    }

    /*
     * A program with more sampler slots than Metal's 16 (its texture buffers' and textures'; the MSL
     * backend's sampler_table) reads every sampler from a table of their IDs at kSamplerTableIndex: that of
     * units [from, from + slots), at their unit less @from, bound as a @kind buffer.
     */
    static size_t sampler_slots(const Shader::Info &info);

    /*
     * A stage's storage buffers @bufs at their slots from @base, or, if they do not fit (MSL::StorageTable, of
     * @num_uniform uniform buffers), a table of their addresses there, each made resident.
     */
    void storage_binds(std::vector<Bind> &binds, Bind::Kind kind, Shader::Stage stage, size_t num_uniform,
                       uint32_t base, std::span<const StorageBind> bufs);

    /* @tex's coverage texture (coverage_of), as the shader samples it: the coverage in red. */
    id<MTLTexture> coverage_for(id<MTLTexture> tex);

    /* How many of units [from, to) have a coverage texture (TextureData::coverage; MSL::CoverageTable). */
    static size_t coverage_count(const std::vector<TextureData> &textures, size_t from, size_t to);

    /*
     * The texture a unit samples (or its dummy), and its sampler (or the dummy one): as bound, and as the
     * tables have them.
     */
    std::pair<id<MTLTexture>, id<MTLSamplerState>> texture_and_sampler(const TextureData &t);

    /* The table also has the units' coverage textures, if they have more than slots (MSL::CoverageTable). */
    void sampler_table(std::vector<Bind> &binds, Bind::Kind kind, const Shader::Info &info,
                       const std::vector<TextureData> &textures, size_t from);

    static void encode_binds(id<MTLComputeCommandEncoder> enc, const std::vector<Bind> &binds);

    /* DrawOp's fields but its large ones. */
    struct DrawOpFields {
        enum Call : uint8_t { kNone, kPlain, kIndexed, kIndirect, kPatches };
        id<MTLRenderPipelineState> pso = nil;
        /* Else the state a compile thread is making (PipelineCache::compile_async): waited for; none, nothing drawn. */
        std::shared_future<id<MTLRenderPipelineState>> pending;
        uint8_t stall_why = 0; /* of pending: what is new (stall_log.h), and its programs' id */
        bool skippable = false; /* left out if pending is not ready (SWVM_SKIP_UNCOMPILED) */
        bool once = false; /* of 8 samples, drawn for the first four only: it counts fragments (EncCtx::later) */
        uint64_t stall_id = 0;
        id<MTLBuffer> fragment_counter = nil; /* DrawOp::dstate.fragment_counter's, resident */
        Call call = kNone;
        MTLPrimitiveType prim = MTLPrimitiveTypeTriangle;
        id<MTLBuffer> buffer = nil; /* the indices, or the indirect arguments */
        NSUInteger offset = 0;
        MTLIndexType index_type = MTLIndexTypeUInt32;
        NSUInteger first = 0, count = 0, instances = 0, base_instance = 0;
        NSInteger base_vertex = 0;
        /* Of kPatches (count of them, of first control points each): their tessellation factors. */
        id<MTLBuffer> factors = nil;
        NSUInteger factor_instance_stride = 0;
        /* Of kPlain and kIndexed, drawn with a predicate: its arguments, there (predicated). */
        id<MTLBuffer> args = nil;
        NSUInteger args_offset = 0;
    };
    /* A draw in the render pass open, as recorded: encode_draw encodes it. */
    struct DrawOp : DrawOpFields {
        DynamicState dynamic; /* (every draw sets both: left as they were by take_draw_op) */
        MslDrawState dstate{};
        std::vector<Bind> binds;
    };

    /*
     * DrawOps made again, not new each draw: a draw's op holds one (its closure small, not a copy of it
     * allocated on this thread and freed on the encoder's), given back once encoded, its bind list's room kept.
     */
    std::vector<std::unique_ptr<DrawOp>> draw_ops_;
    std::vector<DrawOp *> free_draw_ops_;  /* this thread's to take, once out of them all of given_draw_ops_ */
    std::vector<DrawOp *> given_draw_ops_; /* (under draw_ops_mutex_) */
    std::vector<DrawOp *> done_draw_ops_;  /* the encoder thread's: given together after the ops it had (encode_loop) */
    std::mutex draw_ops_mutex_;
    DrawOp &take_draw_op();
    void give_draw_op(DrawOp *d);
    void give_draw_ops();

    /* The draw's vertices, each once, by a vertex program that only captures them (VertexCapture::kOnly). */
    static void encode_vertex_capture(EncCtx &x, const PassTargets &pt, id<MTLRenderPipelineState> pso,
                                      const std::vector<Bind> &binds, const MslDrawState &dstate, const DrawCall &call,
                                      const UmaSlice &idx, MTLIndexType itype);

    static void encode_draw(EncCtx &x, const DrawOp &d);

    static MTLRenderPassDescriptor *pass_descriptor(const PassTargets &pt, bool depth_stencil);
    /* Of 8 samples, the later four's pass (PassTargets::color_later). */
    static MTLRenderPassDescriptor *later_descriptor(const PassTargets &pt);

    /*
     * For a draw over @pt's targets, which tests neither depth nor stencil: the depth and stencil of the pass
     * open, if it draws into those targets and nothing else, attached to @pt; whether they are. Not if the draw
     * samples them, nor if they do not cover @pass_width x @pass_height.
     */
    bool attach_pass_depth(PassTargets &pt, const DrawInput &in, uint32_t pass_width, uint32_t pass_height);

    /*
     * The encoder (EncCtx::pass) is opened by an op recorded here, if a new one; the draw's ops use it. The new pass's
     * load actions are the draw's it begins with: @pt.replaced is not loaded, all else is. @own_slot: its samples are
     * not counted in the slot of the draw before (it sets its slot again, for a prepass).
     */
    void render_encoder(const PassTargets &pt, const DrawInput &in, bool own_slot = false);

    /* Ends the render pass open, if any: before anything else is encoded. */
    void end_pass();

    /*
     * The buffer regions @r drops and the bytes it puts into them (ShaderResources::UniformUpdate), drawn or
     * not. A constant buffer region's: into its copy of its own (UniformRegion::shadow), and into its buffer in place
     * unless a draw the GPU has yet to run may read there (Ryujinx's mirrors: those draws keep what they read; a draw
     * over such bytes binds a copy of its own until the GPU is done, stale). Another's (vertex and index buffers):
     * into its buffer in place, or if a draw the GPU has yet to run may read there, into a copy of it made the
     * region's buffer from then on (those draws keep the one they bound).
     */
    void apply_uniforms(const ShaderResources &r);

    bool kept_buffer(uint64_t key, uint64_t &seq, uint64_t &size) const override
    {
        return kept_notices_.kept(key, seq, size);
    }

    uint64_t kept_marker() const override { return kept_notices_.marker(); }

    /*
     * This thread: a notice for the engine's (kept_notices_), of a kept buffer (@size not 0) or none of @key. If the
     * ring is full, not given: the engine forgets all it was told, and all are told again when published next.
     */
    bool notice(uint64_t key, uint64_t seq, uint64_t size);

    /*
     * @d's data staged; if the draw fetches past its limit, padded with zeros to all it fetches, the
     * attributes the limit cuts zero (VertexStreamData::fetch): else Metal's fetches past the slice read what lies
     * after it in the pool, where the console reads zeros.
     */
    UmaSlice stage_stream(const VertexStreamData &d);

    /* A vertex stream's slice: of its buffer region (the buffer cache's), or its data staged. */
    UmaSlice stream_slice(const VertexStreamData &d);

    /*
     * The buffer kept for memory of key @key (StorageBufferData::key), made from the @n bytes at @data as of
     * write_seq @seq if @n is not 0, retained for the caller, and its @size; nil if it is not kept (then staged).
     */
    id<MTLBuffer> kept_buffer_for(uint64_t key, uint64_t seq, const void *data, size_t n, uint64_t &size);

    /*
     * The draw's indices on the CPU: if the engine sent none (DrawInput::index_region), copied from their
     * buffer region, for what draws from them other than as they are.
     */
    const ReadBytes &cpu_indices(DrawInput &in);

    /*
     * Whether kept indices @k, @size bytes each, hold @value: each value scanned once (two remembered), in
     * @data if not null (the same bytes, sent with the draw).
     */
    /*
     * Indices in a buffer region (@size bytes from @offset), as of its @version: the values kept_holds looked
     * for in them. A few thousand, then all forgotten.
     */
    struct IndexHeld {
        uint64_t region = 0, version = 0, size = 0;
        uint32_t offset = 0;
        int64_t held[2] = { -1, -1 };
        bool holds[2] = {};
        id<MTLBuffer> buffer = nil; /* (kept_holds': unused, data given) */
    };
    std::unordered_map<uint64_t, IndexHeld> index_held_;
    IndexHeld &index_held(uint64_t region, uint32_t offset, uint32_t size, uint64_t version);

    static bool kept_holds(auto &k, uint32_t size, uint32_t value, const void *data)
    {
        for (int i = 0; i < 2; i++) {
            if (k.held[i] == int64_t(value)) {
                return k.holds[i];
            }
        }
        const void *p = data ? data : [k.buffer contents];
        bool found = false;
        if (size == 2) {
            const auto *q = static_cast<const uint16_t *>(p);
            found = value <= 0xffff && std::find(q, q + k.size / 2, uint16_t(value)) != q + k.size / 2;
        } else {
            const auto *q = static_cast<const uint32_t *>(p);
            found = std::find(q, q + k.size / 4, value) != q + k.size / 4;
        }
        k.held[1] = k.held[0];
        k.holds[1] = k.holds[0];
        k.held[0] = value;
        k.holds[0] = found;
        return found;
    }

    /*
     * Uniform buffer @i of @r (ShaderResources::UniformRange): its region's buffer from its offset, else (bytes
     * of its region not yet in the buffer, stale, or zeros to add past its size) a copy of its bytes staged, with
     * zeros to what the shader reads. Its own reference either way, released once the GPU is done.
     */
    UmaSlice uniform_slice(const ShaderResources &r, size_t i);

    /*
     * A shadowed region's range [@offset, @offset + @size) as a buffer of its own, zeros after it to @padded:
     * its bytes as the shadow has them (not yet in the region's buffer while the GPU reads that), or past the bound
     * buffer what the shader reads as zero. Kept (RangeMirror) and given again while no update touched its pages, as
     * Ryujinx's buffer mirrors: one copy per change, not one per draw.
     */
    UmaSlice range_mirror(auto &g, uint64_t region, uint32_t offset, uint32_t size,
                          uint32_t padded) /* (a UniformRegion) */
    {
        const uint32_t bytes = std::max(size, padded);
        if (mirrors_.size() >= kMaxMirrors) {
            for (auto &[key, m] : mirrors_) {
                give_mirror(m);
            }
            mirrors_.clear();
        }
        const uint64_t key =
            (region * 0x9e3779b97f4a7c15ull) ^ (uint64_t(offset) << 24) ^ (uint64_t(padded) << 44) ^ size;
        RangeMirror &m = mirrors_[key];
        uint64_t newest = 0;
        for (uint32_t p = offset >> kStampShift, last = (offset + std::max(size, 1u) - 1) >> kStampShift; p <= last;
             p++) {
            newest = std::max(newest, g.stamps[p]);
        }
        const bool same = m.region == region && m.offset == offset && m.size == size && m.bytes == bytes;
        /*
         * (Staged if not seen before as it is: a range drawn from once, as a ring's at a new place each draw, would
         * cost a buffer made each draw.)
         */
        if (!same || (!m.buffer && newest > m.stamp)) {
            give_mirror(m);
            m.region = region;
            m.offset = offset;
            m.size = size;
            m.bytes = bytes;
            m.stamp = stamp_;
            return pool_.stage_padded(g.shadow.data() + offset, size, padded);
        }
        if (!m.buffer || newest > m.stamp) {
            if (m.batch > retired_batch_) {
                give_mirror(m);
            }
            /* (Its own buffer again, as it was made: zeros after the bytes already.) */
            const bool zeroed = m.buffer != nil;
            if (!m.buffer) {
                m.buffer = pool_.acquire_shared(bytes);
                if (!m.buffer) {
                    return pool_.stage_padded(g.shadow.data() + offset, size, padded);
                }
            }
            uint8_t *to = static_cast<uint8_t *>([m.buffer contents]);
            std::memcpy(to, g.shadow.data() + offset, size);
            if (!zeroed) {
                std::memset(to + size, 0, bytes - size);
            }
            m.region = region;
            m.offset = offset;
            m.size = size;
            m.bytes = bytes;
            m.stamp = stamp_;
        }
        m.batch = batch_;
        drawing_mirrors_.push_back(key);
        return UmaSlice{ [m.buffer retain], 0, bytes, true, SIZE_MAX };
    }

    /*
     * @m's buffer (if any) back to the pool, once the draws recorded with it are done. (Not to spare_buffers_, by
     * exact size: full of those of other sizes, it let them go, and a new one was made and wired for each change.)
     */
    void give_mirror(auto &m) /* (a RangeMirror) */
    {
        if (m.buffer) {
            pending_bufs_.push_back(std::exchange(m.buffer, nil));
        }
    }

    /*
     * A range of region @g's buffer, its own reference (released once the GPU is done), the region told used: its
     * first @used bytes (0: all) are what the GPU may read.
     */
    UmaSlice region_use(auto &g, uint32_t offset, uint32_t size, uint32_t used = 0) /* (a UniformRegion) */
    {
        if (g.batch <= retired_batch_) {
            g.lo = UINT32_MAX;
            g.hi = 0;
        }
        g.batch = batch_;
        drawing_regions_.push_back(&g);
        g.lo = std::min(g.lo, offset);
        g.hi = std::max(g.hi, offset + (used ? std::min(used, size) : size));
        return UmaSlice{ [g.buffer retain], offset, size, true, SIZE_MAX };
    }

    /*
     * [@offset, @offset + @size) of buffer region @region (a vertex or index buffer's, a buffer texture's), @used as
     * region_use's: region_use's; none if not given.
     */
    UmaSlice region_slice(uint64_t region, uint32_t offset, uint32_t size, uint32_t used = 0);

    /* As kept_buffer_for. */
    id<MTLBuffer> kept_buffer_change(uint64_t key, uint64_t seq, const void *data, size_t n, uint64_t &size);

    /*
     * As a draw or dispatch ends: if it was encoded into a later batch than the one its kept buffers were found
     * in (committed partway: a read, a wait), that one is theirs. Else they were let go of (spare_buffer: evicted,
     * patched over, made volatile) by the batch before, and reused while the GPU still read them there.
     */
    /*
     * The outermost one also marks where the draw's or dispatch's own pending slices and buffers start (as
     * pending_from_): what it stages before a commit partway (its sampler and storage-buffer tables, then a pass
     * change ending the batch) is read by its commands after it, so flush_cmd hands those to the next batch.
     */
    struct DrawnStamp {
        MetalRenderer &r;
        const uint64_t batch;
        explicit DrawnStamp(MetalRenderer &m) : r(m), batch(m.batch_)
        {
            if (r.drawn_stamps_++ == 0) {
                r.pending_from_ = { r.pending_slices_.size(), r.pending_bufs_.size() };
            }
        }
        ~DrawnStamp()
        {
            if (r.batch_ != batch) {
                for (uint64_t key : r.drawn_keys_) {
                    auto it = r.buffers_.find(key);
                    if (it != r.buffers_.end() && it->second.used == r.draw_serial_) {
                        it->second.batch = std::max(it->second.batch, r.batch_);
                    }
                }
            }
            r.drawn_keys_.clear();
            if (--r.drawn_stamps_ == 0) {
                r.pending_from_ = { SIZE_MAX, SIZE_MAX };
            }
        }
    };

    /*
     * Of a draw whose arguments or indices a pending write holds (DrawCall::args_ticket, indices_ticket), first: the
     * arguments waited for and read into @in if the GPU cannot take them from there (draw_indirect).
     */
    void find_pending(DrawInput &in);
    /*
     * @d (of @in) with the arguments made by the GPU, before this batch, from that write: the count cut off after
     * DrawCall::count vertices from 0, quads as triangles of quad_indices(); or @d's own, but for the instances.
     */
    void draw_indirect(DrawOp &d, const DrawInput &in);
    /*
     * The draw's indices made by the GPU, before this batch, from that write, as Metal takes them: of 32 bits, the base
     * vertex added, all ones only where primitives restart, none past DrawCall::indices_most. (No buffer: failed.)
     */
    UmaSlice pending_indices(const DrawInput &in);
    bool pending_kernels(); /* those two's (kPendingMslSource) made; false if they cannot be */
    /* The indices of the triangles of DrawCall::kMostArgsVertices vertices' quads, as assemble_primitives has them. */
    id<MTLBuffer> quad_indices();
    /*
     * The most instances of @in that are drawn, as a count of garbage must not keep the GPU busy for seconds:
     * kMostInstances if they are all the same picture (that shows only where more than that many are blended), else
     * more than the macro is run for (its interpreter's kMaxSteps).
     */
    static uint32_t most_instances(const DrawInput &in);
    static constexpr uint32_t kMostInstances = 1024, kMostInstancesTold = 1u << 21;
    static constexpr uint32_t kIndirectSlots = 256; /* of 5 words each, in args_ */
    id<MTLBuffer> quad_indices_ = nil, args_ = nil;
    uint64_t args_batch_ = 0;
    uint32_t args_used_ = 0;
    id<MTLComputePipelineState> args_pso_ = nil, indices_pso_ = nil;
    /* What the GPU writes of a draw's transform feedback into one buffer (place_stream_out): @capture's into @to. */
    struct StreamOutCopy {
        id<MTLBuffer> capture, to;
        UmaSlice prims; /* the vertices, by slot in the capture, that an instance's primitives have */
        uint64_t offset;
        NSUInteger vertices;
        struct {
            uint32_t words, vid_count, prims, stride; /* the words of a vertex captured, and of one streamed out */
        } params;
        std::vector<std::array<uint32_t, 2>> words; /* those streamed out: where in the one and (~0: a 0) the other */
    };
    std::vector<StreamOutCopy> stream_outs_; /* the open pass's */
    id<MTLComputePipelineState> stream_out_pso_ = nil;
    uint64_t streamed_vertices_ = 0; /* of the draw under way, by its parts so far */
    /*
     * Captures of so many bytes in a batch commit it, and one of more is waited for: their memory is free only once the
     * GPU is done.
     */
    static constexpr uint64_t kMostCaptured = 32ull << 20;
    uint64_t captured_bytes_ = 0; /* of the batch being recorded */
    /*
     * A storage buffer's: the buffer kept for it if it is read only (StorageBufferData::key; @kept set, and
     * the reference released once the GPU is done), else one staged from its data, the caller's to give back.
     */
    id<MTLBuffer> storage_buffer(const StorageBufferData &b, bool &kept);

    /*
     * Least recently drawn kept buffers dropped, down to kBufferBudget; not those of this draw. In two steps: a
     * notice that the engine's thread drops it (evicting_), then let go of once a draw or dispatch gathered after the
     * engine took it runs (ShaderResources::kept_marker past it): those before have run, none after names it. Not if
     * told again meanwhile (made again or changed: the engine knows it again) or drawn from by this one.
     */
    void trim_buffers();

    /* The textures (texture_cache_), as the renderer's. */
    bool has_texture(uint64_t key, uint64_t seq) const override { return texture_cache_.has_texture(key, seq); }

    bool revalidate_texture(uint64_t key, uint64_t seq, uint64_t hash) override
    {
        return texture_cache_.revalidate_texture(key, seq, hash);
    }

    /*
     * Every register draw() and what it calls read (those of fill_targets, dynamic_state,
     * PipelineCache::depth_stencil_state, the shader helpers: blend_ucode_targets, target_takes_floats...). One read
     * not here reads a stale value on the render thread (SWVM_HOST_POISON=1: a poisoned one).
     */
    void host_registers(std::vector<std::pair<uint32_t, uint32_t>> &out) const override;

    int draw_depth_target(const DrawInput &in) const override { return texture_cache_.draw_depth_target(in); }

    bool has_depth_target(uint64_t key, uint32_t width, uint32_t height) const override
    {
        return texture_cache_.has_depth_target(key, width, height);
    }

    /*
     * Of each of @instances, the vertices (ids) of the triangles @prims (slots of what @cap captured from
     * @vid_base, @layout) of the face drawn, the other culled (points_by_face): the face found as the GPU's, from the
     * winding in window coordinates (the sign of the positions' homogeneous determinant, and the viewport's scales').
     */
    static std::vector<std::vector<uint32_t>> points_of_face(const EngineRegs &r,
                                                             const Shader::Backend::MSL::CaptureLayout &layout,
                                                             id<MTLBuffer> cap, const std::vector<uint32_t> &prims,
                                                             uint32_t vid_base, uint32_t vid_count, uint32_t instances);

    /*
     * Fill rectangle (GraphicsPipeline::fill_rectangle): of each of @instances, the triangles @prims (slots of what
     * the vertex program captured at @v, @layout, @vid_count to an instance) as their bounding rectangles in
     * normalized device coordinates, which are as much the window's (the viewport scales each axis), as @layout lays
     * vertices out, 4 to a rectangle, to @out; the 2 triangles of each, wound as the triangle was (the same face), to
     * @indices. Their attributes as the triangle's plane has them at the corners, as the fragment program @fs
     * interpolates them: perspective-correct, linear (noperspective) or the provoking vertex's (flat). A triangle
     * with a vertex at or behind the eye (w <= 0) as it is; one of no area, none.
     */
    static void fill_rectangles(const EngineRegs &r, const Shader::Info &fs,
                                const Shader::Backend::MSL::CaptureLayout &layout, const float *v,
                                const std::vector<uint32_t> &prims, uint32_t vid_count, uint32_t instances,
                                std::vector<float> &out, std::vector<uint32_t> &indices);

    /*
     * Wide or stippled lines (Shader::wide_lines), as the console draws them: of each line @prims has (2 slots
     * each, as fill_rectangles'; of a strip or loop, @strips, the stipple continues where a line starts at the last
     * one's end), the fragments a 1-pixel line has by the diamond-exit rule (the diamond holding its bottom corner),
     * each widened into a span of line_width() pixels along the minor axis, centred on the line ([v - w/2, v + w/2)
     * at the pixel's centre); the stipple counting those fragments. As quads of whole runs of them, in
     * fill_rectangles' layout, their attributes the line's at each corner's major-axis position (the provoking
     * vertex's, flat). A line with an end at or behind the eye (w <= 0) is not drawn.
     */
    static void wide_lines(const EngineRegs &r, const Shader::Info &fs,
                           const Shader::Backend::MSL::CaptureLayout &layout, const float *v,
                           const std::vector<uint32_t> &prims, bool strips, uint32_t vid_count, uint32_t instances,
                           std::vector<float> &out, std::vector<uint32_t> &indices);

    /*
     * Conservatively rasterized triangles or lines (Shader::conservative_raster, @lines: of @prims' 2 slots each):
     * each as fill_rectangles' rectangle (its layout, attributes over the primitive's plane), the box of the pixel
     * centres whose square, grown by @dilation quarter pixels, can touch it (and a little more), and its record for
     * the fragment program's test (MSL::kConservativeTextureIndex) to @records, one for each triangle out. Window
     * positions as Metal's viewport @vp and the draw's @clip_y_scale make them, at the console's 1/256-pixel
     * precision; the tests in 1/512 pixels. A line as a rectangle a pixel wide, end to end (one record: its pixels
     * drawn once). A triangle with a vertex at or behind the eye as it is (its record passing every pixel); a line
     * with an end there, or one of no length, and a triangle of no area: none.
     * With @samples (mixed samples' triangles, Shader::raster_samples), the record is the triangle itself (no
     * growth; on an edge inside only if it is a top or left one, as rasterization's ties) for the fragment program's
     * samples, the rectangle around every pixel whose square touches it.
     * With @smooth (Shader::smooth_primitives: 1 lines, 2 points of @prims' 1 slot each), the rectangle around every
     * pixel centre a smoothed line or point can cover, its record (after the box) the line's ends, half width and
     * ramp (A, S) or the point's centre, radius and ramp, as floats in pixels (the ends at the console's precision);
     * 3, conservative points: the point's centre and the bound on its pixels' squared offsets.
     */
    static void conservative_primitives(const EngineRegs &r, const Shader::Info &fs,
                                        const Shader::Backend::MSL::CaptureLayout &layout, const float *v,
                                        const std::vector<uint32_t> &prims, bool lines, uint32_t vid_count,
                                        uint32_t instances, const MTLViewport &vp, float clip_y_scale,
                                        uint32_t dilation, bool samples, uint32_t smooth, std::vector<float> &out,
                                        std::vector<uint32_t> &indices, std::vector<uint32_t> &records);

    /*
     * The same without a stipple, made by the GPU from the capture (FixedPipelines::wide_line_pipeline), not
     * waited for: a line one quad (the rule draws one run). Its kernel's inputs staged, its quads' buffer and
     * indices; lines 0 if none can be made.
     */
    struct LineQuads {
        id<MTLComputePipelineState> pso = nil;
        FixedPipelines::WideLineParams params{};
        uint32_t lines = 0, instances = 0;
        UmaSlice prims, modes, indices;
        id<MTLBuffer> out = nil;
    };

    /*
     * Whether a triangle (its vertices as @layout lays them out) is of the face drawn, the other culled: from
     * its winding in window coordinates, the sign of the positions' homogeneous determinant and the viewport's scales'.
     */
    struct FaceTest {
        int px, py, pw;
        bool keep_front, cw, mirrored;
        FaceTest(const EngineRegs &r, const Shader::Backend::MSL::CaptureLayout &layout)
            : px(layout.offset[static_cast<size_t>(Shader::IR::Attribute::PositionX)]),
              py(layout.offset[static_cast<size_t>(Shader::IR::Attribute::PositionY)]),
              pw(layout.offset[static_cast<size_t>(Shader::IR::Attribute::PositionW)]),
              keep_front(r[kCullFace] == 0x0405), /* back culled */
              cw((r[kFrontFace] == 0x0900) != bool(r[kWindowOrigin] & (1u << 4))),
              mirrored((reg_float(r, kViewportTransform0) < 0.0f) != (viewport_scale_y(r) < 0.0f))
        {
        }
        bool kept(const float *a, const float *b, const float *c) const
        {
            if (px < 0 || py < 0 || pw < 0) {
                return true;
            }
            const float *p[3] = { a, b, c };
            double m[3][3];
            for (int k = 0; k < 3; k++) {
                m[k][0] = p[k][px];
                m[k][1] = p[k][py];
                m[k][2] = p[k][pw];
            }
            const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            const bool clockwise = (det > 0.0) != mirrored;
            return det != 0.0 && (clockwise == cw) == keep_front;
        }
    };

    /*
     * Polygon mode point after a geometry program or the renderer's tessellation: of the triangles @list (3
     * indices each, or, @strips, strips with restarts between), the vertices of each, as points; of those of the face
     * drawn only if the other is culled (@cull_one), the vertices at @v as @layout lays them out.
     */
    static std::vector<uint32_t> triangle_points(const EngineRegs &r, const Shader::Backend::MSL::CaptureLayout &layout,
                                                 const float *v, const uint32_t *list, size_t n, bool strips,
                                                 bool cull_one);

    /* The draw @d of the points triangle_points found (none: nothing drawn), kept in @slices. */
    void draw_points(DrawOp &d, const std::vector<uint32_t> &points, std::vector<UmaSlice> &slices);

    /*
     * Between the draws @part is drawn as (draw_in_parts, draw_polygon_modes), each going on from what the one before
     * wrote: the storage buffers it wrote (their write-back a read to come, StorageBufferData::ticket) are bound as
     * they are by the next, which then has the only write-back. @reads: those of the draws before.
     */
    void go_on_from(DrawInput &part, std::vector<uint64_t> &reads);

    /* What a draw made of @in wrote, back into @in (draw()'s outputs); @reads, go_on_from's, given up. */
    void take_outputs(DrawInput &in, DrawInput &from, const std::vector<uint64_t> &reads);
    void take_storage(DrawInput &in, DrawInput &from, const std::vector<uint64_t> &reads);

    /*
     * After a draw handed over again for its next layer (DrawInput::more_layers), and after the last: the fragment
     * program runs once for each fragment of all layers, so each layer goes on from what the one before wrote, and
     * the last's write-back is the only one. The programs before it run anew for each layer, where the console runs
     * them once: when only they write, each layer writes over the same again, from the memory before the draw (but
     * in a buffer written in place, a pending write's or a kept copy, or once a layer was waited for, on what the
     * layer before left: DIFFERENCES.md).
     */
    void next_layer(DrawInput &in);
    struct LayerStorage {
        uint64_t size, from_ticket, from_offset;
        size_t from_index;
    };
    std::vector<LayerStorage> layer_storage_; /* the storage buffers as the caller gave them */
    std::vector<uint64_t> layer_reads_;       /* the layers' write-backs so far */
    bool layers_drawn_ = false;               /* between two layers of a draw */

    /* Whether a program writes memory (storage buffers, images). */
    static bool writes_memory(const Shader::Info &info);

    /*
     * Draw @in as parts of @chunk instances each (its captures too large: kMaxCaptureBytes), in order: the
     * instances are independent, and transform feedback, written instance by instance, goes on in each from where
     * the part before left off. Each part goes on from what the one before wrote (storage, images).
     */
    bool draw_by_instances(DrawInput &in, uint32_t chunk);

    /*
     * Draw @in (one instance, its captures too large: a geometry program's, tessellation's, transform feedback's,
     * rebuilt primitives') as parts of @chunk of its @total primitives each (prim_part_), each capturing its own
     * primitives' vertices, geometry primitive ids going on (GsParams::prim_base), transform feedback from where the
     * part before left off: its vertex program runs for the vertices of each part, so it writes memory only if no two
     * parts share one (draw_captures).
     */
    std::optional<std::pair<uint32_t, uint32_t>> prim_part_; /* the first primitive and how many */
    uint32_t part_tess_prims_ = 0; /* of patches: the primitives tessellated in the parts so far */
    bool draw_by_primitives(DrawInput &in, uint32_t total, uint32_t chunk);

    template <typename Part> bool draw_in_parts(DrawInput &in, uint32_t total, uint32_t chunk, Part &&part_of)
    {
        DrawInput part = in;
        std::vector<uint64_t> reads;
        std::vector<size_t> written(in.stream_out_buffers.size(), 0);
        std::array<uint64_t, 4> primitives{}, needed{};
        bool ok = true;
        for (uint32_t first = 0; first < total; first += chunk) {
            if (first) {
                go_on_from(part, reads);
            }
            part_of(part, first, std::min(chunk, total - first));
            for (size_t i = 0; i < written.size(); i++) {
                const auto &all = in.stream_out_buffers[i].data;
                part.stream_out_buffers[i].data.assign(all.begin() + std::min(written[i], all.size()), all.end());
                part.stream_out_buffers[i].written = 0;
            }
            part.stream_out_primitives = {};
            part.stream_out_needed = {};
            ok = draw(part) && ok;
            prim_part_.reset();
            for (size_t i = 0; i < written.size(); i++) {
                const auto &w = part.stream_out_buffers[i];
                std::copy(w.data.begin(), w.data.begin() + w.written,
                          in.stream_out_buffers[i].data.begin() + written[i]);
                written[i] += w.written;
            }
            for (size_t s = 0; s < 4; s++) {
                primitives[s] += part.stream_out_primitives[s];
                needed[s] += part.stream_out_needed[s];
            }
        }
        take_storage(in, part, reads);
        for (size_t i = 0; i < written.size(); i++) {
            in.stream_out_buffers[i].written = written[i];
        }
        in.stream_out_primitives = primitives;
        in.stream_out_needed = needed;
        return ok;
    }

    bool draw(DrawInput &in) override;

    /* A compute program's pipeline state, compiled once per program; nil if it does not compile. */
    id<MTLComputePipelineState> compute_pipeline(const ComputePipeline &p);

    void prepare_compute(const std::vector<const ComputePipeline *> &pipelines) override;
    void expect_compute(const ComputePipeline &pipeline) override;

    /* A new compute pipeline state for @p: of the renderer's own, reads only shader_options_ (prepare_compute). */
    id<MTLComputePipelineState> make_compute_state(const ComputePipeline &p);

    /*
     * A dispatch goes in the command buffer after the draws before it, in a compute encoder of its own (the
     * render pass open ended), so it sees what they drew; Metal orders the encoders' accesses of the textures
     * they share. One that writes storage buffers is waited for, for them to be written back to memory (as draws
     * that write them are); the draws after it then come after it in memory as well.
     */
    bool dispatch(ComputeInput &in) override;

private:

    /*
     * Whether target @i is also another, or an image the draw stores to, and writes nothing (its color mask is
     * empty, or the program has no output for it): left out, as Metal's attachments must not overlap; it would store
     * what it loaded over what the other drew, or over what the programs stored.
     */
    static bool writes_nothing_over_another(const DrawInput &in, uint32_t i);
    /* Whether a draw may write target @i: the program has an output for it, and its color mask is not empty. */
    static bool writes_color(const DrawInput &in, uint32_t i);

    /* core_.log_once from threads prepare() runs (one lock with the compile threads'). */
    template <typename... Args> void log_once_locked(const char *fmt, Args... args)
    {
        pipelines_.log_once_locked(fmt, args...);
    }

    /* @d's targets' formats and color state, as a draw with @r and outputs for @outputs of the targets has them. */
    static void fill_targets(PipelineDesc &d, const MTLPixelFormat rt_formats[kNumRenderTargets],
                             const uint32_t rt_guest_formats[kNumRenderTargets], MTLPixelFormat depth_fmt,
                             MTLPixelFormat stencil_fmt, const EngineRegs &r, uint32_t outputs = 0xff);

    /*
     * PipelineDesc::vertex_function of the tessellation evaluation program: of SET_TESSELLATION_PARAMETERS,
     * the spacing (hardware's: integer, fractional odd, fractional even) as Metal's partition mode, and the winding
     * of the output triangles: bit 8 clockwise as Ryujinx's (GL's cw), which is Metal's (measured: the same
     * orientation in position_in_patch's u, v). The factors per patch and instance, of the control program; else
     * one for all, of the registers.
     */
    static uint32_t tessellation_bits(const EngineRegs &regs, bool control_program);

    bool take_states(std::vector<std::vector<uint8_t>> &states) override { return pipelines_.take_states(states); }

    void prepare(const std::vector<const GraphicsPipeline *> &pipelines,
                 const std::vector<std::vector<uint8_t>> &states, std::vector<bool> &used) override;

    /*
     * The samples a draw's targets have on the host: of the targets' mode (SET_ANTI_ALIAS), antialiased
     * (SET_ANTI_ALIAS_ENABLE), as many as the host has; 8 (and for 16) as two passes of 4 (PassTargets::color_later),
     * where the host places samples.
     */
    uint32_t pass_samples(const DrawInput &in);
    static constexpr uint32_t kMetalSamples = 4; /* the most of a Metal pass */


    /* @t's multisample copy of @samples (Target::ms), made again from its pixels if not of them as they are. */
    id<MTLTexture> target_ms(Target &t, uint32_t samples);

    /* Likewise for a depth target: its stencil through a buffer (a shader reads no stencil of it). */
    id<MTLTexture> depth_ms(DepthTarget &dt, uint32_t samples);

    /* Viewport @v's depth range: the extents', as Ryujinx's (swapped when the Z scale is negative). */
    static void viewport_depth_range(const EngineRegs &r, uint32_t v, double &znear, double &zfar);

    /*
     * @pass_width x @pass_height: the area all attachments cover, which the scissor stays within. Into @s (a
     * draw op's, made again): all but the viewports and scissors past those set, as a new one, not one made (zeroed)
     * and copied each draw.
     */
    void dynamic_state(DynamicState &s, const EngineRegs &r, uint32_t target_width, uint32_t target_height,
                       uint32_t pass_width, uint32_t pass_height, bool has_depth, bool has_stencil, Topology topology,
                       const uint32_t rt_guest_formats[kNumRenderTargets], bool depth_attached = false);

    static void apply_dynamic_state(id<MTLRenderCommandEncoder> enc, PassState &have, const DynamicState &s);

    /*
     * For commands other than draws: the render pass open ended. Counted towards the batch's end unless
     * @counted is false: for those made or not as far as the GPU has got (predicates decided by it), which would
     * else move where batches end with its pace. Nor is the pass that goes on after it (pass_cut_).
     */
    void ensure_cmd(bool counted = true);

    /* ensure_cmd for a draw, which may go on in the render pass open. */
    void draw_cmd();

    /*
     * Commits the pending commands. Committed batches stay in flight with the buffers they read until Metal has run
     * them (a queue runs its command buffers in order): @wait waits for all of them, for the CPU to see what they
     * wrote; else only for the oldest beyond kMaxInFlight, so the CPU does not run far ahead of the GPU.
     */
    void flush_cmd(bool wait);

    /*
     * Encoding. The GPU thread decides what is encoded and records it (rec) as ops, which the encoder thread
     * (encode_loop) runs in order: Metal's encoding then costs the GPU thread nothing. What an op uses is resolved
     * when it is recorded; Metal objects are released after the ops recorded before (retire), by when the command
     * buffers that use them hold them. Batches, a command buffer each, are numbered: batch_ the one recorded
     * (open_ if it has commands), done_ the last that Metal has run (with all before it).
     */
    void rec(Op &&op);

    void push_op(Op &&op);

    /* The ops recorded, to the encoder thread; not @wake: if asleep, woken only once there are kOpsPerWake. */
    void hand_off(bool wake = true);

    void retire(id obj);
    /*
     * A new texture of target @t's samples as memory holds them (Surface::ms_x/y @ms_x, @ms_y), drawn from its
     * multisample copy; nil if that is not the target as it is (written since) or not of those samples. The
     * caller retires it.
     */
    id<MTLTexture> ms_samples(Target &t, uint32_t ms_x, uint32_t ms_y);
    /* @t's (a Target's or DepthTarget's) multisample textures of @samples there, of nothing yet if made now. */
    template <typename T> bool make_ms(T &t, uint32_t samples)
    {
        const bool eight = samples > kMetalSamples;
        samples = std::min(samples, kMetalSamples);
        if (!t.ms || t.ms.sampleCount != samples || t.ms.width != t.width || t.ms.height != t.height ||
            t.ms.pixelFormat != t.pixel_format || eight != (t.ms_later != nil)) {
            retire(t.ms);
            retire(t.ms_later);
            t.ms = fixed_.new_ms_texture(t.pixel_format, t.width, t.height, samples);
            t.ms_later = eight ? fixed_.new_ms_texture(t.pixel_format, t.width, t.height, samples) : nil;
            t.ms_generation = 0;
        }
        return t.ms && (!eight || t.ms_later);
    }

    void encode_loop();

    /* Metal's completion handler of batch @b. */
    void batch_completed(uint64_t b);

    /*
     * SWVM_GPU_LAG=N (0 to kMaxInFlight; default off, -1), for tests: what the encoding asks of the GPU's
     * progress (batch_done, reads_done) is answered by the count of batches alone, not by how far Metal has got: a
     * batch is done once N more are committed, and flush_cmd waits for it then (so it is). What is decided from it
     * (pass ends, predicates retired, write-backs landed) is then the same in every run, at the GPU pace chosen: 0 as
     * if the GPU ran each batch at once, kMaxInFlight as far behind as it may get. Two paces are to give the same
     * images, but for the GPU's own: where passes end changes which pixel quads it packs, so a few pixels' implicit
     * derivatives (a texture's level) at triangles' edges. With 12, the same in every run also with the render thread
     * and compiles in the background (a stressed replay's pass log, 8 runs of 8); about 1.5 ms a frame of GPU thread
     * more than without (reads pending longer), so for tests.
     */
    static int gpu_lag();

    /* What is asked of the GPU's progress. */
    enum LagSite : unsigned { kLagReads = 1, kLagSamples = 2, kLagPredicates = 4, kLagBuffers = 8, kLagTickets = 16,
                              kLagMemory = 32, kLagFaults = 64, kLagSpares = 128 };
    /*
     * SWVM_GPU_LAG_REAL=mask, with SWVM_GPU_LAG: these kinds of asks answered by the GPU's progress after all.
     * By default those whose answers do not change what is encoded (kept buffers patched or copied the same, memory
     * and spare buffers reused once free: kLagMemory, kLagSpares) and the vCPUs' (when the guest touches GPU output
     * is not the GPU thread's to pace): by the
     * count, a vCPU would wait for N more batches. Then the renderer runs nearly as fast as without, and two runs
     * encode the same at any pace.
     */
    static bool lag_real(unsigned site);

    /* SWVM_PASS_LOG=1, for tests: each render pass's end, batch committed and frame shown, to stderr. */
    static bool pass_log();

    /* Whether batch @b (0: none) has been run: committed, and Metal done with it (gpu_lag: by the count). */
    bool batch_done(uint64_t b, unsigned site) const;

    /*
     * The last batch with commands: the one being recorded, or if it has none yet the one before (it is not sent until
     * it has some, so nothing may wait for it).
     */
    uint64_t last_batch() const { return open_ ? batch_ : batch_ - 1; }

    /*
     * Waits for batch @b (0: none), committed. The batch being recorded with no commands in it (a read made
     * where nothing was encoded, as by a draw skipped) is never committed: what it waits for is the batches before.
     */
    void wait_batch(uint64_t b);

    /*
     * Commits the pending commands now and then, for the GPU to start on them; not in the middle of a render
     * pass (whose targets the next would load and store again), which may commit when the next begins
     * (flush_at_pass_change), up to kMaxPassDraws.
     */
    void maybe_flush_batch();

    /*
     * Not by the clock (as Ryujinx's AutoFlushCounter.ShouldFlushAttachmentChange: some draws, and a millisecond
     * since the last): where batches end decides where passes with predicated draws end (predicated), and so a few
     * pixels at edges; by the commands only, so the same in every run (but for what DIFFERENCES.md has). Some draws
     * (kPassChangeDraws) for the GPU to start on, as the millisecond would: with fewer the commits cost more than they
     * gain, with more the GPU starts late on work the game waits for (with the draws as the only condition, in a frame
     * limited by the CPU and the GPU: 52, 54, 55, 54, 53 fps at 1, 6, 16, 64, 256).
     *
     * And work that is worth a command buffer (~80 us of the CPU's time, most of it the kernel's and the threads it
     * wakes; by the draws alone, ~25 a frame): many draws (kBatchDraws), or some passes and other work (kBatchPasses).
     * Most are committed while the GPU is milliseconds behind, where a small one gains nothing.
     */
    void flush_at_pass_change();
    /*
     * The batch with the counts that the draw being made reads (Queries::counts_ready), 0 if none: not sent at a pass
     * change, for that draw would then wait until the GPU is done with it.
     */
    uint64_t counts_in_ = 0;

    Core &core_;
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    bool open_ = false;     /* batch_ has commands */
    uint64_t batch_ = 1;    /* the batch being recorded */
    uint32_t pending_ops_ = 0;
    uint32_t draw_viewports_ = 1; /* of the draw being encoded: as many as dynamic_state sets */
    /* The encoder thread and the ops for it (rec, hand_off); batches Metal has run (batch_completed). */
    static constexpr size_t kOpsPerHandOff = 32;
    /*
     * An encoder asleep is woken only for this many (or the batch's end): it takes a hand-off's ops in less time than
     * they take to record, so each was a sleep and a wake of it.
     */
    static constexpr size_t kOpsPerWake = 128;
    std::vector<Op> ops_;
    std::thread encoder_;
    std::mutex enc_mutex_;
    std::condition_variable enc_cv_;
    std::vector<Op> enc_ops_;
    bool enc_waits_ = false; /* the encoder sleeps, not told to wake yet */
    bool enc_stop_ = false;
    std::mutex done_mutex_;
    std::condition_variable done_cv_;
    std::atomic<uint64_t> done_{ 0 };
    std::set<uint64_t> completed_; /* past done_ + 1 */
    std::vector<UmaSlice> pending_slices_;
    /* draw's lists of a draw's slices and storage buffers, kept with their room from draw to draw. */
    struct DrawScratch {
        std::vector<UmaSlice> vertex_slices, ubo_slices, ubo_lists[5];
        std::vector<StorageBind> ssbo_lists[5], ssbos; /* by program; all, by storage buffer */
        PipelineDesc pdesc;
        uint64_t pdesc_layout = 0; /* the VertexLayout::serial of what pdesc has from layouts on; 0: none */
    } draw_scratch_;
    /*
     * What the vertex layouts and attributes of a draw come to (make_vertex_layout): of its programs, its attributes'
     * registers and, of the streams those name, what StreamKey has. Kept for the next draw with the same, by its
     * programs (vertex_layout), as are the pipeline states found with it, by the rest of their description
     * (kept_state): neither is worked out, hashed or looked up again for each draw.
     */
    struct VertexLayout {
        static constexpr size_t kHead = offsetof(PipelineDesc, layouts); /* the rest: all but layouts and attributes */
        struct StreamKey {
            uint32_t enabled, stride, divisor, size; /* @size of one of no stride only (its layout's stride) */
            bool operator==(const StreamKey &) const = default;
        };
        static StreamKey stream_key(const VertexStreamData &d);
        /* Whether it is @in's. */
        bool of(const DrawInput &in) const;

        const GraphicsPipeline *pipeline = nullptr;
        uint64_t pipeline_id = 0; /* (another pipeline may come to be where one was) */
        uint32_t formats[32] = {};
        uint32_t named = 0; /* the streams of attributes fetched: bit j, @streams[j] */
        std::array<StreamKey, kNumVertexStreams> streams{};

        uint64_t serial = 0; /* its own: another each time one is made */
        PipelineDesc::Layout layouts[31] = {};
        PipelineDesc::Attribute attributes[32] = {};
        /* The streams bound, in order, and the buffer index of each. */
        uint32_t bound = 0;
        std::array<uint8_t, kNumVertexStreams> stream{}, slot{};
        uint32_t zero_slot = 0;
        bool zeros = false; /* attributes not fetched: constant zeros at @zero_slot */

        struct State {
            id<MTLRenderPipelineState> pso = nil; /* (PipelineCache keeps those it made) */
            uint8_t head[kHead];
        };
        std::array<State, 2> states;
        uint32_t next_state = 0;
    };
    static constexpr size_t kLayoutSets = 256; /* of two */
    std::vector<VertexLayout> vertex_layouts_ = std::vector<VertexLayout>(2 * kLayoutSets);
    std::array<uint8_t, kLayoutSets> older_layout_{}; /* each set's to make again */
    uint64_t layout_serial_ = 0;
    VertexLayout &vertex_layout(const DrawInput &in);
    void make_vertex_layout(const DrawInput &in, VertexLayout &l);
    /*
     * set_gpu_ram's memory, wrapped (never released while the renderer lives), as buffers of a stride each (not
     * overlapping, so reads to the same bytes are in one buffer, ordered by Metal). Not one: without the residency
     * set (before macOS 15, or if it cannot be made) a buffer unused for ~2 s is unwired, and its next use wires it
     * whole again, which for all of GPU RAM took 120-200 ms of GPU time.
     */
    static constexpr uint64_t kGpuRamStride = uint64_t(64) << 20;
    std::vector<id<MTLBuffer>> gpu_ram_;
    id gpu_ram_residency_ = nil; /* id<MTLResidencySet>, macOS 15 on */
    const uint8_t *gpu_ram_base_ = nullptr;
    /*
     * Storage buffers draws of the pass open wrote, and buffers they read (also vertex streams, buffer textures): a
     * later draw reading one of the first, or writing one of the second in place (claim_read), ends the pass first.
     */
    struct PassWrite {
        id<MTLBuffer> buf;
        bool constant; /* only stores of @value (StorageBufferData::store_constant) */
        uint32_t value;
    };
    std::vector<PassWrite> pass_writes_;
    std::vector<id<MTLBuffer>> pass_reads_;
    /* The draw being recorded's, and the last pass they were added to (pass_serial_; a draw may use several). */
    std::vector<id<MTLBuffer>> draw_reads_;
    uint64_t draw_reads_pass_ = 0;
    /*
     * The targets that draws of the pass open stored to as images (ImageData::target), each with the texture barriers
     * as of the first; and the barriers as the pass began (~0: something was uploaded in it since). Metal orders
     * nothing within a pass: images_behind. (Chains sampled where they are: TextureCache::chain_stored_, whose end of
     * the pass waits for no barrier.)
     */
    struct PassStore {
        uint64_t target, barriers;
    };
    std::vector<PassStore> pass_stores_;
    uint64_t pass_barriers_ = 0;
    /*
     * Whether a texture barrier orders @in after draws of a pass it would go on in, whose attachments are @in's (@pt),
     * with those @stores, begun at @barriers: @in samples or images a target stored to before the barrier, stores to
     * any (a draw before the barrier may have sampled it: not noted), or reads as an image one attached (Metal loads
     * what was there as the pass began).
     */
    bool images_behind(const DrawInput &in, const PassTargets &pt, const std::vector<PassStore> &stores,
                       uint64_t barriers) const;
    std::vector<id<MTLBuffer>> pending_bufs_;
    /* Of the draw or dispatch under way (DrawnStamp): its first entries of pending_slices_ and pending_bufs_. */
    std::pair<size_t, size_t> pending_from_{ SIZE_MAX, SIZE_MAX };
    uint32_t drawn_stamps_ = 0;
    /*
     * The buffer regions the engines name (apply_uniforms), by number: the buffer draws bind ranges of, @bytes
     * long, and (@shadowed: a constant buffer region's) its copy as of the last bytes put in (@shadow), the last batch
     * a draw bound it in and what such draws may read of it ([@lo, @hi)), and the bytes of the copy not yet in the
     * buffer (@stale: the GPU had yet to run draws that may read there); @version: counts changes of its bytes.
     */
    struct UniformRegion {
        id<MTLBuffer> buffer = nil;
        uint32_t bytes = 0;
        bool shadowed = false;
        uint64_t version = 0;
        std::vector<uint8_t> shadow;
        uint64_t batch = 0;
        uint32_t lo = UINT32_MAX, hi = 0;
        std::vector<std::pair<uint32_t, uint32_t>> stale; /* (apart from each other: hold_back) */
        void hold_back(uint32_t from, uint32_t to);
        /* Shadowed: per page (kStampShift), stamp_ as of the last update to it (range_mirror). */
        std::vector<uint64_t> stamps;
        /* Not shadowed: its buffers before, with the batch last drawn from them (apply_uniforms). */
        std::vector<std::pair<id<MTLBuffer>, uint64_t>> olders;
    };
    static constexpr size_t kRegionOlders = 2;
    static void release_region(UniformRegion &g);
    std::unordered_map<uint64_t, UniformRegion> uniform_regions_;
    /* range_mirror's copies, by region, range and padding; stamp_ counts updates to shadowed regions. */
    struct RangeMirror {
        uint64_t region = 0, stamp = 0, batch = 0;
        uint32_t offset = 0, size = 0, bytes = 0;
        id<MTLBuffer> buffer = nil;
    };
    std::unordered_map<uint64_t, RangeMirror> mirrors_;
    uint64_t stamp_ = 0;
    static constexpr uint32_t kStampShift = 12;
    static constexpr size_t kMaxMirrors = 2048;
    std::vector<uint64_t> region_drops_; /* dropped by the last draw or dispatch (apply_uniforms) */
    /* Vertex streams' and read-only storage buffers' memory, kept between draws (kept_buffer_for), by key. */
    struct KeptBuffer {
        id<MTLBuffer> buffer = nil;
        uint64_t seq = 0, size = 0;
        uint64_t used = 0;    /* draw_serial_ of its last draw */
        uint64_t batch = 0;   /* batch_ of its last draw */
        bool reused = false;  /* drawn from again since made */
        bool volatile_ = false; /* written between draws: not kept */
        /* Volatile: the write_seq of its draws' data, and how many draws in a row had it (kept_buffer_change). */
        uint64_t volatile_seq = 0;
        uint32_t volatile_uses = 0;
        /* As indices: values looked for (kept_holds; -1 none) and whether they hold them. */
        int64_t held[2] = { -1, -1 };
        bool holds[2] = {};
        /* What publish_buffer last told the engine of it (seq, size, kept, volatile_), if anything. */
        bool published = false;
        bool evicting = false;   /* asked to be dropped (trim_buffers) */
        uint64_t notice = 0;     /* notices_made_ as its last change was told */
        uint64_t pub_seq = 0, pub_size = 0;
        bool pub_kept = false, pub_volatile = false;
    };
    std::unordered_map<uint64_t, KeptBuffer> buffers_;

    /*
     * Kept buffer @k's Metal buffer given up: a spare, unless a write-back of it is still to land (it was written in
     * place) or a draw to come has it claimed: another's bytes would be put into it before. Then its reference alone.
     */
    void let_go(KeptBuffer &k);

    std::vector<uint64_t> drawn_keys_; /* kept buffers found for the draw or dispatch running (DrawnStamp) */
    SpareBuffers spare_buffers_{ *this };
    /*
     * What the core asks of textures, kept buffers and reads between draws (has_texture, kept_buffer,
     * reads_done), kept apart under res_mutex_: with the core's render thread it asks from its thread while draws
     * run on this one. A texture or kept buffer it was told this renderer has is pinned: not evicted before the
     * submission ends (flush_async), as draws queued before the one it is for may run in between. Pinned as of
     * @pin (pin_gen_ then), let go of once unpinned_ is that far (unpin).
     */
    /*
     * Held for a lookup or two at a time, by both threads, many times a draw: a waiter tries for a while
     * before it sleeps, so neither the wait nor the unlock goes to the kernel (each costs more than what it waits for).
     * (os_unfair_lock: an uncontended try and unlock are an atomic each, not pthread_mutex's calls.)
     */
    struct SpinMutex {
        os_unfair_lock m = OS_UNFAIR_LOCK_INIT;
        void lock()
        {
            for (int i = 0; i < 256; i++) {
                if (os_unfair_lock_trylock(&m)) {
                    return;
                }
#if defined(__aarch64__)
                __builtin_arm_yield();
#endif
            }
            os_unfair_lock_lock(&m);
        }
        bool try_lock() { return os_unfair_lock_trylock(&m); }
        void unlock() { os_unfair_lock_unlock(&m); }
    };
    mutable SpinMutex res_mutex_;
    KeptNotices kept_notices_;
    uint64_t run_marker_ = 0;               /* the kept_marker of the draw or dispatch running */
    /* Kept buffers being dropped (trim_buffers): @at its notice's place, @made notices_made_ then. */
    struct Evicting {
        uint64_t key, at, made, size;
    };
    std::vector<Evicting> evicting_;
    uint64_t evicting_bytes_ = 0;
    std::atomic<uint64_t> lag_pub_{ 1 };   /* batch_ once flush_cmd has waited (gpu_lag) */
    std::atomic<uint64_t> batch_pub_{ 1 }; /* batch_, for reads_done */
    mutable uint64_t pin_gen_ = 1, unpinned_ = 0; /* (under res_mutex_) */

    void publish_buffer(uint64_t key);

    void unpin(uint64_t pins);
    uint64_t buffer_bytes_ = 0;
    uint64_t draw_serial_ = 0;
    uint64_t batch_draw_serial_ = 0; /* draw_serial_ at the last batch commit (SWVM_GPU_SLOW) */
    static constexpr uint64_t kBufferBudget = 192ull << 20;
    /* Keys drawn from once, with their write_seq (kept_buffer_change); forgotten past kSeenOnce. */
    std::unordered_map<uint64_t, uint64_t> seen_once_;
    static constexpr size_t kSeenOnce = 1 << 16;
    static constexpr uint32_t kReviveUses = 4;
    struct InFlight {
        uint64_t batch;
        std::vector<UmaSlice> slices;
        std::vector<id<MTLBuffer>> bufs;
        std::vector<id<MTLTexture>> words; /* retire_words' */
    };
    static constexpr size_t kMaxInFlight = 12;
    std::deque<InFlight> in_flight_;
    /*
     * A finished batch's lists, emptied, for the next to fill (pending_slices_, pending_bufs_): grown from none
     * again each batch, their storage went (medium allocations: madvise) and came back (page faults).
     */
    struct SpareLists {
        std::vector<UmaSlice> slices;
        std::vector<id<MTLBuffer>> bufs;
    };
    static constexpr size_t kSpareLists = 4;
    uint64_t retired_batch_ = 0; /* the last batch whose slices were released */
    std::vector<SpareLists> spare_lists_;
    UmaBufferPool pool_;
    Detiler detiler_;
    PipelineCache pipelines_;
    FixedPipelines fixed_;
    StandIns stand_ins_;
    Queries queries_;
    /* The render pass open (render_encoder): its encoder, command buffer, attachments, visibility buffer. */
    bool pass_open_ = false;
    /* Of render passes begun (render_encoder); a pass begun by an upload in one as well (upload_in_pass). */
    uint64_t pass_serial_ = 0;
    std::vector<Detiler::Upload> surface_uploads_; /* upload_surface's, read_surface's: not recorded yet */
    std::vector<Detiler::Read> surface_reads_;
    std::vector<DepthConvert> depth_packs_, depth_unpacks_; /* hold_depth's */
    std::vector<uintptr_t> fresh_copies_; /* the feedback copies made or kept for the draw: of the pass it begins */
    id<MTLTexture> pass_color_[kNumRenderTargets] = {};
    id<MTLTexture> pass_color_root_[kNumRenderTargets] = {}; /* PassTargets' */
    id<MTLTexture> pass_color_array_[kNumRenderTargets] = {}; /* PassTargets' */
    uint32_t pass_layers_ = 0;
    id<MTLTexture> pass_depth_ = nil, pass_stencil_ = nil;
    id<MTLTexture> pass_color_resolve_[kNumRenderTargets] = {}; /* PassTargets' */
    bool pass_integer_resolve_[kNumRenderTargets] = {};
    id<MTLTexture> pass_color_later_[kNumRenderTargets] = {}, pass_depth_later_ = nil;
    /* Drawing a draw's faces one by one, or its triangles as points (draw()). */
    bool polygon_split_ = false, as_points_ = false;
    id<MTLTexture> pass_depth_resolve_ = nil;
    std::array<uint32_t, 3> pass_empty_ = {}; /* PassTargets::width, height, samples of the pass open */
    uint64_t pass_sample_locations_ = 0;      /* PassTargets::sample_locations of the pass open */
    id<MTLBuffer> pass_visibility_ = nil;
    uint32_t pass_slots_ = 0;
    uint32_t pending_draws_ = 0;
    static constexpr uint32_t kMaxPassDraws = 4096; /* a pass's draws committed at once, at most */
    uint32_t pending_passes_ = 0; /* render passes begun since the last commit, but those going on after a cut */
    /* The last pass was ended by an ensure_cmd not counted, and nothing since; its targets (compared only). */
    bool pass_cut_ = false;
    struct CutPass {
        const void *color[kNumRenderTargets], *color_array[kNumRenderTargets], *depth, *stencil;
        uint32_t slots, layers; /* (slots: for counts, left) */
        std::array<uint32_t, 3> empty;
        uint64_t sample_locations;
        std::vector<PassStore> stores; /* pass_stores_, pass_barriers_: the pass that goes on takes them over */
        uint64_t barriers;
        bool goes_on(const PassTargets &pt, bool counting) const;
    } cut_ = {};
    /* flush_at_pass_change */
    static constexpr uint32_t kPassChangeDraws = 16, kBatchPasses = 8, kBatchDraws = 128;
    TargetCache target_cache_{ *this, core_, device_, pool_ };
    Readbacks readbacks_{ *this };
    TextureCache texture_cache_{ *this, core_, device_, pool_, target_cache_ };
    std::unordered_map<uint64_t, id<MTLComputePipelineState>> compute_pipelines_; /* by ComputePipeline::id */
    /*
     * expect_compute's, by id, until the dispatch comes (compute_pipeline): made by who takes it first, a compile
     * thread or, those all busy, the thread that needs it.
     */
    struct ExpectedCompute {
        ComputePipeline program; /* (what make_compute_state reads: the engine's own may be gone) */
        std::atomic<bool> taken{ false };
        std::promise<id<MTLComputePipelineState>> made;
    };
    std::mutex expected_mutex_;
    std::unordered_map<uint64_t, std::shared_ptr<ExpectedCompute>> expected_compute_; /* (till compute_pipeline) */
    std::unordered_set<uint64_t> known_compute_; /* those expected or prepared so far: not to compile again */
    Samplers samplers_{ core_, device_ };
    /*
     * copy_sampled_targets's copies, by target texture (kept, as are the views: their addresses are the
     * keys), with views of them as the textures sampled; when full, all but those as they are are dropped (their
     * textures spares).
     */
    static constexpr size_t kMaxFeedbackCopies = 8;
    /*
     * Draws that wrote depth or stencil (tested with writes on), counted; and the count as the pass open
     * began.
     */
    uint64_t depth_writes_ = 0, pass_depth_writes_ = 0;
    bool draw_writes_depth_ = false; /* the draw's, counted as it goes into its pass (render_encoder) */
    std::map<uintptr_t, FeedbackCopy> feedback_copies_;
    /* The current draw's: a texture sampled, the copy's view it samples instead. */
    std::map<uintptr_t, id<MTLTexture>> feedback_views_;
    /* The current draw's copy of its depth target, for its depth bounds test (copy_sampled_targets), else nil. */
    id<MTLTexture> depth_bounds_copy_ = nil;
    uint32_t draw_depth_ = 0; /* draws in draw (it draws parts of a draw itself) */
    /*
     * The buffer regions the draw (or dispatch) under way bound (region_use), the range mirrors it bound (their
     * keys: range_mirror), and the reads whose buffers it draws vertices from (stream_slice): a batch committed
     * before it is done (flush_cmd, as for what a capture or tessellation kernel wrote, or a pass change between
     * its binds and its encoding) leaves it going on in the next one, which reads them too.
     */
    std::vector<UniformRegion *> drawing_regions_;
    std::vector<uint64_t> drawing_mirrors_;
    std::vector<uint64_t> drawing_reads_;

    /*
     * What the parts of a draw (draw) pass on to the parts after: what it draws, its programs, targets and pipeline
     * states, its vertex layout and captures, and the resources staged for it. The lists are draw_scratch_'s, kept
     * across draws for their capacity (a draw of parts reuses them: each part's plan is done with before the next).
     */
    struct DrawPlan {
        explicit DrawPlan(DrawScratch &sc)
            : pdesc(sc.pdesc), vertex_slices(sc.vertex_slices), ubo_slices(sc.ubo_slices),
              vs_ubo_list(sc.ubo_lists[0]), tcs_ubo_list(sc.ubo_lists[1]), tes_ubo_list(sc.ubo_lists[2]),
              gs_ubo_list(sc.ubo_lists[3]), fs_ubo_list(sc.ubo_lists[4]), vs_ssbo_list(sc.ssbo_lists[0]), tcs_ssbo_list(sc.ssbo_lists[1]),
              tes_ssbo_list(sc.ssbo_lists[2]), gs_ssbo_list(sc.ssbo_lists[3]), fs_ssbo_list(sc.ssbo_lists[4])
        {
        }

        /* Patches tessellated (by the renderer's tessellation: tess_software), into primitives of tess_vpp vertices. */
        bool tessellated = false, tess_software = false;
        uint32_t tess_vpp = 3;
        std::optional<MTLPrimitiveType> prim; /* what Metal draws */
        /* Polygon mode point: the face's triangles' vertices, of the vertex program's capture or (points_after) of
         * the geometry program's or tessellation's output, of one face only (points_cull_one). */
        bool points_by_face_draw = false, points_after = false, points_cull_one = false;
        /* Rebuilt primitives: the vertex program captured, triangles drawn as rectangles, lines as quads (draw_rectangles). */
        bool fill_rect = false;
        /* Flat inputs: drawn as lines or triangles each with its provoking vertex first (provoking_primitives). */
        bool provoking = false;

        /* Programs: the target's layer in a layered pass (layered_draw), compiles on the compile threads (deferred),
         * the fragment function and its kind (PipelineDesc::fragment), the PS_INVOCATIONS counter. */
        const Target *layered = nullptr;
        bool deferred = false;
        const ShaderModule *mod = nullptr;
        std::shared_future<ShaderModule> mod_async;
        id<MTLFunction> layered_vs = nil;
        FragmentFunction fs;
        uint32_t fragment_kind = 1;
        id<MTLBuffer> fragment_counter = nil;
        /*
         * While PS_INVOCATIONS is counted, a plain draw with the alpha test and no depth writes (the console tests
         * depth before its fragment program: its fragments behind the depth buffer not counted; swvm's alpha test
         * discards in the program, its depth tests late): drawn first counting only (count_only_fragment, early
         * tests, nothing written), then as it is, uncounted.
         */
        id<MTLRenderPipelineState> count_prepass = nil;
        id<MTLBuffer> prepass_counter = nil;
        /*
         * While ZCULL_STATS0 is counted (with SET_ZCULL_STATS on), a plain draw drawn first marking the 8x8 tiles
         * its fragments touch, whether or not they pass the depth test (tile_count_fragment).
         */
        id<MTLRenderPipelineState> tile_prepass = nil;

        /* What the draw writes of its targets: bit i color target i, bit kNumRenderTargets depth or stencil. */
        uint32_t writes = 0;
        /* Targets: the pass's attachments (a descriptor only for a new pass), the area they all cover. */
        PassTargets pt;
        MTLPixelFormat rt_formats[kNumRenderTargets] = {};
        uint32_t rt_guest_formats[kNumRenderTargets] = {};
        uint32_t target_width = 1, target_height = 1;
        uint32_t pass_width = UINT32_MAX, pass_height = UINT32_MAX;
        uint32_t samples = 1;
        MTLPixelFormat depth_fmt = MTLPixelFormatInvalid, stencil_fmt = MTLPixelFormatInvalid;
        bool has_depth = false, has_stencil = false;
        bool depth_attached = false; /* the open pass's depth buffer attached, neither tested nor written */

        /* Vertex layout: the streams' slices, and constant zeros for attributes not fetched (need_zero_vbuf). */
        VertexLayout *layout = nullptr;
        PipelineDesc &pdesc; /* its layouts and attributes the draw's once whole_desc has put them in */
        std::vector<UmaSlice> &vertex_slices;
        /* each slice's buffer index (draw_vertex_layout); kTableSlice: a stream the vertex program fetches itself */
        std::array<uint8_t, 32> vertex_slots{};
        static constexpr uint8_t kTableSlice = 0xff;
        /* Their table (GraphicsPipeline::table_streams), at buffer stream_table_slot. */
        id<MTLBuffer> stream_table = nil;
        uint8_t stream_table_slot = 0;
        uint32_t zero_vbuf_slot = 0;
        bool need_zero_vbuf = false;

        /* Pipeline states: the draw's, the vertex program's capture, the evaluation program's captures. */
        bool has_gs = false, has_tess = false, has_tcs = false;
        id<MTLRenderPipelineState> pso = nil, vs_cap_pso = nil, tes_cap_pso = nil, tes_points_pso = nil;
        std::shared_future<id<MTLRenderPipelineState>> pso_async; /* of a deferred draw */

        /* Captures: the primitives (each vertex as its slot in the vertex program's capture), their sizes. */
        bool capture = false;
        std::vector<uint32_t> prims;
        uint32_t prim_vertices = 0, vid_base = 0, vid_count = 0;
        uint32_t tess_regions = 0;  /* tessellation's patches (as primitives) */
        size_t tcs_out_bytes = 0;   /* the control program's output */
        size_t capture_bytes = 0, gs_out_bytes = 0, gs_index_count = 0;
        uint32_t gs_regions = 0, gs_max_vertices = 0;
        std::array<id<MTLBuffer>, 2> stream_out_bufs{}; /* what transform feedback reads, once done */
        /* The renderer's tessellation's primitives (as indices of its points) and its points' layout. */
        std::vector<uint32_t> tess_list;
        std::optional<Shader::Backend::MSL::CaptureLayout> tes_layout;
        bool tess_prims_dropped = false;
        uint32_t tess_retry_instances = 0; /* drawn again in parts of so many instances (draw_by_instances) */
        uint32_t part_base = 0;            /* of a part of the primitives or patches (prim_part_) */
        uint32_t tess_retry_patches = 0;   /* drawn again in parts of so many patches */
        std::optional<Shader::Backend::MSL::CaptureLayout> vs_layout, gs_layout;

        /* Resources, by stage (vertex, control, evaluation, geometry, fragment). */
        std::vector<UmaSlice> &ubo_slices;
        std::vector<UmaSlice> &vs_ubo_list, &tcs_ubo_list, &tes_ubo_list, &gs_ubo_list, &fs_ubo_list;
        MslDrawState dstate{};
        std::vector<id<MTLBuffer>> ssbo_bufs;
        std::vector<bool> ssbo_kept; /* bound from a kept buffer: not given back to the pool */
        std::vector<StorageBind> &vs_ssbo_list, &tcs_ssbo_list, &tes_ssbo_list, &gs_ssbo_list, &fs_ssbo_list;
        bool need_wait = false, ssbo_written = false;
        UmaSlice idx_slice{};
        MTLIndexType itype = MTLIndexTypeUInt32;
        bool restart = false;
        uint32_t restart_index = 0;
        std::vector<id<MTLResource>> image_bufs;
        std::vector<id<MTLTexture>> image_temps;
        std::vector<AtomicCopy> atomic_copies;
        std::vector<id<MTLTexture>> image_tex;
        size_t vs_tex_count = 0, tcs_tex_count = 0, tes_tex_count = 0, gs_tex_count = 0, fs_tex_first = 0;
        size_t binds_hint = 0; /* the binds a draw op makes room for */
    };

    /* The parts of draw, in order: each given its DrawPlan as those before filled it in. */
    /*
     * POLYGON_MODE is per face, Metal's fill mode for both: a draw whose faces' modes differ is drawn
     * once per face (the other culled), each in its mode. Points (Metal has none): the vertices of the
     * triangles drawn (after culling, as the GPU's) as a list of points; of one face only (points_by_face),
     * of the triangles the vertex program's captured positions say are of it.
     */
    /* Triangles of a geometry program or tessellation drawn as points (triangle_points), the face? */
    std::optional<bool> draw_polygon_modes(DrawInput &in, DrawPlan &dp);

    /* Whether what is rasterized is triangles (which have faces): a geometry program's, the tessellator's or its own. */
    static bool draws_triangles(const DrawInput &in, const DrawPlan &dp);

    /*
     * Triangles of which both faces are culled, a mode Metal has not: only what comes before rasterization, as a draw
     * not rasterized (RASTER_ENABLE off), if any of it shows: what is streamed out, a geometry program's, what the
     * vertex or tessellation programs store, or the tessellator's counts. (None: not such a draw.)
     */
    std::optional<bool> draw_both_culled(DrawInput &in, const DrawPlan &dp);

    /*
     * Counter::kPrimitivesOut of a draw without tessellation or geometry program: its topology's primitives (quads and
     * polygons as their triangles), before culling. Of a part of them (prim_part_), the part's.
     */
    void count_primitives(DrawInput &in, const DrawPlan &dp);
    /*
     * Tessellation (an evaluation program): of patches. Metal's tessellator, into triangles, unless
     * the renderer's (tessellation_software: isolines, points, a geometry program or transform feedback after
     * it). Lines of triangles or quads (D3D11 has none, GL neither) are triangles.
     */
    bool tessellation_drawable(const DrawInput &in, const DrawPlan &dp);
    /*
     * Its programs: their module and fragment function, made now or (deferred) on the compile threads. False: not
     * drawn.
     */
    bool draw_programs(DrawInput &in, DrawPlan &dp);

    /* The draw's fragment function without its depth, if it writes one and the draw has no depth buffer. False: its
     * programs would not compile. */
    bool leave_out_depth(DrawInput &in, DrawPlan &dp);
    /*
     * Its targets and depth buffer as the pass's attachments, the area they all cover, the targets it samples copied
     * (copy_sampled_targets). False: no multisample copy.
     */
    bool draw_targets(DrawInput &in, DrawPlan &dp);
    /* Build vertex descriptor & stage vertex buffers. */
    void draw_vertex_layout(DrawInput &in, DrawPlan &dp);
    /* dp.pdesc, with its vertex layouts and attributes. */
    const PipelineDesc &whole_desc(DrawPlan &dp);
    /* The state found before for dp.pdesc (nil: none), with the draw's vertex layout; and one found, kept there. */
    id<MTLRenderPipelineState> kept_state(DrawPlan &dp);
    void keep_state(DrawPlan &dp);
    /* Of a draw not made: its vertex streams' space, once this batch is done (copies into it may be recorded). */
    void give_back_streams(DrawPlan &dp);
    /*
     * Its pipeline states: the draw's, and the captures before it (the vertex program's, the evaluation program's).
     * False: not drawn (a state not made, or left out while being made).
     */
    bool draw_pipeline_states(DrawInput &in, DrawPlan &dp);
    /*
     * The draw's primitives, for the geometry program (with their adjacent vertices) or transform
     * feedback: each vertex as its slot in the vertex program's capture (VertexCapture), its vertex id less
     * the lowest. And how large what the geometry kernel writes is.
     */
    std::optional<bool> draw_captures(DrawInput &in, DrawPlan &dp);
    /*
     * Before its resources are bound: the pass ended if it reads or writes a buffer against an earlier draw of it,
     * its textures uploaded, its targets marked drawn.
     */
    void draw_hazards_and_uploads(DrawInput &in, DrawPlan &dp);
    /*
     * Prepare per-stage UBO slices (VertexB=0, TessellationControl=1, TessellationEval=2, Geometry=3,
     * Fragment=4), in the order the engine gathered them.
     */
    void draw_stage_uniforms(DrawInput &in, DrawPlan &dp);
    /* Prepare per-stage SSBOs. */
    void draw_stage_storage(DrawInput &in, DrawPlan &dp);
    /* A list with the restart index in it: without it (before anything is made of its indices). */
    void leave_out_restarts(DrawInput &in);
    /*
     * Its indices as Metal draws them: from the buffer region as they are, or a copy (restart index made all ones,
     * 8-bit ones widened).
     */
    void draw_stage_indices(DrawInput &in, DrawPlan &dp);
    /* Its images staged, the stages' texture units counted, the fragment textures' LOD bias. */
    void draw_stage_images(DrawInput &in, DrawPlan &dp);
    /* The vertex streams' slices, each at its buffer index (DrawPlan::vertex_slots). */
    void vertex_binds(std::vector<Bind> &binds, const DrawPlan &dp);
    /* A stage's uniform buffers, at their slots (UniformBufferSlot: past 11, after its storage buffers). */
    void ubo_binds(std::vector<Bind> &binds, Bind::Kind kind, Shader::Stage stage, const std::vector<UmaSlice> &slices,
                   size_t num_storage);
    /* Those of units [from, to), at their unit less @from. */
    void texture_binds(const DrawInput &in, const DrawPlan &dp, std::vector<Bind> &binds, Bind::Kind kind, size_t from,
                       size_t to);
    /*
     * The renderer's tessellation (tessellation_software): the vertex program captured and the
     * control program run as for Metal's (below), then the levels (the control program's, once it has
     * run, or the registers') tessellated by patch (tessellate.h) into domain points and primitives. The
     * evaluation program a vertex function over the points (kTessDomainBufferIndex): drawn by the
     * primitives' indices (also captured for transform feedback), or captured as a vertex program's for
     * the geometry program, whose output is drawn as without tessellation.
     */
    void draw_tessellated_software(DrawInput &in, DrawPlan &dp);
    /*
     * Tessellation, as the geometry program's VTG as compute: the vertex program's outputs captured
     * (the patches' control points, prims); the control program as a kernel, a threadgroup per patch and
     * instance, a thread per output control point (barriers among them), writing those and the patch's
     * values (kTessPatchWords) to memory, then Metal's factors made of the levels among them; the patches
     * drawn by the evaluation program as the post-tessellation vertex function. Without a control
     * program, the vertex program's control points and the registers' levels (one for all).
     */
    void draw_tessellated(DrawInput &in, DrawPlan &dp);
    /*
     * As Ryujinx's VTG as compute: the vertex program's outputs captured (no fragments), every
     * instance's; the geometry program as a kernel, a thread per input primitive (prims), instance and
     * invocation, each writing its own part of the output; that drawn by the geometry program's
     * passthrough, by index, the restarts cutting its strips.
     */
    void draw_geometry(DrawInput &in, DrawPlan &dp);
    /*
     * Rebuilt primitives: the vertex program captured and waited for, then fill_rectangles' or wide_lines' drawn (as
     * draw_geometry's).
     */
    void draw_rectangles(DrawInput &in, DrawPlan &dp);
    /* (Of LineQuads.) */
    LineQuads wide_line_quads(DrawInput &in, DrawPlan &dp);
    /* Without tessellation or a geometry program: the draw op (expanding what Metal cannot draw). */
    void draw_plain(DrawInput &in, DrawPlan &dp);
    /*
     * What draw @in (DrawInput::stream_out_placed), just recorded, streams out: from its capture @capture into its
     * storage buffers as the pass open ends (end_pass), so that no pass ends for it. What uses those buffers before
     * ends the pass, as with any a draw wrote (pass_writes_).
     */
    void place_stream_out(const DrawInput &in, const DrawPlan &dp, id<MTLBuffer> capture);
    /*
     * Of @in.replaced, what need not be loaded if @d, all of the draw, begins a render pass (PassTargets::replaced; the
     * whole condition: ThreedEngine::find_replaced).
     */
    static uint32_t replaced_attachments(const DrawInput &in, const DrawPlan &dp, const DrawOp &d);
    /* Attachments @replaced of @rpd not loaded (SWVM_SKIP_LOADS=2: magenta, depth 0.25). */
    static void leave_unloaded(MTLRenderPassDescriptor *rpd, uint32_t replaced);
    /*
     * After its ops are recorded: what it used given back once the GPU is done, the storage buffers it wrote brought
     * back (as reads, or waited for with transform feedback).
     */
    void finish_draw(DrawInput &in, DrawPlan &dp);
    /*
     * draw_tessellated_software's: a tessellation past one capture drawn again in parts (dp.tess_retry_instances or
     * dp.tess_retry_patches) of as many instances, or else patches, as fit; its largest patch made @region_points
     * points and @region_prims primitives.
     */
    void tess_parts(const DrawInput &in, DrawPlan &dp, uint32_t patch_count, size_t region_points, size_t region_prims,
                    uint64_t gs_prim_regions, bool tes_captured);

    /* What a dispatch staged (stage_compute) for its write-backs (finish_dispatch). */
    struct ComputeStaging {
        std::vector<UmaSlice> ubo_slices;
        std::vector<id<MTLBuffer>> ssbo_bufs;
        std::vector<bool> ssbo_kept; /* bound from a kept buffer: not given back to the pool */
        bool need_wait = false, ssbo_written = false;
        std::vector<id<MTLResource>> image_bufs;
        std::vector<id<MTLTexture>> image_temps;
        std::vector<AtomicCopy> atomic_copies;
    };
    /*
     * dispatch's parts. stage_compute: its uniform and storage buffers, textures and images bound (@binds), staged
     * into @st. encode_dispatch: the dispatch recorded (in parts if its shared memory is past Metal's).
     * finish_dispatch: what it used given back once the GPU is done, the storage buffers it wrote brought back.
     */
    void stage_compute(ComputeInput &in, std::vector<Bind> &binds, ComputeStaging &st);
    void encode_dispatch(const ComputeInput &in, id<MTLComputePipelineState> pso, std::vector<Bind> binds,
                         const std::vector<AtomicCopy> &atomic_copies);
    void finish_dispatch(ComputeInput &in, ComputeStaging &st);
};

} // namespace tegra_gpu::metal::impl
