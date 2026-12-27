/*
 * Tegra X1 GM20B GPU core: interface to the host renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "blocks.h"
#include "draw.h"
#include "engine.h"
#include "shader.h"
#include "surface.h"
#include "texture.h"

namespace tegra_gpu {

constexpr uint32_t kNumRenderTargets = 8;
constexpr uint32_t kNumVertexStreams = 32;
constexpr uint32_t kUniformBufferSize = 0x10000;

/* A render target the renderer keeps, see RenderTargetCache. */
struct RenderTargetData {
    uint64_t id = 0; /* 0: no target */
    uint32_t width = 0, height = 0;
    /* Bound, but the draw writes nothing of it, and others are drawn over its memory: not brought in (id 0). Its size
     * counts: draws stay within every target's. */
    bool left_out = false;
};

/* A depth/stencil target, keyed by (address, pdb). */
/*
 * How a depth buffer's pixels lie in memory, apart from its height: its tile mode and row length in bytes
 * (0: unknown). Resized with the same layout, the pixels both sizes hold keep their place (and contents).
 */
inline uint64_t depth_row_layout(uint32_t tile_mode, uint32_t row_bytes)
{
    return row_bytes ? uint64_t(row_bytes) << 32 | tile_mode : 0;
}

struct DepthTargetData {
    uint64_t key = 0; /* 0: disabled */
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t format = 0;
    uint64_t layout = 0; /* depth_row_layout */
};

struct DepthClear {
    uint64_t key = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t format = 0;
    uint64_t layout = 0; /* depth_row_layout */
    bool clear_depth = false;
    bool clear_stencil = false;
    float depth = 1.0f;
    uint8_t stencil = 0;
    uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

/*
 * A piece of what read_targets_async @ticket brings for its read @index: @size bytes from @from, to @to. Once that read
 * has landed they are in memory at @address (of the address space they were gathered from).
 */
struct ReadPiece {
    uint64_t ticket;
    size_t index;
    uint64_t from, to, size, address;
};

struct VertexStreamData {
    bool enabled = false;
    uint32_t stride = 0;
    uint32_t divisor = 0; /* 0: per vertex */
    ReadBytes data;
    /* Its size; with @region (no @data), drawn from that buffer region from @region_offset (ShaderResources). */
    uint64_t size = 0, region = 0;
    uint32_t region_offset = 0;
    /*
     * Of those @size bytes, how many the draw's fetches reach (0: all): @size is rounded up so that draws share a
     * binding, and the renderer counts only these bytes as read while the GPU has yet to draw (a ring's next
     * vertices, written right after, are not).
     */
    uint64_t used = 0;
    /*
     * Or (@read_ticket not 0, no @data) drawn from what read @read_index of read_targets_async @read_ticket
     * brings, from @read_offset: a pending write's (RenderTargetCache::read_over).
     */
    uint64_t read_ticket = 0, read_offset = 0;
    size_t read_index = 0;
    /* Or (with @data, memory as it is) these of pending writes put over @data on the renderer first. */
    std::vector<ReadPiece> pieces;
    /*
     * If the draw fetches past the limit (then always from @data): the bytes its fetches reach, the rest past
     * @size read as zero, and the ranges of @data ([from, to)) of attributes the limit cuts, which read as zero too.
     * As the console: an attribute with any byte past the limit reads zero, the rest of its vertex regardless.
     */
    uint64_t fetch = 0;
    std::vector<std::pair<uint32_t, uint32_t>> zero;
};

/* A texture and its sampler, bound to one texture unit. */
struct TextureData {
    uint32_t unit = 0;
    /* Identifies header and address space; 0 if nothing can be bound. */
    uint64_t key = 0;
    /* The write_seq of its memory: a cached copy older than this is stale. */
    uint64_t seq = 0;
    /*
     * Nonzero: render target @target (a RenderTargetCache id) is this texture,
     * newer than memory, and is sampled instead; @data is then empty.
     */
    uint64_t target = 0;
    Tic tic{};
    uint32_t tsc[8] = {};
    TextureFormat format{};
    bool array = false;
    bool cube = false; /* layers are cube faces, six per cube (array: several cubes) */
    bool compare = false; /* the shader compares against it (a depth texture) */
    /* What the shader has it declared of: what is bound in its place, if it cannot be, is of it too (StandIns). */
    Shader::TextureComponent component = Shader::TextureComponent::Float;
    /*
     * Its sampler's border is added by the shader (custom_border): sampled with a transparent black one, its
     * coverage texture at MSL::kCoverageTextureBase + @coverage. -1 if not.
     */
    int coverage = -1;
    bool stencil = false; /* a depth target's stencil is sampled, not its depth (in every component) */
    uint32_t base_level = 0; /* the level sampled as level 0 (of @data's levels; TIC base level) */
    bool past_sampler = false; /* read not only through its sampler, whose level clamps then say nothing */
    bool volume = false;  /* a 3D texture: @layers are its depth slices (in @data, linear) */
    /*
     * A buffer texture (texture_buffer): @texels of @format, their bytes one of these: of buffer region @region from
     * @region_offset (as a vertex stream's); of read @from_index of @from_ticket from @from_offset, claimed (as a
     * storage buffer's); @data's (with @pieces), taken each draw. The first two only at offsets of kTexelAlign.
     */
    static constexpr uint32_t kTexelAlign = 16; /* (Metal's for buffer textures on Apple GPUs, any format) */
    bool buffer = false;
    uint32_t texels = 0;
    uint32_t region_offset = 0;
    uint64_t region = 0, from_ticket = 0, from_offset = 0;
    size_t from_index = 0;
    /*
     * Nonzero: the renderer's depth target @depth_target (DepthTargetData.key)
     * is this texture, and is sampled instead; @data is then empty. The
     * texture may be smaller than the target (dynamic resolution: the image in
     * a target as large as the largest): its top left corner.
     */
    uint64_t depth_target = 0;
    std::vector<uint64_t> depth_layers; /* an array's: each layer's depth target */
    uint32_t layers = 1;
    /*
     * Nonempty: each level's layers (level after level from the base level on, part_layers each) are render targets
     * newer than memory (RenderTargetCache ids), copied into the texture by the renderer; @data is then empty.
     */
    std::vector<uint64_t> parts;
    /* The layers of @parts' level @level (0: the base level; a 3D texture's slices are fewer each level). */
    uint32_t part_layers(uint32_t level) const
    {
        return volume ? std::max(layers >> (base_level + level), 1u) : layers;
    }
    /* The base level's size. */
    uint32_t part_width() const { return std::max(tic.width() >> base_level, 1u); }
    uint32_t part_height() const { return std::max(tic.height() >> base_level, 1u); }
    /* A hash of the memory @data was read from (nonzero), kept with the renderer's copy. */
    uint64_t hash = 0;
    /*
     * Level 0 of each layer: unless @linear, the bytes of @layout in memory,
     * @layer_bytes per layer; else texels in tightly packed rows (expanded
     * formats; a 3D texture's, ASTC decoded to RGBA8 beforehand). Empty if the renderer has @key as of @seq.
     */
    ReadBytes data;
    /*
     * Of @data (not @linear), what pending writes bring over memory (RenderTargetCache::over_reads), @to in
     * @data: put there on the renderer before it is used.
     */
    std::vector<ReadPiece> pieces;
    bool linear = false;
    uint32_t linear_bpp = 4; /* bytes of a texel of @linear data (expanded formats: TextureFormat::expand) */
    Surface layout;
    size_t layer_bytes = 0;
    /*
     * Levels past 0 (mipmaps), as level 0, after it in @data: each level's layout, where its layers start in
     * @data, and its bytes per layer.
     */
    struct Level {
        Surface layout;
        size_t offset = 0;
        size_t layer_bytes = 0;
    };
    std::vector<Level> mips;
};

/* A global memory buffer the shaders access as a storage buffer. */
struct StorageBufferData {
    uint64_t address = 0;
    bool written = false;
    bool read = true; /* loaded from or atomics on (not only stored to) */
    /* Written only with stores of @store_value (32 bits): such stores of the same value commute. */
    bool store_constant = false;
    uint32_t store_value = 0;
    ReadBytes data; /* written back if @written */
    /*
     * Written, of unknown size: only the words the shaders changed are written back (from @data, always there), as other
     * things lie in it (a target of the same draw).
     */
    bool partial = false;
    /*
     * Not written: its memory's key (nonzero if the renderer may keep it) and write_seq;
     * with @data empty, the renderer's copy is bound, of @size bytes.
     */
    uint64_t key = 0, seq = 0, size = 0;
    /*
     * Of a dispatch's or draw's, written: set (non-zero) by a renderer that brings what it wrote later, as
     * read @index of read_targets_async ticket @ticket would (RenderTargetCache::defer_writes); @data is then what it
     * read.
     */
    uint64_t ticket = 0;
    size_t index = 0;
    /*
     * Or (@from_ticket not 0, no @data) all of it pending from read @from_index of read_targets_async
     * @from_ticket (a dispatch's or draw's storage buffer, RenderTargetCache::read_over), @size bytes from
     * @from_offset: bound from that read's buffer (Renderer::claim_read), without waiting for it to land.
     */
    uint64_t from_ticket = 0, from_offset = 0;
    /*
     * With @data (memory as it is, pending writes there not landed): their bytes, put over it on the renderer
     * before it is bound (RenderTargetCache::over_reads), so as not to wait for them.
     */
    std::vector<ReadPiece> pieces;
    size_t from_index = 0;
    /*
     * In the memory of storage buffer @alias of the draw or dispatch before it (as the console's, one memory
     * whatever binds it): bound from that one's buffer, which has this one's flags too (not written back itself).
     */
    int alias = -1;
    /* Where its own memory starts: @address, but of one with aliases that is where the first of them all does. */
    uint64_t start = 0;
    uint32_t into = 0; /* and how far into that the address is that the program has for it */
    /* Where in the buffer bound for it that is (@all: those of its draw or dispatch). */
    uint64_t bound_offset(const std::vector<StorageBufferData> &all) const
    {
        const StorageBufferData &in = alias >= 0 ? all[alias] : *this;
        return in.from_offset + (start - in.address);
    }
    /* Its bytes: @data's, or @size of a read's. */
    uint64_t bytes() const { return from_ticket || (written && key && data.empty()) ? size : data.size(); }
};

/*
 * An image a shader loads from, stores to or does atomics on (SULD, SUST, SUATOM, SURED), at texture slot
 * @unit: a render target, or an image buffer's texels in memory; accessed as render target format @format (of the
 * same texel size). When neither (@target 0, not @buffer), a stand-in of the shader's kind is bound, its writes
 * dropped.
 */
struct ImageData {
    enum Kind : uint8_t { k2D, k2DArray, k3D, kBuffer };
    enum Component : uint8_t { kFloat, kInt, kUint };
    uint32_t unit = 0;
    Kind kind = k2D;           /* as the shader declares it (1D as 2D) */
    Component component = kUint;
    bool written = false;
    bool read = false;
    bool atomic = false;       /* atomics on it: R32 integers, of the texels' words (its R32 view) */
    uint32_t format = 0;
    /* RenderTargetCache ids, marked changed after if @written: a 2D one's; or an array's layers', a 3D one's slices'. */
    uint64_t target = 0;
    std::vector<uint64_t> parts;
    /* What stands for it where only whether two are the same matters. */
    uint64_t any_target() const { return target || parts.empty() ? target : parts[0]; }
    /*
     * An image buffer: @size bytes at @address. They are storage buffer @storage of the draw or dispatch, one after its
     * programs' own (ResourceGatherer::gather_image_buffers): bound, kept and written back as those are. If not all are
     * mapped, or @address is no multiple of 16, they are none (@storage -1): @data, from memory, is written back if
     * @written.
     */
    bool buffer = false;
    int storage = -1;
    uint64_t address = 0, size = 0;
    ReadBytes data;
    /*
     * Nonempty: no targets, as the draw or dispatch has others of the same memory (ResourceGatherer::gather_again), but
     * its layers' (slices') surfaces: its texels in @data, layer after layer, and of a written one, as they were in
     * @before (those that changed are written back).
     */
    std::vector<Surface> layers;
    ReadBytes before;
};

/* What a program reads besides fixed function state, gathered by the caller (ResourceGatherer). */
struct ShaderResources {
    /* The draw's or dispatch's number (Core's, from 1): claims (claim_read) are of one. 0: none given. */
    uint64_t serial = 0;
    /*
     * Renderer::kept_marker as of before it was gathered (Core's, as each draw or dispatch is handed over):
     * what the renderer's kept buffers told the engine's thread by then.
     */
    uint64_t kept_marker = 0;
    /*
     * Constant buffers, as Ryujinx's buffer cache gives uniform buffers: the renderer keeps a buffer for each
     * region of memory the engine names (by a number of its own, never used again), and each binding, in binding
     * order, is a range of one (@region 0: none bound, zeros): @size bytes from @offset, read by the shader as
     * @padded (what it reads; past @size, zeros). Before the draw: the regions dropped, then the bytes the engine
     * read since put into theirs (UniformUpdate: @size bytes of uniform_bytes from @at, at @offset of @region; a
     * region not yet made made then, @bytes long, zeros, with a copy of its bytes of its own if @shadow). Vertex and
     * index buffers and buffer textures are ranges of regions too (VertexStreamData::region, DrawInput::index_region,
     * TextureData::region), updated alike.
     */
    struct UniformRange {
        uint64_t region = 0;
        uint32_t offset = 0, size = 0, padded = 0;
    };
    /* A range's @region for bytes of the engine's own (not memory's): @size of uniform_bytes from @offset. */
    static constexpr uint64_t kUniformInline = ~0ull;
    std::vector<UniformRange> uniform_ranges;
    struct UniformUpdate {
        uint64_t region = 0;
        uint32_t offset = 0, size = 0, at = 0, bytes = 0;
        bool shadow = false;
    };
    std::vector<UniformUpdate> uniform_updates;
    ReadBytes uniform_bytes;
    std::vector<uint64_t> uniform_drops;
    std::vector<TextureData> textures;
    /* In binding order. */
    std::vector<StorageBufferData> storage_buffers;
    std::vector<ImageData> images; /* */
};

/*
 * A transform feedback (stream out) buffer a draw writes: each vertex of each primitive the last program
 * before rasterization makes, @stride bytes apart, the attribute words @attributes name (IR::Attribute numbering, as
 * the layout registers; 0xff: none, the bytes kept).
 */
struct StreamOutData {
    bool enabled = false;
    uint32_t stream = 0; /* the vertex stream it takes (a geometry program's, past 0) */
    uint32_t stride = 0;
    std::vector<uint8_t> attributes;
    /* Its bytes from where the draw writes on (to its end, or as many as it can write); on return, @written of them. */
    std::vector<uint8_t> data;
    size_t written = 0;
    /*
     * Where that is, and the room from there to its end. Of a draw that is @stream_out_placed: the bytes it writes, in
     * storage buffer @storage of it.
     */
    uint64_t address = 0, size = 0;
    int storage = -1;
};

/* Everything a draw reads from guest memory, gathered by the caller. */
struct DrawInput : ShaderResources {
    const GraphicsPipeline *pipeline = nullptr;
    /* The engine's, as of the draw (they stay put during it): not a copy, which cost much per draw. */
    const EngineRegs *regs = nullptr;
    /*
     * Of the registers the renderer reads (Renderer::host_registers), the groups changed since the render thread
     * was last sent them (the engine's Engine::dirty_of, cleared as they are sent), and each group's registers: Core's
     * render thread is sent those only, as Ryujinx's threaded renderer is sent the state that changed.
     */
    uint64_t *host_dirty = nullptr;
    const RegisterGroups *host_groups = nullptr;
    DrawCall call;
    /*
     * The layer of the targets drawn to; with @layer_cull, only the primitives the program put on it (the
     * engine draws each layer by itself).
     */
    uint32_t layer = 0;
    bool layer_cull = false;
    /*
     * Handed over again after this, for its next layer (@layer_cull): what it wrote and what it reads of pending
     * writes (claim_read) is the next layer's too.
     */
    bool more_layers = false;
    /* Indices from the first one drawn, in call.index_format. */
    ReadBytes indices;
    /*
     * With @indices empty: drawn from buffer region @index_region (ShaderResources), @index_size bytes from
     * @index_offset; @index_seq the newest write_seq of their memory (0 if not told).
     */
    uint64_t index_region = 0, index_seq = 0;
    uint32_t index_offset = 0, index_size = 0;
    std::array<VertexStreamData, kNumVertexStreams> streams;
    uint32_t streams_touched = 0; /* bit j: streams[j] set (reset_input resets those only) */
    std::array<RenderTargetData, kNumRenderTargets> targets;
    /* Every colour target drawn to has been shown (RenderTargetCache::was_presented); none: false. */
    bool into_presented = false;
    /*
     * Or every target, colour and depth, drawn anew each frame, none of it kept (RenderTargetCache::redrawn): what
     * SWVM_SKIP_UNCOMPILED may leave out.
     */
    bool into_redrawn = false;
    /*
     * The targets surely painted over, all @replaced_width x @replaced_height of them (ThreedEngine::find_replaced):
     * bit i colour target i, bit kNumRenderTargets the depth buffer's depth. A render pass it begins need not load them.
     */
    uint32_t replaced = 0, replaced_width = 0, replaced_height = 0;
    DepthTargetData depth_target;
    /*
     * Transform feedback, if enabled: the buffers; on return, the primitives written to them (whole ones, in
     * order, while every buffer enabled has room for the next).
     */
    bool stream_out = false;
    /*
     * What it streams out is known before it is drawn (ThreedEngine::place_stream_out): on the renderer it goes from
     * the capture to storage buffers of the draw (StreamOutData::storage), written back as those are. Nothing is
     * returned.
     */
    bool stream_out_placed = false;
    std::array<StreamOutData, 4> stream_out_buffers;
    /* Of each vertex stream: the primitives written, and those it would have written had the buffers room. */
    std::array<uint64_t, 4> stream_out_primitives{};
    std::array<uint64_t, 4> stream_out_needed{};
    /*
     * Conservative rasterization's dilation (GraphicsPipeline::conservative): steps of a quarter pixel, PGRAPH
     * 0x418800 bits 24:23 as firmware call 4 (deko3d's WriteHardwareReg) last set them.
     */
    uint32_t conservative_dilation = 0;
    /* Drawn only if predicate @predicate (Renderer::make_predicate) holds; 0: drawn. */
    uint64_t predicate = 0;
    /* Core::texture_barriers as of the draw. */
    uint64_t texture_barriers = 0;
    /*
     * Of a draw Core's render thread runs: the ticket its storage buffers written come back with (Core's: the
     * renderer's write-back takes it; if not drawn, one of them as they were), and their ranges in the order of their
     * indices; the 3D engine defers their writes so.
     */
    uint64_t written_ticket = 0;
    std::vector<std::pair<uint64_t, uint64_t>> written_ranges;
    /*
     * Its vertex streams (streams, streams_touched) and constant buffer ranges (uniform_ranges), as sets numbered
     * by the engine: none and @streams_same / @uniforms_same if the set its engine last handed over
     * (Core::sets_sent), as Ryujinx's vertex and uniform buffer bindings stay while unchanged. 0: never the same (of
     * bytes the draw itself sends: staged or pending streams, inline constants).
     */
    bool streams_same = false, uniforms_same = false;
    uint64_t streams_id = 0, uniforms_id = 0;
};

/* DrawInput's vertex streams swapped (those either touched), or copied into @to. */
void swap_streams(DrawInput &a, DrawInput &b);
void copy_streams(DrawInput &to, const DrawInput &from);

/*
 * Whether @in is one plain draw of its vertices: no program between theirs and the fragments', nothing captured or
 * rebuilt from the indices (but a count of the primitives: Core::primitives_counted), no predicate.
 */
bool drawn_plainly(const DrawInput &in);

/*
 * The vectors of @from emptied, their room given to @to (@to's to @from): a draw's input made in the room of
 * the last one, not allocated anew each draw (vectors of large elements, grown each draw, cost much).
 */
void take_room(DrawInput &to, DrawInput &from);
/* @in as a new one, the room of its vectors kept (take_room). */
void renew_input(DrawInput &in);
/* The same, in place (no new one made: 5 KB), byte buffers up to 1 MB kept too. */
void reset_input(DrawInput &in);

/* A compute dispatch: its program, how many workgroups in each dimension, and what it reads. */
struct ComputeInput : ShaderResources {
    const ComputePipeline *pipeline = nullptr;
    std::array<uint32_t, 3> grid{};
    /* Of a dispatch Core's render thread runs: as DrawInput's. */
    uint64_t written_ticket = 0;
    std::vector<std::pair<uint64_t, uint64_t>> written_ranges;
};
/* As reset_input, for a dispatch's: what it allocated kept for the next. */
void reset_input(ComputeInput &in);

/* Clear values for a render target, as the 3D engine holds them. */
struct TargetClear {
    uint32_t x0, y0, x1, y1; /* rows count from the start of memory */
    uint32_t color_mask; /* R, G, B, A in bits 0-3 */
    float color[4];
    uint32_t raw[4]; /* for integer formats */
};

/*
 * A copy between targets as the 2D engine's blits make them, scaled, filtered or into another format: each pixel of
 * [@x0, @x1) x [@y0, @y1) of the destination from where it samples the source, (@u0, @v0) for the first and (@du, @dv)
 * on from pixel to pixel, in the source's pixels (32 bits of them a fraction). Positions outside the source take its
 * edge's pixel. (The renderer's shader takes it as it is: Blit in fixed_pipelines.mm.)
 */
struct TargetBlit {
    uint32_t width, height; /* the source's (its target may be larger) */
    uint32_t x0, y0, x1, y1;
    int64_t u0, v0, du, dv;
    bool filter; /* between the four around it */
};

/*
 * The 3D class's report counters the renderer counts: primitives the last program before rasterization put
 * out (VTG_PRIMITIVES_OUT), those of draws that are rasterized (the clipper's), the tessellator's points evaluated
 * (TS_INVOCATIONS) and primitives (TS_PRIMITIVES_GENERATED), the geometry programs' primitives (GS_PRIMITIVES_
 * GENERATED), the fragment program's invocations (PS_INVOCATIONS), the screen's 8x8 tiles draws and clears touch with
 * SET_ZCULL_STATS on (ZCULL_STATS0).
 */
enum class Counter {
    kPrimitivesOut, kClipperPrimitives, kTessInvocations, kTessPrimitives, kGeometryPrimitives, kFragmentInvocations,
    kZcullTiles
};
constexpr size_t kNumCounters = 7;

class Renderer {
public:
    virtual ~Renderer() = default;
    /* Returns false if nothing was drawn, so the targets did not change. */
    virtual bool draw(DrawInput &input) = 0;
    /*
     * Runs a compute dispatch after the draws before it; its storage buffers written are in their data
     * when it returns. False if it was not run.
     */
    virtual bool dispatch(ComputeInput &input) { return false; }
    /*
     * The pipeline states made since the last call, for the disk cache (prepare() takes them); false: none. Each
     * starts with the GraphicsPipeline::id it is made of (a uint64_t).
     */
    virtual bool take_states(std::vector<std::vector<uint8_t>> &states) { return false; }
    /*
     * Makes the programs of @pipelines, and the pipeline @states (from take_states()) of those it knows,
     * before draws need them. @used[i]: whether @states[i] was (false: of no pipeline it knows, or another format).
     */
    virtual void prepare(const std::vector<const GraphicsPipeline *> &pipelines,
                         const std::vector<std::vector<uint8_t>> &states, std::vector<bool> &used) {}
    /* Makes the pipeline states of the compute programs @pipelines, before dispatches need them. */
    virtual void prepare_compute(const std::vector<const ComputePipeline *> &pipelines) {}
    /*
     * A dispatch of @pipeline will come: its pipeline state is made meanwhile, along with others'. From any thread,
     * unlike the rest.
     */
    virtual void expect_compute(const ComputePipeline &pipeline) {}

    /* Whether it can render to the render target @format. */
    virtual bool supports_target(uint32_t format) const = 0;
    /*
     * The texel format of its colour targets of @format (copy_target copies between targets of the same one),
     * any nonzero number for each; 0 if none (depth formats among them).
     */
    virtual uint32_t target_pixel_format(uint32_t format) const { return 0; }
    /*
     * Create or resize target @id for @surface, and fill it from @raw, the
     * bytes of @surface in memory, unless nullptr.
     */
    virtual void upload_target(uint64_t id, uint32_t format, const Surface &surface,
                               const std::vector<uint8_t> *raw) = 0;
    /*
     * Store target @id into @raw, the bytes of @surface in memory; those
     * that are not part of a pixel keep their value.
     */
    virtual bool read_target(uint64_t id, const Surface &surface, std::vector<uint8_t> &raw) = 0;
    /* read_target for each of @n targets, waiting for the GPU once; false for each that failed in @ok. */
    virtual void read_targets(size_t n, const uint64_t *ids, const Surface *surfaces, std::vector<uint8_t> *const *raws,
                              bool *ok)
    {
        for (size_t i = 0; i < n; i++) {
            ok[i] = read_target(ids[i], surfaces[i], *raws[i]);
        }
    }
    using ReadPiece = tegra_gpu::ReadPiece;
    /*
     * read_targets without waiting for the GPU: @raws (which must live until then) get the contents
     * with finish_reads(the result); reads_done tells whether that would wait. Unless overridden, done at once.
     * With @pieces (if reads_over_reads), those of earlier reads go over read i's @raws first, on the renderer.
     * With @fill, what a read of a surface whose pixels leave bytes uncovered starts from is what
     * fill(i, its buffer) puts there (its raws' size of bytes; false: it fails), not its raws.
     */
    using ReadFill = std::function<bool(size_t index, uint8_t *dst)>;
    /*
     * Of read_targets_async: read i written straight to memory, only the bytes its pixels cover; its raws,
     * pieces and fill are not used, nor finish_reads_to's use. Its bytes [@offset, @offset + @size) are at @at, in
     * one span of set_gpu_ram's memory; the pieces are in order, and together all of them.
     */
    struct ReadInPlace {
        struct Piece {
            size_t offset;
            void *at;
            size_t size;
        };
        std::vector<Piece> pieces; /* none: not in place */
    };
    /*
     * @ticket, not 0: the read's ticket, given (reads_as_ticket): it has one even when it reads none of
     * them (finish_reads_to then uses none).
     */
    virtual uint64_t read_targets_async(size_t n, const uint64_t *ids, const Surface *surfaces,
                                        std::vector<uint8_t> *const *raws, bool *ok,
                                        const std::vector<ReadPiece> *pieces = nullptr,
                                        const ReadFill *fill = nullptr, const ReadInPlace *in_place = nullptr,
                                        uint64_t ticket = 0)
    {
        (void)ticket;
        std::vector<uint64_t> filled(ids, ids + n);
        for (size_t i = 0; i < n && fill; i++) {
            if (!surfaces[i].covers_all_bytes() && !(*fill)(i, raws[i]->data())) {
                filled[i] = 0;
            }
        }
        read_targets(n, filled.data(), surfaces, raws, ok);
        return 0;
    }
    /*
     * Whether reads may be written in place into [@base, @base + @size) (ReadInPlace): 0 if not, else the span
     * (from @base on) one must be in.
     */
    virtual uint64_t set_gpu_ram(void *base, uint64_t size) { return 0; }
    /* Whether read_targets_async takes pieces, and upload_target_over_reads works. */
    virtual bool reads_over_reads() const { return false; }
    /* Whether read_targets_async takes a ticket given. */
    virtual bool reads_as_ticket() const { return false; }
    /*
     * Whether read @index of read_targets_async @ticket brings memory's bytes as they are (a dispatch's
     * storage buffer), which draws can take as a vertex stream (VertexStreamData::read_ticket) before it lands.
     */
    virtual bool draws_from_read(uint64_t ticket, size_t index) { return false; }
    /*
     * Whether a storage buffer can be bound from what read @index of read_targets_async @ticket brings, @size
     * bytes from @offset (with @whole, all of it: one written, whose write-back then brings the read's too); if so it
     * stays the renderer's for draw or dispatch @serial (ShaderResources::serial), even if the read lands before
     * (StorageBufferData::from_ticket).
     */
    virtual bool claim_read(uint64_t ticket, size_t index, uint64_t offset, uint64_t size, bool whole,
                            uint64_t serial)
    {
        return false;
    }
    virtual bool reads_done(uint64_t ticket) { return true; }
    /*
     * A count that grows whenever reads_done could turn true but for a call of the engine's thread or a job
     * run (batches sent or done): while it stays, a read not done stays so. 0 if not known (ask each time).
     */
    virtual uint64_t reads_progress() const { return 0; }
    /*
     * What finish_reads @ticket would wait for, started (committed): a token for wait_done, or 0 if it would
     * not wait.
     */
    virtual uint64_t reads_started(uint64_t ticket) { return 0; }
    /* reads_started for finish_samples @ticket. */
    virtual uint64_t samples_started(uint64_t ticket) { return 0; }
    /*
     * Waits for reads_started's @token, for @ns at most (0: as long as it takes); whether it is done. Unlike the
     * rest, from any thread, while others call the renderer.
     */
    virtual bool wait_done(uint64_t token, uint64_t ns) { return true; }
    virtual void finish_reads(uint64_t ticket) {}
    /*
     * finish_reads, handing @use what read @index brings (its raws' size of bytes) instead of copying it
     * into its raws; false if done as finish_reads (the raws have it).
     */
    virtual bool finish_reads_to(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use)
    {
        finish_reads(ticket);
        return false;
    }
    /*
     * finish_reads_to's use of read @ticket's bytes from another thread than the renderer's, if it is done
     * (reads_done) and nothing queued for the renderer uses it; then release_reads (on the renderer's) gives its
     * buffers back. False if not taken.
     */
    virtual bool take_reads(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use)
    {
        return false;
    }
    virtual void release_reads(uint64_t ticket) {}
    /*
     * A storage buffer's write-back, landed: buffer @index of read @ticket now holds what memory does at
     * [address, address + size), as of write_seq @seq, so it is kept as the copy of key @key (kept_buffer), as
     * Ryujinx's buffer cache keeps what the GPU wrote; the next draw writing it again writes that copy in place.
     */
    struct ReadAdopt {
        size_t index;
        uint64_t key, seq, size;
    };
    virtual void release_reads(uint64_t ticket, const std::vector<ReadAdopt> &adopts)
    {
        (void)adopts;
        release_reads(ticket);
    }
    /*
     * upload_target from what read @index of read_targets_async @ticket brings, @size bytes from @offset:
     * on the renderer, without waiting for it. False if it cannot (then nothing changed).
     */
    virtual bool upload_target_from_read(uint64_t id, uint32_t format, const Surface &surface, uint64_t ticket,
                                         size_t index, uint64_t offset, uint64_t size)
    {
        return false;
    }
    /*
     * upload_target from @raw (the surface's bytes in memory, @size of them) with @pieces put over it on the
     * renderer, without waiting for those reads; @raw empty if the pieces have all @size bytes. False if it cannot
     * (then nothing changed).
     */
    virtual bool upload_target_over_reads(uint64_t id, uint32_t format, const Surface &surface,
                                          const std::vector<uint8_t> &raw, uint64_t size,
                                          const std::vector<ReadPiece> &pieces)
    {
        return false;
    }
    /*
     * The 3D texture @t (no data), cached as of its seq, from @raw (its levels' bytes in memory, @levels'
     * layout) with @pieces put over it and detiled on the renderer, without waiting for those reads. False if it
     * cannot (then nothing changed).
     */
    virtual bool upload_volume_over_reads(const TextureData &t, const ReadBytes &raw,
                                          const std::vector<ReadPiece> &pieces,
                                          const std::vector<TextureVolumeLevel> &levels)
    {
        return false;
    }
    virtual void clear_target(uint64_t id, const TargetClear &clear) = 0;
    /*
     * [@x, @x + @w) x [@y, @y + @h) of target @id to @fn (tegra_gpu_core_set_presenter) once drawn, as
     * display layer @layer's frame; false if it cannot be shown so.
     */
    virtual bool present_target(uint64_t id, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t transform,
                                uint32_t layer, void (*fn)(void *, void *, uint32_t, uint32_t), void *ctx)
    {
        return false;
    }
    virtual bool clear_depth_target(const DepthClear &clear) { return false; }
    /*
     * Of zeta format @format alone (no state: asked while queued jobs run): -1 if clear_depth_target cannot
     * clear a target of it, else whether one has depth (has_depth_target, once made by it or upload_target).
     */
    virtual int depth_format(uint32_t format) const { return -1; }
    /* Occlusion queries: restart the count of samples that passed the depth and stencil tests in
     * draws with the count enabled; the count so far (false: not counted). */
    virtual void reset_samples() {}
    virtual bool samples_passed(uint64_t &count) { return false; }
    /*
     * samples_passed without waiting for the GPU: 0 if not supported, else the count is finish_samples(the
     * result), which samples_done tells whether would wait. Finished in the order they were made.
     */
    virtual uint64_t samples_passed_async() { return 0; }
    /*
     * samples_passed_async with the ticket @ticket the caller chose (none of the renderer's own), when
     * async_samples_as() says it does: the caller then has it without waiting for what is queued before it.
     */
    virtual bool async_samples_as() const { return false; }
    virtual void samples_passed_async_as(uint64_t ticket) { (void)ticket; }
    virtual bool samples_done(uint64_t ticket) { return true; }
    virtual uint64_t finish_samples(uint64_t ticket) { return 0; }
    /*
     * The counters the renderer counts (Counter): restart one; its count so far (false: not counted).
     */
    /*
     * Conditional rendering the GPU decides, so the CPU need not wait for the counts: a predicate for draws
     * (DrawInput::predicate) of condition @condition (2: x != 0, 3: x == y, 4: x != y) of operands x and y, each the
     * count of samples-passed report @tickets[k] (samples_passed_async) as a long report stores it (with payload
     * @payloads[k], if any) if @tickets[k], else @values[k]. 0 if not supported.
     */
    virtual uint64_t make_predicate(uint32_t condition, const uint64_t tickets[2],
                                    const std::optional<uint32_t> payloads[2], const uint64_t values[2])
    {
        return 0;
    }
    /*
     * make_predicate as predicate @id the caller chose (none of the renderer's own), when predicates_as() says
     * it does; false if not made (then it holds, as one unknown).
     */
    virtual bool predicates_as() { return false; }
    virtual bool make_predicate_as(uint64_t id, uint32_t condition, const uint64_t tickets[2],
                                   const std::optional<uint32_t> payloads[2], const uint64_t values[2])
    {
        return false;
    }
    /* Whether predicate @id holds, waited for. */
    virtual bool predicate_value(uint64_t id) { return true; }
    virtual void reset_counter(Counter c) {}
    /* @n more of counter @c (one the engine counts itself: a clear's ZCULL_STATS0 tiles), if it is counted. */
    virtual void count_counter(Counter c, uint64_t n) {}
    virtual bool counter(Counter c, uint64_t &count) { return false; }
    virtual void drop_target(uint64_t id) = 0;
    /*
     * Whether target @id can be sampled as a texture of @format. Kept apart from what its draws touch, as
     * has_texture: asked while one is drawn.
     */
    virtual bool can_sample_target(uint64_t id, const TextureFormat &format) const { return false; }
    /*
     * What can_sample_target answers of a target once upload_target (or another call making targets) made it
     * of @target_format: 1 or 0; -1 if that is not known before.
     */
    virtual int can_sample_made_target(uint32_t target_format, const TextureFormat &format) const { return -1; }
    /*
     * Whether a target of @target_format may have to be made anew to be sampled as a texture of @format (metal:
     * TargetCache::open_targets). From any thread.
     */
    virtual bool opens_target(uint32_t target_format, const TextureFormat &format) const { return false; }
    /*
     * Copies texels [@sx, @sx + @w) x [@sy, @sy + @h) of target @src to (@dx, @dy) of target @dst, another of
     * the same format: false if it cannot (then nothing is copied).
     */
    virtual bool copy_target(uint64_t src, uint64_t dst, uint32_t sx, uint32_t sy, uint32_t dx, uint32_t dy, uint32_t w,
                             uint32_t h)
    {
        return false;
    }

    /* Whether it can blit from colour targets of format @from to those of @to (@filter: TargetBlit's). From any thread. */
    virtual bool can_blit_target(uint32_t from, uint32_t to, bool filter) const { return false; }
    /* @blit from target @src to @dst, another: false if it cannot (then nothing is written). */
    virtual bool blit_target(uint64_t src, uint64_t dst, const TargetBlit &blit) { return false; }

    /* Whether texture @key is cached as of @seq, so its data need not be read. */
    virtual bool has_texture(uint64_t key, uint64_t seq) const = 0;
    /*
     * Whether vertex streams of memory @key are worth keeping (they do not change with each draw); if so,
     * the write_seq (@seq) and @size of the copy kept from an earlier draw, both 0 if none.
     */
    virtual bool kept_buffer(uint64_t key, uint64_t &seq, uint64_t &size) const { return false; }
    /* For ShaderResources::kept_marker: how far kept_buffer's answers are (only ever more). */
    virtual uint64_t kept_marker() const { return 0; }
    /*
     * Whether texture @key is cached from memory that hashed to @hash (TextureData.hash): if so it is
     * as of @seq from now on, and its data need not be read.
     */
    virtual bool revalidate_texture(uint64_t key, uint64_t seq, uint64_t hash) { return false; }
    /* Whether depth target @key (DepthTargetData.key) is held, @width x @height. */
    /*
     * A depth target at @key for a @width x @height texture: of any size (with a dynamic resolution the
     * texture may be the image in a larger target, or a target drawn smaller than the texture's own size). Kept
     * apart from what its draws touch, as has_texture: asked while one is drawn.
     */
    virtual bool has_depth_target(uint64_t key, uint32_t width, uint32_t height) const { return false; }
    /*
     * What has_depth_target of its depth target answers once draw @in (drawn) made it: 1 or 0; -1 if that
     * depends on what there is now. Of no state (Core asks it for draws queued).
     */
    virtual int draw_depth_target(const DrawInput &in) const { return -1; }
    /*
     * The 3D engine registers draw() reads (from DrawInput::regs), as runs [first, last], in @out: on the
     * render thread, those are as of the draw (DrawInput::host_dirty), the others not. All by default.
     */
    virtual void host_registers(std::vector<std::pair<uint32_t, uint32_t>> &out) const
    {
        out.push_back({ 0, kFirstMacroMethod - 1 });
    }
    /* Submit any batched host GPU work. */
    virtual void flush() {}
    /*
     * The same at the end of a submission, not waiting for the GPU: what reads its results back (targets,
     * reports, presents) waits for them itself.
     */
    virtual void flush_async() { flush(); }
    /*
     * For flush_async_to: the textures and kept buffers the renderer said it has since the last call (it keeps
     * them, has_texture, kept_buffer) as one, the number returned; those after it are the next's.
     */
    virtual uint64_t end_pins() { return 0; }
    /* flush_async, letting go only of those up to @pins (end_pins): later ones are of draws not yet here. */
    virtual void flush_async_to(uint64_t pins) { (void)pins, flush_async(); }
};

} // namespace tegra_gpu
