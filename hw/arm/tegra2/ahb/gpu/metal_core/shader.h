/*
 * Tegra X1 GM20B GPU core: Maxwell shader translation to Metal's shading language.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "coverage.h"
#include "draw.h"
#include "engine.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/shader_info.h"

namespace tegra_gpu {

class Core;
class GpuMemory;

/* Host stages: vertex, tessellation control/evaluation, geometry, fragment. */
constexpr uint32_t kNumHostStages = 5;

/*
 * A vertex program's streams past the buffer indices it leaves (stream_table): only those of attributes it loads
 * bound (@loaded_only); those past all but two of them (one index for the attributes not fetched, one for the table),
 * and attribute 31's, fetched by the program itself (@streams, a bit a stream; their attributes it loads @attributes)
 * from their table (StreamTableEntry each, in stream order) at buffer @slot.
 */
struct StreamTable {
    bool loaded_only = false;
    uint32_t streams = 0, attributes = 0;
    uint32_t slot = 0;
};

struct GraphicsPipeline {
    /* Where its vertex program puts its vertices, if it is simple (coverage.h). */
    ScreenPosition position;
    uint64_t id = 0; /* a hash of the MSL: equal ids, equal programs */
    std::array<bool, kNumHostStages> present{};
    std::array<std::string, kNumHostStages> msl;
    std::array<Shader::Info, kNumHostStages> info;
    uint32_t gs_output_vertices = 0;
    Shader::OutputTopology gs_output_topology = Shader::OutputTopology::TriangleStrip;
    uint32_t gs_invocations = 1; /* the geometry program's per input primitive */
    bool gs_streams = false;     /* it emits to streams past 0 (MSL::UsesGeometryStreams) */
    bool tes_captures = false;   /* the renderer's tessellation's evaluation program captures (VertexCapture) */
    bool vs_captures = false;    /* the vertex program captures as well as draws (VertexCapture::kWithOutput) */
    /* The tessellation control program's output control points (a kernel thread each). */
    uint32_t tess_output_vertices = 1;
    /* Tessellated by the renderer, not Metal's tessellator (tessellation_software). */
    bool tess_software = false;
    /* The vertex program captures its outputs for the faces of triangles drawn as points (points_by_face). */
    bool points_by_face = false;
    /*
     * The vertex program captured, its primitives rebuilt by the renderer (rebuilt_primitives): triangles as their
     * bounding rectangles (fill_rectangle), lines as quads (wide_lines).
     */
    bool fill_rectangle = false;
    /* The fragment program writes a depth, its own or with the polygon offset added (RuntimeInfo::depth_bias). */
    bool writes_depth = false;
    /*
     * The targets the fragment program has an output for (a bit each): the others are left as they are (their colour
     * mask empty, MetalRenderer::fill_targets). All for the renderer's own programs.
     */
    uint32_t colour_outputs = 0xff;
    /*
     * Whether the console runs the fragment program whatever the colour targets are; if not (fragment_runs), the
     * targets its header names outputs for (also those a program that always kills never puts out), and whether it
     * shows in a draw that it is not run: it stores to memory or kills (RuntimeInfo::fragment_skippable).
     */
    uint32_t header_outputs = 0xff;
    bool fragment_always_runs = true, fragment_skippable = false;
    /* The fragment program stores to memory (or an image). */
    bool fragment_stores = false;
    /* The fragment program tests depth bounds (depth_bounds): given a copy of the depth target. */
    bool depth_bounds = false;
    /*
     * Conservatively rasterized (conservative_raster): rebuilt as rectangles around each primitive (fill_rectangle
     * set too), the fragment program discarding the pixels whose square does not touch it.
     */
    bool conservative = false;
    /* Its fragment program reads a generic input flat: which vertex provokes shows (draw_programs). */
    bool flat_generics = false;
    /*
     * Rasterized at more samples than its targets have (raster_samples: their number), or smoothed polygons (as 8):
     * rebuilt as conservative's, the fragment program counting the samples the primitive covers.
     */
    uint32_t raster_samples = 0;
    /* Smoothed lines (1) or points (2) (smooth_primitives): rebuilt as conservative's, their coverage in alpha. */
    uint32_t smooth = 0;
    /* Its vertex program's streams, if more than buffer indices it leaves, or attribute 31 (stream_table). */
    StreamTable stream_table;
    /* What its stages' descriptors add up to, arrays by their counts (count_resources): room for a draw's. */
    struct Resources {
        uint32_t cbufs = 0, textures = 0, storage = 0, images = 0;
    } resources;
    void count_resources();
    /* What made its translation new (stall_log.h's Why): for the renderer's waits for its compiles. */
    uint8_t stall_why = 0;
};

/*
 * Whether a draw's tessellation is the renderer's (tessellate.h), its evaluation program a vertex function over
 * the points: for what Metal's tessellator cannot (isolines, points) or what needs its primitives (a geometry program
 * after it, transform feedback of it). Else Metal's, into triangles.
 */
bool tessellation_software(const EngineRegs &regs);
/* The registers a pipeline's key and translation read (ShaderCache::get's @key_changed: any of them changed). */
std::vector<uint32_t> pipeline_registers();

/*
 * Whether a draw's triangles are drawn as points for one face and not the other (POLYGON_MODE points, the
 * other face culled or of another mode): the renderer then finds each triangle's face from what the vertex program
 * captures of its outputs (VertexCapture::kWithOutput). No geometry or tessellation program.
 */
bool points_by_face(const EngineRegs &regs, Topology topology);
/*
 * Whether a draw's triangles are rasterized as their bounding rectangles in window space (FILL_RECTANGLE, as
 * NV_fill_rectangle; deko3d's fillRectangleEnable), their attributes extrapolated over them: by the renderer, from
 * what the vertex program captures (VertexCapture::kOnly), drawn through its passthrough. Polygon mode fill, no
 * geometry or tessellation program, no transform feedback.
 */
bool fill_rectangle(const EngineRegs &regs, Topology topology);
/*
 * Whether a draw tests the stored depth against SET_DEPTH_BOUNDS_MIN, MAX (SET_DEPTH_BOUNDS_TEST): its fragment
 * program reads the renderer's copy of the depth target (Shader::Backend::MSL::kDepthBoundsTextureIndex) and discards
 * the fragments outside (RuntimeInfo::depth_bounds). Of one-sample targets only.
 */
bool depth_bounds(const EngineRegs &regs);
/* The width lines are drawn (SET_SMOOTH_LINE_WIDTH, or SET_ALIASED_LINE_WIDTH if SET_ALIASED_LINE_WIDTH_ENABLE). */
float line_width(const EngineRegs &regs);
/*
 * Whether a draw's lines are other than a pixel wide or stippled (SET_LINE_STIPPLE), which Metal does not draw:
 * the renderer rebuilds them as quads as fill_rectangle's rectangles are, from what the vertex program captures.
 * Viewport transform on, no geometry or tessellation program, no transform feedback.
 */
bool wide_lines(const EngineRegs &regs, Topology topology);
/*
 * Whether a draw's triangles or lines are rasterized conservatively (SET_CONSERVATIVE_RASTER; deko3d's
 * dkCmdBufSetConservativeRasterEnable): every pixel whose square, grown by a quarter pixel each dilation step
 * (DrawInput::conservative_dilation), touches the primitive (closed: an edge on its border counts), lines as
 * rectangles a pixel wide (measured, raster_probe conservative and conservative_detail). Rebuilt by the renderer
 * from what the vertex program captures, as fill_rectangle's; polygon mode fill, no line stipple, no geometry or
 * tessellation program, no transform feedback. Points are not (drawn as without it).
 */
bool conservative_raster(const EngineRegs &regs, Topology topology);
/*
 * Of a draw's triangles rasterized at more samples than its colour targets have (mixed samples: deko3d's rasterizer
 * modes; SET_MULTISAMPLE_RASTER_ENABLE, _SAMPLES), their number, else 0. A pixel drawn if any of its samples (at
 * SET_MULTISAMPLE_SAMPLE_LOCATIONS) is covered; coverage modulation (SET_MULTISAMPLE_COVERAGE_MODULATION_MODE) then
 * multiplies its colour, alpha or both by the part covered (n / samples), or with the table on its entry
 * n * 16 / samples - 1 (in 128ths) (measured, raster_probe coverage_modulation). Rebuilt by the renderer as
 * conservative_raster's (the same conditions); lines and points as without it. Also polygon smoothing (SET_POLY_SMOOTH)
 * of single-sample targets, as 8 samples at the console's locations scaling alpha by its table (kSmoothLocations).
 */
uint32_t raster_samples(const EngineRegs &regs, Topology topology);

/*
 * Smoothed lines (SET_ANTI_ALIASED_LINE, no stipple: 1) or points (SET_ANTI_ALIASED_POINT, no sprites: 2) of
 * single-sample targets, else 0: rebuilt by the renderer as conservative_raster's (the same conditions), each pixel's
 * alpha times its coverage (measured, raster_probe smooth_sweep, smooth). A line's: of the pixel centre's distance d
 * from the line (along its normal (-dy, dx)), level n = clamp(floor(A + S (w/2 - |d|)), 0, 15), its 5-bit coverage
 * 2n (one more from 8), with S = 16 / falloff and A 8, 9, 10 (SET_LINE_SMOOTH_PARAMETERS 0, 1, 2: falloff 1, 1.33,
 * 1.6), where d <= 0 less 1/64, 17/64, 20/64 (exact for falloff 1; the others exact for lines along an axis, of
 * slanted ones a level off at times); then near an end times clamp(0.66 - t, 0, 1), t the distance past it (an
 * approximation: 17 of 410 end pixels off).
 * A point's: radially, about its centre 1/32 pixel left and 1/64 up, A and S as fitted to each of the sizes measured
 * (1 to 24) and between them interpolated (an approximation: no form fits every pixel, 5% of their edge pixels off).
 */
uint32_t smooth_primitives(const EngineRegs &regs, Topology topology);

/*
 * A vertex program's (@vs) streams, with more of them than buffer indices it leaves (VertexStreamSlots) or with
 * attribute 31 loaded (Metal's go to 30): @t.
 */
void stream_table(const Shader::Info &vs, const EngineRegs &regs, StreamTable &t);
/* The samples a pixel of the targets (SET_ANTI_ALIAS). */
uint32_t target_samples(const EngineRegs &regs);
/* The sample masks (SET_SAMPLE_MASK_X0_Y0..) if they leave out any of the target's samples. */
std::optional<std::array<uint32_t, 4>> sample_masks(const EngineRegs &regs);
/*
 * Whether the sample mask that fragment program @code puts out does not count: with SET_ANTI_ALIAS_ENABLE off, also
 * into targets of several samples (measured, no_output_probe m4_off_*; on, bit 0 counts of one sample too, m1_on_*).
 */
bool sample_mask_ignored(const std::vector<uint64_t> &code, const EngineRegs &regs);
/*
 * Whether clip space depth is [0, 1] (else [-1, 1]), as Ryujinx's GetDepthMode: guessed from viewport 0's
 * transform when its depth range is usable (the APIs set TranslateZ = near for [0, 1]; (near + far) / 2 for [-1, 1]),
 * else the depth mode register's.
 */
bool depth_zero_to_one(const EngineRegs &regs);
/*
 * Whether the console runs @p's fragment program for a draw with @regs (measured, no_output_probe): only if it has an
 * output for a target that is there with a colour mask that is not empty, or its header says that it stores to memory
 * (DoesGlobalStore) or kills (KillsPixels), or it puts out a depth or a sample mask; or for the alpha test and alpha to
 * coverage, which take target 0's output: with that and target 0 there, whatever its colour mask (else they are left
 * out, run or not). Else depth and stencil are written and samples counted without it: no stores, no KIL. (The
 * alpha test with ALWAYS does not make it run: s_none_always, s_first_masked_always.)
 */
bool fragment_runs(const GraphicsPipeline &p, const EngineRegs &regs);
/* Whether alpha to coverage is on and target 0 there (fragment_runs). */
bool alpha_to_coverage(const EngineRegs &regs);
/*
 * Whether target 0 is blended with a second source, and not masked whole: a fragment program with an output for target
 * 0 then gives it its outputs 0 and 1 (1 as 0, should it have none). The hardware has a second source for one target
 * alone (what Mesa's and NVN's drivers offer), and what other targets get then no API says: they are left out of the
 * draw (GraphicsPipeline::colour_outputs), as Metal refuses them there, ending the process. Factors of the second source
 * of any other target take it as 0. (tools/gputest dual_source_probe asks a console.)
 */
bool dual_source_blend(const EngineRegs &regs);
/* Any of them: the vertex program captured and its primitives rebuilt (GraphicsPipeline::fill_rectangle). */
inline bool rebuilt_primitives(const EngineRegs &regs, Topology topology)
{
    return fill_rectangle(regs, topology) || wide_lines(regs, topology) || conservative_raster(regs, topology) ||
           raster_samples(regs, topology) || smooth_primitives(regs, topology);
}
/*
 * Of tessellation into triangles without a geometry program: points_by_face's case, the evaluation program
 * captured (with its output) for the faces of the renderer's tessellation's triangles.
 */
bool tess_points_by_face(const EngineRegs &regs);

/* Whether color output @index's render target takes floats (else integers). */
bool target_takes_floats(const EngineRegs &regs, uint32_t index);
/*
 * The widths of the components (a byte each) render target format @format stores that a logic op applies to
 * (unorm and integer ones), 0 if it applies to none.
 */
uint32_t logic_op_bits(uint32_t format);
/* Advanced blending: what the microcode computes (bit 0 RGB, 1 alpha), 0 if off; the targets it blends. */
uint32_t blend_ucode_enable(const EngineRegs &regs);
uint32_t blend_ucode_targets(const EngineRegs &regs);
/*
 * The targets the fragment program blends itself, as the console blends them (shader_blend_kind's formats: Metal's
 * blending rounds differently), with what they hold (framebuffer fetch): blended ones of one sample, not by a logic
 * op or advanced blending, no dual-source factors, target 0 not alpha to coverage's. Metal does not blend them, nor
 * do their outputs take unorm conversions (PipelineDesc::unorm_kinds).
 */
uint32_t shader_blend_targets(const EngineRegs &regs);
/*
 * Polygon offset of a draw of @topology into a Z16 or 24-bit depth target: added by the fragment program to the
 * depth it writes, as the console adds it (one step of the format per unit; Metal's into Depth16Unorm adds a step
 * more, and its into the Depth32Float holding D24 has a float's step); Metal's bias 0 then.
 */
bool shader_depth_bias(const EngineRegs &regs, Topology topology);
/* How color output @index's target blends (of shader_blend_targets). */
Shader::ShaderBlend shader_blend(const EngineRegs &regs, uint32_t index);
/*
 * Of the renderer's own fragment functions writing floats to color outputs @outputs (stage_out.frag_color<n>):
 * the logic op and advanced blending as a translated program's epilogue has them, empty if neither applies; @dst
 * the outputs that read what their target holds (a parameter _dst<n> [[color(n)]]).
 */
std::string rop_epilogue(const EngineRegs &regs, uint32_t outputs, uint32_t &dst);
/* The functions rop_epilogue's code calls, for the program's start. */
const std::string &rop_helpers();

/* A translated compute program. */
struct ComputePipeline {
    uint64_t id = 0; /* a hash of the MSL: equal ids, equal programs */
    std::string code;
    Shader::Info info;
    std::array<uint32_t, 3> workgroup_size{};
    uint32_t shared_memory_size = 0;
    /*
     * Where all it stores to storage buffers goes, if that is known of each store: from @begin to @end, relative to the
     * address the program has for buffer @buffer (of info.storage_buffers_descriptors). None: not known.
     */
    struct Store {
        uint32_t buffer;
        int64_t begin, end;
    };
    std::vector<Store> stores;
    mutable bool expected = false; /* Renderer::expect_compute called with it (Core::dispatch) */
};

/*
 * The texture header pool handles index: at @address, entries up to @limit; via the header index, both
 * header and sampler are the handle's whole value (SAMPLER_BINDING on 3D, the QMD's SAMPLER_INDEX on compute).
 */
struct TexturePool {
    uint64_t address = 0;
    uint32_t limit = 0;
    bool via_header_index = false;
    uint64_t sampler_address = 0; /* the sampler pool (TSC) */
    uint32_t sampler_limit = 0;
};

/* What a compute program translates from besides memory: the compute engine's registers and its QMD. */
struct ComputeProgramState {
    uint64_t program_region = 0;
    uint32_t program_offset = 0; /* of the program, in the region */
    std::array<uint32_t, 3> workgroup_size{};
    uint32_t shared_memory_size = 0;
    uint32_t local_memory_size = 0;
    TexturePool textures;
    uint32_t bindless_slot = 0; /* the constant buffer of bound texture handles */
};

/*
 * What a translation learnt of the texture a handle names: its type, whether it is integer and so on.
 * The handle is TakePart(cbuf @lhs, @lhs_part) | TakePart(cbuf @rhs, @rhs_part), read at each check: draws that
 * sample other textures of the same kind share the translation.
 */
enum TextureProperty : uint32_t {
    kTextureType, kTextureInteger = 2, kTextureSigned, /* (numbered as in the disk caches written: 1 was SNORM) */
    /* Of its sampler: whether its border needs the shader (custom_border), and that colour's bits. */
    kSamplerBorder, kSamplerBorderR, kSamplerBorderG, kSamplerBorderB, kSamplerBorderA,
    /*
     * Of a sampler that clamps to its border (clamps_to_border; the colour's bits above are then read whether
     * or not the shader needs it): depth comparing, 1 + its compare function (TSC 12:10); else 1.
     */
    kSamplerDepthBorder, kSamplerBorderMode,
    /*
     * Of a depth texture: the bits of its unorm depth (24, 16; 0 if float), 0x100 if its border is texels (as
     * kTextureSrgb's 0x40); its sampler's compare function.
     */
    kTextureDepthBits, kSamplerCompareFunc,
    /*
     * Of an sRGB texture Metal decodes (a host sRGB format): the components (bits 0-3) its swizzle takes from red,
     * green or blue; of D24 depth (kept in Depth32Float, read by the console as k / 0xffffff), 0x10; else 0. With
     * 0x40 if its border is texels (Tic::border_size not 7). Of an integer texture: 0x80, with 0x100 if signed,
     * 0x400 if its widest component is 32 bits, and 0xf000 the components its swizzle gives float 1 (ONE_FLOAT).
     * Of depth with stencil, the stencil sampled: Environment::STENCIL_TEXTURE and the same 0xf000; of no format
     * known, NO_TEXTURE.
     * Of its sampler: whether it converts sRGB (TSC 13).
     */
    kTextureSrgb, kSamplerSrgb,
    /*
     * Of a depth-comparing sampler filtering linearly, not anisotropically: 2 if it samples the base level alone (no
     * mipmap filter), else 1; else 0. Of a texture: whether it has one level (from its base level to its max).
     */
    kSamplerPcf, kTextureOneLevel,
    /*
     * For borders (shader_border): of a texture, its header's word 0 (format, component types, swizzle) and its sRGB
     * bit; of its sampler, its sRGB border (TSC 2 31:24, 3 27:12) and its sRGB conversion bit (as kSamplerSrgb).
     */
    kTextureWord0, kTextureSrgbBit, kSamplerSrgbBorder,
    /* Of a sampler: whether its samples are texels (nearest min, mag and mipmap filters, no anisotropy). */
    kSamplerNearest,
    /*
     * Of a sampler filtering linearly (linear min and mag filters, no anisotropy): 2 if it samples the base level
     * alone (no mipmap filter), else 1; else 0. As kSamplerPcf, without the comparison.
     */
    kSamplerLinear,
    /* Of a texture: whether its texels have no alpha, as images are read; the samples of a pixel. */
    kTextureNoAlpha, kTextureSamples,
    /*
     * Of a sampler (0 if anisotropic): 1 if its magnification filter is linear, 2 its minification filter, 4 and 8 if
     * its mipmap filter is nearest and linear; of cubes, 16 if it filters each face by itself (CUBEMAP_INTERFACE_
     * FILTERING USE_WRAP), repeating, 32 if clamping.
     */
    kSamplerFilters,
    /* Of a sampler: its lowest and highest level (4.8 fixed point, the highest from bit 12 on). */
    kSamplerLevels,
};
struct TextureDep {
    uint64_t lhs, rhs; /* cbuf_key()s */
    uint32_t lhs_part, rhs_part;
    TextureProperty what;
    uint32_t value;
    bool operator==(const TextureDep &) const = default;
};
/* Instructions a translation read outside its programs' own code (functions before them), by their program offset. */
using OtherCode = std::map<uint32_t, uint64_t>;
/* The program region, and where in it each of the programs is (of a graphics pipeline's enabled ones, else 0). */
struct ProgramPlaces {
    uint64_t region = 0;
    std::array<uint32_t, 6> offsets{};
    bool operator==(const ProgramPlaces &) const = default;
};
class ShaderCache {
public:
    explicit ShaderCache(Core &core);
    ~ShaderCache();

    /*
     * The translated programs that @regs (3D engine registers) enable,
     * nullptr if they cannot be translated.
     */
    const GraphicsPipeline *get(GpuMemory &memory, const EngineRegs &regs,
                                const ConstBufferBindings &cbufs, Topology topology,
                                const bool *key_changed = nullptr);

    /*
     * The translated compute program of @state, whose constant buffers are @cbufs' first stage's (those of
     * the QMD); nullptr if it cannot be translated.
     */
    const ComputePipeline *get_compute(GpuMemory &memory, const ComputeProgramState &state,
                                       const ConstBufferBindings &cbufs);

    /* Write the MSL of new pipelines to files in @dir; empty disables. */
    void set_dump_dir(const std::string &dir) { dump_dir_ = dir; }

    /*
     * The disk cache of address space @pdb's pipelines, in the file @path (made if there is none): what
     * each translation read (its code, registers, and what it learnt of textures and constant buffers), and the
     * renderer's pipeline states for them. The first time a file is named, what it holds is translated and made
     * again at once, before any draw needs it, as Ryujinx and yuzu do at startup; translations and states made
     * from then on for @pdb are added to it. An empty @path: none for @pdb.
     */
    void set_disk_cache(uint64_t pdb, const std::string &path);
    /*
     * Adds @states (Renderer::take_states) to address space @pdb's disk cache, if it has one, with the pipelines
     * they are made of that it does not hold yet (translated for another address space running the same code).
     */
    void add_states(uint64_t pdb, std::vector<std::vector<uint8_t>> &states);

    /* What a translation read besides its code, in order (shader.cc). */
    struct Tape;

    /* */
    static constexpr uint32_t kStages = 6; /* programs: VertexA, VertexB, the tessellation two, geometry, fragment */

    /* Memory still_valid read: (address, bytes). */
    using Reads = std::vector<std::pair<uint64_t, uint32_t>>;

private:
    /* What a translation read besides the code, to validate cache hits. */
    struct Dependencies {
        std::vector<TextureDep> textures;
        std::vector<std::pair<uint64_t, uint32_t>> cbuf_values; /* stage/index/offset, value */
        OtherCode code;
        /* With @code: ProgramPlaces' (the same programs elsewhere may run other code: branches are relative). */
        std::array<uint32_t, 6> offsets{};
        bool operator==(const Dependencies &) const = default;
    };
    /*
     * A translation's texture dependencies (@deps: their indices) on one texture (one handle, @of's), with the words of
     * its header and sampler (those the properties read: kPropertyWords) last found to give them all, if known.
     */
    struct TextureCheck {
        TextureDep of{};
        std::vector<uint32_t> deps;
        bool tic = false, tsc = false, known = false; /* (whether a property is of the header, of the sampler) */
        std::array<uint32_t, 16> words{};
    };
    using TextureChecks = std::vector<TextureCheck>; /* (still_valid's, made at its first; of the same dependencies) */
    /*
     * still_valid's last true answer for a variant, kept while what it read is as it was, as Ryujinx looks at
     * a shader's texture specialization again only once the pool or the handles change: the same translations,
     * pool, constant buffer bindings (stage << 8 | index, address, size) and reads, and the version of their physical
     * @runs (runs_gen, taken before they were read: 0 until known) with no target change over them.
     */
    struct ValidMemo {
        uint64_t flushes = ~0ull, gen = 0, changes = 0;
        ProgramPlaces places;
        TexturePool pool{};
        std::vector<std::array<uint64_t, 3>> binds;
        Reads reads;
        std::vector<std::pair<uint64_t, uint64_t>> runs;
        /* Read otherwise twice in a row (other textures each draw): not kept for the next @skip answers. */
        uint32_t misses = 0, skip = 0;
    };
    struct Variant {
        Dependencies deps;
        TextureChecks checks;
        std::unique_ptr<GraphicsPipeline> pipeline; /* nullptr if translation failed */
        ValidMemo valid;
    };
    /*
     * The same code translates differently depending on what it read, e.g.
     * the kinds of texture it samples: keep a translation per combination
     * seen, most recent first.
     */
    struct Entry {
        std::vector<std::vector<uint64_t>> code;
        std::vector<Variant> variants;
        /* The Program::version each stage's code was last compared with (0: none). */
        std::array<uint64_t, kStages> versions{};
    };
    /*
     * A program as read from memory, kept while its memory is unwritten (write_seq at most @seq): not read
     * and hashed again with each draw. A new @version each time it is read.
     */
    struct Program {
        uint64_t address = 0, pdb = 0;
        uint64_t seq = 0, version = 0, hash = 0;
        bool header = true;
        std::vector<uint64_t> code;
        /* Not 0: no program could be read there, by that many bytes from @address on, as of @seq and check.flushes. */
        size_t unreadable = 0;
        /*
         * Its code's physical runs and their version (GpuMemory::runs_gen) as of its last check, and the
         * targets' changes then: standing while those do, with no write_seq asked (none: not known).
         */
        struct Check {
            std::pair<uint64_t, uint64_t> runs[4];
            uint32_t n_runs = 0;
            uint64_t gen = 0, flushes = 0, changes = 0;
            uint64_t place = 0; /* (GpuMemory::place_key; 0: not kept) */
        } check;
    };
    std::vector<std::pair<uint64_t, uint64_t>> program_runs_; /* program's */
    /*
     * Compute programs, as Entry and Variant: a translation per combination of what it read. In the disk cache
     * as graphics pipelines are (save_compute()).
     */
    struct ComputeVariant {
        Dependencies deps;
        TextureChecks checks;
        std::unique_ptr<ComputePipeline> pipeline; /* nullptr if translation failed */
    };
    struct ComputeEntry {
        std::vector<uint64_t> code;
        std::vector<ComputeVariant> variants;
        uint64_t version = 0; /* the Program::version its code was last compared with */
    };
    /* @header: whether the program starts with a header (graphics programs do, compute ones not). */
    const Program *program(GpuMemory &memory, uint64_t region, uint32_t offset, bool header = true);
    /*
     * Pipelines pushed out of their entry, or of code replaced: the draws and dispatches queued for the render thread
     * name them still, so they are freed once those (Core::jobs_posted then) ran.
     */
    std::deque<std::pair<uint64_t, std::shared_ptr<const void>>> retired_;
    template <typename V> void retire(std::vector<V> &variants, size_t keep);
    static constexpr size_t kMaxVariants = 32;

    /* What translations allocate from, one set per thread translating. */
    struct Pools {
        Shader::ObjectPool<Shader::IR::Inst> inst;
        Shader::ObjectPool<Shader::IR::Block> block;
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow;
    };
    struct DiskCache; /* a disk cache file (shader.cc) */

    /* @memory: nullptr when @tape gives what it read (a translation made again from the disk cache). */
    bool translate(const std::vector<std::vector<uint64_t>> &code, Variant &variant, GpuMemory *memory,
                   const EngineRegs &regs, const ConstBufferBindings &cbufs, Topology topology,
                   uint64_t key, Tape &tape, Pools &pools);
    /* @memory: nullptr when @tape gives what it read (made again from the disk cache, as translate()). */
    bool translate_compute(const std::vector<uint64_t> &code, ComputeVariant &variant, GpuMemory *memory,
                           const ComputeProgramState &state, const ConstBufferBindings &cbufs, uint64_t key,
                           Tape &tape, Pools &pools);
    std::shared_ptr<DiskCache> load_disk_cache(const std::string &path);
    void save(uint64_t pdb, uint64_t id, uint64_t key, Topology topology, const EngineRegs &regs,
              const std::vector<std::vector<uint64_t>> &code, const Dependencies &deps, const Tape &tape);
    void save_compute(uint64_t pdb, uint64_t key, const ComputeProgramState &state, const std::vector<uint64_t> &code,
                      const Dependencies &deps, const Tape &tape);
    static uint64_t record_id(uint64_t key, std::span<const std::vector<uint64_t>> code, const Dependencies &deps);
    bool still_valid(const Dependencies &deps, TextureChecks &checks, GpuMemory &memory,
                     const TexturePool &pool, const ConstBufferBindings &cbufs, const ProgramPlaces &places,
                     Reads *reads = nullptr);
    bool valid_now(Variant &v, GpuMemory &memory, const TexturePool &pool, const ConstBufferBindings &cbufs,
                   const ProgramPlaces &places);
    Reads reads_; /* (valid_now's) */
    /*
     * A pipeline key get() worked out, given again while the programs and the registers it reads are the same
     * (translation_registers': the blending microcode and its constants only while it is enabled): it is about 250
     * bytes hashed a byte at a time otherwise, with each draw.
     */
    struct KeyMemo {
        std::array<uint64_t, kStages> hashes{};
        uint32_t enabled = 0;
        Topology topology{};
        bool ucode = false;
        std::vector<uint32_t> values;
        uint64_t key = 0;
    };
    std::array<KeyMemo, 4> key_memos_;
    size_t key_memo_next_ = 0;
    /*
     * The entry get() last found for an engine's registers: found again with no key worked out while none of
     * the registers it reads changed since (@key_changed: pipeline_registers' group, the engine's) and the programs
     * read the same. And the pipeline it gave (@pipeline, of a variant whose checks, valid_now's, go back to memory
     * the gen table tells: @slots), as Ryujinx's shader state, fetched again only when its group is dirty: given
     * again with nothing looked up while also the programs' and the variant's reads' memory (@slots, their values
     * then), the texture pool, the constant buffers its reads are in (@binds), the targets over its reads and the
     * variants (variants_changes_) stay.
     */
    struct LastGet {
        const EngineRegs *regs = nullptr;
        uint64_t pdb = 0;
        Topology topology{};
        uint32_t enabled = 0;
        std::array<const Program *, kStages> programs{};
        std::array<uint64_t, kStages> versions{};
        uint64_t key = 0;
        Entry *entry = nullptr;
        const GraphicsPipeline *pipeline = nullptr;
        const GraphicsPipeline *hit = nullptr; /* (that of the last variant found valid) */
        uint64_t flushes = 0, changes = 0, variants = 0;
        TexturePool pool{};
        std::vector<std::array<uint64_t, 3>> binds;
        std::vector<std::pair<uint64_t, uint64_t>> runs; /* (the variant's reads', for changed_over) */
        std::vector<const uint64_t *> slots;
        std::vector<uint64_t> slot_values;
        /* A pipeline whose reads keep_last could not hold (too many slots), as of their version: not tried again. */
        const GraphicsPipeline *unkept = nullptr;
        uint64_t unkept_gen = 0;
        /*
         * Kept and not yet used (armed): one left unused by the next get backs keeping off (skip the next
         * @skip chances, twice as many each time it happens again, @backoff); one used resets it.
         */
        bool armed = false;
        uint32_t skip = 0, backoff = 0;
    };
    LastGet last_get_;
    uint64_t variants_changes_ = 0; /* grows as any entry's variants change */
    /* last_get_'s pipeline, as of @v found valid (valid_now) for @pool: kept if what it rests on can be told. */
    void keep_last(GpuMemory &memory, const Variant &v, const TexturePool &pool);
    /*
     * get's parts. last_pipeline: the last pipeline, if nothing it rests on changed (LastGet), else null.
     * lookup_entry: the entry of the pipeline the registers name, and its key and programs (the last entry, if the
     * key registers and programs are as they were); null if a program cannot be read.
     */
    const GraphicsPipeline *last_pipeline(GpuMemory &memory, const EngineRegs &regs, const ConstBufferBindings &cbufs,
                                          Topology topology, const bool *key_changed);
    Entry *lookup_entry(GpuMemory &memory, const EngineRegs &regs, Topology topology, const bool *key_changed,
                        std::array<const Program *, kStages> &programs, uint64_t &key);
    void dump(uint64_t key, const GraphicsPipeline &pipeline) const;
    void dump(uint64_t key, const ComputePipeline &pipeline) const;

    Core &core_;
    std::string dump_dir_;
    std::unordered_map<uint64_t, Entry> cache_;
    std::unordered_set<uint64_t> seen_programs_; /* Program::hash of each translated (stall_log.h) */
    std::unordered_map<uint64_t, ComputeEntry> compute_cache_;
    std::unordered_map<uint64_t, Program> programs_;
    uint64_t program_versions_ = 0;
    Pools pools_;
    std::unordered_map<uint64_t, std::shared_ptr<DiskCache>> disk_by_pdb_;
    std::unordered_map<std::string, std::shared_ptr<DiskCache>> disk_by_path_;
    /* Each graphics pipeline's disk cache record (one of them, for equal ids), by GraphicsPipeline::id. */
    struct PipelineRecord {
        uint64_t id; /* (record_id) */
        std::vector<uint8_t> payload;
    };
    std::unordered_map<uint64_t, PipelineRecord> pipeline_records_;
};

} // namespace tegra_gpu
