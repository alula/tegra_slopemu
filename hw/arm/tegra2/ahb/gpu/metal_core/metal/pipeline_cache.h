/*
 * Tegra X1 GM20B GPU core: the Metal renderer's pipeline cache (PipelineCache): the game's programs compiled
 * (on the compile threads, or at once), the render pipeline states made of them, and the depth-stencil states.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../core.h"
#include "stall_log.h"

#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

/*
 * A fragment function a pipeline state is to have: one of a game's programs with its library, to be made for the
 * pipeline (PipelineDesc::unorm_kinds), or one of the renderer's own, as it is (no library).
 */
struct FragmentFunction {
    id<MTLFunction> fn = nil;
    id<MTLLibrary> lib = nil;
    explicit operator bool() const { return fn != nil; }
};

struct ShaderModule {
    id<MTLLibrary> vs_lib = nil;
    id<MTLLibrary> fs_lib = nil;
    id<MTLLibrary> gs_lib = nil;
    id<MTLFunction> vs = nil;
    id<MTLFunction> fs = nil;
    id<MTLComputePipelineState> gs_pso = nil;
    id<MTLFunction> gs_vs = nil; /* draws the geometry program's output (or the renderer's fill rectangles) */
    /*
     * Tessellation: the control program's kernel and its factors kernel (kTessFactorsFunction), the
     * evaluation program's post-tessellation vertex function.
     */
    id<MTLLibrary> tcs_lib = nil;
    id<MTLLibrary> tes_lib = nil;
    id<MTLComputePipelineState> tcs_pso = nil;
    id<MTLComputePipelineState> tess_factors_pso = nil;
    id<MTLFunction> tes = nil;

    FragmentFunction fragment() const { return { fs, fs_lib }; }
};

/*
 * All a render pipeline state is made from, as numbers: what the disk cache keeps of it (take_states(),
 * prepare()). Found by desc_key(), as made for each draw: without the vertex layout entries not in use.
 */
inline constexpr uint32_t kPipelineDescVersion = 2;
struct PipelineDesc {
    uint64_t pipeline_id = 0; /* GraphicsPipeline::id */
    uint32_t version = kPipelineDescVersion;
    /*
     * 0: the pipeline's, 1: its geometry passthrough (ShaderModule::gs_vs), 2: its tessellation
     * evaluation program (ShaderModule::tes), with the partition mode in bits 9:8, the winding in bit 10 and the
     * factor step function in bits 13:12 (tessellation_bits()); 3: that program as a plain vertex function,
     * over the renderer's tessellation's points (GraphicsPipeline::tess_software); 4: the pipeline's,
     * choosing the layer drawn (layered_vertex), with its primitives' topology class in bits 9:8.
     */
    uint32_t vertex_function = 0;
    uint32_t fragment = 0;        /* the pipeline's fragment function, or none; 2, 3: draw()'s counting; 4, 5: its
                                   * prepasses; 6-8: 1-3 without the depth it writes (leave_out_depth); 9: without the
                                   * program (kNotRun), 14: 9 without the depth */
    uint32_t rasterize = 0;
    uint32_t vertex_layout = 0; /* whether layouts and attributes are given (a vertex descriptor) */
    uint32_t depth_format = 0, stencil_format = 0;
    /* Multisample state: the samples less one (bits 0-7), alpha to coverage (8), alpha to one (9). */
    uint32_t multisample = 0;
    uint32_t color_format[kNumRenderTargets] = {};
    struct Color {
        uint32_t write_mask, blend, rgb_op, rgb_src, rgb_dst, alpha_op, alpha_src, alpha_dst;
    } color[kNumRenderTargets] = {};
    /*
     * What the fragment program converts its outputs to, each target's UnormKind (4 bits each; 0: nothing): a constant
     * of its function (kUnormKindsConstant), which Metal compiles for each state anyway. They follow from the guest's
     * formats and what else is in here: a state more only where two of those that convert otherwise are one to Metal.
     */
    uint32_t unorm_kinds = 0;
    uint32_t unused = 0; /* (no padding: compared and hashed as bytes) */
    /* From here on, only what is in use counts (desc_key()). */
    struct Layout {
        uint32_t set, stride, step, rate;
    } layouts[31] = {};
    struct Attribute {
        uint32_t format, offset, buffer;
    } attributes[32] = {};
};
static_assert(std::has_unique_object_representations_v<PipelineDesc>);
static_assert(offsetof(PipelineDesc, pipeline_id) == 0); /* (Renderer::take_states) */

class PipelineCache {
public:
    PipelineCache(Core &core, id<MTLDevice> device);

    /* The compile threads stopped (once their jobs are done), and all made released. */
    ~PipelineCache();

    PipelineCache(const PipelineCache &) = delete;
    PipelineCache &operator=(const PipelineCache &) = delete;

    /*
     * For the game's shaders. Maxwell rounds each FMUL and FADD and keeps NaNs and infinities, where
     * Metal's default fast math fuses a multiply and an add into one FMA and assumes neither; and positions are
     * computed the same in every pipeline (passes that test depth for equality rely on it).
     */
    MTLCompileOptions *game_shader_options() const { return shader_options_; }

    /*
     * Runs @job on a compile thread (made when first needed; from any thread), once @after (if any) is made: a thread does not
     * wait in a job for what another compiles, taking another job meanwhile.
     */
    void compile_async(std::function<void()> job, std::shared_future<ShaderModule> after = {});

    /* core_.log_once from threads prepare() runs. */
    template <typename... Args> void log_once_locked(const char *fmt, Args... args)
    {
        std::lock_guard lock(log_mutex_);
        core_.log_once(fmt, args...);
    }

    /* (@tests_only: as tested, neither depth nor stencil written.) */
    id<MTLDepthStencilState> depth_stencil_state(const EngineRegs &r, bool has_depth, bool has_stencil,
                                                 bool tests_only = false);

    /*
     * SWVM_SKIP_UNCOMPILED=1 (default off): a draw whose programs or pipeline state are not made yet (on the
     * compile threads, compile_async) is not drawn, rather than waited for: no stall when new shaders show up, but
     * what they draw is missing for the frames their compile takes. Like yuzu's asynchronous shaders, but only for
     * draws into targets drawn anew each frame (DrawInput::into_redrawn: shown, or drawn and cleared whole in each of
     * the last frames), and none counting samples or streaming out: what a game draws once into a texture it keeps
     * would stay missing. Decided when the draw is encoded: a compile done by then is drawn.
     */
    static bool skip_uncompiled();

    const ShaderModule *module(const GraphicsPipeline &pipeline);

    /* @pipeline's programs if compiled (one a compile thread has finished, taken), else nullptr. */
    const ShaderModule *ready_module(const GraphicsPipeline &pipeline);

    /*
     * @pipeline's programs (a vertex and a fragment program only, not compiled: ready_module), being
     * compiled. The jobs run in the order queued: a pipeline state's job, queued after its module's, never waits for
     * one not started.
     */
    std::shared_future<ShaderModule> module_async(const GraphicsPipeline &pipeline);

    /* Whether pipeline @id's programs are compiled or being compiled. */
    bool has_module(uint64_t id) const { return shader_modules_.count(id) || pending_modules_.count(id); }

    /* @why: what made the draw ask for a new one (the stall log's). */
    id<MTLRenderPipelineState> render_pipeline(const PipelineDesc &d, id<MTLFunction> vs_fn,
                                               const FragmentFunction &fs, stall::Why why);

    /*
     * Whether the state of @d is made (one a compile thread has finished, taken): then @pso is it (nil if it
     * failed).
     */
    bool ready_render_pipeline(const PipelineDesc &d, id<MTLRenderPipelineState> &pso);

    /*
     * As render_pipeline, of the module @mod will have, for a state not made (ready_render_pipeline):
     * being made, a compile thread's job.
     */
    std::shared_future<id<MTLRenderPipelineState>> render_pipeline_async(const PipelineDesc &d,
                                                                         std::shared_future<ShaderModule> mod);

    /* The descriptions of the states made since last asked (Renderer::take_states). */
    bool take_states(std::vector<std::vector<uint8_t>> &states);

    /* Renderer::prepare's first part: the compile threads' work settled, then @pipelines' programs compiled. */
    void prepare_modules(const std::vector<const GraphicsPipeline *> &pipelines);

    /*
     * Its last: the pipeline @states of the programs there are made (@used: which), those of a layered vertex
     * function (PipelineDesc::vertex_function 4) with the function @layered_vertices has.
     */
    void prepare_states(const std::vector<std::vector<uint8_t>> &states, std::vector<bool> &used,
                        const std::unordered_map<uint64_t, id<MTLFunction>> &layered_vertices);

private:
    /*
     * @pipeline's programs, compiled: of the cache's own, it only reads shader_options_, so prepare() runs it
     * on several threads.
     */
    ShaderModule compile_module(const GraphicsPipeline &pipeline);

    /* @pipeline's vertex (@stage 0) or fragment (4) program alone, as @lib and its function @fn. */
    void compile_program(const GraphicsPipeline &pipeline, uint32_t stage, id<MTLLibrary> &lib, id<MTLFunction> &fn);

    /*
     * The vertex and fragment programs of @pipelines (none of other stages), compiled: those of a stage with the
     * same prelude (what comes before their own structs, the same for all) in one library, each function renamed
     * main0_<n>. Metal's compiler takes as long again for each library as for its types (each texture type it has,
     * ~50 ms), and little for each function more: a library of eight takes twice one's time. What does not compile
     * so is compiled alone.
     */
    std::vector<ShaderModule> compile_modules(const std::vector<const GraphicsPipeline *> &pipelines);

    /*
     * @body (a program past its prelude) with what it declares at top level (its structs, helpers, constant
     * tables: lines starting "struct", "inline", "constant" or "static") and its function named for being the @n-th of
     * several: two programs' own helpers of the same name would be defined twice.
     */
    static std::string renamed(std::string_view body, size_t n);

    /* A compile job, and what it is to run after. */
    struct CompileJob {
        std::function<void()> fn;
        std::shared_future<ShaderModule> after;
        bool runnable() const
        {
            return !after.valid() || after.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        }
    };

    void compile_loop();

    /* A module asked of the compile threads (module_async). */
    struct ModuleRequest {
        GraphicsPipeline programs;
        std::promise<ShaderModule> done;
        bool taken = false; /* by a compile thread (compile_requests), with compile_mutex_ held */
    };

    /*
     * @first's module, if no compile thread took it, with others asked meanwhile: as many of those waiting as
     * leave each thread its share (compile_modules: a library of several takes little more than one), up to eight.
     */
    void compile_requests(const std::shared_ptr<ModuleRequest> &first);

    static uint64_t desc_key(const PipelineDesc &d);

    static MTLVertexDescriptor *vertex_descriptor(const PipelineDesc &d);

    /* The vertex function @d draws with, of module @m (PipelineDesc::vertex_function). */
    static id<MTLFunction> vertex_function_of(const ShaderModule &m, const PipelineDesc &d);

    /* A new pipeline state for @d: of the cache's own, uses nothing, so prepare() runs it on several threads. */
    id<MTLRenderPipelineState> make_pipeline_state(const PipelineDesc &d, id<MTLFunction> vs_fn,
                                                   const FragmentFunction &fs);

    /* @fs with @d's constants and the target it keeps (read_targets), retained; nil if that fails. */
    id<MTLFunction> specialized(const FragmentFunction &fs, const PipelineDesc &d, uint32_t kept);

    /* The compile threads' work, all done, in shader_modules_ and pipelines_ (as prepare() wants them). */
    void settle_compiles();

    Core &core_;
    id<MTLDevice> device_ = nil;
    std::mutex log_mutex_;                       /* log_once_locked() */
    MTLCompileOptions *const shader_options_ = [[MTLCompileOptions alloc] init]; /* game_shader_options() */
    std::unordered_map<uint64_t, id<MTLDepthStencilState>> depth_states_;
    std::unordered_map<uint64_t, ShaderModule> shader_modules_;
    std::vector<std::vector<uint8_t>> new_states_; /* take_states() */
    std::mutex states_mutex_;                      /* new_states_ (the compile threads add to it) */
    std::atomic<bool> any_states_{ false };        /* whether it has any: asked after each draw, without the lock */
    /* The compile threads (compile_async) and what they are making. */
    std::mutex compile_mutex_;
    std::condition_variable compile_cv_;
    std::deque<CompileJob> compile_jobs_;
    std::deque<std::shared_ptr<ModuleRequest>> module_requests_; /* not yet taken, in order */
    std::vector<std::thread> compilers_;
    bool compile_stop_ = false;
    std::unordered_map<uint64_t, std::shared_future<ShaderModule>> pending_modules_;
    std::unordered_map<uint64_t, std::shared_future<id<MTLRenderPipelineState>>> pending_pipelines_;
    std::unordered_map<uint64_t, id<MTLRenderPipelineState>> pipelines_;
    PipelineDesc last_pipeline_desc_{}; /* render_pipeline's last found (nil: none), while pipelines_ stays */
    id<MTLRenderPipelineState> last_pipeline_ = nil;
};

} // namespace tegra_gpu::metal::impl
