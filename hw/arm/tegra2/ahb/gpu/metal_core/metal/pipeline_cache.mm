/*
 * Tegra X1 GM20B GPU core: the Metal renderer's pipeline cache (pipeline_cache.h).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"
#include "settings.h"

namespace tegra_gpu::metal::impl {

PipelineCache::PipelineCache(Core &core, id<MTLDevice> device) : core_(core), device_([device retain])
{
    /*
     * Metal's compiler service takes as many requests at once as it can (else two: the compile threads and
     * prepare() would wait for each other).
     */
    if ([device_ respondsToSelector:@selector(setShouldMaximizeConcurrentCompilation:)]) {
        device_.shouldMaximizeConcurrentCompilation = YES;
    }
    shader_options_.mathMode = MTLMathModeSafe;
    shader_options_.preserveInvariance = YES;
}

PipelineCache::~PipelineCache()
{
    {
        std::lock_guard lock(compile_mutex_);
        compile_stop_ = true;
    }
    compile_cv_.notify_all();
    for (std::thread &t : compilers_) {
        t.join();
    }
    settle_compiles(); /* released with the others, below */
    for (auto &[k, ds] : depth_states_) {
        [ds release];
    }
    for (auto &[k, p] : pipelines_) {
        [p release];
    }
    for (auto &[k, m] : shader_modules_) {
        [m.vs release];
        [m.fs release];
        [m.gs_pso release];
        [m.gs_vs release];
        [m.vs_lib release];
        [m.fs_lib release];
        [m.gs_lib release];
    }
    [shader_options_ release];
    [device_ release];
}

id<MTLDepthStencilState> PipelineCache::depth_stencil_state(const EngineRegs &r, bool has_depth,
                                                            bool has_stencil, bool tests_only)
{
    const bool d_test = has_depth && (r[kDepthTestEnable] != 0);
    const bool d_write = d_test && (r[kDepthWriteEnable] != 0) && !tests_only;
    const uint32_t d_func = d_test ? r[kDepthTestFunc] : 0x207;
    const bool s_en = has_stencil && (r[kStencilEnable] != 0);
    const bool s_two = s_en && (r[kStencilTwoSideEnable] != 0);

    uint32_t key_words[15] = {
        uint32_t(d_test) | (uint32_t(d_write) << 1) | (uint32_t(s_en) << 2) | (uint32_t(s_two) << 3),
        d_func,
        s_en ? r[kStencilFrontOpFail] : 0u,
        s_en ? r[kStencilFrontOpZFail] : 0u,
        s_en ? r[kStencilFrontOpZPass] : 0u,
        s_en ? r[kStencilFrontFunc] : 0u,
        s_en ? (r[kStencilFrontFuncMask] & 0xffu) : 0u,
        s_en && !tests_only ? (r[kStencilFrontWriteMask] & 0xffu) : 0u,
        s_two ? r[kStencilBackOpFail] : 0u,
        s_two ? r[kStencilBackOpZFail] : 0u,
        s_two ? r[kStencilBackOpZPass] : 0u,
        s_two ? r[kStencilBackFunc] : 0u,
        s_two ? (r[kStencilBackFuncMask] & 0xffu) : 0u,
        s_two && !tests_only ? (r[kStencilBackWriteMask] & 0xffu) : 0u,
        0u,
    };
    const uint64_t key = hash_bytes(key_words, sizeof(key_words));
    auto it = depth_states_.find(key);
    if (it != depth_states_.end()) {
        return it->second;
    }

    MTLDepthStencilDescriptor *desc = [[MTLDepthStencilDescriptor alloc] init];
    desc.depthCompareFunction = d_test ? compare_func(d_func) : MTLCompareFunctionAlways;
    desc.depthWriteEnabled = d_write ? YES : NO;
    if (s_en) {
        MTLStencilDescriptor *front = [[MTLStencilDescriptor alloc] init];
        front.stencilFailureOperation = stencil_op(r[kStencilFrontOpFail]);
        front.depthFailureOperation = stencil_op(r[kStencilFrontOpZFail]);
        front.depthStencilPassOperation = stencil_op(r[kStencilFrontOpZPass]);
        front.stencilCompareFunction = compare_func(r[kStencilFrontFunc]);
        front.readMask = r[kStencilFrontFuncMask] & 0xffu;
        front.writeMask = tests_only ? 0u : r[kStencilFrontWriteMask] & 0xffu;
        desc.frontFaceStencil = front;
        if (s_two) {
            MTLStencilDescriptor *back = [[MTLStencilDescriptor alloc] init];
            back.stencilFailureOperation = stencil_op(r[kStencilBackOpFail]);
            back.depthFailureOperation = stencil_op(r[kStencilBackOpZFail]);
            back.depthStencilPassOperation = stencil_op(r[kStencilBackOpZPass]);
            back.stencilCompareFunction = compare_func(r[kStencilBackFunc]);
            back.readMask = r[kStencilBackFuncMask] & 0xffu;
            back.writeMask = tests_only ? 0u : r[kStencilBackWriteMask] & 0xffu;
            desc.backFaceStencil = back;
            [back release];
        } else {
            desc.backFaceStencil = front;
        }
        [front release];
    }
    id<MTLDepthStencilState> state = [device_ newDepthStencilStateWithDescriptor:desc];
    [desc release];
    depth_states_[key] = state;
    return state;
}

ShaderModule PipelineCache::compile_module(const GraphicsPipeline &pipeline)
{
    stall::WorkTimer timer{ stall::kModule };
    ShaderModule mod{};
    NSError *err = nil;
    compile_program(pipeline, 0, mod.vs_lib, mod.vs);
    compile_program(pipeline, 4, mod.fs_lib, mod.fs);
    if (pipeline.fill_rectangle && mod.vs_lib) {
        /* What the renderer makes of the vertex program's capture, drawn as a geometry program's output. */
        mod.gs_vs = [mod.vs_lib newFunctionWithName:@(Shader::Backend::MSL::kGsPassthroughFunction)];
    }

    if (pipeline.present[3]) {
        NSString *gs_src = [NSString stringWithUTF8String:pipeline.msl[3].c_str()];
        mod.gs_lib = [device_ newLibraryWithSource:gs_src options:game_shader_options() error:&err];
        if (!mod.gs_lib) {
            log_once_locked("gpu: metal: gs compile failed for %" PRIx64 ": %s", pipeline.id,
                            err ? [[err localizedDescription] UTF8String] : "unknown");
        } else {
            id<MTLFunction> gs_fn = [mod.gs_lib newFunctionWithName:@"main0"];
            mod.gs_pso = [device_ newComputePipelineStateWithFunction:gs_fn error:&err];
            [gs_fn release];
            mod.gs_vs = [mod.gs_lib
                newFunctionWithName:@(Shader::Backend::MSL::kGsPassthroughFunction)];
            if (!mod.gs_pso) {
                log_once_locked("gpu: metal: gs pso failed for %" PRIx64 ": %s", pipeline.id,
                                err ? [[err localizedDescription] UTF8String] : "unknown");
            }
        }
    }

    /* The tessellation programs. */
    if (pipeline.present[1]) {
        NSString *src = [NSString stringWithUTF8String:pipeline.msl[1].c_str()];
        mod.tcs_lib = [device_ newLibraryWithSource:src options:game_shader_options() error:&err];
        if (!mod.tcs_lib) {
            log_once_locked("gpu: metal: tcs compile failed for %" PRIx64 ": %s", pipeline.id,
                            err ? [[err localizedDescription] UTF8String] : "unknown");
        } else {
            id<MTLFunction> fn = [mod.tcs_lib newFunctionWithName:@"main0"];
            mod.tcs_pso = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
            [fn release];
            fn = [mod.tcs_lib newFunctionWithName:@(Shader::Backend::MSL::kTessFactorsFunction)];
            mod.tess_factors_pso = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
            [fn release];
            if (!mod.tcs_pso || !mod.tess_factors_pso) {
                log_once_locked("gpu: metal: tcs pso failed for %" PRIx64 ": %s", pipeline.id,
                                err ? [[err localizedDescription] UTF8String] : "unknown");
            }
        }
    }
    if (pipeline.present[2]) {
        NSString *src = [NSString stringWithUTF8String:pipeline.msl[2].c_str()];
        mod.tes_lib = [device_ newLibraryWithSource:src options:game_shader_options() error:&err];
        if (!mod.tes_lib) {
            log_once_locked("gpu: metal: tes compile failed for %" PRIx64 ": %s", pipeline.id,
                            err ? [[err localizedDescription] UTF8String] : "unknown");
        } else {
            mod.tes = [mod.tes_lib newFunctionWithName:@"main0"];
        }
    }
    return mod;
}

void PipelineCache::compile_program(const GraphicsPipeline &pipeline, uint32_t stage, id<MTLLibrary> &lib,
                                    id<MTLFunction> &fn)
{
    NSError *err = nil;
    lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:pipeline.msl[stage].c_str()]
                                options:game_shader_options()
                                  error:&err];
    if (!lib) {
        log_once_locked("gpu: metal: %s compile failed for %" PRIx64 ": %s", stage ? "fs" : "vs", pipeline.id,
                        err ? [[err localizedDescription] UTF8String] : "unknown");
    } else {
        fn = [lib newFunctionWithName:@"main0"];
    }
}

std::vector<ShaderModule> PipelineCache::compile_modules(
    const std::vector<const GraphicsPipeline *> &pipelines)
{
    std::vector<ShaderModule> mods(pipelines.size());
    if (pipelines.size() == 1) {
        mods[0] = compile_module(*pipelines[0]);
        return mods;
    }
    const uint64_t t0 = stall::now();
    /* (One whose vertex library has the passthrough too: alone, its names as they are.) */
    for (size_t i = 0; i < pipelines.size(); i++) {
        if (pipelines[i]->fill_rectangle) {
            mods[i] = compile_module(*pipelines[i]);
        }
    }
    for (uint32_t stage : { 0u, 4u }) {
        std::map<std::string_view, std::vector<size_t>> groups;
        for (size_t i = 0; i < pipelines.size(); i++) {
            if (pipelines[i]->fill_rectangle) {
                continue;
            }
            const std::string &src = pipelines[i]->msl[stage];
            const size_t at = std::min(src.find("\nstruct StageIn"), src.find("\nstruct StageOut"));
            if (at == std::string::npos) {
                groups[std::string_view()].push_back(i);
            } else {
                groups[std::string_view(src).substr(0, at)].push_back(i);
            }
        }
        for (auto &[prelude, members] : groups) {
            id<MTLLibrary> lib = nil;
            if (!prelude.empty() && members.size() > 1) {
                std::string src(prelude);
                for (size_t n = 0; n < members.size(); n++) {
                    const std::string &own = pipelines[members[n]]->msl[stage];
                    src += renamed(std::string_view(own).substr(prelude.size()), n);
                }
                NSError *err = nil;
                lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                            options:game_shader_options()
                                              error:&err];
                if (!lib) {
                    log_once_locked("gpu: metal: %zu %s programs did not compile as one (%s): each alone",
                                    members.size(), stage ? "fragment" : "vertex",
                                    err ? [[err localizedDescription] UTF8String] : "unknown");
                }
            }
            for (size_t n = 0; n < members.size(); n++) {
                ShaderModule &m = mods[members[n]];
                id<MTLLibrary> &own_lib = stage ? m.fs_lib : m.vs_lib;
                id<MTLFunction> &fn = stage ? m.fs : m.vs;
                if (lib) {
                    own_lib = [lib retain];
                    fn = [lib newFunctionWithName:[NSString stringWithFormat:@"main0_%zu", n]];
                } else {
                    compile_program(*pipelines[members[n]], stage, own_lib, fn);
                }
            }
            [lib release];
        }
    }
    /* (Counted as each module's share of the batch.) */
    const uint64_t each = (stall::now() - t0) / pipelines.size();
    for (size_t i = 0; i < pipelines.size(); i++) {
        stall::work(stall::kModule, each);
    }
    return mods;
}

std::string PipelineCache::renamed(std::string_view body, size_t n)
{
    auto word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    std::set<std::string_view, std::less<>> names{ "main0" };
    for (size_t at = 0; at < body.size();) {
        const size_t eol = std::min(body.find('\n', at), body.size());
        const std::string_view line = body.substr(at, eol - at);
        at = eol + 1;
        if (line.starts_with("struct ")) {
            size_t e = 7;
            while (e < line.size() && word(line[e])) {
                e++;
            }
            names.insert(line.substr(7, e - 7));
        } else if (line.starts_with("inline ") || line.starts_with("constant ") || line.starts_with("static ")) {
            /* The identifier before the first '(' or '[' (or '=' or ';'). */
            size_t e = line.find_first_of("([=;");
            if (e == std::string_view::npos) {
                continue;
            }
            while (e && line[e - 1] == ' ') {
                e--;
            }
            size_t b = e;
            while (b && word(line[b - 1])) {
                b--;
            }
            if (b < e) {
                names.insert(line.substr(b, e - b));
            }
        }
    }
    const std::string suffix = "_" + std::to_string(n);
    std::string out;
    out.reserve(body.size() + 256);
    for (size_t i = 0; i < body.size();) {
        if (!word(body[i])) {
            out += body[i++];
            continue;
        }
        size_t e = i;
        while (e < body.size() && word(body[e])) {
            e++;
        }
        const std::string_view w = body.substr(i, e - i);
        out += w;
        if (names.contains(w)) {
            out += suffix;
        }
        i = e;
    }
    return out;
}

const ShaderModule *PipelineCache::module(const GraphicsPipeline &pipeline)
{
    auto it = shader_modules_.find(pipeline.id);
    if (it != shader_modules_.end()) {
        return &it->second;
    }
    stall::Timer timer{ stall::kModule, stall::Why(pipeline.stall_why), pipeline.id };
    if (auto p = pending_modules_.find(pipeline.id); p != pending_modules_.end()) {
        auto [ins, _] = shader_modules_.emplace(pipeline.id, p->second.get());
        pending_modules_.erase(p);
        return &ins->second;
    }
    auto [ins, _] = shader_modules_.emplace(pipeline.id, compile_module(pipeline));
    return &ins->second;
}

bool PipelineCache::skip_uncompiled()
{
    return setting_on(SET_SKIP_UNCOMPILED);
}

void PipelineCache::compile_async(std::function<void()> job, std::shared_future<ShaderModule> after)
{
    {
        std::lock_guard lock(compile_mutex_);
        if (compilers_.empty()) {
            /* As many as Metal compiles at once (shouldMaximizeConcurrentCompilation), up to the cores. */
            unsigned n = 2;
            if ([device_ respondsToSelector:@selector(maximumConcurrentCompilationTaskCount)]) {
                n = std::clamp(unsigned(device_.maximumConcurrentCompilationTaskCount), 2u,
                               std::max(2u, std::thread::hardware_concurrency()));
            }
            for (unsigned i = 0; i < n; i++) {
                compilers_.emplace_back([this] { compile_loop(); });
            }
        }
        compile_jobs_.push_back({ std::move(job), std::move(after) });
    }
    compile_cv_.notify_one();
}

void PipelineCache::compile_loop()
{
    pthread_setname_np("gpu-compile");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock lock(compile_mutex_);
            auto next = compile_jobs_.end();
            compile_cv_.wait(lock, [&] {
                next = std::find_if(compile_jobs_.begin(), compile_jobs_.end(),
                                    [](const CompileJob &j) { return j.runnable(); });
                return next != compile_jobs_.end() || (compile_stop_ && compile_jobs_.empty());
            });
            if (next == compile_jobs_.end()) {
                return;
            }
            job = std::move(next->fn);
            compile_jobs_.erase(next);
        }
        @autoreleasepool {
            job();
        }
    }
}

const ShaderModule *PipelineCache::ready_module(const GraphicsPipeline &pipeline)
{
    if (auto it = shader_modules_.find(pipeline.id); it != shader_modules_.end()) {
        return &it->second;
    }
    auto p = pending_modules_.find(pipeline.id);
    if (p == pending_modules_.end() || p->second.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return nullptr;
    }
    auto it = shader_modules_.emplace(pipeline.id, p->second.get()).first;
    pending_modules_.erase(p);
    return &it->second;
}

std::shared_future<ShaderModule> PipelineCache::module_async(const GraphicsPipeline &pipeline)
{
    auto p = pending_modules_.find(pipeline.id);
    if (p == pending_modules_.end()) {
        auto req = std::make_shared<ModuleRequest>();
        req->programs.id = pipeline.id; /* what compile_module reads, not the translation's info */
        req->programs.present = pipeline.present;
        req->programs.msl[0] = pipeline.msl[0];
        req->programs.msl[4] = pipeline.msl[4];
        p = pending_modules_.emplace(pipeline.id, req->done.get_future().share()).first;
        {
            std::lock_guard lock(compile_mutex_);
            module_requests_.push_back(req);
        }
        compile_async([this, req] { compile_requests(req); });
    }
    return p->second;
}

void PipelineCache::compile_requests(const std::shared_ptr<ModuleRequest> &first)
{
    std::vector<std::shared_ptr<ModuleRequest>> batch;
    {
        std::lock_guard lock(compile_mutex_);
        if (first->taken) {
            return;
        }
        const size_t threads = std::max<size_t>(compilers_.size(), 1);
        const size_t share = std::clamp<size_t>((module_requests_.size() + threads - 1) / threads, 1, 8);
        first->taken = true;
        batch.push_back(first);
        for (auto it = module_requests_.begin(); it != module_requests_.end();) {
            if (*it == first) {
                it = module_requests_.erase(it);
            } else if (batch.size() < share && !(*it)->taken) {
                (*it)->taken = true;
                batch.push_back(*it);
                it = module_requests_.erase(it);
            } else {
                ++it;
            }
        }
    }
    std::vector<const GraphicsPipeline *> programs;
    for (const auto &r : batch) {
        programs.push_back(&r->programs);
    }
    std::vector<ShaderModule> mods = compile_modules(programs);
    {
        std::lock_guard lock(compile_mutex_); /* (a waiting thread sees them made, or is woken) */
        for (size_t i = 0; i < batch.size(); i++) {
            batch[i]->done.set_value(mods[i]);
        }
    }
    compile_cv_.notify_all();
}

uint64_t PipelineCache::desc_key(const PipelineDesc &d)
{
    uint64_t key = hash_bytes(&d, offsetof(PipelineDesc, layouts));
    if (!d.vertex_layout) {
        return key;
    }
    for (uint32_t i = 0; i < 31; i++) {
        if (d.layouts[i].set) {
            const PipelineDesc::Layout l = d.layouts[i];
            key = hash_bytes(&l, sizeof(l), key ^ i);
        }
    }
    for (uint32_t i = 0; i < 32; i++) {
        if (d.attributes[i].format != MTLVertexFormatInvalid) {
            const PipelineDesc::Attribute a = d.attributes[i];
            key = hash_bytes(&a, sizeof(a), key ^ (i << 8));
        }
    }
    return key;
}

MTLVertexDescriptor *PipelineCache::vertex_descriptor(const PipelineDesc &d)
{
    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
    for (uint32_t i = 0; i < 31; i++) {
        if (d.layouts[i].set) {
            v.layouts[i].stride = d.layouts[i].stride;
            v.layouts[i].stepFunction = MTLVertexStepFunction(d.layouts[i].step);
            v.layouts[i].stepRate = d.layouts[i].rate;
        }
    }
    for (uint32_t i = 0; i < 32; i++) {
        if (d.attributes[i].format != MTLVertexFormatInvalid) {
            v.attributes[i].format = MTLVertexFormat(d.attributes[i].format);
            v.attributes[i].offset = d.attributes[i].offset;
            v.attributes[i].bufferIndex = d.attributes[i].buffer;
        }
    }
    return v;
}

id<MTLFunction> PipelineCache::vertex_function_of(const ShaderModule &m, const PipelineDesc &d)
{
    switch (d.vertex_function & 0xff) {
    case 0:
        return m.vs;
    case 1:
        return m.gs_vs;
    case 2:
    case 3:
        return m.tes;
    default:
        return nil;
    }
}

/*
 * Two faults of Metal (measured on an M1 Max, macOS 15; tests/gpu/discarded_pixels.cc), both in pipelines where no
 * target written blends or is read by the program:
 * - Pixels a fragment program leaves out (discard_fragment, a sample mask, alpha to coverage) are drawn into every
 *   target in many that write a part of a target's channels and have targets of more than 16 channels in all, written
 *   or not.
 * - With four samples (not two), where a pixel is covered in part, an RGB10A2 target loses the channels its mask
 *   leaves out, and an RG11B10 one that is not written in full gets anything.
 * So one written target is read there, which gets the same: it blends with factors one and zero (@blended, a mask of
 * targets), exact where 0 times what it holds is 0, as unorm is; without a unorm one, the program reads it (@kept).
 * With several samples a program that reads runs once for each, so a float or snorm target blends there (not exact
 * over a NaN or an infinity, of -0, or of R32F's denormals); if all written are integer ones, both faults stay. The
 * blend helps only with MTLMathModeSafe: else Metal drops it. It and the read make Metal draw what later triangles
 * hide, so only the pipelines above have them (@leaves_out: whether the program may leave pixels out).
 */
struct ReadTargets {
    uint32_t blended = 0;
    uint32_t kept = kNumRenderTargets;
};
static ReadTargets read_targets(const PipelineDesc &d, bool leaves_out)
{
    ReadTargets read;
    const bool samples = (d.multisample & 0xff) != 0, four = (d.multisample & 0xff) == 3;
    int channels = 0;
    bool partly = false, loses = false, blends = false;
    uint32_t unorm = kNumRenderTargets, blendable = kNumRenderTargets, any = kNumRenderTargets;
    for (uint32_t i = kNumRenderTargets; i-- > 0;) {
        const MTLPixelFormat f = MTLPixelFormat(d.color_format[i]);
        const MTLColorWriteMask stored = stored_channels(f), mask = d.color[i].write_mask & stored;
        channels += std::popcount(uint32_t(stored));
        if (mask != stored) {
            partly |= mask != 0;
            loses |= four && (f == MTLPixelFormatRG11B10Float ||
                              (mask && (f == MTLPixelFormatRGB10A2Unorm || f == MTLPixelFormatBGR10A2Unorm)));
        }
        if (!mask) {
            continue;
        }
        blends |= d.color[i].blend != 0;
        any = i;
        if (stores_unorm(f)) unorm = i;
        if (!stores_integers(f)) blendable = i;
    }
    if (blends || !(loses || (leaves_out && partly && channels > 16))) {
        return read;
    }
    if (unorm < kNumRenderTargets) {
        read.blended = 1u << unorm;
    } else if (!samples) {
        read.kept = any;
    } else if (blendable < kNumRenderTargets) {
        read.blended = 1u << blendable;
    }
    return read;
}

/* Whether @fs may leave pixels out: then it can keep a target (EmitContext::LeavesPixelsOut). */
static bool leaves_pixels_out(const FragmentFunction &fs)
{
    return fs.fn.functionConstantsDictionary[@"swvm_kept_target"] != nil;
}

id<MTLFunction> PipelineCache::specialized(const FragmentFunction &fs, const PipelineDesc &d, uint32_t kept)
{
    if (!fs.lib || !fs.fn.functionConstantsDictionary.count) { /* (one without colour outputs has none) */
        return [fs.fn retain];
    }
    MTLFunctionConstantValues *values = [[MTLFunctionConstantValues alloc] init];
    [values setConstantValue:&d.unorm_kinds
                        type:MTLDataTypeUInt
                     atIndex:Shader::Backend::MSL::kUnormKindsConstant];
    [values setConstantValue:&kept type:MTLDataTypeUInt atIndex:Shader::Backend::MSL::kKeptTargetConstant];
    NSError *err = nil;
    id<MTLFunction> fn = [fs.lib newFunctionWithName:fs.fn.name constantValues:values error:&err];
    [values release];
    if (!fn) {
        log_once_locked("gpu: metal: fs of %" PRIx64 " for unorm kinds %x failed: %s", d.pipeline_id, d.unorm_kinds,
                        err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return fn;
}

id<MTLRenderPipelineState> PipelineCache::make_pipeline_state(const PipelineDesc &d, id<MTLFunction> vs_fn,
                                                              const FragmentFunction &fs)
{
    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vs_fn;
    /*
     * Not rasterized: a capture (VertexCapture::kOnly, no fragments) returns nothing; a draw so (its
     * vertex function returning its output, which Metal must then rasterize) has no fragment function, in a pass
     * of no attachment (draw()).
     */
    const bool discard = d.fragment && !d.rasterize;
    desc.vertexDescriptor = d.vertex_layout ? vertex_descriptor(d) : nil;
    if ((d.vertex_function & 0xff) == 4) {
        desc.inputPrimitiveTopology = MTLPrimitiveTopologyClass((d.vertex_function >> 8) & 3);
    }
    if ((d.vertex_function & 0xff) == 2) {
        desc.tessellationPartitionMode = MTLTessellationPartitionMode((d.vertex_function >> 8) & 3);
        desc.tessellationOutputWindingOrder = MTLWinding((d.vertex_function >> 10) & 1);
        desc.tessellationFactorStepFunction = MTLTessellationFactorStepFunction((d.vertex_function >> 12) & 3);
        desc.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
        desc.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeNone;
        desc.maxTessellationFactor = 64;
    }
    desc.rasterizationEnabled = d.rasterize != 0 || discard;
    desc.depthAttachmentPixelFormat = MTLPixelFormat(d.depth_format);
    desc.stencilAttachmentPixelFormat = MTLPixelFormat(d.stencil_format);
    desc.rasterSampleCount = (d.multisample & 0xff) + 1;
    desc.alphaToCoverageEnabled = (d.multisample >> 8) & 1;
    desc.alphaToOneEnabled = (d.multisample >> 9) & 1;
    const ReadTargets read = d.fragment ? read_targets(d, leaves_pixels_out(fs)) : ReadTargets{};
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        if (d.color_format[i] == MTLPixelFormatInvalid) {
            continue;
        }
        const PipelineDesc::Color &c = d.color[i];
        MTLRenderPipelineColorAttachmentDescriptor *att = desc.colorAttachments[i];
        att.pixelFormat = MTLPixelFormat(d.color_format[i]);
        att.writeMask = MTLColorWriteMask(c.write_mask);
        if (c.blend) {
            att.blendingEnabled = YES;
            att.rgbBlendOperation = MTLBlendOperation(c.rgb_op);
            att.sourceRGBBlendFactor = MTLBlendFactor(c.rgb_src);
            att.destinationRGBBlendFactor = MTLBlendFactor(c.rgb_dst);
            att.alphaBlendOperation = MTLBlendOperation(c.alpha_op);
            att.sourceAlphaBlendFactor = MTLBlendFactor(c.alpha_src);
            att.destinationAlphaBlendFactor = MTLBlendFactor(c.alpha_dst);
        } else if ((read.blended >> i) & 1) {
            att.blendingEnabled = YES; /* (adding, with factors one and zero) */
        }
    }

    NSError *err = nil;
    id<MTLRenderPipelineState> pso = nil;
    {
        stall::WorkTimer timer{ stall::kPipeline };
        const bool fragments = fs && !discard;
        id<MTLFunction> fn = fragments ? specialized(fs, d, read.kept) : nil;
        if (fn || !fragments) {
            desc.fragmentFunction = fn;
            pso = [device_ newRenderPipelineStateWithDescriptor:desc error:&err];
        }
        [fn release];
    }
    [desc release];
    if (!pso) {
        char formats[96] = "";
        for (uint32_t i = 0, n = 0; i < kNumRenderTargets; i++) {
            n += snprintf(formats + n, sizeof formats - n, " %u", d.color_format[i]);
        }
        log_once_locked("gpu: metal: pipeline state failed (formats%s, depth %u): %s", formats, d.depth_format,
                        err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

id<MTLRenderPipelineState> PipelineCache::render_pipeline(const PipelineDesc &d, id<MTLFunction> vs_fn,
                                                          const FragmentFunction &fs, stall::Why why)
{
    /* The state of the same description as the last found (most draws'): no key hashed, no lookup. */
    if (last_pipeline_ && std::memcmp(&d, &last_pipeline_desc_, sizeof(d)) == 0) {
        return last_pipeline_;
    }
    const uint64_t key = desc_key(d);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) {
        if (it->second) {
            last_pipeline_desc_ = d;
            last_pipeline_ = it->second;
        }
        return it->second;
    }
    stall::Timer timer{ stall::kPipeline, why, key };
    if (auto p = pending_pipelines_.find(key); p != pending_pipelines_.end()) {
        id<MTLRenderPipelineState> pso = p->second.get();
        pending_pipelines_.erase(p);
        last_pipeline_ = nil;
        return pipelines_[key] = pso;
    }
    id<MTLRenderPipelineState> pso = make_pipeline_state(d, vs_fn, fs);
    last_pipeline_ = nil;
    pipelines_[key] = pso;
    if (pso && d.fragment < 2) { /* not the counting variants (made when asked for) */
        const uint8_t *p = reinterpret_cast<const uint8_t *>(&d);
        std::lock_guard lock(states_mutex_);
        new_states_.emplace_back(p, p + sizeof(d));
        any_states_.store(true, std::memory_order_release);
    }
    return pso;
}

bool PipelineCache::ready_render_pipeline(const PipelineDesc &d, id<MTLRenderPipelineState> &pso)
{
    const uint64_t key = desc_key(d);
    if (auto it = pipelines_.find(key); it != pipelines_.end()) {
        pso = it->second;
        return true;
    }
    auto p = pending_pipelines_.find(key);
    if (p == pending_pipelines_.end() || p->second.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return false;
    }
    last_pipeline_ = nil;
    pso = pipelines_[key] = p->second.get();
    pending_pipelines_.erase(p);
    return true;
}

std::shared_future<id<MTLRenderPipelineState>> PipelineCache::render_pipeline_async(const PipelineDesc &d,
                                                                                    std::shared_future<ShaderModule> mod)
{
    const uint64_t key = desc_key(d);
    auto p = pending_pipelines_.find(key);
    if (p == pending_pipelines_.end()) {
        auto job = std::make_shared<std::packaged_task<id<MTLRenderPipelineState>()>>([this, d, mod] {
            const ShaderModule &m = mod.get();
            if (!m.vs || !m.fs) {
                return id<MTLRenderPipelineState>(nil);
            }
            id<MTLRenderPipelineState> pso = make_pipeline_state(d, m.vs, m.fragment());
            if (pso && d.fragment < 2) {
                const uint8_t *b = reinterpret_cast<const uint8_t *>(&d);
                std::lock_guard lock(states_mutex_);
                new_states_.emplace_back(b, b + sizeof(d));
                any_states_.store(true, std::memory_order_release);
            }
            return pso;
        });
        p = pending_pipelines_.emplace(key, job->get_future().share()).first;
        compile_async([job] { (*job)(); }, mod);
    }
    return p->second;
}

void PipelineCache::settle_compiles()
{
    for (auto &[id, f] : pending_modules_) {
        shader_modules_.emplace(id, f.get());
    }
    pending_modules_.clear();
    for (auto &[key, f] : pending_pipelines_) {
        pipelines_.emplace(key, f.get());
    }
    pending_pipelines_.clear();
}

bool PipelineCache::take_states(std::vector<std::vector<uint8_t>> &states)
{
    if (!any_states_.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard lock(states_mutex_);
    states.swap(new_states_);
    new_states_.clear();
    any_states_.store(false, std::memory_order_relaxed);
    return true;
}

void PipelineCache::prepare_modules(const std::vector<const GraphicsPipeline *> &pipelines)
{
    settle_compiles();
    /* The programs, on as many threads as Grand Central Dispatch gives. */
    std::vector<const GraphicsPipeline *> todo;
    for (const GraphicsPipeline *p : pipelines) {
        if (!shader_modules_.count(p->id)) {
            todo.push_back(p);
        }
    }
    std::sort(todo.begin(), todo.end(), [](auto *a, auto *b) { return a->id < b->id; });
    todo.erase(std::unique(todo.begin(), todo.end(), [](auto *a, auto *b) { return a->id == b->id; }), todo.end());
    /* Those of a vertex and a fragment program eight at a time (compile_modules), others alone. */
    std::stable_partition(todo.begin(), todo.end(), [](const GraphicsPipeline *p) {
        return !p->present[1] && !p->present[2] && !p->present[3];
    });
    const size_t plain = std::count_if(todo.begin(), todo.end(), [](const GraphicsPipeline *p) {
        return !p->present[1] && !p->present[2] && !p->present[3];
    });
    std::vector<std::pair<size_t, size_t>> batches;
    for (size_t i = 0; i < todo.size();) {
        const size_t n = i < plain ? std::min<size_t>(8, plain - i) : 1;
        batches.emplace_back(i, n);
        i += n;
    }
    std::vector<ShaderModule> modules(todo.size());
    ShaderModule *module = modules.data();
    const GraphicsPipeline *const *of = todo.data();
    const std::pair<size_t, size_t> *batch = batches.data();
    dispatch_apply(batches.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
        const auto [first, n] = batch[b];
        std::vector<ShaderModule> made = compile_modules(std::vector<const GraphicsPipeline *>(of + first,
                                                                                               of + first + n));
        std::copy(made.begin(), made.end(), module + first);
    });
    for (size_t i = 0; i < todo.size(); i++) {
        shader_modules_.emplace(todo[i]->id, modules[i]);
    }
}

void PipelineCache::prepare_states(const std::vector<std::vector<uint8_t>> &states, std::vector<bool> &used,
                                   const std::unordered_map<uint64_t, id<MTLFunction>> &layered_vertices)
{
    /* The pipeline states of the programs there are. */
    struct Job {
        PipelineDesc d;
        id<MTLFunction> vs;
        FragmentFunction fs;
        id<MTLRenderPipelineState> pso;
    };
    std::vector<Job> jobs;
    std::set<uint64_t> keys;
    for (size_t i = 0; i < states.size(); i++) {
        used[i] = false;
        if (states[i].size() != sizeof(PipelineDesc)) {
            continue;
        }
        Job j{};
        std::memcpy(&j.d, states[i].data(), sizeof(PipelineDesc));
        auto m = shader_modules_.find(j.d.pipeline_id);
        if (j.d.version != kPipelineDescVersion || m == shader_modules_.end() || j.d.fragment >= 2) {
            continue;
        }
        if ((j.d.vertex_function & 0xff) == 4) {
            auto l = layered_vertices.find(j.d.pipeline_id);
            j.vs = l != layered_vertices.end() ? l->second : nil;
        } else {
            j.vs = vertex_function_of(m->second, j.d);
        }
        j.fs = j.d.fragment ? m->second.fragment() : FragmentFunction{};
        if (!j.vs || (j.d.fragment && !j.fs)) {
            continue;
        }
        used[i] = true;
        const uint64_t key = desc_key(j.d);
        if (!pipelines_.count(key) && keys.insert(key).second) {
            jobs.push_back(j);
        }
    }
    Job *job = jobs.data();
    dispatch_apply(jobs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        job[i].pso = make_pipeline_state(job[i].d, job[i].vs, job[i].fs);
    });
    for (const Job &j : jobs) {
        last_pipeline_ = nil;
        pipelines_[desc_key(j.d)] = j.pso;
    }
}

} // namespace tegra_gpu::metal::impl
