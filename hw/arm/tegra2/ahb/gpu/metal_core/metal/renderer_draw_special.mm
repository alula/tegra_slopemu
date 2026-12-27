/*
 * Tegra X1 GM20B GPU core: Metal renderer. Draws of special kinds: transform feedback of geometry
 * programs, layered passes, counting fragment functions, predicated draws.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

void MetalRenderer::stream_out_geometry(DrawInput &in, const Shader::Backend::MSL::CaptureLayout &layout,
                                        uint32_t regions, size_t per_region, id<MTLBuffer> out, id<MTLBuffer> indices)
{
    namespace MSL = Shader::Backend::MSL;
    const auto topology = in.pipeline->gs_output_topology;
    const uint32_t vpp = topology == Shader::OutputTopology::PointList   ? 1
                         : topology == Shader::OutputTopology::LineStrip ? 2
                                                                         : 3;
    const auto *v = static_cast<const float *>([out contents]);
    const auto *ix = static_cast<const uint32_t *>([indices contents]);
    std::array<std::vector<uint32_t>, 4> lists;
    std::array<size_t, 4> strips{};
    const auto add = [&](uint32_t stream, const std::array<uint32_t, 3> &last) {
        std::vector<uint32_t> &list = lists[stream];
        const size_t strip = ++strips[stream];
        if (strip < vpp) {
            return;
        }
        if (vpp == 1) {
            list.push_back(last[0]);
        } else if (vpp == 2) {
            list.insert(list.end(), { last[1], last[0] });
        } else if ((strip - 3) & 1) {
            list.insert(list.end(), { last[1], last[2], last[0] });
        } else {
            list.insert(list.end(), { last[2], last[1], last[0] });
        }
    };
    const size_t streamed = in.pipeline->gs_streams ? 2 : 1;
    for (size_t half = 0; half < streamed; half++) {
        for (size_t r = 0; r < regions; r++) {
            const uint32_t *i = ix + (half * regions + r) * per_region;
            strips = {};
            /* The last three vertices of each stream's strip, newest first. */
            std::array<std::array<uint32_t, 3>, 4> last{};
            for (size_t k = 0; k < per_region; k++) {
                uint32_t stream = 0, index = i[k];
                if (index == kRestartElement) {
                    if (!half) {
                        strips[0] = 0;
                    }
                    continue;
                }
                if (half) {
                    stream = (index >> MSL::kGsStreamShift) & 3;
                    if (index & MSL::kGsStreamEnd) {
                        strips[stream] = 0;
                        continue;
                    }
                    index &= (1u << MSL::kGsStreamShift) - 1;
                }
                last[stream] = { index, last[stream][0], last[stream][1] };
                add(stream, last[stream]);
            }
        }
    }
    for (uint32_t s = 0; s < 4; s++) {
        const std::vector<uint32_t> &list = lists[s];
        if (s && list.empty()) {
            continue;
        }
        stream_out(
            in, layout, vpp, list.size() / vpp,
            [&](size_t p, uint32_t k) { return v + size_t(list[p * vpp + k]) * layout.words; }, s);
    }
}

FragmentFunction MetalRenderer::fragment_variant(const GraphicsPipeline &pipeline, uint32_t how)
{
    auto [it, made] = fragment_variants_.try_emplace({ pipeline.id, how });
    if (made) {
        stall::Timer timer{ stall::kModule, stall_why_, pipeline.id };
        MTLCompileOptions *options = [pipelines_.game_shader_options() copy];
        NSMutableDictionary<NSString *, NSObject *> *macros = [NSMutableDictionary dictionary];
        if (how & (kCounting | kCountingEarly)) {
            macros[@"SWVM_COUNT_FRAGMENTS"] = @1;
        }
        if (how & kCountingEarly) {
            macros[@"SWVM_EARLY_ALLOWED"] = @1;
        }
        if (how & kNoDepth) {
            macros[@"SWVM_NO_DEPTH"] = @1;
        }
        if (how & kNotRun) {
            macros[@"SWVM_NOT_RUN"] = @1;
        }
        options.preprocessorMacros = macros;
        NSError *err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:pipeline.msl[4].c_str()]
                                                   options:options
                                                     error:&err];
        [options release];
        it->second = { lib ? [lib newFunctionWithName:@"main0"] : nil, lib };
        if (!it->second) {
            core_.log_once("gpu: metal: fs (variant %u) compile failed for %" PRIx64 ": %s", how, pipeline.id,
                           err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }
    return it->second;
}

bool MetalRenderer::leave_out_depth(DrawInput &in, DrawPlan &dp)
{
    if (dp.depth_fmt != MTLPixelFormatInvalid || !(*in.regs)[kRasterizeEnable] ||
        !in.pipeline->writes_depth) {
        return true;
    }
    const uint32_t how = dp.fragment_kind == 9 ? kNotRun : dp.fragment_kind == 3 ? kCountingEarly
                         : dp.fragment_kind == 2 ? kCounting : 0;
    const FragmentFunction f = fragment_variant(*in.pipeline, how | kNoDepth);
    if (!f) {
        return true;
    }
    dp.fs = f;
    dp.fragment_kind += 5;
    if (dp.deferred) { /* (made now: the compile threads know only the program's own functions) */
        dp.deferred = false;
        dp.mod_async = {};
        dp.mod = pipelines_.module(*in.pipeline);
    }
    return dp.mod && dp.mod->vs;
}

id<MTLFunction> MetalRenderer::count_only_fragment()
{
    if (!count_only_tried_) {
        count_only_tried_ = true;
        const std::string source = std::format(
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "[[early_fragment_tests]] fragment void swvm_count_only(float4 p [[position]],"
            " constant ulong *state [[buffer({})]]) {{\n"
            "    if (!simd_is_helper_thread()) {{\n"
            "        device atomic_uint *c = reinterpret_cast<device atomic_uint *>(state[{}]);\n"
            "        if (atomic_fetch_add_explicit(c, 1u, memory_order_relaxed) == 0xffffffffu)\n"
            "            atomic_fetch_add_explicit(c + 1, 1u, memory_order_relaxed);\n"
            "    }}\n"
            "    discard_fragment();\n"
            "}}\n",
            Shader::Backend::MSL::kStateBufferIndex, offsetof(MslDrawState, fragment_counter) / 8);
        NSError *err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                                   options:pipelines_.game_shader_options()
                                                     error:&err];
        count_only_fragment_ = lib ? [lib newFunctionWithName:@"swvm_count_only"] : nil;
        [lib release];
        if (!count_only_fragment_) {
            core_.log_once("gpu: metal: PS_INVOCATIONS prepass function failed: %s",
                           err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }
    return count_only_fragment_;
}

id<MTLFunction> MetalRenderer::tile_count_fragment()
{
    if (!tile_count_tried_) {
        tile_count_tried_ = true;
        const char *source =
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "[[early_fragment_tests]] fragment void swvm_count_tiles(float4 p [[position]],"
            " device uint *map [[buffer(0)]]) {\n"
            "    const uint2 t = uint2(p.xy) / 8u;\n"
            "    const uint i = t.y * map[2] + t.x, bit = 1u << (i & 31u);\n"
            "    device atomic_uint *word = reinterpret_cast<device atomic_uint *>(map + 4u + (i >> 5));\n"
            "    if ((atomic_fetch_or_explicit(word, bit, memory_order_relaxed) & bit) == 0u) {\n"
            "        device atomic_uint *c = reinterpret_cast<device atomic_uint *>(as_type<ulong>(uint2(map[0], map[1])));\n"
            "        if (atomic_fetch_add_explicit(c, 1u, memory_order_relaxed) == 0xffffffffu)\n"
            "            atomic_fetch_add_explicit(c + 1, 1u, memory_order_relaxed);\n"
            "    }\n"
            "    discard_fragment();\n"
            "}\n";
        NSError *err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:@(source) options:pipelines_.game_shader_options()
                                                     error:&err];
        tile_count_fragment_ = lib ? [lib newFunctionWithName:@"swvm_count_tiles"] : nil;
        [lib release];
        if (!tile_count_fragment_) {
            core_.log_once("gpu: metal: ZCULL_STATS0 prepass function failed: %s",
                           err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        MTLDepthStencilDescriptor *desc = [[MTLDepthStencilDescriptor alloc] init];
        desc.depthCompareFunction = MTLCompareFunctionAlways;
        desc.depthWriteEnabled = NO;
        no_tests_ = [device_ newDepthStencilStateWithDescriptor:desc];
        [desc release];
    }
    return tile_count_fragment_;
}

const Target *MetalRenderer::layered_draw(const DrawInput &in, MTLPrimitiveType prim,
                                          bool points_by_face_draw)
{
    const EngineRegs &r = *in.regs;
    if (target_cache_.layer_arrays_.empty() || !in.pipeline || in.pipeline->present[1] ||
        in.pipeline->present[2] || in.pipeline->present[3] || in.stream_out || in.pipeline->points_by_face ||
        points_by_face_draw ||
        as_points_ || !in.images.empty() || r[kRasterizeEnable] == 0 ||
        (prim != MTLPrimitiveTypeTriangle && prim != MTLPrimitiveTypeTriangleStrip) ||
        r[kPolygonModeFront] == 0x1b00 || r[kPolygonModeFront + 1] == 0x1b00 ||
        in.pipeline->info[0].stores[Shader::IR::Attribute::Layer] ||
        (in.depth_target.key && (r[kDepthTestEnable] || r[kStencilEnable] || in.pipeline->depth_bounds)) ||
        pass_samples(in) != 1) {
        return nullptr;
    }
    const Target *found = nullptr;
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        if (!in.targets[i].id) {
            continue;
        }
        auto it = target_cache_.targets_.find(in.targets[i].id);
        if (found || it == target_cache_.targets_.end() || !it->second.texture || !it->second.array) {
            return nullptr;
        }
        found = &it->second;
    }
    return found && found->run && !joins_run(in, *found) ? nullptr : found;
}

bool MetalRenderer::joins_run(const DrawInput &in, const Target &target)
{
    /* On in the pass its layer alone is attached to (of a draw before, for one of the reasons here). */
    for (uint32_t i = 0; i < kNumRenderTargets && pass_open_; i++) {
        if (pass_color_[i] == target.texture && !pass_color_array_[i]) {
            return false;
        }
    }
    /* Cleared just before: the clear is its pass's load (EncCtx::render_pass), which a layered one has for all. */
    if (!pass_open_ && target.cleared == pass_serial_) {
        return false;
    }
    /* What layered draws go without: the last vertex provoking (DrawPlan::provoking), counts of fragments and tiles. */
    const Topology topology = in.call.topology;
    if ((in.pipeline->flat_generics && (((*in.regs)[kProvokingVertexLast] & 1) || topology == Topology::TriangleFan ||
                                        topology == Topology::QuadStrip)) ||
        queries_.counting(Counter::kFragmentInvocations) || queries_.counting(Counter::kZcullTiles)) {
        return false;
    }
    /* Drawn from one of its run: the array cannot be both. */
    for (const TextureData &t : in.textures) {
        const auto it = t.target ? target_cache_.targets_.find(t.target) : target_cache_.targets_.end();
        if (it != target_cache_.targets_.end() && it->second.array == target.array) {
            return false;
        }
    }
    return true;
}

id<MTLFunction> MetalRenderer::layered_vertex(const GraphicsPipeline &pipeline)
{
    auto [it, made] = layered_vertices_.try_emplace(pipeline.id, nil);
    if (made) {
        stall::Timer timer{ stall::kModule, stall_why_, pipeline.id };
        it->second = compile_layered_vertex(pipeline);
    }
    return it->second;
}

id<MTLFunction> MetalRenderer::compile_layered_vertex(const GraphicsPipeline &pipeline)
{
    stall::WorkTimer work{ stall::kModule };
    MTLCompileOptions *options = [pipelines_.game_shader_options() copy];
    options.preprocessorMacros = @{ @"SWVM_RT_LAYER" : @1 };
    NSError *err = nil;
    id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:pipeline.msl[0].c_str()]
                                               options:options
                                                 error:&err];
    [options release];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"main0"] : nil;
    [lib release];
    if (!fn) {
        log_once_locked("gpu: metal: vs (layered) compile failed for %" PRIx64 ": %s", pipeline.id,
                        err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return fn;
}

bool MetalRenderer::predicated(DrawOp &d, uint64_t pred, const DrawInput &in)
{
    pred = queries_.predicate_of(pred);
    const auto it = queries_.predicates_.find(pred);
    if (d.call == DrawOp::kNone) {
        return true;
    }
    if (it != queries_.predicates_.end() && it->second.block) {
        /* A vertex predicate, of a vertex program that writes nothing (else drawn as its value). */
        const Shader::Info &vs = in.pipeline->info[0];
        const bool writes =
            vs.stores_global_memory ||
            std::any_of(vs.storage_buffers_descriptors.begin(), vs.storage_buffers_descriptors.end(),
                        [](const auto &b) { return b.is_written; }) ||
            std::any_of(vs.image_descriptors.begin(), vs.image_descriptors.end(),
                        [](const auto &b) { return b.is_written; }) ||
            std::any_of(vs.image_buffer_descriptors.begin(), vs.image_buffer_descriptors.end(),
                        [](const auto &b) { return b.is_written; });
        if (writes) {
            return predicate_value(pred);
        }
        Queries::Predicate &p = it->second;
        queries_.counts_ready(p.after);
        counts_in_ = p.after;
        d.dstate.predicate = p.block.gpuAddress;
        d.binds.push_back(Bind::of_buffer(Bind::kVertexUse, 0, p.block, 0));
        for (id<MTLBuffer> b : p.read) {
            d.binds.push_back(Bind::of_buffer(Bind::kVertexUse, 0, b, 0));
        }
        return true;
    }
    if (it == queries_.predicates_.end() || (d.call != DrawOp::kPlain && d.call != DrawOp::kIndexed)) {
        return predicate_value(pred);
    }
    Queries::Predicate &p = it->second;
    queries_.counts_ready(p.after);
    if (!open_ || p.args_batch != batch_ || (p.used + 1) * 20 + 8 > Queries::kPredicateBytes) {
        /* Its value, from the buffer before (recycled with this batch, which reads it, or the next). */
        id<MTLBuffer> from = p.args;
        p.args = pool_.acquire_shared(Queries::kPredicateBytes);
        std::memset([p.args contents], 0, 8);
        p.used = 0;
        ensure_cmd(false);
        p.args_batch = batch_;
        pending_bufs_.push_back(from);
        struct {
            uint32_t condition, copy, slots[2], has_payload[2], payload[2];
            uint64_t base[2];
        } params{};
        params.copy = 1;
        rec([pso = queries_.predicate_pso_, args = p.args, from, params](EncCtx &x) {
            id<MTLComputeCommandEncoder> enc = x.compute();
            [enc setComputePipelineState:pso];
            [enc setBuffer:args offset:0 atIndex:0];
            [enc setBytes:&params length:sizeof(params) atIndex:1];
            [enc setBuffer:from offset:0 atIndex:2];
            [enc setBuffer:from offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        });
    }
    auto *w = static_cast<uint32_t *>([p.args contents]);
    uint32_t *a = w + 2 + 5 * p.used;
    if (d.call == DrawOp::kPlain) {
        const uint32_t args[4] = { uint32_t(d.count), uint32_t(d.instances), uint32_t(d.first),
                                   uint32_t(d.base_instance) };
        std::memcpy(a, args, sizeof(args));
    } else {
        const uint32_t args[5] = { uint32_t(d.count), uint32_t(d.instances), 0, uint32_t(int32_t(d.base_vertex)),
                                   uint32_t(d.base_instance) };
        std::memcpy(a, args, sizeof(args));
    }
    d.args = p.args;
    d.args_offset = 8 + 20 * p.used;
    w[0] = ++p.used;
    return true;
}

/*
 * args: a draw's arguments (@to: Metal's, of a list of the quads' triangles or not) from the count, instances and first
 * vertex the guest's GPU work wrote (@from), of @most vertices from 0 and @instances; or (@words) those @given but for
 * the instances, which are @from.
 * indices: a draw's (@to) from those of @size bytes the guest's GPU work wrote at @at (MetalRenderer::pending_indices).
 * stream_out: a word of a vertex streamed out (MetalRenderer::StreamOutCopy).
 */
static NSString *const kPendingMslSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct Args { uint most, instances, quads, words; uint given[5]; };
kernel void args(device const uint *from [[buffer(0)]], device uint *to [[buffer(1)]], constant Args &p [[buffer(2)]])
{
    if (p.words != 0u) {
        for (uint k = 0u; k < 5u; k++) {
            to[k] = p.given[k];
        }
        to[1] = min(from[0], p.instances);
        return;
    }
    const uint first = min(from[2], p.most);
    const uint count = min(from[0], p.most - first), instances = min(from[1], p.instances);
    to[0] = p.quads != 0u ? count / 4u * 6u : count;
    to[1] = instances;
    to[2] = p.quads != 0u ? 0u : first;
    to[3] = p.quads != 0u ? first : 0u;
    to[4] = 0u;
}
struct Indices { uint at, size, base, most, restart, restart_index; };
kernel void indices(device const uchar *from [[buffer(0)]], device uint *to [[buffer(1)]],
                    constant Indices &p [[buffer(2)]], uint k [[thread_position_in_grid]])
{
    device const uchar *at = from + p.at + k * p.size;
    const uint index = p.size == 4u ? *(device const uint *)at : p.size == 2u ? *(device const ushort *)at : *at;
    to[k] = p.restart != 0u && index == p.restart_index ? 0xffffffffu : min(index + p.base, p.most);
}
struct StreamOut { uint words, vid_count, prims, stride; };
kernel void stream_out(device const uint *captured [[buffer(0)]], device const uint *prims [[buffer(1)]],
                       device uint *to [[buffer(2)]], constant StreamOut &p [[buffer(3)]],
                       constant uint2 *words [[buffer(4)]], uint2 g [[thread_position_in_grid]])
{
    const uint2 word = words[g.x];
    const uint from = (g.y / p.prims * p.vid_count + prims[g.y % p.prims]) * p.words + word.y;
    to[g.y * p.stride + word.x] = word.y == 0xffffffffu ? 0u : captured[from];
}
)";

uint32_t MetalRenderer::most_instances(const DrawInput &in)
{
    if (in.call.args_instances) { /* (its count is known) */
        return DrawCall::instances_within(in.call.count, kMostInstancesTold);
    }
    return in.pipeline->info[0].loads[Shader::IR::Attribute::InstanceId] || writes_memory(in.pipeline->info[4])
               ? kMostInstancesTold : kMostInstances;
}

void MetalRenderer::find_pending(DrawInput &in)
{
    DrawCall &call = in.call;
    /* That read's buffer, null if it is gone, and its batch (0: done): one before this one's, as the kernels run
       then. */
    const auto find = [&](uint64_t ticket, size_t index, uint64_t &batch) {
        AsyncRead *read = nullptr;
        batch = readbacks_.read_buffer(ticket, index, read) ? read->batch : 0;
        id<MTLBuffer> buf = readbacks_.claimed(ticket, index);
        if (batch >= batch_) {
            flush_cmd(false);
        }
        if (!buf) {
            core_.log_once("gpu: metal: a draw's claimed arguments or indices gone");
        }
        return buf;
    };
    uint64_t batch;
    /* (Indices only of a draw that is plain: ThreedEngine::claim_indices.) */
    if (call.indices_ticket && !find(call.indices_ticket, call.indices_index, batch)) {
        call.count = 0;
        call.indices_ticket = 0;
    }
    if (call.args_ticket) {
        id<MTLBuffer> buf = find(call.args_ticket, call.args_index, batch);
        if (buf && drawn_plainly(in) && !queries_.counting_primitives()) {
            return;
        }
        uint32_t args[4] = {};
        if (buf) {
            if (batch) {
                wait_batch(batch);
            }
            const auto *at = static_cast<const uint8_t *>([buf contents]) + call.args_offset;
            std::memcpy(call.args_instances ? &args[1] : args, at, call.args_instances ? 4 : sizeof(args));
        }
        if (!call.args_instances) {
            call.first = std::min(args[2], call.count);
            call.count = std::min(args[0], call.count - call.first);
        }
        call.count = args[1] ? call.count : 0;
        call.instance_count = std::clamp(args[1], 1u, most_instances(in));
        call.args_ticket = 0;
    }
}

bool MetalRenderer::pending_kernels()
{
    if (!args_pso_ || !indices_pso_ || !stream_out_pso_) {
        NSError *err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:kPendingMslSource options:nil error:&err];
        const auto pso = [&](NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            id<MTLComputePipelineState> made = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
            [fn release];
            return made;
        };
        args_pso_ = pso(@"args");
        indices_pso_ = pso(@"indices");
        stream_out_pso_ = pso(@"stream_out");
        [lib release];
        if (!args_pso_ || !indices_pso_ || !stream_out_pso_) {
            core_.log_once("gpu: metal: draw arguments' kernels failed: %s",
                           err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
    }
    return true;
}

UmaSlice MetalRenderer::pending_indices(const DrawInput &in)
{
    const DrawCall &call = in.call;
    if (!pending_kernels()) {
        return {};
    }
    const struct {
        uint32_t at, size, base, most, restart, restart_index;
    } params{ uint32_t(call.indices_offset), 1u << std::min(call.index_format, 2u), call.base_vertex,
              call.indices_most, (*in.regs)[kPrimitiveRestartEnable] & 1, (*in.regs)[kPrimitiveRestartIndex] };
    const UmaSlice to = pool_.stage_unset(size_t(call.count) * 4);
    id<MTLBuffer> from = [readbacks_.claimed(call.indices_ticket, call.indices_index) retain];
    pending_slices_.push_back(UmaSlice{ from, 0, 0, true, SIZE_MAX }); /* (released once the GPU is done) */
    rec([pso = indices_pso_, from, to, params, n = call.count](EncCtx &x) {
        id<MTLComputeCommandEncoder> enc = x.before.compute();
        [enc setComputePipelineState:pso];
        [enc setBuffer:from offset:0 atIndex:0];
        [enc setBuffer:to.buffer offset:to.offset atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth, 1, 1)];
    });
    return to;
}

void MetalRenderer::place_stream_out(const DrawInput &in, const DrawPlan &dp, id<MTLBuffer> capture)
{
    if (dp.prims.empty() || !pending_kernels()) {
        return;
    }
    const uint64_t vertices = uint64_t(dp.prims.size()) * in.call.instance_count, before = streamed_vertices_;
    streamed_vertices_ += vertices;
    const UmaSlice prims = pool_.stage_shared(dp.prims.data(), dp.prims.size() * 4);
    pending_slices_.push_back(prims);
    for (const StreamOutData &d : in.stream_out_buffers) {
        if (d.storage < 0 || d.size / d.stride <= before) {
            continue;
        }
        StreamOutCopy c{ capture, dp.ssbo_bufs[d.storage], prims };
        c.offset = in.storage_buffers[d.storage].bound_offset(in.storage_buffers) + before * d.stride;
        c.vertices = std::min(vertices, d.size / d.stride - before);
        c.params = { dp.vs_layout->words, dp.vid_count, uint32_t(dp.prims.size()), d.stride / 4 };
        for (uint32_t w = 0; w < std::min<size_t>(d.attributes.size(), d.stride / 4); w++) {
            if (d.attributes[w] != 0xff) {
                c.words.push_back({ w, uint32_t(dp.vs_layout->Offset(Shader::IR::Attribute(d.attributes[w]))) });
            }
        }
        if (!c.words.empty()) {
            stream_outs_.push_back(std::move(c));
        }
    }
}

void MetalRenderer::draw_indirect(DrawOp &d, const DrawInput &in)
{
    if (d.call == DrawOp::kNone) {
        return;
    }
    if (!pending_kernels()) {
        d.call = DrawOp::kNone;
        return;
    }
    const DrawCall &call = in.call;
    if (args_batch_ != batch_ || args_used_ == kIndirectSlots) {
        args_ = pool_.acquire_shared(kIndirectSlots * 20);
        pending_bufs_.push_back(args_);
        args_batch_ = batch_;
        args_used_ = 0;
    }
    const bool quads = call.topology == Topology::Quads;
    d.args = args_;
    d.args_offset = 20 * args_used_++;
    struct {
        uint32_t most, instances, quads, words, given[5];
    } params{ call.count, most_instances(in), quads, call.args_instances };
    if (call.args_instances) {
        const uint32_t count = uint32_t(d.count), first = uint32_t(d.first), base = uint32_t(d.base_instance);
        const uint32_t plain[5] = { count, 0, first, base },
                       indexed[5] = { count, 0, 0, uint32_t(int32_t(d.base_vertex)), base };
        std::memcpy(params.given, d.call == DrawOp::kPlain ? plain : indexed, sizeof(params.given));
    } else {
        d.call = quads ? DrawOp::kIndexed : DrawOp::kPlain;
        if (quads) {
            d.index_type = MTLIndexTypeUInt32;
            d.buffer = quad_indices();
            d.offset = 0;
        }
    }
    id<MTLBuffer> from = [readbacks_.claimed(call.args_ticket, call.args_index) retain];
    pending_slices_.push_back(UmaSlice{ from, 0, 16, true, SIZE_MAX }); /* (released once the GPU is done) */
    rec([pso = args_pso_, from, at = call.args_offset, to = args_, to_at = d.args_offset, params](EncCtx &x) {
        id<MTLComputeCommandEncoder> enc = x.before.compute();
        [enc setComputePipelineState:pso];
        [enc setBuffer:from offset:at atIndex:0];
        [enc setBuffer:to offset:to_at atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    });
}

} // namespace tegra_gpu::metal::impl
