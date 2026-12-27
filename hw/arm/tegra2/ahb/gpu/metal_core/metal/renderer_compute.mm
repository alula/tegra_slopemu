/*
 * Tegra X1 GM20B GPU core: Metal renderer. Compute dispatches: pipeline states, bindings, encoding.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

id<MTLComputePipelineState> MetalRenderer::compute_pipeline(const ComputePipeline &p)
{
    auto it = compute_pipelines_.find(p.id);
    if (it != compute_pipelines_.end()) {
        return it->second;
    }
    stall::Timer timer{ stall::kCompute, stall::kProgram, p.id };
    std::shared_ptr<ExpectedCompute> expected;
    {
        std::lock_guard lock(expected_mutex_);
        if (auto e = expected_compute_.extract(p.id); !e.empty()) {
            expected = std::move(e.mapped());
        }
    }
    id<MTLComputePipelineState> pso = expected && expected->taken.exchange(true) ? expected->made.get_future().get()
                                                                                  : make_compute_state(p);
    compute_pipelines_.emplace(p.id, pso);
    return pso;
}

void MetalRenderer::expect_compute(const ComputePipeline &pipeline)
{
    auto expected = std::make_shared<ExpectedCompute>();
    expected->program.id = pipeline.id;
    expected->program.code = pipeline.code;
    expected->program.workgroup_size = pipeline.workgroup_size;
    {
        std::lock_guard lock(expected_mutex_);
        if (!known_compute_.insert(pipeline.id).second) {
            return;
        }
        expected_compute_.emplace(pipeline.id, expected);
    }
    pipelines_.compile_async([this, expected] {
        if (!expected->taken.exchange(true)) {
            expected->made.set_value(make_compute_state(expected->program));
        }
    });
}

void MetalRenderer::prepare_compute(const std::vector<const ComputePipeline *> &pipelines)
{
    std::vector<const ComputePipeline *> todo;
    for (const ComputePipeline *p : pipelines) {
        if (!compute_pipelines_.count(p->id)) {
            todo.push_back(p);
        }
    }
    std::sort(todo.begin(), todo.end(), [](auto *a, auto *b) { return a->id < b->id; });
    todo.erase(std::unique(todo.begin(), todo.end(), [](auto *a, auto *b) { return a->id == b->id; }), todo.end());
    {
        std::lock_guard lock(expected_mutex_);
        for (const ComputePipeline *p : todo) {
            known_compute_.insert(p->id);
        }
    }
    std::vector<id<MTLComputePipelineState>> states(todo.size());
    id<MTLComputePipelineState> *state = states.data();
    const ComputePipeline *const *of = todo.data();
    dispatch_apply(todo.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        state[i] = make_compute_state(*of[i]);
    });
    for (size_t i = 0; i < todo.size(); i++) {
        compute_pipelines_.emplace(todo[i]->id, states[i]);
    }
}

id<MTLComputePipelineState> MetalRenderer::make_compute_state(const ComputePipeline &p)
{
    stall::WorkTimer work{ stall::kCompute };
    id<MTLComputePipelineState> pso = nil;
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:p.code.c_str()];
    id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:pipelines_.game_shader_options() error:&err];
    if (!lib) {
        log_once_locked("gpu: metal: cs compile failed for %" PRIx64 ": %s", p.id,
                        err ? [[err localizedDescription] UTF8String] : "unknown");
    } else {
        id<MTLFunction> fn = [lib newFunctionWithName:@"main0"];
        pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
        /*
         * A workgroup larger than the threads the compiler allowed it (register pressure): compiled again
         * for that many (it then spills), as the console runs any workgroup up to 1024 threads.
         */
        const uint64_t threads = uint64_t(p.workgroup_size[0]) * p.workgroup_size[1] * p.workgroup_size[2];
        if (pso && threads > pso.maxTotalThreadsPerThreadgroup && threads <= 1024) {
            MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
            desc.computeFunction = fn;
            desc.maxTotalThreadsPerThreadgroup = NSUInteger(threads);
            id<MTLComputePipelineState> sized = [device_ newComputePipelineStateWithDescriptor:desc
                                                                                        options:MTLPipelineOptionNone
                                                                                     reflection:nil
                                                                                          error:&err];
            [desc release];
            if (sized && sized.maxTotalThreadsPerThreadgroup >= threads) {
                log_once_locked("gpu: metal: compute workgroup of %llu threads past the %lu allowed: compiled for it",
                                (unsigned long long)threads, (unsigned long)pso.maxTotalThreadsPerThreadgroup);
                [pso release];
                pso = sized;
            } else {
                [sized release];
            }
        }
        [fn release];
        [lib release];
        if (!pso) {
            log_once_locked("gpu: metal: cs pso failed for %" PRIx64 ": %s", p.id,
                            err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }
    return pso;
}

bool MetalRenderer::dispatch(ComputeInput &in)
{
    @autoreleasepool {
        draw_serial_++;
        run_marker_ = std::max(run_marker_, in.kept_marker);
        DrawnStamp drawn_stamp{ *this };
        apply_uniforms(in); /* dispatched or not */
        struct ClaimsScope {
            MetalRenderer *r;
            const ComputeInput &in;
            ~ClaimsScope()
            {
                r->drawing_regions_.clear();
                r->drawing_mirrors_.clear();
                r->drawing_reads_.clear();
                if (in.written_ticket) {
                    r->readbacks_.name_written(in.storage_buffers, in.written_ticket);
                }
                r->readbacks_.drop_claims(in.serial);
            }
        } claims_scope{ this, in };
        if (!in.pipeline) {
            return false;
        }
        id<MTLComputePipelineState> pso = compute_pipeline(*in.pipeline);
        if (!pso) {
            return false;
        }
        const std::array<uint32_t, 3> &wg = in.pipeline->workgroup_size;
        if (uint64_t(wg[0]) * wg[1] * wg[2] > pso.maxTotalThreadsPerThreadgroup) {
            core_.log_once("gpu: metal: unimplemented: compute workgroup of %ux%ux%u (at most %lu threads)",
                           wg[0], wg[1], wg[2], (unsigned long)pso.maxTotalThreadsPerThreadgroup);
            return false;
        }

        ensure_cmd();
        texture_cache_.drawing_none();
        if (!target_cache_.open_targets(in.textures, in.images)) {
            return false;
        }
        texture_cache_.prepare_textures(in.textures, in.images);

        std::vector<Bind> binds;
        ComputeStaging st;
        stage_compute(in, binds, st);
        encode_dispatch(in, pso, std::move(binds), st.atomic_copies);
        finish_dispatch(in, st);
        return true;
    }
}

void MetalRenderer::stage_compute(ComputeInput &in, std::vector<Bind> &binds, ComputeStaging &st)
{
    /* The program's own storage buffers: after them, those of its image buffers (ImageData::storage). */
    size_t own = in.storage_buffers.size();
    for (const ImageData &img : in.images) {
        own -= img.storage >= 0;
    }
    for (size_t i = 0; i < in.uniform_ranges.size(); i++) {
        UmaSlice sl = uniform_slice(in, i);
        st.ubo_slices.push_back(sl);
        /* Past 11, after the storage buffers (UniformBufferSlot). */
        const uint32_t index = Shader::Backend::MSL::UniformBufferSlot(
            Shader::Stage::Compute, uint32_t(i),
            Shader::Backend::MSL::StorageSlots(Shader::Stage::Compute, uint32_t(own),
                                               uint32_t(in.uniform_ranges.size())));
        if (index == Shader::Backend::MSL::kNoBufferSlot) {
            continue;
        }
        binds.push_back(sl.buffer ? Bind::of_buffer(Bind::kComputeBuffer, index, sl.buffer, sl.offset)
                                  : Bind::of_buffer(Bind::kComputeBuffer, index, stand_ins_.zero_buf(), 0));
    }
    std::vector<StorageBind> ssbo_binds;
    for (size_t i = 0; i < in.storage_buffers.size(); i++) {
        const StorageBufferData &b = in.storage_buffers[i];
        bool kept = true;
        /* In the memory of one before: its buffer (StorageBufferData::alias). */
        id<MTLBuffer> buf = b.alias >= 0 ? st.ssbo_bufs[b.alias] : storage_buffer(b, kept);
        st.ssbo_bufs.push_back(buf);
        ssbo_binds.push_back({ buf, b.bound_offset(in.storage_buffers) });
        st.ssbo_kept.push_back(kept);
        st.ssbo_written |= b.written && b.bytes();
    }
    storage_binds(binds, Bind::kComputeBuffer, Shader::Stage::Compute, in.uniform_ranges.size(),
                  Shader::Backend::MSL::kStorageBufferBase, std::span(ssbo_binds).first(own));
    const bool coverage_table =
        Shader::Backend::MSL::CoverageTable(uint32_t(coverage_count(in.textures, 0, SIZE_MAX)));
    for (const TextureData &t : in.textures) {
        id<MTLTexture> tex = stand_ins_.texture(t);
        id<MTLSamplerState> samp = stand_ins_.sampler();
        if (t.key) {
            if (id<MTLTexture> found = texture_cache_.texture_of(t)) {
                tex = found;
                samp = samplers_.get(t.tic, t.tsc, t.coverage >= 0);
            }
        }
        binds.push_back(Bind::of_texture(Bind::kComputeTexture, t.unit, tex, samp));
        if (t.coverage >= 0 && !coverage_table) {
            binds.push_back(Bind::of_texture(Bind::kComputeTexture,
                                             Shader::Backend::MSL::kCoverageTextureBase + uint32_t(t.coverage),
                                             coverage_for(tex), nil));
        }
    }
    sampler_table(binds, Bind::kComputeBuffer, in.pipeline->info, in.textures, 0);
    /* Images, at their units; atomics on a texture not made for them, on a copy (copied back). */
    const std::vector<id<MTLTexture>> image_tex =
        texture_cache_.stage_images(in.images, ssbo_binds, st.image_bufs, st.image_temps, &st.atomic_copies);
    for (size_t i = 0; i < in.images.size(); i++) {
        binds.push_back(Bind::of_texture(Bind::kComputeTexture, in.images[i].unit, image_tex[i], nil));
        if (in.images[i].atomic) {
            binds.push_back(atomic_use(Bind::kComputeUse, image_tex[i]));
        }
        st.need_wait |= st.image_bufs[i] && in.images[i].written;
    }
}

void MetalRenderer::encode_dispatch(const ComputeInput &in, id<MTLComputePipelineState> pso, std::vector<Bind> binds,
                                    const std::vector<AtomicCopy> &atomic_copies)
{
    const std::array<uint32_t, 3> &wg = in.pipeline->workgroup_size;
    const MTLSize grid = MTLSizeMake(in.grid[0], in.grid[1], in.grid[2]);
    const MTLSize group = MTLSizeMake(wg[0], wg[1], wg[2]);
    /*
     * Shared memory past Metal's threadgroup memory (MSL::kLargeSharedBufferIndex): a part of a buffer
     * for each threadgroup, the grid dispatched in parts of at most kLargeSharedBytes of them, one after another.
     */
    namespace MSL = Shader::Backend::MSL;
    id<MTLBuffer> smem = nil;
    MTLSize part = grid;
    if (in.pipeline->shared_memory_size > MSL::kMaxThreadgroupMemory) {
        constexpr uint64_t kLargeSharedBytes = 64ull << 20;
        const uint64_t bytes = (uint64_t(in.pipeline->shared_memory_size) + 3) / 4 * 4;
        const uint64_t most = std::max<uint64_t>(kLargeSharedBytes / bytes, 1);
        part.width = std::min<uint64_t>(grid.width, most);
        part.height = std::min<uint64_t>(grid.height, std::max<uint64_t>(most / part.width, 1));
        part.depth = std::min<uint64_t>(grid.depth, std::max<uint64_t>(most / (part.width * part.height), 1));
        smem = pool_.acquire_shared(size_t(bytes * part.width * part.height * part.depth));
        pending_bufs_.push_back(smem);
    }
    rec([pso, binds = std::move(binds), grid, group, part, smem, atomic_copies](EncCtx &x) {
        TextureCache::encode_atomic_copies(x, atomic_copies, false);
        /* In one compute pass with what comes before and after it, in order (PassEncoders). */
        id<MTLComputeCommandEncoder> c = x.compute();
        [c setComputePipelineState:pso];
        encode_binds(c, binds);
        if (!smem) {
            [c dispatchThreadgroups:grid threadsPerThreadgroup:group];
        } else {
            [c setBuffer:smem offset:0 atIndex:MSL::kLargeSharedBufferIndex];
            for (NSUInteger z = 0; z < grid.depth; z += part.depth) {
                for (NSUInteger y = 0; y < grid.height; y += part.height) {
                    for (NSUInteger gx = 0; gx < grid.width; gx += part.width) {
                        const uint32_t chunk[8] = { uint32_t(gx), uint32_t(y), uint32_t(z), 0,
                                                    uint32_t(grid.width), uint32_t(grid.height),
                                                    uint32_t(grid.depth), 0 };
                        [c setBytes:chunk length:sizeof(chunk) atIndex:MSL::kComputeChunkBufferIndex];
                        [c dispatchThreadgroups:MTLSizeMake(std::min(part.width, grid.width - gx),
                                                            std::min(part.height, grid.height - y),
                                                            std::min(part.depth, grid.depth - z))
                          threadsPerThreadgroup:group];
                        [c memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }
            }
        }
        TextureCache::encode_atomic_copies(x, atomic_copies, true);
    });
}

void MetalRenderer::finish_dispatch(ComputeInput &in, ComputeStaging &st)
{
    for (id<MTLTexture> t : st.image_temps) {
        retire(t);
    }
    for (auto &sl : st.ubo_slices) {
        pending_slices_.push_back(sl);
    }

    if (st.ssbo_written && !st.need_wait) {
        /*
         * The storage buffers written, brought as reads (StorageBufferData::ticket): to memory once
         * the GPU is done and anything touches it, not waited for now.
         */
        AsyncRead r;
        r.ticket = readbacks_.next_ticket_++;
        r.batch = batch_;
        for (size_t i = 0; i < st.ssbo_bufs.size(); i++) {
            StorageBufferData &b = in.storage_buffers[i];
            if (b.written && b.bytes()) {
                b.ticket = r.ticket;
                b.index = r.bufs.size();
                r.bufs.push_back({ b.index, st.ssbo_bufs[i], 0, b.bytes(), nullptr, true });
                /* A pending write's buffer: this write-back brings that one's too. */
                if (b.from_ticket) {
                    r.bufs.back().shared = true;
                    readbacks_.supersede(b.from_ticket, b.from_index);
                }
                /* A kept copy written in place (storage_buffer): the copy's, a reference only. */
                if (b.key && !b.from_ticket) {
                    r.bufs.back().shared = true;
                }
            } else if (!st.ssbo_kept[i]) {
                pending_bufs_.push_back(st.ssbo_bufs[i]);
            }
        }
        readbacks_.async_reads_.push_back(std::move(r));
        readbacks_.publish_read(readbacks_.async_reads_.back());
        texture_cache_.unstage_images(in.images, st.image_bufs, false);
        maybe_flush_batch();
    } else if (st.need_wait || st.ssbo_written) {
        flush_cmd(true);
        for (size_t i = 0; i < st.ssbo_bufs.size(); i++) {
            StorageBufferData &b = in.storage_buffers[i];
            if (b.written) {
                b.data.resize(b.bytes());
                std::memcpy(b.data.data(), [st.ssbo_bufs[i] contents], b.data.size());
            }
            if ((b.from_ticket || b.key) && b.written) {
                [st.ssbo_bufs[i] release];
            } else if (!st.ssbo_kept[i]) {
                pool_.recycle(st.ssbo_bufs[i]);
            }
        }
        texture_cache_.unstage_images(in.images, st.image_bufs, true);
    } else {
        for (size_t i = 0; i < st.ssbo_bufs.size(); i++) {
            if (!st.ssbo_kept[i]) {
                pending_bufs_.push_back(st.ssbo_bufs[i]);
            }
        }
        texture_cache_.unstage_images(in.images, st.image_bufs, false);
        maybe_flush_batch();
    }
    texture_cache_.evict_textures();
}

} // namespace tegra_gpu::metal::impl
