/*
 * Tegra X1 GM20B GPU core: Metal renderer. Bindings, draw ops and render passes as recorded for the encoder thread.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"
#include "../coverage.h"

namespace tegra_gpu::metal::impl {

id<MTLTexture> MetalRenderer::root_texture(id<MTLTexture> t, NSUInteger *slice)
{
    NSUInteger at = 0;
    while (t.parentTexture) {
        at += t.parentRelativeSlice;
        t = t.parentTexture;
    }
    if (slice) {
        *slice = at;
    }
    return t;
}

void MetalRenderer::encode_binds(id<MTLRenderCommandEncoder> enc, PassState &have, const std::vector<Bind> &binds)
{
    for (const Bind &b : binds) {
        switch (b.kind) {
        case Bind::kVertexBuffer:
            if (PassState::change(have.vertex.buffers[b.index], b.buffer)) {
                [enc setVertexBuffer:b.buffer offset:b.offset atIndex:b.index];
            } else if (b.buffer && have.vertex.offsets[b.index] != b.offset) {
                [enc setVertexBufferOffset:b.offset atIndex:b.index];
            }
            have.vertex.offsets[b.index] = b.offset;
            break;
        case Bind::kFragmentBuffer:
            if (PassState::change(have.fragment.buffers[b.index], b.buffer)) {
                [enc setFragmentBuffer:b.buffer offset:b.offset atIndex:b.index];
            } else if (b.buffer && have.fragment.offsets[b.index] != b.offset) {
                [enc setFragmentBufferOffset:b.offset atIndex:b.index];
            }
            have.fragment.offsets[b.index] = b.offset;
            break;
        case Bind::kVertexTexture:
            if (PassState::change(have.vertex.textures[b.index], b.texture)) {
                [enc setVertexTexture:b.texture atIndex:b.index];
            }
            if (b.sampler && PassState::change(have.vertex.samplers[b.index & 15u], b.sampler)) {
                [enc setVertexSamplerState:b.sampler atIndex:b.index & 15u];
            }
            break;
        case Bind::kFragmentTexture:
            if (PassState::change(have.fragment.textures[b.index], b.texture)) {
                [enc setFragmentTexture:b.texture atIndex:b.index];
            }
            if (b.sampler && PassState::change(have.fragment.samplers[b.index & 15u], b.sampler)) {
                [enc setFragmentSamplerState:b.sampler atIndex:b.index & 15u];
            }
            break;
        case Bind::kVertexUse:
        case Bind::kFragmentUse:
            if (b.buffer) {
                [enc useResource:b.buffer
                           usage:MTLResourceUsageRead | MTLResourceUsageWrite
                          stages:b.kind == Bind::kVertexUse ? MTLRenderStageVertex : MTLRenderStageFragment];
            } else {
                [enc useResource:b.texture
                           usage:b.written ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead
                          stages:b.kind == Bind::kVertexUse ? MTLRenderStageVertex : MTLRenderStageFragment];
            }
            break;
        default:
            break;
        }
    }
}

size_t MetalRenderer::sampler_slots(const Shader::Info &info)
{
    size_t slots = 0;
    for (const auto &d : info.texture_buffer_descriptors) slots += d.count;
    for (const auto &d : info.texture_descriptors) slots += d.count;
    return slots;
}

void MetalRenderer::storage_binds(std::vector<Bind> &binds, Bind::Kind kind, Shader::Stage stage, size_t num_uniform,
                                  uint32_t base, std::span<const StorageBind> bufs)
{
    if (!Shader::Backend::MSL::StorageTable(stage, uint32_t(bufs.size()), uint32_t(num_uniform))) {
        for (size_t i = 0; i < bufs.size(); i++) {
            binds.push_back(Bind::of_buffer(kind, base + i, bufs[i].buf, bufs[i].offset));
        }
        return;
    }
    std::vector<uint64_t> table(bufs.size());
    const Bind::Kind use = kind == Bind::kVertexBuffer   ? Bind::kVertexUse
                           : kind == Bind::kFragmentBuffer ? Bind::kFragmentUse
                                                           : Bind::kComputeUse;
    for (size_t i = 0; i < bufs.size(); i++) {
        table[i] = bufs[i].buf ? bufs[i].buf.gpuAddress + bufs[i].offset : 0;
        if (bufs[i].buf) {
            binds.push_back(Bind::of_buffer(use, 0, bufs[i].buf, 0));
        }
    }
    UmaSlice slice = pool_.stage_shared(table.data(), table.size() * sizeof(uint64_t));
    pending_slices_.push_back(slice);
    binds.push_back(Bind::of_buffer(kind, base, slice.buffer, slice.offset));
}

id<MTLTexture> MetalRenderer::coverage_for(id<MTLTexture> tex)
{
    return texture_cache_.coverage_of(tex);
}

size_t MetalRenderer::coverage_count(const std::vector<TextureData> &textures, size_t from, size_t to)
{
    size_t n = 0;
    for (const TextureData &t : textures) {
        n += t.unit >= from && t.unit < to && t.coverage >= 0;
    }
    return n;
}

std::pair<id<MTLTexture>, id<MTLSamplerState>> MetalRenderer::texture_and_sampler(const TextureData &t)
{
    if (t.key) {
        if (id<MTLTexture> found = texture_cache_.texture_of(t)) {
            return { texture_cache_.sampled(found), samplers_.get(t.tic, t.tsc, t.coverage >= 0) };
        }
    }
    return { stand_ins_.texture(t), stand_ins_.sampler() };
}

void MetalRenderer::sampler_table(std::vector<Bind> &binds, Bind::Kind kind, const Shader::Info &info,
                                  const std::vector<TextureData> &textures, size_t from)
{
    const size_t slots = sampler_slots(info);
    const size_t coverages = coverage_count(textures, from, from + slots);
    const bool samplers = slots > 16, coverage_table = Shader::Backend::MSL::CoverageTable(uint32_t(coverages));
    if (!samplers && !coverage_table) {
        return;
    }
    const size_t first_coverage = samplers ? slots : 0;
    std::vector<MTLResourceID> ids(first_coverage + (coverage_table ? coverages : 0),
                                   stand_ins_.sampler().gpuResourceID);
    for (const TextureData &t : textures) {
        if (samplers && t.unit >= from && t.unit - from < slots && t.key && !t.buffer && texture_cache_.texture_of(t)) {
            ids[t.unit - from] = samplers_.get(t.tic, t.tsc, t.coverage >= 0).gpuResourceID;
        }
        if (coverage_table && t.unit >= from && t.unit - from < slots && t.coverage >= 0) {
            id<MTLTexture> cov = coverage_for(texture_and_sampler(t).first);
            ids[first_coverage + size_t(t.coverage)] = cov.gpuResourceID;
            const Bind::Kind use = kind == Bind::kVertexBuffer   ? Bind::kVertexUse
                                   : kind == Bind::kFragmentBuffer ? Bind::kFragmentUse
                                                                   : Bind::kComputeUse;
            binds.push_back(Bind::of_texture(use, 0, cov, nil));
        }
    }
    UmaSlice slice = pool_.stage_shared(ids.data(), ids.size() * sizeof(MTLResourceID));
    pending_slices_.push_back(slice);
    binds.push_back(Bind::of_buffer(kind, Shader::Backend::MSL::kSamplerTableIndex, slice.buffer, slice.offset));
}

void MetalRenderer::encode_binds(id<MTLComputeCommandEncoder> enc, const std::vector<Bind> &binds)
{
    for (const Bind &b : binds) {
        if (b.kind == Bind::kComputeBuffer) {
            [enc setBuffer:b.buffer offset:b.offset atIndex:b.index];
        } else if (b.kind == Bind::kComputeUse && b.buffer) {
            [enc useResource:b.buffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        } else if (b.kind == Bind::kComputeUse) {
            [enc useResource:b.texture
                       usage:b.written ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead];
        } else if (b.kind == Bind::kComputeTexture) {
            [enc setTexture:b.texture atIndex:b.index];
            if (b.sampler) {
                [enc setSamplerState:b.sampler atIndex:b.index & 15u];
            }
        }
    }
}

MetalRenderer::DrawOp &MetalRenderer::take_draw_op()
{
    if (free_draw_ops_.empty()) {
        std::lock_guard lock(draw_ops_mutex_);
        free_draw_ops_.swap(given_draw_ops_);
    }
    if (free_draw_ops_.empty()) {
        return *draw_ops_.emplace_back(std::make_unique<DrawOp>());
    }
    DrawOp *d = free_draw_ops_.back();
    free_draw_ops_.pop_back();
    return *d;
}

void MetalRenderer::give_draw_op(DrawOp *d)
{
    static_cast<DrawOpFields &>(*d) = DrawOpFields{};
    d->binds.clear();
    done_draw_ops_.push_back(d);
}

void MetalRenderer::give_draw_ops()
{
    if (done_draw_ops_.empty()) {
        return;
    }
    std::lock_guard lock(draw_ops_mutex_);
    given_draw_ops_.insert(given_draw_ops_.end(), done_draw_ops_.begin(), done_draw_ops_.end());
    done_draw_ops_.clear();
}

void MetalRenderer::encode_vertex_capture(EncCtx &x, const PassTargets &pt, id<MTLRenderPipelineState> pso,
                                          const std::vector<Bind> &binds, const MslDrawState &dstate,
                                          const DrawCall &call, const UmaSlice &idx, MTLIndexType itype)
{
    id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:pass_descriptor(pt, false)];
    [enc setRenderPipelineState:pso];
    PassState have;
    encode_binds(enc, have, binds);
    [enc setVertexBytes:&dstate length:sizeof(dstate) atIndex:Shader::Backend::MSL::kStateBufferIndex];
    if (call.indexed && idx.buffer) {
        [enc drawIndexedPrimitives:MTLPrimitiveTypePoint indexCount:call.count
                         indexType:itype indexBuffer:idx.buffer
                 indexBufferOffset:idx.offset instanceCount:call.instance_count
                        baseVertex:call.base_vertex baseInstance:call.base_instance];
    } else if (!call.indexed) {
        [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:call.first vertexCount:call.count
              instanceCount:call.instance_count baseInstance:call.base_instance];
    }
    [enc endEncoding];
}

void MetalRenderer::encode_draw(EncCtx &x, const DrawOp &d)
{
    id<MTLRenderCommandEncoder> enc = x.pass;
    if (d.pending.valid() && d.pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        if (d.skippable) {
            stall::wait(stall::kSkipped, stall::Why(d.stall_why), d.stall_id, 0);
            return;
        }
        stall::Timer timer{ stall::kEncoder, stall::Why(d.stall_why), d.stall_id };
        d.pending.wait();
    }
    id<MTLRenderPipelineState> pso = d.pending.valid() ? d.pending.get() : d.pso;
    if (!pso) {
        return;
    }
    if (x.later && !d.once) {
        x.later_ops.push_back([d](EncCtx &y) { encode_draw(y, d); });
    }
    PassState &have = x.state;
    if (have.change(PassState::kPipeline, have.pipeline, uintptr_t(pso))) {
        [enc setRenderPipelineState:pso];
    }
    apply_dynamic_state(enc, have, d.dynamic);
    encode_binds(enc, have, d.binds);
    /* (no bind has their slot; first_sample is one through the pass) */
    static_assert(sizeof(d.dstate) <= sizeof(have.draw_state));
    if (have.change(PassState::kDrawState, reinterpret_cast<MslDrawState &>(have.draw_state), d.dstate)) {
        [enc setVertexBytes:&d.dstate length:sizeof(d.dstate) atIndex:Shader::Backend::MSL::kStateBufferIndex];
        MslDrawState later;
        if (x.first_sample) {
            later = d.dstate;
            later.first_sample = x.first_sample;
        }
        [enc setFragmentBytes:x.first_sample ? &later : &d.dstate
                       length:sizeof(d.dstate)
                      atIndex:Shader::Backend::MSL::kStateBufferIndex];
    }
    if (d.fragment_counter) {
        [enc useResource:d.fragment_counter
                   usage:MTLResourceUsageRead | MTLResourceUsageWrite
                  stages:MTLRenderStageFragment];
    }
    if (d.args && d.call == DrawOp::kPlain) {
        [enc drawPrimitives:d.prim indirectBuffer:d.args indirectBufferOffset:d.args_offset];
        return;
    }
    if (d.args && d.call == DrawOp::kIndexed) {
        [enc drawIndexedPrimitives:d.prim
                         indexType:d.index_type
                       indexBuffer:d.buffer
                 indexBufferOffset:d.offset
                    indirectBuffer:d.args
              indirectBufferOffset:d.args_offset];
        return;
    }
    switch (d.call) {
    case DrawOp::kPlain:
        [enc drawPrimitives:d.prim
                vertexStart:d.first
                vertexCount:d.count
              instanceCount:d.instances
               baseInstance:d.base_instance];
        break;
    case DrawOp::kIndexed:
        [enc drawIndexedPrimitives:d.prim
                        indexCount:d.count
                         indexType:d.index_type
                       indexBuffer:d.buffer
                 indexBufferOffset:d.offset
                     instanceCount:d.instances
                        baseVertex:d.base_vertex
                      baseInstance:d.base_instance];
        break;
    case DrawOp::kIndirect:
        [enc drawPrimitives:d.prim indirectBuffer:d.buffer indirectBufferOffset:0];
        break;
    case DrawOp::kPatches:
        [enc setTessellationFactorBuffer:d.factors offset:0 instanceStride:d.factor_instance_stride];
        [enc drawPatches:d.first
                      patchStart:0
                      patchCount:d.count
                patchIndexBuffer:nil
          patchIndexBufferOffset:0
                   instanceCount:d.instances
                    baseInstance:0];
        break;
    case DrawOp::kNone:
        break;
    }
}

void EncCtx::count_samples(bool counting, NSUInteger offset)
{
    /* (the later four samples' counts are in the buffer's second half: kVisibilitySlots) */
    const NSUInteger at = offset + (counting && first_sample ? kVisibilitySlots * sizeof(uint64_t) : 0);
    [pass setVisibilityResultMode:counting ? MTLVisibilityResultModeCounting : MTLVisibilityResultModeDisabled
                           offset:at];
    if (later) {
        later_ops.push_back([counting, offset](EncCtx &y) { y.count_samples(counting, offset); });
    }
}

void EncCtx::end_pass()
{
    [pass endEncoding];
    [pass release];
    pass = nil;
    if (later) {
        MTLRenderPassDescriptor *rpd = later;
        later = nil; /* (what is drawn now is not recorded again) */
        pass = render_pass(rpd);
        state.forget();
        [rpd release];
        first_sample = 4;
        for (const auto &op : later_ops) {
            op(*this);
        }
        later_ops.clear();
        first_sample = 0;
        [pass endEncoding];
        [pass release];
        pass = nil;
    }
    for (id obj : released_) {
        [obj release];
    }
    released_.clear();
}

void EncCtx::encode_clears()
{
    const auto encode = [&](MTLRenderPassDescriptor *rpd) {
        [[buffer() renderCommandEncoderWithDescriptor:rpd] endEncoding];
    };
    /* Colour targets one after another of the same size in one pass. */
    constexpr uint32_t kMostColors = 4;
    MTLRenderPassDescriptor *colors = nil;
    uint32_t n = 0;
    const auto takes = [&](const Clear &c) {
        bool other = colors && n < kMostColors && [c.texture width] == [colors.colorAttachments[0].texture width] &&
                     [c.texture height] == [colors.colorAttachments[0].texture height] &&
                     [c.texture sampleCount] == [colors.colorAttachments[0].texture sampleCount];
        for (uint32_t i = 0; i < n && other; i++) {
            other = colors.colorAttachments[i].texture != c.texture;
        }
        return other;
    };
    for (const Clear &c : clears_) {
        if (colors && !(c.color && takes(c))) {
            encode(colors);
            colors = nil;
        }
        if (c.color) {
            if (!colors) {
                colors = [MTLRenderPassDescriptor renderPassDescriptor];
                n = 0;
            }
            colors.colorAttachments[n].texture = c.texture;
            colors.colorAttachments[n].loadAction = MTLLoadActionClear;
            colors.colorAttachments[n].storeAction = MTLStoreActionStore;
            colors.colorAttachments[n].clearColor = c.value;
            n++;
            continue;
        }
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        if (c.has_depth) {
            rpd.depthAttachment.texture = c.texture;
            rpd.depthAttachment.loadAction = c.depth ? MTLLoadActionClear : MTLLoadActionLoad;
            rpd.depthAttachment.storeAction = MTLStoreActionStore;
            rpd.depthAttachment.clearDepth = c.depth_value;
        }
        if (c.has_stencil) {
            rpd.stencilAttachment.texture = c.texture;
            rpd.stencilAttachment.loadAction = c.stencil ? MTLLoadActionClear : MTLLoadActionLoad;
            rpd.stencilAttachment.storeAction = MTLStoreActionStore;
            rpd.stencilAttachment.clearStencil = c.stencil_value;
        }
        encode(rpd);
    }
    if (colors) {
        encode(colors);
    }
    for (const Clear &c : clears_) {
        [c.texture release];
    }
    clears_.clear();
}

id<MTLRenderCommandEncoder> EncCtx::render_pass(MTLRenderPassDescriptor *rpd)
{
    end_encoders();
    if (!clears_.empty()) {
        /*
         * A load action is of the pass's area, the least of its attachments' (and of their first layer, unless the
         * pass is layered): only where that is all of the texture.
         */
        const auto whole = [&](id<MTLTexture> t) {
            const auto covers = [&](MTLRenderPassAttachmentDescriptor *a) {
                return !a.texture || (a.texture.width == t.width && a.texture.height == t.height);
            };
            bool all = !rpd.renderTargetWidth && !rpd.renderTargetArrayLength && covers(rpd.depthAttachment) &&
                       covers(rpd.stencilAttachment);
            for (uint32_t i = 0; i < kNumRenderTargets && all; i++) {
                all = covers(rpd.colorAttachments[i]);
            }
            return all;
        };
        const auto loads = [](MTLRenderPassAttachmentDescriptor *a, id<MTLTexture> t) {
            /* (or not loaded, all of it drawn over: cleared as well then, not in a pass of its own) */
            return a.texture == t && a.loadAction != MTLLoadActionClear && !a.level && !a.slice && !a.depthPlane;
        };
        std::vector<Clear> rest;
        /* The last clear of a texture first: one before it (of another part of it) goes with it or not at all. */
        std::vector<id<MTLTexture>> kept;
        for (auto c = clears_.rbegin(); c != clears_.rend(); ++c) {
            bool done = whole(c->texture) && std::find(kept.begin(), kept.end(), c->texture) == kept.end();
            if (done && c->color) {
                done = false;
                for (uint32_t i = 0; i < kNumRenderTargets; i++) {
                    MTLRenderPassColorAttachmentDescriptor *a = rpd.colorAttachments[i];
                    if (loads(a, c->texture)) {
                        a.loadAction = MTLLoadActionClear;
                        a.clearColor = c->value;
                        done = true;
                        break;
                    }
                }
            } else if (done) {
                done = (!c->depth || loads(rpd.depthAttachment, c->texture)) &&
                       (!c->stencil || loads(rpd.stencilAttachment, c->texture));
                if (done && c->depth) {
                    rpd.depthAttachment.loadAction = MTLLoadActionClear;
                    rpd.depthAttachment.clearDepth = c->depth_value;
                }
                if (done && c->stencil) {
                    rpd.stencilAttachment.loadAction = MTLLoadActionClear;
                    rpd.stencilAttachment.clearStencil = c->stencil_value;
                }
            }
            if (!done) {
                kept.push_back(c->texture);
                rest.insert(rest.begin(), *c);
            } else {
                [c->texture release]; /* (the pass has it) */
            }
        }
        clears_ = std::move(rest);
        encode_clears();
    }
    return [[buffer() renderCommandEncoderWithDescriptor:rpd] retain];
}

MTLRenderPassDescriptor *MetalRenderer::later_descriptor(const PassTargets &pt)
{
    PassTargets later = pt;
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        later.color[i] = pt.color_later[i];
        later.color_resolve[i] = nil;
    }
    later.depth = pt.depth ? pt.depth_later : nil;
    later.stencil = pt.stencil ? pt.depth_later : nil;
    later.depth_resolve = nil; /* (the first sample's, as Metal resolves depth: the other pass's) */
    later.sample_locations = pt.sample_locations >> 32;
    return pass_descriptor(later, true);
}

MTLRenderPassDescriptor *MetalRenderer::pass_descriptor(const PassTargets &pt, bool depth_stencil)
{
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    if (pt.location_samples > 1) {
        MTLSamplePosition positions[16];
        const uint32_t n = std::min(pt.location_samples, 4u);
        for (uint32_t s = 0; s < n; s++) {
            const uint32_t b = uint32_t(pt.sample_locations >> (8 * s));
            positions[s] = MTLSamplePositionMake((b & 15) / 16.0f, ((b >> 4) & 15) / 16.0f);
        }
        [rpd setSamplePositions:positions count:n];
    }
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        if (pt.color[i]) {
            rpd.colorAttachments[i].texture = pt.color_array[i] ? pt.color_array[i] : pt.color[i];
            rpd.colorAttachments[i].loadAction = MTLLoadActionLoad;
            rpd.colorAttachments[i].storeAction = MTLStoreActionStore;
            if (pt.color_resolve[i] && !pt.integer_resolve[i] && !pt.color_later[i]) {
                rpd.colorAttachments[i].resolveTexture = pt.color_resolve[i];
                rpd.colorAttachments[i].storeAction = MTLStoreActionStoreAndMultisampleResolve;
            }
        }
    }
    if (depth_stencil && pt.depth) {
        rpd.depthAttachment.texture = pt.depth;
        rpd.depthAttachment.loadAction = MTLLoadActionLoad;
        rpd.depthAttachment.storeAction = MTLStoreActionStore;
        if (pt.depth_resolve) {
            rpd.depthAttachment.resolveTexture = pt.depth_resolve;
            rpd.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
        }
    }
    if (depth_stencil && pt.stencil) {
        rpd.stencilAttachment.texture = pt.stencil;
        rpd.stencilAttachment.loadAction = MTLLoadActionLoad;
        rpd.stencilAttachment.storeAction = MTLStoreActionStore;
        if (pt.depth_resolve) {
            rpd.stencilAttachment.resolveTexture = pt.depth_resolve;
            rpd.stencilAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
        }
    }
    if (pt.width) {
        rpd.renderTargetWidth = pt.width;
        rpd.renderTargetHeight = pt.height;
        rpd.defaultRasterSampleCount = std::min(pt.samples, kMetalSamples);
    }
    if (pt.layers) {
        rpd.renderTargetArrayLength = pt.layers;
    }
    return rpd;
}

/*
 * With the pipeline state still being made the answer is none: whether one is ready depends on the pace of the
 * compiler, so a pass may load one time and not another. The bytes are the same all the same: only the load action
 * differs, never the pass, its draws or what is stored; and an attachment is named here only if the draw is encoded (its
 * state is made, the call has no way out: no predicate, arguments of the GPU's or state pending) and writes each of its
 * pixels, all components, reading none. So what was loaded is gone after it, whatever it was.
 */
uint32_t MetalRenderer::replaced_attachments(const DrawInput &in, const DrawPlan &dp, const DrawOp &d)
{
    const uint32_t width = in.replaced_width, height = in.replaced_height;
    const PassTargets &pt = dp.pt;
    /* (Its scissor is the least of the attachments, of what it is drawn within.) */
    const MTLScissorRect &area = d.dynamic.scissor[0];
    if (!in.replaced || !d.pso || d.pending.valid() || d.args ||
        (d.call != DrawOp::kPlain && d.call != DrawOp::kIndexed) || dp.samples != 1 || pt.layers || in.predicate ||
        in.stream_out || area.x || area.y || area.width != width || area.height != height) {
        return 0;
    }
    uint32_t replaced = 0;
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        id<MTLTexture> t = pt.color[i];
        const PipelineDesc::Color &c = dp.pdesc.color[i];
        if (!(in.replaced & (1u << i)) || !t || t.width != width || t.height != height || c.blend) {
            continue;
        }
        const uint32_t has = color_components(dp.rt_guest_formats[i]);
        const uint32_t needs = (has & 1 ? MTLColorWriteMaskRed : 0) | (has >> 4 & 1 ? MTLColorWriteMaskGreen : 0) |
                               (has >> 8 & 1 ? MTLColorWriteMaskBlue : 0) | (has >> 12 & 1 ? MTLColorWriteMaskAlpha : 0);
        /* (Nor one bound twice.) */
        if (!(needs & ~c.write_mask) && std::count(std::begin(pt.color), std::end(pt.color), t) == 1) {
            replaced |= 1u << i;
        }
    }
    constexpr uint32_t kDepth = 1u << kNumRenderTargets;
    if ((in.replaced & kDepth) && dp.has_depth && pt.depth.width == width && pt.depth.height == height) {
        replaced |= kDepth;
    }
    return replaced;
}

void MetalRenderer::leave_unloaded(MTLRenderPassDescriptor *rpd, uint32_t replaced)
{
    const bool shown = setting_level(SET_SKIP_LOADS) == 2;
    const MTLLoadAction action = shown ? MTLLoadActionClear : MTLLoadActionDontCare;
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        if (replaced & (1u << i)) {
            rpd.colorAttachments[i].loadAction = action;
            rpd.colorAttachments[i].clearColor = MTLClearColorMake(1, 0, 1, 1);
        }
    }
    if (replaced & (1u << kNumRenderTargets)) {
        rpd.depthAttachment.loadAction = action;
        rpd.depthAttachment.clearDepth = 0.25;
    }
}

bool MetalRenderer::attach_pass_depth(PassTargets &pt, const DrawInput &in, uint32_t pass_width, uint32_t pass_height)
{
    id<MTLTexture> depth = pass_depth_ ? pass_depth_ : pass_stencil_;
    if (!pass_open_ || !depth || pt.layers != pass_layers_ || pass_layers_ ||
        pass_empty_ != std::array<uint32_t, 3>{ pt.width, pt.height, pt.samples } ||
        pt.sample_locations != pass_sample_locations_ || depth.width < pass_width ||
        depth.height < pass_height) {
        return false;
    }
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        if (pt.color[i] != pass_color_[i]) {
            return false;
        }
    }
    for (const TextureData &t : in.textures) {
        id<MTLTexture> tex = texture_cache_.attachable_of(t).root;
        if (!tex || (tex != depth && tex != pass_stencil_ && tex != pass_depth_resolve_)) {
            continue;
        }
        /*
         * Sampled: as its copy (copy_sampled_targets), if one is as it is, or made now while nothing has written
         * it in the pass (else draws that write it come between ones that sample it: a pass ended and a copy
         * made for each, where without it draws only went into a pass of their own).
         */
        if (t.stencil || !t.depth_target) {
            return false;
        }
        auto it = feedback_copies_.find(uintptr_t(tex));
        const bool current = it != feedback_copies_.end() &&
                             texture_cache_.feedback_current(it->second.pass, it->second.barriers, in) &&
                             it->second.depth_writes == depth_writes_;
        if (!current && depth_writes_ != pass_depth_writes_) {
            return false;
        }
    }
    pt.depth = pass_depth_;
    pt.stencil = pass_stencil_;
    pt.depth_later = pass_depth_later_;
    pt.depth_resolve = pass_depth_resolve_;
    return true;
}

bool MetalRenderer::images_behind(const DrawInput &in, const PassTargets &pt, const std::vector<PassStore> &stores,
                                  uint64_t barriers) const
{
    const auto stored = [&](uint64_t target) {
        return target && std::any_of(stores.begin(), stores.end(), [&](const PassStore &s) {
            return s.target == target && s.barriers != in.texture_barriers;
        });
    };
    if (!stores.empty() && std::any_of(in.textures.begin(), in.textures.end(),
                                       [&](const TextureData &t) {
                                           return stored(t.target || t.parts.empty() ? t.target : t.parts[0]);
                                       })) {
        return true;
    }
    return std::any_of(in.images.begin(), in.images.end(), [&](const ImageData &img) {
        if (stored(img.any_target())) {
            return true;
        }
        if (!img.any_target() || barriers == in.texture_barriers) {
            return false;
        }
        if (img.written) {
            return true;
        }
        if (!img.read) {
            return false;
        }
        const auto it = target_cache_.targets_.find(img.target);
        if (it == target_cache_.targets_.end() || !it->second.texture) {
            return false;
        }
        const Target &t = it->second;
        for (uint32_t i = 0; i < kNumRenderTargets; i++) {
            if (t.texture == pt.color[i] || t.texture == pt.color_resolve[i] ||
                (t.array && t.array == pt.color_array[i])) {
                return true;
            }
        }
        return false;
    });
}

void MetalRenderer::render_encoder(const PassTargets &pt, const DrawInput &in, bool own_slot)
{
    /* Not of a draw not rasterized (no samples). */
    const bool counting = ((*in.regs)[kZPassPixelCountEnable] & 1) && (*in.regs)[kRasterizeEnable] != 0;
    const bool eight = pt.location_samples > kMetalSamples;
    /*
     * Counted on with the draw before in its slot, if in its pass: nothing was reported or reset since (one count is
     * read of both), nor drawn uncounted. A slot for each draw ended a pass for want of slots every 512 draws.
     */
    const bool shares = counting && !own_slot && !eight && pass_slots_ && last_visibility_counting_ &&
                        pt.counted_samples == last_counted_samples_ &&
                        queries_.last_slot(pass_visibility_, uint32_t(last_visibility_offset_));
    bool same = pass_open_ && pt.depth == pass_depth_ && pt.stencil == pass_stencil_ &&
                (!counting || shares || (pass_visibility_ && pass_slots_ < kVisibilitySlots)) &&
                pass_empty_ == std::array<uint32_t, 3>{ pt.width, pt.height, pt.samples } &&
                pt.layers == pass_layers_ && pt.sample_locations == pass_sample_locations_;
    /* A layered pass goes on for another layer of its array. */
    for (uint32_t i = 0; i < kNumRenderTargets && same; i++) {
        same = pt.color_array[i] ? pt.color_array[i] == pass_color_array_[i] : pt.color[i] == pass_color_[i];
    }
    for (size_t k = 0; k < in.textures.size() && same; k++) {
        /* What it views: a pass attaches a target's whole texture (a layered one, its array). */
        const auto [tex, root, slice, run] = texture_cache_.attachable_of(in.textures[k]);
#ifdef SWVM_CHECK_ROOTS /* (one it says is never attached is not) */
        if (id<MTLTexture> other = tex ? nil : texture_cache_.texture_of(in.textures[k])) {
            other = root_texture(other);
            bool attached = other == pass_depth_ || other == pass_stencil_ || other == pass_depth_resolve_;
            for (uint32_t i = 0; i < kNumRenderTargets && !attached; i++) {
                attached = other == pass_color_root_[i] || other == pass_color_resolve_[i] ||
                           other == pass_color_array_[i];
            }
            if (attached) {
                std::fprintf(stderr, "gpu: metal: a texture attached is said not to be\n");
                std::abort();
            }
        }
#endif
        if (!tex || feedback_views_.count(uintptr_t(tex))) { /* sampled as its copy */
            continue;
        }
        same = root != pass_depth_ && root != pass_stencil_ && root != pass_depth_resolve_;
        for (uint32_t i = 0; i < kNumRenderTargets && same; i++) {
            same = root != pass_color_root_[i] && root != pass_color_resolve_[i] && root != pass_color_array_[i] &&
                   (!run || run != pass_color_array_[i]);
        }
    }
    if (same && (!pass_stores_.empty() || !in.images.empty())) {
        same = !images_behind(in, pt, pass_stores_, pass_barriers_);
    }
    /*
     * A pass goes on however much it draws, as Ryujinx's (and the GM20B, which has none). Each pass loads
     * its targets and stores them (a G-buffer pass split in hundreds was most of the GPU's time). Where passes
     * end decides a few pixels of depth ties at edges (depth EQUAL): any other split draws some differently.
     * So does where the GPU itself splits one (its tiling memory full, a long pass is drawn in parts), which
     * varies from run to run: a few pixels of the same frame differ between runs.
     */
    if (!same) {
        const bool cut = pass_cut_;
        const bool change = pass_open_ || (cut && (!cut_.goes_on(pt, counting) ||
                                                   images_behind(in, pt, cut_.stores, cut_.barriers)));
        if (pass_open_) {
            end_pass();
        }
        if (change) {
            flush_at_pass_change();
        }
        if (counting) {
            queries_.spare_samples();
            /* (of 8 samples, the later four's counts after the first's: EncCtx::count_samples) */
            const size_t bytes = (eight ? 2 : 1) * kVisibilitySlots * sizeof(uint64_t);
            pass_visibility_ = pool_.acquire_shared(bytes); /* (its slots zeroed as they are given, below) */
            queries_.keep_visibility(pass_visibility_);
        }
        if (in.replaced && pass_log()) { /* (a line tests/decisions.sh leaves out) */
            std::fprintf(stderr, "pass %llu: draw %llu replaces 0x%x, loads all but 0x%x, layers %u\n",
                         (unsigned long long)pass_serial_ + 1, (unsigned long long)draw_serial_, in.replaced,
                         pt.replaced, pt.layers);
        }
        rec([pt, vis = pass_visibility_, eight](EncCtx &x) {
            MTLRenderPassDescriptor *rpd = pass_descriptor(pt, true);
            leave_unloaded(rpd, pt.replaced);
            rpd.visibilityResultBuffer = vis;
            x.pass = x.render_pass(rpd);
            x.state.forget();
            if (eight) {
                x.later = [later_descriptor(pt) retain];
                x.later.visibilityResultBuffer = vis;
            }
        });
        /*
         * The batch has it (its loads and stores, and the counts of its draws, written when it ends), drawn
         * in or not: a report of its counts goes with this batch, not the one before (finish_samples waits for it).
         */
        open_ = true;
        pass_open_ = true;
        pass_serial_++;
        pass_barriers_ = in.texture_barriers;
        if (cut && !change) { /* (as if not cut: when a later draw ends it is not to depend on that) */
            pass_barriers_ = cut_.barriers;
            pass_stores_.swap(cut_.stores);
        }
        pending_passes_ += !cut || change;
        pass_cut_ = false;
        /*
         * This draw's (draw_targets comes before), whatever was recorded between: nothing there that a barrier orders
         * before the draw, and whether it is there may depend on how far the GPU is (merge_pieces).
         */
        for (uintptr_t k : fresh_copies_) {
            if (auto f = feedback_copies_.find(k); f != feedback_copies_.end()) {
                f->second.pass = pass_serial_;
            }
        }
        fresh_copies_.clear();
        for (uint32_t i = 0; i < kNumRenderTargets; i++) {
            pass_color_[i] = pt.color[i];
            pass_color_root_[i] = pt.color_root[i];
            pass_color_resolve_[i] = pt.color_resolve[i];
            pass_integer_resolve_[i] = pt.integer_resolve[i];
            pass_color_later_[i] = pt.color_later[i];
            pass_color_array_[i] = pt.color_array[i];
        }
        pass_layers_ = pt.layers;
        pass_depth_ = pt.depth;
        pass_stencil_ = pt.stencil;
        pass_depth_later_ = pt.depth_later;
        pass_depth_resolve_ = pt.depth_resolve;
        pass_depth_writes_ = depth_writes_;
        pass_empty_ = { pt.width, pt.height, pt.samples };
        pass_sample_locations_ = pt.sample_locations;
    }
    if (draw_reads_pass_ != pass_serial_) {
        draw_reads_pass_ = pass_serial_;
        pass_reads_.insert(pass_reads_.end(), draw_reads_.begin(), draw_reads_.end());
    }
    for (const ImageData &img : in.images) {
        if (img.written && img.any_target() &&
            std::none_of(pass_stores_.begin(), pass_stores_.end(),
                         [&](const PassStore &s) { return s.target == img.any_target(); })) {
            pass_stores_.push_back({ img.any_target(), in.texture_barriers });
        }
    }
    depth_writes_ += draw_writes_depth_;
    /* (Not counting again: a pass has a visibility buffer from its first draw that counts, so its mode is set.) */
    if (pass_visibility_ && (counting || last_visibility_counting_) && !(shares && same)) {
        const bool slot = counting;
        const NSUInteger offset = counting ? pass_slots_ * sizeof(uint64_t) : 0;
        last_visibility_counting_ = slot;
        last_visibility_offset_ = offset;
        last_counted_samples_ = pt.counted_samples;
        rec([slot, offset](EncCtx &x) { x.count_samples(slot, offset); });
        if (counting) {
            uint64_t *counts = static_cast<uint64_t *>([pass_visibility_ contents]);
            counts[pass_slots_] = 0;
            queries_.count_slot(pass_visibility_, pass_slots_ * uint32_t(sizeof(uint64_t)), pt.counted_samples);
            if (eight) {
                counts[kVisibilitySlots + pass_slots_] = 0;
                queries_.count_slot(pass_visibility_, (kVisibilitySlots + pass_slots_) * uint32_t(sizeof(uint64_t)),
                                    pt.counted_samples);
            }
            pass_slots_++;
        }
    }
}

void MetalRenderer::end_pass()
{
    pass_writes_.clear();
    pass_reads_.clear();
    pass_stores_.clear();
    pass_cut_ = false;
    texture_cache_.pass_ended();
    if (pass_open_) {
        if (pass_log()) {
            std::fprintf(stderr, "pass %llu end: draw %llu batch %llu\n", (unsigned long long)pass_serial_,
                         (unsigned long long)draw_serial_, (unsigned long long)batch_);
        }
        rec([](EncCtx &x) { x.end_pass(); });
        pass_open_ = false;
        for (uint32_t i = 0; i < kNumRenderTargets; i++) {
            const bool integer = pass_integer_resolve_[i];
            if ((!integer && !pass_color_later_[i]) || !pass_color_[i] || !pass_color_resolve_[i]) {
                continue;
            }
            id<MTLTexture> dst = pass_color_resolve_[i];
            id<MTLRenderPipelineState> pso = fixed_.ms_copy_pipeline(
                dst.pixelFormat, 1, !integer ? 11 : signed_integer(dst.pixelFormat) ? 7 : 6);
            if (!pso) {
                continue;
            }
            rec([pso, src = pass_color_[i], later = pass_color_later_[i], dst](EncCtx &x) {
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = dst;
                rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> enc = [x.cmd() renderCommandEncoderWithDescriptor:rpd];
                [enc setRenderPipelineState:pso];
                [enc setFragmentTexture:src atIndex:0];
                [enc setFragmentTexture:later atIndex:1];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc endEncoding];
            });
        }
        if (!stream_outs_.empty()) {
            rec([pso = stream_out_pso_, copies = std::move(stream_outs_)](EncCtx &x) {
                id<MTLComputeCommandEncoder> enc = x.compute();
                [enc setComputePipelineState:pso];
                for (const StreamOutCopy &c : copies) {
                    const NSUInteger words = c.words.size();
                    [enc setBuffer:c.capture offset:Shader::Backend::MSL::kCaptureHeaderWords * 4 atIndex:0];
                    [enc setBuffer:c.prims.buffer offset:c.prims.offset atIndex:1];
                    [enc setBuffer:c.to offset:c.offset atIndex:2];
                    [enc setBytes:&c.params length:sizeof(c.params) atIndex:3];
                    [enc setBytes:c.words.data() length:words * sizeof(c.words[0]) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(words, c.vertices, 1)
                        threadsPerThreadgroup:MTLSizeMake(words, 256 / words, 1)];
                }
            });
            stream_outs_.clear();
        }
    }
    std::fill(std::begin(pass_integer_resolve_), std::end(pass_integer_resolve_), false);
    std::fill(std::begin(pass_color_), std::end(pass_color_), nil);
    std::fill(std::begin(pass_color_root_), std::end(pass_color_root_), nil);
    std::fill(std::begin(pass_color_later_), std::end(pass_color_later_), nil);
    pass_depth_later_ = nil;
    std::fill(std::begin(pass_color_array_), std::end(pass_color_array_), nil);
    pass_layers_ = 0;
    std::fill(std::begin(pass_color_resolve_), std::end(pass_color_resolve_), nil);
    pass_depth_ = pass_stencil_ = pass_depth_resolve_ = nil;
    pass_empty_ = {};
    pass_sample_locations_ = 0;
    pass_visibility_ = nil;
    pass_slots_ = 0;
}

} // namespace tegra_gpu::metal::impl
