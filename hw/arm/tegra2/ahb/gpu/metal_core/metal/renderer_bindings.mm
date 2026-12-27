/*
 * Tegra X1 GM20B GPU core: Metal renderer. A draw's bindings: hazards with the pass's writes, uploads, and each stage's uniforms, storage buffers, index
 * buffer, textures and images.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

void MetalRenderer::draw_hazards_and_uploads(DrawInput &in, DrawPlan &dp)
{
    /*
     * A buffer a draw of the pass open wrote, read now (a storage buffer, vertex stream, buffer texture), or one it
     * read or wrote, written now in place (but stores of the same constant after such stores, which commute):
     * the pass ended first. Apple GPUs order no fragment stage's accesses before a later draw's of the same
     * pass (a barrier after the fragment stage is refused there), whose tiles may run before.
     */
    if (!pass_writes_.empty() || !pass_reads_.empty()) {
        const auto in_list = [](const std::vector<id<MTLBuffer>> &list, id<MTLBuffer> buf) {
            return buf && std::find(list.begin(), list.end(), buf) != list.end();
        };
        const auto written = [&](id<MTLBuffer> buf) {
            return buf && std::any_of(pass_writes_.begin(), pass_writes_.end(),
                                      [&](const PassWrite &w) { return w.buf == buf; });
        };
        const auto ordered = [&](id<MTLBuffer> buf, const StorageBufferData &b) {
            return std::any_of(pass_writes_.begin(), pass_writes_.end(), [&](const PassWrite &w) {
                return w.buf == buf && (!w.constant || !b.store_constant || w.value != b.store_value);
            });
        };
        bool split = false;
        /* A pending write's buffer, or a kept copy bound (and written) in place: as storage_buffer gives them. */
        const auto in_place = [&](const StorageBufferData &b) -> id<MTLBuffer> {
            if (b.from_ticket) {
                return readbacks_.claimed(b.from_ticket, b.from_index);
            }
            const auto it = b.key && b.data.empty() ? buffers_.find(b.key) : buffers_.end();
            return it != buffers_.end() ? it->second.buffer : nil;
        };
        for (const StorageBufferData &b : in.storage_buffers) {
            id<MTLBuffer> buf = in_place(b);
            split |= (b.read && written(buf)) ||
                     (b.written && buf && (in_list(pass_reads_, buf) || ordered(buf, b)));
        }
        for (uint32_t t = in.streams_touched; t; t &= t - 1) {
            const VertexStreamData &d = in.streams[__builtin_ctz(t)];
            AsyncRead *r = nullptr;
            const ReadBuf *rb = d.read_ticket ? readbacks_.read_buffer(d.read_ticket, d.read_index, r) : nullptr;
            split |= rb && written(rb->buf);
        }
        for (const TextureData &t : in.textures) {
            split |= t.from_ticket && written(readbacks_.claimed(t.from_ticket, t.from_index));
        }
        if (split) {
            end_pass();
        }
    }
    /* Not ending the render pass open: the draw may go on in it (render_encoder). */
    draw_cmd();

    /* Upload any new/updated textures first in the same command buffer. */
    texture_cache_.prepare_textures(in.textures, in.images);
    /* And again: what was just assembled from its targets, as they were, is not of them as drawn. */
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        if (dp.writes >> i & 1) {
            Target &t = target_cache_.targets_[in.targets[i].id];
            t.generation = ++target_cache_.depth_generation_;
            if (dp.pt.color_resolve[i]) {
                t.ms_generation = t.generation; /* resolved into it as the pass ends */
            }
        }
    }
    if (dp.writes >> kNumRenderTargets & 1) {
        if (auto it = target_cache_.depth_targets_.find(in.depth_target.key);
            it != target_cache_.depth_targets_.end()) {
            it->second.generation = ++target_cache_.depth_generation_;
            if (dp.pt.depth_resolve) {
                it->second.ms_generation = it->second.generation;
            }
        }
    }
}

void MetalRenderer::draw_stage_uniforms(DrawInput &in, DrawPlan &dp)
{
    DrawScratch &sc = draw_scratch_;
    dp.ubo_slices.clear();
    size_t ubo_cursor = 0;
    const size_t vs_ubos = in.pipeline->info[0].constant_buffer_descriptors.size();
    const size_t tcs_ubos = in.pipeline->present[1] ? in.pipeline->info[1].constant_buffer_descriptors.size() : 0;
    const size_t tes_ubos = in.pipeline->present[2] ? in.pipeline->info[2].constant_buffer_descriptors.size() : 0;
    const size_t gs_ubos = dp.has_gs ? in.pipeline->info[3].constant_buffer_descriptors.size() : 0;
    const size_t fs_ubos = in.pipeline->info[4].constant_buffer_descriptors.size();
    for (auto &l : sc.ubo_lists) {
        l.clear();
    }
    auto stage_ubos = [&](size_t count, std::vector<UmaSlice> &dst) {
        for (size_t i = 0; i < count && ubo_cursor < in.uniform_ranges.size(); i++, ubo_cursor++) {
            UmaSlice sl = uniform_slice(in, ubo_cursor);
            dst.push_back(sl);
            dp.ubo_slices.push_back(sl);
        }
    };
    stage_ubos(vs_ubos, dp.vs_ubo_list);
    stage_ubos(tcs_ubos, dp.tcs_ubo_list);
    stage_ubos(tes_ubos, dp.tes_ubo_list);
    stage_ubos(gs_ubos, dp.gs_ubo_list);
    stage_ubos(fs_ubos, dp.fs_ubo_list);

    const float scale_y = reg_float(*in.regs, kViewportTransform0 + 1); /* (the swizzle the shader's) */
    const bool lower_left = (*in.regs)[kWindowOrigin] & 1;
    const bool flip_y = (scale_y < 0.0f) != lower_left;
    const bool zero_to_one = depth_zero_to_one(*in.regs);
    dp.dstate.y_direction = flip_y ? -1.0f : 1.0f;
    dp.dstate.clip_y_scale = flip_y ? 1.0f : -1.0f;
    dp.dstate.z_scale = zero_to_one ? 1.0f : 0.5f;
    dp.dstate.z_bias = zero_to_one ? 0.0f : 0.5f;
    /* What window coordinates (no viewport transform: position_pass) are taken by: the viewport's size (dynamic_state). */
    const uint32_t clip_x = (*in.regs)[kSurfaceClip], clip_y = (*in.regs)[kSurfaceClip + 1];
    dp.dstate.render_area[0] = float((clip_x >> 16) ? (clip_x & 0xffff) + (clip_x >> 16) : dp.target_width);
    dp.dstate.render_area[1] = float((clip_y >> 16) ? (clip_y & 0xffff) + (clip_y >> 16) : dp.target_height);
    dp.dstate.point_size = reg_float(*in.regs, kPointSize);
    dp.dstate.program_point_size = (*in.regs)[kPointSizeAttribute] & 1;
    dp.dstate.instance_base = (*in.regs)[kGlobalBaseInstance];
    dp.dstate.clip_enable = (*in.regs)[kUserClipEnable] & 0xff;
    dp.dstate.draw_layer = in.layer;
    dp.dstate.layer_cull = in.layer_cull;
    dp.dstate.rt_layer = dp.layered ? dp.layered->layer : 0;
    const uint32_t swizzle = (*in.regs)[kViewportTransform0 + 6] & 0x7777;
    dp.dstate.swizzle = swizzle == 0x6420 ? 0 : swizzle;
    /*
     * Depth bounds: the stored depth inside the bounds (both included), each rounded to the nearest of a unorm
     * format's steps (measured, tools/gputest raster_probe: Z16, Z24S8, ZF32).
     */
    /* Window clip rectangles, in the targets' pixels as the scissors (window_x, window_y). */
    if ((*in.regs)[kWindowClipEnable] & 1) {
        const auto pixel = [](double p) { return uint32_t(std::clamp(p, 0.0, 65535.0)); };
        for (uint32_t i = 0; i < 8; i++) {
            const uint32_t h = (*in.regs)[kWindowClipHorizontal0 + 2 * i];
            const uint32_t v = (*in.regs)[kWindowClipHorizontal0 + 2 * i + 1];
            const double y0 = window_y(*in.regs, v & 0xffff), y1 = window_y(*in.regs, v >> 16);
            dp.dstate.wclip[2 * i] =
                pixel(window_x(*in.regs, h & 0xffff)) | pixel(window_x(*in.regs, h >> 16)) << 16;
            dp.dstate.wclip[2 * i + 1] = pixel(std::min(y0, y1)) | pixel(std::max(y0, y1)) << 16;
        }
        dp.dstate.wclip_mode = (*in.regs)[kWindowClipType];
    }
    /* The window's coordinates, for the window position and the polygon stipple (measured, raster_probe). */
    dp.dstate.window_x = window_offset(*in.regs, 0);
    dp.dstate.window_y = window_offset(*in.regs, 1);
    dp.dstate.window_flip = lower_left;
    /* Points with OpenGL's centre rule: a subpixel step (Metal's 1/256) right, so a centre on the left edge is out. */
    const float scale_x = reg_float(*in.regs, kViewportTransform0);
    dp.dstate.point_nudge = scale_x != 0.0f ? (1.0f / 256.0f) / scale_x : 0.0f;
    /*
     * Lines (RuntimeInfo::line_nudge): the same step to a smaller viewport Y (the console breaks ties before the
     * lower left origin's flip: measured, raster_probe origin_detail's lines).
     */
    dp.dstate.line_nudge_y = scale_y != 0.0f ? -(1.0f / 256.0f) / scale_y : 0.0f;
    if (in.pipeline->depth_bounds) {
        const uint32_t f = in.depth_target.format;
        const double steps = f == 0x13 ? 65535.0 : (f >= 0x14 && f <= 0x16) ? 16777215.0 : 0.0;
        const double lo = reg_float(*in.regs, kDepthBoundsMin), hi = reg_float(*in.regs, kDepthBoundsMin + 1);
        dp.dstate.zb_min = float(steps != 0.0 ? std::round(lo * steps) : lo);
        dp.dstate.zb_max = float(steps != 0.0 ? std::round(hi * steps) : hi);
        dp.dstate.zb_scale = float(steps);
    }
    /* Into Z16, depths stored as the console stores them: viewport 0's range (as dynamic_state's). */
    if (dp.has_depth && in.depth_target.format == 0x13) {
        double znear = 0.0, zfar = 1.0;
        if ((*in.regs)[kViewportScaleOffsetEnabled]) {
            viewport_depth_range(*in.regs, 0, znear, zfar);
        }
        dp.dstate.z_near = float(znear);
        dp.dstate.z_range = float(zfar - znear);
        dp.dstate.depth16 = 1;
    }
    dp.dstate.fragment_counter = dp.fragment_counter ? dp.fragment_counter.gpuAddress : 0;
    dp.dstate.first_sample = 0;
    dp.dstate.total_samples = dp.samples;
    dp.dstate.sample_places[0] = uint32_t(dp.pt.sample_locations);
    dp.dstate.sample_places[1] = uint32_t(dp.pt.sample_locations >> 32);
    /* Polygon offset in the fragment program (shader_depth_bias): a unit one step of the format (depth_probe). */
    if (dp.has_depth && shader_depth_bias(*in.regs, in.call.topology)) {
        const float step = in.depth_target.format == 0x13 ? 1.0f / 65536.0f : 1.0f / 16777216.0f;
        dp.dstate.zbias_units = reg_float(*in.regs, kDepthBias) * step;
        dp.dstate.zbias_slope = reg_float(*in.regs, kSlopeScaleDepthBias);
        dp.dstate.zbias_clamp = reg_float(*in.regs, kDepthBiasClamp);
    }
    /* The blend constant, of targets the fragment program blends. */
    if (shader_blend_targets(*in.regs)) {
        for (uint32_t c = 0; c < 4; c++) {
            dp.dstate.blend_color[c] = reg_float(*in.regs, kBlendColor + c);
        }
    }
}

void MetalRenderer::draw_stage_storage(DrawInput &in, DrawPlan &dp)
{
    DrawScratch &sc = draw_scratch_;
    size_t ssbo_cursor = 0;
    const size_t vs_ssbos = in.pipeline->info[0].storage_buffers_descriptors.size();
    const size_t tcs_ssbos =
        in.pipeline->present[1] ? in.pipeline->info[1].storage_buffers_descriptors.size() : 0;
    const size_t tes_ssbos =
        in.pipeline->present[2] ? in.pipeline->info[2].storage_buffers_descriptors.size() : 0;
    const size_t gs_ssbos = dp.has_gs ? in.pipeline->info[3].storage_buffers_descriptors.size() : 0;
    const size_t fs_ssbos = in.pipeline->info[4].storage_buffers_descriptors.size();
    for (auto &l : sc.ssbo_lists) {
        l.clear();
    }
    sc.ssbos.clear();
    auto stage_ssbos = [&](size_t count, std::vector<StorageBind> *dst) {
        for (size_t i = 0; i < count && ssbo_cursor < in.storage_buffers.size(); i++, ssbo_cursor++) {
            const auto &b = in.storage_buffers[ssbo_cursor];
            bool kept = true;
            /* In the memory of one before: its buffer (StorageBufferData::alias). */
            id<MTLBuffer> buf = b.alias >= 0 ? dp.ssbo_bufs[b.alias] : storage_buffer(b, kept);
            sc.ssbos.push_back({ buf, b.bound_offset(in.storage_buffers) });
            if (dst) {
                dst->push_back(sc.ssbos.back());
            }
            dp.ssbo_bufs.push_back(buf);
            dp.ssbo_kept.push_back(kept);
            dp.ssbo_written |= b.written && b.bytes();
        }
    };
    stage_ssbos(vs_ssbos, &dp.vs_ssbo_list);
    stage_ssbos(tcs_ssbos, &dp.tcs_ssbo_list);
    stage_ssbos(tes_ssbos, &dp.tes_ssbo_list);
    stage_ssbos(gs_ssbos, &dp.gs_ssbo_list);
    stage_ssbos(fs_ssbos, &dp.fs_ssbo_list);
    stage_ssbos(SIZE_MAX, nullptr); /* after the programs' own: their image buffers' (ImageData::storage) */
    /* What this draw reads, for the pass it goes in (render_encoder). */
    draw_reads_.clear();
    draw_reads_pass_ = 0;
    for (size_t i = 0; i < dp.ssbo_bufs.size(); i++) {
        if (in.storage_buffers[i].read) {
            draw_reads_.push_back(dp.ssbo_bufs[i]);
        }
    }
    for (uint32_t t = in.streams_touched; t; t &= t - 1) {
        const VertexStreamData &d = in.streams[__builtin_ctz(t)];
        AsyncRead *r = nullptr;
        if (const ReadBuf *rb = d.read_ticket ? readbacks_.read_buffer(d.read_ticket, d.read_index, r) : nullptr) {
            draw_reads_.push_back(rb->buf);
        }
    }
    for (const TextureData &t : in.textures) {
        if (id<MTLBuffer> buf = t.from_ticket ? readbacks_.claimed(t.from_ticket, t.from_index) : nil) {
            draw_reads_.push_back(buf);
        }
    }
}

void MetalRenderer::draw_stage_indices(DrawInput &in, DrawPlan &dp)
{
    leave_out_restarts(in);
    const DrawCall &call = in.call;
    if (call.indexed && !call.count) {
        return; /* (nothing but restarts) */
    }
    /*
     * Primitive restart: the hardware restarts at an index equal to the restart index, if enabled; Metal
     * at all ones, always. So the restart index becomes all ones, and all ones that is not it, of 16-bit
     * indices, 32-bit ones (of 32-bit ones, never a vertex drawn, it stays).
     */
    dp.restart = (*in.regs)[kPrimitiveRestartEnable] & 1;
    dp.restart_index = (*in.regs)[kPrimitiveRestartIndex];
    if (call.indices_ticket) {
        dp.idx_slice = pending_indices(in);
        dp.itype = MTLIndexTypeUInt32;
        return;
    }
    ReadBytes restarted;
    bool widen_indices = false;
    /*
     * In a buffer region (DrawInput::index_region): drawn from as they are if no index needs changing
     * for Metal (what they hold scanned once, kept_holds), else changed from a copy as any.
     */
    bool kept_indices = false;
    auto region = call.indexed && in.index_region && call.index_format != kIndexU8
                      ? uniform_regions_.find(in.index_region)
                      : uniform_regions_.end();
    if (region != uniform_regions_.end() &&
        uint64_t(in.index_offset) + in.index_size <= region->second.bytes) {
        UniformRegion &g = region->second;
        IndexHeld &k = index_held(in.index_region, in.index_offset, in.index_size, g.version);
        const void *data = static_cast<const uint8_t *>([g.buffer contents]) + in.index_offset;
        bool as_they_are;
        if (call.index_format == kIndexU16) {
            as_they_are = !(dp.restart && dp.restart_index != 0xffff && kept_holds(k, 2, dp.restart_index, data)) &&
                          ((dp.restart && dp.restart_index == 0xffff) || !kept_holds(k, 2, 0xffff, data));
        } else {
            as_they_are = !(dp.restart && dp.restart_index != 0xffffffffu && kept_holds(k, 4, dp.restart_index, data));
        }
        if (as_they_are) {
            /* Owned: released (the reference taken here) once the GPU is done with it. */
            dp.idx_slice = region_use(g, in.index_offset, in.index_size);
            dp.itype = call.index_format == kIndexU16 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
            kept_indices = true;
        }
    }
    if (!kept_indices && call.indexed) {
        cpu_indices(in);
    }
    if (kept_indices) {
    } else if (call.indexed && call.index_format == kIndexU16) {
        const size_t n = in.indices.size() / 2;
        const auto *p16 = reinterpret_cast<const uint16_t *>(in.indices.data());
        bool remap = false, widen = false;
        for (size_t k = 0; k < n && !widen; k++) {
            remap |= dp.restart && p16[k] == dp.restart_index && dp.restart_index != 0xffff;
            widen |= p16[k] == 0xffff && !(dp.restart && dp.restart_index == 0xffff);
        }
        if (widen) {
            restarted.resize(n * 4);
            auto *p32 = reinterpret_cast<uint32_t *>(restarted.data());
            for (size_t k = 0; k < n; k++) {
                p32[k] = dp.restart && p16[k] == dp.restart_index ? 0xffffffffu : p16[k];
            }
        } else if (remap) {
            restarted.assign(in.indices.begin(), in.indices.end());
            auto *q16 = reinterpret_cast<uint16_t *>(restarted.data());
            for (size_t k = 0; k < n; k++) {
                q16[k] = q16[k] == dp.restart_index ? 0xffff : q16[k];
            }
        }
        widen_indices = widen;
    } else if (call.indexed && call.index_format != kIndexU8 && dp.restart && dp.restart_index != 0xffffffffu) {
        const size_t n = in.indices.size() / 4;
        const auto *p32 = reinterpret_cast<const uint32_t *>(in.indices.data());
        if (std::find(p32, p32 + n, dp.restart_index) != p32 + n) {
            restarted.resize(n * 4);
            auto *q32 = reinterpret_cast<uint32_t *>(restarted.data());
            for (size_t k = 0; k < n; k++) {
                q32[k] = p32[k] == dp.restart_index ? 0xffffffffu : p32[k];
            }
        }
    }
    const ReadBytes &indices = restarted.empty() ? in.indices : restarted;
    if (call.indexed && !kept_indices) {
        if (call.index_format == kIndexU8) {
            std::vector<uint16_t> expanded(in.indices.size());
            for (size_t k = 0; k < in.indices.size(); k++) {
                expanded[k] = dp.restart && in.indices[k] == dp.restart_index ? 0xffff : in.indices[k];
            }
            dp.idx_slice = pool_.stage_shared(expanded.data(), expanded.size() * 2);
            dp.itype = MTLIndexTypeUInt16;
        } else if (call.index_format == kIndexU16 && !widen_indices) {
            dp.idx_slice = pool_.stage_shared(indices.data(), indices.size());
            dp.itype = MTLIndexTypeUInt16;
        } else {
            dp.idx_slice = pool_.stage_shared(indices.data(), indices.size());
            dp.itype = MTLIndexTypeUInt32;
        }
    }
}

void MetalRenderer::draw_stage_images(DrawInput &in, DrawPlan &dp)
{
    auto count_stage_tex = [](const Shader::Info &si) {
        size_t n = 0;
        for (const auto &d : si.texture_buffer_descriptors) n += d.count;
        for (const auto &d : si.texture_descriptors) n += d.count;
        /* and the images after them */
        for (const auto &d : si.image_buffer_descriptors) n += d.count;
        for (const auto &d : si.image_descriptors) n += d.count;
        return n;
    };
    /* The images, bound at their units as textures are (texture_binds). */
    /* Atomics on a texture not made for them on a copy, copied in before the draw's pass, back after. */
    dp.image_tex = texture_cache_.stage_images(in.images, draw_scratch_.ssbos, dp.image_bufs, dp.image_temps,
                                               &dp.atomic_copies);
    if (!dp.atomic_copies.empty()) {
        end_pass();
        rec([atomic_copies = dp.atomic_copies](EncCtx &x) {
            TextureCache::encode_atomic_copies(x, atomic_copies, false);
        });
    }
    for (size_t i = 0; i < in.images.size(); i++) {
        dp.need_wait |= dp.image_bufs[i] && in.images[i].written;
    }
    dp.vs_tex_count = count_stage_tex(in.pipeline->info[0]);
    /* The units of the stages after it: tessellation's, then the geometry program's. */
    dp.tcs_tex_count = in.pipeline->present[1] ? count_stage_tex(in.pipeline->info[1]) : 0;
    dp.tes_tex_count = in.pipeline->present[2] ? count_stage_tex(in.pipeline->info[2]) : 0;
    dp.gs_tex_count = dp.has_gs ? count_stage_tex(in.pipeline->info[3]) : 0;
    dp.fs_tex_first = dp.vs_tex_count + dp.tcs_tex_count + dp.tes_tex_count + dp.gs_tex_count;
    /* The fragment textures' sampler LOD bias (TSC word 1, signed 5.8 fixed point), by slot. */
    for (const TextureData &t : in.textures) {
        const size_t first = dp.fs_tex_first;
        if (t.unit >= first && t.unit - first < 32) {
            dp.dstate.lod_bias[t.unit - first] = float(int32_t(t.tsc[1] << 7) >> 19) / 256.0f;
        }
    }

    /*
     * The draw's bindings, resolved now: its ops only encode them (encode_binds). Room for as many as
     * these make reserved (a draw's op takes its list away, so it was grown anew each draw).
     */
    dp.binds_hint = dp.vertex_slices.size() + dp.ubo_slices.size() + in.storage_buffers.size() + 5 +
                              2 * in.textures.size() + in.images.size();
}

void MetalRenderer::vertex_binds(std::vector<Bind> &binds, const DrawPlan &dp)
{
    for (size_t i = 0; i < dp.vertex_slices.size(); i++) {
        const UmaSlice &s = dp.vertex_slices[i];
        if (dp.vertex_slots[i] == DrawPlan::kTableSlice) {
            if (s.buffer) {
                binds.push_back(Bind::of_buffer(Bind::kVertexUse, 0, s.buffer, 0));
            }
            continue;
        }
        binds.push_back(s.buffer ? Bind::of_buffer(Bind::kVertexBuffer, dp.vertex_slots[i], s.buffer, s.offset)
                                 : Bind::of_buffer(Bind::kVertexBuffer, dp.vertex_slots[i], stand_ins_.zero_buf(), 0));
    }
    if (dp.stream_table) {
        binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, dp.stream_table_slot, dp.stream_table, 0));
    }
}

void MetalRenderer::ubo_binds(std::vector<Bind> &binds, Bind::Kind kind, Shader::Stage stage,
                              const std::vector<UmaSlice> &slices, size_t num_storage)
{
        const uint32_t storage_slots =
            Shader::Backend::MSL::StorageSlots(stage, uint32_t(num_storage), uint32_t(slices.size()));
        for (size_t i = 0; i < slices.size(); i++) {
            const uint32_t slot = Shader::Backend::MSL::UniformBufferSlot(stage, uint32_t(i), storage_slots);
            if (slot == Shader::Backend::MSL::kNoBufferSlot) {
                continue; /* not translated so */
            }
            binds.push_back(slices[i].buffer ? Bind::of_buffer(kind, slot, slices[i].buffer, slices[i].offset)
                                             : Bind::of_buffer(kind, slot, stand_ins_.zero_buf(), 0));
        }
}

void MetalRenderer::texture_binds(const DrawInput &in, const DrawPlan &dp, std::vector<Bind> &binds, Bind::Kind kind,
                                  size_t from, size_t to)
{
        /* Coverage textures past the slots: in the sampler table instead (sampler_table). */
        const bool coverage_table =
            Shader::Backend::MSL::CoverageTable(uint32_t(coverage_count(in.textures, from, to)));
        for (const TextureData &t : in.textures) {
            if (t.unit < from || t.unit >= to) {
                continue;
            }
            id<MTLTexture> tex = stand_ins_.texture(t);
            id<MTLSamplerState> samp = stand_ins_.sampler();
            if (t.key) {
                if (id<MTLTexture> found = texture_cache_.texture_of(t)) {
                    tex = texture_cache_.sampled(found);
                    samp = samplers_.get(t.tic, t.tsc, t.coverage >= 0);
                }
            }
            binds.push_back(Bind::of_texture(kind, t.unit - from, tex, samp));
            if (t.coverage >= 0 && !coverage_table) {
                binds.push_back(Bind::of_texture(
                    kind, Shader::Backend::MSL::kCoverageTextureBase + uint32_t(t.coverage), coverage_for(tex), nil));
            }
        }
        if (kind == Bind::kFragmentTexture && in.pipeline->depth_bounds) {
            /* (Never sampled: nil, if no copy, reads 0.) */
            binds.push_back(Bind::of_texture(kind, Shader::Backend::MSL::kDepthBoundsTextureIndex, depth_bounds_copy_,
                                             nil));
        }
        for (size_t i = 0; i < in.images.size(); i++) {
            if (in.images[i].unit >= from && in.images[i].unit < to) {
                binds.push_back(Bind::of_texture(kind, in.images[i].unit - from, dp.image_tex[i], nil));
                if (in.images[i].atomic) {
                    binds.push_back(atomic_use(kind == Bind::kVertexTexture    ? Bind::kVertexUse
                                               : kind == Bind::kComputeTexture ? Bind::kComputeUse
                                                                               : Bind::kFragmentUse,
                                               dp.image_tex[i]));
                }
            }
        }
}

} // namespace tegra_gpu::metal::impl
