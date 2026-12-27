/*
 * Tegra X1 GM20B GPU core: Metal renderer. Tessellated draws (by Metal's tessellator or in software) and draws with a geometry program.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

/* The geometry kernel's parameters (its GsParams). */
struct GsParamsHost {
    uint32_t prim_count;
    uint32_t vid_count;
    uint32_t instance_count;
    uint32_t prim_base; /* the primitive id of its first primitive (draw_by_primitives) */
    uint32_t ids_after; /* whether each primitive's id follows the primitives' vertices (else prim_base + index) */
};

/* The tessellation programs' parameters (their TessParams). */
struct TessParamsHost {
    uint32_t patch_count;
    uint32_t vid_count;
    uint32_t instance_count;
    uint32_t patch_vertices; /* the input patch's control points */
    uint32_t cp_count;       /* the control program's output control points */
    uint32_t cp_direct;      /* whether those are the evaluation program's (else the vertex capture's) */
    uint32_t patch_stride;   /* the words of a patch's values (0: one for all) */
    uint32_t patch_base;     /* the primitive id of its first patch (draw_by_primitives) */
};

void MetalRenderer::draw_tessellated_software(DrawInput &in, DrawPlan &dp)
{
    const DrawCall &call = in.call;
    namespace MSL = Shader::Backend::MSL;
    const uint32_t tess = (*in.regs)[kTessellationParameters];
    const uint32_t patch_count = uint32_t(dp.prims.size() / dp.prim_vertices);
    id<MTLBuffer> cap_buf = pool_.acquire_shared(dp.capture_bytes);
    const uint32_t header[MSL::kCaptureHeaderWords] = {
        call.base_instance, dp.vid_base, dp.vid_count, call.instance_count
    };
    std::memcpy([cap_buf contents], header, sizeof(header));
    UmaSlice prim_slice = pool_.stage_shared(dp.prims.data(), dp.prims.size() * 4);
    const size_t patch_bytes = size_t(dp.has_tcs ? dp.tess_regions : 1) * MSL::kTessPatchWords * 4;
    id<MTLBuffer> patch_buf = pool_.acquire_shared(patch_bytes);
    std::memset([patch_buf contents], 0, patch_bytes);
    id<MTLBuffer> tcs_out_buf = dp.has_tcs ? pool_.acquire_shared(std::max<size_t>(dp.tcs_out_bytes, 16)) : nil;
    const uint32_t cp_count = dp.has_tcs ? in.pipeline->tess_output_vertices : dp.prim_vertices;
    const TessParamsHost tcs_params{ patch_count, dp.vid_count, call.instance_count, dp.prim_vertices,
                                     cp_count, 0, MSL::kTessPatchWords, dp.part_base };
    const TessParamsHost tes_params{ patch_count, dp.vid_count, call.instance_count, dp.prim_vertices,
                                     cp_count, dp.has_tcs ? 1u : 0u, dp.has_tcs ? MSL::kTessPatchWords : 0,
                                     dp.part_base };
    if (!dp.has_tcs) {
        std::memcpy([patch_buf contents], &(*in.regs)[kTessellationLod0], 6 * sizeof(float));
    }
    UmaSlice tcs_params_slice = pool_.stage_shared(&tcs_params, sizeof(tcs_params));
    UmaSlice tes_params_slice = pool_.stage_shared(&tes_params, sizeof(tes_params));
    std::vector<id<MTLBuffer>> tess_bufs = { cap_buf, patch_buf };
    if (tcs_out_buf) {
        tess_bufs.push_back(tcs_out_buf);
    }
    std::vector<UmaSlice> tess_slices = { prim_slice, tcs_params_slice, tes_params_slice };

    end_pass(); /* the capture and the kernel go first */
    std::vector<Bind> cap;
    vertex_binds(cap, dp);
    if (dp.need_zero_vbuf) {
        cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, dp.zero_vbuf_slot, stand_ins_.zero_vbuf(), 0));
    }
    ubo_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list, dp.vs_ssbo_list.size());
    storage_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list.size(), MSL::kStorageBufferBase,
                  dp.vs_ssbo_list);
    cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kGsCaptureBufferIndex, cap_buf, 0));
    texture_binds(in, dp, cap, Bind::kVertexTexture, 0, dp.vs_tex_count);
    sampler_table(cap, Bind::kVertexBuffer, in.pipeline->info[0], in.textures, 0);
    std::vector<Bind> comp;
    if (dp.has_tcs) {
        ubo_binds(comp, Bind::kComputeBuffer, Shader::Stage::TessellationControl, dp.tcs_ubo_list,
                  dp.tcs_ssbo_list.size());
        storage_binds(comp, Bind::kComputeBuffer, Shader::Stage::TessellationControl, dp.tcs_ubo_list.size(),
                      MSL::kStorageBufferBase, dp.tcs_ssbo_list);
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessInputBufferIndex, cap_buf,
                                       sizeof(header)));
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessOutputBufferIndex, tcs_out_buf, 0));
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessPatchBufferIndex, patch_buf, 0));
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessParamsBufferIndex,
                                       tcs_params_slice.buffer, tcs_params_slice.offset));
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessVertexBufferIndex,
                                       prim_slice.buffer, prim_slice.offset));
        texture_binds(in, dp, comp, Bind::kComputeTexture, dp.vs_tex_count, dp.vs_tex_count + dp.tcs_tex_count);
        sampler_table(comp, Bind::kComputeBuffer, in.pipeline->info[1], in.textures, dp.vs_tex_count);
    }
    const MTLSize groups = MTLSizeMake(patch_count, call.instance_count, 1);
    const MTLSize threads = MTLSizeMake(in.pipeline->tess_output_vertices, 1, 1);
    rec([pt = dp.pt, vs_cap_pso = dp.vs_cap_pso, cap = std::move(cap), dstate = dp.dstate, call, idx = dp.idx_slice,
         itype = dp.itype,
         tcs_pso = dp.has_tcs ? dp.mod->tcs_pso : nil, comp = std::move(comp), groups, threads](EncCtx &x) {
        encode_vertex_capture(x, pt, vs_cap_pso, cap, dstate, call, idx, itype);
        if (!tcs_pso) {
            return;
        }
        id<MTLComputeCommandEncoder> c = [x.cmd() computeCommandEncoder];
        [c setComputePipelineState:tcs_pso];
        encode_binds(c, comp);
        [c dispatchThreadgroups:groups threadsPerThreadgroup:threads];
        [c endEncoding];
    });
    if (dp.has_tcs) {
        flush_cmd(true); /* the levels it wrote */
        draw_cmd();
    }

    /* Each patch (of each instance: its region) tessellated; its points' (u, v, region). */
    std::vector<float> uv, domain;
    /* The first primitive of each instance's patches (a geometry program's ids start again at each instance). */
    std::vector<uint32_t> instance_prims;
    const auto *levels = static_cast<const float *>([patch_buf contents]);
    /* The most points and primitives a patch made (an instance's: at most patch_count times). */
    size_t region_points = 0, region_prims = 0;
    for (uint32_t r = 0; r < dp.tess_regions; r++) {
        const size_t first = uv.size() / 2, first_prim = dp.tess_list.size() / dp.tess_vpp;
        if (dp.has_gs && call.instance_count > 1 && r % std::max(patch_count, 1u) == 0) {
            instance_prims.push_back(uint32_t(first_prim));
        }
        tessellate(tess, levels + (dp.has_tcs ? size_t(r) * MSL::kTessPatchWords : 0), uint32_t(first), uv,
                   dp.tess_list);
        region_points = std::max(region_points, uv.size() / 2 - first);
        region_prims = std::max(region_prims, dp.tess_list.size() / dp.tess_vpp - first_prim);
        float region;
        std::memcpy(&region, &r, sizeof(region));
        for (size_t k = first; k < uv.size() / 2; k++) {
            domain.insert(domain.end(), { uv[2 * k], uv[2 * k + 1], region, 0.0f });
        }
    }
    const uint32_t points = uint32_t(uv.size() / 2);
    dp.tes_layout.emplace(in.pipeline->info[2].stores, false);
    const size_t tes_cap_bytes = MSL::kCaptureHeaderWords * 4 + size_t(points) * dp.tes_layout->words * 4;
    const uint32_t tess_prims = uint32_t(dp.tess_list.size() / dp.tess_vpp);
    uint64_t gs_prim_regions = 0;
    if (dp.has_gs) {
        gs_prim_regions = uint64_t(tess_prims) * in.pipeline->gs_invocations;
        dp.gs_max_vertices = std::max(in.pipeline->gs_output_vertices, 1u);
        const uint64_t per = in.pipeline->gs_output_topology == Shader::OutputTopology::PointList
                                 ? dp.gs_max_vertices : 2 * dp.gs_max_vertices;
        dp.gs_regions = uint32_t(std::min<uint64_t>(gs_prim_regions, UINT32_MAX));
        dp.gs_out_bytes = size_t(gs_prim_regions * dp.gs_max_vertices * dp.gs_layout->words * 4);
        dp.gs_index_count = size_t(gs_prim_regions * per);
    }
    const bool tes_captured = dp.has_gs || in.stream_out || in.pipeline->tes_captures;
    if ((tes_captured && tes_cap_bytes > kMaxCaptureBytes) || dp.gs_out_bytes > kMaxCaptureBytes ||
        dp.gs_index_count > UINT32_MAX / 4) {
        dp.tess_prims_dropped = true;
        tess_parts(in, dp, patch_count, region_points, region_prims, gs_prim_regions, tes_captured);
    }
    if (!dp.tess_prims_dropped) {
        queries_.count(Counter::kTessInvocations, points);
        queries_.count(Counter::kTessPrimitives, tess_prims);
    }
    if (!tess_prims || dp.tess_prims_dropped) {
        dp.tess_list.clear();
    } else {
        UmaSlice domain_slice = pool_.stage_shared(domain.data(), domain.size() * 4);
        /* Instanced, for a geometry program: each primitive's id in its instance after the list. */
        const bool ids_after = instance_prims.size() > 1;
        if (ids_after) {
            const size_t list_words = dp.tess_list.size();
            dp.tess_list.resize(list_words + tess_prims);
            instance_prims.push_back(tess_prims);
            for (size_t i = 0; i + 1 < instance_prims.size(); i++) {
                for (uint32_t p = instance_prims[i]; p < instance_prims[i + 1]; p++) {
                    dp.tess_list[list_words + p] = p - instance_prims[i];
                }
            }
        }
        UmaSlice list_slice = pool_.stage_shared(dp.tess_list.data(), dp.tess_list.size() * 4);
        if (ids_after) {
            dp.tess_list.resize(dp.tess_list.size() - tess_prims);
        }
        tess_slices.insert(tess_slices.end(), { domain_slice, list_slice });
        /* The evaluation program's resources. */
        const size_t tes_tex_first = dp.vs_tex_count + dp.tcs_tex_count;
        auto tes_binds = [&](std::vector<Bind> &b) {
            b.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessInputBufferIndex,
                                        dp.has_tcs ? tcs_out_buf : cap_buf, dp.has_tcs ? 0 : sizeof(header)));
            b.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessPatchBufferIndex, patch_buf, 0));
            b.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessParamsBufferIndex,
                                        tes_params_slice.buffer, tes_params_slice.offset));
            b.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessVertexBufferIndex,
                                        prim_slice.buffer, prim_slice.offset));
            b.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessDomainBufferIndex,
                                        domain_slice.buffer, domain_slice.offset));
            ubo_binds(b, Bind::kVertexBuffer, Shader::Stage::TessellationEval, dp.tes_ubo_list,
                      dp.tes_ssbo_list.size());
            storage_binds(b, Bind::kVertexBuffer, Shader::Stage::TessellationEval, dp.tes_ubo_list.size(),
                          MSL::kStorageBufferBase, dp.tes_ssbo_list);
            texture_binds(in, dp, b, Bind::kVertexTexture, tes_tex_first, tes_tex_first + dp.tes_tex_count);
            sampler_table(b, Bind::kVertexBuffer, in.pipeline->info[2], in.textures, tes_tex_first);
        };
        /* Its capture: its points, one instance (VertexCapture's header). */
        id<MTLBuffer> tes_cap_buf = nil;
        /* Its geometry program's output, for points_after. */
        id<MTLBuffer> points_out = nil, points_idx = nil;
        if (dp.has_gs || in.stream_out || in.pipeline->tes_captures) {
            tes_cap_buf = pool_.acquire_shared(tes_cap_bytes);
            const uint32_t tes_header[MSL::kCaptureHeaderWords] = { 0, 0, points, 1 };
            std::memcpy([tes_cap_buf contents], tes_header, sizeof(tes_header));
        }
        DrawOp &d = take_draw_op();
        d.binds.reserve(dp.binds_hint);
        d.pso = dp.pso;
        d.pending = dp.pso_async;
        d.stall_why = stall_why_;
        d.stall_id = in.pipeline->id;
        d.dstate = dp.dstate;
        d.fragment_counter = dp.fragment_counter;
        if (dp.has_gs) {
            id<MTLBuffer> gs_out_buf = pool_.acquire_shared(std::max<size_t>(dp.gs_out_bytes, 16));
            id<MTLBuffer> gs_idx_buf =
        pool_.acquire_shared(dp.gs_index_count * (in.pipeline->gs_streams ? 2 : 1) * 4); /* other streams' past */
            id<MTLBuffer> counter_buf = pool_.acquire_shared(4);
            std::memset([counter_buf contents], 0, 4);
            std::vector<Bind> tcap;
            tes_binds(tcap);
            tcap.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kGsCaptureBufferIndex, tes_cap_buf, 0));
            const size_t gs_tex_first = dp.vs_tex_count + dp.tcs_tex_count + dp.tes_tex_count;
            /* Its primitive ids going on from the parts before (draw_by_primitives). */
            const GsParamsHost gsp{ tess_prims, points, 1, prim_part_ ? part_tess_prims_ : 0, ids_after };
            part_tess_prims_ += tess_prims;
            std::vector<Bind> gcomp;
            ubo_binds(gcomp, Bind::kComputeBuffer, Shader::Stage::Geometry, dp.gs_ubo_list,
                      dp.gs_ssbo_list.size());
            storage_binds(gcomp, Bind::kComputeBuffer, Shader::Stage::Geometry, dp.gs_ubo_list.size(),
                          MSL::kStorageBufferBase, dp.gs_ssbo_list);
            gcomp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kGsInputBufferIndex, tes_cap_buf,
                                            sizeof(header)));
            gcomp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kGsOutputBufferIndex, gs_out_buf, 0));
            gcomp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kGsOutputIndexBufferIndex,
                                            gs_idx_buf, 0));
            gcomp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kGsPrimitiveBufferIndex,
                                            list_slice.buffer, list_slice.offset));
            gcomp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kGsCounterBufferIndex, counter_buf,
                                            0));
            texture_binds(in, dp, gcomp, Bind::kComputeTexture, gs_tex_first, gs_tex_first + dp.gs_tex_count);
            sampler_table(gcomp, Bind::kComputeBuffer, in.pipeline->info[3], in.textures, gs_tex_first);
            const NSUInteger tg = std::min<NSUInteger>(dp.mod->gs_pso.maxTotalThreadsPerThreadgroup, 64);
            const MTLSize grid = MTLSizeMake(tess_prims, 1, in.pipeline->gs_invocations);
            DrawCall points_call;
            points_call.count = points;
            end_pass();
            rec([pt = dp.pt, tes_cap_pso = dp.tes_cap_pso, tcap = std::move(tcap), dstate = dp.dstate, points_call,
                 gs_pso = dp.mod->gs_pso, gcomp = std::move(gcomp), gsp, grid, tg](EncCtx &x) {
                encode_vertex_capture(x, pt, tes_cap_pso, tcap, dstate, points_call, UmaSlice{},
                                      MTLIndexTypeUInt32);
                id<MTLComputeCommandEncoder> c = [x.cmd() computeCommandEncoder];
                [c setComputePipelineState:gs_pso];
                encode_binds(c, gcomp);
                [c setBytes:&gsp length:sizeof(gsp) atIndex:MSL::kGsParamsBufferIndex];
                [c dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                [c endEncoding];
            });
            const auto out_topo = in.pipeline->gs_output_topology;
            dynamic_state(d.dynamic, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height,
                          dp.has_depth, dp.has_stencil,
                          out_topo == Shader::OutputTopology::PointList   ? Topology::Points
                          : out_topo == Shader::OutputTopology::LineStrip ? Topology::LineStrip
                                                                          : Topology::TriangleStrip,
                          dp.rt_guest_formats, dp.depth_attached);
            d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kGsPassthroughBufferIndex,
                                              gs_out_buf, 0));
            d.prim = out_topo == Shader::OutputTopology::PointList   ? MTLPrimitiveTypePoint
                     : out_topo == Shader::OutputTopology::LineStrip ? MTLPrimitiveTypeLineStrip
                                                                     : MTLPrimitiveTypeTriangleStrip;
            d.count = dp.gs_index_count;
            d.buffer = gs_idx_buf;
            points_out = gs_out_buf;
            points_idx = gs_idx_buf;
            tess_bufs.push_back(tes_cap_buf);
            queries_.keep_primitive_counter(counter_buf);
            if (in.stream_out) {
                dp.stream_out_bufs = { gs_out_buf, gs_idx_buf }; /* read once done */
            } else {
                tess_bufs.push_back(gs_out_buf);
                tess_bufs.push_back(gs_idx_buf);
            }
        } else {
            dynamic_state(d.dynamic, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height,
                          dp.has_depth, dp.has_stencil,
                          dp.tess_vpp == 1 ? Topology::Points
                          : dp.tess_vpp == 2 ? Topology::Lines
                                          : Topology::Triangles,
                          dp.rt_guest_formats, dp.depth_attached);
            tes_binds(d.binds);
            if (tes_cap_buf) {
                /* transform feedback: captured too, read once done */
                d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kGsCaptureBufferIndex,
                                                  tes_cap_buf, 0));
                if (in.stream_out) {
                    dp.stream_out_bufs = { tes_cap_buf, nil };
                } else {
                    tess_bufs.push_back(tes_cap_buf);
                }
            }
            d.prim = *dp.prim;
            d.count = dp.tess_list.size();
            d.buffer = list_slice.buffer;
            d.offset = list_slice.offset;
            queries_.count(Counter::kPrimitivesOut, tess_prims);
        }
        const size_t fs_first = dp.has_gs ? dp.fs_tex_first : dp.vs_tex_count + dp.tcs_tex_count + dp.tes_tex_count;
        ubo_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list, dp.fs_ssbo_list.size());
        storage_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list.size(),
                      MSL::kStorageBufferBase, dp.fs_ssbo_list);
        texture_binds(in, dp, d.binds, Bind::kFragmentTexture, fs_first, SIZE_MAX);
        sampler_table(d.binds, Bind::kFragmentBuffer, in.pipeline->info[4], in.textures, fs_first);
        d.call = DrawOp::kIndexed;
        d.index_type = MTLIndexTypeUInt32;
        d.instances = 1;
        if (dp.points_after) {
            /*
             * Polygon mode point: the triangles' vertices (the geometry program's, once written; or
             * the tessellation's, of the face drawn as the evaluation program's capture tells).
             */
            std::vector<uint32_t> drawn;
            if (dp.has_gs) {
                flush_cmd(true);
                draw_cmd();
                drawn = triangle_points(*in.regs, *dp.gs_layout,
                                        static_cast<const float *>([points_out contents]),
                                        static_cast<const uint32_t *>([points_idx contents]),
                                        dp.gs_index_count, true, dp.points_cull_one);
            } else if (dp.points_cull_one && dp.tes_points_pso && tes_cap_buf) {
                std::vector<Bind> tcap;
                tes_binds(tcap);
                tcap.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kGsCaptureBufferIndex, tes_cap_buf, 0));
                DrawCall points_call;
                points_call.count = points;
                end_pass();
                rec([pt = dp.pt, tes_points_pso = dp.tes_points_pso, tcap = std::move(tcap), dstate = dp.dstate,
                     points_call](EncCtx &x) {
                    encode_vertex_capture(x, pt, tes_points_pso, tcap, dstate, points_call, UmaSlice{},
                                          MTLIndexTypeUInt32);
                });
                flush_cmd(true);
                draw_cmd();
                drawn = triangle_points(*in.regs, *dp.tes_layout,
                                        static_cast<const float *>([tes_cap_buf contents]) +
                                            MSL::kCaptureHeaderWords,
                                        dp.tess_list.data(), dp.tess_list.size(), false, true);
            } else {
                drawn = dp.tess_list;
            }
            draw_points(d, drawn, tess_slices);
            dynamic_state(d.dynamic, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height,
                          dp.has_depth, dp.has_stencil, Topology::Points, dp.rt_guest_formats,
                          dp.depth_attached);
        }
        render_encoder(dp.pt, in);
        rec([this, p = &d](EncCtx &x) { encode_draw(x, *p); give_draw_op(p); });
    }
    for (const UmaSlice &s : tess_slices) {
        pending_slices_.push_back(s);
    }
    for (id<MTLBuffer> b : tess_bufs) {
        pending_bufs_.push_back(b);
    }
}

void MetalRenderer::tess_parts(const DrawInput &in, DrawPlan &dp, uint32_t patch_count, size_t region_points,
                               size_t region_prims, uint64_t gs_prim_regions, bool tes_captured)
{
    const DrawCall &call = in.call;
    /*
     * Drawn again in parts of as many instances as fit (each tessellated again, the vertex and
     * control programs run again: only if they write no memory).
     */
    const uint64_t points_bytes = uint64_t(region_points) * patch_count * dp.tes_layout->words * 4;
    const uint64_t prim_regions = uint64_t(region_prims) * patch_count * in.pipeline->gs_invocations;
    uint64_t fit = tes_captured ? kMaxCaptureBytes / std::max<uint64_t>(points_bytes, 1) : UINT64_MAX;
    if (dp.has_gs) {
        const uint64_t per = dp.gs_index_count / std::max<uint64_t>(gs_prim_regions, 1);
        fit = std::min({ fit, kMaxCaptureBytes / std::max<uint64_t>(prim_regions * dp.gs_max_vertices *
                                                                        dp.gs_layout->words * 4, 1),
                         (UINT32_MAX / 4) / std::max<uint64_t>(prim_regions * per, 1) });
    }
    /* Else each instance by itself, in parts of its patches. */
    const uint64_t patch_points_bytes = uint64_t(region_points) * dp.tes_layout->words * 4;
    const uint64_t patch_regions = uint64_t(region_prims) * in.pipeline->gs_invocations;
    uint64_t patch_fit =
        tes_captured ? kMaxCaptureBytes / std::max<uint64_t>(patch_points_bytes, 1) : UINT64_MAX;
    if (dp.has_gs) {
        const uint64_t per = dp.gs_index_count / std::max<uint64_t>(gs_prim_regions, 1);
        patch_fit = std::min({ patch_fit,
                               kMaxCaptureBytes / std::max<uint64_t>(patch_regions * dp.gs_max_vertices *
                                                                         dp.gs_layout->words * 4, 1),
                               (UINT32_MAX / 4) / std::max<uint64_t>(patch_regions * per, 1) });
    }
    const bool again = !writes_memory(in.pipeline->info[0]) &&
                       !(dp.has_tcs && writes_memory(in.pipeline->info[1]));
    if (call.instance_count > 1 && again && (fit >= 1 || patch_fit >= 1)) {
        dp.tess_retry_instances = uint32_t(std::clamp<uint64_t>(fit, 1, call.instance_count));
    } else if (call.instance_count == 1 && again && !prim_part_ && patch_fit >= 1 && patch_count > 1) {
        dp.tess_retry_patches = uint32_t(std::min<uint64_t>(patch_fit, patch_count));
    } else {
        core_.log_once("gpu: metal: unimplemented: tessellation of over %zu MiB an instance",
                       kMaxCaptureBytes >> 20);
    }
}

void MetalRenderer::draw_tessellated(DrawInput &in, DrawPlan &dp)
{
    const DrawCall &call = in.call;
    namespace MSL = Shader::Backend::MSL;
    const uint32_t patch_count = uint32_t(dp.prims.size() / dp.prim_vertices);
    const bool quads = ((*in.regs)[kTessellationParameters] & 3) == 2;
    const uint32_t factor_bytes = quads ? 12 : 8; /* MTL{Quad,Triangle}TessellationFactorsHalf */
    id<MTLBuffer> cap_buf = pool_.acquire_shared(dp.capture_bytes);
    const uint32_t header[MSL::kCaptureHeaderWords] = {
        call.base_instance, dp.vid_base, dp.vid_count, call.instance_count
    };
    std::memcpy([cap_buf contents], header, sizeof(header));
    UmaSlice prim_slice = pool_.stage_shared(dp.prims.data(), dp.prims.size() * 4);
    const size_t patch_bytes = size_t(dp.has_tcs ? dp.tess_regions : 1) * MSL::kTessPatchWords * 4;
    id<MTLBuffer> patch_buf = pool_.acquire_shared(patch_bytes);
    std::memset([patch_buf contents], 0, patch_bytes);
    id<MTLBuffer> factor_buf = pool_.acquire_shared(size_t(dp.has_tcs ? dp.tess_regions : 1) * factor_bytes);
    id<MTLBuffer> tcs_out_buf = dp.has_tcs ? pool_.acquire_shared(std::max<size_t>(dp.tcs_out_bytes, 16)) : nil;
    const uint32_t cp_count = dp.has_tcs ? in.pipeline->tess_output_vertices : dp.prim_vertices;
    const TessParamsHost tcs_params{ patch_count, dp.vid_count, call.instance_count, dp.prim_vertices,
                                     cp_count, 0, MSL::kTessPatchWords, dp.part_base };
    const TessParamsHost tes_params{ patch_count, dp.vid_count, call.instance_count, dp.prim_vertices,
                                     cp_count, dp.has_tcs ? 1u : 0u, dp.has_tcs ? MSL::kTessPatchWords : 0,
                                     dp.part_base };
    if (!dp.has_tcs) {
        /* The levels (outer 0-3, inner 0-1) as a patch's values, and as its factors. */
        float levels[6];
        std::memcpy(levels, &(*in.regs)[kTessellationLod0], sizeof(levels));
        std::memcpy([patch_buf contents], levels, sizeof(levels));
        __fp16 *f = static_cast<__fp16 *>([factor_buf contents]);
        if (quads) {
            for (uint32_t i = 0; i < 6; i++) {
                f[i] = __fp16(levels[i]);
            }
        } else {
            f[0] = __fp16(levels[0]), f[1] = __fp16(levels[1]), f[2] = __fp16(levels[2]);
            f[3] = __fp16(levels[4]);
        }
    }
    UmaSlice tcs_params_slice = pool_.stage_shared(&tcs_params, sizeof(tcs_params));
    UmaSlice tes_params_slice = pool_.stage_shared(&tes_params, sizeof(tes_params));

    end_pass(); /* the capture and the kernels go first */
    std::vector<Bind> cap;
    vertex_binds(cap, dp);
    if (dp.need_zero_vbuf) {
        cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, dp.zero_vbuf_slot, stand_ins_.zero_vbuf(), 0));
    }
    ubo_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list, dp.vs_ssbo_list.size());
    storage_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list.size(), MSL::kStorageBufferBase,
                  dp.vs_ssbo_list);
    cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kGsCaptureBufferIndex, cap_buf, 0));
    texture_binds(in, dp, cap, Bind::kVertexTexture, 0, dp.vs_tex_count);
    sampler_table(cap, Bind::kVertexBuffer, in.pipeline->info[0], in.textures, 0);

    std::vector<Bind> comp, factors;
    if (dp.has_tcs) {
        ubo_binds(comp, Bind::kComputeBuffer, Shader::Stage::TessellationControl, dp.tcs_ubo_list,
                  dp.tcs_ssbo_list.size());
        storage_binds(comp, Bind::kComputeBuffer, Shader::Stage::TessellationControl, dp.tcs_ubo_list.size(),
                      MSL::kStorageBufferBase, dp.tcs_ssbo_list);
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessInputBufferIndex, cap_buf,
                                       sizeof(header)));
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessOutputBufferIndex, tcs_out_buf, 0));
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessPatchBufferIndex, patch_buf, 0));
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessParamsBufferIndex,
                                       tcs_params_slice.buffer, tcs_params_slice.offset));
        comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessVertexBufferIndex,
                                       prim_slice.buffer, prim_slice.offset));
        texture_binds(in, dp, comp, Bind::kComputeTexture, dp.vs_tex_count, dp.vs_tex_count + dp.tcs_tex_count);
        sampler_table(comp, Bind::kComputeBuffer, in.pipeline->info[1], in.textures, dp.vs_tex_count);
        factors.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessPatchBufferIndex, patch_buf, 0));
        factors.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessOutputBufferIndex, factor_buf, 0));
        factors.push_back(Bind::of_buffer(Bind::kComputeBuffer, MSL::kTessParamsBufferIndex,
                                          tcs_params_slice.buffer, tcs_params_slice.offset));
    }
    const MTLSize groups = MTLSizeMake(patch_count, call.instance_count, 1);
    const MTLSize threads = MTLSizeMake(in.pipeline->tess_output_vertices, 1, 1);
    rec([pt = dp.pt, vs_cap_pso = dp.vs_cap_pso, cap = std::move(cap), dstate = dp.dstate, call, idx = dp.idx_slice,
         itype = dp.itype, tcs_pso = dp.has_tcs ? dp.mod->tcs_pso : nil, factors_pso = dp.mod->tess_factors_pso,
         comp = std::move(comp), factors = std::move(factors), groups, threads,
         regions = dp.tess_regions](EncCtx &x) {
        encode_vertex_capture(x, pt, vs_cap_pso, cap, dstate, call, idx, itype);
        if (!tcs_pso) {
            return;
        }
        id<MTLComputeCommandEncoder> c = [x.cmd() computeCommandEncoder];
        [c setComputePipelineState:tcs_pso];
        encode_binds(c, comp);
        [c dispatchThreadgroups:groups threadsPerThreadgroup:threads];
        [c memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [c setComputePipelineState:factors_pso];
        encode_binds(c, factors);
        const NSUInteger tg = std::min<NSUInteger>(factors_pso.maxTotalThreadsPerThreadgroup, 64);
        [c dispatchThreads:MTLSizeMake(regions, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [c endEncoding];
    });

    DrawOp &d = take_draw_op();
    d.binds.reserve(dp.binds_hint);
    d.pso = dp.pso;
    d.pending = dp.pso_async;
    d.stall_why = stall_why_;
    d.stall_id = in.pipeline->id;
    dynamic_state(d.dynamic, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height, dp.has_depth,
                  dp.has_stencil, Topology::Triangles, dp.rt_guest_formats, dp.depth_attached);
    d.dstate = dp.dstate;
    d.fragment_counter = dp.fragment_counter;
    d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessInputBufferIndex,
                                      dp.has_tcs ? tcs_out_buf : cap_buf, dp.has_tcs ? 0 : sizeof(header)));
    d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessPatchBufferIndex, patch_buf, 0));
    d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessParamsBufferIndex,
                                      tes_params_slice.buffer, tes_params_slice.offset));
    d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, MSL::kTessVertexBufferIndex, prim_slice.buffer,
                                      prim_slice.offset));
    ubo_binds(d.binds, Bind::kVertexBuffer, Shader::Stage::TessellationEval, dp.tes_ubo_list,
              dp.tes_ssbo_list.size());
    storage_binds(d.binds, Bind::kVertexBuffer, Shader::Stage::TessellationEval, dp.tes_ubo_list.size(),
                  MSL::kStorageBufferBase, dp.tes_ssbo_list);
    const size_t tes_tex_first = dp.vs_tex_count + dp.tcs_tex_count;
    texture_binds(in, dp, d.binds, Bind::kVertexTexture, tes_tex_first, tes_tex_first + dp.tes_tex_count);
    sampler_table(d.binds, Bind::kVertexBuffer, in.pipeline->info[2], in.textures, tes_tex_first);
    ubo_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list, dp.fs_ssbo_list.size());
    storage_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list.size(),
                  MSL::kStorageBufferBase, dp.fs_ssbo_list);
    texture_binds(in, dp, d.binds, Bind::kFragmentTexture, dp.fs_tex_first, SIZE_MAX);
    sampler_table(d.binds, Bind::kFragmentBuffer, in.pipeline->info[4], in.textures, dp.fs_tex_first);
    d.call = DrawOp::kPatches;
    d.first = cp_count;
    d.count = patch_count;
    d.instances = call.instance_count;
    d.factors = factor_buf;
    d.factor_instance_stride = dp.has_tcs ? NSUInteger(patch_count) * factor_bytes : 0;
    render_encoder(dp.pt, in);
    rec([this, p = &d](EncCtx &x) { encode_draw(x, *p); give_draw_op(p); });

    /* Its counters: of the registers' levels now, else of those the control program writes. */
    const uint32_t tess_params = (*in.regs)[kTessellationParameters];
    if (!dp.has_tcs) {
        const auto [points, tprims] =
            Queries::tessellation_size(tess_params, static_cast<const float *>([patch_buf contents]));
        const uint64_t patches = uint64_t(patch_count) * call.instance_count;
        queries_.count(Counter::kTessInvocations, points * patches);
        queries_.count(Counter::kTessPrimitives, tprims * patches);
        queries_.count(Counter::kPrimitivesOut, tprims * patches);
        pending_bufs_.push_back(patch_buf);
    } else {
        queries_.keep_tessellation_count(patch_buf, tess_params, dp.tess_regions);
    }
    pending_slices_.push_back(prim_slice);
    pending_slices_.push_back(tcs_params_slice);
    pending_slices_.push_back(tes_params_slice);
    for (id<MTLBuffer> b : { cap_buf, factor_buf, tcs_out_buf }) {
        if (b) {
            pending_bufs_.push_back(b);
        }
    }
}

void MetalRenderer::draw_geometry(DrawInput &in, DrawPlan &dp)
{
    const DrawCall &call = in.call;
    const uint32_t prim_count = uint32_t(dp.prims.size() / dp.prim_vertices);
    id<MTLBuffer> cap_buf = pool_.acquire_shared(dp.capture_bytes);
    const uint32_t header[Shader::Backend::MSL::kCaptureHeaderWords] = {
        call.base_instance, dp.vid_base, dp.vid_count, call.instance_count
    };
    std::memcpy([cap_buf contents], header, sizeof(header));
    id<MTLBuffer> gs_out_buf = pool_.acquire_shared(std::max<size_t>(dp.gs_out_bytes, 16));
    id<MTLBuffer> gs_idx_buf =
        pool_.acquire_shared(dp.gs_index_count * (in.pipeline->gs_streams ? 2 : 1) * 4); /* other streams' past */
    UmaSlice prim_slice = pool_.stage_shared(dp.prims.data(), dp.prims.size() * 4);
    id<MTLBuffer> counter_buf = pool_.acquire_shared(4);
    std::memset([counter_buf contents], 0, 4);

    end_pass(); /* the capture and the kernel go first */
    std::vector<Bind> cap;
    vertex_binds(cap, dp);
    if (dp.need_zero_vbuf) {
        cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, dp.zero_vbuf_slot, stand_ins_.zero_vbuf(), 0));
    }
    ubo_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list, dp.vs_ssbo_list.size());
    storage_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list.size(),
                  Shader::Backend::MSL::kStorageBufferBase, dp.vs_ssbo_list);
    cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, Shader::Backend::MSL::kGsCaptureBufferIndex,
                                  cap_buf, 0));
    texture_binds(in, dp, cap, Bind::kVertexTexture, 0, dp.vs_tex_count);
    sampler_table(cap, Bind::kVertexBuffer, in.pipeline->info[0], in.textures, 0);

    const GsParamsHost gsp{ prim_count, dp.vid_count, call.instance_count, dp.part_base, 0 };
    std::vector<Bind> comp;
    ubo_binds(comp, Bind::kComputeBuffer, Shader::Stage::Geometry, dp.gs_ubo_list, dp.gs_ssbo_list.size());
    storage_binds(comp, Bind::kComputeBuffer, Shader::Stage::Geometry, dp.gs_ubo_list.size(),
                  Shader::Backend::MSL::kStorageBufferBase, dp.gs_ssbo_list);
    comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, Shader::Backend::MSL::kGsInputBufferIndex,
                                   cap_buf, sizeof(header)));
    comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, Shader::Backend::MSL::kGsOutputBufferIndex,
                                   gs_out_buf, 0));
    comp.push_back(Bind::of_buffer(Bind::kComputeBuffer,
                                   Shader::Backend::MSL::kGsOutputIndexBufferIndex, gs_idx_buf, 0));
    comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, Shader::Backend::MSL::kGsPrimitiveBufferIndex,
                                   prim_slice.buffer, prim_slice.offset));
    comp.push_back(Bind::of_buffer(Bind::kComputeBuffer, Shader::Backend::MSL::kGsCounterBufferIndex,
                                   counter_buf, 0));
    texture_binds(in, dp, comp, Bind::kComputeTexture, dp.vs_tex_count, dp.vs_tex_count + dp.gs_tex_count);
    sampler_table(comp, Bind::kComputeBuffer, in.pipeline->info[3], in.textures, dp.vs_tex_count);
    const NSUInteger tg = std::min<NSUInteger>(dp.mod->gs_pso.maxTotalThreadsPerThreadgroup, 64);
    const MTLSize grid = MTLSizeMake(prim_count, call.instance_count, in.pipeline->gs_invocations);
    rec([pt = dp.pt, vs_cap_pso = dp.vs_cap_pso, cap = std::move(cap), dstate = dp.dstate, call, idx = dp.idx_slice,
         itype = dp.itype, gs_pso = dp.mod->gs_pso, comp = std::move(comp), gsp, grid, tg](EncCtx &x) {
        encode_vertex_capture(x, pt, vs_cap_pso, cap, dstate, call, idx, itype);
        id<MTLComputeCommandEncoder> c = [x.cmd() computeCommandEncoder];
        [c setComputePipelineState:gs_pso];
        encode_binds(c, comp);
        [c setBytes:&gsp length:sizeof(gsp) atIndex:Shader::Backend::MSL::kGsParamsBufferIndex];
        [c dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [c endEncoding];
    });

    DrawOp &d = take_draw_op();
    d.binds.reserve(dp.binds_hint);
    d.pso = dp.pso;
    d.pending = dp.pso_async;
    d.stall_why = stall_why_;
    d.stall_id = in.pipeline->id;
    const auto out_topo = in.pipeline->gs_output_topology;
    dynamic_state(d.dynamic, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height, dp.has_depth,
                  dp.has_stencil,
                  out_topo == Shader::OutputTopology::PointList ? Topology::Points
                  : out_topo == Shader::OutputTopology::LineStrip ? Topology::LineStrip
                                                                  : Topology::TriangleStrip,
                  dp.rt_guest_formats, dp.depth_attached);
    d.dstate = dp.dstate;
    d.fragment_counter = dp.fragment_counter;
    d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, Shader::Backend::MSL::kGsPassthroughBufferIndex,
                                      gs_out_buf, 0));
    ubo_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list, dp.fs_ssbo_list.size());
    storage_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list.size(),
                  Shader::Backend::MSL::kStorageBufferBase, dp.fs_ssbo_list);
    texture_binds(in, dp, d.binds, Bind::kFragmentTexture, dp.vs_tex_count + dp.gs_tex_count, SIZE_MAX);
    sampler_table(d.binds, Bind::kFragmentBuffer, in.pipeline->info[4], in.textures,
                  dp.vs_tex_count + dp.gs_tex_count);
    d.call = DrawOp::kIndexed;
    d.prim = out_topo == Shader::OutputTopology::PointList   ? MTLPrimitiveTypePoint
             : out_topo == Shader::OutputTopology::LineStrip ? MTLPrimitiveTypeLineStrip
                                                             : MTLPrimitiveTypeTriangleStrip;
    d.count = dp.gs_index_count;
    d.index_type = MTLIndexTypeUInt32;
    d.buffer = gs_idx_buf;
    d.instances = 1;
    if (dp.points_after) {
        /* Polygon mode point: its triangles' vertices, once the program has written them. */
        flush_cmd(true);
        draw_cmd();
        draw_points(d,
                    triangle_points(*in.regs, *dp.gs_layout, static_cast<const float *>([gs_out_buf contents]),
                                    static_cast<const uint32_t *>([gs_idx_buf contents]), dp.gs_index_count,
                                    true, dp.points_cull_one),
                    pending_slices_);
        dynamic_state(d.dynamic, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height,
                      dp.has_depth, dp.has_stencil, Topology::Points, dp.rt_guest_formats,
                      dp.depth_attached);
    }
    render_encoder(dp.pt, in);
    rec([this, p = &d](EncCtx &x) { encode_draw(x, *p); give_draw_op(p); });

    pending_slices_.push_back(prim_slice);
    pending_bufs_.push_back(cap_buf);
    queries_.keep_primitive_counter(counter_buf);
    if (in.stream_out) {
        dp.stream_out_bufs = { gs_out_buf, gs_idx_buf }; /* read once done */
    } else {
        pending_bufs_.push_back(gs_out_buf);
        pending_bufs_.push_back(gs_idx_buf);
    }
}

void MetalRenderer::draw_rectangles(DrawInput &in, DrawPlan &dp)
{
    const DrawCall &call = in.call;
    id<MTLBuffer> cap_buf = pool_.acquire_shared(dp.capture_bytes);
    const uint32_t header[Shader::Backend::MSL::kCaptureHeaderWords] = {
        call.base_instance, dp.vid_base, dp.vid_count, call.instance_count
    };
    std::memcpy([cap_buf contents], header, sizeof(header));

    /* The capture first, waited for. */
    end_pass();
    std::vector<Bind> cap;
    vertex_binds(cap, dp);
    if (dp.need_zero_vbuf) {
        cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, dp.zero_vbuf_slot, stand_ins_.zero_vbuf(), 0));
    }
    ubo_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list, dp.vs_ssbo_list.size());
    storage_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list.size(),
                  Shader::Backend::MSL::kStorageBufferBase, dp.vs_ssbo_list);
    cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, Shader::Backend::MSL::kGsCaptureBufferIndex, cap_buf, 0));
    texture_binds(in, dp, cap, Bind::kVertexTexture, 0, dp.vs_tex_count);
    sampler_table(cap, Bind::kVertexBuffer, in.pipeline->info[0], in.textures, 0);
    const bool lines = call.topology == Topology::Lines || call.topology == Topology::LineStrip ||
                       call.topology == Topology::LineLoop;
    UmaSlice vert_slice, index_slice;
    size_t index_count = 0;
    const bool conservative = in.pipeline->conservative || in.pipeline->raster_samples || in.pipeline->smooth;
    std::vector<uint32_t> records; /* (conservative_primitives') */
    DynamicState dyn;
    if (lines && !((*in.regs)[kLineStippleEnable] & 1) && !conservative) {
        /* Lines without a stipple: their quads made by the GPU, after the capture. */
        const LineQuads q = wide_line_quads(in, dp);
        rec([pt = dp.pt, vs_cap_pso = dp.vs_cap_pso, cap = std::move(cap), dstate = dp.dstate, call,
             idx = dp.idx_slice, itype = dp.itype, q, cap_buf](EncCtx &x) {
            encode_vertex_capture(x, pt, vs_cap_pso, cap, dstate, call, idx, itype);
            if (!q.lines) {
                return;
            }
            id<MTLComputeCommandEncoder> c = [x.cmd() computeCommandEncoder];
            [c setComputePipelineState:q.pso];
            [c setBytes:&q.params length:sizeof(q.params) atIndex:0];
            [c setBuffer:cap_buf offset:Shader::Backend::MSL::kCaptureHeaderWords * 4 atIndex:1];
            [c setBuffer:q.prims.buffer offset:q.prims.offset atIndex:2];
            [c setBuffer:q.modes.buffer offset:q.modes.offset atIndex:3];
            [c setBuffer:q.out offset:0 atIndex:4];
            [c dispatchThreads:MTLSizeMake(q.lines, q.instances, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [c endEncoding];
        });
        pending_bufs_.push_back(cap_buf);
        if (!q.lines) {
            return;
        }
        pending_slices_.push_back(q.prims);
        pending_slices_.push_back(q.modes);
        pending_bufs_.push_back(q.out);
        vert_slice.buffer = q.out;
        index_slice = q.indices;
        index_count = size_t(q.lines) * q.instances * 6;
    } else {
        /* Else waited for: made here. */
        rec([pt = dp.pt, vs_cap_pso = dp.vs_cap_pso, cap = std::move(cap), dstate = dp.dstate, call,
             idx = dp.idx_slice, itype = dp.itype](EncCtx &x) {
            encode_vertex_capture(x, pt, vs_cap_pso, cap, dstate, call, idx, itype);
        });
        flush_cmd(true);
        draw_cmd();
        std::vector<float> verts;
        std::vector<uint32_t> indices;
        const float *captured =
            static_cast<const float *>([cap_buf contents]) + Shader::Backend::MSL::kCaptureHeaderWords;
        if (conservative) {
            dynamic_state(dyn, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height,
                          dp.has_depth, dp.has_stencil, Topology::Triangles, dp.rt_guest_formats, dp.depth_attached);
            conservative_primitives(*in.regs, in.pipeline->info[4], *dp.vs_layout, captured, dp.prims, lines,
                                    dp.vid_count, call.instance_count, dyn.viewport[0], dp.dstate.clip_y_scale,
                                    in.conservative_dilation, in.pipeline->raster_samples != 0,
                                    in.pipeline->smooth, verts, indices, records);
        } else if (lines) {
            wide_lines(*in.regs, in.pipeline->info[4], *dp.vs_layout, captured, dp.prims,
                       call.topology != Topology::Lines, dp.vid_count, call.instance_count, verts, indices);
        } else {
            fill_rectangles(*in.regs, in.pipeline->info[4], *dp.vs_layout, captured, dp.prims, dp.vid_count,
                            call.instance_count, verts, indices);
        }
        pending_bufs_.push_back(cap_buf);
        if (indices.empty()) {
            return;
        }
        vert_slice = pool_.stage_shared(verts.data(), verts.size() * 4);
        index_slice = pool_.stage_shared(indices.data(), indices.size() * 4);
        index_count = indices.size();
        pending_slices_.push_back(vert_slice);
    }

    /* Then the rectangles (or quads), through the vertex program's passthrough (ShaderModule::gs_vs). */
    DrawOp &d = take_draw_op();
    d.binds.reserve(dp.binds_hint);
    d.pso = dp.pso;
    d.pending = dp.pso_async;
    d.stall_why = stall_why_;
    d.stall_id = in.pipeline->id;
    dynamic_state(d.dynamic, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height, dp.has_depth,
                  dp.has_stencil, lines ? call.topology : Topology::Triangles, dp.rt_guest_formats,
                  dp.depth_attached);
    if (lines) {
        /* (Lines are neither culled nor of a polygon mode.) */
        d.dynamic.cull = MTLCullModeNone;
        d.dynamic.fill = MTLTriangleFillModeFill;
    }
    d.dstate = dp.dstate;
    d.fragment_counter = dp.fragment_counter;
    d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, Shader::Backend::MSL::kGsPassthroughBufferIndex,
                                      vert_slice.buffer, vert_slice.offset));
    ubo_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list, dp.fs_ssbo_list.size());
    storage_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list.size(),
                  Shader::Backend::MSL::kStorageBufferBase, dp.fs_ssbo_list);
    texture_binds(in, dp, d.binds, Bind::kFragmentTexture, dp.vs_tex_count, SIZE_MAX);
    sampler_table(d.binds, Bind::kFragmentBuffer, in.pipeline->info[4], in.textures, dp.vs_tex_count);
    id<MTLTexture> cons_tex = nil;
    if (conservative) {
        /* The primitives' records (MSL::kConservativeTextureIndex), a texture over a buffer of them. */
        const size_t n = records.size() / Shader::Backend::MSL::kConservativeRecordWords, per_row = 1024;
        const NSUInteger width = NSUInteger(std::min(n, per_row) * 5), height = NSUInteger((n + per_row - 1) / per_row);
        id<MTLBuffer> buf = pool_.acquire_shared(width * height * 16);
        std::memcpy([buf contents], records.data(), records.size() * 4);
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                                                        width:width
                                                                                       height:height
                                                                                    mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        cons_tex = [buf newTextureWithDescriptor:desc offset:0 bytesPerRow:width * 16];
        pending_bufs_.push_back(buf);
        d.binds.push_back(Bind::of_texture(Bind::kFragmentTexture, Shader::Backend::MSL::kConservativeTextureIndex,
                                           cons_tex, nil));
    }
    d.call = DrawOp::kIndexed;
    d.prim = MTLPrimitiveTypeTriangle;
    d.count = index_count;
    d.index_type = MTLIndexTypeUInt32;
    d.buffer = index_slice.buffer;
    d.offset = index_slice.offset;
    d.base_vertex = 0;
    d.instances = 1;
    d.base_instance = 0;
    render_encoder(dp.pt, in);
    rec([this, p = &d](EncCtx &x) { encode_draw(x, *p); give_draw_op(p); });
    if (cons_tex) {
        rec([cons_tex](EncCtx &x) { x.release_after_pass(cons_tex); });
    }
    pending_slices_.push_back(index_slice);
}

} // namespace tegra_gpu::metal::impl
