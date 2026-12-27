// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <format>
#include <string>
#include <string_view>

#include "shader_recompiler/backend/msl/emit_msl.h"
#include "shader_recompiler/backend/msl/emit_msl_instructions.h"
#include "shader_recompiler/backend/msl/msl_emit_context.h"
#include "shader_recompiler/frontend/ir/attribute.h"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Backend::MSL {
namespace {

constexpr char kSwizzle[4] = {'x', 'y', 'z', 'w'};

/* (swvm) The word at byte @off of buffer @b (both run-time values) of those bound. */
std::string CbufChain(EmitContext& ctx, std::string_view b, std::string_view off) {
    std::string chain = "0.0f";
    for (size_t i = ctx.cbuf_names.size(); i-- > 0;) {
        if (!ctx.cbuf_names[i].empty()) {
            chain = std::format("(({})=={}u?{}[({})>>4][(({})>>2)&3u]:{})", b, i, ctx.cbuf_names[i], off, off, chain);
        }
    }
    return chain;
}

std::string CbufReadF32(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset,
                        std::string* out_off = nullptr) {
    /* (swvm) A buffer chosen at run time (LDC.IS, or a register index): each one bound that it may be, in turn. */
    if (!binding.IsImmediate()) {
        const auto b = ctx.var_alloc.Consume(binding);
        std::string off;
        if (offset.IsImmediate()) {
            off = std::format("{}u", offset.U32());
        } else {
            off = ctx.var_alloc.Consume(offset);
            if (out_off) {
                *out_off = off;
            }
        }
        return CbufChain(ctx, b, off);
    }
    const u32 bind_idx = binding.U32();
    const std::string& name = bind_idx < ctx.cbuf_names.size() ? ctx.cbuf_names[bind_idx] : "";
    if (offset.IsImmediate()) {
        const u32 off = offset.U32();
        if (name.empty()) {
            return "0.0f";
        }
        return std::format("{}[{}].{}", name, off / 16, kSwizzle[(off / 4) % 4]);
    }
    const auto off = ctx.var_alloc.Consume(offset);
    if (out_off) {
        *out_off = off;
    }
    if (name.empty()) {
        return "0.0f";
    }
    return std::format("{}[({})>>4][(({})>>2)&3u]", name, off, off);
}

std::string SsboWordExpr(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset,
                         std::string* out_off = nullptr) {
    const u32 bind_idx = binding.U32();
    const std::string& name = bind_idx < ctx.ssbo_names.size() ? ctx.ssbo_names[bind_idx] : "";
    if (offset.IsImmediate()) {
        if (name.empty()) {
            return "0u";
        }
        return std::format("{}[{}u]", name, offset.U32() >> 2);
    }
    const auto off = ctx.var_alloc.Consume(offset);
    if (out_off) {
        *out_off = off;
    }
    if (name.empty()) {
        return "0u";
    }
    return std::format("{}[({})>>2]", name, off);
}

std::string SsboName(EmitContext& ctx, const IR::Value& binding) {
    const u32 bind_idx = binding.U32();
    return bind_idx < ctx.ssbo_names.size() ? ctx.ssbo_names[bind_idx] : "";
}

} // namespace

// Barriers
void EmitBarrier(EmitContext& ctx) {
    /*
     * (swvm) A tessellation control program's invocations share their outputs in memory; shared memory may be too. With
     * a fence for the device's memory in the program (GLSL's memoryBarrier(); barrier();), that is waited for as well.
     */
    ctx.Add(ctx.fences_device ? "threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_texture|"
                                "mem_flags::mem_threadgroup);"
            : ctx.stage == Stage::TessellationControl || ctx.large_shared
                ? "threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);"
                : "threadgroup_barrier(mem_flags::mem_threadgroup);");
}
/* (swvm) The first barrier: all have read the count before this one. */
void EmitBarrierCount(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    EmitBarrier(ctx);
    if (ctx.stage != Stage::Compute) {
        ctx.AddU32("{}=0u;", inst);
        return;
    }
    ctx.Add("atomic_store_explicit(&swvm_bar_count,0u,memory_order_relaxed);"
            "threadgroup_barrier(mem_flags::mem_threadgroup);"
            "atomic_fetch_add_explicit(&swvm_bar_count,({})?1u:0u,memory_order_relaxed);"
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            value);
    ctx.AddU32("{}=atomic_load_explicit(&swvm_bar_count,memory_order_relaxed);", inst);
}
void EmitSetBarrierResult(EmitContext& ctx, std::string_view value) {
    ctx.Add("swvm_bar_result={};", value);
}
void EmitGetBarrierResult(EmitContext& ctx, IR::Inst& inst) {
    ctx.AddU32("{}=swvm_bar_result;", inst);
}
/* (swvm) Metal has no clock: each read is some cycles after the last, so that a loop waiting for time to pass ends. */
void EmitReadClock(EmitContext& ctx, IR::Inst& inst) {
    ctx.Add("swvm_clock+=64u;");
    ctx.AddU32("{}=swvm_clock;", inst);
}
/*
 * (swvm) MEMBAR orders the memory accesses of the thread that runs it, which may be the only one there (under an if, in
 * a loop): no barrier, which all of the group would have to reach. Before Metal 3.2, whose fence is of all orders, one.
 */
void MemoryFence(EmitContext& ctx, std::string_view flags, std::string_view scope) {
    ctx.Add("\n#if __METAL_VERSION__ >= 320\n"
            "atomic_thread_fence({},memory_order_seq_cst,{});\n"
            "#else\nthreadgroup_barrier({});\n#endif",
            flags, scope, flags);
}
void EmitWorkgroupMemoryBarrier(EmitContext& ctx) {
    MemoryFence(ctx, ctx.large_shared ? "mem_flags::mem_device|mem_flags::mem_threadgroup"
                                      : "mem_flags::mem_threadgroup",
                "thread_scope_threadgroup");
}
void EmitDeviceMemoryBarrier(EmitContext& ctx) {
    MemoryFence(ctx, "mem_flags::mem_device|mem_flags::mem_texture|mem_flags::mem_threadgroup", "thread_scope_device");
}

// Constant buffers
void EmitGetCbufU8(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    std::string off;
    const auto word = CbufReadF32(ctx, binding, offset, &off);
    if (offset.IsImmediate()) {
        ctx.AddU32("{}=(ftou({})>>{}u)&0xffu;", inst, word, (offset.U32() & 3u) * 8u);
    } else {
        ctx.AddU32("{}=(ftou({})>>((({})&3u)*8u))&0xffu;", inst, word, off);
    }
}
void EmitGetCbufS8(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    std::string off;
    const auto word = CbufReadF32(ctx, binding, offset, &off);
    if (offset.IsImmediate()) {
        ctx.AddU32("{}=uint(int(char((ftou({})>>{}u)&0xffu)));", inst, word, (offset.U32() & 3u) * 8u);
    } else {
        ctx.AddU32("{}=uint(int(char((ftou({})>>((({})&3u)*8u))&0xffu)));", inst, word, off);
    }
}
void EmitGetCbufU16(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    std::string off;
    const auto word = CbufReadF32(ctx, binding, offset, &off);
    if (offset.IsImmediate()) {
        ctx.AddU32("{}=(ftou({})>>{}u)&0xffffu;", inst, word, (offset.U32() & 2u) * 8u);
    } else {
        ctx.AddU32("{}=(ftou({})>>((({})&2u)*8u))&0xffffu;", inst, word, off);
    }
}
void EmitGetCbufS16(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    std::string off;
    const auto word = CbufReadF32(ctx, binding, offset, &off);
    if (offset.IsImmediate()) {
        ctx.AddU32("{}=uint(int(short((ftou({})>>{}u)&0xffffu)));", inst, word, (offset.U32() & 2u) * 8u);
    } else {
        ctx.AddU32("{}=uint(int(short((ftou({})>>((({})&2u)*8u))&0xffffu)));", inst, word, off);
    }
}
void EmitGetCbufU32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    ctx.AddU32("{}=ftou({});", inst, CbufReadF32(ctx, binding, offset));
}
void EmitGetCbufF32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    ctx.AddF32("{}={};", inst, CbufReadF32(ctx, binding, offset));
}
void EmitGetCbufU32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    if (!binding.IsImmediate()) {
        const auto b = ctx.var_alloc.Consume(binding);
        const auto off = offset.IsImmediate() ? std::format("{}u", offset.U32()) : ctx.var_alloc.Consume(offset);
        ctx.AddU32x2("{}=uint2(ftou({}),ftou({}));", inst, CbufChain(ctx, b, off),
                     CbufChain(ctx, b, std::format("(({})+4u)", off)));
        return;
    }
    const u32 bind_idx = binding.U32();
    const std::string& name = bind_idx < ctx.cbuf_names.size() ? ctx.cbuf_names[bind_idx] : "";
    if (name.empty()) {
        ctx.AddU32x2("{}=uint2(0u);", inst);
        return;
    }
    if (offset.IsImmediate()) {
        const u32 off0 = offset.U32();
        const u32 off1 = off0 + 4;
        ctx.AddU32x2("{}=uint2(ftou({}[{}].{}),ftou({}[{}].{}));", inst, name, off0 / 16,
                     kSwizzle[(off0 / 4) % 4], name, off1 / 16, kSwizzle[(off1 / 4) % 4]);
    } else {
        const auto off = ctx.var_alloc.Consume(offset);
        ctx.AddU32x2("{}=uint2(ftou({}[({})>>4][(({})>>2)&3u]),ftou({}[(({})+4u)>>4][((({})+4u)>>2)&3u]));",
                     inst, name, off, off, name, off, off);
    }
}

// Attributes
/*
 * (swvm) Where a geometry program's input vertex @vertex (of its primitive) has attribute word @offset in the vertex
 * program's capture.
 */
static std::string GsInput(const EmitContext& ctx, std::string_view vertex, int offset) {
    const std::string v = vertex.empty() ? "0u" : std::format("min(uint({}),{}u)", vertex, ctx.gs_input_vertices - 1);
    return std::format("gs_in[gs_iv[{}]+{}u]", v, offset);
}

/* (swvm) Of a tessellation program: where input control point @vertex has attribute word @offset. */
static std::string TessInput(const EmitContext& ctx, std::string_view vertex, int offset) {
    return std::format("tess_in[{}*{}u+{}u]", ctx.TessInputSlot(vertex), ctx.gs_in_layout.words, offset);
}

/*
 * (swvm) Of a tessellation control program: output control point @vertex's attribute word @offset. As Ryujinx's, each
 * invocation writes its own (gl_out[gl_InvocationID]), whatever vertex the store names; it may read any (after a BAR).
 */
static std::string TessOutput(const EmitContext& ctx, std::string_view vertex, int offset) {
    return std::format("tess_ov[({})*{}u+{}u]", vertex, ctx.tess_out_layout.words, offset);
}

static bool IsTessellation(const EmitContext& ctx) {
    return ctx.stage == Stage::TessellationControl || ctx.stage == Stage::TessellationEval;
}

/* (swvm) A fragment program's primitive id: that a geometry program wrote, if it did; elsewhere 0. */
static std::string_view FragmentPrimitiveId(const EmitContext& ctx) {
    if (ctx.stage != Stage::Fragment) {
        return "0u";
    }
    return ctx.runtime_info.previous_stage_stores[IR::Attribute::PrimitiveId] ? "stage_in.gs_primitive_id"
                                                                               : "gl_PrimitiveID";
}

// (swvm) The fragment program's window position, component c < 2: less the half pixel the host's viewport is moved
// by for integer pixel centres (RuntimeInfo::integer_pixel_centers), and in the window's own coordinates
// (RuntimeInfo::window_transform: less SET_WINDOW_OFFSET_X/Y, Y the offset less it with the origin at the lower left;
// measured, raster_probe origin_detail).
// @from: what to take for gl_FragCoord, if not that.
static std::string FragCoordXY(EmitContext& ctx, u32 c, std::string_view from = "gl_FragCoord") {
    std::string m = ctx.runtime_info.integer_pixel_centers ? std::format("({}.{}-0.5f)", from, kSwizzle[c])
                                                           : std::format("{}.{}", from, kSwizzle[c]);
    if (!ctx.runtime_info.window_transform) {
        return m;
    }
    return c == 0 ? std::format("({}-float(msl_state.window_x))", m)
                  : std::format("(msl_state.window_flip!=0u?float(msl_state.window_y)-{}:{}-float(msl_state.window_y))",
                                m, m);
}

/* (swvm) A generic input at the pixel's centre, of a fragment program or any other. */
static std::string FragmentInput(EmitContext& ctx, u32 index) {
    return std::format("stage_in.in_attr{}{}", index, ctx.pulled_inputs[index] ? ".interpolate_at_center()" : "");
}

void EmitGetAttribute(EmitContext& ctx, IR::Inst& inst, IR::Attribute attr, std::string_view vertex) {
    if (ctx.stage == Stage::Geometry) {
        /* (swvm) What the vertex program did not write reads 0. */
        if (attr == IR::Attribute::PrimitiveId) {
            ctx.AddF32("{}=utof(gs_prim_id);", inst);
        } else if (const int offset = ctx.gs_in_layout.Offset(attr); offset >= 0) {
            ctx.AddF32("{}={};", inst, GsInput(ctx, vertex, offset));
        } else {
            ctx.AddF32("{}=0.0f;", inst);
        }
        return;
    }
    if (inst.Flags<IR::AttributeInstInfo>().output) {
        const int offset = ctx.tess_out_layout.Offset(attr);
        ctx.AddF32("{}={};", inst, offset >= 0 ? TessOutput(ctx, vertex, offset) : "0.0f");
        return;
    }
    if (IsTessellation(ctx)) {
        /* (swvm) The input control points' (what the program before did not write reads 0), the patch's. */
        if (attr == IR::Attribute::PrimitiveId) {
            ctx.AddF32("{}=utof(tess_params.patch_base+tess_patch_id);", inst);
        } else if (attr == IR::Attribute::TessellationEvaluationPointU && ctx.stage == Stage::TessellationEval) {
            ctx.AddF32("{}=tess_coord.x;", inst);
        } else if (attr == IR::Attribute::TessellationEvaluationPointV && ctx.stage == Stage::TessellationEval) {
            ctx.AddF32("{}=tess_coord.y;", inst);
        } else if (const int offset = ctx.gs_in_layout.Offset(attr); offset >= 0) {
            ctx.AddF32("{}={};", inst, TessInput(ctx, vertex, offset));
        } else {
            ctx.AddF32("{}=0.0f;", inst);
        }
        return;
    }
    if (IR::IsGeneric(attr)) {
        const u32 index = IR::GenericAttributeIndex(attr);
        const u32 elem = IR::GenericAttributeElement(attr);
        if (ctx.has_stage_in && index < 32 && ctx.generic_inputs[index]) {
            if (ctx.stage == Stage::VertexA || ctx.stage == Stage::VertexB) {
                const auto atype = ctx.runtime_info.generic_input_types[index];
                if (atype == AttributeType::SignedInt) {
                    ctx.AddF32("{}=itof(stage_in.in_attr{}.{});", inst, index, kSwizzle[elem]);
                } else if (atype == AttributeType::UnsignedInt) {
                    ctx.AddF32("{}=utof(stage_in.in_attr{}.{});", inst, index, kSwizzle[elem]);
                } else {
                    ctx.AddF32("{}=stage_in.in_attr{}.{};", inst, index, kSwizzle[elem]);
                }
            } else {
                ctx.AddF32("{}={}.{};", inst, FragmentInput(ctx, index), kSwizzle[elem]);
            }
        } else {
            ctx.AddF32("{}=0.0f;", inst);
        }
        return;
    }
    switch (attr) {
    case IR::Attribute::PositionX:
    case IR::Attribute::PositionY:
    case IR::Attribute::PositionZ:
    case IR::Attribute::PositionW: {
        const u32 elem = static_cast<u32>(attr) - static_cast<u32>(IR::Attribute::PositionX);
        if (ctx.stage == Stage::Fragment) {
            // (swvm) Integer pixel centres (RuntimeInfo::integer_pixel_centers): the window position's x and y less
            // the half pixel the host's viewport is moved by.
            if (elem < 2) {
                ctx.AddF32("{}={};", inst, FragCoordXY(ctx, elem));
            } else {
                ctx.AddF32("{}=gl_FragCoord.{};", inst, kSwizzle[elem]);
            }
        } else {
            ctx.AddF32("{}=stage_out.gl_Position.{};", inst, kSwizzle[elem]);
        }
        break;
    }
    case IR::Attribute::PointSpriteS:
        // (swvm) 0 unless points are drawn as sprites (RuntimeInfo::point_sprite).
        ctx.AddF32(ctx.runtime_info.point_sprite ? "{}=gl_PointCoord.x;" : "{}=0.0f;", inst);
        break;
    case IR::Attribute::PointSpriteT:
        ctx.AddF32(!ctx.runtime_info.point_sprite             ? "{}=0.0f;"
                   : ctx.runtime_info.point_coord_lower_left ? "{}=1.0f-gl_PointCoord.y;"
                                                             : "{}=gl_PointCoord.y;",
                   inst);
        break;
    case IR::Attribute::FrontFace:
        // As the hardware (and yuzu's GLSL backend): the bits of an integer, -1 if front facing, else 0.
        ctx.AddF32("{}=utof(gl_FrontFacing?0xffffffffu:0u);", inst);
        break;
    // (swvm) Integers read as floats: their bits, as yuzu's GLSL backend's itof.
    case IR::Attribute::VertexId:
        ctx.AddF32("{}=utof(gl_VertexID);", inst);
        break;
    case IR::Attribute::InstanceId:
        ctx.AddF32("{}=utof(gl_InstanceIndex-msl_state.instance_base);", inst);
        break;
    case IR::Attribute::BaseInstance:
        ctx.AddF32("{}=utof(msl_state.instance_base);", inst);
        break;
    case IR::Attribute::BaseVertex:
        ctx.AddF32("{}=utof(gl_BaseVertex);", inst);
        break;
    case IR::Attribute::PrimitiveId:
        ctx.AddF32("{}=utof({});", inst, FragmentPrimitiveId(ctx));
        break;
    case IR::Attribute::Layer:
        /* (swvm) The layer drawn (the renderer's, as it selects it). */
        ctx.AddF32("{}=utof({});", inst, ctx.stage == Stage::Fragment ? "msl_state.draw_layer" : "0u");
        break;
    case IR::Attribute::ViewportIndex:
        ctx.AddF32("{}=utof({});", inst, ctx.stage == Stage::Fragment ? "gl_ViewportIndexIn" : "0u");
        break;
    default:
        ctx.AddF32("{}=0.0f;", inst);
        break;
    }
}

/* (swvm) At @offset from the pixel's centre (swvm_ipa_at); an input that is the same all over the pixel as ever. */
void EmitGetAttributeAt(EmitContext& ctx, IR::Inst& inst, IR::Attribute attr, std::string_view offset) {
    if (IR::IsGeneric(attr)) {
        const u32 index = IR::GenericAttributeIndex(attr);
        if (ctx.has_stage_in && ctx.generic_inputs[index] && ctx.pulled_inputs[index]) {
            ctx.AddF32("{}=stage_in.in_attr{}.interpolate_at_offset(swvm_ipa_at({})).{};", inst, index, offset,
                       kSwizzle[IR::GenericAttributeElement(attr)]);
            return;
        }
    }
    if (attr >= IR::Attribute::PositionX && attr <= IR::Attribute::PositionW) {
        const u32 elem = static_cast<u32>(attr) - static_cast<u32>(IR::Attribute::PositionX);
        if (elem < 2) {
            const auto at = std::format("(floor(gl_FragCoord.xy)+swvm_ipa_at({}))", offset);
            ctx.AddF32("{}={};", inst, FragCoordXY(ctx, elem, at));
        } else {
            /* (z and 1 / w are linear on the screen) */
            const auto v = std::format("gl_FragCoord.{}", kSwizzle[elem]);
            ctx.AddF32("{}={}+dot(swvm_ipa_at({})-0.5f,float2(dfdx({}),dfdy({})));", inst, v, offset, v, v);
        }
        return;
    }
    EmitGetAttribute(ctx, inst, attr, "0u");
}

void EmitGetAttributeU32(EmitContext& ctx, IR::Inst& inst, IR::Attribute attr, std::string_view) {
    switch (attr) {
    case IR::Attribute::VertexId:
        ctx.AddU32("{}=gl_VertexID;", inst);
        break;
    case IR::Attribute::InstanceId:
        ctx.AddU32("{}=gl_InstanceIndex-msl_state.instance_base;", inst);
        break;
    case IR::Attribute::BaseInstance:
        ctx.AddU32("{}=msl_state.instance_base;", inst);
        break;
    case IR::Attribute::BaseVertex:
        ctx.AddU32("{}=gl_BaseVertex;", inst);
        break;
    case IR::Attribute::PrimitiveId:
        ctx.AddU32("{}={};", inst,
                   ctx.stage == Stage::Geometry ? "gs_prim_id"
                   : IsTessellation(ctx)        ? "(tess_params.patch_base+tess_patch_id)"
                                                : FragmentPrimitiveId(ctx));
        break;
    case IR::Attribute::FrontFace:
        ctx.AddU32("{}=gl_FrontFacing?0xffffffffu:0u;", inst);
        break;
    case IR::Attribute::Layer:
        ctx.AddU32("{}={};", inst, ctx.stage == Stage::Fragment ? "msl_state.draw_layer" : "0u");
        break;
    case IR::Attribute::ViewportIndex:
        ctx.AddU32("{}={};", inst, ctx.stage == Stage::Fragment ? "gl_ViewportIndexIn" : "0u");
        break;
    default:
        ctx.AddU32("{}=0u;", inst);
        break;
    }
}

void EmitSetAttribute(EmitContext& ctx, IR::Attribute attr, std::string_view value, std::string_view) {
    if (ctx.stage == Stage::TessellationControl) {
        if (const int offset = ctx.tess_out_layout.Offset(attr); offset >= 0) {
            ctx.Add("{}={};", TessOutput(ctx, "tess_invocation", offset), value);
        }
        return;
    }
    if (!ctx.has_stage_out) {
        return;
    }
    if (ctx.stage == Stage::Geometry) {
        /* (swvm) As written: the passthrough applies the draw's state (BuildGsPassthrough). */
        if (IR::IsGeneric(attr)) {
            const u32 index = IR::GenericAttributeIndex(attr);
            if (ctx.generic_outputs[index]) {
                ctx.Add("stage_out.out_attr{}.{}={};", index, kSwizzle[IR::GenericAttributeElement(attr)], value);
            }
        } else if (attr >= IR::Attribute::PositionX && attr <= IR::Attribute::PositionW) {
            const u32 elem = static_cast<u32>(attr) - static_cast<u32>(IR::Attribute::PositionX);
            ctx.Add("stage_out.gl_Position.{}={};", kSwizzle[elem], value);
        } else if (attr >= IR::Attribute::ClipDistance0 && attr <= IR::Attribute::ClipDistance7) {
            const u32 idx = static_cast<u32>(attr) - static_cast<u32>(IR::Attribute::ClipDistance0);
            ctx.Add("stage_out.gl_ClipDistance[{}]={};", idx, value);
        } else if (attr == IR::Attribute::PointSize) {
            ctx.Add("stage_out.gl_PointSize={};", value);
        } else if (attr == IR::Attribute::PrimitiveId) {
            ctx.Add("stage_out.gl_PrimitiveID={};", value);
        } else if (attr == IR::Attribute::Layer) {
            ctx.Add("stage_out.gl_Layer={};", value);
        } else if (attr == IR::Attribute::ViewportIndex) {
            ctx.Add("stage_out.gl_ViewportIndex={};", value);
        }
        return;
    }
    if (IR::IsGeneric(attr)) {
        const u32 index = IR::GenericAttributeIndex(attr);
        const u32 elem = IR::GenericAttributeElement(attr);
        if (index < 32 && ctx.generic_outputs[index]) {
            ctx.Add("stage_out.out_attr{}.{}={};", index, kSwizzle[elem], value);
        }
        return;
    }
    switch (attr) {
    case IR::Attribute::PositionX:
    case IR::Attribute::PositionY:
    case IR::Attribute::PositionZ:
    case IR::Attribute::PositionW: {
        const u32 elem = static_cast<u32>(attr) - static_cast<u32>(IR::Attribute::PositionX);
        ctx.Add("stage_out.gl_Position.{}={};", kSwizzle[elem], value);
        break;
    }
    case IR::Attribute::PointSize:
        /* (swvm) The shader's size only with SET_ATTRIBUTE_POINT_SIZE enabled; else the register's stays. */
        if (ctx.stores_point_size) {
            ctx.Add("if(msl_state.program_point_size!=0u){{stage_out.gl_PointSize={};}}", value);
        }
        break;
    case IR::Attribute::ClipDistance0:
    case IR::Attribute::ClipDistance1:
    case IR::Attribute::ClipDistance2:
    case IR::Attribute::ClipDistance3:
    case IR::Attribute::ClipDistance4:
    case IR::Attribute::ClipDistance5:
    case IR::Attribute::ClipDistance6:
    case IR::Attribute::ClipDistance7:
        if (ctx.stores_clip_distance) {
            const u32 idx = static_cast<u32>(attr) - static_cast<u32>(IR::Attribute::ClipDistance0);
            /* (swvm) A distance whose plane is not enabled clips nothing. */
            ctx.Add("stage_out.gl_ClipDistance[{}]=((msl_state.clip_enable>>{}u)&1u)!=0u?{}:1.0f;", idx, idx,
                    value);
        }
        break;
    case IR::Attribute::Layer:
        ctx.Add("stage_out.gl_Layer=ftou({});", value);
        break;
    case IR::Attribute::ViewportIndex:
        ctx.Add("stage_out.gl_ViewportIndex=ftou({});", value);
        break;
    default:
        break;
    }
}

/*
 * (swvm) Attributes at a byte offset known at run time (ALD/AST with a register): a switch over the attribute words
 * (offset / 4, IR::Attribute) the stage has, generics and position; others read 0 and are not written.
 */
void EmitGetAttributeIndexed(EmitContext& ctx, IR::Inst& inst, std::string_view offset, std::string_view vertex) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::F32);
    std::string cases;
    const auto add = [&](u32 attr, const std::string& expr) {
        cases += std::format("case {}:{}={};break;", attr, ret, expr);
    };
    const u32 generic0 = static_cast<u32>(IR::Attribute::Generic0X);
    const u32 position0 = static_cast<u32>(IR::Attribute::PositionX);
    if (inst.Flags<IR::AttributeInstInfo>().output) {
        for (u32 a = 0; a < ctx.tess_out_layout.offset.size(); ++a) {
            if (ctx.tess_out_layout.offset[a] >= 0) {
                add(a, TessOutput(ctx, vertex, ctx.tess_out_layout.offset[a]));
            }
        }
    } else if (ctx.stage == Stage::Geometry || IsTessellation(ctx)) {
        for (u32 a = 0; a < ctx.gs_in_layout.offset.size(); ++a) {
            if (ctx.gs_in_layout.offset[a] >= 0) {
                add(a, ctx.stage == Stage::Geometry ? GsInput(ctx, vertex, ctx.gs_in_layout.offset[a])
                                                    : TessInput(ctx, vertex, ctx.gs_in_layout.offset[a]));
            }
        }
    } else {
        const bool vertex_stage = ctx.stage == Stage::VertexA || ctx.stage == Stage::VertexB;
        for (u32 i = 0; i < 32 && ctx.has_stage_in; ++i) {
            if (!ctx.generic_inputs[i]) {
                continue;
            }
            const auto atype = ctx.runtime_info.generic_input_types[i];
            const char* cast = !vertex_stage                             ? ""
                               : atype == AttributeType::SignedInt   ? "itof"
                               : atype == AttributeType::UnsignedInt ? "utof"
                                                                     : "";
            /* As the hardware interpolates one: without the perspective (IPA). */
            const bool perspective =
                ctx.stage == Stage::Fragment && ctx.info.interpolation[i] == Interpolation::Smooth;
            for (u32 c = 0; c < 4; ++c) {
                add(generic0 + i * 4 + c, std::format("{}({}.{}){}", cast, FragmentInput(ctx, i), kSwizzle[c],
                                                      perspective ? "*gl_FragCoord.w" : ""));
            }
        }
        for (u32 c = 0; c < 4; ++c) {
            add(position0 + c, ctx.stage != Stage::Fragment ? std::format("stage_out.gl_Position.{}", kSwizzle[c])
                               : c < 2 ? FragCoordXY(ctx, c)
                                       : std::format("gl_FragCoord.{}", kSwizzle[c]));
        }
    }
    ctx.Add("{}=0.0f;switch(int({})>>2){{{}}}", ret, offset, cases);
}
void EmitSetAttributeIndexed(EmitContext& ctx, std::string_view offset, std::string_view value, std::string_view) {
    if (ctx.stage == Stage::TessellationControl) {
        std::string cases;
        for (u32 a = 0; a < ctx.tess_out_layout.offset.size(); ++a) {
            if (ctx.tess_out_layout.offset[a] >= 0) {
                cases += std::format("case {}:{}={};break;", a, TessOutput(ctx, "tess_invocation", ctx.tess_out_layout.offset[a]), value);
            }
        }
        ctx.Add("switch(int({})>>2){{{}}}", offset, cases);
        return;
    }
    if (!ctx.has_stage_out) {
        return;
    }
    std::string cases;
    const u32 generic0 = static_cast<u32>(IR::Attribute::Generic0X);
    const u32 position0 = static_cast<u32>(IR::Attribute::PositionX);
    for (u32 i = 0; i < 32; ++i) {
        for (u32 c = 0; c < 4 && ctx.generic_outputs[i]; ++c) {
            cases += std::format("case {}:stage_out.out_attr{}.{}={};break;", generic0 + i * 4 + c, i, kSwizzle[c],
                                 value);
        }
    }
    if (ctx.stage != Stage::Fragment) {
        for (u32 c = 0; c < 4; ++c) {
            cases += std::format("case {}:stage_out.gl_Position.{}={};break;", position0 + c, kSwizzle[c], value);
        }
        /* The others as EmitSetAttribute has them (a geometry program's as written). */
        const bool geometry = ctx.stage == Stage::Geometry;
        const auto add = [&](IR::Attribute attr, const std::string& store) {
            cases += std::format("case {}:{}break;", static_cast<u32>(attr), store);
        };
        for (u32 c = 0; c < 8 && (geometry || ctx.stores_clip_distance); ++c) {
            const std::string enabled = geometry ? "" : std::format("((msl_state.clip_enable>>{}u)&1u)==0u?1.0f:", c);
            add(IR::Attribute::ClipDistance0 + c, std::format("stage_out.gl_ClipDistance[{}]={}{};", c, enabled, value));
        }
        if (geometry || ctx.stores_point_size) {
            add(IR::Attribute::PointSize, std::format("{}stage_out.gl_PointSize={};",
                                                      geometry ? "" : "if(msl_state.program_point_size!=0u)", value));
        }
        const std::string index = geometry ? std::string(value) : std::format("ftou({})", value);
        if (geometry || ctx.info.stores[IR::Attribute::Layer]) {
            add(IR::Attribute::Layer, std::format("stage_out.gl_Layer={};", index));
        }
        if (geometry || ctx.info.stores[IR::Attribute::ViewportIndex]) {
            add(IR::Attribute::ViewportIndex, std::format("stage_out.gl_ViewportIndex={};", index));
        }
    }
    ctx.Add("switch(int({})>>2){{{}}}", offset, cases);
}
/* (swvm) The patch's values, in memory (kTessPatchWords a patch, in IR::Patch's order). */
void EmitGetPatch(EmitContext& ctx, IR::Inst& inst, IR::Patch patch) {
    if (IsTessellation(ctx)) {
        ctx.AddF32("{}=tess_pv[{}u];", inst, static_cast<u32>(patch));
    } else {
        ctx.AddF32("{}=0.0f;", inst);
    }
}
void EmitSetPatch(EmitContext& ctx, IR::Patch patch, std::string_view value) {
    if (ctx.stage == Stage::TessellationControl) {
        ctx.Add("tess_pv[{}u]={};", static_cast<u32>(patch), value);
    }
}
/* (swvm) At a byte offset known at run time (ALD.P/AST.P with a register). */
void EmitGetPatchIndexed(EmitContext& ctx, IR::Inst& inst, std::string_view offset) {
    if (IsTessellation(ctx)) {
        ctx.AddF32("{}=(({})>>2)<{}u?tess_pv[({})>>2]:0.0f;", inst, offset, kTessPatchWords, offset);
    } else {
        ctx.AddF32("{}=0.0f;", inst);
    }
}
void EmitSetPatchIndexed(EmitContext& ctx, std::string_view offset, std::string_view value) {
    if (ctx.stage == Stage::TessellationControl) {
        ctx.Add("if((({})>>2)<{}u){{tess_pv[({})>>2]={};}}", offset, kTessPatchWords, offset, value);
    }
}

void EmitSetFragColor(EmitContext& ctx, u32 index, u32 component, std::string_view value) {
    if (index < 8 && ctx.frag_colors[index]) {
        const AttributeType type = ctx.OutputType(index);
        const char* cast = type == AttributeType::SignedInt     ? "as_type<int>"
                           : type == AttributeType::UnsignedInt ? "as_type<uint>"
                                                                : "";
        ctx.Add("stage_out.frag_color{}.{}={}({});", index, kSwizzle[component & 3], cast, value);
    }
}
void EmitSetSampleMask(EmitContext& ctx, std::string_view value) {
    if (ctx.stores_sample_mask) {
        ctx.Add("stage_out.gl_SampleMask={};", value);
    }
}
void EmitSetFragDepth(EmitContext& ctx, std::string_view value) {
    if (ctx.stores_frag_depth) {
        /* (swvm) Into a Z16 target stored as the console stores it (swvm_depth16). */
        ctx.Add("SWVM_SET_DEPTH({});", value);
    }
}

// Builtins
void EmitWorkgroupId(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32x3("{}=gl_WorkGroupID;", inst); }
void EmitLocalInvocationId(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32x3("{}=gl_LocalInvocationID;", inst); }
void EmitInvocationId(EmitContext& ctx, IR::Inst& inst) {
    ctx.AddU32("{}={};", inst,
               ctx.stage == Stage::Geometry                ? "gs_invocation"
               : ctx.stage == Stage::TessellationControl ? "tess_invocation"
                                                         : "0u");
}
void EmitInvocationInfo(EmitContext& ctx, IR::Inst& inst) {
    if (ctx.stage == Stage::Geometry) {
        /* (swvm) As Ryujinx's: the input primitive's vertices, in the upper 16 bits. */
        ctx.AddU32("{}={}u;", inst, ctx.gs_input_vertices << 16);
    } else if (IsTessellation(ctx)) {
        /* (swvm) As Ryujinx's: the input patch's control points, in the upper 16 bits. */
        ctx.AddU32("{}=(tess_params.cp_direct!=0u?tess_params.cp_count:tess_params.patch_vertices)<<16;", inst);
    } else {
        ctx.AddU32("{}=0x00ff0000u;", inst);
    }
}
/* (swvm) The samples of a pixel (which may be fewer here than the console's). */
static const char* TotalSamples(const EmitContext& ctx) {
    return ctx.runtime_info.eight_samples ? "msl_state.total_samples" : "get_num_samples()";
}
static const char* SampleNumber(const EmitContext& ctx) {
    return ctx.runtime_info.eight_samples ? "(gl_SampleID+msl_state.first_sample)" : "gl_SampleID";
}
/* (swvm) The passes there can be of a target's samples. */
static std::string SamplePasses(EmitContext& ctx) {
    return std::format("min({}u,{})", ctx.runtime_info.sample_passes, TotalSamples(ctx));
}
/* (swvm) The pass (RuntimeInfo::sample_passes), as the console numbers them: the last is the last sample. */
void EmitSampleId(EmitContext& ctx, IR::Inst& inst) {
    if (ctx.runtime_info.sample_passes < 2) {
        ctx.AddU32("{}=0u;", inst);
        return;
    }
    const std::string passes = SamplePasses(ctx);
    ctx.AddU32("{}=({}%{})*({}-1u)/max({}-1u,1u);", inst, SampleNumber(ctx), passes, TotalSamples(ctx), passes);
}
void EmitSampleCoverage(EmitContext& ctx, IR::Inst& inst) {
    ctx.AddU32("{}=swvm_coverage;", inst);
}
void EmitSampleOffset(EmitContext& ctx, IR::Inst& inst, std::string_view sample) {
    ctx.AddU32("{}=swvm_sample_at({},{});", inst, TotalSamples(ctx), sample);
}
void EmitSamplePlace(EmitContext& ctx, IR::Inst& inst, std::string_view count, std::string_view sample) {
    ctx.AddU32("{}=swvm_sample_at({},{});", inst, count, sample);
}
/* (swvm) (Vertex functions have no quads.) */
void EmitQuadAverage(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    if (ctx.stage != Stage::Fragment && ctx.stage != Stage::Compute) {
        ctx.AddF32("{}={};", inst, value);
        return;
    }
    ctx.AddF32("{}=quad_sum({})/quad_sum(1.0f);", inst, value);
}
void EmitCentroidOffset(EmitContext& ctx, IR::Inst& inst) {
    const u32 eight = ctx.runtime_info.eight_samples;
    const char* const places = eight ? ",msl_state.sample_places" : "";
    if (ctx.runtime_info.centroid_per_pass) {
        const u32 passes = ctx.runtime_info.sample_passes;
        const u32 first = passes == 2 ? 0x55555555u : passes == 4 ? 0x11111111u : 1u;
        ctx.AddU32("{}=swvm_centroid(swvm_coverage&({:#x}u<<({}%{})){});", inst, first, SampleNumber(ctx),
                   SamplePasses(ctx), places);
    } else {
        ctx.AddU32("{}=popcount(swvm_coverage)=={}?0u:swvm_centroid(swvm_coverage{});", inst,
                   eight == 2 ? "msl_state.total_samples" : "get_num_samples()", places);
    }
}
void EmitIsHelperInvocation(EmitContext& ctx, IR::Inst& inst) { ctx.AddU1("{}=simd_is_helper_thread();", inst); }
void EmitYDirection(EmitContext& ctx, IR::Inst& inst) { ctx.AddF32("{}=msl_state.y_direction;", inst); }
void EmitRenderArea(EmitContext& ctx, IR::Inst& inst) { ctx.AddF32x4("{}=msl_state.render_area;", inst); }

// Local memory
/*
 * (swvm) An index worked out by the program stays inside: past the array is the thread's own stack in Metal. (What is
 * read there is 0 all the same: LoadLocal in load_store_local_shared.cpp.)
 */
static std::string LocalIndex(const EmitContext& ctx, std::string_view word_offset) {
    const bool constant = word_offset[0] >= '0' && word_offset[0] <= '9';
    return constant ? std::string(word_offset) : std::format("min({},{}u)", word_offset, ctx.local_words - 1);
}
void EmitLoadLocal(EmitContext& ctx, IR::Inst& inst, std::string_view word_offset) {
    ctx.AddU32("{}=lmem[{}];", inst, LocalIndex(ctx, word_offset));
}
void EmitWriteLocal(EmitContext& ctx, std::string_view word_offset, std::string_view value) {
    ctx.Add("lmem[{}]={};", LocalIndex(ctx, word_offset), value);
}

// Storage buffers
void EmitLoadStorageU8(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    std::string off;
    const auto w = SsboWordExpr(ctx, binding, offset, &off);
    const auto shift = offset.IsImmediate() ? std::format("{}u", (offset.U32() & 3u) * 8u)
                                            : std::format("((({})&3u)*8u)", off);
    ctx.AddU32("{}=(({})>>{})&0xffu;", inst, w, shift);
}
void EmitLoadStorageS8(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    std::string off;
    const auto w = SsboWordExpr(ctx, binding, offset, &off);
    const auto shift = offset.IsImmediate() ? std::format("{}u", (offset.U32() & 3u) * 8u)
                                            : std::format("((({})&3u)*8u)", off);
    ctx.AddU32("{}=uint(int(char((({})>>{})&0xffu)));", inst, w, shift);
}
void EmitLoadStorageU16(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    std::string off;
    const auto w = SsboWordExpr(ctx, binding, offset, &off);
    const auto shift = offset.IsImmediate() ? std::format("{}u", (offset.U32() & 2u) * 8u)
                                            : std::format("((({})&2u)*8u)", off);
    ctx.AddU32("{}=(({})>>{})&0xffffu;", inst, w, shift);
}
void EmitLoadStorageS16(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    std::string off;
    const auto w = SsboWordExpr(ctx, binding, offset, &off);
    const auto shift = offset.IsImmediate() ? std::format("{}u", (offset.U32() & 2u) * 8u)
                                            : std::format("((({})&2u)*8u)", off);
    ctx.AddU32("{}=uint(int(short((({})>>{})&0xffffu)));", inst, w, shift);
}
void EmitLoadStorage32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    ctx.AddU32("{}={};", inst, SsboWordExpr(ctx, binding, offset));
}
void EmitLoadStorage64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) {
        ctx.AddU32x2("{}=uint2(0u);", inst);
        return;
    }
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2)
                                          : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    ctx.AddU32x2("{}=uint2({}[{}],{}[({})+1u]);", inst, name, idx, name, idx);
}
void EmitLoadStorage128(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) {
        ctx.AddU32x4("{}=uint4(0u);", inst);
        return;
    }
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2)
                                          : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    ctx.AddU32x4("{}=uint4({}[{}],{}[({})+1u],{}[({})+2u],{}[({})+3u]);",
                 inst, name, idx, name, idx, name, idx, name, idx);
}
void EmitWriteStorageU8(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset, std::string_view value) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) return;
    const auto off = ctx.var_alloc.Consume(offset);
    ctx.Add("((device uchar*){})[{}]=uchar({});", name, off, value);
}
void EmitWriteStorageS8(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset, std::string_view value) {
    EmitWriteStorageU8(ctx, binding, offset, value);
}
void EmitWriteStorageU16(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset, std::string_view value) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) return;
    const auto off = ctx.var_alloc.Consume(offset);
    ctx.Add("((device ushort*){})[({})>>1]=ushort({});", name, off, value);
}
void EmitWriteStorageS16(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset, std::string_view value) {
    EmitWriteStorageU16(ctx, binding, offset, value);
}
void EmitWriteStorage32(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset, std::string_view value) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) return;
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2)
                                          : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    ctx.Add("{}[{}]={};", name, idx, value);
}
void EmitWriteStorage64(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset, std::string_view value) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) return;
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2)
                                          : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    ctx.Add("{}[{}]=({}).x;{}[({})+1u]=({}).y;", name, idx, value, name, idx, value);
}
void EmitWriteStorage128(EmitContext& ctx, const IR::Value& binding, const IR::Value& offset, std::string_view value) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) return;
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2)
                                          : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    ctx.Add("{}[{}]=({}).x;{}[({})+1u]=({}).y;{}[({})+2u]=({}).z;{}[({})+3u]=({}).w;",
            name, idx, value, name, idx, value, name, idx, value, name, idx, value);
}

/*
 * (swvm) Global memory no storage buffer was tracked to, as yuzu's DefineGlobalMemoryFunctions: at run time, the NVN
 * storage buffer (cbuf 0's descriptors the program reads, bound as storage buffers: AddNVNStorageBuffers) whose
 * range holds @address, as bound (from its address aligned down to SSBO_ALIGNMENT); @body(its name, the word
 * index there) on it. In none: nothing (loads keep 0, stores are dropped, as Ryujinx's).
 */
template <typename Body>
static void GlobalAccess(EmitContext& ctx, std::string_view address, Body&& body) {
    const std::string cbuf = ctx.cbuf_names.empty() ? std::string{} : ctx.cbuf_names[0];
    if (cbuf.empty()) {
        return;
    }
    const auto word = [&](u32 off) {
        return std::format("as_type<uint>({}[{}u][{}u])", cbuf, off >> 4, (off >> 2) & 3u);
    };
    const u32 base = ctx.info.nvn_buffer_base;
    const u64 align_mask = ~static_cast<u64>(SSBO_ALIGNMENT - 1);
    std::string code = std::format("{{const ulong ga_={};bool gf_=false;", address);
    const auto& descs = ctx.info.storage_buffers_descriptors;
    for (size_t i = 0; i < descs.size() && i < ctx.ssbo_names.size(); ++i) {
        const auto& d = descs[i];
        if (d.cbuf_index != 0 || d.count != 1 || d.cbuf_offset < base || d.cbuf_offset >= base + 0x100) {
            continue;
        }
        const u32 o = d.cbuf_offset;
        code += std::format("{{const ulong gb_=(ulong({})<<32)|ulong({});const ulong gs_=gb_&{}ul;"
                            "if(!gf_&&ga_>=gs_&&ga_<gb_+ulong({})){{gf_=true;const uint gi_=uint(ga_-gs_)>>2;{}}}}}",
                            word(o + 4), word(o), align_mask, word(o + 8), body(ctx.ssbo_names[i], "gi_"));
    }
    ctx.Add("{}}}", code);
}

void EmitLoadGlobalU8(EmitContext& ctx, IR::Inst& inst, std::string_view address) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=0u;", ret);
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}=({}[{}]>>(uint(ga_&3ul)*8u))&0xffu;", ret, n, i);
    });
}
void EmitLoadGlobalS8(EmitContext& ctx, IR::Inst& inst, std::string_view address) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=0u;", ret);
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}=uint(int(char(({}[{}]>>(uint(ga_&3ul)*8u))&0xffu)));", ret, n, i);
    });
}
void EmitLoadGlobalU16(EmitContext& ctx, IR::Inst& inst, std::string_view address) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=0u;", ret);
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}=({}[{}]>>(uint(ga_&2ul)*8u))&0xffffu;", ret, n, i);
    });
}
void EmitLoadGlobalS16(EmitContext& ctx, IR::Inst& inst, std::string_view address) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=0u;", ret);
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}=uint(int(short(({}[{}]>>(uint(ga_&2ul)*8u))&0xffffu)));", ret, n, i);
    });
}
void EmitLoadGlobal32(EmitContext& ctx, IR::Inst& inst, std::string_view address) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=0u;", ret);
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}={}[{}];", ret, n, i);
    });
}
void EmitLoadGlobal64(EmitContext& ctx, IR::Inst& inst, std::string_view address) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::U32x2);
    ctx.Add("{}=uint2(0u);", ret);
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}=uint2({}[{}],{}[{}+1u]);", ret, n, i, n, i);
    });
}
void EmitLoadGlobal128(EmitContext& ctx, IR::Inst& inst, std::string_view address) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::U32x4);
    ctx.Add("{}=uint4(0u);", ret);
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}=uint4({}[{}],{}[{}+1u],{}[{}+2u],{}[{}+3u]);", ret, n, i, n, i, n, i, n, i);
    });
}
void EmitWriteGlobalU8(EmitContext& ctx, std::string_view address, std::string_view value) {
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("((device uchar*)&{}[{}])[uint(ga_&3ul)]=uchar({});", n, i, value);
    });
}
void EmitWriteGlobalS8(EmitContext& ctx, std::string_view address, std::string_view value) {
    EmitWriteGlobalU8(ctx, address, value);
}
void EmitWriteGlobalU16(EmitContext& ctx, std::string_view address, std::string_view value) {
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("((device ushort*)&{}[{}])[uint(ga_&2ul)>>1]=ushort({});", n, i, value);
    });
}
void EmitWriteGlobalS16(EmitContext& ctx, std::string_view address, std::string_view value) {
    EmitWriteGlobalU16(ctx, address, value);
}
void EmitWriteGlobal32(EmitContext& ctx, std::string_view address, std::string_view value) {
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}[{}]={};", n, i, value);
    });
}
void EmitWriteGlobal64(EmitContext& ctx, std::string_view address, std::string_view value) {
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{{const uint2 gv_={};{}[{}]=gv_.x;{}[{}+1u]=gv_.y;}}", value, n, i, n, i);
    });
}
void EmitWriteGlobal128(EmitContext& ctx, std::string_view address, std::string_view value) {
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{{const uint4 gv_={};{}[{}]=gv_.x;{}[{}+1u]=gv_.y;{}[{}+2u]=gv_.z;{}[{}+3u]=gv_.w;}}", value,
                           n, i, n, i, n, i, n, i);
    });
}

// Shared memory
void EmitLoadSharedU8(EmitContext& ctx, IR::Inst& inst, std::string_view off) {
    ctx.AddU32("{}=uint(((SMEM_AS uchar*)smem)[{}]);", inst, off);
}
void EmitLoadSharedS8(EmitContext& ctx, IR::Inst& inst, std::string_view off) {
    ctx.AddU32("{}=uint(int(((SMEM_AS char*)smem)[{}]));", inst, off);
}
void EmitLoadSharedU16(EmitContext& ctx, IR::Inst& inst, std::string_view off) {
    ctx.AddU32("{}=uint(((SMEM_AS ushort*)smem)[({})>>1]);", inst, off);
}
void EmitLoadSharedS16(EmitContext& ctx, IR::Inst& inst, std::string_view off) {
    ctx.AddU32("{}=uint(int(((SMEM_AS short*)smem)[({})>>1]));", inst, off);
}
void EmitLoadSharedU32(EmitContext& ctx, IR::Inst& inst, std::string_view off) {
    ctx.AddU32("{}=smem[({})>>2];", inst, off);
}
void EmitLoadSharedU64(EmitContext& ctx, IR::Inst& inst, std::string_view off) {
    ctx.AddU32x2("{}=uint2(smem[({})>>2],smem[(({})>>2)+1u]);", inst, off, off);
}
void EmitLoadSharedU128(EmitContext& ctx, IR::Inst& inst, std::string_view off) {
    ctx.AddU32x4("{}=uint4(smem[({})>>2],smem[(({})>>2)+1u],smem[(({})>>2)+2u],smem[(({})>>2)+3u]);",
                 inst, off, off, off, off);
}
void EmitWriteSharedU8(EmitContext& ctx, std::string_view off, std::string_view v) {
    ctx.Add("((SMEM_AS uchar*)smem)[{}]=uchar({});", off, v);
}
void EmitWriteSharedU16(EmitContext& ctx, std::string_view off, std::string_view v) {
    ctx.Add("((SMEM_AS ushort*)smem)[({})>>1]=ushort({});", off, v);
}
void EmitWriteSharedU32(EmitContext& ctx, std::string_view off, std::string_view v) {
    ctx.Add("smem[({})>>2]={};", off, v);
}
void EmitWriteSharedU64(EmitContext& ctx, std::string_view off, std::string_view v) {
    ctx.Add("smem[({})>>2]=({}).x;smem[(({})>>2)+1u]=({}).y;", off, v, off, v);
}
void EmitWriteSharedU128(EmitContext& ctx, std::string_view off, std::string_view v) {
    ctx.Add("smem[({})>>2]=({}).x;smem[(({})>>2)+1u]=({}).y;smem[(({})>>2)+2u]=({}).z;smem[(({})>>2)+3u]=({}).w;",
            off, v, off, v, off, v, off, v);
}

// Atomics (shared & storage)
#define DEFINE_SHARED_ATOMIC(Name, Fn) \
void EmitSharedAtomic##Name(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) { \
    ctx.AddU32("{}=atomic_" #Fn "_explicit((SMEM_AS atomic_uint*)&smem[({})>>2],{},memory_order_relaxed);", inst, off, v); \
}
DEFINE_SHARED_ATOMIC(IAdd32, fetch_add)
DEFINE_SHARED_ATOMIC(UMin32, fetch_min)
DEFINE_SHARED_ATOMIC(UMax32, fetch_max)
DEFINE_SHARED_ATOMIC(And32, fetch_and)
DEFINE_SHARED_ATOMIC(Or32, fetch_or)
DEFINE_SHARED_ATOMIC(Xor32, fetch_xor)
DEFINE_SHARED_ATOMIC(Exchange32, exchange)
#undef DEFINE_SHARED_ATOMIC

void EmitSharedAtomicSMin32(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) {
    ctx.AddU32("{}=uint(atomic_fetch_min_explicit((SMEM_AS atomic_int*)&smem[({})>>2],int({}),memory_order_relaxed));", inst, off, v);
}
void EmitSharedAtomicSMax32(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) {
    ctx.AddU32("{}=uint(atomic_fetch_max_explicit((SMEM_AS atomic_int*)&smem[({})>>2],int({}),memory_order_relaxed));", inst, off, v);
}
/* (swvm) INC and DEC wrap at the operand, as the hardware's (CAS loops, cas_inc/cas_dec). */
void EmitSharedAtomicInc32(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) {
    ctx.AddU32("{}=cas_inc((SMEM_AS atomic_uint*)&smem[({})>>2],{});", inst, off, v);
}
void EmitSharedAtomicDec32(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) {
    ctx.AddU32("{}=cas_dec((SMEM_AS atomic_uint*)&smem[({})>>2],{});", inst, off, v);
}
void EmitSharedAtomicExchange64(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) {
    ctx.AddU64("{}=packUint2x32(atom64_xchg((SMEM_AS atomic_uint*)&smem[({})>>2],unpackUint2x32({})));", inst, off, v);
}
void EmitSharedAtomicExchange32x2(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) {
    ctx.AddU32x2("{}=atom64_xchg((SMEM_AS atomic_uint*)&smem[({})>>2],{});", inst, off, v);
}

void EmitSharedAtomicCompareExchange32(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) {
    ctx.AddU32("{}=atom32_cas((SMEM_AS atomic_uint*)&smem[({})>>2],{});", inst, off, v);
}
void EmitSharedAtomicCompareExchange64(EmitContext& ctx, IR::Inst& inst, std::string_view off, std::string_view v) {
    ctx.AddU32x2("{}=atom64_cas((SMEM_AS atomic_uint*)&smem[({})>>2],{});", inst, off, v);
}

/* (swvm) A 64-bit storage atomic (atom64_*, DefineHelperFunctions): of a ulong (@u64) or a uint2. */
static void StorageAtomic64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset,
                            std::string_view v, std::string_view fn, bool u64) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) {
        u64 ? ctx.AddU64("{}=0ull;", inst) : ctx.AddU32x2("{}=uint2(0u);", inst);
        return;
    }
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2)
                                          : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    if (u64) {
        ctx.AddU64("{}=packUint2x32({}((device atomic_uint*)&{}[{}],unpackUint2x32({})));", inst, fn, name, idx, v);
    } else {
        ctx.AddU32x2("{}={}((device atomic_uint*)&{}[{}],{});", inst, fn, name, idx, v);
    }
}

#define DEFINE_STORAGE_ATOMIC(Name, Fn) \
void EmitStorageAtomic##Name(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { \
    const auto name = SsboName(ctx, binding); \
    if (name.empty()) { ctx.AddU32("{}=0u;", inst); return; } \
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2) : std::format("(({})>>2)", ctx.var_alloc.Consume(offset)); \
    ctx.AddU32("{}=atomic_" #Fn "_explicit((device atomic_uint*)&{}[{}],{},memory_order_relaxed);", inst, name, idx, v); \
}
DEFINE_STORAGE_ATOMIC(IAdd32, fetch_add)
DEFINE_STORAGE_ATOMIC(UMin32, fetch_min)
DEFINE_STORAGE_ATOMIC(UMax32, fetch_max)
DEFINE_STORAGE_ATOMIC(And32, fetch_and)
DEFINE_STORAGE_ATOMIC(Or32, fetch_or)
DEFINE_STORAGE_ATOMIC(Xor32, fetch_xor)
DEFINE_STORAGE_ATOMIC(Exchange32, exchange)
#undef DEFINE_STORAGE_ATOMIC

void EmitStorageAtomicSMin32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) { ctx.AddU32("{}=0u;", inst); return; }
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2) : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    ctx.AddU32("{}=uint(atomic_fetch_min_explicit((device atomic_int*)&{}[{}],int({}),memory_order_relaxed));", inst, name, idx, v);
}
void EmitStorageAtomicSMax32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) { ctx.AddU32("{}=0u;", inst); return; }
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2) : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    ctx.AddU32("{}=uint(atomic_fetch_max_explicit((device atomic_int*)&{}[{}],int({}),memory_order_relaxed));", inst, name, idx, v);
}
/* (swvm) A storage atomic as a CAS loop (@fn: an SWVM_CAS helper); @f32: its result a float. */
static void StorageCas(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset,
                       std::string_view v, std::string_view fn, bool f32 = false) {
    const auto name = SsboName(ctx, binding);
    if (name.empty()) {
        if (f32) {
            ctx.AddF32("{}=0.0f;", inst);
        } else {
            ctx.AddU32("{}=0u;", inst);
        }
        return;
    }
    const auto idx = offset.IsImmediate() ? std::format("{}u", offset.U32() >> 2)
                                          : std::format("(({})>>2)", ctx.var_alloc.Consume(offset));
    if (f32) {
        ctx.AddF32("{}=utof({}((device atomic_uint*)&{}[{}],{}));", inst, fn, name, idx, v);
    } else {
        ctx.AddU32("{}={}((device atomic_uint*)&{}[{}],{});", inst, fn, name, idx, v);
    }
}
void EmitStorageAtomicInc32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_inc");
}
void EmitStorageAtomicDec32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_dec");
}
void EmitStorageAtomicIAdd64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_add", true); }
void EmitStorageAtomicSMin64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_smin", true); }
void EmitStorageAtomicUMin64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_umin", true); }
void EmitStorageAtomicSMax64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_smax", true); }
void EmitStorageAtomicUMax64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_umax", true); }
void EmitStorageAtomicAnd64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_and", true); }
void EmitStorageAtomicOr64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_or", true); }
void EmitStorageAtomicXor64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_xor", true); }
void EmitStorageAtomicExchange64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_xchg", true); }
void EmitStorageAtomicIAdd32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_add", false); }
void EmitStorageAtomicSMin32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_smin", false); }
void EmitStorageAtomicUMin32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_umin", false); }
void EmitStorageAtomicSMax32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_smax", false); }
void EmitStorageAtomicUMax32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_umax", false); }
void EmitStorageAtomicAnd32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_and", false); }
void EmitStorageAtomicOr32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_or", false); }
void EmitStorageAtomicXor32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_xor", false); }
void EmitStorageAtomicExchange32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) { StorageAtomic64(ctx, inst, binding, offset, v, "atom64_xchg", false); }
void EmitStorageAtomicAddF32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_fadd", true);
}
void EmitStorageAtomicAddF16x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_fadd16x2");
}
void EmitStorageAtomicAddF32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_fadd32x2");
}
void EmitStorageAtomicMinF16x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_fmin16x2");
}
void EmitStorageAtomicMinF32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_fmin32x2");
}
void EmitStorageAtomicMaxF16x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_fmax16x2");
}
void EmitStorageAtomicMaxF32x2(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "cas_fmax32x2");
}

void EmitStorageAtomicCompareExchange32(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageCas(ctx, inst, binding, offset, v, "atom32_cas");
}
void EmitStorageAtomicCompareExchange64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageAtomic64(ctx, inst, binding, offset, v, "atom64_cas", false);
}
void EmitStorageAtomicSafeAdd64(EmitContext& ctx, IR::Inst& inst, const IR::Value& binding, const IR::Value& offset, std::string_view v) {
    StorageAtomic64(ctx, inst, binding, offset, v, "atom64_safeadd", false);
}

/*
 * (swvm) Global memory no storage buffer was tracked to: 32-bit integer atomics on the storage buffer holding it
 * (GlobalAccess); the others, and outside any, as Ryujinx's: return 0.
 */
static void GlobalAtomic32(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view op) {
    const auto ret = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=0u;", ret);
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return std::format("{}={};", ret, std::vformat(op, std::make_format_args(n, i)));
    });
}
#define DEFINE_GLOBAL_ATOMIC(Name, Op) \
void EmitGlobalAtomic##Name(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) { \
    GlobalAtomic32(ctx, inst, address, std::format(Op, std::string(v))); \
}
DEFINE_GLOBAL_ATOMIC(IAdd32, "atomic_fetch_add_explicit((device atomic_uint*)&{{0}}[{{1}}],{},memory_order_relaxed)")
DEFINE_GLOBAL_ATOMIC(UMin32, "atomic_fetch_min_explicit((device atomic_uint*)&{{0}}[{{1}}],{},memory_order_relaxed)")
DEFINE_GLOBAL_ATOMIC(UMax32, "atomic_fetch_max_explicit((device atomic_uint*)&{{0}}[{{1}}],{},memory_order_relaxed)")
DEFINE_GLOBAL_ATOMIC(SMin32, "uint(atomic_fetch_min_explicit((device atomic_int*)&{{0}}[{{1}}],int({}),memory_order_relaxed))")
DEFINE_GLOBAL_ATOMIC(SMax32, "uint(atomic_fetch_max_explicit((device atomic_int*)&{{0}}[{{1}}],int({}),memory_order_relaxed))")
DEFINE_GLOBAL_ATOMIC(And32, "atomic_fetch_and_explicit((device atomic_uint*)&{{0}}[{{1}}],{},memory_order_relaxed)")
DEFINE_GLOBAL_ATOMIC(Or32, "atomic_fetch_or_explicit((device atomic_uint*)&{{0}}[{{1}}],{},memory_order_relaxed)")
DEFINE_GLOBAL_ATOMIC(Xor32, "atomic_fetch_xor_explicit((device atomic_uint*)&{{0}}[{{1}}],{},memory_order_relaxed)")
DEFINE_GLOBAL_ATOMIC(Exchange32, "atomic_exchange_explicit((device atomic_uint*)&{{0}}[{{1}}],{},memory_order_relaxed)")
DEFINE_GLOBAL_ATOMIC(Inc32, "cas_inc((device atomic_uint*)&{{0}}[{{1}}],{})")
DEFINE_GLOBAL_ATOMIC(Dec32, "cas_dec((device atomic_uint*)&{{0}}[{{1}}],{})")
#undef DEFINE_GLOBAL_ATOMIC
/*
 * (swvm) 64-bit and float atomics on global memory: as the storage buffers' (atom64_*, cas_*), on the one holding
 * the address; outside all, 0.
 */
static void GlobalAtomic64(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v,
                           std::string_view fn, bool u64) {
    const auto ret = ctx.var_alloc.Define(inst, u64 ? MslVarType::U64 : MslVarType::U32x2);
    ctx.Add("{}={};", ret, u64 ? "0ul" : "uint2(0u)");
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return u64 ? std::format("{}=packUint2x32({}((device atomic_uint*)&{}[{}],unpackUint2x32({})));", ret, fn,
                                 n, i, v)
                   : std::format("{}={}((device atomic_uint*)&{}[{}],{});", ret, fn, n, i, v);
    });
}
static void GlobalCas(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v,
                      std::string_view fn, bool f32 = false) {
    const auto ret = ctx.var_alloc.Define(inst, f32 ? MslVarType::F32 : MslVarType::U32);
    ctx.Add("{}={};", ret, f32 ? "0.0f" : "0u");
    GlobalAccess(ctx, address, [&](const std::string& n, std::string_view i) {
        return f32 ? std::format("{}=utof({}((device atomic_uint*)&{}[{}],{}));", ret, fn, n, i, v)
                   : std::format("{}={}((device atomic_uint*)&{}[{}],{});", ret, fn, n, i, v);
    });
}
#define DEFINE_GLOBAL_ATOMIC64(Name, Fn, U64) \
void EmitGlobalAtomic##Name(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) { \
    GlobalAtomic64(ctx, inst, address, v, Fn, U64); \
}
DEFINE_GLOBAL_ATOMIC64(IAdd64, "atom64_add", true)
DEFINE_GLOBAL_ATOMIC64(SMin64, "atom64_smin", true)
DEFINE_GLOBAL_ATOMIC64(UMin64, "atom64_umin", true)
DEFINE_GLOBAL_ATOMIC64(SMax64, "atom64_smax", true)
DEFINE_GLOBAL_ATOMIC64(UMax64, "atom64_umax", true)
DEFINE_GLOBAL_ATOMIC64(And64, "atom64_and", true)
DEFINE_GLOBAL_ATOMIC64(Or64, "atom64_or", true)
DEFINE_GLOBAL_ATOMIC64(Xor64, "atom64_xor", true)
DEFINE_GLOBAL_ATOMIC64(Exchange64, "atom64_xchg", true)
DEFINE_GLOBAL_ATOMIC64(IAdd32x2, "atom64_add", false)
DEFINE_GLOBAL_ATOMIC64(SMin32x2, "atom64_smin", false)
DEFINE_GLOBAL_ATOMIC64(UMin32x2, "atom64_umin", false)
DEFINE_GLOBAL_ATOMIC64(SMax32x2, "atom64_smax", false)
DEFINE_GLOBAL_ATOMIC64(UMax32x2, "atom64_umax", false)
DEFINE_GLOBAL_ATOMIC64(And32x2, "atom64_and", false)
DEFINE_GLOBAL_ATOMIC64(Or32x2, "atom64_or", false)
DEFINE_GLOBAL_ATOMIC64(Xor32x2, "atom64_xor", false)
DEFINE_GLOBAL_ATOMIC64(Exchange32x2, "atom64_xchg", false)
DEFINE_GLOBAL_ATOMIC64(CompareExchange64, "atom64_cas", false)
DEFINE_GLOBAL_ATOMIC64(SafeAdd64, "atom64_safeadd", false)
#undef DEFINE_GLOBAL_ATOMIC64
void EmitGlobalAtomicCompareExchange32(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) {
    GlobalCas(ctx, inst, address, v, "atom32_cas");
}
void EmitGlobalAtomicAddF32(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) {
    GlobalCas(ctx, inst, address, v, "cas_fadd", true);
}
void EmitGlobalAtomicAddF16x2(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) {
    GlobalCas(ctx, inst, address, v, "cas_fadd16x2");
}
void EmitGlobalAtomicAddF32x2(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) {
    GlobalCas(ctx, inst, address, v, "cas_fadd32x2");
}
void EmitGlobalAtomicMinF16x2(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) {
    GlobalCas(ctx, inst, address, v, "cas_fmin16x2");
}
void EmitGlobalAtomicMinF32x2(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) {
    GlobalCas(ctx, inst, address, v, "cas_fmin32x2");
}
void EmitGlobalAtomicMaxF16x2(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) {
    GlobalCas(ctx, inst, address, v, "cas_fmax16x2");
}
void EmitGlobalAtomicMaxF32x2(EmitContext& ctx, IR::Inst& inst, std::string_view address, std::string_view v) {
    GlobalCas(ctx, inst, address, v, "cas_fmax32x2");
}

// Warp / SIMD / Derivatives
void EmitLaneId(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=gl_SubGroupInvocationARB;", inst); }
void EmitVoteAll(EmitContext& ctx, IR::Inst& inst, std::string_view p) { ctx.AddU1("{}=simd_all({});", inst, p); }
void EmitVoteAny(EmitContext& ctx, IR::Inst& inst, std::string_view p) { ctx.AddU1("{}=simd_any({});", inst, p); }
void EmitVoteEqual(EmitContext& ctx, IR::Inst& inst, std::string_view p) { ctx.AddU1("{}=simd_all({})||!simd_any({});", inst, p, p); }
void EmitSubgroupBallot(EmitContext& ctx, IR::Inst& inst, std::string_view p) { ctx.AddU32("{}=uint(ulong(simd_ballot({})));", inst, p); }
void EmitSubgroupEqMask(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=1u<<gl_SubGroupInvocationARB;", inst); }
void EmitSubgroupLtMask(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=(1u<<gl_SubGroupInvocationARB)-1u;", inst); }
void EmitSubgroupLeMask(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=((1u<<gl_SubGroupInvocationARB)-1u)|(1u<<gl_SubGroupInvocationARB);", inst); }
void EmitSubgroupGtMask(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=~(((1u<<gl_SubGroupInvocationARB)-1u)|(1u<<gl_SubGroupInvocationARB));", inst); }
void EmitSubgroupGeMask(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=~((1u<<gl_SubGroupInvocationARB)-1u);", inst); }
/*
 * (swvm) Shuffles as the hardware's, after yuzu's GLSL backend's emulation: the source lane within the segment
 * (@seg_mask) and the clamp, the value kept where it is out of bounds (the predicate). Every lane shuffles (Metal's
 * need it uniform); a 32-lane SIMD group is the warp.
 */
static void Shuffle(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view src,
                    std::string_view in_bounds) {
    if (IR::Inst* ib = inst.GetAssociatedPseudoOperation(IR::Opcode::GetInBoundsFromOp)) {
        ctx.AddU1("{}={};", *ib, in_bounds);
        ib->Invalidate();
    }
    ctx.AddU32("{}=({})?simd_shuffle({},ushort(({})&31u)):{};", inst, in_bounds, v, src, v);
}
static std::string MinLane(std::string_view seg_mask) {
    return std::format("(gl_SubGroupInvocationARB&({}))", seg_mask);
}
static std::string MaxLane(std::string_view clamp, std::string_view seg_mask) {
    return std::format("({}|(({})&~({})))", MinLane(seg_mask), clamp, seg_mask);
}
void EmitShuffleIndex(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view idx, std::string_view clamp, std::string_view seg_mask) {
    const auto src = std::format("((({})&~({}))|{})", idx, seg_mask, MinLane(seg_mask));
    Shuffle(ctx, inst, v, src, std::format("int({})<=int({})", src, MaxLane(clamp, seg_mask)));
}
void EmitShuffleUp(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view delta, std::string_view clamp, std::string_view seg_mask) {
    const auto src = std::format("(gl_SubGroupInvocationARB-({}))", delta);
    Shuffle(ctx, inst, v, src, std::format("int({})>=int({})", src, MaxLane(clamp, seg_mask)));
}
void EmitShuffleDown(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view delta, std::string_view clamp, std::string_view seg_mask) {
    const auto src = std::format("(gl_SubGroupInvocationARB+({}))", delta);
    Shuffle(ctx, inst, v, src, std::format("int({})<=int({})", src, MaxLane(clamp, seg_mask)));
}
void EmitShuffleButterfly(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view mask, std::string_view clamp, std::string_view seg_mask) {
    const auto src = std::format("(gl_SubGroupInvocationARB^({}))", mask);
    Shuffle(ctx, inst, v, src, std::format("int({})<=int({})", src, MaxLane(clamp, seg_mask)));
}
void EmitFSwizzleAdd(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b, std::string_view swizzle) {
    /* (swvm) Of the lane's own operands, as Ryujinx's (no exchange between the quad's lanes). */
    if (const u32 mode = RoundingMode(inst)) {
        return ctx.AddF32("{}=swvm_fswzadd({},{},{},gl_SubGroupInvocationARB,{}u,{});", inst, a, b, swizzle, mode,
                          FlushesDenormals(inst));
    }
    ctx.AddF32("{}=swvm_fswzadd({},{},{},gl_SubGroupInvocationARB);", inst, a, b, swizzle);
}
void EmitDPdxFine(EmitContext& ctx, IR::Inst& inst, std::string_view a) { ctx.AddF32("{}=dfdx({});", inst, a); }
void EmitDPdyFine(EmitContext& ctx, IR::Inst& inst, std::string_view a) { ctx.AddF32("{}=dfdy({});", inst, a); }
void EmitDPdxCoarse(EmitContext& ctx, IR::Inst& inst, std::string_view a) { ctx.AddF32("{}=dfdx({});", inst, a); }
void EmitDPdyCoarse(EmitContext& ctx, IR::Inst& inst, std::string_view a) { ctx.AddF32("{}=dfdy({});", inst, a); }

} // namespace Shader::Backend::MSL
