// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <string>

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/runtime_info.h"

namespace Shader::Backend::MSL {

inline constexpr u32 kUniformBufferBase = 0;
inline constexpr u32 kMaxUniformBuffers = 11;
inline constexpr u32 kStateBufferIndex = 11;
inline constexpr u32 kStorageBufferBase = 12;
/* (swvm) The function constant with the kinds a fragment program converts its colour outputs to (BuildUnormStore). */
inline constexpr u32 kUnormKindsConstant = 0;
/* (swvm) The one with the colour target the program is to read and keep where a pixel is left out (8: none). */
inline constexpr u32 kKeptTargetConstant = 1;
inline constexpr u32 kMaxStorageBuffers = 7;
inline constexpr u32 kGsCaptureBufferIndex = 19;
inline constexpr u32 kVertexBufferBase = 20;
inline constexpr u32 kMaxVertexBuffers = 11;
/*
 * (swvm) A vertex stream the vertex program fetches itself (RuntimeInfo::table_streams): its slice's address (0: a
 * stream not drawn from, its attributes 0), stride (0: every vertex the first) and instance divisor (0: per vertex;
 * else instance base + (instance - base) / divisor, as Metal steps).
 */
struct StreamTableEntry {
    u64 address;
    u32 stride;
    u32 divisor;
};
/*
 * (swvm) The geometry kernel's own buffers: the vertices captured (as vertex capture writes them, from its header
 * on), its output vertices and indices, its parameters (GsParams), the input primitives' vertices (each a captured
 * vertex's slot, as many per primitive as the input topology has), and the counter of primitives it generated.
 */
inline constexpr u32 kGsInputBufferIndex = 20;
inline constexpr u32 kGsOutputBufferIndex = 21;
inline constexpr u32 kGsOutputIndexBufferIndex = 22;
inline constexpr u32 kGsParamsBufferIndex = 23;
inline constexpr u32 kGsPrimitiveBufferIndex = 24;
inline constexpr u32 kGsCounterBufferIndex = 25;
/*
 * (swvm) Tessellation's buffers, of the control program's kernel and the evaluation program's post-tessellation
 * vertex function: the input control points (a vertex capture's, past its header; or, to the evaluation program,
 * the control program's output), the control program's output control points (kTessOutputBufferIndex), the patches'
 * values (kTessPatchWords each: IR::Patch numbering), the parameters (TessParams), and each input patch's control
 * points as their slots in the vertex capture.
 */
inline constexpr u32 kTessInputBufferIndex = 20;
inline constexpr u32 kTessOutputBufferIndex = 21;
inline constexpr u32 kTessPatchBufferIndex = 22;
inline constexpr u32 kTessParamsBufferIndex = 23;
inline constexpr u32 kTessVertexBufferIndex = 24;
inline constexpr u32 kTessPatchWords = 128;
/*
 * (swvm) An evaluation program the renderer tessellates for (RuntimeInfo::tess_software): a vertex function, vertex i
 * domain point i of this buffer's: u, v, and its patch's region (instance * patch count + patch) as a uint.
 */
inline constexpr u32 kTessDomainBufferIndex = 25;
/*
 * (swvm) Of a tessellation control program's library: the kernel that makes each patch's tessellation factors
 * (MTL{Triangle,Quad}TessellationFactorsHalf, at kTessOutputBufferIndex) of the levels it wrote, a thread a patch.
 */
inline constexpr const char* kTessFactorsFunction = "tess_factors";
/* (swvm) Where the geometry passthrough vertex function (kGsPassthroughFunction) reads the kernel's output vertices. */
inline constexpr u32 kGsPassthroughBufferIndex = 20;
inline constexpr const char* kGsPassthroughFunction = "gs_passthrough";
/*
 * (swvm) The words of a vertex capture's header, before the vertices: base instance, first vertex id, vertex ids,
 * instances.
 */
inline constexpr u32 kCaptureHeaderWords = 4;
/* (swvm) The table of samplers of texture slots past 15 (Metal's samplers stop there), in every stage. */
inline constexpr u32 kSamplerTableIndex = 30;
/*
 * (swvm) Textures whose sampler has a border of a colour Metal's have not (TextureDescriptor::custom_border):
 * sampled with a transparent black one, and the same sampler on a texture of theirs of the same shape all 1.0 (its
 * coverage, at texture slot kCoverageTextureBase + n for the nth such texture) says how much of the sample was
 * border: the colour added in that much. Exact for any filtering, the border being linear in the result.
 */
inline constexpr u32 kCoverageTextureBase = 96;
/// (swvm) A copy of the depth target, of a fragment program testing depth bounds (RuntimeInfo::depth_bounds).
inline constexpr u32 kDepthBoundsTextureIndex = 127;
/*
 * (swvm) Of a conservatively rasterized draw's fragment program (RuntimeInfo::conservative): its primitives' records,
 * 5 texels (RGBA32Uint) each, primitive i's from ((i % 1024) * 5, i / 1024): the pixel centres' box (x0, y0, x1, y1,
 * ints), then 4 edges (nx, ny ints, k a long in its low and high words): a centre p (all in 1/512 pixels) passes if
 * inside the box and nx p.x + ny p.y <= k for each.
 */
inline constexpr u32 kConservativeTextureIndex = 126;
inline constexpr u32 kConservativeRecordWords = 20;
inline constexpr u32 kMaxCoverageTextures = 32;
/*
 * (swvm) Past kMaxCoverageTextures coverage textures (counting each of an array of textures'): all of them in the
 * table at kSamplerTableIndex instead (an argument buffer of their IDs, after its samplers if it has them).
 */
[[nodiscard]] inline bool CoverageTable(u32 coverages) {
    return coverages > kMaxCoverageTextures;
}

/*
 * (swvm) The buffer slots of a stage's storage buffers and constant buffers. Storage buffers go from
 * kStorageBufferBase on, constant buffers past kMaxUniformBuffers after them, as far as the stage's other buffers
 * leave room: up to the GS capture buffer in vertex stages (their vertex buffers past it), to the geometry
 * kernel's own buffers (20 on) in the geometry stage, to the sampler table elsewhere. kNoBufferSlot when past
 * that (the translation fails).
 */
inline constexpr u32 kNoBufferSlot = ~0u;

/*
 * (swvm) A compute program's shared memory past Metal's threadgroup memory (the console's blocks have up to 48 KiB): in
 * device memory, kLargeSharedBufferIndex, a part for each threadgroup of the grid dispatched; the renderer dispatches
 * the grid in parts, kComputeChunkBufferIndex telling each its first threadgroup (uint4 [0]) and the whole grid's ([1]).
 */
inline constexpr u32 kMaxThreadgroupMemory = 32768;
inline constexpr u32 kComputeChunkBufferIndex = 28;
inline constexpr u32 kLargeSharedBufferIndex = 29;

[[nodiscard]] inline u32 BufferSlotLimit(Stage stage) {
    switch (stage) {
    case Stage::Compute:
        return kComputeChunkBufferIndex;
    case Stage::Fragment:
        return kSamplerTableIndex;
    case Stage::Geometry:
        return 20;
    default:
        return kGsCaptureBufferIndex;
    }
}

[[nodiscard]] inline u32 StorageBufferSlot(Stage stage, u32 index) {
    const u32 slot = kStorageBufferBase + index;
    return slot < BufferSlotLimit(stage) ? slot : kNoBufferSlot;
}

/*
 * (swvm) Whether a stage's storage buffers are in a table, having more of them and of uniform buffers past
 * kMaxUniformBuffers than slots: their addresses (device uint*, @num_storage of them) at kStorageBufferBase, its
 * uniform buffers past kMaxUniformBuffers after it. The renderer makes them resident (useResource).
 */
[[nodiscard]] inline bool StorageTable(Stage stage, u32 num_storage, u32 num_uniform) {
    const u32 past = num_uniform > kMaxUniformBuffers ? num_uniform - kMaxUniformBuffers : 0;
    return num_storage > 1 && kStorageBufferBase + num_storage + past > BufferSlotLimit(stage);
}

/* (swvm) The slots a stage's storage buffers take: the table's one (StorageTable), or one each. */
/*
 * (swvm) The buffer indices a vertex program (@info) leaves its vertex streams, in the order the renderer takes them:
 * the vertex buffers' (the last a sampler table's, past 16 samplers), then those its uniform and storage buffers
 * leave free (the program names no stream's index; only the pipeline's vertex descriptor does), short of the
 * capture's. Their number; @slots the indices.
 */
inline u32 VertexStreamSlots(const Info& info, std::array<u8, 32>& slots);

[[nodiscard]] inline u32 StorageSlots(Stage stage, u32 num_storage, u32 num_uniform) {
    return StorageTable(stage, num_storage, num_uniform) ? 1 : num_storage;
}

inline u32 VertexStreamSlots(const Info& info, std::array<u8, 32>& slots) {
    u32 samplers = 0;
    for (const auto& d : info.texture_buffer_descriptors) samplers += d.count;
    for (const auto& d : info.texture_descriptors) samplers += d.count;
    const u32 ubos = u32(info.constant_buffer_descriptors.size());
    const u32 ssbos = u32(info.storage_buffers_descriptors.size());
    const u32 storage_end = kStorageBufferBase + StorageSlots(Stage::VertexB, ssbos, ubos) +
                            (ubos > kMaxUniformBuffers ? ubos - kMaxUniformBuffers : 0);
    u32 n = 0;
    for (u32 b = 0; b < kMaxVertexBuffers - (samplers > 16 ? 1 : 0); b++) {
        slots[n++] = u8(kVertexBufferBase + b);
    }
    for (u32 b = kUniformBufferBase + std::min(ubos, kMaxUniformBuffers); b < kUniformBufferBase + kMaxUniformBuffers;
         b++) {
        slots[n++] = u8(b);
    }
    for (u32 b = storage_end; b < kGsCaptureBufferIndex && n < slots.size(); b++) {
        slots[n++] = u8(b);
    }
    return n;
}

/* @num_storage: the slots the stage's storage buffers take (StorageSlots). */
[[nodiscard]] inline u32 UniformBufferSlot(Stage stage, u32 index, u32 num_storage) {
    if (index < kMaxUniformBuffers) {
        return kUniformBufferBase + index;
    }
    const u32 slot = kStorageBufferBase + num_storage + (index - kMaxUniformBuffers);
    return slot < BufferSlotLimit(stage) ? slot : kNoBufferSlot;
}

/*
 * (swvm) A vertex program's outputs written to memory (the buffer at kGsCaptureBufferIndex) as well, for the geometry
 * program after it (kOnly: no vertex is drawn) or transform feedback (kWithOutput: drawn as well). Each vertex at
 * slot (instance id - header word 0) * header word 2 + (vertex id - header word 1), past the header, as
 * CaptureLayout() lays out the program's stores.
 */
enum class VertexCapture : u32 { kNone, kOnly, kWithOutput };

/*
 * (swvm) How a vertex is laid out in memory, as 32-bit words, when captured (VertexCapture) or written by the geometry
 * kernel: the words of the attributes stored (IR::Attribute numbering, as transform feedback names them), in the
 * order of their numbers. Position always; the generic vectors any of whose components is stored, whole; point size, the clip
 * distances (all eight if any); with @system, also layer, viewport index and primitive id (the geometry kernel's).
 */
struct CaptureLayout {
    std::array<s16, 256> offset; /* of each attribute word, -1 if not there */
    u32 words = 0;

    CaptureLayout(const VaryingState& stores, bool system) {
        offset.fill(-1);
        const auto add = [&](IR::Attribute a) { offset[static_cast<size_t>(a)] = static_cast<s16>(words++); };
        if (system) {
            for (IR::Attribute a : {IR::Attribute::PrimitiveId, IR::Attribute::Layer, IR::Attribute::ViewportIndex}) {
                if (stores[a]) {
                    add(a);
                }
            }
        }
        if (stores[IR::Attribute::PointSize]) {
            add(IR::Attribute::PointSize);
        }
        for (u32 c = 0; c < 4; ++c) {
            add(IR::Attribute::PositionX + c);
        }
        for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
            for (u32 c = 0; c < 4 && stores.Generic(i); ++c) {
                add(IR::Attribute::Generic0X + i * 4 + c);
            }
        }
        for (u32 c = 0; c < 8 && stores.ClipDistances(); ++c) {
            add(IR::Attribute::ClipDistance0 + c);
        }
    }
    [[nodiscard]] int Offset(IR::Attribute a) const {
        const size_t i = static_cast<size_t>(a);
        return i < offset.size() ? offset[i] : -1;
    }
};

/*
 * (swvm) @passthrough: of a vertex program captured, also the vertex function (kGsPassthroughFunction) that draws
 * vertices in its capture's layout, as the geometry program's does its output: the renderer's (fill rectangle).
 */
[[nodiscard]] std::string EmitMSL(const RuntimeInfo& runtime_info, IR::Program& program, Bindings& bindings,
                                  VertexCapture capture = VertexCapture::kNone, bool passthrough = false);

/*
 * (swvm) Whether a geometry program emits to streams past 0 (or to a stream it computes). Its kernel then also writes,
 * past the drawn indices (regions x indices a region), as many for the other streams: a vertex's index | stream << 28,
 * a strip's end 0x80000000 | stream, unused 0xffffffff.
 */
[[nodiscard]] bool UsesGeometryStreams(const IR::Program& program);
inline constexpr u32 kGsStreamEnd = 0x80000000u;
inline constexpr u32 kGsStreamShift = 28;

/*
 * (swvm) A fragment function's logic op and advanced blending (RuntimeInfo's logic_op and blend_ucode_*), on its
 * color outputs @frag_colors (stage_out.frag_color<n>, what the target holds as its parameter _dst<n>
 * [[color(n)]]), as the translator's epilogue: for the renderer's own fragment functions.
 */
[[nodiscard]] std::string BuildLogicOp(const RuntimeInfo& runtime_info, const std::array<bool, 8>& frag_colors);
[[nodiscard]] std::string BuildBlendUcode(const RuntimeInfo& runtime_info, const std::array<bool, 8>& frag_colors);
/* (swvm) Blending in the fragment function (RuntimeInfo's shader_blend_*), as the logic op's. */
[[nodiscard]] std::string BuildShaderBlend(const RuntimeInfo& runtime_info, const std::array<bool, 8>& frag_colors);
/* (swvm) The functions a fragment function's unorm conversions and blending call (swvm_unorm, swvm_blend_*). */
[[nodiscard]] const std::string& FragmentHelpers();

} // namespace Shader::Backend::MSL
