/*
 * Tegra X1 GM20B GPU core: a 3D draw, as handed to the renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tegra_gpu {

enum class Topology : uint32_t {
    Points = 0x0,
    Lines = 0x1,
    LineLoop = 0x2,
    LineStrip = 0x3,
    Triangles = 0x4,
    TriangleStrip = 0x5,
    TriangleFan = 0x6,
    Quads = 0x7,
    QuadStrip = 0x8,
    Polygon = 0x9,
    LinesAdjacency = 0xa,
    LineStripAdjacency = 0xb,
    TrianglesAdjacency = 0xc,
    TriangleStripAdjacency = 0xd,
    Patches = 0xe,
};

/* Index buffer formats. */
enum : uint32_t {
    kIndexU8 = 0,
    kIndexU16 = 1,
    kIndexU32 = 2,
};

constexpr uint32_t kNumStages = 5;
constexpr uint32_t kNumConstBuffers = 18;

struct ConstBufferBinding {
    uint64_t address = 0;
    uint32_t size = 0;
};
using ConstBufferBindings = ConstBufferBinding[kNumStages][kNumConstBuffers];

struct DrawCall {
    Topology topology = Topology::Points;
    bool indexed = false;
    /* Vertices, or indices when indexed. */
    uint32_t first = 0;
    uint32_t count = 0;
    uint32_t instance_count = 1;
    uint32_t base_vertex = 0;
    uint32_t base_instance = 0;
    uint64_t index_address = 0;
    uint32_t index_format = kIndexU32;
    /* Indices pushed in the command stream, as 32-bit values. */
    std::vector<uint32_t> inline_indices;
    /*
     * Not known yet (@args_ticket): the count, instances, first vertex and base instance are the words at
     * @args_offset of a pending write (its read @args_index, claimed: Core::claim_read). @count is the most vertices
     * there are, from 0, and what is drawn past them is nothing. Or (@args_instances) only the instances, the word
     * there; all else is known, and nothing gathered depends on them.
     */
    uint64_t args_ticket = 0, args_offset = 0;
    size_t args_index = 0;
    bool args_instances = false;
    static constexpr uint32_t kMostArgsVertices = 1u << 16; /* @count's most then: as many are gathered */
    /*
     * The most vertices drawn of a draw, and of all its instances, as a count of garbage must not take the host's
     * memory or keep the GPU busy: more than the GM20B could draw in several frames.
     */
    static constexpr uint32_t kMostVertices = 1u << 24;
    static constexpr uint64_t kMostTotalVertices = 1ull << 26;
    static uint32_t instances_within(uint32_t count, uint32_t instances)
    {
        return uint32_t(std::min<uint64_t>(instances, kMostTotalVertices / std::max(count, 1u)));
    }
    /*
     * The @count indices, of @index_format, from @indices_offset of a pending write (as the arguments: @indices_ticket,
     * @indices_index), not known here: those of vertices past number @indices_most are taken as of that one, all the
     * same (ThreedEngine::claim_indices).
     */
    uint64_t indices_ticket = 0, indices_offset = 0;
    size_t indices_index = 0;
    uint32_t indices_most = 0;
};

} // namespace tegra_gpu
