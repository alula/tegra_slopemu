/*
 * Tegra X1 GM20B GPU core: interface to the host renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "draw.h"
#include "engine.h"
#include "shader.h"
#include "texture.h"

namespace tegra_gpu {

constexpr uint32_t kNumRenderTargets = 8;
constexpr uint32_t kNumVertexStreams = 32;
constexpr uint32_t kUniformBufferSize = 0x10000;

/* A render target as tightly packed rows; written back after the draw. */
struct RenderTargetData {
    uint32_t format = 0; /* 0: no target */
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> pixels;
};

struct VertexStreamData {
    bool enabled = false;
    uint32_t stride = 0;
    uint32_t divisor = 0; /* 0: per vertex */
    std::vector<uint8_t> data;
};

/* A texture and its sampler, bound to one texture unit. */
struct TextureData {
    uint32_t unit = 0;
    /* Identifies header and contents; 0 if nothing can be bound. */
    uint64_t key = 0;
    Tic tic{};
    uint32_t tsc[8] = {};
    TextureFormat format{};
    bool array = false;
    uint32_t layers = 1;
    /*
     * Level 0 of each layer, tightly packed rows of blocks (RGBA8 texels for
     * ASTC); empty if the renderer has @key.
     */
    std::vector<uint8_t> data;
};

/* A global memory buffer the shaders access as a storage buffer. */
struct StorageBufferData {
    uint64_t address = 0;
    bool written = false;
    std::vector<uint8_t> data; /* written back if @written */
};

/* Everything a draw reads from guest memory, gathered by the caller. */
struct DrawInput {
    const GraphicsPipeline *pipeline = nullptr;
    EngineRegs regs{};
    DrawCall call;
    /* Indices from the first one drawn, in call.index_format. */
    std::vector<uint8_t> indices;
    std::array<VertexStreamData, kNumVertexStreams> streams;
    /* kUniformBufferSize bytes each, in binding order. */
    std::vector<std::vector<uint8_t>> uniform_buffers;
    std::vector<TextureData> textures;
    /* In binding order. */
    std::vector<StorageBufferData> storage_buffers;
    std::array<RenderTargetData, kNumRenderTargets> targets;
};

class Renderer {
public:
    virtual ~Renderer() = default;
    /* Returns false if nothing was drawn, so the targets need no write back. */
    virtual bool draw(DrawInput &input) = 0;
    /* Whether a texture with @key is cached, so its data need not be read. */
    virtual bool has_texture(uint64_t key) const = 0;
    /* A graphics debugger capture is open; end it after the submission. */
    virtual bool capturing() const { return false; }
    virtual void end_capture() {}
};

} // namespace tegra_gpu
