/*
 * Tegra X1 GM20B GPU core: surfaces in GPU memory.
 *
 * Block linear layout as in yuzu's video_core/textures/decoders.cpp
 * (Copyright 2018 yuzu Emulator Project, GPL-2.0-or-later).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace tegra_gpu {

class GpuMemory;

/* A 2D surface; for pitch linear surfaces, @pitch is in bytes. */
struct Surface {
    uint64_t address = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t bytes_per_pixel = 0;
    bool pitch_linear = false;
    uint32_t pitch = 0;
    uint32_t block_height_log2 = 0; /* in GOBs */

    uint64_t size() const;
    /* Byte offset of pixel (x, y). */
    uint64_t offset(uint32_t x, uint32_t y) const;
};

struct Rect {
    uint32_t x0, y0, x1, y1; /* [x0, x1) x [y0, y1) */

    bool empty() const { return x0 >= x1 || y0 >= y1; }
};

/*
 * Fill @rect of @surface with @pixel (bytes_per_pixel bytes). Only bytes
 * set in @byte_mask (same size as a pixel) are written.
 */
bool fill_surface(GpuMemory &memory, const Surface &surface, const Rect &rect,
                  const uint8_t *pixel, const uint8_t *byte_mask);

/* Pack a clear color for a render target format; nullopt if unsupported. */
struct PackedColor {
    uint32_t bytes_per_pixel;
    std::array<uint8_t, 16> pixel;
    /* Bytes that each of R, G, B, A occupies, for color write masks. */
    std::array<std::array<uint8_t, 16>, 4> channel_mask;
};
std::optional<PackedColor> pack_color(uint32_t rt_format, const float color[4],
                                      const uint32_t raw[4]);
/* Bytes per pixel of a render target format, 0 if unknown. */
uint32_t rt_format_bytes(uint32_t rt_format);

/* Pack depth/stencil for a zeta format; nullopt if unsupported. */
struct PackedDepth {
    uint32_t bytes_per_pixel;
    std::array<uint8_t, 8> pixel;
    std::array<uint8_t, 8> depth_mask;
    std::array<uint8_t, 8> stencil_mask;
};
std::optional<PackedDepth> pack_depth(uint32_t zeta_format, float depth, uint8_t stencil);

} // namespace tegra_gpu
