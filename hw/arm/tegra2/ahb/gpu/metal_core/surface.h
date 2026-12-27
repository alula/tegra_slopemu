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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace tegra_gpu {

class GpuMemory;
struct Rect;

/* A 2D surface; for pitch linear surfaces, @pitch is in bytes. */
struct Surface {
    uint64_t address = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t bytes_per_pixel = 0;
    bool pitch_linear = false;
    uint32_t pitch = 0;
    uint32_t block_height_log2 = 0; /* in GOBs */
    /*
     * Of a 3D block linear surface: its blocks' depth (log2, in GOBs), and the slice the surface is (its rows
     * are those of slice @z).
     */
    uint32_t block_depth_log2 = 0;
    uint32_t z = 0;
    /* Rows padded to a multiple of 2^n GOBs across (the TIC's tile width spacing). */
    uint32_t tile_width_log2 = 0;
    /* GOBs across a row of a block linear surface. */
    uint32_t gobs_x() const
    {
        const uint32_t n = (width * bytes_per_pixel + 63) >> 6, a = (1u << tile_width_log2) - 1;
        return (n + a) & ~a;
    }
    /*
     * Multisampled: log2 of the samples of a pixel across and down (Ryujinx's SamplesInX/Y). @width and
     * @height count samples, as memory holds them (sample (i, j) of pixel (x, y) at (x << ms_x | i, y << ms_y | j));
     * the renderer keeps one value per pixel, host_width() x host_height().
     */
    uint32_t ms_x = 0, ms_y = 0;
    /*
     * Of a draw's one colour target: the bytes from it to the next layer of the texture its registers name, 0 not
     * known. Says how it may best be kept (TargetCache::run_layer), not which surface it is: equal to any other.
     */
    struct LayerStep {
        uint64_t bytes = 0;
        bool operator==(const LayerStep &) const { return true; }
    } layer_step;
    /*
     * Of one that is some rows of a render target (part, of one held): the target's rows above and below it. Says where
     * the renderer has it, not which surface it is: equal to any other.
     */
    struct RowsBeside {
        uint32_t above = 0, below = 0;
        bool operator==(const RowsBeside &) const { return true; }
    } beside;
    uint32_t host_width() const { return std::max(width >> ms_x, 1u); }
    uint32_t host_height() const { return std::max(height >> ms_y, 1u); }

    uint64_t size() const;
    /* Byte offset of pixel (x, y). */
    uint64_t offset(uint32_t x, uint32_t y) const { return offset_bytes(x * bytes_per_pixel, y); }
    /* Byte offset of byte @xb of row @y. */
    uint64_t offset_bytes(uint32_t xb, uint32_t y) const;
    /*
     * The bytes of rows [y0, y1) up to byte @xb_end of each row: [begin, end).
     * Block linear surfaces cover whole rows of blocks.
     */
    void row_span(uint32_t xb_end, uint32_t y0, uint32_t y1, uint64_t &begin, uint64_t &end) const;
    /* Contiguous bytes starting at byte @xb of a row. */
    uint32_t run_bytes(uint32_t xb) const { return pitch_linear ? UINT32_MAX : 16 - (xb & 15); }
    /*
     * The runs of bytes from its address, [begin, end) in order, that bytes [@xb0, @xb1) of rows [@y0, @y1) are, each
     * as far as they go on in memory: @add(offset, bytes), which says whether to go on.
     */
    template <typename Add> void rect_runs(uint32_t xb0, uint32_t xb1, uint32_t y0, uint32_t y1, const Add &add) const;
    /* Its pixels' bytes so, without padding, into @runs (emptied first): false if more than @most. */
    bool pixel_runs(size_t most, std::vector<std::pair<uint64_t, uint64_t>> &runs) const;
    /* Whether the pixels cover every byte of the surface, without padding. */
    bool covers_all_bytes() const;
    /*
     * Whether this and @other are slices of 3D surfaces whose GOBs are not the same, though their spans
     * (row_span) meet: blocks of one shape, deeper than a GOB, each slice its run of GOBs in every block.
     */
    bool slices_apart(const Surface &other) const;
    /*
     * The same surface with its slice in its address, not in @z: each slice is at an address of its own, and the same
     * surface whichever way it was named (as a slice of the volume, or by where its GOBs start).
     */
    Surface slice() const
    {
        Surface s = *this;
        s.address += z ? offset_bytes(0, 0) : 0;
        s.z = 0;
        return s;
    }
    /*
     * The surface that is @r of this one, where memory has it: any part of a pitch linear one, whole rows of blocks (or
     * down to the last row) of a block linear one, not of blocks deeper than a GOB. Else none.
     */
    std::optional<Surface> part(const Rect &r) const;

    bool operator==(const Surface &) const = default;
};

/*
 * @s multisampled as MSAA mode @mode (SET_ANTI_ALIAS, the TIC's MSAA mode): the samples of a pixel across and
 * down, as the hardware's modes name them (Ryujinx's TextureMsaaMode has 1x1, 2x2, 4x2, 2x1 D3D and 4x4 of them).
 */
inline void set_msaa(Surface &s, uint32_t mode)
{
    static constexpr uint8_t kShape[16][2] = {
        { 0, 0 }, { 1, 0 }, { 1, 1 }, { 2, 1 }, { 2, 1 }, { 1, 0 }, { 2, 2 }, { 0, 0 },
        { 1, 1 }, { 1, 1 }, { 2, 1 }, { 2, 1 }, { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 },
    };
    s.ms_x = kShape[mode & 0xf][0];
    s.ms_y = kShape[mode & 0xf][1];
}

/* Refuse to touch surfaces larger than this; such state is garbage. */
constexpr uint64_t kMaxSurfaceSize = 256ull << 20;
/*
 * The largest texture and target: texels (samples) each way, of a 3D one; and layers. Metal's (it ends the process at one
 * larger); headers and registers may say more.
 */
constexpr uint32_t kMaxTextureSize = 16384, kMaxVolumeSize = 2048, kMaxTextureLayers = 2048;

/* A host copy of the rows of a surface that an operation touches. */
class SurfaceWindow {
public:
    /*
     * Rows [y0, y1), bytes [0, xb_end) of each. With @read false the
     * window starts zeroed, for when every byte of it is overwritten.
     */
    bool load(GpuMemory &memory, const Surface &surface, uint32_t xb_end, uint32_t y0,
              uint32_t y1, bool read = true);
    /*
     * As load, but neither reading nor zeroing: the window's bytes are what its storage held, for a caller
     * that replaces every one of them.
     */
    bool place(const Surface &surface, uint32_t xb_end, uint32_t y0, uint32_t y1);
    /* The surface's pixels, of a window over all of it: what is between them in memory stays (as store_rect). */
    bool store(GpuMemory &memory) const;
    /*
     * Only bytes [@xb0, @xb1) of rows [@y0, @y1): the others of the window stay as memory has them by now, which may
     * be newer than the window's (the CPU's, written since the work was submitted), and need not be loaded.
     */
    bool store_rect(GpuMemory &memory, uint32_t xb0, uint32_t xb1, uint32_t y0, uint32_t y1) const;
    /* Store @data (the window's size of bytes) in its place. */
    bool store(GpuMemory &memory, const uint8_t *data) const;
    /* Storage to use again (a large window's fresh pages cost more than its bytes), and back. */
    void adopt(std::vector<uint8_t> &&storage) { buf_ = std::move(storage); }
    std::vector<uint8_t> take() { return std::move(buf_); }

    /* Byte @xb of row @y, nullptr if outside the window. */
    uint8_t *at(uint32_t xb, uint32_t y)
    {
        const uint64_t off = surface_.offset_bytes(xb, y);
        return off >= begin_ && off < begin_ + buf_.size() ? &buf_[off - begin_] : nullptr;
    }
    const Surface &surface() const { return surface_; }
    /* Where its bytes are in memory. */
    uint64_t address() const { return surface_.address + begin_; }
    /* The window's bytes as they are in memory. */
    const std::vector<uint8_t> &raw() const { return buf_; }
    std::vector<uint8_t> &raw() { return buf_; }

private:
    bool store_rect(GpuMemory &memory, const uint8_t *data, uint32_t xb0, uint32_t xb1, uint32_t y0, uint32_t y1) const;
    Surface surface_;
    uint64_t begin_ = 0;
    std::vector<uint8_t> buf_;
};

struct Rect {
    uint32_t x0, y0, x1, y1; /* [x0, x1) x [y0, y1) */

    bool empty() const { return x0 >= x1 || y0 >= y1; }
};

/* @r, in pixels, as the samples memory holds of them (a multisampled @s's). */
inline Rect samples_of(const Surface &s, Rect r)
{
    const auto shift = [](uint32_t v, uint32_t n) { return v >= (UINT32_MAX >> n) ? UINT32_MAX : v << n; };
    return { shift(r.x0, s.ms_x), shift(r.y0, s.ms_y), shift(r.x1, s.ms_x), shift(r.y1, s.ms_y) };
}

/* The rows of a window loaded over the whole surface, tightly packed. */
void window_to_linear(SurfaceWindow &window, std::vector<uint8_t> &out);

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
/*
 * The reverse of pack_color: the texel at @pixel of @rt_format as values (@color: normalized and float
 * formats' values, integer formats' as floats; @raw: integer formats' integers, sign extended), components it lacks
 * 0 (alpha 1). Whether it knows the format; @integer: whether it holds integers.
 */
bool unpack_color(uint32_t rt_format, const uint8_t *pixel, float color[4], uint32_t raw[4], bool *integer = nullptr);

/*
 * The texture unit's bilinear filter of the texels (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1) of @rt_format, not an
 * integer one, at @fx, @fy of 256 between them (console, gaps_probe twod). Whether it knows the format.
 */
bool filter_texels(uint32_t rt_format, const uint8_t *const texels[4], uint32_t fx, uint32_t fy, float color[4]);

/*
 * The colour a clear stores in a render target of @rt_format: each unorm component as the hardware converts
 * it, given back as the value that converts exactly to that (for the renderer's clears and pack_color alike); fp16
 * and R11G11B10F components truncated (to_small_float). Others unchanged.
 */
void clear_color_stored(uint32_t rt_format, float color[4]);
/*
 * The clear registers' words @raw as an integer target of @rt_format stores them: the nearest value each channel holds
 * (gaps_probe int_clear, as its draws). Unchanged for other formats.
 */
void clear_integer_stored(uint32_t rt_format, uint32_t raw[4]);
/* @color as a blended target of @rt_format takes a blend input (blend_kind): the blend constant's. */
void blend_input_stored(uint32_t rt_format, float color[4]);

/*
 * A depth clear's value as a target of zeta format @zeta_format stores it (measured, tools/gputest depth_probe),
 * back as a depth (a unorm one's step over its largest); a float one's as it is.
 */
float clear_depth_stored(uint32_t zeta_format, float depth);
/* @x as a 24-bit unorm depth target stores it, draws and clears alike (measured). */
uint32_t depth_unorm24(float x);

/* Pack depth/stencil for a zeta format; nullopt if unsupported. */
struct PackedDepth {
    uint32_t bytes_per_pixel;
    std::array<uint8_t, 8> pixel;
    std::array<uint8_t, 8> depth_mask;
    std::array<uint8_t, 8> stencil_mask;
};
std::optional<PackedDepth> pack_depth(uint32_t zeta_format, float depth, uint8_t stencil);

uint64_t hash_bytes(const void *data, size_t len, uint64_t hash = 0x9e3779b97f4a7c15ull);

} // namespace tegra_gpu
