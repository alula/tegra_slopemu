/*
 * Tegra X1 GM20B GPU core: 2D engine (FERMI_TWOD_A), its blits
 * (PIXELS_FROM_MEMORY): between any two color formats (as values:
 * unpack_color, pack_color), filtered if bilinear. On the renderer from
 * a target it holds, or large ones, else on the CPU.
 *
 * Register layout and blit semantics as in Ryujinx's Engine/Twod
 * (Copyright Ryujinx Team and Contributors, MIT). Added for swvm.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

#include "channel.h"
#include "core.h"
#include "engine.h"
#include "resident_copy.h"
#include "surface.h"
#include "texture.h"

namespace tegra_gpu {

namespace {

/* Word offsets. A surface is {format, memory layout, block size, depth, layer, pitch, width, height, offset
 * upper, offset lower}, the destination's at kDst and the source's at kSrc. */
enum : uint32_t {
    kDst = 0x80,
    kSrc = 0x8c,
    kSampleMode = 0x223, /* SET_PIXELS_FROM_MEMORY_SAMPLE_MODE: bit 0 corner origin, bit 4 bilinear */
    kDstX0 = 0x22c,
    kDstY0 = 0x22d,
    kDstWidth = 0x22e,
    kDstHeight = 0x22f,
    kDuDxFrac = 0x230, /* then DuDxInt, DvDyFrac, DvDyInt, SrcX0Frac, SrcX0Int, SrcY0Frac */
    kSrcY0Int = 0x237, /* writing it starts the blit */
};

enum : uint32_t {
    kFormat = 0,
    kLayout = 1, /* bit 0: pitch */
    kBlockSize = 2,
    kDepth = 3,
    kLayer = 4,
    kPitch = 5,
    kWidth = 6,
    kHeight = 7,
    kOffsetUpper = 8,
};

/* A format of four 8-bit channels, unorm or sRGB: its order, and what its bytes mean (0: another format). */
struct Bytes4 {
    bool bgra;
    enum { kNone, kUnorm, kSrgb } values;
};
Bytes4 bytes4(uint32_t f)
{
    switch (f) {
    case 0xd5: case 0xf9: return { false, Bytes4::kUnorm };
    case 0xd6: case 0xfa: return { false, Bytes4::kSrgb };
    case 0xcf: case 0xe6: return { true, Bytes4::kUnorm };
    case 0xd0: case 0xe7: return { true, Bytes4::kSrgb };
    default: return { false, Bytes4::kNone };
    }
}

/* The byte of each colour byte from unorm to sRGB (@to_srgb), or back, as the console's blits convert them; alpha stays. */
struct Recode {
    uint8_t color[256];
};
const Recode &recode_table(bool to_srgb)
{
    static const auto make = [](uint32_t from, uint32_t to) {
        Recode t{};
        for (uint32_t v = 0; v < 256; v++) {
            const uint8_t px[4] = { uint8_t(v), uint8_t(v), uint8_t(v), uint8_t(v) };
            const uint8_t *const around[4] = { px, px, px, px };
            float c[4];
            const uint32_t raw[4] = {};
            filter_texels(from, around, 0, 0, c);
            clear_color_stored(to, c);
            t.color[v] = pack_color(to, c, raw)->pixel[0];
        }
        return t;
    };
    static const Recode tables[2] = { make(0xd6, 0xd5), make(0xd5, 0xd6) };
    return tables[to_srgb];
}

/* @n bytes of four-channel texels from @s to @d (may be the same) through @t, red and blue swapped if @swap. */
void recode_bytes(uint8_t *d, const uint8_t *s, uint32_t n, const Recode &t, bool swap)
{
    static const uint8_t kSame[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    static const uint8_t kSwapped[16] = { 2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15 };
    const uint8x16_t order = vld1q_u8(swap ? kSwapped : kSame), alpha = vreinterpretq_u8_u32(vdupq_n_u32(0xff000000));
    const uint8x16x4_t t0 = vld1q_u8_x4(t.color), t1 = vld1q_u8_x4(t.color + 64), t2 = vld1q_u8_x4(t.color + 128),
                       t3 = vld1q_u8_x4(t.color + 192);
    for (uint32_t i = 0; i < n; i += 16) {
        uint8_t part[16] = {}; /* (a last run of less than 16) */
        const uint32_t k = std::min(n - i, 16u);
        if (k < 16) {
            std::memcpy(part, s + i, k);
        }
        const uint8x16_t v = vqtbl1q_u8(k < 16 ? vld1q_u8(part) : vld1q_u8(s + i), order);
        /* Each quarter of the table: 0 for the bytes of the others, whose indices are past it. */
        const uint8x16_t low = vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, veorq_u8(v, vdupq_n_u8(0x40)))),
                         high = vorrq_u8(vqtbl4q_u8(t2, veorq_u8(v, vdupq_n_u8(0x80))),
                                         vqtbl4q_u8(t3, veorq_u8(v, vdupq_n_u8(0xc0))));
        const uint8x16_t r = vbslq_u8(alpha, v, vorrq_u8(low, high));
        if (k < 16) {
            vst1q_u8(part, r);
            std::memcpy(d + i, part, k);
        } else {
            vst1q_u8(d + i, r);
        }
    }
}

/*
 * The bytes of a row of a window's surface, run by run (SurfaceWindow::at's, without working out the whole address
 * of each): a pitch row is one run; a block linear row's 16-byte runs are a GOB's four sectors, GOB after GOB.
 */
class RowRuns {
public:
    explicit RowRuns(SurfaceWindow &window)
        : w_(window), s_(window.surface()), begin_(window.address() - window.surface().address),
          gob_step_(s_.pitch_linear ? 0 : s_.offset_bytes(64, 0) - s_.offset_bytes(0, 0))
    {
    }

    void start(uint32_t y)
    {
        for (uint32_t i = 0; i < (s_.pitch_linear ? 1u : 4u); i++) {
            sector_[i] = int64_t(s_.offset_bytes(i * 16, y)) - int64_t(begin_);
        }
    }

    /* Byte @xb of the row, with the @n after it (in one run), nullptr if outside the window. */
    uint8_t *at(uint32_t xb, uint32_t n)
    {
        const int64_t off = s_.pitch_linear ? sector_[0] + xb
                                            : sector_[(xb >> 4) & 3] + int64_t(xb >> 6) * int64_t(gob_step_) +
                                                  (xb & 15);
        return off >= 0 && uint64_t(off) + n <= w_.raw().size() ? w_.raw().data() + off : nullptr;
    }

    /*
     * Block linear: the row's bytes [xb, xb + 64 * gobs) from @from (contiguous), GOB by GOB, if xb starts a GOB and
     * all of them are in the window; false (nothing copied) if not.
     */
    bool copy_gobs(uint32_t xb, uint32_t gobs, const uint8_t *from)
    {
        if (s_.pitch_linear || xb % 64 || !gobs) {
            return false;
        }
        const int64_t first = int64_t(xb >> 6) * int64_t(gob_step_), last = first + int64_t(gobs - 1) * int64_t(gob_step_);
        for (int64_t sector : sector_) {
            if (sector + first < 0 || uint64_t(sector + last) + 16 > w_.raw().size()) {
                return false;
            }
        }
        uint8_t *base = w_.raw().data() + first;
        for (uint32_t g = 0; g < gobs; g++, base += gob_step_, from += 64) {
            for (int k = 0; k < 4; k++) {
                std::memcpy(base + sector_[k], from + 16 * k, 16);
            }
        }
        return true;
    }

private:
    SurfaceWindow &w_;
    const Surface &s_;
    uint64_t begin_, gob_step_;
    int64_t sector_[4] = {};
};

class TwodEngine : public Engine {
public:
    explicit TwodEngine(Channel &channel) : Engine(channel, kClassTwod) {}

protected:
    void on_write(uint32_t method, uint32_t value) override
    {
        /* The console refuses RGBA8UI as a source (measured). */
        if (method == kSrc + kFormat && value == 0xd9) {
            channel_.refuse(kClassTwod, method, value);
        } else if (method == kSrcY0Int) {
            blit();
        }
    }

private:
    bool surface(uint32_t base, Surface &s, uint32_t &format) const
    {
        format = reg(base + kFormat);
        s.address = (uint64_t(reg(base + kOffsetUpper) & 0xff) << 32) | reg(base + kOffsetUpper + 1);
        s.bytes_per_pixel = rt_format_bytes(format);
        s.width = reg(base + kWidth);
        s.height = reg(base + kHeight);
        s.pitch_linear = reg(base + kLayout) & 1;
        if (s.pitch_linear) {
            s.pitch = reg(base + kPitch);
        } else {
            /* Of a 3D surface (in blocks of depth): the slice of its layer. */
            s.block_height_log2 = (reg(base + kBlockSize) >> 4) & 7;
            s.block_depth_log2 = (reg(base + kBlockSize) >> 8) & 7;
            s.z = reg(base + kLayer);
            s = s.slice();
        }
        return s.bytes_per_pixel && s.width && s.height;
    }

    static bool scaled_of(int64_t dudx, int64_t dvdy) { return dudx != (1ll << 32) || dvdy != (1ll << 32); }

    /*
     * An unscaled blit of a target the renderer holds to a surface of the same format, as a copy on the
     * renderer: destination pixel (x, y) takes source pixel (floor(u0) + x - dx0, floor(v0) + y - dy0), clamped to
     * the source as the blit's (the last few columns and rows past its edge, copies of the edge's). False if it
     * cannot be (copy_between_targets; the blit then goes through memory).
     */
    bool copy_resident(const Surface &src, uint32_t src_format, const Surface &dst, uint32_t dst_format, double u0,
                       double v0, uint32_t dx0, uint32_t dy0, uint32_t dx1, uint32_t dy1)
    {
        Core &core = channel_.core();
        if (!core.has_renderer() || src_format != dst_format || u0 < 0 || v0 < 0 || src.ms_x || src.ms_y || dst.ms_x ||
            dst.ms_y) {
            return false;
        }
        const uint32_t w = dx1 - dx0, h = dy1 - dy0;
        const uint64_t sx = uint64_t(u0), sy = uint64_t(v0);
        /* Those inside the source; the others (each a copy) take its last column or row. */
        const uint32_t w_in = sx < src.width ? uint32_t(std::min<uint64_t>(w, src.width - sx)) : 0;
        const uint32_t h_in = sy < src.height ? uint32_t(std::min<uint64_t>(h, src.height - sy)) : 0;
        constexpr uint32_t kMaxClamped = 8;
        if (!w_in || !h_in || w - w_in > kMaxClamped || h - h_in > kMaxClamped) {
            return false;
        }
        GpuMemory &memory = channel_.memory();
        if (!core.targets().find_target(memory, src, src_format)) {
            return false;
        }
        std::vector<TexelCopy> copies{ { uint32_t(sx), uint32_t(sy), dx0, dy0, w_in, h_in } };
        for (uint32_t x = w_in; x < w; x++) {
            copies.push_back({ src.width - 1, uint32_t(sy), dx0 + x, dy0, 1, h_in });
        }
        for (uint32_t y = h_in; y < h; y++) {
            copies.push_back({ uint32_t(sx), src.height - 1, dx0, dy0 + y, w_in, 1 });
            for (uint32_t x = w_in; x < w; x++) {
                copies.push_back({ src.width - 1, src.height - 1, dx0 + x, dy0 + y, 1, 1 });
            }
        }
        return copy_between_targets(core, memory, { .src = src, .dst = dst, .src_format = src_format,
                                                    .dst_format = dst_format, .load_src = false, .load_dst = true,
                                                    .into = { dx0, dy0, dx1, dy1 }, .copies = copies });
    }

    /*
     * Any other blit of a target the renderer holds, drawn by it: scaled, filtered or converted, which takes the CPU
     * tens of milliseconds a picture and all of the GPU's work before it done. Also a large one from memory that the
     * CPU would make @by_pixel (about 0.25 us each), if not much of the source is loaded for nothing. Its colours as
     * Metal reads and filters them, invisibly off the console's (gpu_exact: on the CPU). False as copy_resident.
     */
    bool blit_resident(const Surface &src, uint32_t src_format, const Surface &dst, uint32_t dst_format,
                       const TargetBlit &blit, bool by_pixel)
    {
        Core &core = channel_.core();
        if (!core.has_renderer() || gpu_exact() || src.ms_x || src.ms_y || dst.ms_x || dst.ms_y ||
            !core.can_blit_target(src_format, dst_format, blit.filter)) {
            return false;
        }
        constexpr uint64_t kLarge = 64 * 64, kMostLoaded = 16; /* pixels; of the source for each written */
        const uint64_t pixels = uint64_t(blit.x1 - blit.x0) * (blit.y1 - blit.y0);
        const bool held = core.targets().find_target(channel_.memory(), src, src_format);
        if (!held && !(by_pixel && pixels >= kLarge && uint64_t(src.width) * src.height <= pixels * kMostLoaded &&
                       !core.targets().more_than_memory(channel_.memory(), src))) {
            return false;
        }
        return copy_between_targets(core, channel_.memory(),
                                    { .src = src, .dst = dst, .src_format = src_format, .dst_format = dst_format,
                                      .load_src = !held, .load_dst = true,
                                      .into = { blit.x0, blit.y0, blit.x1, blit.y1 }, .blit = &blit });
    }

    static int64_t fixed(uint32_t int_part, uint32_t frac, uint64_t more = 0)
    {
        return int64_t(((uint64_t(int_part) << 32) | frac) + more);
    }

    void blit()
    {
        Surface src, dst;
        uint32_t src_format, dst_format;
        if (!surface(kSrc, src, src_format) || !surface(kDst, dst, dst_format)) {
            channel_.log_unimp("2d: blit format 0x%x -> 0x%x", reg(kSrc + kFormat),
                               reg(kDst + kFormat));
            return;
        }
        const Bytes4 from8 = bytes4(src_format), to8 = bytes4(dst_format);
        const bool both8 = from8.values && to8.values, swap = both8 && from8.bgra != to8.bgra;
        const bool same_values = both8 && from8.values == to8.values;
        const bool same = src_format == dst_format || (same_values && !swap), swap_rb = same_values && swap;
        /* Any other pair: each texel as values, converted (integers as integers). */
        float probe[4];
        uint32_t probe_raw[4];
        bool src_int = false, dst_int = false;
        const uint8_t zero[16] = {};
        const bool src_known = unpack_color(src_format, zero, probe, probe_raw, &src_int);
        const bool dst_known = unpack_color(dst_format, zero, probe, probe_raw, &dst_int);
        if (!same && !swap_rb && (!src_known || !dst_known || !pack_color(dst_format, probe, probe_raw))) {
            channel_.log_unimp("2d: blit format 0x%x -> 0x%x", src_format, dst_format);
            return;
        }
        const uint32_t sbpp = src.bytes_per_pixel, bpp = dst.bytes_per_pixel;

        const int64_t dudx = fixed(reg(kDuDxFrac + 1), reg(kDuDxFrac));
        const int64_t dvdy = fixed(reg(kDuDxFrac + 3), reg(kDuDxFrac + 2));
        const bool corner = reg(kSampleMode) & 1;
        const bool bilinear = (reg(kSampleMode) >> 4) & 1;
        /*
         * Where the first destination pixel samples, in source pixels (texel x covers [x, x + 1)). Centre origin is
         * half a texel on from SRC_X0/Y0 whatever the scale, not half a step (console, twod_probe.py).
         */
        constexpr int64_t kHalf = 1ll << 31;
        const int64_t u0_fixed = fixed(reg(kDuDxFrac + 5), reg(kDuDxFrac + 4), corner ? 0 : kHalf);
        const int64_t v0_fixed = fixed(reg(kSrcY0Int), reg(kDuDxFrac + 6), corner ? 0 : kHalf);
        const double u0 = double(u0_fixed) / 4294967296.0, v0 = double(v0_fixed) / 4294967296.0;
        const double du = double(dudx) / 4294967296.0, dv = double(dvdy) / 4294967296.0;
        /*
         * Bilinear: between the texels around the position less half a texel, rounded down to 1/256 (filter_texels).
         * An unscaled blit too, unless it samples texels at their centres. (Integers are not: RGBA8UI is a class error on
         * the console.)
         */
        const bool scaled = scaled_of(dudx, dvdy);
        const auto between = [](int64_t at) { return uint32_t((uint64_t(at) - kHalf) >> 24) & 0xff; };
        const bool filter = bilinear && src_known && !src_int && (scaled || between(u0_fixed) || between(v0_fixed));
        /* Not filtered, between unorm and sRGB: by the byte. */
        const Recode *const recode = both8 && !same_values && !filter ? &recode_table(to8.values == Bytes4::kSrgb)
                                                                      : nullptr;
        const bool convert = !(same || swap_rb || recode) || filter;
        /* 4-byte pixels' channels in the destination's order and encoding. */
        const auto recolour = [&](uint8_t *d, const uint8_t *s, uint32_t n) { recode_bytes(d, s, n, *recode, swap); };

        const uint32_t dx0 = std::min(reg(kDstX0), dst.width), dy0 = std::min(reg(kDstY0), dst.height);
        const uint32_t dx1 = uint32_t(std::min<uint64_t>(uint64_t(dx0) + reg(kDstWidth), dst.width));
        const uint32_t dy1 = uint32_t(std::min<uint64_t>(uint64_t(dy0) + reg(kDstHeight), dst.height));
        if (dx0 >= dx1 || dy0 >= dy1) {
            return;
        }
        channel_.log_once("2d: blit %ux%u (0x%x, %s) -> %ux%u (0x%x, %s), %s", src.width, src.height,
                          src_format, src.pitch_linear ? "pitch" : "block linear", dst.width,
                          dst.height, dst_format, dst.pitch_linear ? "pitch" : "block linear",
                          filter ? "bilinear" : scaled ? "point" : "unscaled");

        /* Pending draws may render into the source. */
        channel_.flush_pending();
        if (!scaled && !filter && copy_resident(src, src_format, dst, dst_format, u0, v0, dx0, dy0, dx1, dy1)) {
            return;
        }
        if (blit_resident(src, src_format, dst, dst_format,
                          { src.width, src.height, dx0, dy0, dx1, dy1, u0_fixed, v0_fixed, dudx, dvdy, filter },
                          scaled || convert)) {
            return;
        }

        /* The source rows the blit can sample, clamped to the surface. */
        auto clamp_x = [&](double u) { return uint32_t(std::clamp<double>(u, 0, src.width - 1)); };
        auto clamp_y = [&](double v) { return uint32_t(std::clamp<double>(v, 0, src.height - 1)); };
        const double u_last = u0 + du * (dx1 - dx0 - 1), v_last = v0 + dv * (dy1 - dy0 - 1);
        const uint32_t sy0 = clamp_y(std::min(v0, v_last) - 1), sy1 = clamp_y(std::max(v0, v_last) + 1) + 1;
        const uint32_t sx1 = clamp_x(std::max(u0, u_last) + 1) + 1;

        /*
         * Unscaled and unconverted: each row as runs of the bytes both layouts keep together (a pitch row whole, a
         * GOB's 16-byte sectors), not pixel by pixel (a 1080p video frame blitted each picture took 26 ms that way).
         * Columns past the source's last take its last, as clamp_x has them.
         */
        const bool runs = !convert && !scaled && 16 % bpp == 0 && u0 >= 0 && v0 >= 0 && uint64_t(u0) < src.width;
        /* A pitch source of runs is read row by row as it is copied, not into a window first. */
        const bool src_rows = runs && src.pitch_linear;
        SurfaceWindow sw, dw;
        if ((!src_rows && !sw.load(channel_.memory(), src, sx1 * sbpp, sy0, sy1)) ||
            !dw.load(channel_.memory(), dst, dx1 * bpp, dy0, dy1, !runs)) {
            channel_.log_unimp("2d: cannot access blit 0x%llx -> 0x%llx",
                               (unsigned long long)src.address, (unsigned long long)dst.address);
            return;
        }

        const auto store = [&](uint32_t y0, uint32_t y1) {
            if (!dw.store_rect(channel_.memory(), dx0 * bpp, dx1 * bpp, y0, y1)) {
                channel_.log_unimp("2d: cannot write blit 0x%llx -> 0x%llx", (unsigned long long)src.address,
                                   (unsigned long long)dst.address);
            }
        };
        if (runs) {
            const uint32_t sx0 = uint32_t(u0), w_in = std::min(dx1 - dx0, src.width - sx0);
            const uint32_t sxb0 = sx0 * bpp, end = (dx0 + w_in) * bpp;
            std::vector<uint8_t> line(src_rows ? size_t(w_in) * bpp : 0);
            RowRuns d_row(dw);
            std::optional<RowRuns> s_row;
            if (!src_rows) {
                s_row.emplace(sw);
            }
            uint32_t unstored = dy0;
            for (uint32_t y = dy0; y < dy1; y++) {
                const uint32_t sy = clamp_y(v0 + dv * (y - dy0));
                d_row.start(y);
                const uint8_t *from = nullptr;      /* src_rows: the source row from byte sxb0, recoloured */
                if (src_rows) {
                    if (!channel_.memory().read(src.address + src.offset_bytes(sxb0, sy), line.data(), line.size())) {
                        store(unstored, y); /* (a row that cannot be read leaves the destination's) */
                        unstored = y + 1;
                        continue;
                    }
                    if (recode) {
                        recolour(line.data(), line.data(), uint32_t(line.size()));
                    }
                    from = line.data();
                } else {
                    s_row->start(sy);
                }
                uint32_t xb = dx0 * bpp, sxb = sxb0;
                /* A contiguous source row into whole GOBs. */
                const uint8_t *contiguous = from ? from : src.pitch_linear ? s_row->at(sxb, end - xb) : nullptr;
                if (contiguous && d_row.copy_gobs(xb, (end - xb) / 64, contiguous)) {
                    if (swap_rb) {
                        for (uint32_t x = xb; x < xb + (end - xb) / 64 * 64; x += bpp) {
                            uint8_t *d = d_row.at(x, bpp);
                            std::swap(d[0], d[2]);
                        }
                    }
                    const uint32_t done = (end - xb) / 64 * 64;
                    xb += done;
                    sxb += done;
                }
                while (xb < end) {
                    const uint32_t n = std::min({ dst.run_bytes(xb), src.run_bytes(sxb), end - xb });
                    uint8_t *d = d_row.at(xb, n);
                    const uint8_t *s = from ? from + (sxb - sxb0) : s_row->at(sxb, n);
                    if (d && s && recode && !from) {
                        recolour(d, s, n);
                    } else if (d && s) {
                        if (n == 16) {
                            std::memcpy(d, s, 16);  /* (a GOB's sector: inlined) */
                        } else {
                            std::memcpy(d, s, n);
                        }
                        if (swap_rb) {
                            for (uint32_t i = 0; i < n; i += bpp) {
                                std::swap(d[i], d[i + 2]);
                            }
                        }
                    }
                    xb += n;
                    sxb += n;
                }
                const uint8_t *last = from ? from + (w_in - 1) * bpp : s_row->at((src.width - 1) * bpp, bpp);
                for (uint32_t xb = end; xb < dx1 * bpp; xb += bpp) {
                    uint8_t *d = d_row.at(xb, bpp);
                    if (d && last && recode && !from) {
                        recolour(d, last, bpp);
                    } else if (d && last) {
                        std::memcpy(d, last, bpp);
                        if (swap_rb) {
                            std::swap(d[0], d[2]);
                        }
                    }
                }
            }
            store(unstored, dy1);
            return;
        }

        uint8_t px[16];
        /* Source texel (x, y) as values (sRGB's as the console's filter has them: it decodes with its own table). */
        const bool src_srgb = from8.values == Bytes4::kSrgb;
        auto texel = [&](uint32_t x, uint32_t y, float c[4], uint32_t raw[4]) {
            const uint8_t *s = sw.at(x * sbpp, y);
            if (s && src_srgb) {
                const uint8_t *const around[4] = { s, s, s, s };
                return filter_texels(src_format, around, 0, 0, c);
            }
            return s && unpack_color(src_format, s, c, raw);
        };
        for (uint32_t y = dy0; y < dy1; y++) {
            const double v = v0 + dv * (y - dy0);
            for (uint32_t x = dx0; x < dx1; x++) {
                const double u = u0 + du * (x - dx0);
                uint8_t *d = dw.at(x * bpp, y);
                if (!d) {
                    break;
                }
                if (convert) {
                    float c[4];
                    uint32_t raw[4] = {};
                    if (filter) {
                        const int64_t fu = int64_t(uint64_t(u0_fixed) + uint64_t(dudx) * (x - dx0));
                        const int64_t fv = int64_t(uint64_t(v0_fixed) + uint64_t(dvdy) * (y - dy0));
                        const double bu = double(int64_t(uint64_t(fu) - kHalf) >> 32);
                        const double bv = double(int64_t(uint64_t(fv) - kHalf) >> 32);
                        const uint32_t x0 = clamp_x(bu) * sbpp, x1 = clamp_x(bu + 1) * sbpp;
                        const uint32_t y0 = clamp_y(bv), y1 = clamp_y(bv + 1);
                        const uint8_t *const around[4] = { sw.at(x0, y0), sw.at(x1, y0), sw.at(x0, y1), sw.at(x1, y1) };
                        if (!around[0] || !around[1] || !around[2] || !around[3] ||
                            !filter_texels(src_format, around, between(fu), between(fv), c)) {
                            continue;
                        }
                    } else if (!texel(clamp_x(u), clamp_y(v), c, raw)) {
                        continue;
                    }
                    /* Integers to integers as they are; else as values (integers' as floats, floats' truncated). */
                    if (dst_int && !src_int) {
                        for (int k = 0; k < 4; k++) {
                            raw[k] = uint32_t(int32_t(c[k]));
                        }
                    }
                    if (!dst_int) {
                        clear_color_stored(dst_format, c); /* (as the console converts to it) */
                    }
                    const auto packed = pack_color(dst_format, c, raw);
                    if (packed) {
                        std::memcpy(d, packed->pixel.data(), bpp);
                    }
                    continue;
                } else {
                    const uint8_t *s = sw.at(clamp_x(u) * bpp, clamp_y(v));
                    if (!s) {
                        continue;
                    }
                    std::memcpy(px, s, bpp);
                }
                if (swap_rb) {
                    std::swap(px[0], px[2]);
                } else if (recode) {
                    recolour(px, px, bpp);
                }
                std::memcpy(d, px, bpp);
            }
        }
        store(dy0, dy1);
    }
};

} // namespace

std::unique_ptr<Engine> make_twod_engine(Channel &channel)
{
    return std::make_unique<TwodEngine>(channel);
}

} // namespace tegra_gpu
