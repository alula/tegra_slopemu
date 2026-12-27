/*
 * Tegra X1 GM20B GPU core: copy engine (MAXWELL_DMA_COPY_A).
 *
 * Behaviour as in Ryujinx's Engine/Dma/DmaClass.cs (Copyright Ryujinx
 * Team and Contributors, MIT).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>

#include "channel.h"
#include "core.h"
#include "engine.h"
#include "resident_copy.h"
#include "settings.h"
#include "surface.h"

namespace tegra_gpu {

namespace {

/* Word offsets. */
enum : uint32_t {
    kSemaphoreA = 0x90,
    kSemaphoreB = 0x91,
    kSemaphorePayload = 0x92,
    kLaunchDma = 0xc0,
    kOffsetInUpper = 0x100,
    kOffsetInLower = 0x101,
    kOffsetOutUpper = 0x102,
    kOffsetOutLower = 0x103,
    kPitchIn = 0x104,
    kPitchOut = 0x105,
    kLineLengthIn = 0x106,
    kLineCount = 0x107,
    kRemapConstA = 0x1c0,
    kRemapConstB = 0x1c1,
    kRemapComponents = 0x1c2,
    kDstBlockSize = 0x1c3, /* then width, height, depth, layer, origin */
    kSrcBlockSize = 0x1ca,
};

enum : uint32_t {
    kTexBlockSize = 0,
    kTexWidth = 1,
    kTexHeight = 2,
    kTexDepth = 3,
    kTexLayer = 4,
    kTexOrigin = 5,
};

/* LAUNCH_DMA fields. */
enum : uint32_t {
    kDataTransferMask = 0x3,
    kSrcPitch = 1u << 7,
    kDstPitch = 1u << 8,
    kMultiLine = 1u << 9,
    kRemap = 1u << 10,
};

enum RemapSource : uint32_t {
    kRemapSrcX = 0,
    kRemapSrcW = 3,
    kRemapConstAComp = 4,
    kRemapConstBComp = 5,
    kRemapNoWrite = 6,
};

class DmaEngine : public Engine {
public:
    explicit DmaEngine(Channel &channel) : Engine(channel, kClassDma) {}

protected:
    void on_write(uint32_t method, uint32_t value) override
    {
        if (method == kLaunchDma) {
            if (value & kDataTransferMask) {
                copy(value);
            }
            release_semaphore(value);
        }
    }

private:
    struct Side {
        Surface surface;
        uint32_t x = 0; /* in elements */
        uint32_t y = 0;
        /* A negative pitch: row y of the copy is the surface's row (rows - 1 - y), the surface turned over. */
        bool flip = false;
        uint32_t row(uint32_t y, uint32_t rows) const { return flip ? rows - 1 - y : y; }
    };

    /* One side of a 2D copy; @bpp is the element size. A block linear one's columns are given in @unit elements. */
    Side side(bool pitch, uint64_t address, uint32_t pitch_reg, uint32_t tex, uint32_t bpp,
              uint32_t x_count, uint32_t unit = 1) const
    {
        Side side;
        Surface &s = side.surface;
        s.address = address;
        s.bytes_per_pixel = bpp;
        if (pitch) {
            s.pitch_linear = true;
            s.pitch = reg(pitch_reg);
            /*
             * A negative pitch, as Ryujinx's: row y at the address plus y times it, so rows go down in
             * memory; the same as the surface of the last row up, turned over.
             */
            if (int32_t(s.pitch) < 0) {
                s.pitch = uint32_t(-int32_t(s.pitch));
                s.address -= uint64_t(s.pitch) * (reg(kLineCount) - 1);
                side.flip = true;
            }
            s.width = std::max(s.pitch / bpp, x_count);
            s.height = reg(kLineCount);
        } else {
            s.width = reg(tex + kTexWidth) * unit;
            s.height = reg(tex + kTexHeight);
            s.block_height_log2 = (reg(tex + kTexBlockSize) >> 4) & 0xf;
            /* SET_*_BLOCK_SIZE depth (bits 11:8) and SET_*_LAYER: slice LAYER of a 3D surface. */
            s.block_depth_log2 = (reg(tex + kTexBlockSize) >> 8) & 0xf;
            s.z = reg(tex + kTexLayer);
            s = s.slice();
            side.x = (reg(tex + kTexOrigin) & 0xffff) * unit;
            side.y = reg(tex + kTexOrigin) >> 16;
        }
        return side;
    }

    void copy(uint32_t launch)
    {
        const uint32_t remap_cfg = reg(kRemapComponents);
        const uint32_t comp_size = ((remap_cfg >> 16) & 3) + 1;
        const uint32_t src_comps = ((remap_cfg >> 20) & 3) + 1;
        const uint32_t dst_comps = ((remap_cfg >> 24) & 3) + 1;
        /* A remap that leaves every component where it is (Mesa's copies of textures) is a copy of elements' bytes. */
        bool remap = false;
        for (uint32_t c = 0; c < dst_comps && (launch & kRemap); c++) {
            remap |= src_comps != dst_comps || ((remap_cfg >> (4 * c)) & 7) != c;
        }
        const uint32_t element = (launch & kRemap) && !remap ? src_comps * comp_size : 1;
        const uint32_t src_bpp = remap ? src_comps * comp_size : 1;
        const uint32_t dst_bpp = remap ? dst_comps * comp_size : 1;

        const uint64_t src_va = reg64(kOffsetInUpper);
        const uint64_t dst_va = reg64(kOffsetOutUpper);
        const uint32_t x_count = reg(kLineLengthIn) * element;
        const bool multi_line = launch & kMultiLine;
        const uint32_t y_count = multi_line ? reg(kLineCount) : 1;
        if (x_count == 0 || y_count == 0) {
            return;
        }

        if (setting_on(SET_TARGET_LOG)) {
            std::fprintf(stderr, "target copy 0x%llx -> 0x%llx: the copy engine\n", (unsigned long long)src_va,
                         (unsigned long long)dst_va);
        }
        channel_.trace("dma: copy 0x%llx -> 0x%llx, %ux%u, launch 0x%x remap 0x%x",
                       (unsigned long long)src_va, (unsigned long long)dst_va, x_count, y_count,
                       launch, remap ? remap_cfg : 0);

        if (!multi_line && !remap) {
            copy_linear(src_va, dst_va, x_count);
            return;
        }

        Side src, dst;
        if (multi_line) {
            src = side(launch & kSrcPitch, src_va, kPitchIn, kSrcBlockSize, src_bpp, x_count, element);
            dst = side(launch & kDstPitch, dst_va, kPitchOut, kDstBlockSize, dst_bpp, x_count, element);
        } else {
            src = side(true, src_va, 0, 0, src_bpp, x_count);
            dst = side(true, dst_va, 0, 0, dst_bpp, x_count);
            src.surface.pitch = x_count * src_bpp;
            dst.surface.pitch = x_count * dst_bpp;
            src.surface.address = src_va;
            dst.surface.address = dst_va;
            src.flip = dst.flip = false;
            src.surface.width = dst.surface.width = x_count;
            src.surface.height = dst.surface.height = 1;
        }
        if ((!src.surface.pitch_linear && src.x + x_count > src.surface.width) ||
            (!dst.surface.pitch_linear && dst.x + x_count > dst.surface.width)) {
            channel_.log_unimp("dma: copy past a block linear surface width");
            return;
        }

        if (!remap && copy_resident(src, dst, x_count, y_count)) {
            return;
        }

        /* A remap that reads no source component does not need the source. */
        bool needs_src = !remap;
        bool writes_all = true;
        for (uint32_t c = 0; c < dst_comps && remap; c++) {
            const uint32_t sel = (remap_cfg >> (4 * c)) & 7;
            needs_src |= sel <= kRemapSrcW;
            writes_all &= sel < src_comps || sel == kRemapConstAComp || sel == kRemapConstBComp;
        }

        /* (The components it leaves: memory's of now, not of the work's submit.) */
        SurfaceWindow sw, dw;
        if ((needs_src && !sw.load(channel_.memory(), src.surface, (src.x + x_count) * src_bpp,
                                   src.y, src.y + y_count)) ||
            !dw.load(channel_.memory(), dst.surface, (dst.x + x_count) * dst_bpp, dst.y,
                     dst.y + y_count, false) ||
            (!writes_all && !channel_.memory().read_live(dw.address(), dw.raw().data(), dw.raw().size()))) {
            channel_.log_unimp("dma: cannot access copy 0x%llx -> 0x%llx",
                               (unsigned long long)src_va, (unsigned long long)dst_va);
            return;
        }

        if (!remap) {
            /* Bytes, in runs that are contiguous on both sides. */
            for (uint32_t y = 0; y < y_count; y++) {
                for (uint32_t x = 0; x < x_count;) {
                    const uint32_t n = std::min({ src.surface.run_bytes(src.x + x),
                                                  dst.surface.run_bytes(dst.x + x), x_count - x });
                    uint8_t *s = sw.at(src.x + x, src.y + src.row(y, y_count));
                    uint8_t *d = dw.at(dst.x + x, dst.y + dst.row(y, y_count));
                    if (!s || !d) {
                        break;
                    }
                    std::memcpy(d, s, n);
                    x += n;
                }
            }
        } else {
            const uint32_t consts[2] = { reg(kRemapConstA), reg(kRemapConstB) };
            /*
             * An element is contiguous if its size is a power of two; another may lie in two of a GOB's sectors: each
             * component's place then, or each byte's of one of 3 bytes.
             */
            const uint32_t part = comp_size == 3 ? 1 : comp_size;
            const bool s_whole = std::has_single_bit(src_bpp), d_whole = std::has_single_bit(dst_bpp);
            for (uint32_t y = 0; y < y_count; y++) {
                for (uint32_t x = 0; x < x_count; x++) {
                    const uint32_t sxb = (src.x + x) * src_bpp, sy = src.y + src.row(y, y_count);
                    const uint32_t dxb = (dst.x + x) * dst_bpp, dy = dst.y + dst.row(y, y_count);
                    const uint8_t *s = needs_src ? sw.at(sxb, sy) : nullptr;
                    uint8_t *d = dw.at(dxb, dy);
                    if ((needs_src && !s) || !d) {
                        break;
                    }
                    for (uint32_t c = 0; c < dst_comps; c++) {
                        const uint32_t sel = (remap_cfg >> (4 * c)) & 7;
                        const bool constant = sel == kRemapConstAComp || sel == kRemapConstBComp;
                        if (sel >= src_comps && !constant) {
                            continue;
                        }
                        for (uint32_t b = 0; b < comp_size; b += part) {
                            const uint32_t s_at = sel * comp_size + b, d_at = c * comp_size + b;
                            const uint8_t *from =
                                constant ? reinterpret_cast<const uint8_t *>(&consts[sel - kRemapConstAComp]) + b
                                : s_whole ? s + s_at
                                          : sw.at(sxb + s_at, sy);
                            uint8_t *to = d_whole ? d + d_at : dw.at(dxb + d_at, dy);
                            if (from && to) {
                                std::memcpy(to, from, part);
                            }
                        }
                    }
                }
            }
        }
        if (!dw.store_rect(channel_.memory(), dst.x * dst_bpp, (dst.x + x_count) * dst_bpp, dst.y,
                           dst.y + y_count)) {
            channel_.log_unimp("dma: cannot write copy 0x%llx -> 0x%llx", (unsigned long long)src_va,
                               (unsigned long long)dst_va);
        }
    }

    /*
     * A copy from or into memory the GPU wrote since (a target drawn there, or a write pending), as a copy on the
     * renderer between targets, of the format the source was drawn in or else of one of the copy's bytes as they are
     * (unsigned integers, as many bytes as the copy's sides and length allow): through memory, it would wait for the
     * GPU to finish writing it. The destination's target takes the others as the GPU leaves them (from the
     * reads of those there, RenderTargetCache::acquire); the source's, memory's. Neither side turned over, not
     * overlapping. False if not so (the copy then goes through memory).
     */
    bool copy_resident(const Side &src, const Side &dst, uint32_t x_count, uint32_t y_count)
    {
        Core &core = channel_.core();
        RenderTargetCache &targets = core.targets();
        GpuMemory &memory = channel_.memory();
        if (!core.has_renderer() || src.flip || dst.flip) {
            return false;
        }
        uint64_t db, de;
        dst.surface.row_span(dst.surface.width * dst.surface.bytes_per_pixel, dst.y, dst.y + y_count, db, de);
        uint64_t sb, se;
        src.surface.row_span(src.surface.width * src.surface.bytes_per_pixel, src.y, src.y + y_count, sb, se);
        const auto newer = [&](uint64_t at, uint64_t len) {
            return len <= kMaxSurfaceSize && memory.observed(at, len) && targets.newer_than_memory(memory, at, len);
        };
        const bool over_newer = newer(dst.surface.address + db, de - db);
        if (!over_newer && !newer(src.surface.address + sb, se - sb)) {
            return false;
        }
        /* The bytes each side's rows reach (a pitch linear one's from its start), and where the copy is in them. */
        const auto width_of = [&](const Side &side) {
            return side.surface.pitch_linear ? side.x + x_count : side.surface.width;
        };
        static constexpr struct {
            uint32_t bytes, format;
        } kRaw[] = { { 16, 0xc2 }, { 8, 0xcd }, { 4, 0xe4 }, { 2, 0xf1 }, { 1, 0xf6 } };
        const auto in_pixels = [&](const Side &side, uint32_t bytes) {
            Surface s = side.surface;
            s.width = width_of(side) / bytes;
            s.bytes_per_pixel = bytes;
            if (s.pitch_linear && s.height == 1) {
                s.pitch = std::max(s.pitch, width_of(side)); /* (of one row, no matter: often 0) */
            }
            return s;
        };
        const auto fits = [&](uint32_t bytes) {
            const auto side_fits = [&](const Side &side, bool written) {
                const Surface s = in_pixels(side, bytes);
                return side.x % bytes == 0 && width_of(side) % bytes == 0 &&
                       (!s.pitch_linear || s.pitch % bytes == 0) && renderer_holds(s, written);
            };
            return x_count % bytes == 0 && side_fits(src, false) && side_fits(dst, true);
        };
        /* The source as it was drawn, if a target holds it: nothing to convert. */
        uint32_t format = 0, bpp = targets.drawn_at(memory, src.surface.address, format);
        const bool drawn = bpp && fits(bpp) && targets.find_target(memory, in_pixels(src, bpp), format);
        /*
         * Into memory the GPU did not write, only that: other formats would drop the source's target (what a depth or
         * multisampled one holds beyond memory's bytes with it).
         */
        if (!over_newer && !drawn) {
            return false;
        }
        if (!drawn) {
            bpp = 0;
            for (const auto &r : kRaw) {
                if (fits(r.bytes) && core.supports_target(r.format)) {
                    bpp = r.bytes;
                    format = r.format;
                    break;
                }
            }
            if (!bpp) {
                return false;
            }
        }
        /* (Of a picture the GPU did not write, a target of the copy's part alone: memory has the rest.) */
        const uint32_t w = x_count / bpp;
        const TexelCopy texels{ src.x / bpp, src.y, dst.x / bpp, dst.y, w, y_count };
        if (!copy_between_targets(core, memory, { .src = in_pixels(src, bpp), .dst = in_pixels(dst, bpp),
                                                  .src_format = format, .dst_format = format,
                                                  .load_src = !drawn, .load_dst = over_newer,
                                                  .into = { texels.dx, texels.dy, texels.dx + w, texels.dy + y_count },
                                                  .copies = { &texels, 1 } })) {
            return false;
        }
        channel_.trace("dma: copy on the renderer, %ux%u of %u bytes", w, y_count, bpp);
        return true;
    }

    /*
     * Of a GOB's 512 bytes, the offset where block linear keeps byte @address's of a pitch GOB (64 bytes by 8 rows):
     * y2 y1 y0 x5 x4 x3 x2 x1 x0 -> x5 y2 y1 x4 y0 x3 x2 x1 x0, as Ryujinx's ConvertGobLinearToBlockLinearAddress.
     */
    static uint64_t gob_block_linear(uint64_t address)
    {
        return (address & ~0x1f0ull) | ((address & 0x40) >> 2) | ((address & 0x10) << 1) | ((address & 0x180) >> 1) |
               ((address & 0x20) << 3);
    }

    void copy_linear(uint64_t src_va, uint64_t dst_va, uint64_t len)
    {
        /*
         * Between pages of a pitch kind and of a block linear one (their first pages' kinds, as Ryujinx), each GOB
         * of the block linear side read or written in its layout: the bytes of its 16-byte pieces (bits 4-8) moved.
         */
        GpuMemory &memory = channel_.memory();
        const bool src_pitch = GpuMemory::pitch_kind(memory.page_kind(src_va));
        const bool dst_pitch = GpuMemory::pitch_kind(memory.page_kind(dst_va));
        if (src_pitch != dst_pitch) {
            const uint64_t step = ((src_va | dst_va | len) & 0xf) == 0 ? 16 : 1;
            uint8_t piece[16];
            for (uint64_t off = 0; off < len; off += step) {
                const uint64_t from = src_pitch ? src_va + off : gob_block_linear(src_va + off);
                const uint64_t to = dst_pitch ? dst_va + off : gob_block_linear(dst_va + off);
                if (!memory.read(from, piece, step) || !memory.write(to, piece, step)) {
                    channel_.log_unimp("dma: cannot access copy 0x%llx -> 0x%llx",
                                       (unsigned long long)src_va, (unsigned long long)dst_va);
                    return;
                }
            }
            return;
        }
        std::vector<uint8_t> buf(std::min<uint64_t>(len, 1u << 20));
        for (uint64_t off = 0; off < len; off += buf.size()) {
            const uint64_t n = std::min<uint64_t>(buf.size(), len - off);
            if (!channel_.memory().read(src_va + off, buf.data(), n) ||
                !channel_.memory().write(dst_va + off, buf.data(), n)) {
                channel_.log_unimp("dma: cannot access copy 0x%llx -> 0x%llx",
                                   (unsigned long long)src_va, (unsigned long long)dst_va);
                return;
            }
        }
    }

    void release_semaphore(uint32_t launch)
    {
        const uint32_t type = (launch >> 3) & 3;
        const uint64_t va = reg64(kSemaphoreA);
        const uint32_t payload = reg(kSemaphorePayload);
        if (type == 1) {
            channel_.release_write(va, &payload, sizeof(payload));
        } else if (type == 2) {
            const uint64_t report[2] = { payload, channel_.timestamp() };
            channel_.release_write(va, report, sizeof(report));
        }
    }
};

} // namespace

std::unique_ptr<Engine> make_dma_engine(Channel &channel)
{
    return std::make_unique<DmaEngine>(channel);
}

} // namespace tegra_gpu
