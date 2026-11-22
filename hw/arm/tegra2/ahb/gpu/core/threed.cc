/*
 * Tegra X1 GM20B GPU core: Maxwell 3D engine (MAXWELL_B).
 *
 * Register layout as in yuzu's video_core/engines/maxwell_3d.h
 * (Copyright 2018 yuzu Emulator Project, GPL-2.0-or-later).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include <algorithm>
#include <cstring>

#include "channel.h"
#include "engine.h"
#include "surface.h"

namespace tegra_gpu {

namespace {

/* Word offsets. */
enum : uint32_t {
    kSyncptAction = 0xb2,
    kRenderTarget0 = 0x200, /* 8 targets, 0x10 words each */
    kClearRect = 0x35b,
    kClearColor = 0x360,
    kClearDepth = 0x364,
    kClearStencil = 0x368,
    kScissor0 = 0x380,
    kZeta = 0x3f8,
    kClearControl = 0x43e,
    kRtControl = 0x487,
    kZetaSize = 0x48a,
    kZetaEnable = 0x54e,
    kClearSurface = 0x674,
    kReportSemaphoreA = 0x6c0, /* address high */
    kReportSemaphoreC = 0x6c2, /* payload */
    kReportSemaphoreD = 0x6c3, /* operation, triggers */
    kFalcon4 = 0x8c4,
    kShadowScratch0 = 0xd00,
};

enum : uint32_t {
    kRtAddressHigh = 0,
    kRtWidth = 2,
    kRtHeight = 3,
    kRtFormat = 4,
    kRtTileMode = 5,
};

class ThreedEngine : public Engine {
public:
    explicit ThreedEngine(Channel &channel) : Engine(channel, kClassThreed) {}

protected:
    void on_write(uint32_t method, uint32_t value) override
    {
        switch (method) {
        case kSyncptAction:
            if (value & (1u << 20)) {
                channel_.syncpt_incr(value & 0xfff);
            }
            break;
        case kClearSurface:
            clear(value);
            break;
        case kReportSemaphoreD:
            report_semaphore(value);
            break;
        case kFalcon4:
            /*
             * Firmware call 4 changes registers that don't matter here.
             * Macros wait for it by polling shadow scratch 0, as in yuzu.
             */
            set_reg(kShadowScratch0, 1);
            break;
        default:
            break;
        }
    }

private:
    float reg_float(uint32_t method) const
    {
        float f;
        const uint32_t raw = reg(method);
        std::memcpy(&f, &raw, sizeof(f));
        return f;
    }

    /* The area a clear covers, before clipping to the surface. */
    Rect clear_area() const
    {
        Rect r = { 0, 0, UINT32_MAX, UINT32_MAX };
        const uint32_t control = reg(kClearControl);
        auto clip = [&](uint32_t xr, uint32_t yr) {
            r.x0 = std::max(r.x0, xr & 0xffff);
            r.x1 = std::min(r.x1, xr >> 16);
            r.y0 = std::max(r.y0, yr & 0xffff);
            r.y1 = std::min(r.y1, yr >> 16);
        };
        if ((control & (1u << 8)) && (reg(kScissor0) & 1)) {
            clip(reg(kScissor0 + 1), reg(kScissor0 + 2));
        }
        if (control & (1u << 4)) {
            clip(reg(kClearRect), reg(kClearRect + 1));
        }
        return r;
    }

    void clear(uint32_t control)
    {
        const bool depth = control & (1u << 0);
        const bool stencil = control & (1u << 1);
        const uint32_t color_mask = (control >> 2) & 0xf;
        const uint32_t rt_index = (control >> 6) & 0xf;
        const uint32_t layer = (control >> 10) & 0xffff;

        if (layer != 0) {
            channel_.log_unimp("3d: clear of layer %u", layer);
        }
        const Rect area = clear_area();
        if (color_mask) {
            clear_color(rt_index, color_mask, area);
        }
        if (depth || stencil) {
            clear_depth(depth, stencil, area);
        }
    }

    void clear_color(uint32_t rt_index, uint32_t color_mask, const Rect &area)
    {
        const uint32_t rt_control = reg(kRtControl);
        if (rt_index >= 8) {
            return;
        }
        const uint32_t rt = (rt_control >> (4 + 3 * rt_index)) & 0x7;
        const uint32_t base = kRenderTarget0 + rt * 0x10;
        const uint32_t format = reg(base + kRtFormat);
        if (format == 0) {
            return;
        }

        float color[4];
        uint32_t raw[4];
        for (int i = 0; i < 4; i++) {
            color[i] = reg_float(kClearColor + i);
            raw[i] = reg(kClearColor + i);
        }
        auto packed = pack_color(format, color, raw);
        if (!packed) {
            channel_.log_unimp("3d: clear of render target format 0x%x", format);
            return;
        }

        uint8_t byte_mask[16] = {};
        for (uint32_t c = 0; c < 4; c++) {
            if (color_mask & (1u << c)) {
                for (uint32_t b = 0; b < packed->bytes_per_pixel; b++) {
                    byte_mask[b] |= packed->channel_mask[c][b];
                }
            }
        }

        const Surface surface = make_surface(reg64(base + kRtAddressHigh), reg(base + kRtWidth),
                                             reg(base + kRtHeight), reg(base + kRtTileMode),
                                             packed->bytes_per_pixel);
        channel_.trace("3d: clear rt%u at 0x%llx %ux%u format 0x%x tile 0x%x rect %u,%u-%u,%u",
                       rt, (unsigned long long)surface.address, surface.width, surface.height,
                       format, reg(base + kRtTileMode), area.x0, area.y0, area.x1, area.y1);
        if (!fill_surface(channel_.memory(), surface, area, packed->pixel.data(), byte_mask)) {
            channel_.log_unimp("3d: clear of render target at 0x%llx failed",
                               (unsigned long long)surface.address);
        }
    }

    void clear_depth(bool depth, bool stencil, const Rect &area)
    {
        if (!reg(kZetaEnable)) {
            return;
        }
        const uint32_t format = reg(kZeta + 2);
        auto packed = pack_depth(format, reg_float(kClearDepth), uint8_t(reg(kClearStencil)));
        if (!packed) {
            channel_.log_unimp("3d: clear of zeta format 0x%x", format);
            return;
        }
        uint8_t byte_mask[8];
        for (uint32_t b = 0; b < 8; b++) {
            byte_mask[b] = (depth ? packed->depth_mask[b] : 0) |
                           (stencil ? packed->stencil_mask[b] : 0);
        }
        const Surface surface = make_surface(reg64(kZeta), reg(kZetaSize), reg(kZetaSize + 1),
                                             reg(kZeta + 3), packed->bytes_per_pixel);
        if (!fill_surface(channel_.memory(), surface, area, packed->pixel.data(), byte_mask)) {
            channel_.log_unimp("3d: clear of zeta buffer at 0x%llx failed",
                               (unsigned long long)surface.address);
        }
    }

    static Surface make_surface(uint64_t address, uint32_t width, uint32_t height,
                                uint32_t tile_mode, uint32_t bpp)
    {
        Surface s;
        s.address = address;
        s.bytes_per_pixel = bpp;
        s.height = height;
        s.pitch_linear = tile_mode & (1u << 12);
        if (s.pitch_linear) {
            /* For pitch linear targets the width register holds the pitch. */
            s.pitch = width;
            s.width = width / bpp;
        } else {
            s.width = width;
            s.block_height_log2 = (tile_mode >> 4) & 0xf;
        }
        return s;
    }

    void report_semaphore(uint32_t control)
    {
        const uint32_t operation = control & 0x3;
        const bool reduction = control & (1u << 3);
        const bool short_report = control & (1u << 28);
        const uint64_t va = reg64(kReportSemaphoreA);

        if (operation != 0) {
            /* TODO: report counters (operation 2) and acquire (operation 1). */
            channel_.log_unimp("3d: report semaphore operation %u", operation);
            return;
        }
        if (reduction) {
            channel_.log_unimp("3d: report semaphore reduction");
            return;
        }
        uint32_t payload = reg(kReportSemaphoreC);
        if (short_report) {
            channel_.mem_write(va, &payload, sizeof(payload));
        } else {
            /* Payload, then a 64-bit timestamp at +8. */
            uint64_t report[2] = { payload, channel_.timestamp() };
            channel_.mem_write(va, report, sizeof(report));
        }
    }
};

} // namespace

std::unique_ptr<Engine> make_threed_engine(Channel &channel)
{
    return std::make_unique<ThreedEngine>(channel);
}

} // namespace tegra_gpu
