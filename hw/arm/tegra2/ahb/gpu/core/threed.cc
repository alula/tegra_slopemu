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
#include "core.h"
#include "draw.h"
#include "engine.h"
#include "i2m.h"
#include "surface.h"

namespace tegra_gpu {

namespace {

/* Word offsets. */
enum : uint32_t {
    kSyncptAction = 0xb2,
    kVertexBufferFirst = 0x35d,
    kVertexBufferCount = 0x35e,
    kVertexArrayInstanceFirst = 0x485,
    kVertexArrayInstanceSubsequent = 0x486,
    kInlineIndex4x8 = 0x4c0,
    kGlobalBaseVertex = 0x50d,
    kGlobalBaseInstance = 0x50e,
    kDrawInlineIndex = 0x57a,
    kInlineIndex2x16 = 0x57b,
    kDrawEnd = 0x585,
    kDrawBegin = 0x586,
    kIndexBufferAddress = 0x5f2,
    kIndexBufferFormat = 0x5f6,
    kIndexBufferFirst = 0x5f7,
    kIndexBufferCount = 0x5f8,
    kIndexBuffer32First = 0x5f9,
    kIndexBuffer8Subsequent = 0x5fe,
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
    kPipeline0 = 0x800, /* 6 programs, 0x10 words each */
    kCbSize = 0x8e0,
    kCbAddressHigh = 0x8e1,
    kCbOffset = 0x8e3,
    kCbData0 = 0x8e4, /* 16 words */
    kBindGroup0 = 0x904, /* 5 stages, 8 words each */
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
    explicit ThreedEngine(Channel &channel) : Engine(channel, kClassThreed), i2m_(channel) {}

protected:
    void on_write(uint32_t method, uint32_t value) override
    {
        if (i2m_.write(*this, method, value)) {
            return;
        }
        if (method >= kCbData0 && method < kCbData0 + 16) {
            const_buffer_data(value);
            return;
        }
        if (method >= kBindGroup0 && method < kBindGroup0 + 8 * kNumStages &&
            (method - kBindGroup0) % 8 == 0) {
            bind_const_buffer((method - kBindGroup0) / 8, value);
            return;
        }
        switch (method) {
        case kDrawBegin:
            draw_begin(value);
            break;
        case kDrawEnd:
            draw_end();
            break;
        case kIndexBufferCount:
            draw_indexed_ = true;
            break;
        case kIndexBuffer32First ... kIndexBuffer8Subsequent:
            draw_index_small(value, method >= kIndexBuffer32First + 3);
            break;
        case kVertexArrayInstanceFirst:
        case kVertexArrayInstanceSubsequent:
            draw_array_instanced(value, method == kVertexArrayInstanceSubsequent);
            break;
        case kDrawInlineIndex:
            push_inline_indices(value, 32, 1);
            break;
        case kInlineIndex2x16:
            push_inline_indices(value, 16, 2);
            break;
        case kInlineIndex4x8:
            push_inline_indices(value, 8, 4);
            break;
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

    void on_macro_done() override { draw_deferred(); }

private:
    enum class DrawMode { General, Instance, InlineIndex };

    /*
     * Draw sequencing as in yuzu's video_core/engines/draw_manager.cpp
     * (Copyright 2022 yuzu Emulator Project, GPL-2.0-or-later): instanced
     * draws are begun once per instance and executed as one draw.
     */
    void draw_begin(uint32_t value)
    {
        const uint32_t instance_id = (value >> 26) & 3;
        if (instance_id == 0) {
            draw_deferred();
            instance_count_ = 0;
            draw_mode_ = DrawMode::General;
        } else if (instance_id == 1) {
            instance_count_++;
            draw_mode_ = DrawMode::Instance;
        }
        topology_ = Topology(value & 0xffff);
    }

    void draw_end(uint32_t instance_count = 1, bool force = false)
    {
        DrawCall call;
        call.topology = topology_;
        call.instance_count = instance_count;
        call.base_vertex = reg(kGlobalBaseVertex);
        call.base_instance = reg(kGlobalBaseInstance);

        switch (draw_mode_) {
        case DrawMode::Instance:
            if (!force) {
                return;
            }
            [[fallthrough]];
        case DrawMode::General:
            call.indexed = draw_indexed_;
            if (call.indexed) {
                set_index_buffer(call, reg(kIndexBufferFirst), reg(kIndexBufferCount));
            } else {
                call.first = reg(kVertexBufferFirst);
                call.count = reg(kVertexBufferCount);
            }
            draw_indexed_ = false;
            break;
        case DrawMode::InlineIndex:
            call.indexed = true;
            call.count = inline_indices_.size();
            call.inline_indices = std::move(inline_indices_);
            inline_indices_.clear();
            draw_mode_ = DrawMode::General;
            break;
        }
        draw(call);
    }

    void draw_deferred()
    {
        if (draw_mode_ != DrawMode::Instance || instance_count_ == 0) {
            return;
        }
        draw_end(instance_count_ + 1, true);
        instance_count_ = 0;
    }

    void set_index_buffer(DrawCall &call, uint32_t first, uint32_t count) const
    {
        call.index_address = reg64(kIndexBufferAddress);
        call.index_format = reg(kIndexBufferFormat);
        call.first = first;
        call.count = count;
    }

    void draw_index_small(uint32_t value, bool subsequent)
    {
        if (subsequent) {
            channel_.log_unimp("3d: instanced small index draw");
        }
        DrawCall call;
        call.topology = Topology(value >> 28);
        call.indexed = true;
        call.base_vertex = reg(kGlobalBaseVertex);
        call.base_instance = reg(kGlobalBaseInstance);
        set_index_buffer(call, value & 0xffff, (value >> 16) & 0xfff);
        draw(call);
    }

    void draw_array_instanced(uint32_t value, bool subsequent)
    {
        if (!subsequent) {
            instance_count_ = 1;
        }
        DrawCall call;
        call.topology = Topology((value >> 28) & 7);
        call.first = value & 0xffff;
        call.count = (value >> 16) & 0xfff;
        call.base_instance = instance_count_ - 1;
        draw_mode_ = DrawMode::Instance;
        instance_count_++;
        draw(call);
    }

    void push_inline_indices(uint32_t value, uint32_t bits, uint32_t n)
    {
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t mask = bits == 32 ? UINT32_MAX : (1u << bits) - 1;
            inline_indices_.push_back((value >> (i * bits)) & mask);
        }
        draw_mode_ = DrawMode::InlineIndex;
    }

    void draw(const DrawCall &call)
    {
        uint32_t stages = 0;
        for (uint32_t i = 0; i < 6; i++) {
            if (reg(kPipeline0 + 0x10 * i) & 1) {
                stages |= 1u << ((reg(kPipeline0 + 0x10 * i) >> 4) & 0xf);
            }
        }
        channel_.log_once("3d: draw topology %u%s%s, instances %s, programs 0x%x, rt0 format 0x%x",
                          uint32_t(call.topology),
                          call.indexed ? ", indexed" : "",
                          call.inline_indices.empty() ? "" : " inline",
                          call.instance_count > 1 ? "many" : "1", stages,
                          reg(kRenderTarget0 + uint32_t(kRtFormat)));
        const GraphicsPipeline *pipeline = channel_.core().shaders().get(
            channel_.memory(), regs(), const_buffers_, call.topology);
        if (!pipeline) {
            return;
        }
        channel_.trace("3d: draw topology %u first %u count %u instances %u indexed %d",
                       uint32_t(call.topology), call.first, call.count, call.instance_count,
                       call.indexed);
    }

    /* Write into the constant buffer being updated and advance the offset. */
    void const_buffer_data(uint32_t value)
    {
        const uint32_t offset = reg(kCbOffset);
        if (offset + 4 > reg(kCbSize)) {
            channel_.log_unimp("3d: constant buffer update past its size");
        } else {
            channel_.mem_write(reg64(kCbAddressHigh) + offset, &value, sizeof(value));
        }
        set_reg(kCbOffset, offset + 4);
    }

    void bind_const_buffer(uint32_t stage, uint32_t value)
    {
        const uint32_t slot = (value >> 4) & 0x1f;
        if (slot >= kNumConstBuffers) {
            return;
        }
        ConstBufferBinding &b = const_buffers_[stage][slot];
        if (value & 1) {
            b.address = reg64(kCbAddressHigh);
            b.size = reg(kCbSize);
        } else {
            b = {};
        }
    }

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

        if (operation == 2) {
            report_counter((control >> 23) & 0x1f, short_report);
            return;
        }
        if (operation != 0) {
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

    void report_counter(uint32_t type, bool short_report)
    {
        uint64_t counter = 0;
        if (type == 0) {
            counter = reg(kReportSemaphoreC);
        } else {
            /* TODO: sample and primitive counts need host queries. */
            channel_.log_unimp("3d: report of counter 0x%x", type);
        }
        const uint64_t va = reg64(kReportSemaphoreA);
        if (short_report) {
            const uint32_t value = uint32_t(counter);
            channel_.mem_write(va, &value, sizeof(value));
        } else {
            const uint64_t report[2] = { counter, channel_.timestamp() };
            channel_.mem_write(va, report, sizeof(report));
        }
    }

    InlineToMemory i2m_;
    DrawMode draw_mode_ = DrawMode::General;
    Topology topology_ = Topology::Points;
    bool draw_indexed_ = false;
    uint32_t instance_count_ = 0;
    std::vector<uint32_t> inline_indices_;
    ConstBufferBindings const_buffers_;
};

} // namespace

std::unique_ptr<Engine> make_threed_engine(Channel &channel)
{
    return std::make_unique<ThreedEngine>(channel);
}

} // namespace tegra_gpu
