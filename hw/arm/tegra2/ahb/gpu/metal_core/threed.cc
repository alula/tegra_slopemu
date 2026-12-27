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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

#include "channel.h"
#include "core.h"
#include "draw.h"
#include "engine.h"
#include "i2m.h"
#include "renderer.h"
#include "resources.h"
#include "settings.h"
#include "surface.h"
#include "texture.h"

namespace tegra_gpu {

namespace {

/* Word offsets. */
enum : uint32_t {
    kSyncptAction = 0xb2,
    kDepthTestEnableReg = 0x12cc / 4, /* whether a draw may write the depth buffer: */
    kDepthWriteEnableReg = 0x12e8 / 4,
    kStencilEnableReg = 0x1380 / 4,
    kVertexBufferFirst = 0x35d,
    kApiVisibleCallLimit = 0x359,
    kVertexBufferCount = 0x35e,
    kVertexArrayInstanceFirst = 0x485,
    kVertexArrayInstanceSubsequent = 0x486,
    kInlineIndex4x8 = 0x4c0,
    kGlobalBaseVertex = 0x50d,
    kGlobalBaseInstance = 0x50e,
    kDrawInlineIndex = 0x57a,
    kPrimitiveRestartWithArrays = 0x37a, /* SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY */
    kInlineIndex2x16 = 0x57b,
    kDrawEnd = 0x585,
    kDrawBegin = 0x586,
    kAntiAlias = 0x15d0 / 4, /* SET_ANTI_ALIAS: the MSAA mode of the targets */
    kPrimitiveTopologyControl = 0x1948 / 4,
    kPrimitiveTopology = 0x1970 / 4,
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
    kSamplerBinding = 0x48d,
    kTexSamplerAddress = 0x557,
    kTexSamplerLimit = 0x559,
    kTexHeaderAddress = 0x55d,
    kTexHeaderLimit = 0x55f,
    kVertexStreamInstanced0 = 0x620,
    kVertexStream0 = 0x700, /* 4 words each */
    kVertexStreamLimit0 = 0x7c0, /* 2 words each */
    kVertexAttribFormat0 = 0x458,
    kPrimitiveRestartEnable = 0x591,
    kPrimitiveRestartIndex = 0x592,
    kZetaFormat = 0x3fa,
    kZetaSize = 0x48a,
    kZetaArrayPitch = 0x3fc, /* in words */
    kRtLayer = 0x573,        /* SET_RT_LAYER: bits 15:0 the layer drawn, unless bit 16: the program's (Layer) */
    kDrawTextureDstX = 0x420, /* DRAW_TEXTURE: 20.12 fixed point dst x, y, width, height; 32.32 du/dx, dv/dy;
                                 sampler, header; src x, y (the draw) */
    kDrawTextureSrcY = 0x42b,
    /*
     * LOAD_BLEND_UCODE_START / _INSTRUCTION: the advanced blend microcode, into a RAM of 128 words kept at
     * kBlendUcodeRam, registers the class leaves unused (so the shader cache keys and saves it as registers).
     */
    kTextureBarrier = 0xde0 / 4,      /* TEXTURE_BARRIER (Core::texture_barrier) */
    kTextureBarrierTiled = 0xf7c / 4, /* TEXTURE_BARRIER_TILED */
    kInvalidateTextureDataNoWfi = 0x1288 / 4, /* INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, and the one that waits: */
    kInvalidateTextureData = 0x1338 / 4,      /* what is sampled after is read from memory again: barriers too */
    kLoadBlendUcodeStart = 0xdf0 / 4,
    kLoadBlendUcodeInstruction = 0xdf4 / 4,
    kBlendUcodeRam = 0x100,
    kViewportTransform0 = 0x280,
    kViewportScaleOffset = 0x64b,
    kSurfaceClip = 0x3fd,
    kZcullStats = 0x547, /* SET_ZCULL_STATS: bit 0 */
    kYControl = 0x4eb,        /* bit 0: Y negated (the origin at the bottom) */
    kCounterReset = 0x54c,
    kRenderEnableA = 0x554, /* address, upper 8 bits; then the lower 32; then the condition */
    kRenderEnableC = 0x556,
    kRenderEnableOverride = 0x651,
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
    kPatchVertices = 0x373, /* SET_PATCH: control points a patch */
    /* What a draw may leave out (covers): */
    kDepthTestFunc = 0x4c3,
    kBlendEnable0 = 0x4d8,
    kLogicOpEnable = 0x19c4 / 4,
    kBlendUcodeEnable = 0xdd0 / 4,
    kColorMaskCommon = 0x3e4,
    kColorMask0 = 0x680,
    kAlphaTestEnable = 0x4bb,
    kAntiAliasAlphaControl = 0x153c / 4,
    kBlendPerTargetEnabled = 0x4b9,
    kFrontFace = 0x647,
    kCullFace = 0x648,
    kDepthBoundsEnable = 0x66f,
    kRasterizeEnable = 0xdf,
    kWindowClipEnable = 0x653,
    kPolygonStippleEnable = 0x168c / 4,
    kCullEnable = 0x646,
    kProvokingVertexLast = 0x5a1,
    kPolygonModeFront = 0xdac / 4,
    kViewVolumeClipControl = 0x193c / 4,
    kWindowOffsetX = 0x37e,
    kViewportPixelCenter = 0x649,
    kViewportExtents0 = 0x300,
    /*
     * Transform feedback (stream out): 4 buffers, 8 words each (enable, address upper 8 bits, lower 32, size
     * in bytes, the write pointer they start from); 4 controls, 4 words each (stream, words per vertex, stride in
     * bytes); 4 layouts, 32 words each (each byte the attribute word a vertex word is); the enable.
     */
    kStreamOutBuffer0 = 0x380 / 4,
    kStreamOutControl0 = 0x700 / 4,
    kStreamOutputEnable = 0x744 / 4,
    kStreamOutLayout0 = 0x2800 / 4,
};

enum : uint32_t {
    kRtAddressHigh = 0,
    kRtWidth = 2,
    kRtHeight = 3,
    kRtFormat = 4,
    kRtTileMode = 5,
    kRtDepth = 6,      /* THIRD_DIMENSION: layers, or a 3D surface's depth */
    kRtArrayPitch = 7, /* bytes from one layer to the next, / 4 */
    kRtBaseLayer = 8,
};

class ThreedEngine : public Engine {
    using BufferBound = BufferRegions::Bound;
    using IndexMost = BufferRegions::IndexMost;
    using IndexBoundMost = BufferRegions::IndexBoundMost;

public:
    /*
     * Bindings are gathered each draw: with the per-texture memos that measured cheaper than keeping each stage's from
     * draw to draw (to record a stage again, whenever one binding changed, cost ~10k instructions).
     */
    explicit ThreedEngine(Channel &channel)
        : Engine(channel, kClassThreed), i2m_(channel), resources_(channel, "3d"),
          buffer_regions_(channel.buffer_regions())
    {
        set_defaults();
        for (const auto &[first, last] : kBindRegs) {
            add_user_regs(kUserTargets, first, last);
        }
        add_user_regs(kUserStreams, kVertexAttribFormat0, kVertexAttribFormat0 + 31);
        add_user_regs(kUserStreams, kVertexStream0, kVertexStream0 + 4 * kNumVertexStreams - 1);
        add_user_regs(kUserStreams, kVertexStreamLimit0, kVertexStreamLimit0 + 2 * kNumVertexStreams - 1);
        add_user_regs(kUserStreams, kVertexStreamInstanced0, kVertexStreamInstanced0 + kNumVertexStreams - 1);
        for (uint32_t r : pipeline_registers()) {
            add_user_regs(kUserShader, r, r);
        }
        std::vector<std::pair<uint32_t, uint32_t>> host;
        channel.core().host_registers(host);
        for (const auto &[first, last] : host) {
            add_user_regs(kUserHost, first, last);
        }
        make_groups();
        for (uint32_t m = 0; m < kFirstMacroMethod; m++) {
            if (!hooked(m)) {
                quiet_[m >> 6] |= 1ull << (m & 63);
            }
        }
        quiet_on_ = true;
    }

protected:
    /*
     * A draw held back to see whether instances follow executes before
     * anything that could change what it draws.
     */
    void before_write(uint32_t method, uint32_t value) override
    {
        if (!draw_pending_) {
            return;
        }
        const bool subsequent_begin = method == kDrawBegin && ((value >> 26) & 3) == 1;
        const bool keeps_state = reg(method) == value && !is_action(method);
        /* An instance more of a draw of inline indices: they come again. */
        const bool indices_again = instance_count_ && !pending_.inline_indices.empty() &&
                                   (method == kDrawInlineIndex || method == kInlineIndex2x16 ||
                                    method == kInlineIndex4x8);
        if (!subsequent_begin && method != kDrawEnd && !keeps_state && !indices_again) {
            draw_deferred();
        }
    }

    /*
     * Whether on_write does something for @method: each one it looks at (i2m's are among the first 16). The
     * others are quiet (Engine::quiet_) while no draw is held back (before_write does nothing then), and with one
     * held if written with the value they have.
     */
    static bool hooked(uint32_t method)
    {
        return is_action(method) || method == kDrawBegin || method == kDrawEnd || method == kIndexBufferCount ||
               method == kApiVisibleCallLimit ||
               (method >= kBindGroup0 && method < kBindGroup0 + 8 * kNumStages && (method - kBindGroup0) % 8 == 0);
    }

    /* Each method looked at here is one hooked() answers true for, or not quiet for a while (unknown_args). */
    void on_write(uint32_t method, uint32_t value) override
    {
        if (channel_.ended()) {
            return; /* (by the draw held back until this one) */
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
        act(method, value);
    }
    /* on_write's others, each rare next to those: apart from it, which then saves few registers. */
    [[gnu::noinline]] void act(uint32_t method, uint32_t value)
    {
        if (i2m_.write(*this, method, value)) {
            return;
        }
        switch (method) {
        case kDrawBegin:
            draw_begin(value);
            break;
        case kLoadBlendUcodeInstruction: {
            const uint32_t at = reg(kLoadBlendUcodeStart);
            set_reg(kBlendUcodeRam + (at & 127), value);
            set_reg(kLoadBlendUcodeStart, at + 1);
            break;
        }
        case kDrawEnd:
            draw_end();
            break;
        case kIndexBufferCount:
            draw_indexed_ = true;
            break;
        case kVertexBufferFirst: /* (while unknown, as the next) */
            first_from_ = 0;
            unknown_args();
            break;
        case kVertexBufferCount:
            counts_from_.clear();
            unknown_args();
            break;
        case kApiVisibleCallLimit:
            if (value == 7) { /* (no limit it names; measured) */
                channel_.refuse(kClassThreed, method, value);
            }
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
        case kTextureBarrier:
        case kTextureBarrierTiled:
        case kInvalidateTextureData:
        case kInvalidateTextureDataNoWfi:
            channel_.core().texture_barrier();
            break;
        case kDrawTextureSrcY:
            draw_texture();
            break;
        case kReportSemaphoreD:
            report_semaphore(value);
            break;
        case kCounterReset:
            if (value == 1) { /* samples passed */
                channel_.core().reset_samples();
            } else if (const int c = counter_of_clear(value); c >= 0) { /* the renderer's */
                channel_.core().reset_counter(Counter(c));
            } else if (value == 0x10) { /* STREAMING_PRIMITIVES_SUCCEEDED, of every stream */
                stream_out_primitives_ = {};
            } else if (value == 0x11) { /* STREAMING_PRIMITIVES_NEEDED */
                stream_out_needed_ = {};
            } else if (value == 0x03) { /* TOTAL_STREAMING_PRIMITIVES_NEEDED_MINUS_SUCCEEDED */
                stream_out_total_lost_ = 0;
            } else if (const int s = statistic_of_clear(value); s >= 0) {
                statistics_[s] = 0;
                statistics_used_ = true;
                for (auto &p : predicated_statistics_) {
                    p.second[s] = 0; /* (counted before the clear) */
                }
            }
            break;
        case kFalcon4:
            /*
             * Firmware call 4 writes PGRAPH register @value (deko3d's WriteHardwareReg: the value and mask in
             * shadow scratch 1, 2); only conservative rasterization's dilation (0x418800 bits 24:23) matters here.
             * Macros wait for it by polling shadow scratch 0, as in yuzu.
             */
            if (value == 0x418800) {
                pgraph_418800_ = (pgraph_418800_ & ~reg(kShadowScratch0 + 2)) |
                                 (reg(kShadowScratch0 + 1) & reg(kShadowScratch0 + 2));
            }
            set_reg(kShadowScratch0, 1);
            break;
        default:
            break;
        }
    }

    /* Constant buffer data, as const_buffer_data takes each word: as much as is in the buffer and one page. */
    size_t write_data(uint32_t method, const uint32_t *values, size_t count) override
    {
        const uint32_t offset = reg(kCbOffset), size = reg(kCbSize);
        if (method < kCbData0 || method >= kCbData0 + 16 || draw_pending_ || offset >= size) {
            return 0;
        }
        const uint64_t address = reg64(kCbAddressHigh) + offset;
        const size_t n = std::min<uint64_t>({ count, (size - offset) / 4, (0x1000 - (address & 0xfff)) / 4 });
        if (n < 2) {
            return 0;
        }
        channel_.mem_write(address, values, n * sizeof(uint32_t));
        uint64_t dirty = 0;
        for (size_t i = 0; i < n; i++) {
            dirty |= track(method, values[i]);
        }
        mark_dirty(dirty);
        set_reg(kCbOffset, offset + uint32_t(n) * 4);
        return n;
    }

    void flush_pending() override { draw_deferred(); }

private:
    enum class DrawMode { General, InlineIndex };

    void set_defaults()
    {
        /*
         * The hardware's, as its golden context has them (the GM200 SW_METHOD_INIT of linux-firmware, whose
         * 3D class values this GPU shares): those of the registers read here. Except the point size (0 there; the
         * host has no size 0 point), the render enable condition (never there, always as Ryujinx's: nothing
         * would be drawn before a game sets it), and the vertex attributes' format (inactive A8B8G8R8 unsigned
         * integers there; float here, as yuzu's, so programs read those not set up as floats).
         */
        constexpr uint32_t kOne = 0x3f800000; /* 1.0f */
        constexpr uint32_t kBlendAdd = 1, kBlendOne = 2, kBlendZero = 1; /* D3D numbering */
        constexpr uint32_t kD3dNever = 1, kD3dKeep = 1;
        for (uint32_t i = 0; i < 16; i++) {
            set_default(0x280 + 8 * i + 6, 0x6420);      /* viewport swizzle: +X +Y +Z +W */
            set_default(0x300 + 4 * i + 3, kOne);        /* depth range far */
            set_default(0x380 + 4 * i + 1, 0xffff0000); /* scissor: 0 to 0xffff, disabled */
            set_default(0x380 + 4 * i + 2, 0xffff0000);
        }
        const uint32_t blend[6] = { kBlendAdd, kBlendOne, kBlendZero, kBlendAdd, kBlendOne,
                                    kBlendZero };
        set_default(0x4cf, 1); /* blend: alpha separately */
        for (uint32_t k = 0; k < 5; k++) {
            set_default(0x4d0 + k, blend[k]);
        }
        set_default(0x4d6, kBlendZero); /* alpha dest */
        for (uint32_t i = 0; i < 8; i++) {
            set_default(0x780 + 8 * i, 1); /* blend per target: alpha separately */
            for (uint32_t k = 0; k < 6; k++) {
                set_default(0x780 + 8 * i + 1 + k, blend[k]);
            }
        }
        set_default(0x680, 0x1111); /* color mask: target 0's RGBA, the others none */
        for (uint32_t i = 0; i < 32; i++) {
            set_default(0x458 + i, 1u << 6); /* vertex attributes inactive */
        }
        /* The programs: vertex B and fragment enabled, each of its own kind. */
        for (uint32_t i = 0; i < 6; i++) {
            set_default(0x800 + 0x10 * i, (i << 4) | (i == 1 || i == 5 ? 1 : 0));
            set_default(0x800 + 0x10 * i + 3, 1); /* registers */
            set_default(0x800 + 0x10 * i + 4, i ? i - 1 : 0); /* binding group */
        }
        for (uint32_t k = 0; k < 6; k++) {
            set_default(0xc9 + k, kOne); /* tessellation levels */
        }
        set_default(kPatchVertices, 0x10); /* patch: 16 vertices */
        set_default(0xdf, 1);            /* rasterize enable */
        set_default(0x35b, 0xffff0000); /* clear rect: 0 to 0xffff */
        set_default(0x35c, 0xffff0000);
        set_default(0x36b, 0x1b02);      /* polygon mode front: fill */
        set_default(0x36c, 0x1b02);      /* back */
        set_default(0x3e9, 1);           /* sample mask: raster output */
        set_default(0x3ea, 0xffff);      /* color target sample mask */
        for (uint32_t k = 0; k < 4; k++) {
            set_default(0x3ef + k, 0xffff); /* sample masks: all samples */
        }
        set_default(0x3fa, 0x14);        /* depth target format, block size */
        set_default(0x3fb, 0x40);
        set_default(0x3eb, 1);           /* color target MRT enable */
        set_default(0x43e, 0x1010);      /* clear control: the clear rect */
        set_default(kRtControl, 0xfac6881); /* one target, in order */
        set_default(0x48a, 0x400);       /* depth target size: 1024 x 768, one layer, not layered */
        set_default(0x48b, 0x300);
        set_default(0x48c, 0x10001);
        set_default(0x4c3, kD3dNever);   /* depth func */
        set_default(0x4c5, kD3dNever);   /* alpha func */
        for (uint32_t k = 0; k < 3; k++) {
            set_default(0x4e1 + k, kD3dKeep); /* stencil front ops */
            set_default(0x566 + k, kD3dKeep); /* back */
        }
        set_default(0x4e4, kD3dNever);   /* stencil front func */
        set_default(0x569, kD3dNever);   /* stencil back func */
        set_default(0x4ec, kOne);        /* line width */
        set_default(0x4ed, kOne);        /* aliased line width */
        set_default(0x546, kOne);        /* point size */
        set_default(0x54e, 1);           /* depth target select */
        set_default(kRenderEnableC, 1);  /* render enable: always */
        set_default(0x559, 0xfff);       /* sampler pool limit */
        set_default(0x55f, 0xfffff);     /* texture header pool limit */
        set_default(0x5ad, 3);           /* alpha to coverage override */
        set_default(0x5f4, 0xff);        /* index buffer limit */
        set_default(0x5f5, 0xffffffff);
        set_default(0x5f6, 2);           /* index buffer format: 32-bit */
        set_default(0x644, 0x290);       /* point size attribute */
        set_default(0x647, 0x900);       /* front face: clockwise */
        set_default(0x648, 0x405);       /* cull face: back */
        set_default(0x64b, 1);           /* viewport scale and offset */
        set_default(0x64f, 0x2c1c);      /* view volume clip control */
        set_default(0x65c, 1);           /* primitive topology */
        set_default(0x672, 0x1500);      /* logic op func: clear (disabled) */
    }

    /* Methods that act when written, whatever the value. */
    static bool is_action(uint32_t method)
    {
        return (method >= kCbData0 && method < kCbData0 + 16) ||
               (method >= kFirstEngineMethod && method < kFirstEngineMethod + 0x10) ||
               (method >= kIndexBuffer32First && method <= kIndexBuffer8Subsequent) ||
               method == kVertexArrayInstanceFirst || method == kVertexArrayInstanceSubsequent ||
               method == kDrawInlineIndex || method == kInlineIndex2x16 ||
               method == kInlineIndex4x8 || method == kSyncptAction ||
               method == kClearSurface || method == kReportSemaphoreD || method == kFalcon4 ||
               method == kCounterReset || method == kDrawTextureSrcY || method == kLoadBlendUcodeInstruction ||
               method == kTextureBarrier || method == kTextureBarrierTiled || method == kInvalidateTextureData ||
               method == kInvalidateTextureDataNoWfi;
    }

    /*
     * An instanced draw is begun and ended once per instance: first with
     * instance ID 0, then "subsequent" ones. The first draw is held back
     * until it is clear how many instances follow, and executes once with
     * all of them, as Ryujinx's DrawManager does.
     */
    void draw_begin(uint32_t value)
    {
        /* As Ryujinx's: bit 26 counts an instance, else bit 27 clear starts the instances over. */
        if (value & (1u << 26)) {
            if (draw_pending_) {
                instance_count_++;
            }
        } else if (!(value & (1u << 27))) {
            draw_deferred();
            instance_count_ = 0;
        }
        topology_ = topology(value & 0xffff);
    }

    /*
     * The topology a begin method names, unless SET_PRIMITIVE_TOPOLOGY_CONTROL overrides it with
     * SET_PRIMITIVE_TOPOLOGY (its own numbering, D3D's and legacy ones).
     */
    Topology topology(uint32_t begin) const
    {
        if (!(reg(kPrimitiveTopologyControl) & 1)) {
            return Topology(begin);
        }
        const uint32_t t = reg(kPrimitiveTopology) & 0xffff;
        switch (t) {
        case 0x1: case 0x1001: return Topology::Points;
        case 0x2: case 0x1002: case 0x100f: case 0x1018: case 0x101b: return Topology::Lines;
        case 0x3: case 0x1010: case 0x1011: return Topology::LineStrip;
        case 0x4: case 0x1003: case 0x1012: case 0x101a: return Topology::Triangles;
        case 0x5: case 0x1013: case 0x1014: return Topology::TriangleStrip;
        case 0x1015: case 0x1016: case 0x1017: return Topology::TriangleFan;
        case 0xa: case 0xb: case 0xc: case 0xd: case 0xe: return Topology(t);
        default:
            channel_.log_unimp("3d: primitive topology override 0x%x", t);
            return Topology(begin);
        }
    }

    void draw_end()
    {
        if (draw_pending_) {
            /*
             * A subsequent instance: same draw, counted at its begin. Its index count write ends with it, as
             * Ryujinx's DrawEnd has it, else the next draw would be indexed even if not.
             */
            draw_indexed_ = false;
            return;
        }
        pending_ = make_call(1);
        pending_enabled_ = render_enabled(&pending_predicate_);
        pending_.indexed = draw_indexed_ || draw_mode_ == DrawMode::InlineIndex;
        if (draw_mode_ == DrawMode::InlineIndex) {
            pending_.count = inline_indices_.size();
            pending_.inline_indices = std::move(inline_indices_);
            inline_indices_.clear();
            draw_mode_ = DrawMode::General;
        } else if (pending_.indexed) {
            set_index_buffer(pending_, reg(kIndexBufferFirst), reg(kIndexBufferCount));
        } else {
            learn(kVertexBufferFirst);
            pending_.first = reg(kVertexBufferFirst);
            pending_.count = reg(kVertexBufferCount);
        }
        if (instances_.ticket) {
            /* (take_instances) With none, the macro writes no count. */
            pending_.args_ticket = std::exchange(instances_.ticket, 0);
            pending_.args_offset = instances_.offset;
            pending_.args_index = instances_.index;
            pending_.args_instances = true;
            /* (Of indices no draw goes by the count left: each writes its own.) */
            if (!pending_.indexed) {
                set_reg(kVertexBufferCount, instances_.count_before);
                counts_from_ = std::move(instances_.counts_from);
                unknown_count(instances_.args);
            }
        }
        draw_indexed_ = false;
        draw_pending_ = true;
        quiet_on_ = false;
    }

    Indirect draw_indirect(uint32_t begin, uint64_t va, uint32_t *args, uint32_t words) override
    {
        if ((begin >> 26 & 3) || draw_indexed_ || draw_mode_ != DrawMode::General) {
            return Indirect::kWaits;
        }
        draw_deferred();
        if ((reg(kStreamOutputEnable) & 1) || statistics_used_ || (reg(kRenderEnableOverride) & 3) == 2 ||
            ((reg(kRenderEnableOverride) & 3) != 1 && (reg(kRenderEnableC) & 7) != 1)) {
            return Indirect::kWaits;
        }
        const bool key_changed = take_dirty(kUserShader) != 0;
        const GraphicsPipeline *pipeline = channel_.core().shaders().get(
            channel_.memory(), regs(), const_buffers_, topology(begin & 0xffff), &key_changed);
        if (!pipeline || !pipeline->present[0]) {
            return Indirect::kWaits;
        }
        if (take_instances(*pipeline, va, args, words)) {
            return Indirect::kInstances;
        }
        return words == 4 && draw_arrays_indirect(*pipeline, begin, va) ? Indirect::kDrawn : Indirect::kWaits;
    }

    /* Indirect::kInstances, if it can be. */
    bool take_instances(const GraphicsPipeline &pipeline, uint64_t va, uint32_t *args, uint32_t words)
    {
        /* An attribute fetched per instance may go past its stream's limit, or not. */
        if (take_dirty(kUserStreams)) {
            decode_stream_regs();
        }
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t format = reg(kVertexAttribFormat0 + i);
            if (!(format & (1u << 6)) && (format & 0x1f) < kNumVertexStreams &&
                stream_regs_.streams[format & 0x1f].instanced && pipeline.info[0].loads.Generic(i)) {
                return false;
            }
        }
        GpuMemory &memory = channel_.memory();
        RenderTargetCache &targets = channel_.core().targets();
        if (!targets.read_unchanged(memory, va, args, 4) ||
            !targets.read_unchanged(memory, va + 8, args + 2, words * 4 - 8) ||
            !targets.read_over(memory, va + 4, 4, instances_.ticket, instances_.index, instances_.offset)) {
            return false;
        }
        if (!channel_.core().claim_read(instances_.ticket, instances_.index, instances_.offset, 4, false)) {
            instances_.ticket = 0;
            return false;
        }
        instances_.args = va;
        instances_.count_before = reg(kVertexBufferCount);
        if (words == 4) { /* (one of indices leaves the count alone) */
            instances_.counts_from = std::exchange(counts_from_, {});
        }
        args[1] = 1;
        return true;
    }

    /* Indirect::kDrawn, if it can be: of no more vertices than there are (most_vertices). */
    bool draw_arrays_indirect(const GraphicsPipeline &pipeline, uint32_t begin, uint64_t va)
    {
        DrawCall call = make_call(1);
        call.topology = topology(begin & 0xffff);
        call.base_instance = 0;
        if (((reg(kPrimitiveRestartWithArrays) & 1) && (reg(kPrimitiveRestartEnable) & 1)) ||
            (call.topology != Topology::Quads && call.topology != Topology::Triangles &&
             call.topology != Topology::TriangleStrip)) {
            return false;
        }
        call.count = most_vertices(pipeline);
        if (!call.count) {
            return false;
        }
        /* The driver's word of the base instance (in the constant buffer selected), not written: read by none? */
        const uint64_t word = reg64(kCbAddressHigh) + 0x644;
        for (uint32_t s : { 0u, 4u }) {
            const Shader::Info &info = pipeline.info[s];
            for (const auto &desc : info.constant_buffer_descriptors) {
                for (uint32_t k = 0; pipeline.present[s] && k < desc.count; k++) {
                    const ConstBufferBinding &cb = const_buffers_[s][desc.index + k];
                    const uint64_t used = std::min(info.constant_buffer_used_sizes[desc.index + k], cb.size);
                    if (cb.address < word + 4 && word < cb.address + used) {
                        return false;
                    }
                }
            }
        }
        RenderTargetCache &targets = channel_.core().targets();
        if (!targets.read_over(channel_.memory(), va, 16, call.args_ticket, call.args_index, call.args_offset) ||
            !channel_.core().claim_read(call.args_ticket, call.args_index, call.args_offset, 16, false)) {
            return false;
        }
        store(kDrawBegin, begin);
        store(kGlobalBaseInstance, 0); /* (as drawn: the instance ID counts from 0 whatever it is) */
        topology_ = call.topology;
        first_from_ = va;
        unknown_count(va);
        execute(call, pipeline, 0);
        return true;
    }

    /*
     * The first vertex and count that indirect draws left in the registers, not known until one is written or read:
     * their writes are then not only stored (hooked). The count is only written by a draw with instances, so it is that
     * of the last such draw since it was known, or as it was. They are found out from memory as it is then, not as the
     * draws had it.
     */
    void unknown_args()
    {
        unknown_regs_ = first_from_ || !counts_from_.empty();
        for (uint32_t m : { uint32_t(kVertexBufferFirst), uint32_t(kVertexBufferCount) }) {
            quiet_[m >> 6] = (quiet_[m >> 6] & ~(1ull << (m & 63))) | uint64_t(!unknown_regs_) << (m & 63);
        }
    }
    /* The count maybe left by a draw of the arguments at @va: after the ones that may have before it. */
    void unknown_count(uint64_t va)
    {
        /* No longer than needed: those in memory by now are read, the oldest first. (kMost: waited for.) */
        constexpr size_t kMany = 64, kMost = 4096;
        std::erase(counts_from_, va);
        size_t known = 0;
        while (counts_from_.size() - known >= kMany &&
               (counts_from_.size() - known >= kMost ||
                !channel_.core().targets().writes_pending(channel_.memory(), counts_from_[known], 8))) {
            learn_count(counts_from_[known++]);
        }
        counts_from_.erase(counts_from_.begin(), counts_from_.begin() + known);
        counts_from_.push_back(va);
        unknown_args();
    }
    void learn_count(uint64_t from)
    {
        uint32_t args[2]; /* (count, instances: waited for if still to be written) */
        if (channel_.memory().read(from, args, sizeof(args)) && args[1]) {
            set_default(kVertexBufferCount, args[0]);
        }
    }
    void learn_reg(uint32_t method) override
    {
        if (method != kVertexBufferFirst && method != kVertexBufferCount && method != kAnyMethod) {
            return;
        }
        uint32_t first;
        if (first_from_ && channel_.memory().read(first_from_ + 8, &first, sizeof(first))) {
            set_default(kVertexBufferFirst, first);
        }
        std::for_each(counts_from_.begin(), counts_from_.end(), [&](uint64_t from) { learn_count(from); });
        first_from_ = 0;
        counts_from_.clear();
        unknown_args();
    }

    /*
     * The vertices from 0 on whose attributes, as far as @p's vertex program loads them, are before their streams'
     * limits: as many of each, and all it knows or does of a vertex. Those past them read zeros (fetch_past_limit), so
     * are one and the same in each instance, and primitives of them alone have no area (one with a vertex before the
     * limit too can have, and is left out). 0 if there is no such bound, or more than are gathered for a draw of maybe
     * none, or an attribute it does not load ends before (its stream would be drawn from a copy).
     */
    uint32_t most_vertices(const GraphicsPipeline &p)
    {
        using Shader::IR::Attribute;
        const Shader::Info &vs = p.info[0];
        const auto written = [](const auto &descriptors) {
            return std::any_of(descriptors.begin(), descriptors.end(), [](const auto &d) { return d.is_written; });
        };
        if (!p.present[0] || p.present[1] || p.present[2] || p.present[3] || p.points_by_face || p.fill_rectangle ||
            vs.loads[Attribute::VertexId] || vs.stores_global_memory ||
            written(vs.storage_buffers_descriptors) || written(vs.image_descriptors) ||
            written(vs.image_buffer_descriptors)) {
            return 0;
        }
        if (take_dirty(kUserStreams)) {
            decode_stream_regs();
        }
        uint64_t most = 0, unloaded = UINT64_MAX;
        bool any = false;
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t format = reg(kVertexAttribFormat0 + i);
            if ((format & (1u << 6)) || (format & 0x1f) >= kNumVertexStreams) {
                continue; /* (a constant of all vertices) */
            }
            const bool loads = vs.loads.Generic(i);
            const StreamRegs::Stream &s = stream_regs_.streams[format & 0x1f];
            const uint32_t stride = s.config & 0xfff, end = ((format >> 7) & 0x3fff) + attribute_bytes(format);
            if (!(s.config & (1u << 12)) || !s.address || s.limit < s.address || s.instanced || !stride) {
                if (loads) {
                    return 0;
                }
                continue;
            }
            const uint64_t size = std::min(s.limit - s.address + 1, kMaxStreamSize);
            const uint64_t has = size < end ? 0 : (size - end) / stride + 1;
            if (!loads) {
                unloaded = std::min(unloaded, has);
                continue;
            }
            if (any && has != most) {
                return 0; /* (past the end of one, vertices still differ by the other) */
            }
            most = has;
            any = true;
        }
        return most <= std::min<uint64_t>(DrawCall::kMostArgsVertices, unloaded) ? uint32_t(most) : 0;
    }

    void draw_deferred()
    {
        if (!draw_pending_) {
            return;
        }
        draw_pending_ = false;
        quiet_on_ = true;
        pending_.instance_count = instance_count_ + 1;
        instance_count_ = 0;
        if (pending_enabled_) {
            draw(pending_, false, pending_predicate_);
        }
    }

    DrawCall make_call(uint32_t instance_count) const
    {
        DrawCall call;
        call.topology = topology_;
        call.instance_count = instance_count;
        call.base_vertex = reg(kGlobalBaseVertex);
        call.base_instance = reg(kGlobalBaseInstance);
        return call;
    }

    void set_index_buffer(DrawCall &call, uint32_t first, uint32_t count) const
    {
        call.index_address = reg64(kIndexBufferAddress);
        call.index_format = reg(kIndexBufferFormat);
        call.first = first;
        call.count = count;
    }

    /* Instances as draw_array_instanced's: the subsequent ones count on from the first. */
    void draw_index_small(uint32_t value, bool subsequent)
    {
        if (!subsequent) {
            array_instance_ = 0;
        }
        DrawCall call;
        call.topology = topology(value >> 28);
        call.indexed = true;
        call.base_vertex = reg(kGlobalBaseVertex);
        call.base_instance = reg(kGlobalBaseInstance) + array_instance_++;
        set_index_buffer(call, value & 0xffff, (value >> 16) & 0xfff);
        draw(call);
    }

    void draw_array_instanced(uint32_t value, bool subsequent)
    {
        if (!subsequent) {
            array_instance_ = 0;
        }
        DrawCall call;
        call.topology = topology((value >> 28) & 0xf);
        call.first = value & 0xffff;
        call.count = (value >> 16) & 0xfff;
        call.base_instance = reg(kGlobalBaseInstance) + array_instance_++;
        draw(call);
    }

    void push_inline_indices(uint32_t value, uint32_t bits, uint32_t n)
    {
        if (draw_pending_) {
            return; /* (an instance more of the draw held: before_write) */
        }
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t mask = bits == 32 ? UINT32_MAX : (1u << bits) - 1;
            inline_indices_.push_back((value >> (i * bits)) & mask);
        }
        draw_mode_ = DrawMode::InlineIndex;
    }

    /*
     * @check: whether to look at the render enable (draw_end did for a deferred draw, its predicate @predicate if
     * any).
     */
    void draw(const DrawCall &call, bool check = true, uint64_t predicate = 0)
    {
        if (check && !render_enabled(&predicate)) {
            return;
        }
        uint32_t stages = 0;
        for (uint32_t i = 0; i < 6; i++) {
            if (reg(kPipeline0 + 0x10 * i) & 1) {
                stages |= 1u << ((reg(kPipeline0 + 0x10 * i) >> 4) & 0xf);
            }
        }
        /* Each kind once: told apart before the message is made (with each draw, that costs). */
        const uint64_t kind = uint64_t(call.topology) | uint64_t(call.indexed) << 8 |
                              uint64_t(!call.inline_indices.empty()) << 9 | uint64_t(call.instance_count > 1) << 10 |
                              uint64_t(stages) << 16 | uint64_t(reg(kRenderTarget0 + uint32_t(kRtFormat))) << 32;
        if (draw_kinds_.insert(kind).second) {
            channel_.log_once("3d: draw topology %u%s%s, instances %s, programs 0x%x, rt0 format 0x%x",
                              uint32_t(call.topology),
                              call.indexed ? ", indexed" : "",
                              call.inline_indices.empty() ? "" : " inline",
                              call.instance_count > 1 ? "many" : "1", stages,
                              reg(kRenderTarget0 + uint32_t(kRtFormat)));
        }
        if (!stages) {
            /* (no program at all: refused, measured) */
            channel_.refuse(kClassThreed, call.indexed ? kIndexBufferCount : kVertexBufferCount, call.count);
            return;
        }
        const bool key_changed = take_dirty(kUserShader) != 0;
        const GraphicsPipeline *pipeline = channel_.core().shaders().get(
            channel_.memory(), regs(), const_buffers_, call.topology, &key_changed);
        if (!pipeline) {
            return;
        }
        channel_.trace("3d: draw topology %u first %u count %u instances %u indexed %d",
                       uint32_t(call.topology), call.first, call.count, call.instance_count,
                       call.indexed);
        const uint32_t count = std::min(call.count, DrawCall::kMostVertices);
        const uint32_t instances = DrawCall::instances_within(count, call.instance_count);
        if (count != call.count || instances != call.instance_count) {
            channel_.log_once("3d: draw of too many vertices cut short");
            DrawCall cut = call;
            cut.count = count;
            cut.instance_count = instances;
            execute(cut, *pipeline, predicate);
            return;
        }
        execute(call, *pipeline, predicate);
    }

    /* SWVM_DRAW_LOG=1: each draw's targets and textures on stderr, for debugging. */
    static bool draw_log() { return setting_on(SET_DRAW_LOG); }
    static bool target_log() { return setting_on(SET_TARGET_LOG); }

    /* A draw's targets by their ids (SWVM_TARGET_LOG), the textures it takes from targets, and where its depth is. */
    void log_draw_targets(const DrawInput &in, bool unloaded)
    {
        std::fputs("target draw:", stderr);
        for (const RenderTargetData &t : in.targets) {
            if (t.id) {
                std::fprintf(stderr, " %llu", (unsigned long long)t.id);
            }
        }
        if (in.depth_target.key) {
            const bool tested = reg(kDepthTestEnableReg), written = tested && reg(kDepthWriteEnableReg);
            std::fprintf(stderr, ", depth %llu fmt 0x%x at 0x%llx%s%s%s", (unsigned long long)in.depth_target.key,
                         reg(kZeta + 2), (unsigned long long)zeta_layer_address(in.layer), tested ? " tested" : "",
                         written ? " written" : "", reg(kStencilEnableReg) ? " stencil" : "");
        }
        std::fputs(unloaded ? ", covers what it does not load" : "", stderr);
        RenderTargetCache::log_sampled(in.textures);
        std::fputc('\n', stderr);
    }

    static void log_clear(uint64_t id, const char *what, uint32_t mask, uint32_t x0, uint32_t y0, uint32_t x1,
                          uint32_t y1, bool whole)
    {
        std::fprintf(stderr, "target clear %llu: %s 0x%x %u,%u-%u,%u%s\n", (unsigned long long)id, what, mask, x0, y0, x1,
                     y1, whole ? " whole" : "");
    }

    void log_draw(const DrawInput &in, uint32_t rt_control)
    {
        static uint64_t draws;
        std::fprintf(stderr, "draw %llu: count %u, msaa %u, targets", (unsigned long long)draws++, in.call.count,
                     reg(0x15d0 / 4));
        for (uint32_t i = 0; i < std::min(rt_control & 0xf, kNumRenderTargets); i++) {
            const uint32_t base = kRenderTarget0 + ((rt_control >> (4 + 3 * i)) & 7) * 0x10;
            std::fprintf(stderr, " %u:fmt 0x%x %ux%u at 0x%llx", i, reg(base + kRtFormat), reg(base + kRtWidth),
                         reg(base + kRtHeight), (unsigned long long)reg64(base + kRtAddressHigh));
        }
        std::fprintf(stderr, "\n");
        for (const TextureData &t : in.textures) {
            std::fprintf(stderr,
                         "  unit %u: fmt 0x%x type %u swizzle %u%u%u%u%s %ux%u type %u at 0x%llx%s%s tsc %08x %08x\n",
                         t.unit, t.tic.format(), t.tic.r_type(), t.tic.swizzle(0), t.tic.swizzle(1), t.tic.swizzle(2),
                         t.tic.swizzle(3), t.tic.srgb() ? " srgb" : "", t.tic.width(), t.tic.height(),
                         t.tic.type(), (unsigned long long)t.tic.address(),
                         t.target ? " (render target)" : t.parts.empty() ? "" : " (render targets)",
                         t.key ? "" : " (unbound)", t.tsc[0], t.tsc[1]);
        }
    }

    /* Gather what the draw reads and have the renderer draw. */
    void execute(const DrawCall &call, const GraphicsPipeline &pipeline, uint64_t predicate)
    {
        Core &core = channel_.core();
        if (!core.has_renderer()) {
            return;
        }
        GpuMemory &memory = channel_.memory();
        /*
         * Made in Core's (draw_input, reset when the draw is done): with the render thread, handed over as it
         * is. Past core.draw, the engine's is core.draw_input() again, which may be another.
         */
        DrawInput &in = core.draw_input();
        /* Reset when done, the room of its byte buffers kept: freeing and zeroing new ones each draw cost much. */
        struct Recycle {
            ThreedEngine &e;
            ~Recycle()
            {
                DrawInput &now = e.channel_.core().draw_input();
                reset_input(now);
            }
        } recycle{ *this };
        in.pipeline = &pipeline;
        in.regs = &regs();
        in.host_dirty = &dirty_of(kUserHost);
        in.host_groups = &group_ranges(kUserHost);
        in.call = call;
        in.predicate = predicate;
        in.conservative_dilation = (pgraph_418800_ >> 23) & 3;

        RenderTargetCache &targets = core.targets();
        const uint32_t rt_control = reg(kRtControl);
        /*
         * The layer drawn to: SET_RT_LAYER's, or (its bit 16) the one the program before rasterization puts
         * each primitive on, if it does (else 0); then each layer is drawn by itself, its primitives only.
         */
        const uint32_t rt_layer = reg(kRtLayer);
        const Shader::Info &last = pipeline.info[pipeline.present[3] ? 3 : pipeline.present[2] ? 2 : 0];
        in.layer_cull = (rt_layer & (1u << 16)) && last.stores[Shader::IR::Attribute::Layer];
        const uint32_t first_layer = (rt_layer & (1u << 16)) ? 0 : rt_layer & 0xffff;
        const uint32_t layers = in.layer_cull ? draw_layers(rt_control) : 1;
        /* The targets first: acquiring one can make it what a texture at its address reads. */
        in.layer = first_layer;
        targets.begin_draw();
        bind_targets(in, rt_control);

        if (!gather_indices(in) || !gather_vertex_streams(in)) {
            return;
        }
        stream_set(in);
        if (reg(kStreamOutputEnable) & 1) {
            gather_stream_out(in, pipeline);
        }
        /*
         * Room for all stages' resources at once: grown stage by stage, the vectors (of large TextureData) were
         * moved each time.
         */
        in.uniform_ranges.reserve(pipeline.resources.cbufs);
        in.textures.reserve(pipeline.resources.textures);
        in.storage_buffers.reserve(pipeline.resources.storage);
        in.images.reserve(pipeline.resources.images);
        for (;;) {
            uint32_t unit = 0;
            for (uint32_t s = 0; s < kNumHostStages; s++) {
                if (pipeline.present[s]) {
                    resources_.gather(in, pipeline.info[s], resource_bindings(s), unit);
                }
            }
            resources_.gather_image_buffers(in);
            for (uint32_t j = 0; in.stream_out_placed && j < in.stream_out_buffers.size(); j++) {
                StreamOutData &d = in.stream_out_buffers[j];
                d.storage = d.size ? resources_.gather_written(in, d.address, d.size) : -1;
            }
            if (!resources_.gather_again(in, in.targets)) {
                break;
            }
            ResourceGatherer::unbind(in);
            DrawCall gathered = std::move(in.call); /* (gather_indices': covers takes the draw's own) */
            in.call = call;
            targets.begin_draw();
            bind_targets(in, rt_control);
            in.call = std::move(gathered);
        }
        uniform_set(in);

        count_statistics(in.call, pipeline, predicate); /* (before the renderer, which may change it) */
        bool drawn = false;
        std::vector<BytesBefore> partly = ResourceGatherer::partly_written(in);
        for (uint32_t l = 0; l < layers; l++) {
            if (l) {
                in.layer = first_layer + l;
                bind_targets(in, rt_control);
                if (targets.displaced() && !in.images.empty()) {
                    channel_.log_once("3d: a draw to several layers dropped a target its images may be in");
                }
            }
            const auto settle = [&] {
                do {
                    gather_landed_streams(in);
                } while (resources_.take_landed(in));
            };
            settle();
            const bool unloaded = unloaded_targets_ && still_unloaded(in, call);
            if (unloaded_targets_ && !unloaded) {
                load_targets(in);
                settle(); /* (what was pending there has landed) */
            }
            if (!l) { /* (last: nothing it reads is gathered again) */
                find_replaced(in, call, unloaded);
            }
            if (draw_log()) {
                log_draw(in, rt_control);
            }
            if (target_log()) {
                log_draw_targets(in, unloaded);
            }
            if (!core.draw(in, channel_.memory().pdb(), l + 1 < layers)) {
                continue;
            }
            drawn = true;
            const DrawInput &now = core.draw_input();
            for (const RenderTargetData &t : now.targets) {
                if (t.id) {
                    targets.mark_dirty(t.id);
                }
            }
            /* The depth buffer, if the draw may have written it. */
            if (now.depth_target.key &&
                ((reg(kDepthTestEnableReg) && reg(kDepthWriteEnableReg)) || reg(kStencilEnableReg))) {
                targets.mark_dirty(now.depth_target.key);
            }
        }
        DrawInput &done = core.draw_input();
        if (!drawn) {
            return;
        }
        if (done.stream_out && !done.stream_out_placed) {
            write_stream_out(done);
        }
        /* Brought later if the renderer gave them a ticket: in its order (StorageBufferData::index). */
        std::vector<std::pair<uint64_t, uint64_t>> deferred = std::move(done.written_ranges);
        uint64_t ticket = done.written_ticket;
        for (const StorageBufferData &b : done.storage_buffers) {
            if (b.written && b.ticket) {
                ticket = b.ticket;
                deferred.resize(std::max(deferred.size(), b.index + 1));
                deferred[b.index] = { b.address, b.bytes() };
            } else if (b.written) {
                targets.write_storage(memory, b.address, b.data, partly);
            }
        }
        if (ticket) {
            targets.defer_writes(memory, deferred, ticket, std::move(partly));
        }
        resources_.images_written(done.images);
    }

    /* The registers bind_targets reads (rt_surface, zeta_target, set_msaa), as [first, last]. */
    static constexpr std::pair<uint32_t, uint32_t> kBindRegs[] = {
        { kRenderTarget0, kRenderTarget0 + 8 * 0x10 - 1 }, { kZeta, kZetaArrayPitch }, { kRtControl, kRtControl },
        { kZetaSize, kZetaSize + 2 }, { kZetaEnable, kZetaEnable }, { kAntiAlias, kAntiAlias },
        { kSurfaceClip, kSurfaceClip }, /* (across: rt_surface, zeta_surface) */
    };
    static constexpr size_t kNumBindRegs = [] {
        size_t n = 0;
        for (const auto &[first, last] : kBindRegs) {
            n += last - first + 1;
        }
        return n;
    }();
    /*
     * bind_targets' last answer, used again while what it depends on stays, as Ryujinx looks at its render
     * targets again only when their registers change: those registers, the layer, the translations, the targets
     * (changes(): one dropped, made, or no longer newer than memory) and those shown. Kept only when every target
     * was newer than memory: one that is not is loaded again when memory changes, which changes() does not count.
     */
    struct BoundTargets {
        bool valid = false;
        uint32_t layer = 0;
        uint64_t flushes = 0, changes = 0, presents = 0;
        std::array<uint32_t, kNumBindRegs> regs{};
        std::array<RenderTargetData, kNumRenderTargets> targets{};
        DepthTargetData depth_target;
        bool into_presented = false;
        uint32_t left_out = 0; /* those not brought in, by bit: for draws that use none of them */
        /* Where the targets are (touch_dirty_at), the depth target's last: there while changes() stays. */
        uint32_t n_at = 0;
        std::array<size_t, kNumRenderTargets + 1> at{};
        /*
         * Their ids, as at, and their physical memory (none: more runs than kept): with changes() grown, but
         * none of them over it (changed_over), the same answer, the targets found again by id.
         */
        std::array<uint64_t, kNumRenderTargets + 1> ids{};
        static constexpr size_t kMaxRuns = 16;
        uint32_t n_runs = 0;
        std::array<std::pair<uint64_t, uint64_t>, kMaxRuns> runs{};
    };
    BoundTargets bound_;

    void bind_regs(std::array<uint32_t, kNumBindRegs> &out) const
    {
        size_t n = 0;
        for (const auto &[first, last] : kBindRegs) {
            for (uint32_t r = first; r <= last; r++) {
                out[n++] = reg(r);
            }
        }
    }
    /* Whether bind_regs would give @regs, compared in place. */
    bool bind_regs_same(const std::array<uint32_t, kNumBindRegs> &regs) const
    {
        size_t n = 0;
        for (const auto &[first, last] : kBindRegs) {
            if (std::memcmp(&regs[n], &this->regs()[first], (last - first + 1) * sizeof(uint32_t)) != 0) {
                return false;
            }
            n += last - first + 1;
        }
        return true;
    }

    /*
     * The users of state groups (Engine::add_user_regs): bind_targets, gather_vertex_streams (attribute formats,
     * streams' configs, addresses, limits, instancing), the shader cache's pipeline key, the render thread's registers
     * (Core: those the renderer reads).
     */
    static constexpr uint32_t kUserTargets = 0, kUserStreams = 1, kUserShader = 2, kUserHost = 3;
    /*
     * The vertex streams' registers as decoded when their groups (kUserStreams') last changed, as Ryujinx's
     * vertex buffer state is looked at again only then: the streams attributes fetch from, those streams' (the
     * others' not) and where those attributes end in a vertex.
     */
    static constexpr uint64_t kMaxStreamSize = 64ull << 20;
    struct StreamRegs {
        uint32_t fetched = 0;
        uint32_t attribute_end[kNumVertexStreams] = {};
        struct Stream {
            uint32_t config = 0, divisor = 0;
            bool instanced = false;
            uint64_t address = 0, limit = 0;
        } streams[kNumVertexStreams];
    };
    StreamRegs stream_regs_;
    bool statistics_used_ = false; /* one of statistics_ reset or reported before */
    uint64_t first_from_ = 0;           /* the arguments that kVertexBufferFirst is of, 0 if it is known */
    std::vector<uint64_t> counts_from_; /* those that kVertexBufferCount may be of (unknown_count) */
    struct {
        uint64_t ticket = 0, offset = 0, args = 0;
        size_t index = 0;
        uint32_t count_before = 0;
        std::vector<uint64_t> counts_from;
    } instances_; /* the next draw's, of the arguments at @args, until its end (take_instances); the count before it */
    void decode_stream_regs()
    {
        StreamRegs &d = stream_regs_;
        d.fetched = 0;
        std::fill(std::begin(d.attribute_end), std::end(d.attribute_end), 0u);
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t format = reg(kVertexAttribFormat0 + i);
            if (!(format & (1u << 6)) && (format & 0x1f) < kNumVertexStreams) {
                d.attribute_end[format & 0x1f] = std::max(d.attribute_end[format & 0x1f],
                                                          ((format >> 7) & 0x3fff) + attribute_bytes(format));
                d.fetched |= 1u << (format & 0x1f);
            }
        }
        for (uint32_t m = d.fetched; m; m &= m - 1) {
            const uint32_t j = __builtin_ctz(m);
            StreamRegs::Stream &st = d.streams[j];
            st.config = reg(kVertexStream0 + 4 * j);
            st.address = reg64(kVertexStream0 + 4 * j + 1);
            st.limit = reg64(kVertexStreamLimit0 + 2 * j);
            /*
             * Fetched per instance only with instancing on and a divisor (as Ryujinx and the renderer: else per
             * vertex, so sized by the vertices fetched).
             */
            st.divisor = reg(kVertexStreamInstanced0 + j) ? reg(kVertexStream0 + 4 * j + 3) : 0;
            st.instanced = st.divisor != 0;
        }
    }

    /*
     * bind_targets leaves a target unloaded that the draw covers, by its vertices, indices and constants as memory has
     * them then; the draw is given what is gathered after. The guest may write them in between, and it can show: work
     * held, or let go on by a late acquire, reads memory as it is, and so is a page not armed again yet. So, all
     * gathered, it is asked again (here), and the bytes the answer comes from are the ones the draw is given
     * (give_asked). Is it no longer so, the targets are loaded now: they are there already, for the textures gathered
     * to be them, and lack only their contents, which come before the draw all the same (load_targets).
     */
    bool still_unloaded(DrawInput &in, const DrawCall &call)
    {
        asked_.clear();
        for (uint32_t m = unloaded_targets_; m; m &= m - 1) {
            const uint32_t i = uint32_t(__builtin_ctz(m));
            if (!covers(in, call, i, unloaded_sizes_[i].first, unloaded_sizes_[i].second)) {
                return false;
            }
        }
        return give_asked(in);
    }
    void load_targets(DrawInput &in)
    {
        for (uint32_t m = unloaded_targets_; m; m &= m - 1) {
            const uint32_t i = uint32_t(__builtin_ctz(m));
            if (!channel_.core().targets().load(in.targets[i].id)) {
                in.targets[i] = {}; /* (as one bind_targets cannot load) */
            }
        }
    }
    uint32_t unloaded_targets_ = 0; /* of the draw's colour targets, those bind_targets left unloaded, by bit */
    std::array<std::pair<uint32_t, uint32_t>, kNumRenderTargets> unloaded_sizes_{};

    struct Covering {
        ThreedEngine *engine;
        const DrawInput *in;
        uint32_t target, width, height;
    };
    /*
     * Whether draw @in, of the vertices @call names (gather_indices has @in's its own way), replaces every pixel of its
     * colour target @i, @width x @height. Only what is sure: anything else loads the target, as it always may. (Should
     * Metal then refuse the draw's pipeline, which it says, the target has nothing of use: a program it cannot draw at
     * all.)
     */
    bool covers(const DrawInput &in, const DrawCall &call, uint32_t i, uint32_t width, uint32_t height)
    {
        return replaces_color(in, i) && covers_area(in, call, width, height);
    }
    /*
     * Whether what draw @in writes of colour target @i's pixels is all of them has, whatever was there: each component,
     * from an output of the program's (of what it does not write nothing is taken for granted).
     */
    bool replaces_color(const DrawInput &in, uint32_t i) const
    {
        if (!in.pipeline) {
            return false; /* DRAW_TEXTURE: its program goes by the texture, gathered after the targets */
        }
        const uint32_t components =
            color_components(reg(kRenderTarget0 + ((reg(kRtControl) >> (4 + 3 * i)) & 7) * 0x10 + kRtFormat));
        const uint32_t written = in.pipeline->info[4].stores_frag_components[i]; /* (a bit each, not a nibble) */
        return !(components & ~((written & 1) | (written & 2) << 3 | (written & 4) << 6 | (written & 8) << 9)) &&
               !reg(kBlendEnable0 + (reg(kBlendPerTargetEnabled) ? i : 0)) && !dual_source_blend(regs()) &&
               !(reg(kLogicOpEnable) & 1) && !(reg(kBlendUcodeEnable) & 1) &&
               !(components & ~reg(kColorMask0 + (reg(kColorMaskCommon) ? 0 : i)));
    }
    /*
     * Whether draw @in, of the vertices @call names, writes every pixel of 0..@width, 0..@height: a full screen pass,
     * one triangle or two, whose positions follow from its vertices alone, all else that could leave a pixel as it was
     * off.
     */
    bool covers_area(const DrawInput &in, const DrawCall &call, uint32_t width, uint32_t height)
    {
        if (!in.pipeline || call.args_ticket) {
            return false; /* DRAW_TEXTURE, as above; or maybe nothing is drawn */
        }
        const GraphicsPipeline &p = *in.pipeline;
        const uint32_t n = call.count;
        if (!p.position.known || p.present[1] || p.present[2] || p.present[3] || !p.present[4] || p.fill_rectangle ||
            p.conservative || p.raster_samples || p.smooth || p.depth_bounds || p.points_by_face || p.stream_table.streams) {
            return false;
        }
        if (call.instance_count != 1 || in.predicate || in.layer_cull ||
            !((call.topology == Topology::Triangles && (n == 3 || n == 6)) ||
              (call.topology == Topology::TriangleStrip && (n == 3 || n == 4)))) {
            return false;
        }
        /* What the fragment program and the raster operations leave out. */
        const Shader::Info &f = p.info[4], &v = p.info[0];
        if (f.uses_demote_to_helper_invocation || f.stores_sample_mask ||
            v.uses_demote_to_helper_invocation ||
            v.stores[Shader::IR::Attribute::ViewportIndex] || v.stores[Shader::IR::Attribute::ViewportMask] ||
            v.stores[Shader::IR::Attribute::Layer]) {
            return false;
        }
        for (uint32_t c = 0; c < 8; c++) {
            if (v.stores[Shader::IR::Attribute(uint32_t(Shader::IR::Attribute::ClipDistance0) + c)]) {
                return false;
            }
        }
        const uint32_t depth_func = reg(kDepthTestFunc);
        if (sample_masks(regs()) || reg(kAlphaTestEnable) || (reg(kAntiAliasAlphaControl) & 1) ||
            (reg(kAntiAlias) & 0xf) ||
            (reg(kDepthTestEnableReg) && depth_func != 0x207 && depth_func != 8) || reg(kStencilEnableReg) ||
            reg(kDepthBoundsEnable) || !reg(kRasterizeEnable) || (reg(kWindowClipEnable) & 1) ||
            (reg(kPolygonStippleEnable) & 1) || reg(kPolygonModeFront) != 0x1b02 ||
            reg(kPolygonModeFront + 1) != 0x1b02) {
            return false;
        }
        const bool depth_clip = reg(kViewVolumeClipControl) & (1u << 11), zero_to_one = depth_zero_to_one(regs());
        if (depth_clip && reg(kZetaEnable) && reg(kZetaFormat) == 0x13) {
            return false; /* (into Z16 the program rounds z, swvm_depth16_clip) */
        }
        /* The window: the target's pixels, nothing cut off (dynamic_state), no other target smaller. */
        const auto whole = [&](uint32_t x, uint32_t y) {
            return !(x & 0xffff) && (x >> 16) >= width && !(y & 0xffff) && (y >> 16) >= height;
        };
        if (reg(kWindowOffsetX) || reg(kWindowOffsetX + 1) || (reg(kYControl) & 1) || (reg(kViewportPixelCenter) & 1) ||
            !(reg(kViewportScaleOffset) & 1) || (reg(kViewportTransform0 + 6) & 0x7777) != 0x6420 ||
            ((reg(kScissor0) & 1) && !whole(reg(kScissor0 + 1), reg(kScissor0 + 2))) ||
            !whole(reg(kViewportExtents0), reg(kViewportExtents0 + 1)) ||
            !whole(reg(kSurfaceClip), reg(kSurfaceClip + 1))) {
            return false;
        }
        const uint32_t rt_control = reg(kRtControl);
        for (uint32_t t = 0; t < std::min(rt_control & 0xf, kNumRenderTargets); t++) {
            const uint32_t base = kRenderTarget0 + ((rt_control >> (4 + 3 * t)) & 7) * 0x10;
            const uint32_t bpp = rt_format_bytes(reg(base + kRtFormat));
            if (bpp) {
                const Surface s = rt_surface(base, in.layer, bpp);
                if (s.width < width || s.height < height) {
                    return false;
                }
            }
        }
        if (reg(kZetaEnable) && (zeta_width(zeta_layer_address(in.layer)) < width || reg(kZetaSize + 1) < height)) {
            return false;
        }
        /* The vertices, in window coordinates. */
        WindowPoint at[6];
        uint32_t index[6];
        if (!vertex_numbers(call, index)) {
            return false;
        }
        const float scale_x = reg_float(kViewportTransform0), scale_y = reg_float(kViewportTransform0 + 1);
        const float offset_x = reg_float(kViewportTransform0 + 3), offset_y = reg_float(kViewportTransform0 + 4);
        /* (The viewport's own rectangle clips too.) */
        const double half_x = scale_x, half_y = std::abs(double(scale_y));
        if (!(half_x > 0.0 && offset_x - half_x <= 0.0 && offset_x + half_x >= width && offset_y - half_y <= 0.0 &&
              offset_y + half_y >= height)) {
            return false;
        }
        struct Vertex {
            ThreedEngine *engine;
            const Vertex *first;
            uint32_t number;
            Interval v[4]; /* x, y, z, w */
            uint32_t inputs = 0;
            std::array<uint32_t, ScreenPosition::kMaxSteps> input; /* what it was found from */
        } vertices[6];
        for (uint32_t k = 0; k < n; k++) {
            Vertex &vertex = vertices[k];
            vertex.engine = this;
            vertex.first = vertices;
            vertex.number = index[k];
            Interval(&v)[4] = vertex.v;
            const bool found = find_position(p.position, [](void *ctx, const ScreenPosition::Step &step, float &out) {
                Vertex &of = *static_cast<Vertex *>(ctx);
                bool got = true;
                if (step.op != ScreenPosition::Op::Uniform) {
                    got = of.engine->vertex_component(step.from[0], step.from[1], of.number, out);
                } else if (of.first == &of) {
                    got = of.engine->uniform(step.from[0], step.constant, out);
                } else { /* (as the first has it: the steps, so what they fetch, come in one order for each) */
                    std::memcpy(&out, &of.first->input[of.inputs], sizeof(out));
                }
                std::memcpy(&of.input[of.inputs++], &out, sizeof(out));
                return got;
            }, &vertex, v);
            if (!found) {
                return false;
            }
            /* Not in perspective; and within clip space's depth, however it rounds. */
            if (v[3].low < 1.0 - 1e-5 || v[3].high > 1.0 + 1e-5) {
                return false;
            }
            if (depth_clip && (v[2].low < (zero_to_one ? 0.0 : -v[3].low) || v[2].high > v[3].low)) {
                return false;
            }
            /* (What it is off by at most, in pixels: next to nothing of covers_pixels' margin.) */
            if ((v[0].high - v[0].low) * half_x > 0.02 || (v[1].high - v[1].low) * half_y > 0.02) {
                return false;
            }
            at[k] = { v[0].low * scale_x + offset_x, v[1].low * scale_y + offset_y };
            /*
             * Two triangles leave no pixel between them out only if they have their common edge's points truly in
             * common: found from the same, or, exact, the same.
             */
            for (uint32_t m = 0; n != 3 && m < k; m++) {
                const Vertex &other = vertices[m];
                if (at[m].x != at[k].x || at[m].y != at[k].y ||
                    !std::memcmp(other.input.data(), vertex.input.data(), vertex.inputs * sizeof(uint32_t))) {
                    continue;
                }
                for (const int c : { 0, 1, 3 }) {
                    if (v[c].low != v[c].high || other.v[c].low != v[c].low || other.v[c].high != v[c].high) {
                        return false;
                    }
                }
            }
        }
        if (n == 4) { /* a strip: its second triangle the last three, wound as the first */
            at[5] = at[3];
            at[4] = at[1];
            at[3] = at[2];
        }
        if (reg(kCullEnable)) {
            /* Every triangle of the face drawn (as FaceTest has it: y down, a positive area is clockwise). */
            const uint32_t face = reg(kCullFace);
            const bool cw = (reg(kFrontFace) == 0x0900) != bool(reg(kYControl) & (1u << 4));
            if (face != 0x0404 && face != 0x0405) {
                return false;
            }
            for (uint32_t k = 0; k < (n == 3 ? 3 : 6); k += 3) {
                const double area = (at[k + 1].x - at[k].x) * (at[k + 2].y - at[k].y) -
                                    (at[k + 1].y - at[k].y) * (at[k + 2].x - at[k].x);
                if (area == 0.0 || ((area > 0.0) == cw) != (face == 0x0405)) {
                    return false;
                }
            }
        }
        return covers_pixels(at, n == 3 ? 1 : 2, width, height);
    }
    /* What covers read of memory: indices, a component in vertex stream @slot, or a word of constant buffer @slot. */
    struct Asked {
        enum Of : uint32_t { kIndices, kStream, kUniform } of;
        uint32_t slot, bytes;
        uint64_t va;
        std::array<uint8_t, 6 * 4> is;
        const BufferRegions::Region *to = nullptr; /* what has them for the draw (give_asked); none: the draw itself */
    };
    std::vector<Asked> asked_; /* since last cleared */
    /*
     * Draw @in, gathered, is given the very bytes covers' last answer comes from, whatever was gathered there: a buffer
     * region bound has them put over its own, and indices read for the draw alone have to be the same. False if that
     * is not for certain, as where the indices name vertices past those gathered: then the answer is not the draw's,
     * and it is given none of them (all are looked at first; indices of one answer with vertices of another are no
     * one's).
     */
    bool give_asked(DrawInput &in)
    {
        /* The region @b is a range of, if it is still that of @id. */
        const auto bound_region = [this](const BufferBound &b, uint64_t id) -> const BufferRegions::Region * {
            return id && b.region && b.drops == buffer_regions_.drops() && b.region->id == id ? b.region : nullptr;
        };
        for (size_t i = 0; i < asked_.size(); i++) {
            Asked &a = asked_[i];
            a.to = nullptr;
            for (size_t k = 0; k < i; k++) { /* (partly the same bytes, read twice: they might differ) */
                if (a.va < asked_[k].va + asked_[k].bytes && asked_[k].va < a.va + a.bytes) {
                    return false;
                }
            }
            if (a.of == Asked::kUniform) {
                a.to = resources_.uniform_region(0, a.slot, const_buffers_[0][a.slot].address, a.va, a.bytes);
            } else if (a.of == Asked::kStream) { /* (its set as last sent, if the same: stream_set) */
                const uint64_t end = reg64(kVertexStream0 + 4 * a.slot + 1) + last_streams_[a.slot].size;
                a.to = (last_touched_ >> a.slot & 1) && a.va + a.bytes <= end
                           ? bound_region(stream_bound_[a.slot], last_streams_[a.slot].region)
                           : nullptr;
            } else if (kept_index_address_ != a.va || !names_gathered(in, a)) {
                return false;
            } else if (in.index_region) {
                a.to = in.index_size == a.bytes ? bound_region(index_bound_, in.index_region) : nullptr;
            } else if (in.indices.size() == a.bytes && !std::memcmp(in.indices.data(), a.is.data(), a.bytes)) {
                continue;
            }
            if (!a.to) {
                return false;
            }
        }
        for (const Asked &a : asked_) {
            if (a.of == Asked::kUniform) {
                resources_.put_uniform(in, *a.to, a.va, a.is.data(), a.bytes);
            } else if (a.to) {
                buffer_regions_.put(in, *a.to, a.va, a.is.data(), a.bytes);
            }
        }
        return true;
    }
    /* Whether indices @a are of vertices gathered, in every stream: none past the last of them. */
    bool names_gathered(const DrawInput &in, const Asked &a) const
    {
        const uint32_t size = 1u << std::min(in.call.index_format, 2u);
        for (uint32_t at = 0; at < a.bytes; at += size) {
            uint32_t index = 0;
            std::memcpy(&index, a.is.data() + at, size);
            if (int64_t(index) + int32_t(in.call.base_vertex) > gathered_last_) {
                return false;
            }
        }
        return true;
    }
    /*
     * DrawInput::replaced, of draw @in of the vertices @call names. What a render pass must have loaded is what its
     * first draw leaves of a target or reads of it; all of a target is left out of the load (MetalRenderer::
     * replaced_attachments) only where all of this holds, in the renderer or here:
     *  - the draw is the first of its pass;
     *  - its area is the whole target (covers_area): one triangle, or the two halves of a rectangle with their diagonal
     *    truly in common, holds every pixel's centre with a margin; no culled face, no clip distances, nothing clipped
     *    in depth; viewport, its extents, scissor, surface clip, and every other target bound as large; no window
     *    rectangles, stipple, lines or points; one instance, no predicate, nothing captured;
     *  - every fragment is written: no discard, alpha test, alpha to coverage, sample masks, coverage of any kind;
     *    depth tested ALWAYS or not at all, no stencil test nor depth bounds;
     *  - one sample, one layer: neither a program that selects layers nor a layered pass (its array has the others);
     *  - all of the pixel is written (replaces_color): an output of the program's for each component the format has, the
     *    colour mask all of them, no blending, logic operation or blend microcode; of depth, tested and written. Stencil
     *    is always loaded;
     *  - it reads the target neither as a texture, not even as the copy made of it before, nor as an image;
     *  - and it is sure to be drawn: its pipeline state is made. (One still compiled might be refused, or left out.)
     * It follows from the commands and memory; where the GPU has yet to bring a vertex or constant to memory it is not
     * sure, and all is loaded. The guest may be writing them too: the draw is given the very bytes the answer comes
     * from (give_asked).
     * Asked, as it costs evaluating the vertices, only of draws to other targets than the draw's before, which begin a
     * pass; one to the same after something else ended theirs loads them.
     * @unloaded: still_unloaded has just said so and given the draw its bytes: they stay the draw's, and are what this
     * goes by too (read_settled). Others now might not cover those targets.
     */
    void find_replaced(DrawInput &in, const DrawCall &call, bool unloaded)
    {
        in.replaced = 0;
        std::array<uint64_t, kNumRenderTargets + 1> to;
        for (uint32_t i = 0; i < kNumRenderTargets; i++) {
            to[i] = in.targets[i].id;
        }
        to[kNumRenderTargets] = in.depth_target.key;
        if (to == std::exchange(drawn_to_, to) || !setting_level(SET_SKIP_LOADS) || !in.pipeline->position.known ||
            call.count > 6 || call.args_ticket || in.stream_out) {
            return;
        }
        uint32_t replaced = 0;
        const auto add = [&](uint32_t target, uint32_t width, uint32_t height) {
            if (!replaced) {
                in.replaced_width = width;
                in.replaced_height = height;
            }
            if (width == in.replaced_width && height == in.replaced_height) {
                replaced |= 1u << target;
            }
        };
        for (uint32_t i = 0; i < kNumRenderTargets; i++) {
            if (in.targets[i].id && replaces_color(in, i)) {
                add(i, in.targets[i].width, in.targets[i].height);
            }
        }
        if (in.depth_target.key && reg(kDepthTestEnableReg) && reg(kDepthWriteEnableReg)) {
            add(kNumRenderTargets, in.depth_target.width, in.depth_target.height);
        }
        if (std::any_of(in.images.begin(), in.images.end(), [](auto &image) { return image.any_target() != 0; })) {
            return;
        }
        for (const TextureData &t : in.textures) {
            const auto reads = [&t](uint64_t id) {
                return t.target == id || t.depth_target == id ||
                       std::find(t.parts.begin(), t.parts.end(), id) != t.parts.end() ||
                       std::find(t.depth_layers.begin(), t.depth_layers.end(), id) != t.depth_layers.end();
            };
            for (uint32_t m = replaced; m; m &= m - 1) {
                const uint32_t i = uint32_t(__builtin_ctz(m));
                if (reads(to[i])) {
                    replaced &= ~(1u << i);
                }
            }
        }
        if (!unloaded) {
            asked_.clear();
        }
        if (replaced && covers_area(in, call, in.replaced_width, in.replaced_height) && give_asked(in)) {
            in.replaced = replaced;
        }
    }
    std::array<uint64_t, kNumRenderTargets + 1> drawn_to_{}; /* the draw before's targets (ids; the depth buffer's key) */
    /*
     * Memory as the draw reads it, noted (asked_); not if a write of the GPU's there is still to land (to wait for it
     * costs more). The same bytes asked again are what they were, should the guest be writing them.
     */
    bool read_settled(Asked::Of of, uint32_t slot, uint64_t va, void *to, uint32_t bytes)
    {
        for (const Asked &a : asked_) {
            if (a.va == va && a.bytes == bytes && a.of == of && a.slot == slot) {
                std::memcpy(to, a.is.data(), bytes);
                return true;
            }
        }
        GpuMemory &memory = channel_.memory();
        RenderTargetCache &targets = channel_.core().targets();
        if (targets.writes_pending(memory, va, bytes) || targets.newer_than_memory(memory, va, bytes) ||
            !memory.read(va, to, bytes)) {
            return false;
        }
        Asked &a = asked_.emplace_back(Asked{ of, slot, bytes, va, {} });
        std::memcpy(a.is.data(), to, bytes);
        return true;
    }
    /* The numbers of the vertices of @call (of 6 at most), as gather_indices has them; false if it restarts at one. */
    bool vertex_numbers(const DrawCall &call, uint32_t *numbers)
    {
        const uint32_t n = call.count;
        const bool restarts = reg(kPrimitiveRestartEnable) & 1;
        const uint32_t restart = reg(kPrimitiveRestartIndex);
        if (!call.indexed) {
            for (uint32_t k = 0; k < n; k++) {
                numbers[k] = call.first + k;
                if (restarts && (reg(kPrimitiveRestartWithArrays) & 1) && numbers[k] == restart) {
                    return false;
                }
            }
            return true;
        }
        uint8_t bytes[6 * 4];
        uint32_t size = 4;
        if (!call.inline_indices.empty()) {
            if (call.inline_indices.size() != n) {
                return false;
            }
            std::memcpy(bytes, call.inline_indices.data(), n * 4);
        } else {
            size = 1u << std::min(call.index_format, 2u);
            if (!read_settled(Asked::kIndices, 0, call.index_address + uint64_t(call.first) * size, bytes, n * size)) {
                return false;
            }
        }
        for (uint32_t k = 0; k < n; k++) {
            uint32_t number = 0;
            std::memcpy(&number, bytes + k * size, size);
            if (restarts && number == restart) {
                return false;
            }
            numbers[k] = number + call.base_vertex;
        }
        return true;
    }
    /* The word at @offset of the vertex program's constant buffer @slot. */
    bool uniform(uint32_t slot, uint32_t offset, float &out)
    {
        if (slot >= kNumConstBuffers) {
            return false;
        }
        const ConstBufferBinding &b = const_buffers_[0][slot];
        return b.address && uint64_t(offset) + 4 <= b.size &&
               read_settled(Asked::kUniform, slot, b.address + offset, &out, sizeof(out));
    }
    /* Component @component of vertex @number's attribute @attribute, if of floats, fetched per vertex, in its stream. */
    bool vertex_component(uint32_t attribute, uint32_t component, uint32_t number, float &out)
    {
        const uint32_t format = reg(kVertexAttribFormat0 + attribute), j = format & 0x1f;
        const uint32_t kind = (format >> 21) & 0x3f;
        const uint32_t wide = kind == 0x01 ? 4 : kind == 0x02 ? 3 : kind == 0x04 ? 2 : kind == 0x12 ? 1 : 0;
        const uint32_t half = kind == 0x03 ? 4 : kind == 0x05 ? 3 : kind == 0x0f ? 2 : kind == 0x1b ? 1 : 0;
        if ((format & (1u << 6)) || j >= kNumVertexStreams || ((format >> 27) & 7) != 7 || (format >> 31) ||
            component >= wide + half) {
            return false;
        }
        const uint32_t config = reg(kVertexStream0 + 4 * j);
        const uint64_t start = reg64(kVertexStream0 + 4 * j + 1), limit = reg64(kVertexStreamLimit0 + 2 * j);
        const uint64_t at = start + uint64_t(number) * (config & 0xfff) + ((format >> 7) & 0x3fff);
        /* (All of it within the limit: fetched as zeros else, fetch_past_limit.) */
        if (!(config & (1u << 12)) || !start || reg(kVertexStreamInstanced0 + j) || at < start ||
            at + attribute_bytes(format) > limit + 1) {
            return false;
        }
        if (wide) {
            return read_settled(Asked::kStream, j, at + 4 * component, &out, sizeof(out));
        }
        __fp16 value;
        if (!read_settled(Asked::kStream, j, at + 2 * component, &value, sizeof(value))) {
            return false;
        }
        out = value;
        return true;
    }

    /*
     * The colour targets draw @in needs, by bit: it writes a component of them (as MetalRenderer::writes_color). Its
     * program reads no others, to blend or for a logic op.
     */
    uint32_t targets_used(const DrawInput &in) const
    {
        if (!in.pipeline) {
            /* DRAW_TEXTURE: its program goes by the texture, gathered after the targets */
            return dual_source_blend(regs()) ? 1u : ~0u;
        }
        uint32_t written = 0;
        for (uint32_t i = 0; i < kNumRenderTargets; i++) {
            const bool masked = !(reg(kColorMask0 + (reg(kColorMaskCommon) ? 0 : i)) & 0x1111);
            written |= uint32_t(!masked) << i;
        }
        return written & in.pipeline->colour_outputs;
    }

    /* The draw's targets: those of layer in.layer. (After begin_draw, once for all of a draw's layers.) */
    void bind_targets(DrawInput &in, uint32_t rt_control)
    {
        Core &core = channel_.core();
        GpuMemory &memory = channel_.memory();
        RenderTargetCache &targets = core.targets();
        unloaded_targets_ = 0;
        /* (Each used now, as touch_dirty would: there and newer than memory while changes() stays.) */
        /*
         * (Its registers unchanged since last looked at: their groups, kUserTargets'; or, changed, as they were then
         * again: a pass's targets set for a clear or copy, then back.)
         */
        const bool regs_changed = take_dirty(kUserTargets) != 0 && !(bound_.valid && bind_regs_same(bound_.regs));
        if (bound_.valid && !regs_changed && !(bound_.left_out && (bound_.left_out & targets_used(in))) &&
            bound_.layer == in.layer && bound_.flushes == memory.flushes() && bound_.presents == targets.presents() &&
            (bound_.changes == targets.changes() || refind_bound(targets))) {
            bool redrawn = bound_.n_at != 0, fresh = false;
            for (uint32_t i = 0; i < bound_.n_at; i++) {
                targets.touch_at(bound_.at[i]);
                redrawn = targets.redrawn_at(bound_.at[i], fresh) && redrawn;
            }
            in.targets = bound_.targets;
            in.depth_target = bound_.depth_target;
            in.into_presented = bound_.into_presented;
            in.into_redrawn = in.into_presented || (redrawn && fresh);
            return;
        }
        bound_.valid = false;
        in.targets = {};
        in.depth_target = {};
        in.into_presented = false;
        bool all_presented = true, any_unloaded = false;
        const uint32_t used = targets_used(in);
        uint32_t left_out = 0; /* targets, by bit (RenderTargetData::left_out) */
        for (uint32_t i = 0; i < std::min(rt_control & 0xf, kNumRenderTargets); i++) {
            const uint32_t base = kRenderTarget0 + ((rt_control >> (4 + 3 * i)) & 7) * 0x10;
            const uint32_t format = reg(base + kRtFormat);
            const uint32_t bpp = rt_format_bytes(format);
            if (!bpp) {
                continue;
            }
            Surface surface = rt_surface(base, in.layer, bpp);
            set_msaa(surface, reg(kAntiAlias));
            if ((rt_control & 0xf) == 1) {
                surface.layer_step.bytes = uint64_t(reg(base + kRtArrayPitch)) * 4;
            }
            RenderTargetData &t = in.targets[i];
            /*
             * One the draw writes nothing of (no output for it, or masked) and does not read: attached, for the pass that
             * draws around this one share, but not if others drawn over its memory would go there for it. A draw that
             * uses it brings it in.
             */
            if (!((used >> i) & 1) && targets.displaces(memory, surface, format)) {
                t = { 0, surface.host_width(), surface.host_height(), true };
                left_out |= 1u << i;
                continue;
            }
            Covering covering{ this, &in, i, surface.host_width(), surface.host_height() };
            bool unloaded = false;
            t.id = targets.acquire_drawn(
                memory, surface, format,
                [](void *ctx) {
                    const Covering &c = *static_cast<const Covering *>(ctx);
                    c.engine->asked_.clear();
                    return c.engine->covers(*c.in, c.in->call, c.target, c.width, c.height);
                },
                &covering, unloaded);
            if (unloaded) {
                any_unloaded = true;
                unloaded_targets_ |= 1u << i;
                unloaded_sizes_[i] = { covering.width, covering.height };
#ifdef SWVM_CHECK_COVER
                /* What the draw leaves of it shows. */
                TargetClear magenta{};
                magenta.x1 = surface.host_width();
                magenta.y1 = surface.host_height();
                magenta.color_mask = 0xf;
                magenta.color[0] = magenta.color[2] = magenta.color[3] = 1.0f;
                std::fill_n(magenta.raw, 4, 0x3f800000u);
                core.clear_target(t.id, magenta);
#endif
            }
            t.width = surface.host_width();
            t.height = surface.host_height();
            if (!t.id) {
                channel_.log_unimp("3d: render target 0x%x at 0x%llx: %s", format,
                                   (unsigned long long)surface.address, targets.failure());
            }
            all_presented = all_presented && t.id && targets.was_presented(memory, surface.address);
            in.into_presented = all_presented;
        }
        if (reg(kZetaEnable)) {
            const uint64_t zaddr = zeta_layer_address(in.layer);
            const uint32_t zfmt = reg(kZeta + 2);
            /* Multisampled: as large as its pixels (the registers count samples), as colour targets. */
            Surface ms;
            set_msaa(ms, reg(kAntiAlias));
            const uint32_t zh = reg(kZetaSize + 1) >> ms.ms_y;
            if (zaddr && zfmt && (reg(kZetaSize) >> ms.ms_x) && zh) {
                const ZetaTarget z = zeta_target(in.layer);
                in.depth_target = { z.key, z.width, zh, zfmt, zeta_row_layout() };
            }
        }
        /* (Each target looked at, though one is not: redrawn counts the frames each is drawn in.) */
        bool redrawn = true, any = false, fresh = false;
        for (uint32_t i = 0; i < std::min(rt_control & 0xf, kNumRenderTargets); i++) {
            const uint32_t base = kRenderTarget0 + ((rt_control >> (4 + 3 * i)) & 7) * 0x10;
            if (rt_format_bytes(reg(base + kRtFormat)) && !in.targets[i].left_out) {
                redrawn = in.targets[i].id && targets.redrawn(in.targets[i].id, fresh) && redrawn;
                any = true;
            }
        }
        if (in.depth_target.key) {
            redrawn = targets.redrawn(in.depth_target.key, fresh) && redrawn;
            any = true;
        }
        /* (Not left out while its shaders compile if it is what fills one of them.) */
        in.into_redrawn = !any_unloaded && (in.into_presented || (any && redrawn && fresh));
        /* Kept if every target is there and newer than memory (and with that, used now once more: harmless). */
        bool keep = true;
        uint32_t n_at = 0;
        std::array<size_t, kNumRenderTargets + 1> at{};
        for (uint32_t i = 0; keep && i < std::min(rt_control & 0xf, kNumRenderTargets); i++) {
            const uint32_t base = kRenderTarget0 + ((rt_control >> (4 + 3 * i)) & 7) * 0x10;
            if (!rt_format_bytes(reg(base + kRtFormat)) || in.targets[i].left_out) {
                continue;
            }
            keep = in.targets[i].id && (at[n_at++] = targets.touch_dirty_at(in.targets[i].id)) != ~size_t(0);
        }
        if (keep && in.depth_target.key) {
            keep = (at[n_at++] = targets.touch_dirty_at(in.depth_target.key)) != ~size_t(0);
        }
        /* (The same id twice, one target bound twice: touched twice, as before.) */
        if (keep) {
            std::array<uint32_t, kNumBindRegs> regs_now;
            bind_regs(regs_now);
            bound_ = { true, in.layer, memory.flushes(), targets.changes(), targets.presents(), regs_now,
                       in.targets, in.depth_target, in.into_presented, left_out, n_at, at };
            for (uint32_t i = 0; i < n_at; i++) {
                bound_.ids[i] = targets.entry_id(at[i]);
                for (const auto &run : targets.phys_at(at[i])) {
                    if (bound_.n_runs == BoundTargets::kMaxRuns) {
                        bound_.n_runs = ~0u;
                    }
                    if (bound_.n_runs == ~0u) {
                        break;
                    }
                    bound_.runs[bound_.n_runs++] = run;
                }
            }
            if (bound_.n_runs == ~0u) {
                bound_.n_runs = 0;
            }
        }
    }

    /*
     * Whether bound_ stands though changes() grew: none over its targets' memory since, and each still there
     * newer than memory (found again by id, where it now is), as Ryujinx's render targets stay bound while nothing
     * over them changes.
     */
    bool refind_bound(RenderTargetCache &targets)
    {
        if (!bound_.n_runs || targets.changed_over({ bound_.runs.data(), bound_.n_runs }, bound_.changes)) {
            return false;
        }
        for (uint32_t i = 0; i < bound_.n_at; i++) {
            const size_t at = targets.touch_dirty_at(bound_.ids[i]);
            if (at == ~size_t(0)) {
                return false;
            }
            bound_.at[i] = at;
        }
        bound_.changes = targets.changes();
        return true;
    }

    /*
     * The layers a draw whose program selects them draws to: those of every target it has (a 3D colour
     * target's slices are not drawn to by layer), as many as the fewest has.
     */
    uint32_t draw_layers(uint32_t rt_control) const
    {
        uint32_t n = kMaxDrawLayers;
        bool any = false;
        for (uint32_t i = 0; i < std::min(rt_control & 0xf, kNumRenderTargets); i++) {
            const uint32_t base = kRenderTarget0 + ((rt_control >> (4 + 3 * i)) & 7) * 0x10;
            if (!rt_format_bytes(reg(base + kRtFormat))) {
                continue;
            }
            /* An array's layers, or a 3D surface's slices (rt_surface). */
            n = std::min(n, std::max(reg(base + kRtDepth) & 0xfffffff, 1u));
            any = true;
        }
        if (reg(kZetaEnable)) {
            /* Its flags (bit 16): not layered, one layer. */
            const uint32_t depth = reg(kZetaSize + 2);
            n = std::min(n, (depth & (1u << 16)) ? 1u : std::max(depth & 0xffff, 1u));
            any = true;
        }
        return any ? n : 1;
    }

    /*
     * The transform feedback buffers enabled, for the draw to write from their write pointers on: as many of
     * their bytes as it could write (each of its vertices, instances and geometry program output vertices, as
     * primitives of 3 vertices each at most), to keep those its vertices do not cover. Or none, if what it writes is
     * known now (place_stream_out).
     */
    void gather_stream_out(DrawInput &in, const GraphicsPipeline &pipeline)
    {
        in.stream_out = true;
        for (uint32_t j = 0; j < in.stream_out_buffers.size(); j++) {
            const uint32_t buffer = kStreamOutBuffer0 + 8 * j, control = kStreamOutControl0 + 4 * j;
            if (!(reg(buffer) & 1)) {
                continue;
            }
            StreamOutData &d = in.stream_out_buffers[j];
            /* Streams past 0: a geometry program's (none without, the buffer left as it is). */
            d.stream = reg(control) & 3;
            d.enabled = true;
            d.stride = reg(control + 2);
            const uint32_t words = std::min(reg(control + 1), 128u);
            d.attributes.resize(words);
            for (uint32_t k = 0; k < words; k++) {
                d.attributes[k] = uint8_t(reg(kStreamOutLayout0 + 32 * j + k / 4) >> (8 * (k % 4)));
            }
            const uint32_t size = reg(buffer + 3), pointer = reg(buffer + 4);
            d.address = (reg64(buffer + 1) & 0xffffffffffull) + pointer;
            d.size = pointer < size && d.stride ? size - pointer : 0;
        }
        if (place_stream_out(in, pipeline)) {
            return;
        }
        uint64_t vertices = uint64_t(in.call.count) * in.call.instance_count * 3;
        if (pipeline.present[2]) {
            vertices *= 64 * 64 * 2; /* tessellated: a patch (of a control point at least) to 64x64 quads */
        }
        if (pipeline.present[3]) {
            vertices *= uint64_t(std::max(pipeline.gs_output_vertices, 1u)) * pipeline.gs_invocations;
        }
        for (StreamOutData &d : in.stream_out_buffers) {
            d.data.resize(size_t(std::min<uint64_t>(d.size, vertices * d.stride)));
            if (d.size && !channel_.memory().read(d.address, d.data.data(), d.data.size())) {
                channel_.log_unimp("3d: transform feedback buffer at 0x%llx", (unsigned long long)d.address);
                d.data.clear();
            }
        }
    }

    /*
     * The transform feedback of a draw whose primitives its call tells (of a vertex program alone): how much of it
     * there is, and where, is known now. So nothing of it need be waited for (DrawInput::stream_out_placed), and the
     * write pointers and counters move on already (even if the renderer then cannot draw it). False: not known (or not
     * whole words, which the renderer's kernel writes).
     */
    bool place_stream_out(DrawInput &in, const GraphicsPipeline &pipeline)
    {
        const Topology t = in.call.topology;
        /* (Predicated: whether it is drawn at all is the GPU's to say.) */
        if (pipeline.present[1] || pipeline.present[2] || pipeline.present[3] || t == Topology::Patches ||
            in.predicate) {
            return false;
        }
        for (const StreamOutData &d : in.stream_out_buffers) {
            if (d.size && (d.address | d.stride) % 4) {
                return false;
            }
        }
        const std::optional<uint64_t> primitives = streamed_primitives(in);
        if (!primitives) {
            return false;
        }
        const uint64_t vertices = t == Topology::Points ? 1
                                  : t == Topology::Lines || t == Topology::LineLoop || t == Topology::LineStrip ||
                                          t == Topology::LinesAdjacency || t == Topology::LineStripAdjacency ? 2 : 3;
        const uint64_t needed = *primitives * in.call.instance_count;
        /* Whole primitives, while every buffer has room for the next. (Streams past 0 are a geometry program's.) */
        uint64_t fit = needed;
        for (const StreamOutData &d : in.stream_out_buffers) {
            if (d.enabled && !d.stream) {
                fit = std::min(fit, d.size ? d.size / (vertices * d.stride) : 0);
            }
        }
        for (StreamOutData &d : in.stream_out_buffers) {
            d.size = d.stream ? 0 : fit * vertices * d.stride;
            if (d.size && !channel_.memory().readable_runs_kept(d.address, d.size)) {
                channel_.log_unimp("3d: transform feedback buffer at 0x%llx", (unsigned long long)d.address);
                fit = 0;
            }
        }
        in.stream_out_placed = true;
        if (!fit) { /* (a draw like any other then) */
            in.stream_out_buffers = {};
            in.stream_out = false;
        }
        for (uint32_t j = 0; j < in.stream_out_buffers.size(); j++) {
            const uint32_t pointer = kStreamOutBuffer0 + 8 * j + 4;
            if (in.stream_out_buffers[j].size) {
                set_reg(pointer, reg(pointer) + uint32_t(in.stream_out_buffers[j].size));
            }
        }
        count_streamed(0, fit, needed);
        return true;
    }

    /*
     * The primitives an instance of a draw has streamed out: as the renderer assembles them (assemble_primitives),
     * quads and polygons as their triangles. None: it takes indices to tell that cannot be read.
     */
    std::optional<uint64_t> streamed_primitives(const DrawInput &in)
    {
        const DrawCall &call = in.call;
        const auto of = [&](uint64_t n) {
            switch (call.topology) {
            case Topology::Quads: return n / 4 * 2;
            case Topology::QuadStrip:
            case Topology::Polygon: return n >= 3 ? n - 2 : 0;
            default: return primitives_of(call.topology, n, 0);
            }
        };
        if (!call.indexed || !(reg(kPrimitiveRestartEnable) & 1)) {
            return of(call.count);
        }
        ReadBytes read;
        if (in.indices.empty()) { /* (in a buffer region) */
            read.resize(in.index_size);
            if (!channel_.memory().read(kept_index_address_, read.data(), read.size())) {
                return std::nullopt;
            }
        }
        const ReadBytes &indices = in.indices.empty() ? read : in.indices;
        const uint32_t size = 1u << std::min(call.index_format, 2u), restart = reg(kPrimitiveRestartIndex);
        uint64_t primitives = 0, run = 0;
        for (size_t at = 0; at + size <= indices.size(); at += size) {
            uint32_t index = 0;
            std::memcpy(&index, &indices[at], size);
            if (index == restart) {
                primitives += of(run);
                run = 0;
            } else {
                run++;
            }
        }
        return primitives + of(run);
    }

    void count_streamed(uint32_t stream, uint64_t primitives, uint64_t needed)
    {
        stream_out_primitives_[stream] += primitives;
        stream_out_needed_[stream] += needed;
        stream_out_total_lost_ += needed - primitives;
    }

    /* What the draw wrote to them, to memory: their write pointers past it. */
    void write_stream_out(const DrawInput &in)
    {
        for (uint32_t j = 0; j < in.stream_out_buffers.size(); j++) {
            const StreamOutData &d = in.stream_out_buffers[j];
            if (!d.enabled || !d.written) {
                continue;
            }
            const uint32_t pointer = kStreamOutBuffer0 + 8 * j + 4;
            channel_.memory().write(d.address, d.data.data(), d.written);
            set_reg(pointer, reg(pointer) + uint32_t(d.written));
        }
        for (uint32_t s = 0; s < 4; s++) {
            count_streamed(s, in.stream_out_primitives[s], in.stream_out_needed[s]);
        }
    }

    /*
     * The pipeline statistics the draw's call tells (as the class's reports count them, before culling):
     * vertices and primitives the data assembler made, vertex program invocations (one a vertex), patches
     * (tessellation init program invocations), geometry program invocations (its invocations a primitive in).
     */
    enum Statistic { kDaVertices, kDaPrimitives, kVsInvocations, kTiInvocations, kGsInvocations, kNumStatistics };
    static int statistic_of_clear(uint32_t type)
    {
        switch (type) {
        case 0x12: return kDaVertices;
        case 0x13: return kDaPrimitives;
        case 0x15: return kVsInvocations;
        case 0x16: return kTiInvocations;
        case 0x1a: return kGsInvocations;
        default: return -1;
        }
    }
    /*
     * The counters the renderer counts (Counter), by report type and by CLEAR_REPORT_VALUE type: VTG_PRIMITIVES_
     * OUT; CLIPPER_INVOCATIONS, and as it CLIPPER_PRIMITIVES_GENERATED (on the console what clipping makes of
     * them: DIFFERENCES.md); TS_INVOCATIONS, TS_ and GS_PRIMITIVES_GENERATED,
     * PS_INVOCATIONS, ZCULL_STATS0.
     */
    static int counter_of_report(uint32_t type)
    {
        switch (type) {
        case 0x12: return int(Counter::kPrimitivesOut);
        case 0x0f: case 0x11: return int(Counter::kClipperPrimitives);
        case 0x1d: return int(Counter::kTessInvocations);
        case 0x1f: return int(Counter::kTessPrimitives);
        case 0x09: return int(Counter::kGeometryPrimitives);
        case 0x13: return int(Counter::kFragmentInvocations);
        case 0x0a: return int(Counter::kZcullTiles);
        default: return -1;
        }
    }
    static int counter_of_clear(uint32_t type)
    {
        switch (type) {
        case 0x1f: return int(Counter::kPrimitivesOut);
        case 0x1c: case 0x1d: return int(Counter::kClipperPrimitives);
        case 0x17: return int(Counter::kTessInvocations);
        case 0x18: return int(Counter::kTessPrimitives);
        case 0x1b: return int(Counter::kGeometryPrimitives);
        case 0x1e: return int(Counter::kFragmentInvocations);
        case 0x02: return int(Counter::kZcullTiles); /* (ZCULL_STATS: all four; 1-3 are always 0) */
        default: return -1;
        }
    }
    static uint64_t primitives_of(Topology t, uint64_t n, uint32_t patch)
    {
        switch (t) {
        case Topology::Points: return n;
        case Topology::Lines: return n / 2;
        case Topology::LineLoop: return n >= 2 ? n : 0;
        case Topology::LineStrip: return n >= 2 ? n - 1 : 0;
        case Topology::Triangles: return n / 3;
        case Topology::TriangleStrip:
        case Topology::TriangleFan: return n >= 3 ? n - 2 : 0;
        case Topology::Quads: return n / 4;
        case Topology::QuadStrip: return n >= 4 ? (n - 2) / 2 : 0;
        case Topology::Polygon: return n >= 3 ? 1 : 0;
        case Topology::LinesAdjacency: return n / 4;
        case Topology::LineStripAdjacency: return n >= 4 ? n - 3 : 0;
        case Topology::TrianglesAdjacency: return n / 6;
        case Topology::TriangleStripAdjacency: return n >= 6 ? (n - 4) / 2 : 0;
        case Topology::Patches: return patch ? n / patch : 0;
        }
        return 0;
    }
    /* Of a draw made with @predicate (if not 0): added once it is known to hold (settle_statistics). */
    void count_statistics(const DrawCall &call, const GraphicsPipeline &pipeline, uint64_t predicate)
    {
        if (call.args_ticket) {
            return; /* (none of these asked for so far: draw_arrays_indirect) */
        }
        const uint64_t vertices = uint64_t(call.count) * call.instance_count;
        const uint64_t primitives =
            primitives_of(call.topology, call.count, reg(kPatchVertices)) * call.instance_count;
        std::array<uint64_t, kNumStatistics> add{};
        add[kDaVertices] = vertices;
        add[kDaPrimitives] = primitives;
        add[kVsInvocations] = vertices;
        if (pipeline.present[1] || pipeline.present[2]) {
            add[kTiInvocations] = primitives;
        }
        if (pipeline.present[3] && !pipeline.present[2]) {
            add[kGsInvocations] = primitives * pipeline.gs_invocations;
        }
        if (predicate) {
            predicated_statistics_.push_back({ predicate, add });
            if (predicated_statistics_.size() >= kMaxPredicatedStatistics) {
                settle_statistics();
            }
            return;
        }
        for (int s = 0; s < kNumStatistics; s++) {
            statistics_[s] += add[s];
        }
    }

    /* The statistics of the predicated draws, of those drawn: waited for. */
    void settle_statistics()
    {
        statistics_used_ = true;
        for (const auto &[predicate, add] : predicated_statistics_) {
            if (channel_.core().predicate_value(predicate)) {
                for (int s = 0; s < kNumStatistics; s++) {
                    statistics_[s] += add[s];
                }
            }
        }
        predicated_statistics_.clear();
    }

    /*
     * The draw's vertex streams as a numbered set (DrawInput::streams_id): a new number when they are not as
     * the last draw's; none sent if the set is the one last handed over (Core::sets_sent).
     */
    void stream_set(DrawInput &in)
    {
        bool plain = true, same = in.streams_touched == last_touched_;
        for (uint32_t t = in.streams_touched; t; t &= t - 1) {
            const uint32_t j = __builtin_ctz(t);
            const VertexStreamData &d = in.streams[j];
            plain = plain && d.data.empty() && d.pieces.empty() && !d.read_ticket && !d.fetch && d.zero.empty();
            const StreamKey k{ d.size, d.region, d.region_offset, d.stride, d.divisor, d.enabled };
            /* (As far as this draw reads too: the renderer keeps what it is sent as read.) */
            same = same && last_streams_[j] == k && (!last_used_[j] || (d.used && d.used <= last_used_[j]));
        }
        if (!same) {
            for (uint32_t t = in.streams_touched; t; t &= t - 1) {
                const uint32_t j = __builtin_ctz(t);
                const VertexStreamData &d = in.streams[j];
                last_streams_[j] = { d.size, d.region, d.region_offset, d.stride, d.divisor, d.enabled };
                last_used_[j] = d.used;
            }
        }
        last_touched_ = in.streams_touched;
        if (!plain) {
            streams_id_ = 0;
            return;
        }
        if (!same || !streams_id_) {
            streams_id_ = channel_.core().new_set_id();
        }
        in.streams_id = streams_id_;
        if (channel_.core().sets_sent(in.regs).streams == streams_id_) {
            for (uint32_t t = in.streams_touched; t; t &= t - 1) {
                VertexStreamData &d = in.streams[__builtin_ctz(t)];
                ReadBytes data = std::move(d.data);
                d = VertexStreamData{};
                d.data = std::move(data);
            }
            in.streams_touched = 0;
            in.streams_same = true;
        }
    }

    /* The draw's constant buffer ranges as a numbered set (DrawInput::uniforms_id), as stream_set. */
    void uniform_set(DrawInput &in)
    {
        bool plain = true;
        for (const ShaderResources::UniformRange &u : in.uniform_ranges) {
            plain = plain && u.region != ShaderResources::kUniformInline;
        }
        const bool same = plain && uniforms_id_ && in.uniform_ranges.size() == last_uniforms_.size() &&
                          std::equal(in.uniform_ranges.begin(), in.uniform_ranges.end(), last_uniforms_.begin(),
                                     [](const auto &a, const auto &b) {
                                         return a.region == b.region && a.offset == b.offset && a.size == b.size &&
                                                a.padded == b.padded;
                                     });
        if (!plain) {
            uniforms_id_ = 0;
            return;
        }
        if (!same) {
            last_uniforms_ = in.uniform_ranges;
            uniforms_id_ = channel_.core().new_set_id();
        }
        in.uniforms_id = uniforms_id_;
        if (channel_.core().sets_sent(in.regs).uniforms == uniforms_id_) {
            in.uniform_ranges.clear();
            in.uniforms_same = true;
        }
    }

    bool gather_indices(DrawInput &in)
    {
        DrawCall &call = in.call;
        in.index_region = 0;
        /*
         * Primitive restart of a draw without indices (SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY): at the vertex whose
         * number (first + k) is the restart index (measured, tools/gputest raster_probe). Drawn with those numbers
         * as its indices.
         */
        if (!call.indexed && (reg(kPrimitiveRestartWithArrays) & 1) && (reg(kPrimitiveRestartEnable) & 1) &&
            reg(kPrimitiveRestartIndex) - call.first < call.count) {
            call.inline_indices.resize(call.count);
            for (uint32_t k = 0; k < call.count; k++) {
                call.inline_indices[k] = call.first + k;
            }
            call.indexed = true;
            call.first = 0;
            call.base_vertex = 0;
        }
        if (!call.indexed) {
            return true;
        }
        if (!call.inline_indices.empty()) {
            in.indices.resize(call.inline_indices.size() * 4);
            std::memcpy(in.indices.data(), call.inline_indices.data(), in.indices.size());
            call.index_format = kIndexU32;
            call.count = call.inline_indices.size();
        } else {
            const uint32_t size = 1u << std::min(call.index_format, 2u);
            const uint64_t address = call.index_address + uint64_t(call.first) * size;
            const uint64_t bytes = uint64_t(call.count) * size;
            /*
             * From the buffer cache (BufferRegions::bind), as Ryujinx binds an index buffer. 8-bit ones the renderer
             * widens each draw: always read. With writes pending over them, read (waiting for them to land).
             */
            kept_index_address_ = address;
            uint32_t offset;
            if (call.index_format != 0 && bytes && bytes <= kMaxIndexBytes &&
                (buffer_regions_.bound(index_bound_, address, bytes, in.index_region, offset, in.index_seq) ||
                 !channel_.core().targets().writes_pending(channel_.memory(), address, bytes))) {
                if (!in.index_region) {
                    buffer_regions_.bind(in, index_bound_, address, bytes, in.index_region, offset, in.index_seq);
                }
                in.index_offset = offset;
                in.index_size = uint32_t(bytes);
                in.indices.clear();
                call.first = 0;
                return true;
            }
            if (bytes && bytes <= kMaxIndexBytes && claim_indices(in, address, bytes)) {
                call.first = 0;
                return true;
            }
            in.indices.resize(bytes);
            if (!channel_.memory().read(address, in.indices.data(), in.indices.size())) {
                channel_.log_unimp("3d: cannot read index buffer at 0x%llx",
                                   (unsigned long long)call.index_address);
                return false;
            }
        }
        call.first = 0;
        return true;
    }

    /*
     * The draw's indices, @bytes at @address, if a pending write has them all: taken from there on the renderer, not
     * waited for. Which is the most is not known, so all vertices past the streams' limits are drawn as the first of
     * them (DrawCall::indices_most): all their attributes read zeros (fetch_past_limit), so they are one and the same
     * to a program that does not load their numbers. The streams are then copied to there: not if that is much.
     */
    bool claim_indices(DrawInput &in, uint64_t address, uint64_t bytes)
    {
        constexpr uint64_t kMostCopied = 4u << 20;
        DrawCall &call = in.call;
        const uint32_t format = std::min(call.index_format, 2u);
        uint64_t offset;
        size_t index;
        uint64_t ticket;
        /* (Nothing that needs the indices on the CPU: as lists with restarts do, which Metal has in strips alone.) */
        if (!drawn_plainly(in) || (reg(kStreamOutputEnable) & 1) || channel_.core().primitives_counted() ||
            ((reg(kPrimitiveRestartEnable) & 1) && call.topology != Topology::LineStrip &&
             call.topology != Topology::TriangleStrip) ||
            (call.topology > Topology::Lines && call.topology != Topology::LineStrip &&
                             call.topology != Topology::Triangles && call.topology != Topology::TriangleStrip) ||
            address % (1u << format) || (format != 2 && int32_t(call.base_vertex) < 0) ||
            !channel_.core().targets().read_over(channel_.memory(), address, bytes, ticket, index, offset)) {
            return false;
        }
        if (take_dirty(kUserStreams)) {
            decode_stream_regs();
        }
        uint64_t past = 0, first_past = UINT64_MAX; /* the first vertex past them all, and past one */
        uint32_t stride_of[kNumVertexStreams] = {};
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t attribute = reg(kVertexAttribFormat0 + i), bytes_of = attribute_bytes(attribute);
            if ((attribute & (1u << 6)) || (attribute & 0x1f) >= kNumVertexStreams || !bytes_of) {
                continue;
            }
            const StreamRegs::Stream &s = stream_regs_.streams[attribute & 0x1f];
            const uint32_t stride = s.config & 0xfff, end = ((attribute >> 7) & 0x3fff) + bytes_of;
            if (!(s.config & (1u << 12)) || !s.address || s.limit < s.address || s.instanced || !stride) {
                continue; /* (every vertex's the same) */
            }
            const uint64_t size = std::min(s.limit - s.address + 1, kMaxStreamSize);
            const uint64_t has = size < end ? 0 : (size - end) / stride + 1;
            past = std::max(past, has);
            first_past = std::min(first_past, has);
            stride_of[attribute & 0x1f] = stride;
        }
        const uint32_t step = std::accumulate(std::begin(stride_of), std::end(stride_of), 0u);
        /* The last vertex the indices can name (those of 32 bits, the base vertex added, any: one below 0 is past). */
        const uint64_t reach = format == 2 ? UINT32_MAX - 1 : (0x100u << 8 * format) - 1 + uint64_t(call.base_vertex);
        const bool passes = step && past <= reach;
        const uint64_t most = passes ? past : reach;
        if ((passes && in.pipeline->info[0].loads[Shader::IR::Attribute::VertexId]) ||
            (first_past <= most && (most + 1) * step > kMostCopied)) {
            return false;
        }
        if (!channel_.core().claim_read(ticket, index, offset, bytes, false)) {
            return false;
        }
        call.indices_ticket = ticket;
        call.indices_index = index;
        call.indices_offset = offset;
        call.indices_most = uint32_t(most);
        return true;
    }

    /* The bytes an attribute of vertex attribute format @format takes (Ryujinx's VertexAttributeFormat); 0 if
       not known. */
    static uint32_t attribute_bytes(uint32_t format)
    {
        switch ((format >> 21) & 0x3f) {
        case 0x01:
            return 16;
        case 0x02:
            return 12;
        case 0x03:
        case 0x04:
            return 8;
        case 0x05:
            return 6;
        case 0x0a:
        case 0x0f:
        case 0x12:
        case 0x2f:
        case 0x30:
        case 0x31:
        case 0x33:
            return 4;
        case 0x13:
            return 3;
        case 0x18:
        case 0x1b:
        case 0x32:
            return 2;
        case 0x1d:
        case 0x34:
            return 1;
        default:
            return 0;
        }
    }

    /* @most, of @in's indices, kept with their binding too, and with what the range's next binding is copied from. */
    void keep_most(const IndexMost &most, const DrawInput &in)
    {
        index_bound_.most = { most, kept_index_address_, in.index_size, in.call.index_format };
        if (index_bound_.address != kept_index_address_ || index_bound_.size != in.index_size) {
            return; /* (within a longer range bound) */
        }
        if (BufferBound *any = buffer_regions_.last_bound(kept_index_address_, in.index_size)) {
            any->most = index_bound_.most;
        }
    }

    /* The last vertex the draw fetches per vertex (an index plus the base vertex; not the restart index), or
       -1 if none. */
    int64_t last_vertex(const DrawInput &in)
    {
        const DrawCall &call = in.call;
        if (!call.indexed) {
            return call.count ? int64_t(call.first) + call.count - 1 : -1;
        }
        if (call.indices_ticket) {
            return call.indices_most;
        }
        const bool restart = reg(kPrimitiveRestartEnable) & 1;
        const uint32_t restart_index = reg(kPrimitiveRestartIndex);
        /*
         * Indices from the buffer cache (DrawInput::index_region), none sent: their most remembered, as of
         * their write_seq and the restart state; else read once to find it.
         */
        const ReadBytes *indices = &in.indices;
        IndexMost *most = nullptr;
        IndexBoundMost &bound = index_bound_.most; /* (first: no key to find, no map to look in) */
        uint64_t most_key = 0;
        if (in.indices.empty() && in.index_region) {
            const auto holds = [&](const IndexMost &m) {
                return m.known && in.index_seq && m.seq == in.index_seq && m.restart == restart &&
                       m.restart_index == restart_index;
            };
            const auto from = [&](const IndexMost &m) {
                return m.any ? int64_t(m.most) + int32_t(call.base_vertex) : -1;
            };
            if (holds(bound) && bound.address == kept_index_address_ && bound.size == in.index_size &&
                bound.format == call.index_format) {
                return from(bound);
            }
            /* (And where it is: other memory mapped there since may have the same write_seq.) */
            most_key = channel_.memory().place_key(kept_index_address_, in.index_size, 0) ^
                       kept_index_address_ * 0x9E3779B97F4A7C15ull ^ in.index_size ^ uint64_t(call.index_format) << 62;
            most = &index_most_[most_key];
            if (holds(*most)) {
                keep_most(*most, in);
                return from(*most);
            }
            const uint32_t size = 1u << std::min(call.index_format, 2u);
            kept_indices_.resize(size_t(call.count) * size);
            if (!channel_.memory().read(kept_index_address_, kept_indices_.data(), kept_indices_.size())) {
                kept_indices_.clear();
            }
            indices = &kept_indices_;
            if (index_most_.size() > kMaxIndexMost) {
                index_most_.clear();
                most = &index_most_[most_key];
            }
        }
        int64_t last = -1;
        /* (Branch free, so that it vectorizes: a draw's indices are scanned each draw. Only restart indices: 0.) */
        auto scan = [&](auto type) {
            using T = decltype(type);
            const size_t n = indices->size() / sizeof(T);
            const T *p = reinterpret_cast<const T *>(indices->data());
            T m = 0;
            const T r = T(restart_index);
            /* (One that does not fit the indices' type is none of them: 0xff is drawn with a restart at 0xffffffff.) */
            if (restart && r == restart_index) {
                for (size_t i = 0; i < n; i++) {
                    m = std::max(m, T(p[i] == r ? 0 : p[i]));
                }
            } else {
                for (size_t i = 0; i < n; i++) {
                    m = std::max(m, p[i]);
                }
            }
            if (n) {
                last = int64_t(m) + int32_t(call.base_vertex);
            }
            if (most) {
                *most = { in.index_seq, restart_index, uint32_t(m), restart, n != 0, true };
                keep_most(*most, in);
            }
        };
        if (call.index_format == 0) {
            scan(uint8_t{});
        } else if (call.index_format == 1) {
            scan(uint16_t{});
        } else {
            scan(uint32_t{});
        }
        return last;
    }

    /* Whether the draw's fetches of stream @j (@size bytes before its limit, @stride; its attributes ending at
       @end in a vertex) may go past the limit. */
    bool reaches_past(const DrawInput &in, uint32_t j, uint64_t size, uint32_t stride, uint32_t end,
                      int64_t &last_vertex_)
    {
        if (end <= size && !stride) {
            return false;
        }
        int64_t last = 0;
        if (stride && stream_regs_.streams[j].instanced) {
            last = int64_t(in.call.base_instance) + int64_t(in.call.instance_count) - 1;
        } else if (stride) {
            /* Indices too small to reach the limit: not scanned. */
            if (in.call.indexed && in.call.index_format < 2) {
                const int64_t most = (in.call.index_format ? 0xffff : 0xff) + int64_t(int32_t(in.call.base_vertex));
                if (most < 0 || uint64_t(most) * stride + end <= size) {
                    return false;
                }
            }
            if (last_vertex_ == INT64_MIN) {
                last_vertex_ = last_vertex(in);
            }
            last = last_vertex_;
        }
        return last >= 0 && uint64_t(last) * stride + end > size;
    }

    /*
     * Where the draw's fetches of stream @j (of @size bytes before its limit, @stride) go past the limit: the
     * bytes they reach into @d.fetch (0 if none do), and the ranges of attributes the limit cuts into @d.zero. As the
     * console (gputest's vertex_probe.py): an attribute with any byte past the limit reads as zero bytes, the rest of
     * its vertex regardless. (Attributes overlapping one the limit cuts read those bytes as zero too.)
     */
    void fetch_past_limit(const DrawInput &in, uint32_t j, uint64_t size, uint32_t stride, int64_t &last_vertex_,
                          VertexStreamData &d)
    {
        constexpr uint64_t kMaxFetch = 64ull << 20;
        d.fetch = 0;
        d.zero.clear();
        const bool instanced = stream_regs_.streams[j].instanced;
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t format = reg(kVertexAttribFormat0 + i);
            const uint32_t bytes = attribute_bytes(format);
            if ((format & (1u << 6)) || (format & 0x1f) != j || !bytes) {
                continue;
            }
            const uint64_t offset = (format >> 7) & 0x3fff;
            int64_t last = 0;
            if (stride && instanced) {
                last = int64_t(in.call.base_instance) + int64_t(in.call.instance_count) - 1;
            } else if (stride) {
                /* Indices too small to reach the limit: not scanned. */
                if (in.call.indexed && in.call.index_format < 2) {
                    const int64_t most = (in.call.index_format ? 0xffff : 0xff) + int64_t(int32_t(in.call.base_vertex));
                    if (most < 0 || uint64_t(most) * stride + offset + bytes <= size) {
                        continue;
                    }
                }
                if (last_vertex_ == INT64_MIN) {
                    last_vertex_ = last_vertex(in);
                }
                last = last_vertex_;
            }
            if (last < 0 || uint64_t(last) * stride + offset + bytes <= size) {
                continue;
            }
            const uint64_t reach = uint64_t(last) * stride + offset + bytes;
            if (reach > kMaxFetch) {
                channel_.log_unimp("3d: vertex fetches 0x%llx bytes into a stream (taken as 64 MiB)",
                                   (unsigned long long)reach);
            }
            d.fetch = std::max(d.fetch, std::min(reach, kMaxFetch));
            /* The one vertex whose attribute starts before the limit and ends past it, if the draw fetches it. */
            if (offset < size) {
                const uint64_t v = stride ? (size - offset - 1) / stride : 0;
                const uint64_t from = v * stride + offset;
                if (from + bytes > size && v <= uint64_t(last)) {
                    d.zero.push_back({ uint32_t(from), uint32_t(size) });
                }
            }
        }
    }

    bool gather_vertex_streams(DrawInput &in)
    {
        int64_t last_vertex_ = INT64_MIN; /* last_vertex, once a stream needs it */
        /* The streams' registers, decoded again only when their group changed (StreamRegs). */
        if (take_dirty(kUserStreams)) {
            decode_stream_regs();
        }
        /* Where each stream's attributes end in a vertex (0: none fetched): for fetches past the limit. */
        const uint32_t *const attribute_end = stream_regs_.attribute_end;
        /*
         * The streams an attribute fetches from (the renderer binds those only). The others are not read (nothing
         * draws from them; as kept, Ryujinx's bindings of them cost nothing while their memory is unwritten).
         */
        for (uint32_t m = stream_regs_.fetched; m; m &= m - 1) {
            const uint32_t j = __builtin_ctz(m);
            const StreamRegs::Stream &sr = stream_regs_.streams[j];
            const uint32_t config = sr.config;
            const uint64_t address = sr.address;
            const uint64_t limit = sr.limit;
            if (!(config & (1u << 12)) || !address || limit < address) {
                continue;
            }
            VertexStreamData &d = in.streams[j];
            in.streams_touched |= 1u << j;
            uint64_t size = std::min(limit - address + 1, kMaxStreamSize);
            d.size = size;
            /* Fetches past the limit: drawn from a copy of its own, padded (the renderer's stream_slice). */
            d.fetch = 0;
            d.zero.clear();
            if (attribute_end[j] && reaches_past(in, j, size, config & 0xfff, attribute_end[j], last_vertex_)) {
                fetch_past_limit(in, j, size, config & 0xfff, last_vertex_, d);
            }
            const bool past = d.fetch || !d.zero.empty();
            d.used = 0;
            /*
             * Only the vertices the draw fetches, as Ryujinx bounds a draw's vertex buffer (by its vertex count,
             * or its indices' range): the limit may span far more (a 64 MiB ring a draw takes a few vertices of),
             * and reading, keeping or writing back targets over all of it each draw costs that much. Rounded up to
             * 64 KiB, so the draws of a ring share their copy; a reach under that to 4 KiB: draws each a few vertices
             * at a stream address of their own (a ring bound where each draw's vertices start) share nothing, and
             * copying 64 KiB for each cost a game ~2 GB/s.
             */
            if (!past && (config & 0xfff) && attribute_end[j]) {
                int64_t last;
                if (sr.instanced) {
                    last = int64_t(in.call.base_instance) + int64_t(in.call.instance_count) - 1;
                } else {
                    if (last_vertex_ == INT64_MIN) {
                        last_vertex_ = last_vertex(in);
                    }
                    last = last_vertex_;
                }
                const uint64_t reach = last < 0 ? 0 : uint64_t(last) * (config & 0xfff) + attribute_end[j];
                const uint64_t step = reach < 0x10000 ? 0x1000 : 0x10000;
                const uint64_t bound = std::max<uint64_t>((reach + step - 1) & ~(step - 1), 0x1000);
                if (bound < size) {
                    size = bound;
                    d.size = size;
                }
                /* (None reached when none is fetched; indices that could not be read: all of it.) */
                if (last >= 0 || !in.call.indexed || !in.indices.empty() || !kept_indices_.empty()) {
                    d.used = std::max<uint64_t>(std::min(reach, size), 1);
                }
            }
            /*
             * From the buffer cache (BufferRegions::bind), as Ryujinx binds a vertex buffer; bound there before and
             * unchanged since, with no page looked at.
             */
            BufferBound &bound = stream_bound_[j];
            uint64_t seq;
            if (!past && buffer_regions_.bound(bound, address, size, d.region, d.region_offset, seq)) {
                d.enabled = true;
                d.stride = config & 0xfff;
                d.divisor = sr.divisor;
                continue;
            }
            /* All of it written by a dispatch, not yet landed: drawn from what it wrote, without waiting. */
            if (!past && channel_.core().targets().read_over(channel_.memory(), address, size, d.read_ticket,
                                                             d.read_index, d.read_offset)) {
                bound = {};
                d.enabled = true;
                d.stride = config & 0xfff;
                d.divisor = sr.divisor;
                continue;
            }
            /* Partly: memory with what is pending put over it on the renderer, without waiting. */
            uint64_t over_seq;
            if (channel_.core().targets().writes_pending(channel_.memory(), address, size) &&
                channel_.core().targets().over_reads(channel_.memory(), address, size, d.data, d.pieces, over_seq)) {
                bound = {};
                d.enabled = true;
                d.stride = config & 0xfff;
                d.divisor = sr.divisor;
                continue;
            }
            if (!past) {
                buffer_regions_.bind(in, bound, address, size, d.region, d.region_offset, seq);
                d.enabled = true;
                d.stride = config & 0xfff;
                d.divisor = sr.divisor;
                continue;
            }
            d.data.resize(size);
            /*
             * The limit may run past the stream's mapping, and a stream no attribute fetches may be
             * left unmapped: the draw only fetches what it uses. Attributes of an unreadable stream
             * read zero.
             */
            if (!channel_.memory().read(address, d.data.data(), size) &&
                !channel_.memory().read_partial(address, d.data.data(), size)) {
                channel_.log_unimp("3d: vertex stream at 0x%llx unmapped (taken as disabled)",
                                   (unsigned long long)address);
                d.data.clear();
                continue;
            }
            d.enabled = true;
            d.stride = config & 0xfff;
            d.divisor = sr.divisor;
        }
        gathered_last_ = last_vertex_;
        return true;
    }

    /*
     * Whether a pending write a vertex stream is drawn from (VertexStreamData::read_ticket, pieces) has landed since,
     * as what was gathered after the stream looked at its memory: its read is gone, or will be when the draw runs.
     */
    bool stream_landed(const DrawInput &in) const
    {
        const RenderTargetCache &targets = channel_.core().targets();
        for (uint32_t t = in.streams_touched; t; t &= t - 1) {
            const VertexStreamData &d = in.streams[__builtin_ctz(t)];
            if (d.read_ticket && !targets.read_pending(d.read_ticket)) {
                return true;
            }
            for (const Renderer::ReadPiece &p : d.pieces) {
                if (!targets.read_pending(p.ticket)) {
                    return true;
                }
            }
        }
        return false;
    }

    /* The streams again then, as memory and what is pending are now. (Ends: each time, one of those writes landed.) */
    void gather_landed_streams(DrawInput &in)
    {
        while (stream_landed(in)) {
            for (uint32_t t = in.streams_touched; t; t &= t - 1) {
                in.streams[__builtin_ctz(t)] = {};
            }
            in.streams_touched = 0;
            gather_vertex_streams(in);
            stream_set(in);
        }
    }

    /* Where stage @stage's resources are found (ResourceGatherer). */
    ResourceBindings resource_bindings(uint32_t stage) const
    {
        ResourceBindings b;
        b.cbufs = const_buffers_[stage];
        b.tic_address = reg64(kTexHeaderAddress);
        b.tic_limit = reg(kTexHeaderLimit);
        b.tsc_address = reg64(kTexSamplerAddress);
        b.tsc_limit = reg(kTexSamplerLimit);
        b.via_header_index = reg(kSamplerBinding) & 1;
        b.stage = stage;
        return b;
    }

    std::unordered_set<uint64_t> draw_kinds_; /* logged by draw */

    static constexpr size_t kMaxIndexMost = 1 << 16;
    static constexpr uint64_t kMaxIndexBytes = 64ull << 20; /* more: read each draw */
    /* The most index of indices bound from the buffer cache (last_vertex), by their address, size and format. */
    mutable std::unordered_map<uint64_t, IndexMost> index_most_;
    mutable ReadBytes kept_indices_;
    uint64_t kept_index_address_ = 0; /* of the draw's indices (gather_indices) */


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
        /* And by SURFACE_CLIP always, as draws are (measured, raster_probe clear_clip and clear_clip_depth). */
        const uint32_t h = reg(kSurfaceClip), v = reg(kSurfaceClip + 1);
        r.x0 = std::max(r.x0, h & 0xffff);
        r.x1 = std::min(r.x1, (h & 0xffff) + (h >> 16));
        r.y0 = std::max(r.y0, v & 0xffff);
        r.y1 = std::min(r.y1, (v & 0xffff) + (v >> 16));
        return r;
    }

    /*
     * Whether draws and clears are done (conditional rendering), as Ryujinx's ConditionalRendering: the
     * condition never, always, if the 64-bit counter at the address is not 0, or if it and the one 16 bytes past it
     * are equal or not; reading reports not yet written waits for them, as Ryujinx's does without host conditional
     * rendering. The override (the hardware's) renders always or never. With @predicate (draws): while counts it
     * compares are yet to be reported (samples passed, defer_report), a predicate the GPU evaluates
     * (Renderer::make_predicate) into it, the draw then made with it, as Ryujinx's host conditional rendering; else 0.
     */
    bool render_enabled(uint64_t *predicate = nullptr)
    {
        if (predicate) {
            *predicate = 0;
        }
        switch (reg(kRenderEnableOverride) & 3) {
        case 1: return true;
        case 2: return false;
        }
        const uint32_t condition = reg(kRenderEnableC) & 7;
        if (condition <= 1) {
            return condition == 1;
        }
        const uint64_t va = uint64_t(reg(kRenderEnableA) & 0xff) << 32 | reg(kRenderEnableA + 1);
        if (predicate && condition <= 4 && (*predicate = gpu_predicate(condition, va))) {
            return true;
        }
        uint64_t x = 0, y = 0;
        if (!channel_.memory().read(va, &x, sizeof(x)) ||
            (condition != 2 && !channel_.memory().read(va + 16, &y, sizeof(y)))) {
            channel_.log_once("3d: cannot read the render enable counters at 0x%llx", (unsigned long long)va);
            return true;
        }
        switch (condition) {
        case 2: return x != 0;
        case 3: return x == y;
        case 4: return x != y;
        default:
            channel_.log_unimp("3d: render enable condition %u", condition);
            return true;
        }
    }

    /* render_enabled's predicate of @condition of the counters at @va (and @va + 16); 0 if none. */
    uint64_t gpu_predicate(uint32_t condition, uint64_t va)
    {
        Core &core = channel_.core();
        uint64_t tickets[2] = {}, values[2] = {};
        std::optional<uint32_t> payloads[2];
        bool pending = false;
        for (uint32_t k = 0; k < (condition == 2 ? 1u : 2u); k++) {
            switch (core.targets().pending_at(channel_.memory(), va + 16 * k, tickets[k], payloads[k])) {
            case RenderTargetCache::kOther:
                return 0;
            case RenderTargetCache::kReport:
                pending = true;
                break;
            case RenderTargetCache::kNoPending:
                tickets[k] = 0;
                if (!channel_.memory().read(va + 16 * k, &values[k], sizeof(values[k]))) {
                    return 0;
                }
                break;
            }
        }
        return pending ? core.make_predicate(condition, tickets, payloads, values) : 0;
    }

    void clear(uint32_t control)
    {
        if (!render_enabled()) {
            return;
        }
        const bool depth = control & (1u << 0);
        const bool stencil = control & (1u << 1);
        const uint32_t color_mask = (control >> 2) & 0xf;
        const uint32_t rt_index = (control >> 6) & 0xf;
        const uint32_t layer = (control >> 10) & 0xffff;

        const Rect area = clear_area();
        if (area.x0 >= area.x1 || area.y0 >= area.y1) {
            return;
        }
        if (reg(kZcullStats) & 1) {
            /* ZCULL_STATS0: the screen's 8x8 tiles the clear covers (within the surface clip; report_probe zstats). */
            channel_.core().count_counter(Counter::kZcullTiles, uint64_t((area.x1 + 7) / 8 - area.x0 / 8) *
                                                                    ((area.y1 + 7) / 8 - area.y0 / 8));
        }
        if (color_mask) {
            clear_color(rt_index, color_mask, layer, area);
        }
        if (depth || stencil) {
            clear_depth(depth, stencil, area, layer);
        }
    }

    /*
     * DRAW_TEXTURE: a rectangle of the target, filled from a rectangle of a texture (header and sampler of
     * the pool by index), as Ryujinx's DrawTexture: through the draw's state (blending, depth and stencil tests,
     * scissors) with a program of its own, which samples the texture for every color target taking floats. The
     * rectangles' corners: the destination's in 20.12 fixed point pixels (from the bottom with Y negated, its
     * top edge then at y - height), the source's from its x and y, du/dx and dv/dy (32.32) the texels per pixel.
     */
    void draw_texture(bool again = false)
    {
        Core &core = channel_.core();
        if (!core.has_renderer() || !render_enabled()) {
            return;
        }
        const auto fixed = [&](uint32_t m) { return float(int32_t(reg(m))) / 4096.0f; };
        const auto wide = [&](uint32_t m) {
            return float(double(int64_t(uint64_t(reg(m)) | uint64_t(reg(m + 1)) << 32)) / 4294967296.0);
        };
        float dst[4] = { fixed(kDrawTextureDstX), fixed(kDrawTextureDstX + 1), 0, 0 };
        const float width = fixed(kDrawTextureDstX + 2), height = fixed(kDrawTextureDstX + 3);
        if (reg(kYControl) & 1) {
            dst[1] -= height;
        }
        dst[2] = dst[0] + width;
        dst[3] = dst[1] + height;
        const float src_x = fixed(kDrawTextureDstX + 10), src_y = fixed(kDrawTextureDstX + 11);
        const float src[4] = { src_x, src_y, wide(kDrawTextureDstX + 4) * width + src_x,
                               wide(kDrawTextureDstX + 6) * height + src_y };

        const uint32_t rt_control = reg(kRtControl);
        uint32_t float_outputs = 0;
        for (uint32_t i = 0; i < std::min(rt_control & 0xf, kNumRenderTargets); i++) {
            const uint32_t base = kRenderTarget0 + ((rt_control >> (4 + 3 * i)) & 7) * 0x10;
            if (rt_format_bytes(reg(base + kRtFormat)) && target_takes_floats(regs(), i)) {
                float_outputs |= 1u << i;
            }
        }
        if (!float_outputs) {
            return;
        }

        DrawInput in;
        in.regs = &regs();
        in.host_dirty = &dirty_of(kUserHost);
        in.host_groups = &group_ranges(kUserHost);
        in.call.topology = Topology::TriangleStrip;
        in.call.count = 4;
        in.layer = (reg(kRtLayer) & (1u << 16)) ? 0 : reg(kRtLayer) & 0xffff;
        core.targets().begin_draw();
        bind_targets(in, rt_control);

        /* The program's constants: the rectangles, and the viewport its positions are within (the renderer's). */
        float params[12];
        std::copy(dst, dst + 4, params);
        std::copy(src, src + 4, params + 4);
        if (reg(kViewportScaleOffset)) {
            const uint32_t vt = kViewportTransform0;
            const float scale_x = reg_float(vt);
            float scale_y = reg_float(vt + 1);
            if (((reg(vt + 6) >> 4) & 7) == 3) {
                scale_y = -scale_y;
            }
            float y = reg_float(vt + 4) - scale_y, h = scale_y * 2.0f;
            if (h < 0.0f) {
                y += h;
                h = -h;
            }
            params[8] = reg_float(vt + 3) - scale_x;
            params[9] = y;
            params[10] = scale_x != 0.0f ? scale_x * 2.0f : 1.0f;
            params[11] = h != 0.0f ? h : 1.0f;
        } else {
            const uint32_t base = kRenderTarget0 + ((rt_control >> 4) & 7) * 0x10;
            const uint32_t h = reg(kSurfaceClip), v = reg(kSurfaceClip + 1);
            params[8] = params[9] = 0.0f;
            params[10] = float((h >> 16) ? (h & 0xffff) + (h >> 16) : reg(base + kRtWidth));
            params[11] = float((v >> 16) ? (v & 0xffff) + (v >> 16) : reg(base + kRtHeight));
        }
        const uint32_t at = uint32_t(in.uniform_bytes.size());
        in.uniform_ranges.push_back(
            { ShaderResources::kUniformInline, at, uint32_t(sizeof(params)), uint32_t(sizeof(params)) });
        in.uniform_bytes.resize(at + sizeof(params));
        std::memcpy(in.uniform_bytes.data() + at, params, sizeof(params));

        TextureData &t = in.textures.emplace_back();
        t.unit = 0;
        resources_.gather_texture(resource_bindings(4),
                                  uint32_t(Shader::TextureType::Color2D) | ResourceGatherer::kBySize,
                                  reg(kDrawTextureDstX + 9), reg(kDrawTextureDstX + 8), t);
        if (!again && core.targets().widen_outgrown()) {
            draw_texture(true);
            return;
        }
        if (!t.key) {
            return;
        }
        t.component = t.stencil                      ? Shader::TextureComponent::Uint
                      : !host_integer(t.format.host) ? Shader::TextureComponent::Float
                      : t.tic.r_type() == 3          ? Shader::TextureComponent::Int /* SINT */
                                                     : Shader::TextureComponent::Uint;
        /* (An integer texture's ONE_FLOAT: float 1's bits, which its view cannot give.) */
        uint32_t ones = 0;
        for (uint32_t c = 0; c < 4 && t.component != Shader::TextureComponent::Float; c++) {
            ones |= t.tic.swizzle(c) == 7 ? 1u << c : 0;
        }
        in.pipeline = &draw_texture_pipeline(float_outputs, t.component, ones);
        if (!core.draw(in, channel_.memory().pdb())) {
            return;
        }
        RenderTargetCache &targets = core.targets();
        for (const RenderTargetData &rt : in.targets) {
            if (rt.id) {
                targets.mark_dirty(rt.id);
            }
        }
    }

    /*
     * DRAW_TEXTURE's program, writing the color outputs of @float_outputs (a bit each). Its fragment program samples
     * the texture, of @component (integers' bits taken as floats, as registers hold them; 1.0 in the components of
     * @ones), for every output taking floats, then the logic op or advanced blending as translated programs have them
     * (rop_epilogue).
     */
    const GraphicsPipeline &draw_texture_pipeline(uint32_t float_outputs, Shader::TextureComponent component,
                                                  uint32_t ones)
    {
        /* (Every output has the texture's colour: target 0's second source too, dual_source_blend.) */
        const bool dual = dual_source_blend(regs());
        float_outputs &= dual ? 1 : ~0u;
        uint32_t dst = 0;
        const std::string rop = rop_epilogue(regs(), float_outputs, dst);
        const uint64_t what = float_outputs | uint64_t(component) << 8 | uint64_t(ones) << 12 |
                              uint64_t(dual) << 16;
        const uint64_t key = rop.empty() ? what : hash_bytes(rop.data(), rop.size(), what) | 1ull << 63;
        std::unique_ptr<GraphicsPipeline> &p = draw_texture_pipelines_[key];
        if (p) {
            return *p;
        }
        p = std::make_unique<GraphicsPipeline>();
        p->present[0] = p->present[4] = true;
        p->colour_outputs = float_outputs;
        p->info[0].constant_buffer_descriptors.push_back({ 0, 1 });
        p->msl[0] = R"(#include <metal_stdlib>
using namespace metal;
struct Params { float4 dst; float4 src; float4 viewport; };
struct Out { float4 position [[position]]; float2 uv [[user(locn0)]]; };
vertex Out main0(uint vid [[vertex_id]], constant Params& p [[buffer(0)]]) {
    const float2 c = float2(float(vid & 1u), float(vid >> 1));
    const float2 px = mix(p.dst.xy, p.dst.zw, c);
    const float2 v = (px - p.viewport.xy) / p.viewport.zw;
    return { float4(v.x * 2.0f - 1.0f, 1.0f - v.y * 2.0f, 0.0f, 1.0f), mix(p.src.xy, p.src.zw, c) };
}
)";
        std::string outputs, values, dsts;
        for (uint32_t i = 0; i < kNumRenderTargets; i++) {
            if (float_outputs & (1u << i)) {
                outputs += "    float4 frag_color" + std::to_string(i) + " [[color(" + std::to_string(i) + ")]];\n";
                values += std::string(values.empty() ? "" : ", ") + "c";
            }
            if (dst & (1u << i)) {
                dsts += ", float4 _dst" + std::to_string(i) + " [[color(" + std::to_string(i) + ")]]";
            }
        }
        if (dual) {
            outputs += "    float4 frag_color1 [[color(0), index(1)]];\n";
            values += ", c";
        }
        const bool floats = component == Shader::TextureComponent::Float;
        const std::string type = floats ? "float" : component == Shader::TextureComponent::Int ? "int" : "uint";
        std::string set;
        for (uint32_t c = 0; c < 4; c++) {
            set += ones & (1u << c) ? std::string("    c.") + "xyzw"[c] + " = 1.0f;\n" : "";
        }
        p->msl[4] = R"(#include <metal_stdlib>
using namespace metal;
)" + (rop.empty() ? std::string() : rop_helpers()) + R"(struct In { float4 position [[position]]; float2 uv [[user(locn0)]]; };
struct Out {
)" + outputs + R"(};
fragment Out main0(In in [[stage_in]], texture2d<)" + type + R"(> tex0 [[texture(0)]],
                   sampler samp0 [[sampler(0)]])" + dsts + R"() {
    const float2 uv = in.uv / float2(tex0.get_width(), tex0.get_height());
    )" + (set.empty() ? "const " : "") + "float4 c = " + (floats ? "" : "as_type<float4>") + R"((tex0.sample(samp0, uv));
)" + set + R"(    Out stage_out = { )" + values + R"( };
    )" + rop + R"(
    return stage_out;
}
)";
        p->id = hash_bytes(p->msl[4].data(), p->msl[4].size(), hash_bytes(p->msl[0].data(), p->msl[0].size()));
        return *p;
    }

    /* Where layer @layer (past the base layer) of the render target at @base starts. */
    /*
     * Layer @layer of the target at @base: of an array, the one at ARRAY_PITCH times it (from LAYER_OFFSET's);
     * of a 3D surface (SET_COLOR_TARGET_MEMORY THIRD_DIMENSION_CONTROL, bit 16: the third dimension its
     * depth), its slice (from LAYER_OFFSET's), its blocks' depth BLOCK_DEPTH (11:8).
     */
    Surface rt_surface(uint32_t base, uint32_t layer, uint32_t bpp) const
    {
        const uint32_t tile = reg(base + kRtTileMode);
        const uint64_t address = reg64(base + kRtAddressHigh);
        const uint32_t index = reg(base + kRtBaseLayer) + layer;
        const bool volume = (tile & (1u << 16)) && !(tile & (1u << 12));
        Surface s = make_surface(volume ? address : address + uint64_t(index) * reg(base + kRtArrayPitch) * 4,
                                 reg(base + kRtWidth), reg(base + kRtHeight), tile, bpp);
        if (volume) {
            s.block_depth_log2 = (tile >> 8) & 0xf;
            s.z = index;
        }
        return drawn_only(s.slice());
    }

    /* @s, a target of the registers', as wide as it is drawn to (RenderTargetCache::drawn_width). */
    Surface drawn_only(Surface s) const
    {
        if (s.address && s.bytes_per_pixel && !(reg(kAntiAlias) & 0xf)) {
            const uint32_t clip = reg(kSurfaceClip);
            s.width = channel_.core().targets().drawn_width(channel_.memory(), s, (clip & 0xffff) + (clip >> 16));
        }
        return s;
    }

    /* The depth buffer's layer at @address, its format @bpp bytes a texel. */
    Surface zeta_surface(uint64_t address, uint32_t bpp) const
    {
        return drawn_only(make_surface(address, reg(kZetaSize), reg(kZetaSize + 1), reg(kZeta + 3), bpp));
    }
    /* Its width in pixels (0: of a format unknown, the register's). */
    uint32_t zeta_width(uint64_t address) const
    {
        const auto packed = pack_depth(reg(kZeta + 2), 1.0f, 0);
        Surface ms;
        set_msaa(ms, reg(kAntiAlias));
        return (address && packed ? zeta_surface(address, packed->bytes_per_pixel).width : reg(kZetaSize)) >> ms.ms_x;
    }

    void clear_color(uint32_t rt_index, uint32_t color_mask, uint32_t layer, const Rect &area)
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
        clear_color_stored(format, color); /* as the hardware converts it, not the renderer */
        clear_integer_stored(format, raw);
        const uint32_t bpp = rt_format_bytes(format);
        if (!bpp) {
            channel_.log_unimp("3d: clear of render target format 0x%x", format);
            return;
        }
        Surface surface = rt_surface(base, layer, bpp);
        set_msaa(surface, reg(kAntiAlias));
        channel_.trace("3d: clear rt%u at 0x%llx %ux%u format 0x%x tile 0x%x rect %u,%u-%u,%u",
                       rt, (unsigned long long)surface.address, surface.width, surface.height,
                       format, reg(base + kRtTileMode), area.x0, area.y0, area.x1, area.y1);
        if (clear_resident(surface, format, color_mask, area, color, raw)) {
            return;
        }
        /* No renderer: in memory. */
        auto packed = pack_color(format, color, raw);
        if (!packed) {
            channel_.log_unimp("3d: clear of render target format 0x%x in memory", format);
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

        if (!fill_surface(channel_.memory(), surface, samples_of(surface, area), packed->pixel.data(), byte_mask)) {
            channel_.log_unimp("3d: clear of render target at 0x%llx failed",
                               (unsigned long long)surface.address);
        }
    }

    /* Clear on the renderer, which then holds the target. */
    bool clear_resident(const Surface &surface, uint32_t format, uint32_t color_mask,
                        const Rect &area, const float color[4], const uint32_t raw[4])
    {
        Core &core = channel_.core();
        if (!core.has_renderer()) {
            return false;
        }
        TargetClear c;
        c.x0 = area.x0;
        c.y0 = area.y0;
        c.x1 = std::min(area.x1, surface.host_width());
        c.y1 = std::min(area.y1, surface.host_height());
        c.color_mask = color_mask;
        std::copy_n(color, 4, c.color);
        std::copy_n(raw, 4, c.raw);
        const bool whole = c.x0 == 0 && c.y0 == 0 && c.x1 == surface.host_width() &&
                           c.y1 == surface.host_height() && color_mask == 0xf;
        core.targets().begin_draw();
        const uint64_t id = core.targets().acquire(channel_.memory(), surface, format, whole);
        if (!id) {
            return false;
        }
        if (c.x0 < c.x1 && c.y0 < c.y1) {
            if (target_log()) {
                log_clear(id, "colour", color_mask, c.x0, c.y0, c.x1, c.y1, whole);
            }
            core.clear_target(id, c);
            core.targets().mark_dirty(id);
            if (whole) {
                core.targets().mark_cleared(id);
            }
        }
        return true;
    }

    /* The depth buffer's depth_row_layout (0 for a format of unknown size). */
    uint64_t zeta_row_layout() const
    {
        const uint32_t tile_mode = reg(kZeta + 3);
        const auto packed = pack_depth(reg(kZeta + 2), 1.0f, 0);
        if (!packed) {
            return 0;
        }
        const Surface s = make_surface(0, reg(kZetaSize), reg(kZetaSize + 1), tile_mode, packed->bytes_per_pixel);
        if (s.pitch_linear) {
            return depth_row_layout(tile_mode, s.pitch);
        }
        /* Rows of blocks, each 2^(block width) GOBs of 64 bytes wide. */
        const uint64_t block_bytes = 64ull << (tile_mode & 0xf);
        const uint64_t row = (uint64_t(s.width) * s.bytes_per_pixel + block_bytes - 1) / block_bytes * block_bytes;
        return depth_row_layout(tile_mode, uint32_t(row));
    }

    /*
     * The depth target of layer @layer of the depth buffer: the render target cache's (its memory's, with
     * memory's contents unless @overwrite: the caller replaces them all), or if the cache cannot have it the
     * renderer's own by its address (as wide as the register says: no entry keeps its width). 0 if none, or if it
     * is larger than a texture can be (kMaxTextureSize): draws do without, clears are memory's.
     */
    struct ZetaTarget {
        uint64_t key;
        uint32_t width; /* in pixels */
    };
    ZetaTarget zeta_target(uint32_t layer, bool overwrite = false)
    {
        Surface ms;
        set_msaa(ms, reg(kAntiAlias));
        const uint32_t width = reg(kZetaSize) >> ms.ms_x;
        const uint64_t zaddr = zeta_layer_address(layer);
        const uint32_t zfmt = reg(kZeta + 2);
        const auto packed = pack_depth(zfmt, 1.0f, 0);
        if (!zaddr || !packed) {
            return { 0, width };
        }
        Surface s = zeta_surface(zaddr, packed->bytes_per_pixel);
        set_msaa(s, reg(kAntiAlias));
        if (std::max(s.width, s.height) > kMaxTextureSize) {
            return { 0, width };
        }
        if (const uint64_t id = channel_.core().targets().acquire(channel_.memory(), s, zfmt, overwrite)) {
            return { id, s.host_width() };
        }
        return { channel_.memory().place_key(zaddr, 1, 0) | 1, width }; /* (by its memory: as the gatherer's depth_target) */
    }

    /* Where layer @layer of the depth buffer starts: each layer is a depth target of its own. */
    uint64_t zeta_layer_address(uint32_t layer) const
    {
        return reg64(kZeta) + uint64_t(layer) * reg(kZetaArrayPitch) * 4;
    }

    void clear_depth(bool depth, bool stencil, const Rect &area, uint32_t layer)
    {
        if (!reg(kZetaEnable)) {
            return;
        }
        const uint64_t zaddr = zeta_layer_address(layer);
        const uint32_t format = reg(kZeta + 2);
        Surface ms;
        set_msaa(ms, reg(kAntiAlias));
        const uint32_t zw = zeta_width(zaddr);
        const uint32_t zh = reg(kZetaSize + 1) >> ms.ms_y;
        if (channel_.core().has_renderer() && zaddr && format && zw && zh) {
            DepthClear dc{};
            /* All of it, depth and stencil as it has them: memory's contents are not needed (X8Z24's: its X bytes,
             * which the clear leaves as they are). */
            const auto fmt = pack_depth(format, 1.0f, 0);
            const bool whole = fmt && format != 0x15 && area.x0 == 0 && area.y0 == 0 && area.x1 >= zw && area.y1 >= zh &&
                               (depth || !std::count(fmt->depth_mask.begin(), fmt->depth_mask.end(), 0xff)) &&
                               (stencil || !std::count(fmt->stencil_mask.begin(), fmt->stencil_mask.end(), 0xff));
            channel_.core().targets().begin_draw();
            const ZetaTarget z = zeta_target(layer, whole);
            dc.key = z.key;
            dc.width = z.width;
            dc.height = zh;
            dc.format = format;
            dc.layout = zeta_row_layout();
            dc.clear_depth = depth;
            dc.clear_stencil = stencil;
            dc.depth = reg_float(kClearDepth);
            dc.stencil = uint8_t(reg(kClearStencil));
            dc.x0 = area.x0;
            dc.y0 = area.y0;
            dc.x1 = std::min(area.x1, dc.width);
            dc.y1 = std::min(area.y1, zh);
            if (target_log()) {
                log_clear(dc.key, "depth", uint32_t(depth) | uint32_t(stencil) << 1, dc.x0, dc.y0, dc.x1, dc.y1, whole);
            }
            if (dc.key && channel_.core().clear_depth_target(dc)) {
                channel_.core().targets().mark_dirty(dc.key);
                if (depth && dc.x0 == 0 && dc.y0 == 0 && dc.x1 == dc.width && dc.y1 == zh) {
                    channel_.core().targets().mark_cleared(dc.key);
                }
                return;
            }
        }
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
        Surface surface = make_surface(zaddr, reg(kZetaSize), reg(kZetaSize + 1),
                                       reg(kZeta + 3), packed->bytes_per_pixel);
        set_msaa(surface, reg(kAntiAlias));
        if (!fill_surface(channel_.memory(), surface, samples_of(surface, area), packed->pixel.data(), byte_mask)) {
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
            report_counter((control >> 23) & 0x1f, (control >> 5) & 7, short_report);
            return;
        }
        uint32_t payload = reg(kReportSemaphoreC);
        if (operation == 1) {
            /* ACQUIRE: the channel waits until the word is the payload (COMPARISON EQ) or >= (GE). */
            channel_.acquire(va, payload, control & (1u << 16));
            return;
        }
        if (operation != 0) {
            channel_.log_unimp("3d: report semaphore operation %u", operation);
            return;
        }
        if (reduction) {
            /* REDUCTION_OP 11:9 of the word and the payload, REDUCTION_FORMAT 18:17 (signed 1). */
            channel_.release_reduce(va, (control >> 9) & 7, ((control >> 17) & 3) == 1, payload);
            return;
        }
        if (short_report) {
            channel_.release_write(va, &payload, sizeof(payload));
        } else {
            /* Payload, then a 64-bit timestamp at +8. */
            uint64_t report[2] = { payload, channel_.timestamp() };
            channel_.release_write(va, report, sizeof(report));
        }
    }

    /*
     * The long reports whose value is 32 bits after the payload (measured, tools/gputest report_probe):
     * ZPASS_PIXEL_CNT, the ZCULL stats, IEEE_CLEAN. The others' is 64 bits.
     */
    static bool report_after_payload(uint32_t type)
    {
        switch (type) {
        case 0x02: case 0x0a: case 0x0c: case 0x0e: case 0x10: case 0x18: case 0x19: return true;
        default: return false;
        }
    }

    void report_counter(uint32_t type, uint32_t sub_report, bool short_report)
    {
        uint64_t counter = 0;
        const uint32_t payload = reg(kReportSemaphoreC);
        /*
         * A pipeline location (bits 15:12) that does not suit the type: refused, those measured (DA_VERTICES_GENERATED,
         * ALPHA_BETA_CLOCKS and BOUNDING_RECTANGLE at ALL, the last at DEPTH_TEST too).
         */
        const uint32_t location = (reg(kReportSemaphoreD) >> 12) & 0xf;
        if ((location == 0xf && (type == 0x01 || type == 0x04 || type == 0x1c)) || (location == 0xc && type == 0x1c)) {
            channel_.refuse(kClassThreed, kReportSemaphoreD, reg(kReportSemaphoreD));
            return;
        }
        if (type == 0) {
            /* The payload; the short report 0 (measured). */
            counter = short_report ? 0 : payload;
        } else if (type == 0x02 || type == 0x15) {
            /*
             * Samples passed (ZPASS_PIXEL_CNT, ZPASS_PIXEL_CNT64). Counted by the renderer, written when it
             * is read, so as not to wait for the GPU now.
             */
            if (const uint64_t ticket = channel_.core().samples_passed_async()) {
                channel_.release_report(reg64(kReportSemaphoreA), short_report ? 4 : 16, ticket, channel_.timestamp(),
                                        report_after_payload(type) ? std::optional<uint32_t>(payload) : std::nullopt);
                return;
            }
            if (!channel_.core().samples_passed(counter)) {
                channel_.log_unimp("3d: report of counter 0x%x", type);
            }
        } else if (const int c = counter_of_report(type); c >= 0) {
            /* Counted by the renderer (Counter). */
            if (!channel_.core().counter(Counter(c), counter)) {
                channel_.log_unimp("3d: report of counter 0x%x", type);
            }
        } else if (type == 0x0b) {
            /* Transform feedback primitives written (STREAMING_PRIMITIVES_SUCCEEDED) of stream sub_report. */
            counter = stream_out_primitives_[sub_report & 3];
        } else if (type == 0x0d) {
            /* STREAMING_PRIMITIVES_NEEDED: those it would have written. */
            counter = stream_out_needed_[sub_report & 3];
        } else if (type == 0x06) {
            /* STREAMING_PRIMITIVES_NEEDED_MINUS_SUCCEEDED: those the buffers had no room for. */
            counter = stream_out_needed_[sub_report & 3] - stream_out_primitives_[sub_report & 3];
        } else if (type == 0x1e) {
            /* TOTAL_STREAMING_PRIMITIVES_NEEDED_MINUS_SUCCEEDED, of every stream. */
            counter = stream_out_total_lost_;
        } else if (type == 0x01 || type == 0x03 || type == 0x05 || type == 0x1b || type == 0x07) {
            /* DA_VERTICES_GENERATED, DA_PRIMITIVES_GENERATED, VS, TI and GS_INVOCATIONS: count_statistics. */
            const int s = type == 0x01 ? kDaVertices : type == 0x03 ? kDaPrimitives : type == 0x05 ? kVsInvocations
                        : type == 0x1b ? kTiInvocations : kGsInvocations;
            settle_statistics();
            counter = statistics_[s];
        } else if (type == 0x0c || type == 0x0e || type == 0x10) {
            /* ZCULL_STATS1-3: measured 0 throughout, with a zcull region and draws wholly behind (FINDINGS). */
            counter = 0;
        } else if (type == 0x18 || type == 0x19) {
            /*
             * IEEE_CLEAN of the colour targets (0x18) and of the depth target (0x19): measured 0 and 1 throughout
             * (after clears, NaN and denormal draws; FINDINGS); what makes the colour one 1 is not known.
             */
            counter = type == 0x19;
        } else if (type == 0x1a) {
            /* STREAMING_BYTE_COUNT: transform feedback buffer sub_report's write pointer. */
            counter = sub_report < 4 ? reg(kStreamOutBuffer0 + 8 * sub_report + 4) : 0;
        } else {
            /*
             * Left: ALPHA_BETA_CLOCKS and BOUNDING_RECTANGLE (of the GPU's own units). Ryujinx writes neither.
             */
            channel_.log_unimp("3d: report of counter 0x%x", type);
        }
        const uint64_t va = reg64(kReportSemaphoreA);
        if (short_report) {
            const uint32_t value = uint32_t(counter);
            channel_.release_write(va, &value, sizeof(value));
        } else {
            const uint64_t report[2] = {
                report_after_payload(type) ? uint64_t(uint32_t(counter)) << 32 | payload : counter, channel_.timestamp()
            };
            channel_.release_write(va, report, sizeof(report));
        }
    }

    InlineToMemory i2m_;
    std::array<uint64_t, 4> stream_out_primitives_{}; /* STREAMING_PRIMITIVES_SUCCEEDED, of each stream */
    std::array<uint64_t, 4> stream_out_needed_{};     /* STREAMING_PRIMITIVES_NEEDED, of each stream */
    uint64_t stream_out_total_lost_ = 0; /* TOTAL_STREAMING_PRIMITIVES_NEEDED_MINUS_SUCCEEDED */
    std::array<uint64_t, kNumStatistics> statistics_{};
    /* Of draws made with a predicate, not yet known to have been drawn (count_statistics). */
    std::vector<std::pair<uint64_t, std::array<uint64_t, kNumStatistics>>> predicated_statistics_;
    static constexpr size_t kMaxPredicatedStatistics = 4096;
    DrawMode draw_mode_ = DrawMode::General;
    Topology topology_ = Topology::Points;
    uint32_t pgraph_418800_ = 0; /* firmware call 4's writes to it (conservative rasterization's dilation) */
    bool draw_indexed_ = false;
    uint32_t instance_count_ = 0;
    uint32_t array_instance_ = 0;
    bool draw_pending_ = false;
    /* DRAW_TEXTURE's programs, by the color outputs they write. */
    std::unordered_map<uint64_t, std::unique_ptr<GraphicsPipeline>> draw_texture_pipelines_;
    static constexpr uint32_t kMaxDrawLayers = 2048; /* the most layers one draw is drawn to (as many as GL and Vulkan require) */
    DrawCall pending_;
    bool pending_enabled_ = true; /* the render enable at its draw end */
    uint64_t pending_predicate_ = 0; /* and its predicate, if any (render_enabled) */
    std::vector<uint32_t> inline_indices_;
    ResourceGatherer resources_; /* */
    /* The buffer cache, and the ranges of it the vertex streams and indices were last bound to. */
    BufferRegions &buffer_regions_;
    BufferBound stream_bound_[kNumVertexStreams], index_bound_;
    /* The last draw's vertex streams and constant buffer ranges, and their sets' numbers (stream_set). */
    struct StreamKey {
        uint64_t size = 0, region = 0;
        uint32_t region_offset = 0, stride = 0, divisor = 0;
        bool enabled = false;
        bool operator==(const StreamKey &) const = default;
    };
    std::array<StreamKey, kNumVertexStreams> last_streams_{};
    std::array<uint64_t, kNumVertexStreams> last_used_{}; /* (VertexStreamData::used of the set sent; 0: all of it) */
    int64_t gathered_last_ = INT64_MIN; /* last_vertex as the draw's streams were gathered for */
    uint32_t last_touched_ = 0;
    std::vector<ShaderResources::UniformRange> last_uniforms_;
    uint64_t streams_id_ = 0, uniforms_id_ = 0;
    ConstBufferBindings const_buffers_;

    /* (traces) Besides the registers: the constant buffer bindings. */
    void save_extra(std::vector<uint8_t> &out) const override
    {
        const auto *b = reinterpret_cast<const uint8_t *>(&const_buffers_);
        out.insert(out.end(), b, b + sizeof(const_buffers_));
    }
    bool load_extra(const uint8_t *&p, const uint8_t *end) override
    {
        if (size_t(end - p) < sizeof(const_buffers_)) {
            return false;
        }
        memcpy(&const_buffers_, p, sizeof(const_buffers_));
        p += sizeof(const_buffers_);
        if (channel_.core().trace_version() < 2 && !reg(kRenderEnableC)) {
            set_default(kRenderEnableC, 1); /* (made before its default: never set by the game) */
        }
        return true;
    }
};

} // namespace

bool drawn_plainly(const DrawInput &in)
{
    const GraphicsPipeline &p = *in.pipeline;
    const EngineRegs &r = *in.regs;
    return !p.present[1] && !p.present[2] && !p.present[3] && !p.points_by_face && !p.fill_rectangle &&
           !in.stream_out && !in.predicate && !in.layer_cull && (!(r[kProvokingVertexLast] & 1) || !p.flat_generics) &&
           r[kPolygonModeFront] == 0x1b02 && r[kPolygonModeFront + 1] == 0x1b02;
}

std::unique_ptr<Engine> make_threed_engine(Channel &channel)
{
    return std::make_unique<ThreedEngine>(channel);
}

} // namespace tegra_gpu
