/*
 * Tegra X1 Display Controller: Metal UMA zero-copy compositor (macOS).
 *
 * Composites DC windows directly into an IOSurface-backed CVPixelBuffer
 * MTLTexture so SDL3 can present it without CPU pixman compositing or
 * SDL_UpdateTexture copies.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "dc_metal.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>

#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

extern "C" {
void *tegra_metal_shared_device(void);
void *tegra_metal_shared_queue(void);
}

namespace {

struct CompParams {
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t panel_w;
    uint32_t panel_h;
    int32_t win_x;
    int32_t win_y;
    uint32_t win_w;
    uint32_t win_h;
    uint32_t src_stride_px;
    uint32_t rotate;
    uint32_t swap_rb;
    uint32_t opaque_alpha;
    uint32_t blend_bypass;
    uint32_t k1;
    uint32_t k2;
    uint32_t src_color;
    uint32_t dst_color;
    uint32_t src_alpha;
    uint32_t dst_alpha;
};

static NSString *const kDcCompMslSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct CompParams {
    uint dst_w;
    uint dst_h;
    uint panel_w;
    uint panel_h;
    int win_x;
    int win_y;
    uint win_w;
    uint win_h;
    uint src_stride_px;
    uint rotate;
    uint swap_rb;
    uint opaque_alpha;
    uint blend_bypass;
    uint k1;
    uint k2;
    uint src_color;
    uint dst_color;
    uint src_alpha;
    uint dst_alpha;
};

static inline uint mul255(uint a, uint b) {
    uint t = a * b + 128u;
    return (t + (t >> 8)) >> 8;
}

kernel void dc_clear(
    texture2d<float, access::write> out_tex [[texture(0)]],
    constant float4& bg [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) {
        return;
    }
    out_tex.write(bg, gid);
}

kernel void dc_composite_win(
    device const uint* src [[buffer(0)]],
    constant CompParams& p [[buffer(1)]],
    texture2d<float, access::read_write> out_tex [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.win_w || gid.y >= p.win_h) {
        return;
    }
    int px = p.win_x + int(gid.x);
    int py = p.win_y + int(gid.y);
    if (px < 0 || py < 0 || uint(px) >= p.panel_w || uint(py) >= p.panel_h) {
        return;
    }

    uint raw = src[gid.y * p.src_stride_px + gid.x];
    uint sb = (raw >> 0u) & 0xffu;
    uint sg = (raw >> 8u) & 0xffu;
    uint sr = (raw >> 16u) & 0xffu;
    uint sa = p.opaque_alpha ? 255u : ((raw >> 24u) & 0xffu);
    if (p.swap_rb) {
        uint tmp = sr; sr = sb; sb = tmp;
    }

    uint ox = uint(px);
    uint oy = uint(py);
    if (p.rotate == 90u) {
        ox = p.panel_h - 1u - uint(py);
        oy = uint(px);
    } else if (p.rotate == 180u) {
        ox = p.panel_w - 1u - uint(px);
        oy = p.panel_h - 1u - uint(py);
    } else if (p.rotate == 270u) {
        ox = uint(py);
        oy = p.panel_w - 1u - uint(px);
    }
    if (ox >= p.dst_w || oy >= p.dst_h) {
        return;
    }

    if (p.blend_bypass) {
        out_tex.write(float4(float(sr), float(sg), float(sb), float(sa)) / 255.0f, uint2(ox, oy));
        return;
    }

    float4 df = out_tex.read(uint2(ox, oy)) * 255.0f + 0.5f;
    uint dr = uint(clamp(df.r, 0.0f, 255.0f));
    uint dg = uint(clamp(df.g, 0.0f, 255.0f));
    uint db = uint(clamp(df.b, 0.0f, 255.0f));
    uint da = uint(clamp(df.a, 0.0f, 255.0f));

    uint f0, f1, f2, f3;
    switch (p.src_color) {
    case 0u: f0 = 0u; break;
    case 1u: f0 = 255u; break;
    case 2u: f0 = p.k1; break;
    case 3u: f0 = mul255(p.k1, da); break;
    case 4u: f0 = 255u - mul255(p.k1, da); break;
    default: f0 = mul255(p.k1, sa); break;
    }
    switch (p.dst_color) {
    case 0u: f1 = 0u; break;
    case 1u: f1 = 255u; break;
    case 2u: f1 = p.k1; break;
    case 3u: f1 = p.k2; break;
    case 4u: f1 = mul255(p.k1, da); break;
    case 5u: f1 = 255u - mul255(p.k1, da); break;
    case 6u: f1 = 255u - mul255(p.k1, sa); break;
    default: f1 = 255u - p.k1; break;
    }
    switch (p.src_alpha) {
    case 0u: f2 = 0u; break;
    case 1u: f2 = p.k1; break;
    default: f2 = p.k2; break;
    }
    f2 = mul255(sa, f2);
    switch (p.dst_alpha) {
    case 0u: f3 = 0u; break;
    case 1u: f3 = 255u; break;
    case 2u: f3 = 255u - mul255(p.k1, sa); break;
    default: f3 = p.k2; break;
    }

    uint out_r = min(255u, mul255(sr, f0) + mul255(dr, f1));
    uint out_g = min(255u, mul255(sg, f0) + mul255(dg, f1));
    uint out_b = min(255u, mul255(sb, f0) + mul255(db, f1));
    uint out_a = min(255u, f3 ? (f2 + mul255(da, f3)) : f2);
    out_tex.write(float4(float(out_r), float(out_g), float(out_b), float(out_a)) / 255.0f,
                  uint2(ox, oy));
}

kernel void dc_cmu(
    texture2d<float, access::read_write> out_tex [[texture(0)]],
    constant uchar* lut [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) {
        return;
    }
    float4 c = out_tex.read(gid);
    uint r = uint(clamp(c.r * 255.0f + 0.5f, 0.0f, 255.0f));
    uint g = uint(clamp(c.g * 255.0f + 0.5f, 0.0f, 255.0f));
    uint b = uint(clamp(c.b * 255.0f + 0.5f, 0.0f, 255.0f));
    float4 mapped = float4(float(lut[r]), float(lut[256u + g]), float(lut[512u + b]), c.a * 255.0f) / 255.0f;
    out_tex.write(mapped, gid);
}
)";

struct ConsoleSurfaceEntry {
    CVPixelBufferRef pixel_buffer = nullptr;
    int width = 0;
    int height = 0;
};

std::mutex g_registry_mutex;
std::unordered_map<void *, ConsoleSurfaceEntry> g_registry;

} // namespace

struct TegraDcMetalCompositor {
    void *console_key = nullptr;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> clear_pso = nil;
    id<MTLComputePipelineState> comp_pso = nil;
    id<MTLComputePipelineState> cmu_pso = nil;
    CVPixelBufferRef pixel_buffer = nullptr;
    id<MTLTexture> out_tex = nil;
    int out_w = 0;
    int out_h = 0;
    id<MTLBuffer> staging_buf = nil;
    size_t staging_cap = 0;
};

static bool ensure_output(TegraDcMetalCompositor *c, int w, int h)
{
    if (c->out_tex && c->out_w == w && c->out_h == h) {
        return true;
    }
    [c->out_tex release];
    c->out_tex = nil;
    if (c->pixel_buffer) {
        CVPixelBufferRelease(c->pixel_buffer);
        c->pixel_buffer = nullptr;
    }

    NSDictionary *attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    CVReturn rv = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA,
                                      (__bridge CFDictionaryRef)attrs, &c->pixel_buffer);
    if (rv != kCVReturnSuccess || !c->pixel_buffer) {
        return false;
    }
    IOSurfaceRef iosurf = CVPixelBufferGetIOSurface(c->pixel_buffer);
    if (!iosurf) {
        CVPixelBufferRelease(c->pixel_buffer);
        c->pixel_buffer = nullptr;
        return false;
    }
    MTLTextureDescriptor *desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:w
                                                          height:h
                                                       mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                 MTLTextureUsageRenderTarget;
    c->out_tex = [c->device newTextureWithDescriptor:desc iosurface:iosurf plane:0];
    if (!c->out_tex) {
        CVPixelBufferRelease(c->pixel_buffer);
        c->pixel_buffer = nullptr;
        return false;
    }
    c->out_w = w;
    c->out_h = h;

    std::lock_guard lock(g_registry_mutex);
    g_registry[c->console_key] = { c->pixel_buffer, w, h };
    return true;
}

extern "C" {

TegraDcMetalCompositor *tegra_dc_metal_new(void *console_key)
{
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)tegra_metal_shared_device();
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)tegra_metal_shared_queue();
        if (!dev || !q) {
            return nullptr;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kDcCompMslSource options:nil error:&err];
        if (!lib) {
            return nullptr;
        }
        id<MTLFunction> f_clear = [lib newFunctionWithName:@"dc_clear"];
        id<MTLFunction> f_comp = [lib newFunctionWithName:@"dc_composite_win"];
        id<MTLFunction> f_cmu = [lib newFunctionWithName:@"dc_cmu"];
        id<MTLComputePipelineState> p_clear = [dev newComputePipelineStateWithFunction:f_clear error:&err];
        id<MTLComputePipelineState> p_comp = [dev newComputePipelineStateWithFunction:f_comp error:&err];
        id<MTLComputePipelineState> p_cmu = [dev newComputePipelineStateWithFunction:f_cmu error:&err];
        [f_clear release];
        [f_comp release];
        [f_cmu release];
        [lib release];
        if (!p_clear || !p_comp || !p_cmu) {
            [p_clear release];
            [p_comp release];
            [p_cmu release];
            return nullptr;
        }
        auto *c = new TegraDcMetalCompositor();
        c->console_key = console_key;
        c->device = [dev retain];
        c->queue = [q retain];
        c->clear_pso = p_clear;
        c->comp_pso = p_comp;
        c->cmu_pso = p_cmu;
        return c;
    }
}

void tegra_dc_metal_free(TegraDcMetalCompositor *c)
{
    if (!c) {
        return;
    }
    {
        std::lock_guard lock(g_registry_mutex);
        g_registry.erase(c->console_key);
    }
    [c->staging_buf release];
    [c->out_tex release];
    if (c->pixel_buffer) {
        CVPixelBufferRelease(c->pixel_buffer);
    }
    [c->clear_pso release];
    [c->comp_pso release];
    [c->cmu_pso release];
    [c->queue release];
    [c->device release];
    delete c;
}

bool tegra_dc_metal_compose(TegraDcMetalCompositor *c, int panel_w, int panel_h, int con_w,
                            int con_h, int rotate, uint32_t bg_rgba, const uint8_t *cmu_lut_768,
                            const TegraDcMetalWindow *wins, int num_wins)
{
    if (!c || con_w <= 0 || con_h <= 0) {
        return false;
    }
    @autoreleasepool {
        if (!ensure_output(c, con_w, con_h)) {
            return false;
        }

        size_t total_win_bytes = 0;
        for (int i = 0; i < num_wins; i++) {
            if (wins[i].pixels && wins[i].dst_w > 0 && wins[i].dst_h > 0) {
                total_win_bytes += (size_t(wins[i].stride) * wins[i].dst_h + 255) & ~size_t(255);
            }
        }
        if (total_win_bytes > c->staging_cap) {
            [c->staging_buf release];
            c->staging_cap = std::max<size_t>(total_win_bytes, 4096);
            c->staging_buf = [c->device newBufferWithLength:c->staging_cap
                                                    options:MTLResourceStorageModeShared];
        }

        id<MTLCommandBuffer> cmd = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        /* 1. Clear background. */
        float bg[4] = {
            float((bg_rgba >> 0) & 0xff) / 255.0f,
            float((bg_rgba >> 8) & 0xff) / 255.0f,
            float((bg_rgba >> 16) & 0xff) / 255.0f,
            float((bg_rgba >> 24) & 0xff) / 255.0f,
        };
        [enc setComputePipelineState:c->clear_pso];
        [enc setTexture:c->out_tex atIndex:0];
        [enc setBytes:bg length:sizeof(bg) atIndex:0];
        [enc dispatchThreads:MTLSizeMake(con_w, con_h, 1)
       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc memoryBarrierWithResources:&c->out_tex count:1];

        /* 2. Composite windows back-to-front on the GPU. */
        size_t offset = 0;
        uint8_t *staging_ptr = c->staging_buf ? static_cast<uint8_t *>([c->staging_buf contents]) : nullptr;
        [enc setComputePipelineState:c->comp_pso];
        [enc setTexture:c->out_tex atIndex:0];
        for (int i = 0; i < num_wins; i++) {
            const TegraDcMetalWindow &w = wins[i];
            if (!w.pixels || w.dst_w <= 0 || w.dst_h <= 0 || !staging_ptr) {
                continue;
            }
            const size_t bytes = size_t(w.stride) * w.dst_h;
            std::memcpy(staging_ptr + offset, w.pixels, bytes);

            CompParams p{};
            p.dst_w = con_w;
            p.dst_h = con_h;
            p.panel_w = panel_w;
            p.panel_h = panel_h;
            p.win_x = w.dst_x;
            p.win_y = w.dst_y;
            p.win_w = w.dst_w;
            p.win_h = w.dst_h;
            p.src_stride_px = w.stride / 4;
            p.rotate = rotate;
            p.swap_rb = w.swap_rb ? 1 : 0;
            p.opaque_alpha = w.opaque_alpha ? 1 : 0;
            p.blend_bypass = w.blend_bypass ? 1 : 0;
            p.k1 = w.k1;
            p.k2 = w.k2;
            p.src_color = w.src_color;
            p.dst_color = w.dst_color;
            p.src_alpha = w.src_alpha;
            p.dst_alpha = w.dst_alpha;

            [enc setBuffer:c->staging_buf offset:offset atIndex:0];
            [enc setBytes:&p length:sizeof(p) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(w.dst_w, w.dst_h, 1)
           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc memoryBarrierWithResources:&c->out_tex count:1];
            offset += (bytes + 255) & ~size_t(255);
        }

        if (cmu_lut_768) {
            [enc setComputePipelineState:c->cmu_pso];
            [enc setTexture:c->out_tex atIndex:0];
            [enc setBytes:cmu_lut_768 length:768 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(con_w, con_h, 1)
           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        {
            std::lock_guard lock(g_registry_mutex);
            g_registry[c->console_key] = { c->pixel_buffer, con_w, con_h };
        }
        return true;
    }
}

void tegra_dc_metal_set_active(TegraDcMetalCompositor *c, bool active)
{
    if (!c) {
        return;
    }
    std::lock_guard lock(g_registry_mutex);
    if (!active) {
        g_registry.erase(c->console_key);
    } else if (c->pixel_buffer) {
        g_registry[c->console_key] = { c->pixel_buffer, c->out_w, c->out_h };
    }
}

void *tegra_dc_metal_get_pixelbuffer(void *console_key, int *out_w, int *out_h)
{
    std::lock_guard lock(g_registry_mutex);
    auto it = g_registry.find(console_key);
    if (it == g_registry.end() || !it->second.pixel_buffer) {
        return nullptr;
    }
    if (out_w) *out_w = it->second.width;
    if (out_h) *out_h = it->second.height;
    return it->second.pixel_buffer;
}

} // extern "C"
