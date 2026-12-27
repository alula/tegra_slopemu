/*
 * Tegra X1 GM20B GPU core: the Metal renderer's own shaders (fixed_pipelines.h).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

static NSString *const kClearMslSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct ClearOut { float4 pos [[position]]; };
vertex ClearOut clear_vs(uint vid [[vertex_id]]) {
    float2 p = float2((vid & 1u) ? 3.0f : -1.0f, (vid & 2u) ? 3.0f : -1.0f);
    return { float4(p, 0.0f, 1.0f) };
}
fragment float4 clear_fs(constant float4& color [[buffer(0)]]) {
    return color;
}
fragment uint4 clear_uint_fs(constant uint4& color [[buffer(0)]]) {
    return color;
}
fragment int4 clear_int_fs(constant int4& color [[buffer(0)]]) {
    return color;
}
vertex ClearOut clear_depth_vs(uint vid [[vertex_id]], constant float& depth [[buffer(0)]]) {
    float2 p = float2((vid & 1u) ? 3.0f : -1.0f, (vid & 2u) ? 3.0f : -1.0f);
    return { float4(p, depth, 1.0f) };
}
)";
/*
 * A target's multisample copy (Target::ms), made again from its pixels: each pixel into all its samples.
 * Drawn with clear_vs over the whole target.
 */
static NSString *const kMsMslSource = @R"(
#include <metal_stdlib>
using namespace metal;
fragment float4 ms_color_fs(float4 pos [[position]], texture2d<float, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy));
}
/* (swvm) A layer's texels drawn from a texture of its format in a layered pass (upload_in_pass): as read, unconverted. */
struct LayerOut { float4 pos [[position]]; uint layer [[render_target_array_index]]; };
vertex LayerOut layer_upload_vs(uint vid [[vertex_id]], constant uint& layer [[buffer(11)]]) {
    float2 p = float2((vid & 1u) ? 3.0f : -1.0f, (vid & 2u) ? 3.0f : -1.0f);
    return { float4(p, 0.0f, 1.0f), layer };
}
fragment float4 layer_upload_f(float4 pos [[position]], texture2d<float, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy));
}
fragment half4 layer_upload_h(float4 pos [[position]], texture2d<half, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy));
}
fragment uint4 layer_upload_u(float4 pos [[position]], texture2d<uint, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy));
}
fragment int4 layer_upload_i(float4 pos [[position]], texture2d<int, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy));
}
struct MsDepthOut { float depth [[depth(any)]]; };
fragment MsDepthOut ms_depth_fs(float4 pos [[position]], depth2d<float, access::read> src [[texture(0)]]) {
    return { src.read(uint2(pos.xy)) };
}
struct MsDepthStencilOut { float depth [[depth(any)]]; uint stencil [[stencil]]; };
fragment MsDepthStencilOut ms_depth_stencil_fs(float4 pos [[position]], depth2d<float, access::read> src [[texture(0)]],
                                               device const uchar* stencil [[buffer(0)]], constant uint& row [[buffer(1)]]) {
    const uint2 c = uint2(pos.xy);
    return { src.read(c), stencil[c.y * row + c.x] };
}
fragment uint4 ms_uint_fs(float4 pos [[position]], texture2d<uint, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy));
}
fragment int4 ms_int_fs(float4 pos [[position]], texture2d<int, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy));
}
/* (swvm) Integer targets' resolve (Metal resolves none): sample 0, as Metal's of depth. */
fragment uint4 ms_resolve_uint_fs(float4 pos [[position]], texture2d_ms<uint, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy), 0);
}
fragment int4 ms_resolve_int_fs(float4 pos [[position]], texture2d_ms<int, access::read> src [[texture(0)]]) {
    return src.read(uint2(pos.xy), 0);
}
/*
 * (swvm) A multisample target's samples as memory holds them (Surface::ms_x/y in @shift): pixel (x, y)'s at
 * (x << ms_x | i, y << ms_y | j), of 8 the first four in the left 2x2 (measured: raster_probe sample_locations,
 * ops_probe ms8x); samples 4 to 7 in @later.
 */
static inline uint ms_sample_at(uint2 c, uint2 shift) {
    const uint2 at = c & ((uint2(1u) << shift) - 1u);
    return (at.x & 1u) | (at.y << 1u) | ((at.x >> 1u) << 2u);
}
fragment float4 ms_unpack_fs(float4 pos [[position]], texture2d_ms<float, access::read> src [[texture(0)]],
    texture2d_ms<float, access::read> later [[texture(1)]], constant uint2& shift [[buffer(0)]]) {
    const uint2 c = uint2(pos.xy);
    const uint s = ms_sample_at(c, shift);
    return s < 4u ? src.read(c >> shift, s) : later.read(c >> shift, s - 4u);
}
fragment uint4 ms_unpack_uint_fs(float4 pos [[position]], texture2d_ms<uint, access::read> src [[texture(0)]],
    texture2d_ms<uint, access::read> later [[texture(1)]], constant uint2& shift [[buffer(0)]]) {
    const uint2 c = uint2(pos.xy);
    const uint s = ms_sample_at(c, shift);
    return s < 4u ? src.read(c >> shift, s) : later.read(c >> shift, s - 4u);
}
fragment int4 ms_unpack_int_fs(float4 pos [[position]], texture2d_ms<int, access::read> src [[texture(0)]],
    texture2d_ms<int, access::read> later [[texture(1)]], constant uint2& shift [[buffer(0)]]) {
    const uint2 c = uint2(pos.xy);
    const uint s = ms_sample_at(c, shift);
    return s < 4u ? src.read(c >> shift, s) : later.read(c >> shift, s - 4u);
}
/* The other way (TargetCache::upload_samples): each sample from its place. @p: the shift, the pass's first one. */
static inline uint2 ms_place(float4 pos, uint s, uint2 shift) {
    return (uint2(pos.xy) << shift) + uint2((s & 1u) | ((s >> 2u) << 1u), (s >> 1u) & 1u);
}
fragment float4 ms_load_fs(float4 pos [[position]], uint s [[sample_id]], constant uint4& p [[buffer(0)]],
                           texture2d<float, access::read> src [[texture(0)]]) {
    return src.read(ms_place(pos, p.z + s, p.xy));
}
fragment uint4 ms_load_uint_fs(float4 pos [[position]], uint s [[sample_id]], constant uint4& p [[buffer(0)]],
                               texture2d<uint, access::read> src [[texture(0)]]) {
    return src.read(ms_place(pos, p.z + s, p.xy));
}
fragment int4 ms_load_int_fs(float4 pos [[position]], uint s [[sample_id]], constant uint4& p [[buffer(0)]],
                             texture2d<int, access::read> src [[texture(0)]]) {
    return src.read(ms_place(pos, p.z + s, p.xy));
}
/*
 * Depth and stencil from depth_unpack's buffer (@p.w: its samples a row, times 2, plus 1 if of 16 bits). Those a
 * quarter step up: Metal stores k / 65535 as k - 1 at half the steps (TargetCache::clear_depth_metal).
 */
static inline float ms_load_depth(uint at, uint wide, device const float* d, device const ushort* d16) {
    if ((wide & 1u) == 0u) return d[at];
    const uint k = d16[at];
    return k == 0u || k == 65535u ? float(k) / 65535.0f : (float(k) + 0.25f) / 65535.0f;
}
fragment MsDepthOut ms_load_depth_fs(float4 pos [[position]], uint s [[sample_id]], constant uint4& p [[buffer(0)]],
                                     device const float* d [[buffer(1)]], device const ushort* d16 [[buffer(2)]]) {
    const uint2 c = ms_place(pos, p.z + s, p.xy);
    return { ms_load_depth(c.y * (p.w >> 1u) + c.x, p.w, d, d16) };
}
fragment MsDepthStencilOut ms_load_depth_stencil_fs(float4 pos [[position]], uint s [[sample_id]],
                                                    constant uint4& p [[buffer(0)]],
                                                    device const float* d [[buffer(1)]],
                                                    device const ushort* d16 [[buffer(2)]],
                                                    device const uchar* stencil [[buffer(3)]]) {
    const uint2 c = ms_place(pos, p.z + s, p.xy);
    const uint at = c.y * (p.w >> 1u) + c.x;
    return { ms_load_depth(at, p.w, d, d16), stencil[at] };
}
/* (swvm) The resolve of 8 samples: their average. */
fragment float4 ms_resolve_eight_fs(float4 pos [[position]], texture2d_ms<float, access::read> src [[texture(0)]],
                                    texture2d_ms<float, access::read> later [[texture(1)]]) {
    const uint2 c = uint2(pos.xy);
    float4 sum = 0.0f;
    for (uint s = 0u; s < 4u; s++) sum += src.read(c, s) + later.read(c, s);
    return sum * 0.125f;
}
struct MsStencilOut { uint stencil [[stencil]]; };
fragment MsStencilOut ms_load_stencil_fs(float4 pos [[position]], uint s [[sample_id]], constant uint4& p [[buffer(0)]],
                                         device const uchar* stencil [[buffer(3)]]) {
    const uint2 c = ms_place(pos, p.z + s, p.xy);
    return { stencil[c.y * (p.w >> 1u) + c.x] };
}
fragment MsStencilOut ms_stencil_fs(float4 pos [[position]], device const uchar* stencil [[buffer(0)]],
                                    constant uint& row [[buffer(1)]]) {
    const uint2 c = uint2(pos.xy);
    return { stencil[c.y * row + c.x] };
}
)";
/*
 * Depth targets in memory: a zeta format's texels as words (a texture of R8/R16/R32/RG32 uint, which the
 * detiler tiles), packed from or unpacked to a buffer of the target's depth (float, or 16-bit unorm) and one of
 * its stencil (a byte each), which blits copy from or to the target. Unorm 24 depth as the hardware keeps it.
 */
static NSString *const kDepthMslSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct DepthParams { uint format; uint width; uint height; };
/* (swvm) A depth as the hardware stores it in 24 bits: as surface.cc's depth_unorm24. */
static uint depth_unorm24(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 1.0f) return 0xffffffu;
    const uint b = as_type<uint>(x);
    const int e = int(b >> 23) - 127;
    const ulong m = ulong((b & 0x7fffffu) | 0x800000u);
    if (e == -127) return 0u;
    if (e >= -4) return uint((m * 0xfffffful + (1ul << uint(22 - e))) >> uint(23 - e));
    const int shift = -e - 1;
    return shift >= 26 ? 0u : uint((m + (1ul << uint(shift - 1))) >> uint(shift));
}
kernel void depth_pack(constant DepthParams& p [[buffer(0)]], device const float* d [[buffer(1)]],
                       device const ushort* d16 [[buffer(2)]], device const uchar* s [[buffer(3)]],
                       texture2d<uint, access::write> out [[texture(0)]], uint2 c [[thread_position_in_grid]]) {
    if (c.x >= p.width || c.y >= p.height) return;
    const uint i = c.y * p.width + c.x;
    uint4 w = uint4(0);
    switch (p.format) {
    case 0x0au: w.x = as_type<uint>(d[i]); break;
    case 0x13u: w.x = d16[i]; break;
    case 0x17u: w.x = s[i]; break;
    case 0x19u: w.x = as_type<uint>(d[i]); w.y = s[i]; break;
    default: {
        const uint d24 = depth_unorm24(d[i]);
        /* (X8Z24's X byte: as unpacked, in the stencil's place.) */
        w.x = p.format == 0x14u ? (d24 << 8) | s[i] : p.format == 0x15u || p.format == 0x16u ? d24 | (uint(s[i]) << 24) : d24;
    }
    }
    out.write(w, c);
}
/*
 * A multisample target's samples, each as memory has its place (@shift; as ms_sample_at), into depth_pack's buffer:
 * depth, stencil (of stencil alone), and bytes a pixel has one of. Samples 4 to 7 in @later.
 */
struct SampleParams { uint width; uint height; uint2 shift; uint d16; };
static uint sample_at(uint2 c, uint2 shift) {
    const uint2 at = c & ((uint2(1u) << shift) - 1u);
    return (at.x & 1u) | (at.y << 1u) | ((at.x >> 1u) << 2u);
}
kernel void depth_samples(constant SampleParams& p [[buffer(0)]], device float* d [[buffer(1)]],
                          device ushort* d16 [[buffer(2)]], depth2d_ms<float, access::read> src [[texture(0)]],
                          depth2d_ms<float, access::read> later [[texture(1)]], uint2 c [[thread_position_in_grid]]) {
    if (c.x >= p.width || c.y >= p.height) return;
    const uint n = sample_at(c, p.shift), i = c.y * p.width + c.x;
    const float z = n < 4u ? src.read(c >> p.shift, n) : later.read(c >> p.shift, n - 4u);
    if (p.d16 != 0u) {
        d16[i] = ushort(rint(z * 65535.0f));
    } else {
        d[i] = z;
    }
}
kernel void stencil_samples(constant SampleParams& p [[buffer(0)]], device uchar* s [[buffer(1)]],
                            texture2d_ms<uint, access::read> src [[texture(0)]],
                            texture2d_ms<uint, access::read> later [[texture(1)]],
                            uint2 c [[thread_position_in_grid]]) {
    if (c.x >= p.width || c.y >= p.height) return;
    const uint n = sample_at(c, p.shift);
    s[c.y * p.width + c.x] = uchar(n < 4u ? src.read(c >> p.shift, n).x : later.read(c >> p.shift, n - 4u).x);
}
kernel void byte_samples(constant SampleParams& p [[buffer(0)]], device uchar* s [[buffer(1)]],
                         device const uchar* x [[buffer(2)]], uint2 c [[thread_position_in_grid]]) {
    if (c.x >= p.width || c.y >= p.height) return;
    const uint2 pixel = c >> p.shift;
    s[c.y * p.width + c.x] = x[pixel.y * (p.width >> p.shift.x) + pixel.x];
}
kernel void depth_unpack(constant DepthParams& p [[buffer(0)]], device float* d [[buffer(1)]],
                         device ushort* d16 [[buffer(2)]], device uchar* s [[buffer(3)]],
                         texture2d<uint, access::read> in [[texture(0)]], uint2 c [[thread_position_in_grid]]) {
    if (c.x >= p.width || c.y >= p.height) return;
    const uint i = c.y * p.width + c.x;
    const uint4 w = in.read(c);
    switch (p.format) {
    case 0x0au: d[i] = as_type<float>(w.x); break;
    case 0x13u: d16[i] = ushort(w.x); break;
    case 0x17u: s[i] = uchar(w.x); break;
    case 0x19u: d[i] = as_type<float>(w.x); s[i] = uchar(w.y); break;
    case 0x14u: d[i] = float(w.x >> 8) / 16777215.0f; s[i] = uchar(w.x); break;
    default: d[i] = float(w.x & 0xffffffu) / 16777215.0f; s[i] = p.format == 0x15u || p.format == 0x16u ? uchar(w.x >> 24) : uchar(0); break;
    }
}
)";
/*
 * Wide lines (FixedPipelines::wide_line_pipeline): MetalRenderer::wide_lines' quads without a stipple, a line's
 * one run of fragments one quad, in its layout (the vertex program's passthrough draws them). A line not drawn
 * gets a quad of no area.
 */
static NSString *const kWideLineMslSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct WideLineParams {
    uint words, px, py, pz, pw;
    uint lines, vid_count, last;
    float sx, sy, ox, oy, half_width;
};
static bool in_diamond(float dx, float dy) {
    const float s = abs(dx) + abs(dy);
    return s < 0.5f || (dx == 0.0f && dy == 0.5f) || (dx == 0.5f && dy == 0.0f);
}
/* The diamond-exit rule (MetalRenderer::wide_lines'): the pixel's diamond touched, the line's end not in it. */
static bool produces(float ax, float ay, float bx, float by, float cx, float cy) {
    if (in_diamond(bx - cx, by - cy)) return false;
    const float ex = bx - ax, ey = by - ay;
    float ts[4] = { 0.0f, 1.0f, 0.0f, 0.0f };
    int n = 2;
    if (ex != 0.0f) ts[n++] = clamp((cx - ax) / ex, 0.0f, 1.0f);
    if (ey != 0.0f) ts[n++] = clamp((cy - ay) / ey, 0.0f, 1.0f);
    for (int j = 0; j < n; j++) {
        if (abs(ax + ex * ts[j] - cx) + abs(ay + ey * ts[j] - cy) < 0.5f) return true;
    }
    /* The bottom or right corner on the line. */
    for (int k = 0; k < 2; k++) {
        const float qx = cx + (k ? 0.5f : 0.0f) - ax, qy = cy + (k ? 0.0f : 0.5f) - ay, dot = qx * ex + qy * ey;
        if (qx * ey - qy * ex == 0.0f && dot >= 0.0f && dot <= ex * ex + ey * ey) return true;
    }
    return false;
}
kernel void wide_line_quads(constant WideLineParams &p [[buffer(0)]], device const float *v [[buffer(1)]],
                            device const uint *prims [[buffer(2)]], device const uchar *mode [[buffer(3)]],
                            device float *out [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.lines) return;
    const ulong words = p.words;
    device const float *base = v + ulong(g.y) * p.vid_count * words;
    device const float *a = base + ulong(prims[2 * g.x]) * words, *b = base + ulong(prims[2 * g.x + 1]) * words;
    device float *o = out + (ulong(g.y) * p.lines + g.x) * 4 * words;
    float ax = p.sx * a[p.px] / a[p.pw] + p.ox, ay = p.sy * a[p.py] / a[p.pw] + p.oy;
    float bx = p.sx * b[p.px] / b[p.pw] + p.ox, by = p.sy * b[p.py] / b[p.pw] + p.oy;
    const bool xmajor = abs(bx - ax) >= abs(by - ay);
    const float whole_u0 = xmajor ? ax : ay, whole_u1 = xmajor ? bx : by;
    const float whole_v0 = xmajor ? ay : ax, whole_v1 = xmajor ? by : bx;
    /* As wide_lines': an end far outside any target is cut there, a line wholly there not drawn. */
    const float far = 1048576.0f;
    const bool drawable = a[p.pw] > 0.0f && b[p.pw] > 0.0f && isfinite(ax + ay + bx + by) && (ax != bx || ay != by) &&
                          min(whole_u0, whole_u1) <= far && max(whole_u0, whole_u1) >= -far &&
                          min(whole_v0, whole_v1) <= far && max(whole_v0, whole_v1) >= -far;
    if (!drawable) {
        for (ulong w = 0; w < 4 * words; w++) o[w] = 0.0f;
        return;
    }
    bool from_a = true;
    if (max(abs(whole_u0), abs(whole_u1)) > far) {
        const float slope = (whole_v1 - whole_v0) / (whole_u1 - whole_u0);
        from_a = abs(whole_u0) < abs(whole_u1);
        const float near_u = from_a ? whole_u0 : whole_u1, near_v = from_a ? whole_v0 : whole_v1;
        if (abs(whole_u0) > far) {
            const float u = copysign(far, whole_u0), v = near_v + slope * (u - near_u);
            ax = xmajor ? u : v;
            ay = xmajor ? v : u;
        }
        if (abs(whole_u1) > far) {
            const float u = copysign(far, whole_u1), v = near_v + slope * (u - near_u);
            bx = xmajor ? u : v;
            by = xmajor ? v : u;
        }
    }
    const float u0 = xmajor ? ax : ay, v0 = xmajor ? ay : ax, u1 = xmajor ? bx : by, v1 = xmajor ? by : bx;
    const int step = u1 > u0 ? 1 : -1;
    const int from = int(floor(u0)) - step, to = int(floor(u1)) + step;
    /*
     * The first column the rule draws, then the last: every one between them drawn too. They are next to the ends
     * (four columns do); a cut end is none of the line's, the columns there are drawn as those between.
     */
    int first = from, last = to;
    bool found[2] = { abs(whole_u0) > far, abs(whole_u1) > far };
    /* (What is left may be far away in the other direction now, where a column is no integer either.) */
    if (isfinite(v0) && isfinite(v1) && min(v0, v1) <= far && max(v0, v1) >= -far) {
        for (int pass = 0; pass < 2; pass++) {
            for (int k = 0; k < 4 && !found[pass]; k++) {
                const int U = pass ? to - k * step : from + k * step;
                const float vl = v0 + (v1 - v0) * (float(U) + 0.5f - u0) / (u1 - u0);
                /* A column the line crosses from side to side always is: not left to the test, which rounds. */
                bool drawn = (U - int(floor(u0))) * step >= 1 && (int(floor(u1)) - U) * step >= 2;
                for (int j = -1; j <= 1 && !drawn; j++) {
                    const float V = floor(vl) + float(j);
                    drawn = xmajor ? produces(ax, ay, bx, by, float(U) + 0.5f, V + 0.5f)
                                   : produces(ax, ay, bx, by, V + 0.5f, float(U) + 0.5f);
                }
                if (drawn) {
                    (pass ? last : first) = U;
                    found[pass] = true;
                }
            }
        }
    } else {
        found[0] = false;
    }
    if (!found[0] || !found[1] || (last - first) * step < 0) {
        for (ulong w = 0; w < 4 * words; w++) o[w] = 0.0f;
        return;
    }
    const float us[2] = { float(min(first, last)), float(max(first, last) + 1) };
    /* Between the ends as they were, from the nearer one if one was cut: the other's distance leaves no digits. */
    device const float *n = from_a ? a : b, *f = from_a ? b : a;
    const float n_u = from_a ? whole_u0 : whole_u1, f_u = from_a ? whole_u1 : whole_u0;
    const float qn = 1.0f / n[p.pw], qf = 1.0f / f[p.pw];
    for (int c = 0; c < 4; c++) {
        const float u = us[c == 1 || c == 2];
        const float vv = v0 + (v1 - v0) * (u - u0) / (u1 - u0) + (c < 2 ? -p.half_width : p.half_width);
        const float X = xmajor ? u : vv, Y = xmajor ? vv : u;
        const float t = (u - n_u) / (f_u - n_u);
        const float qc = max(qn + (qf - qn) * t, min(qn, qf) * 1e-3f), wc = 1.0f / qc;
        device float *d = o + ulong(c) * words;
        for (ulong w = 0; w < words; w++) {
            d[w] = mode[w] == 2u ? (p.last ? b : a)[w]
                 : mode[w] == 1u ? n[w] + (f[w] - n[w]) * t
                                 : (n[w] * qn + (f[w] * qf - n[w] * qn) * t) * wc;
        }
        const float z = n[p.pz] * qn + (f[p.pz] * qf - n[p.pz] * qn) * t;
        d[p.px] = (X - p.ox) / p.sx * wc;
        d[p.py] = (Y - p.oy) / p.sy * wc;
        d[p.pz] = z * wc;
        d[p.pw] = wc;
    }
}
)";

/*
 * TargetBlit, drawn with clear_vs over its rectangle (after rop_helpers): as the 2D engine's on the CPU (twod.cc), the
 * filter's weights too, but its sums rounded once, as they are stored.
 */
static NSString *const kBlitMslSource = @R"(
struct Blit { uint width, height, x0, y0, x1, y1; long u0, v0, du, dv; bool filter; };
static long2 blit_at(float4 pos, constant Blit& b) {
    const uint2 n = uint2(pos.xy) - uint2(b.x0, b.y0);
    return long2(b.u0 + b.du * long(n.x), b.v0 + b.dv * long(n.y));
}
static uint2 blit_texel(long2 at, constant Blit& b) {
    return uint2(uint(clamp(at.x >> 32, 0l, long(b.width) - 1)), uint(clamp(at.y >> 32, 0l, long(b.height) - 1)));
}
fragment float4 blit_fs(float4 pos [[position]], texture2d<float, access::read> src [[texture(0)]],
                        constant Blit& b [[buffer(0)]], constant uint& kind [[buffer(1)]]) {
    long2 at = blit_at(pos, b);
    if (!b.filter) {
        return swvm_unorm(src.read(blit_texel(at, b)), kind);
    }
    at -= long2(1l << 31);
    const uint2 f = uint2(uint(at.x >> 24) & 255u, uint(at.y >> 24) & 255u);
    const uint2 p = blit_texel(at, b), q = blit_texel(at + long2(1l << 32), b);
    const uint both = (f.x * f.y + 128u) >> 8;
    float4 c = src.read(p) * float(256u - f.x - f.y + both);
    /* (Those the position is between, as filter_texels: an infinity of another times its weight, 0, is no number.) */
    if (f.x) c += src.read(uint2(q.x, p.y)) * float(f.x - both);
    if (f.y) c += src.read(uint2(p.x, q.y)) * float(f.y - both);
    if (f.x && f.y) c += src.read(q) * float(both);
    return swvm_unorm(c / 256.0f, kind);
}
fragment uint4 blit_uint_fs(float4 pos [[position]], texture2d<uint, access::read> src [[texture(0)]],
                            constant Blit& b [[buffer(0)]]) {
    return src.read(blit_texel(blit_at(pos, b), b));
}
fragment int4 blit_int_fs(float4 pos [[position]], texture2d<int, access::read> src [[texture(0)]],
                          constant Blit& b [[buffer(0)]]) {
    return src.read(blit_texel(blit_at(pos, b), b));
}
)";

FixedPipelines::FixedPipelines(Core &core, id<MTLDevice> device) : core_(core), device_([device retain])
{
    @autoreleasepool {
        NSError *err = nil;
        clear_lib_ = [device_ newLibraryWithSource:kClearMslSource options:nil error:&err];
        if (clear_lib_) {
            clear_vs_ = [clear_lib_ newFunctionWithName:@"clear_vs"];
            clear_depth_vs_ = [clear_lib_ newFunctionWithName:@"clear_depth_vs"];
        }
        ms_lib_ = [device_ newLibraryWithSource:kMsMslSource options:nil error:&err];
        if (!ms_lib_) {
            core_.log("gpu: metal: multisample copy library failed: %s",
                      err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }
    /* On a thread of its own: the first time Metal sees it, it takes longer than a frame. */
    blit_lib_made_ = std::async(std::launch::async, [this]() -> id<MTLLibrary> {
        @autoreleasepool {
            NSError *err = nil;
            MTLCompileOptions *options = [[[MTLCompileOptions alloc] init] autorelease];
            options.mathMode = MTLMathModeSafe;
            const std::string source = "#include <metal_stdlib>\nusing namespace metal;\n" + rop_helpers();
            id<MTLLibrary> lib = [device_ newLibraryWithSource:[@(source.c_str()) stringByAppendingString:kBlitMslSource]
                                                       options:options
                                                         error:&err];
            if (!lib) {
                core_.log("gpu: metal: blit library failed: %s", err ? [[err localizedDescription] UTF8String] : "unknown");
            }
            return lib;
        }
    });
}

FixedPipelines::~FixedPipelines()
{
    if (blit_lib_made_.valid()) {
        blit_lib_ = blit_lib_made_.get();
    }
    for (auto &[k, p] : clear_pipelines_) {
        [p release];
    }
    [clear_vs_ release];
    [clear_depth_vs_ release];
    for (auto &[k, s] : clear_depth_states_) {
        [s release];
    }
    [clear_lib_ release];
    for (auto &[k, s] : ms_pipelines_) {
        [s release];
    }
    for (auto &[k, p] : blit_pipelines_) {
        [p release];
    }
    [blit_lib_ release];
    [ms_lib_ release];
    [depth_lib_ release];
    for (id<MTLComputePipelineState> pso : depth_pso_) {
        [pso release];
    }
    [wide_line_lib_ release];
    [wide_line_pso_ release];
    [device_ release];
}

bool FixedPipelines::ms_supported(MTLPixelFormat fmt, uint32_t samples)
{
    const uint64_t key = (uint64_t(fmt) << 8) | samples;
    auto it = ms_supported_.find(key);
    if (it == ms_supported_.end()) {
        id<MTLTexture> t = new_ms_texture(fmt, 1, 1, samples);
        it = ms_supported_.emplace(key, t != nil).first;
        [t release];
    }
    return it->second;
}

id<MTLTexture> FixedPipelines::new_ms_texture(MTLPixelFormat fmt, uint32_t width, uint32_t height, uint32_t samples)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                 width:width
                                                                                height:height
                                                                             mipmapped:NO];
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = samples;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; /* (read: resolves, ms_unpack) */
    return [device_ newTextureWithDescriptor:d];
}

id<MTLRenderPipelineState> FixedPipelines::ms_copy_pipeline(MTLPixelFormat fmt, uint32_t samples, uint32_t kind)
{
    const uint64_t key = (uint64_t(fmt) << 16) | (samples << 8) | kind;
    auto it = ms_pipelines_.find(key);
    if (it != ms_pipelines_.end()) {
        return it->second;
    }
    static NSString *const kNames[] = { @"ms_color_fs", @"ms_depth_fs", @"ms_depth_stencil_fs", @"ms_stencil_fs",
                                          @"ms_uint_fs", @"ms_int_fs", @"ms_resolve_uint_fs", @"ms_resolve_int_fs",
                                          @"ms_unpack_fs", @"ms_unpack_uint_fs", @"ms_unpack_int_fs",
                                          @"ms_resolve_eight_fs", @"ms_load_fs", @"ms_load_uint_fs", @"ms_load_int_fs",
                                          @"ms_load_depth_fs", @"ms_load_depth_stencil_fs", @"ms_load_stencil_fs" };
    id<MTLFunction> fs = ms_lib_ ? [ms_lib_ newFunctionWithName:kNames[kind]] : nil;
    id<MTLRenderPipelineState> pso = nil;
    if (fs && clear_vs_) {
        MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = clear_vs_;
        desc.fragmentFunction = fs;
        desc.rasterSampleCount = samples;
        const uint32_t depth = kind > kMsLoadColor + 2 ? kind - kMsLoadColor - 2 : kind < 4 ? kind : 0;
        if (!depth) {
            desc.colorAttachments[0].pixelFormat = fmt;
        } else {
            desc.depthAttachmentPixelFormat = depth != 3 ? fmt : MTLPixelFormatInvalid;
            desc.stencilAttachmentPixelFormat = depth != 1 ? fmt : MTLPixelFormatInvalid;
        }
        NSError *err = nil;
        pso = [device_ newRenderPipelineStateWithDescriptor:desc error:&err];
        if (!pso) {
            core_.log_once("gpu: metal: multisample copy pipeline failed: %s",
                           err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        [desc release];
    }
    [fs release];
    ms_pipelines_[key] = pso;
    return pso;
}

id<MTLRenderPipelineState> FixedPipelines::clear_pipeline(MTLPixelFormat fmt, uint32_t color_mask, NSString *fs_name,
                                                          uint32_t samples)
{
    const uint64_t key = (uint64_t(fmt) << 8) | (samples << 4) | (color_mask & 0xf);
    auto it = clear_pipelines_.find(key);
    if (it != clear_pipelines_.end()) {
        return it->second;
    }
    if (!clear_vs_) {
        return nil;
    }
    id<MTLFunction> fs = [clear_lib_ newFunctionWithName:fs_name];
    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = clear_vs_;
    desc.fragmentFunction = fs;
    desc.colorAttachments[0].pixelFormat = fmt;
    desc.rasterSampleCount = samples;
    MTLColorWriteMask mask = MTLColorWriteMaskNone;
    if (color_mask & 1) mask |= MTLColorWriteMaskRed;
    if (color_mask & 2) mask |= MTLColorWriteMaskGreen;
    if (color_mask & 4) mask |= MTLColorWriteMaskBlue;
    if (color_mask & 8) mask |= MTLColorWriteMaskAlpha;
    desc.colorAttachments[0].writeMask = mask;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [device_ newRenderPipelineStateWithDescriptor:desc error:&err];
    if (!pso) {
        core_.log_once("gpu: metal: clear pipeline failed: %s", err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    [desc release];
    [fs release];
    clear_pipelines_[key] = pso;
    return pso;
}

NSString *FixedPipelines::blit_fragment(uint32_t from, uint32_t to, bool filter)
{
    for (uint32_t f : { from, to }) {
        if (f == 0xf8 || (f >= 0xfb && f <= 0xfe)) {
            return nil; /* (their alpha: 0 or 1, whatever is stored) */
        }
    }
    const auto source = render_target_format(from), target = render_target_format(to);
    if (!source || !target || ((source->is_integer || target->is_integer) && (from != to || filter))) {
        return nil;
    }
    return !source->is_integer                                     ? @"blit_fs"
           : signed_integer(source->pixel_format) ? @"blit_int_fs"
                                                                   : @"blit_uint_fs";
}

id<MTLRenderPipelineState> FixedPipelines::blit_pipeline(uint32_t from, uint32_t to, bool filter)
{
    NSString *name = blit_fragment(from, to, filter);
    if (!name || !clear_vs_) {
        return nil;
    }
    const uint64_t key = uint64_t(from) << 32 | to; /* (one for both: the function takes @filter with the blit) */
    auto it = blit_pipelines_.find(key);
    if (it != blit_pipelines_.end()) {
        return it->second;
    }
    NSError *err = nil;
    if (blit_lib_made_.valid()) {
        blit_lib_ = blit_lib_made_.get();
    }
    id<MTLFunction> fs = [blit_lib_ newFunctionWithName:name];
    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = clear_vs_;
    desc.fragmentFunction = fs;
    desc.colorAttachments[0].pixelFormat = render_target_format(to)->pixel_format;
    id<MTLRenderPipelineState> pso = fs ? [device_ newRenderPipelineStateWithDescriptor:desc error:&err] : nil;
    if (!pso) {
        core_.log_once("gpu: metal: blit pipeline failed: %s", err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    [desc release];
    [fs release];
    blit_pipelines_[key] = pso;
    return pso;
}

uint32_t FixedPipelines::blit_kind(uint32_t from, uint32_t to, bool filter)
{
    const bool half = to == 0xca || to == 0xce || to == 0xde || to == 0xf2;
    return from == to && !filter ? kUnormNone : half ? kBlendHalf : unorm_kind(to);
}

id<MTLRenderPipelineState> FixedPipelines::depth_clear_pipeline(MTLPixelFormat fmt, bool has_depth, bool has_stencil,
                                                                uint32_t samples)
{
    const uint64_t key = (uint64_t(1) << 40) | (uint64_t(fmt) << 8) | (samples << 4) | (has_depth ? 1 : 0) |
                         (has_stencil ? 2 : 0);
    auto it = clear_pipelines_.find(key);
    if (it != clear_pipelines_.end()) {
        return it->second;
    }
    if (!clear_depth_vs_) {
        return nil;
    }
    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = clear_depth_vs_;
    desc.rasterSampleCount = samples;
    desc.depthAttachmentPixelFormat = has_depth ? fmt : MTLPixelFormatInvalid;
    desc.stencilAttachmentPixelFormat = has_stencil ? fmt : MTLPixelFormatInvalid;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [device_ newRenderPipelineStateWithDescriptor:desc error:&err];
    [desc release];
    clear_pipelines_[key] = pso;
    return pso;
}

id<MTLDepthStencilState> FixedPipelines::depth_clear_state(bool depth, bool stencil)
{
    const uint64_t key = (depth ? 1 : 0) | (stencil ? 2 : 0);
    auto it = clear_depth_states_.find(key);
    if (it != clear_depth_states_.end()) {
        return it->second;
    }
    MTLDepthStencilDescriptor *d = [[MTLDepthStencilDescriptor alloc] init];
    d.depthCompareFunction = MTLCompareFunctionAlways;
    d.depthWriteEnabled = depth;
    if (stencil) {
        MTLStencilDescriptor *s = [[MTLStencilDescriptor alloc] init];
        s.stencilCompareFunction = MTLCompareFunctionAlways;
        s.depthStencilPassOperation = MTLStencilOperationReplace;
        s.writeMask = 0xff;
        d.frontFaceStencil = s;
        d.backFaceStencil = s;
        [s release];
    }
    id<MTLDepthStencilState> state = [device_ newDepthStencilStateWithDescriptor:d];
    [d release];
    clear_depth_states_[key] = state;
    return state;
}

NSString *FixedPipelines::layer_upload_fragment(MTLPixelFormat fmt)
{
    switch (fmt) {
    case MTLPixelFormatR8Unorm: case MTLPixelFormatRG8Unorm: case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatR16Unorm: case MTLPixelFormatRG16Unorm:
    case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatR32Float:
    case MTLPixelFormatRG32Float: case MTLPixelFormatRGBA32Float:
        return @"layer_upload_f";
    case MTLPixelFormatR16Float: case MTLPixelFormatRG16Float: case MTLPixelFormatRGBA16Float:
        return @"layer_upload_h";
    case MTLPixelFormatR8Uint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRGBA8Uint:
    case MTLPixelFormatR16Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatR32Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint:
    case MTLPixelFormatRGB10A2Uint:
        return @"layer_upload_u";
    case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint:
    case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint:
    case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint:
        return @"layer_upload_i";
    default:
        return nil;
    }
}

id<MTLRenderPipelineState> FixedPipelines::layer_upload_pipeline(MTLPixelFormat fmt, NSString *fs_name)
{
    const uint64_t key = (uint64_t(2) << 40) | uint64_t(fmt);
    auto pit = clear_pipelines_.find(key);
    if (pit == clear_pipelines_.end()) {
        id<MTLFunction> vs = [ms_lib_ newFunctionWithName:@"layer_upload_vs"];
        id<MTLFunction> fs = [ms_lib_ newFunctionWithName:fs_name];
        MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = vs;
        desc.fragmentFunction = fs;
        desc.colorAttachments[0].pixelFormat = fmt;
        desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = vs && fs ? [device_ newRenderPipelineStateWithDescriptor:desc error:&err]
                                                  : nil;
        if (!pso) {
            core_.log_once("gpu: metal: layer upload pipeline failed: %s",
                           err ? [[err localizedDescription] UTF8String] : "no function");
        }
        [desc release];
        [vs release];
        [fs release];
        pit = clear_pipelines_.emplace(key, pso).first;
    }
    return pit->second;
}

id<MTLComputePipelineState> FixedPipelines::depth_pipeline(DepthKernel kernel)
{
    if (!depth_lib_) {
        MTLCompileOptions *options = [[[MTLCompileOptions alloc] init] autorelease];
        options.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        depth_lib_ = [device_ newLibraryWithSource:kDepthMslSource options:options error:&err];
        static NSString *const kNames[kDepthKernels] = { @"depth_pack", @"depth_unpack", @"depth_samples",
                                                         @"stencil_samples", @"byte_samples" };
        bool all = depth_lib_ != nil;
        for (int i = 0; depth_lib_ && i < kDepthKernels; i++) {
            id<MTLFunction> fn = [depth_lib_ newFunctionWithName:kNames[i]];
            depth_pso_[i] = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
            all = all && depth_pso_[i];
            [fn release];
        }
        if (!all) {
            core_.log("gpu: metal: depth memory library failed: %s",
                      err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }
    return depth_pso_[kernel];
}

id<MTLComputePipelineState> FixedPipelines::wide_line_pipeline()
{
    if (!wide_line_lib_) {
        MTLCompileOptions *options = [[[MTLCompileOptions alloc] init] autorelease];
        options.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        wide_line_lib_ = [device_ newLibraryWithSource:kWideLineMslSource options:options error:&err];
        id<MTLFunction> fn = [wide_line_lib_ newFunctionWithName:@"wide_line_quads"];
        wide_line_pso_ = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
        [fn release];
        if (!wide_line_pso_) {
            core_.log("gpu: metal: wide line library failed: %s",
                      err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }
    return wide_line_pso_;
}

} // namespace tegra_gpu::metal::impl
