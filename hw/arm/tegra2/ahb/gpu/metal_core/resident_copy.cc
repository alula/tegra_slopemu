/*
 * Tegra X1 GM20B GPU core: the engines' copies between surfaces, on the renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "resident_copy.h"

#include <algorithm>
#include <optional>
#include <utility>
#include <vector>

#include "core.h"

namespace tegra_gpu {

namespace {

using Runs = std::vector<std::pair<uint64_t, uint64_t>>;

/* The physical memory of all of @s. */
Runs runs_of(GpuMemory &memory, const Surface &s)
{
    uint64_t begin, end;
    s.row_span(s.width * s.bytes_per_pixel, 0, s.height, begin, end);
    return memory.mapped_runs_kept(s.address + begin, end - begin);
}

bool overlap(const Runs &a, const Runs &b)
{
    for (const auto &[pa, len] : a) {
        for (const auto &[qa, ql] : b) {
            if (pa < qa + ql && qa < pa + len) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

bool renderer_holds(const Surface &s, bool written)
{
    uint64_t begin, end;
    s.row_span(s.width * s.bytes_per_pixel, 0, s.height, begin, end);
    return s.width <= kMaxTextureSize && s.height <= kMaxTextureSize && end - begin <= kMaxSurfaceSize &&
           s.address % std::max(s.bytes_per_pixel, 4u) == 0 &&
           (!s.pitch_linear || s.pitch >= (written ? s.width * s.bytes_per_pixel : 1));
}

bool copy_between_targets(Core &core, GpuMemory &memory, const ResidentCopy &c)
{
    /* (Overlapping by their physical memory: at one address or two.) */
    if ((c.copies.empty() && !c.blit) || !renderer_holds(c.src, false) || !renderer_holds(c.dst, true) ||
        overlap(runs_of(memory, c.src), runs_of(memory, c.dst))) {
        return false;
    }
    RenderTargetCache &targets = core.targets();
    targets.begin_draw();
    Surface dst = c.dst;
    uint32_t x0 = 0, y0 = 0; /* where @dst begins in the destination */
    const bool whole = c.into.x0 == 0 && c.into.y0 == 0 && c.into.x1 == dst.width && c.into.y1 == dst.height;
    if (c.load_src && !targets.acquire(memory, c.src, c.src_format, false)) {
        return false;
    }
    uint64_t to = whole || c.load_dst ? targets.acquire(memory, dst, c.dst_format, whole, !whole) : 0;
    if (!to && !whole) {
        /*
         * Not all of it (the caller wants none, or the CPU has changed some): a target of the copy's part alone, where
         * that is a surface of its own.
         */
        const std::optional<Surface> part = dst.part(c.into);
        if (!part || !renderer_holds(*part, true)) {
            return false;
        }
        dst = *part;
        x0 = c.into.x0;
        y0 = c.into.y0;
        to = targets.acquire(memory, dst, c.dst_format, true);
    }
    /* Found again: acquiring the destination may have written back or dropped others. */
    const uint64_t from = to ? targets.find_target(memory, c.src, c.src_format) : 0;
    if (!from) {
        return false;
    }
    if (c.blit) {
        TargetBlit blit = *c.blit;
        blit.x0 -= x0;
        blit.x1 -= x0;
        blit.y0 -= y0;
        blit.y1 -= y0;
        if (!core.blit_target(from, to, blit)) {
            return false;
        }
    }
    for (size_t i = 0; i < c.copies.size(); i++) {
        const TexelCopy &t = c.copies[i];
        if (!core.copy_target(from, to, t.sx, t.sy, t.dx - x0, t.dy - y0, t.w, t.h) && i == 0) {
            return false;
        }
    }
    targets.mark_dirty(to);
    return true;
}

} // namespace tegra_gpu
