/*
 * Tegra X1 GM20B GPU core: the engines' copies between surfaces, on the renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstdint>
#include <span>

#include "renderer.h"
#include "surface.h"

namespace tegra_gpu {

class Core;
class GpuMemory;

/* @w by @h texels from (@sx, @sy) to (@dx, @dy). */
struct TexelCopy {
    uint32_t sx, sy, dx, dy, w, h;
};

struct ResidentCopy {
    Surface src, dst;
    uint32_t src_format, dst_format; /* render targets'; the same but for a @blit */
    /* No target may have the source yet: one is made of it, from memory. */
    bool load_src;
    /* If the copies cover a part of @dst only, all of it may be made a target, the rest from memory. */
    bool load_dst;
    Rect into; /* what the copies cover of @dst, all of it */
    std::span<const TexelCopy> copies;
    const TargetBlit *blit = nullptr; /* instead of @copies: this, of @into */
};

/*
 * Whether the renderer can copy from @s as it lies in memory, or to it (@written): no larger than a texture or a
 * target's memory may be, its first texel at a word or a whole texel. Rows over one another may be read, but written
 * they have to go in order.
 * (A pitch of 0 the renderer takes for a block linear surface.)
 */
bool renderer_holds(const Surface &s, bool written);

/*
 * @c done on the renderer, between targets, the destination's then newer than memory: false if it cannot be (the
 * copy then goes through memory, which waits for what the GPU was to write there). Not between surfaces that overlap.
 */
bool copy_between_targets(Core &core, GpuMemory &memory, const ResidentCopy &c);

} // namespace tegra_gpu
