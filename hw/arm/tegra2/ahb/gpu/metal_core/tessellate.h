/*
 * Tegra X1 GM20B GPU core: the fixed-function tessellator.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstdint>
#include <vector>

namespace tegra_gpu {

/*
 * A patch tessellated as the hardware does: of SET_TESSELLATION_PARAMETERS @params (domain: isolines,
 * triangles, quads; spacing: integer, fractional odd, fractional even; output primitives: points, lines, triangles
 * clockwise or counter-clockwise), @levels GL's outer 0-3 and inner 0-1 (the patch's TessellationLodLeft..InteriorV).
 * Its domain points (u, v) appended to @uv, its primitives (as indices of those, from @base on) to @indices. By
 * D3D11's reference tessellator (d3d11_tessellator.h), which the hardware's follows, as Metal's does.
 */
void tessellate(uint32_t params, const float levels[6], uint32_t base, std::vector<float> &uv,
                std::vector<uint32_t> &indices);

/* The vertices of each primitive that @params tessellates into: 1 (points), 2 (lines) or 3. */
uint32_t tessellation_primitive_vertices(uint32_t params);

} // namespace tegra_gpu
