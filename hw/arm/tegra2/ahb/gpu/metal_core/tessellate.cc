/*
 * Tegra X1 GM20B GPU core: the fixed-function tessellator.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "tessellate.h"

#include "d3d11_tessellator.h"

namespace tegra_gpu {

uint32_t tessellation_primitive_vertices(uint32_t params)
{
    if (((params >> 8) & 3) == 0) {
        return 1;
    }
    return (params & 3) == 0 ? 2 : 3;
}

void tessellate(uint32_t params, const float levels[6], uint32_t base, std::vector<float> &uv,
                std::vector<uint32_t> &indices)
{
    thread_local CHWTessellator tess;
    const uint32_t domain = params & 3, spacing = (params >> 4) & 3, output = (params >> 8) & 3;
    const PIPE_TESSELLATOR_PARTITIONING partitioning = spacing == 1   ? PIPE_TESSELLATOR_PARTITIONING_FRACTIONAL_ODD
                                                       : spacing == 2 ? PIPE_TESSELLATOR_PARTITIONING_FRACTIONAL_EVEN
                                                                      : PIPE_TESSELLATOR_PARTITIONING_INTEGER;
    /*
     * Isolines' primitives are lines; others', triangles wound as the renderer has Metal's tessellator wind them (bit 8
     * MTLWindingClockwise, tessellation_bits()), which orders the domain as the reference's counter-clockwise
     * (measured: the same triangles culled).
     */
    const PIPE_TESSELLATOR_OUTPUT_PRIMITIVE primitive = output == 0     ? PIPE_TESSELLATOR_OUTPUT_POINT
                                                        : domain == 0   ? PIPE_TESSELLATOR_OUTPUT_LINE
                                                        : output & 1    ? PIPE_TESSELLATOR_OUTPUT_TRIANGLE_CCW
                                                                        : PIPE_TESSELLATOR_OUTPUT_TRIANGLE_CW;
    tess.Init(partitioning, primitive);
    switch (domain) {
    case 0: tess.TessellateIsoLineDomain(levels[0], levels[1]); break;
    case 1: tess.TessellateTriDomain(levels[0], levels[1], levels[2], levels[4]); break;
    default: tess.TessellateQuadDomain(levels[0], levels[1], levels[2], levels[3], levels[4], levels[5]); break;
    }
    const int points = tess.GetPointCount(), count = tess.GetIndexCount();
    const DOMAIN_POINT *p = tess.GetPoints();
    const int *ix = tess.GetIndices();
    for (int i = 0; i < points; i++) {
        uv.push_back(p[i].u);
        uv.push_back(p[i].v);
    }
    for (int i = 0; i < count; i++) {
        indices.push_back(base + uint32_t(ix[i]));
    }
}

} // namespace tegra_gpu
