/*
 * Tegra X1 GM20B GPU core: Metal renderer. Draws: draw() and its plan (polygon modes, programs, targets, vertex
 * layout, pipeline states, captures), the plain path, what follows each draw.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

/*
 * The vertex ids a draw's elements give, from the first: its indices (not offset by the base vertex), or its
 * vertices; kRestartElement where the indices restart a primitive.
 */
inline std::vector<uint32_t> draw_elements(const DrawCall &call, const ReadBytes &indices, bool restart,
                                           uint32_t restart_index)
{
    std::vector<uint32_t> e(call.count);
    if (!call.indexed) {
        for (uint32_t k = 0; k < call.count; k++) {
            e[k] = call.first + k;
        }
        return e;
    }
    const uint32_t size = 1u << std::min(call.index_format, 2u);
    e.resize(std::min<size_t>(call.count, indices.size() / size));
    for (size_t k = 0; k < e.size(); k++) {
        uint32_t v = 0;
        std::memcpy(&v, indices.data() + k * size, size);
        e[k] = restart && v == restart_index ? kRestartElement : v;
    }
    return e;
}

/*
 * The primitives a draw's @elements make, as the hardware assembles them (OpenGL's rules, in the order of each
 * one's vertices too): each primitive's elements appended to @out. A restart begins the topology again. With
 * @adjacency, those of the adjacency topologies with their adjacent vertices, as a geometry program takes them in;
 * else their own only. Patches of @patch_vertices each (none if 0). Returns the vertices each has, 0 for a topology
 * not assembled.
 */
inline uint32_t assemble_primitives(Topology topology, bool adjacency, const std::vector<uint32_t> &elements,
                                    std::vector<uint32_t> &out, uint32_t patch_vertices = 0)
{
    uint32_t vpp = 0;
    switch (topology) {
    case Topology::Points: vpp = 1; break;
    case Topology::Lines:
    case Topology::LineLoop:
    case Topology::LineStrip: vpp = 2; break;
    case Topology::Triangles:
    case Topology::TriangleStrip:
    case Topology::TriangleFan:
    case Topology::Quads:
    case Topology::QuadStrip:
    case Topology::Polygon: vpp = 3; break;
    case Topology::LinesAdjacency:
    case Topology::LineStripAdjacency: vpp = adjacency ? 4 : 2; break;
    case Topology::TrianglesAdjacency:
    case Topology::TriangleStripAdjacency: vpp = adjacency ? 6 : 3; break;
    case Topology::Patches: vpp = patch_vertices; break;
    default: return 0;
    }
    if (!vpp) {
        return 0;
    }
    for (size_t start = 0; start < elements.size();) {
        size_t end = start;
        while (end < elements.size() && elements[end] != kRestartElement) {
            end++;
        }
        const uint32_t *v = elements.data() + start;
        const size_t n = end - start;
        const auto put = [&](std::initializer_list<size_t> ks) {
            for (size_t k : ks) {
                out.push_back(v[k]);
            }
        };
        switch (topology) {
        case Topology::Points:
            for (size_t k = 0; k < n; k++) {
                put({ k });
            }
            break;
        case Topology::Patches:
            for (size_t k = 0; k + vpp <= n; k += vpp) {
                out.insert(out.end(), v + k, v + k + vpp);
            }
            break;
        case Topology::Lines:
            for (size_t k = 0; k + 1 < n; k += 2) {
                put({ k, k + 1 });
            }
            break;
        case Topology::LineLoop:
        case Topology::LineStrip:
            for (size_t k = 0; k + 1 < n; k++) {
                put({ k, k + 1 });
            }
            if (topology == Topology::LineLoop && n >= 2) {
                put({ n - 1, 0 });
            }
            break;
        case Topology::Triangles:
            for (size_t k = 0; k + 2 < n; k += 3) {
                put({ k, k + 1, k + 2 });
            }
            break;
        case Topology::TriangleStrip:
        case Topology::QuadStrip: /* drawn as a triangle strip */
            for (size_t k = 0; k + 2 < n; k++) {
                (k & 1) ? put({ k + 1, k, k + 2 }) : put({ k, k + 1, k + 2 });
            }
            break;
        case Topology::TriangleFan:
        case Topology::Polygon:
            for (size_t k = 1; k + 1 < n; k++) {
                put({ 0, k, k + 1 });
            }
            break;
        case Topology::Quads:
            for (size_t k = 0; k + 3 < n; k += 4) {
                put({ k, k + 1, k + 2 });
                put({ k, k + 2, k + 3 });
            }
            break;
        case Topology::LinesAdjacency:
            for (size_t k = 0; k + 3 < n; k += 4) {
                adjacency ? put({ k, k + 1, k + 2, k + 3 }) : put({ k + 1, k + 2 });
            }
            break;
        case Topology::LineStripAdjacency:
            for (size_t k = 1; k + 2 < n; k++) {
                adjacency ? put({ k - 1, k, k + 1, k + 2 }) : put({ k, k + 1 });
            }
            break;
        case Topology::TrianglesAdjacency:
            for (size_t k = 0; k + 5 < n; k += 6) {
                adjacency ? put({ k, k + 1, k + 2, k + 3, k + 4, k + 5 }) : put({ k, k + 2, k + 4 });
            }
            break;
        case Topology::TriangleStripAdjacency: {
            /*
             * OpenGL's table of them (4.6, 10.1.13), from 1: the triangle's vertices first, second and third, each
             * after the one adjacent to its edge before (the geometry program's order).
             */
            const size_t count = n >= 6 ? (n - 4) / 2 : 0;
            for (size_t i = 0; i < count; i++) {
                size_t a[6];
                if (count == 1) {
                    a[0] = 1, a[1] = 2, a[2] = 3, a[3] = 6, a[4] = 5, a[5] = 4;
                } else if (i == 0) {
                    a[0] = 1, a[1] = 2, a[2] = 3, a[3] = 7, a[4] = 5, a[5] = 4;
                } else {
                    const size_t last = i == count - 1 ? 2 * i + 6 : 2 * i + 7;
                    if (i & 1) {
                        a[0] = 2 * i + 3, a[1] = 2 * i - 1, a[2] = 2 * i + 1, a[3] = 2 * i + 4, a[4] = 2 * i + 5;
                        a[5] = last;
                    } else {
                        a[0] = 2 * i + 1, a[1] = 2 * i - 1, a[2] = 2 * i + 3, a[3] = last, a[4] = 2 * i + 5;
                        a[5] = 2 * i + 4;
                    }
                }
                adjacency ? put({ a[0] - 1, a[1] - 1, a[2] - 1, a[3] - 1, a[4] - 1, a[5] - 1 })
                          : put({ a[0] - 1, a[2] - 1, a[4] - 1 });
            }
            break;
        }
        default:
            break;
        }
        start = end + 1;
    }
    return vpp;
}

/*
 * For flat inputs: the lines and triangles a draw's @elements make, each with its provoking vertex first (Metal's).
 * OpenGL's table (4.6, 13.2; the console's own, raster_probe provoking): of a line, a triangle and a strip's or fan's
 * triangle its first vertex or (@last) its last in OpenGL's order (a fan's first is the one after the centre); of a
 * quad, both its triangles', the first or last of the quad's four; of a polygon, always its first. Triangles keep their
 * winding (rotated, a quad split around its provoking vertex). Returns the vertices each has, 0 for the topologies it
 * doesn't take (points, adjacency, patches).
 */
inline uint32_t provoking_primitives(Topology topology, bool last, const std::vector<uint32_t> &elements,
                                     std::vector<uint32_t> &out)
{
    uint32_t vpp = 0;
    switch (topology) {
    case Topology::Lines:
    case Topology::LineLoop:
    case Topology::LineStrip: vpp = 2; break;
    case Topology::Triangles:
    case Topology::TriangleStrip:
    case Topology::TriangleFan:
    case Topology::Quads:
    case Topology::QuadStrip:
    case Topology::Polygon: vpp = 3; break;
    default: return 0;
    }
    for (size_t start = 0; start < elements.size();) {
        size_t end = start;
        while (end < elements.size() && elements[end] != kRestartElement) {
            end++;
        }
        const uint32_t *v = elements.data() + start;
        const size_t n = end - start;
        /* A primitive in OpenGL's order, its provoking vertex the one at @p. */
        const auto line = [&](size_t a, size_t b, size_t p) {
            out.push_back(v[p ? b : a]);
            out.push_back(v[p ? a : b]);
        };
        const auto tri = [&](size_t a, size_t b, size_t c, size_t p) {
            const size_t t[3] = { a, b, c };
            for (size_t i = 0; i < 3; i++) {
                out.push_back(v[t[(p + i) % 3]]);
            }
        };
        /* A quad (a b c d in its edges' order) as two triangles fanned from its vertex at @p. */
        const auto quad = [&](size_t a, size_t b, size_t c, size_t d, size_t p) {
            const size_t q[4] = { a, b, c, d };
            tri(q[p], q[(p + 1) % 4], q[(p + 2) % 4], 0);
            tri(q[p], q[(p + 2) % 4], q[(p + 3) % 4], 0);
        };
        switch (topology) {
        case Topology::Lines:
            for (size_t k = 0; k + 1 < n; k += 2) {
                line(k, k + 1, last);
            }
            break;
        case Topology::LineLoop:
        case Topology::LineStrip:
            for (size_t k = 0; k + 1 < n; k++) {
                line(k, k + 1, last);
            }
            if (topology == Topology::LineLoop && n >= 2) {
                line(n - 1, 0, last);
            }
            break;
        case Topology::Triangles:
            for (size_t k = 0; k + 2 < n; k += 3) {
                tri(k, k + 1, k + 2, last ? 2 : 0);
            }
            break;
        case Topology::TriangleStrip:
            for (size_t k = 0; k + 2 < n; k++) {
                (k & 1) ? tri(k + 1, k, k + 2, last ? 2 : 1) : tri(k, k + 1, k + 2, last ? 2 : 0);
            }
            break;
        case Topology::TriangleFan:
        case Topology::Polygon:
            for (size_t k = 1; k + 1 < n; k++) {
                tri(0, k, k + 1, topology == Topology::Polygon ? 0 : last ? 2 : 1);
            }
            break;
        case Topology::Quads:
            for (size_t k = 0; k + 3 < n; k += 4) {
                quad(k, k + 1, k + 2, k + 3, last ? 3 : 0);
            }
            break;
        case Topology::QuadStrip:
            for (size_t k = 0; k + 3 < n; k += 2) {
                quad(k, k + 1, k + 3, k + 2, last ? 2 : 0);
            }
            break;
        default:
            break;
        }
        start = end + 1;
    }
    return vpp;
}

std::vector<std::vector<uint32_t>> MetalRenderer::points_of_face(const EngineRegs &r,
                                                                 const Shader::Backend::MSL::CaptureLayout &layout,
                                                                 id<MTLBuffer> cap, const std::vector<uint32_t> &prims,
                                                                 uint32_t vid_base, uint32_t vid_count,
                                                                 uint32_t instances)
{
    std::vector<std::vector<uint32_t>> lists(instances);
    const auto *v = static_cast<const float *>([cap contents]) + Shader::Backend::MSL::kCaptureHeaderWords;
    const FaceTest face(r, layout);
    for (uint32_t i = 0; i < instances; i++) {
        for (size_t k = 0; k + 2 < prims.size(); k += 3) {
            const float *base = v + size_t(i) * vid_count * layout.words;
            if (face.kept(base + size_t(prims[k]) * layout.words, base + size_t(prims[k + 1]) * layout.words,
                          base + size_t(prims[k + 2]) * layout.words)) {
                for (int c = 0; c < 3; c++) {
                    lists[i].push_back(prims[k + c] + vid_base);
                }
            }
        }
    }
    return lists;
}

/* How each word of what @layout lays out is made at a rebuilt primitive's corner, as @fs interpolates it. */
enum : uint8_t { kSmooth, kLinear, kFlat }; /* perspective-correct, linearly (noperspective), the provoking vertex's */
static std::vector<uint8_t> word_modes(const Shader::Info &fs, const Shader::Backend::MSL::CaptureLayout &layout)
{
    using Shader::IR::Attribute;
    std::vector<uint8_t> mode(layout.words, kSmooth);
    for (uint32_t i = 0; i < Shader::IR::NUM_GENERICS; i++) {
        const int g = layout.offset[static_cast<size_t>(Attribute::Generic0X + i * 4)];
        if (g < 0) {
            continue;
        }
        const uint8_t m = fs.interpolation[i] == Shader::Interpolation::Flat            ? kFlat
                          : fs.interpolation[i] == Shader::Interpolation::NoPerspective ? kLinear
                                                                                         : kSmooth;
        std::fill_n(mode.begin() + g, 4, m);
    }
    return mode;
}

void MetalRenderer::fill_rectangles(const EngineRegs &r, const Shader::Info &fs,
                                    const Shader::Backend::MSL::CaptureLayout &layout, const float *v,
                                    const std::vector<uint32_t> &prims, uint32_t vid_count, uint32_t instances,
                                    std::vector<float> &out, std::vector<uint32_t> &indices)
{
    using Shader::IR::Attribute;
    const auto at = [&](Attribute a) { return layout.offset[static_cast<size_t>(a)]; };
    const int px = at(Attribute::PositionX), py = at(Attribute::PositionY), pz = at(Attribute::PositionZ),
              pw = at(Attribute::PositionW);
    if (px < 0 || py < 0 || pz < 0 || pw < 0) {
        return;
    }
    const std::vector<uint8_t> mode = word_modes(fs, layout);
    const uint32_t provoking = (r[kProvokingVertexLast] & 1) ? 2 : 0;
    const size_t words = layout.words;
    for (uint32_t i = 0; i < instances; i++) {
        const float *base = v + size_t(i) * vid_count * words;
        for (size_t k = 0; k + 2 < prims.size(); k += 3) {
            const float *p[3] = { base + size_t(prims[k]) * words, base + size_t(prims[k + 1]) * words,
                                  base + size_t(prims[k + 2]) * words };
            const uint32_t first = uint32_t(out.size() / words);
            if (!(p[0][pw] > 0.0f && p[1][pw] > 0.0f && p[2][pw] > 0.0f)) {
                for (const float *q : p) {
                    out.insert(out.end(), q, q + words);
                }
                indices.insert(indices.end(), { first, first + 1, first + 2 });
                continue;
            }
            double x[3], y[3], q[3];
            for (int c = 0; c < 3; c++) {
                q[c] = 1.0 / p[c][pw];
                x[c] = p[c][px] * q[c];
                y[c] = p[c][py] * q[c];
            }
            const double dx1 = x[1] - x[0], dy1 = y[1] - y[0], dx2 = x[2] - x[0], dy2 = y[2] - y[0];
            const double det = dx1 * dy2 - dx2 * dy1;
            if (det == 0.0 || !std::isfinite(det)) {
                continue;
            }
            /* A value over the triangle's plane: f0, f1, f2 at its vertices, at (cx, cy). */
            const auto plane = [&](double f0, double f1, double f2, double cx, double cy) {
                const double a = ((f1 - f0) * dy2 - (f2 - f0) * dy1) / det;
                const double b = ((f2 - f0) * dx1 - (f1 - f0) * dx2) / det;
                return f0 + a * (cx - x[0]) + b * (cy - y[0]);
            };
            const double x0 = std::min({ x[0], x[1], x[2] }), x1 = std::max({ x[0], x[1], x[2] });
            const double y0 = std::min({ y[0], y[1], y[2] }), y1 = std::max({ y[0], y[1], y[2] });
            /* Counter-clockwise (as det > 0 is), else the other way round: the face the triangle's. */
            const double cx[4] = { x0, x1, x1, x0 };
            const double cy[4] = { y0, y0, y1, y1 };
            static constexpr int ccw[4] = { 0, 1, 2, 3 }, cw[4] = { 0, 3, 2, 1 };
            const int *order = det > 0.0 ? ccw : cw;
            const double q_min = std::min({ q[0], q[1], q[2] });
            for (int n = 0; n < 4; n++) {
                const double X = cx[order[n]], Y = cy[order[n]];
                /* 1/w over the plane, kept in front of the eye (past where it is not, the plane is the far one's). */
                const double qc = std::max(plane(q[0], q[1], q[2], X, Y), q_min * 1e-3);
                const double wc = 1.0 / qc;
                const size_t o = out.size();
                out.resize(o + words);
                float *d = out.data() + o;
                for (size_t w = 0; w < words; w++) {
                    const double f0 = p[0][w], f1 = p[1][w], f2 = p[2][w];
                    d[w] = float(mode[w] == kFlat     ? p[provoking][w]
                                 : mode[w] == kLinear ? plane(f0, f1, f2, X, Y)
                                                      : plane(f0 * q[0], f1 * q[1], f2 * q[2], X, Y) * wc);
                }
                const double z = plane(p[0][pz] * q[0], p[1][pz] * q[1], p[2][pz] * q[2], X, Y);
                d[px] = float(X * wc);
                d[py] = float(Y * wc);
                d[pz] = float(z * wc);
                d[pw] = float(wc);
            }
            indices.insert(indices.end(), { first, first + 1, first + 2, first, first + 2, first + 3 });
        }
    }
}

void MetalRenderer::conservative_primitives(const EngineRegs &r, const Shader::Info &fs,
                                            const Shader::Backend::MSL::CaptureLayout &layout, const float *v,
                                            const std::vector<uint32_t> &prims, bool lines, uint32_t vid_count,
                                            uint32_t instances, const MTLViewport &vp, float clip_y_scale,
                                            uint32_t dilation, bool samples, uint32_t smooth, std::vector<float> &out,
                                            std::vector<uint32_t> &indices, std::vector<uint32_t> &records)
{
    using Shader::IR::Attribute;
    const auto at = [&](Attribute a) { return layout.offset[static_cast<size_t>(a)]; };
    const int px = at(Attribute::PositionX), py = at(Attribute::PositionY), pz = at(Attribute::PositionZ),
              pw = at(Attribute::PositionW);
    if (px < 0 || py < 0 || pz < 0 || pw < 0) {
        return;
    }
    const std::vector<uint8_t> mode = word_modes(fs, layout);
    const size_t words = layout.words;
    /* Window position <-> the capture's x / w, y / w (Metal's viewport, the y the shader's clip_y_scale flips). */
    const double hx = vp.width * 0.5, hy = vp.height * 0.5;
    const auto window = [&](const float *q, int64_t &X, int64_t &Y) {
        const double wx = vp.originX + (q[px] / q[pw] + 1.0) * hx;
        const double wy = vp.originY + (1.0 - q[py] / q[pw] * clip_y_scale) * hy;
        if (!(std::fabs(wx) < 1e6 && std::fabs(wy) < 1e6)) {
            return false;
        }
        /* In 1/512 pixels, at the console's precision (1/256). */
        X = 2 * int64_t(std::llround(wx * 256.0));
        Y = 2 * int64_t(std::llround(wy * 256.0));
        return true;
    };
    const auto ndc = [&](double wx, double wy, double &nx, double &ny) {
        nx = (wx - vp.originX) / hx - 1.0;
        ny = (1.0 - (wy - vp.originY) / hy) * clip_y_scale;
    };
    /* The pixel square's half size, in 1/512 pixels: half a pixel, a quarter more each dilation step (samples: 0). */
    const int64_t h = samples || smooth ? 0 : 256 + 128 * int64_t(dilation);
    /* The rectangle past the box: 1/64 pixel (Metal covering every centre on its border), samples' half a pixel more. */
    const int64_t margin = samples ? 256 + 8 : 8;
    using Edges = int64_t[4][3];
    float smooth_rec[8] = {}; /* (smooth: the record after the box) */
    const auto record = [&](const int32_t box[4], const Edges &e, int copies) {
        uint32_t rec[Shader::Backend::MSL::kConservativeRecordWords] = {};
        std::memcpy(rec, box, 16);
        if (smooth) {
            std::memcpy(rec + 4, smooth_rec, sizeof(smooth_rec));
        }
        for (int i = 0; i < 4 && !smooth; i++) {
            rec[4 + 4 * i] = uint32_t(int32_t(e[i][0]));
            rec[5 + 4 * i] = uint32_t(int32_t(e[i][1]));
            rec[6 + 4 * i] = uint32_t(uint64_t(e[i][2]));
            rec[7 + 4 * i] = uint32_t(uint64_t(e[i][2]) >> 32);
        }
        for (int c = 0; c < copies; c++) {
            records.insert(records.end(), std::begin(rec), std::end(rec));
        }
    };
    /*
     * The rectangle around the box @X, @Y (+-h, and 1/64 pixel more, so that Metal covers every centre on its
     * border), its attributes over the plane of @p (in front of the eye), and its record (@e).
     */
    const auto rectangle = [&](const float *p[3], uint32_t provoking, const int64_t *X, const int64_t *Y, int n,
                               const Edges &e) {
        double x[3], y[3], q[3];
        for (int c = 0; c < 3; c++) {
            q[c] = 1.0 / p[c][pw];
            x[c] = p[c][px] * q[c];
            y[c] = p[c][py] * q[c];
        }
        const double dx1 = x[1] - x[0], dy1 = y[1] - y[0], dx2 = x[2] - x[0], dy2 = y[2] - y[0];
        const double det = dx1 * dy2 - dx2 * dy1;
        if (det == 0.0 || !std::isfinite(det)) {
            return;
        }
        const int32_t box[4] = { int32_t(*std::min_element(X, X + n) - h), int32_t(*std::min_element(Y, Y + n) - h),
                                 int32_t(*std::max_element(X, X + n) + h), int32_t(*std::max_element(Y, Y + n) + h) };
        double cx[2], cy[2];
        ndc(double(box[0] - margin) / 512.0, double(box[1] - margin) / 512.0, cx[0], cy[0]);
        ndc(double(box[2] + margin) / 512.0, double(box[3] + margin) / 512.0, cx[1], cy[1]);
        const double x0 = std::min(cx[0], cx[1]), x1 = std::max(cx[0], cx[1]);
        const double y0 = std::min(cy[0], cy[1]), y1 = std::max(cy[0], cy[1]);
        const auto plane = [&](double f0, double f1, double f2, double X_, double Y_) {
            const double a = ((f1 - f0) * dy2 - (f2 - f0) * dy1) / det;
            const double b = ((f2 - f0) * dx1 - (f1 - f0) * dx2) / det;
            return f0 + a * (X_ - x[0]) + b * (Y_ - y[0]);
        };
        /* Counter-clockwise (as det > 0 is), else the other way round: the face the primitive's. */
        const double rx[4] = { x0, x1, x1, x0 }, ry[4] = { y0, y0, y1, y1 };
        static constexpr int ccw[4] = { 0, 1, 2, 3 }, cw[4] = { 0, 3, 2, 1 };
        const int *order = det > 0.0 ? ccw : cw;
        const double q_min = std::min({ q[0], q[1], q[2] });
        const uint32_t first = uint32_t(out.size() / words);
        for (int c = 0; c < 4; c++) {
            const double RX = rx[order[c]], RY = ry[order[c]];
            const double qc = std::max(plane(q[0], q[1], q[2], RX, RY), q_min * 1e-3);
            const double wc = 1.0 / qc;
            const size_t o = out.size();
            out.resize(o + words);
            float *d = out.data() + o;
            for (size_t w = 0; w < words; w++) {
                const double f0 = p[0][w], f1 = p[1][w], f2 = p[2][w];
                d[w] = float(mode[w] == kFlat     ? p[provoking][w]
                             : mode[w] == kLinear ? plane(f0, f1, f2, RX, RY)
                                                  : plane(f0 * q[0], f1 * q[1], f2 * q[2], RX, RY) * wc);
            }
            const double z = plane(p[0][pz] * q[0], p[1][pz] * q[1], p[2][pz] * q[2], RX, RY);
            d[px] = float(RX * wc);
            d[py] = float(RY * wc);
            d[pz] = float(z * wc);
            d[pw] = float(wc);
        }
        indices.insert(indices.end(), { first, first + 1, first + 2, first, first + 2, first + 3 });
        record(box, e, 2);
    };
    /* An edge: a centre c passes if n.c <= k + h (|nx| + |ny|), its square then touching the edge's half-plane. */
    const auto edge = [&](int64_t *e, int64_t nx, int64_t ny, int64_t k) {
        e[0] = nx;
        e[1] = ny;
        e[2] = k + h * (std::llabs(nx) + std::llabs(ny));
    };
    const uint32_t provoking = (r[kProvokingVertexLast] & 1) ? 2 : 0;
    if (smooth) {
        /* Shader::smooth_primitives' ramps: A, S of SET_LINE_SMOOTH_PARAMETERS' falloffs. */
        static constexpr float kLineA[3] = { 8.0f, 9.0f, 10.0f }, kLineS[3] = { 16.0f, 12.0f, 10.0f };
        static constexpr float kLineDrop[3] = { 1.0f / 64.0f, 17.0f / 64.0f, 20.0f / 64.0f };
        const uint32_t blur = std::min(r[kLineSmoothParameters] & 3, 2u);
        const int ps = at(Attribute::PointSize);
        const bool program_size = (r[kPointSizeAttribute] & 1) && ps >= 0;
        const size_t step = smooth == 1 ? 2 : 1;
        float corners[3][256];
        if (words > 256) {
            return;
        }
        for (uint32_t i = 0; i < instances; i++) {
            const float *base = v + size_t(i) * vid_count * words;
            for (size_t k = 0; k + step <= prims.size(); k += step) {
                const float *a = base + size_t(prims[k]) * words, *b = base + size_t(prims[k + step - 1]) * words;
                int64_t AX, AY, BX, BY;
                if (!(a[pw] > 0.0f && b[pw] > 0.0f) || !window(a, AX, AY) || !window(b, BX, BY)) {
                    continue;
                }
                const double ax = AX / 512.0, ay = AY / 512.0, bx = BX / 512.0, by = BY / 512.0;
                /* The corners (in pixels) past every pixel centre it can cover; an offset across, for the plane. */
                double cx[4], cy[4], ox, oy;
                const float *prov = (provoking && step == 2) ? b : a;
                if (smooth == 1) {
                    const double dx = bx - ax, dy = by - ay, len = std::hypot(dx, dy);
                    if (len == 0.0) {
                        continue;
                    }
                    const float hw = line_width(r) * 0.5f, A = kLineA[blur], S = kLineS[blur];
                    const double g = std::max((A - 1.0) / S, 0.66) + 1.0 / 16.0, side = hw + g;
                    const double ux = dx / len, uy = dy / len;
                    for (int c = 0; c < 4; c++) {
                        const double along = c == 1 || c == 2 ? len + g : -g, across = c < 2 ? -side : side;
                        cx[c] = ax + ux * along - uy * across;
                        cy[c] = ay + uy * along + ux * across;
                    }
                    ox = -uy;
                    oy = ux;
                    const float rec[8] = { float(ax), float(ay), float(bx), float(by), hw, A, S, kLineDrop[blur] };
                    std::copy_n(rec, 8, smooth_rec);
                } else {
                    const double size = program_size ? a[ps] : reg_float(r, kPointSize);
                    if (!(size > 0.0 && size < 1e5)) {
                        continue;
                    }
                    if (smooth == 3) {
                        /* Conservative: the pixels whose centre's offset from the centre moved up and left a 32nd,
                         * floored to 16ths, has a square at most r^2 + c, c as measured at these sizes and dilations
                         * (between them, and past them, linear in the size). */
                        static constexpr float kSizes[5] = { 1.0f, 2.5f, 4.0f, 6.0f, 9.0f };
                        static constexpr float kConservativePoints[4][5] = {
                            { 3.2168f, 4.2793f, 5.4355f, 6.8438f, 9.3438f },
                            { 3.9043f, 5.3730f, 6.9668f, 8.8125f, 12.0625f },
                            { 4.5605f, 6.3418f, 8.5605f, 11.0625f, 15.0938f },
                            { 5.4725f, 7.8750f, 10.2188f, 13.2813f, 17.5938f },
                        };
                        const float *t = kConservativePoints[std::min(dilation, 3u)];
                        size_t k = 0;
                        while (k + 2 < std::size(kSizes) && size > kSizes[k + 1]) {
                            k++;
                        }
                        const double rad = size * 0.5;
                        const double c = t[k] + (t[k + 1] - t[k]) * (size - kSizes[k]) / (kSizes[k + 1] - kSizes[k]);
                        const double T = std::max(rad * rad + c, 0.0), g = std::sqrt(T) + 0.125;
                        const double px0 = ax - 1.0 / 32.0, py0 = ay - 1.0 / 32.0;
                        for (int c4 = 0; c4 < 4; c4++) {
                            cx[c4] = px0 + (c4 == 1 || c4 == 2 ? g : -g);
                            cy[c4] = py0 + (c4 < 2 ? -g : g);
                        }
                        ox = 1.0;
                        oy = 0.0;
                        const float rec[8] = { float(px0), float(py0), float(T), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                        std::copy_n(rec, 8, smooth_rec);
                    } else {
                    /* Level floor(16 (r^2 + a - d^2) / (size + b)), d from the centre moved up and left a 32nd and
                     * then onto the 32nd grid; a and b as fitted at these sizes, between them interpolated
                     * (Shader::smooth_primitives, FINDINGS "Smoothing"). */
                    static constexpr float kPointRamps[][3] = {
                        { 1.0f, 1.98f, 3.77f }, { 1.5f, 2.38f, 3.63f }, { 2.5f, 3.04f, 2.01f }, { 3.0f, 2.96f, 1.91f },
                        { 4.0f, 3.05f, 2.00f }, { 6.0f, 2.90f, 2.03f }, { 7.0f, 2.95f, 2.10f }, { 9.0f, 3.13f, 2.29f },
                        { 13.0f, 2.81f, 2.06f }, { 24.0f, 1.99f, 1.46f },
                    };
                    constexpr size_t n = std::size(kPointRamps);
                    size_t j = 0;
                    while (j + 2 < n && size > kPointRamps[j + 1][0]) {
                        j++;
                    }
                    const float *lo = kPointRamps[j], *hi = kPointRamps[j + 1];
                    const double f = std::clamp((size - lo[0]) / (hi[0] - lo[0]), 0.0, 1.0);
                    const double rad = size * 0.5, A = rad * rad + lo[1] + (hi[1] - lo[1]) * f;
                    const double B = size + lo[2] + (hi[2] - lo[2]) * f, g = std::sqrt(A) + 1.0 / 16.0;
                    const double px0 = std::ceil((ax - 1.0 / 32.0) * 32.0) / 32.0;
                    const double py0 = std::ceil((ay - 1.0 / 32.0) * 32.0) / 32.0;
                    for (int c = 0; c < 4; c++) {
                        cx[c] = px0 + (c == 1 || c == 2 ? g : -g);
                        cy[c] = py0 + (c < 2 ? -g : g);
                    }
                    ox = 1.0;
                    oy = 0.0;
                    const float rec[8] = { float(px0), float(py0), float(A), float(16.0 / B), 0.0f, 0.0f, 0.0f, 0.0f };
                    std::copy_n(rec, 8, smooth_rec);
                    }
                }
                int64_t X[4], Y[4];
                for (int c = 0; c < 4; c++) {
                    X[c] = std::llround(cx[c] * 512.0);
                    Y[c] = std::llround(cy[c] * 512.0);
                }
                /* The attributes' plane: the ends (a point: itself, moved along) and a corner across, flat ones the
                 * provoking vertex's. */
                const float *ends[3] = { a, step == 2 ? b : a, step == 2 ? b : a };
                const double sx[3] = { 0.0, 0.0, ox }, sy[3] = { 0.0, step == 2 ? 0.0 : 1.0, oy };
                for (int c = 0; c < 3; c++) {
                    float *d = corners[c];
                    std::copy(ends[c], ends[c] + words, d);
                    for (size_t w = 0; w < words; w++) {
                        if (mode[w] == kFlat) {
                            d[w] = prov[w];
                        }
                    }
                    const double wv = ends[c][pw];
                    d[px] = float(ends[c][px] + sx[c] / hx * wv);
                    d[py] = float(ends[c][py] - sy[c] / hy * clip_y_scale * wv);
                }
                static const Edges none = {};
                const float *p[3] = { corners[0], corners[1], corners[2] };
                rectangle(p, 0, X, Y, 4, none);
            }
        }
        return;
    }
    for (uint32_t i = 0; i < instances; i++) {
        const float *base = v + size_t(i) * vid_count * words;
        if (!lines) {
            for (size_t k = 0; k + 2 < prims.size(); k += 3) {
                const float *p[3] = { base + size_t(prims[k]) * words, base + size_t(prims[k + 1]) * words,
                                      base + size_t(prims[k + 2]) * words };
                if (!(p[0][pw] > 0.0f && p[1][pw] > 0.0f && p[2][pw] > 0.0f)) {
                    /* As it is, every pixel passing. */
                    const uint32_t first = uint32_t(out.size() / words);
                    for (const float *q : p) {
                        out.insert(out.end(), q, q + words);
                    }
                    indices.insert(indices.end(), { first, first + 1, first + 2 });
                    static const int32_t all[4] = { INT32_MIN, INT32_MIN, INT32_MAX, INT32_MAX };
                    static const Edges none = {};
                    record(all, none, 1);
                    continue;
                }
                int64_t X[3], Y[3];
                if (!window(p[0], X[0], Y[0]) || !window(p[1], X[1], Y[1]) || !window(p[2], X[2], Y[2])) {
                    continue;
                }
                const int64_t area = (X[1] - X[0]) * (Y[2] - Y[0]) - (Y[1] - Y[0]) * (X[2] - X[0]);
                if (area == 0) {
                    continue;
                }
                Edges e = {};
                for (int c = 0; c < 3; c++) {
                    const int d = (c + 1) % 3;
                    const int64_t nx = area > 0 ? Y[d] - Y[c] : Y[c] - Y[d], ny = area > 0 ? X[c] - X[d] : X[d] - X[c];
                    /* (Samples: a point on a right or bottom edge, its outward normal so, outside.) */
                    const bool top_left = nx < 0 || (nx == 0 && ny < 0);
                    edge(e[c], nx, ny, nx * X[c] + ny * Y[c] - (samples && !top_left ? 1 : 0));
                }
                e[3][2] = INT64_MAX; /* (no fourth) */
                rectangle(p, provoking, X, Y, 3, e);
            }
            continue;
        }
        for (size_t k = 0; k + 1 < prims.size(); k += 2) {
            const float *a = base + size_t(prims[k]) * words, *b = base + size_t(prims[k + 1]) * words;
            int64_t AX, AY, BX, BY;
            if (!(a[pw] > 0.0f && b[pw] > 0.0f) || !window(a, AX, AY) || !window(b, BX, BY)) {
                continue;
            }
            const int64_t dx = BX - AX, dy = BY - AY;
            if (dx == 0 && dy == 0) {
                continue;
            }
            /* A rectangle a pixel wide, from end to end: sides half a pixel (256 / 512) either side. */
            const double len = std::hypot(double(dx), double(dy));
            const int64_t half = std::llround(256.0 * len);
            Edges e;
            edge(e[0], -dy, dx, -dy * AX + dx * AY + half);
            edge(e[1], dy, -dx, dy * AX - dx * AY + half);
            edge(e[2], dx, dy, dx * BX + dy * BY);
            edge(e[3], -dx, -dy, -dx * AX - dy * AY);
            const int64_t ox = std::llround(-dy / len * 256.0), oy = std::llround(dx / len * 256.0);
            const int64_t X[4] = { AX + ox, BX + ox, BX - ox, AX - ox }, Y[4] = { AY + oy, BY + oy, BY - oy, AY - oy };
            /* The attributes' plane: a side's ends and a corner across (each its end's, flat ones the provoking end's). */
            float corners[3][256];
            if (words > 256) {
                continue;
            }
            const float *ends[3] = { a, b, b };
            const double sign[3] = { 1.0, 1.0, -1.0 };
            const float *prov = provoking ? b : a;
            for (int c = 0; c < 3; c++) {
                float *d = corners[c];
                std::copy(ends[c], ends[c] + words, d);
                for (size_t w = 0; w < words; w++) {
                    if (mode[w] == kFlat) {
                        d[w] = prov[w];
                    }
                }
                const double wv = ends[c][pw];
                d[px] = float(ends[c][px] + sign[c] * (ox / 512.0) / hx * wv);
                d[py] = float(ends[c][py] - sign[c] * (oy / 512.0) / hy * clip_y_scale * wv);
            }
            const float *p[3] = { corners[0], corners[1], corners[2] };
            rectangle(p, 0, X, Y, 4, e);
        }
    }
}

MetalRenderer::LineQuads MetalRenderer::wide_line_quads(DrawInput &in, DrawPlan &dp)
{
    using Shader::IR::Attribute;
    const EngineRegs &r = *in.regs;
    const Shader::Backend::MSL::CaptureLayout &layout = *dp.vs_layout;
    const auto at = [&](Attribute a) { return layout.offset[static_cast<size_t>(a)]; };
    LineQuads q;
    q.lines = uint32_t(dp.prims.size() / 2);
    q.instances = in.call.instance_count;
    const double sx = reg_float(r, kViewportTransform0);
    const double sy = (r[kWindowOrigin] & 1) ? -viewport_scale_y(r) : viewport_scale_y(r);
    const double centre = (r[kViewportPixelCenter] & 1) ? 0.5 : 0.0;
    if (at(Attribute::PositionX) < 0 || at(Attribute::PositionY) < 0 || at(Attribute::PositionZ) < 0 ||
        at(Attribute::PositionW) < 0 || sx == 0.0 || sy == 0.0 || !q.lines || !q.instances ||
        !(q.pso = fixed_.wide_line_pipeline())) {
        q.lines = 0;
        return q;
    }
    q.params = FixedPipelines::WideLineParams{
        uint32_t(layout.words), uint32_t(at(Attribute::PositionX)), uint32_t(at(Attribute::PositionY)),
        uint32_t(at(Attribute::PositionZ)), uint32_t(at(Attribute::PositionW)), q.lines, dp.vid_count,
        r[kProvokingVertexLast] & 1, float(sx), float(sy),
        float(window_x(r, reg_float(r, kViewportTransform0 + 3)) + centre),
        float(window_y(r, reg_float(r, kViewportTransform0 + 4)) + centre), line_width(r) * 0.5f };
    const std::vector<uint8_t> mode = word_modes(in.pipeline->info[4], layout);
    q.prims = pool_.stage_shared(dp.prims.data(), dp.prims.size() * 4);
    q.modes = pool_.stage_shared(mode.data(), mode.size());
    q.out = pool_.acquire_shared(size_t(q.instances) * q.lines * 4 * layout.words * 4);
    std::vector<uint32_t> indices(size_t(q.instances) * q.lines * 6);
    for (uint32_t k = 0; k < q.instances * q.lines; k++) {
        const uint32_t f = k * 4;
        std::copy_n(std::array<uint32_t, 6>{ f, f + 1, f + 2, f, f + 2, f + 3 }.data(), 6, &indices[size_t(k) * 6]);
    }
    q.indices = pool_.stage_shared(indices.data(), indices.size() * 4);
    return q;
}

void MetalRenderer::wide_lines(const EngineRegs &r, const Shader::Info &fs,
                               const Shader::Backend::MSL::CaptureLayout &layout, const float *v,
                               const std::vector<uint32_t> &prims, bool strips, uint32_t vid_count,
                               uint32_t instances, std::vector<float> &out, std::vector<uint32_t> &indices)
{
    using Shader::IR::Attribute;
    const auto at = [&](Attribute a) { return layout.offset[static_cast<size_t>(a)]; };
    const int px = at(Attribute::PositionX), py = at(Attribute::PositionY), pz = at(Attribute::PositionZ),
              pw = at(Attribute::PositionW);
    /* Window coordinates in the targets' pixels (window_x, window_y), as dynamic_state's viewport. */
    const double sx = reg_float(r, kViewportTransform0);
    const double sy = (r[kWindowOrigin] & 1) ? -viewport_scale_y(r) : viewport_scale_y(r);
    const double centre = (r[kViewportPixelCenter] & 1) ? 0.5 : 0.0;
    const double ox = window_x(r, reg_float(r, kViewportTransform0 + 3)) + centre;
    const double oy = window_y(r, reg_float(r, kViewportTransform0 + 4)) + centre;
    if (px < 0 || py < 0 || pz < 0 || pw < 0 || sx == 0.0 || sy == 0.0) {
        return;
    }
    const std::vector<uint8_t> mode = word_modes(fs, layout);
    const double half = line_width(r) * 0.5;
    const bool stipple = r[kLineStippleEnable] & 1, provoking_last = r[kProvokingVertexLast] & 1;
    const uint32_t pattern = (r[kLineStippleParameters] >> 8) & 0xffff;
    const uint32_t factor = (r[kLineStippleParameters] & 0xff) + 1;
    const size_t words = layout.words;
    constexpr int kMostPixels = 16384; /* a target's, each way */
    for (uint32_t i = 0; i < instances; i++) {
        const float *base = v + size_t(i) * vid_count * words;
        uint32_t counter = 0; /* the stipple's: fragments so far */
        for (size_t k = 0; k + 1 < prims.size(); k += 2) {
            if (!strips || k == 0 || prims[k] != prims[k - 1]) {
                counter = 0;
            }
            const float *a = base + size_t(prims[k]) * words, *b = base + size_t(prims[k + 1]) * words;
            if (!(a[pw] > 0.0f && b[pw] > 0.0f)) {
                continue;
            }
            /* Window coordinates. */
            double ax = sx * a[px] / a[pw] + ox, ay = sy * a[py] / a[pw] + oy;
            double bx = sx * b[px] / b[pw] + ox, by = sy * b[py] / b[pw] + oy;
            if (!std::isfinite(ax + ay + bx + by) || (ax == bx && ay == by)) {
                continue;
            }
            /* Along the major axis u (the minor v), from a to b. */
            const bool xmajor = std::abs(bx - ax) >= std::abs(by - ay);
            const double whole_u0 = xmajor ? ax : ay, whole_u1 = xmajor ? bx : by;
            /*
             * An end just in front of the eye is millions of pixels away or more: the line is cut there, far outside
             * any target (where the console's stipple begins on such a line was not measured).
             */
            constexpr double kFar = 1 << 20;
            const double whole_v0 = xmajor ? ay : ax, whole_v1 = xmajor ? by : bx;
            if (std::min(whole_u0, whole_u1) > kFar || std::max(whole_u0, whole_u1) < -kFar ||
                std::min(whole_v0, whole_v1) > kFar || std::max(whole_v0, whole_v1) < -kFar) {
                continue;
            }
            bool from_a = true;
            if (std::max(std::abs(whole_u0), std::abs(whole_u1)) > kFar) {
                const double v0 = xmajor ? ay : ax, v1 = xmajor ? by : bx, slope = (v1 - v0) / (whole_u1 - whole_u0);
                from_a = std::abs(whole_u0) < std::abs(whole_u1);
                const double near_u = from_a ? whole_u0 : whole_u1, near_v = from_a ? v0 : v1;
                const auto cut = [&](double u, double &x, double &y) {
                    if (std::abs(u) > kFar) {
                        (xmajor ? x : y) = std::copysign(kFar, u);
                        (xmajor ? y : x) = near_v + slope * (std::copysign(kFar, u) - near_u);
                    }
                };
                cut(whole_u0, ax, ay);
                cut(whole_u1, bx, by);
            }
            /* The diamond-exit rule: the pixel's diamond touched, the line's end not in it. */
            const auto in_diamond = [](double dx, double dy) {
                const double s = std::abs(dx) + std::abs(dy);
                return s < 0.5 || (dx == 0.0 && dy == 0.5) || (dx == 0.5 && dy == 0.0);
            };
            const auto produces = [&](double cx, double cy) {
                if (in_diamond(bx - cx, by - cy)) {
                    return false;
                }
                /* |dx| + |dy| along the line is convex, piecewise linear: least at an end or where dx or dy is 0. */
                const double ex = bx - ax, ey = by - ay;
                double ts[4] = { 0.0, 1.0, 0.0, 0.0 };
                int n = 2;
                if (ex != 0.0) ts[n++] = std::clamp((cx - ax) / ex, 0.0, 1.0);
                if (ey != 0.0) ts[n++] = std::clamp((cy - ay) / ey, 0.0, 1.0);
                for (int j = 0; j < n; j++) {
                    if (std::abs(ax + ex * ts[j] - cx) + std::abs(ay + ey * ts[j] - cy) < 0.5) {
                        return true;
                    }
                }
                /* The bottom or right corner on the line (measured, raster_probe line_ties). */
                for (int k = 0; k < 2; k++) {
                    const double qx = cx + (k ? 0.5 : 0.0) - ax, qy = cy + (k ? 0.0 : 0.5) - ay;
                    const double dot = qx * ex + qy * ey;
                    if (qx * ey - qy * ex == 0.0 && dot >= 0.0 && dot <= ex * ex + ey * ey) {
                        return true;
                    }
                }
                return false;
            };
            const double u0 = xmajor ? ax : ay, v0 = xmajor ? ay : ax, u1 = xmajor ? bx : by, v1 = xmajor ? by : bx;
            const auto line_v = [&](double u) { return v0 + (v1 - v0) * (u - u0) / (u1 - u0); };
            const int step = u1 > u0 ? 1 : -1;
            const int from = int(std::floor(u0)) - step, to = int(std::floor(u1)) + step;
            /* The columns the rule draws: from the first to the last (a line has no gaps). */
            const auto column = [&](int U) {
                /* A column the line crosses from side to side always is. */
                if ((U - int(std::floor(u0))) * step >= 1 && (int(std::floor(u1)) - U) * step >= 2) {
                    return true;
                }
                const double vl = line_v(U + 0.5);
                for (int j = -1; j <= 1; j++) {
                    const double V = std::floor(vl) + j;
                    if (xmajor ? produces(U + 0.5, V + 0.5) : produces(V + 0.5, U + 0.5)) {
                        return true;
                    }
                }
                return false;
            };
            /* They are next to the ends; a cut end is none of the line's, the columns there are drawn as those between. */
            constexpr int kEndColumns = 4;
            /* (What is left may be far away in the other direction now.) */
            if (!std::isfinite(v0) || !std::isfinite(v1) || std::min(v0, v1) > kFar || std::max(v0, v1) < -kFar) {
                continue;
            }
            const auto drawn_from = [&](int U, int by, bool cut) -> std::optional<int> {
                for (int n = 0; n < (cut ? 0 : kEndColumns); n++, U += by) {
                    if (column(U)) {
                        return U;
                    }
                }
                return cut ? std::optional(U) : std::nullopt;
            };
            const std::optional<int> first_drawn = drawn_from(from, step, std::abs(whole_u0) > kFar);
            const std::optional<int> last_drawn = drawn_from(to, -step, std::abs(whole_u1) > kFar);
            if (!first_drawn || !last_drawn || (*last_drawn - *first_drawn) * step < 0) {
                continue;
            }
            const int first = *first_drawn, last = *last_drawn;
            /* A run of drawn fragments' columns [run_lo, run_hi], emitted as a quad. */
            int run_lo = 0, run_hi = -1;
            const auto emit = [&]() {
                if (run_hi < run_lo) {
                    return;
                }
                const uint32_t first = uint32_t(out.size() / words);
                const double us[2] = { double(run_lo), double(run_hi + 1) };
                for (int c = 0; c < 4; c++) {
                    const double u = us[c == 1 || c == 2], vv = line_v(u) + (c < 2 ? -half : half);
                    const double X = xmajor ? u : vv, Y = xmajor ? vv : u;
                    /* Between the ends as they were, from the nearer one if one was cut. */
                    const float *n = from_a ? a : b, *f = from_a ? b : a;
                    const double n_u = from_a ? whole_u0 : whole_u1, f_u = from_a ? whole_u1 : whole_u0;
                    const double t = (u - n_u) / (f_u - n_u);
                    const double qn = 1.0 / n[pw], qf = 1.0 / f[pw];
                    const double qc = std::max(qn + (qf - qn) * t, std::min(qn, qf) * 1e-3), wc = 1.0 / qc;
                    const size_t o = out.size();
                    out.resize(o + words);
                    float *d = out.data() + o;
                    for (size_t w = 0; w < words; w++) {
                        d[w] = float(mode[w] == kFlat     ? (provoking_last ? b : a)[w]
                                     : mode[w] == kLinear ? n[w] + (f[w] - n[w]) * t
                                                          : (n[w] * qn + (f[w] * qf - n[w] * qn) * t) * wc);
                    }
                    const double z = n[pz] * qn + (f[pz] * qf - n[pz] * qn) * t;
                    d[px] = float((X - ox) / sx * wc);
                    d[py] = float((Y - oy) / sy * wc);
                    d[pz] = float(z * wc);
                    d[pw] = float(wc);
                }
                indices.insert(indices.end(), { first, first + 1, first + 2, first, first + 2, first + 3 });
                run_hi = run_lo - 1;
            };
            /* Only what a target can have (of @kMostPixels at most); the stipple goes on over the rest. */
            const int begin = step > 0 ? std::max(first, 0) : std::min(first, kMostPixels - 1);
            const int end = step > 0 ? std::min(last, kMostPixels - 1) : std::max(last, 0);
            if ((end - begin) * step < 0) {
                counter += uint32_t((last - first) * step + 1);
                continue;
            }
            counter += uint32_t((begin - first) * step);
            for (int U = begin; U != end + step; U += step) {
                if (!stipple || ((pattern >> ((counter++ / factor) & 15)) & 1)) {
                    if (run_hi < run_lo) {
                        run_lo = run_hi = U;
                    } else {
                        run_lo = std::min(run_lo, U);
                        run_hi = std::max(run_hi, U);
                    }
                } else {
                    emit();
                }
            }
            emit();
            counter += uint32_t((last - end) * step);
        }
    }
}

std::vector<uint32_t> MetalRenderer::triangle_points(const EngineRegs &r,
                                                     const Shader::Backend::MSL::CaptureLayout &layout,
                                                     const float *v, const uint32_t *list, size_t n, bool strips,
                                                     bool cull_one)
{
    std::vector<uint32_t> out;
    const FaceTest face(r, layout);
    const auto triangle = [&](uint32_t a, uint32_t b, uint32_t c) {
        if (!cull_one || face.kept(v + size_t(a) * layout.words, v + size_t(b) * layout.words,
                                   v + size_t(c) * layout.words)) {
            out.insert(out.end(), { a, b, c });
        }
    };
    if (!strips) {
        for (size_t k = 0; k + 2 < n; k += 3) {
            triangle(list[k], list[k + 1], list[k + 2]);
        }
        return out;
    }
    size_t strip = 0;
    uint32_t older = 0, old = 0;
    for (size_t k = 0; k < n; k++) {
        const uint32_t i = list[k];
        if (i == kRestartElement) {
            strip = 0;
            continue;
        }
        if (++strip >= 3) {
            /* A strip's odd triangles' first two swapped, to keep their winding. */
            if ((strip - 3) & 1) {
                triangle(old, older, i);
            } else {
                triangle(older, old, i);
            }
        }
        older = old;
        old = i;
    }
    return out;
}

void MetalRenderer::draw_points(DrawOp &d, const std::vector<uint32_t> &points, std::vector<UmaSlice> &slices)
{
    d.prim = MTLPrimitiveTypePoint;
    if (points.empty()) {
        d.call = DrawOp::kNone;
        return;
    }
    UmaSlice list = pool_.stage_shared(points.data(), points.size() * 4);
    d.call = DrawOp::kIndexed;
    d.count = points.size();
    d.index_type = MTLIndexTypeUInt32;
    d.buffer = list.buffer;
    d.offset = list.offset;
    d.base_vertex = 0;
    slices.push_back(list);
}

void MetalRenderer::go_on_from(DrawInput &part, std::vector<uint64_t> &reads)
{
    for (StorageBufferData &b : part.storage_buffers) {
        if (!b.written || !b.ticket) {
            continue;
        }
        if (std::find(reads.begin(), reads.end(), b.ticket) == reads.end()) {
            reads.push_back(b.ticket);
        }
        /* (A pending write's buffer or a kept copy was written in place, and is again.) */
        const uint64_t size = b.bytes();
        if (!b.from_ticket && !(b.key && b.data.empty()) &&
            readbacks_.claim_read(b.ticket, b.index, 0, size, true, part.serial)) {
            b.size = size;
            b.from_ticket = b.ticket;
            b.from_index = b.index;
            b.from_offset = 0;
        }
    }
}

void MetalRenderer::take_storage(DrawInput &in, DrawInput &from, const std::vector<uint64_t> &reads)
{
    for (size_t i = 0; i < in.storage_buffers.size(); i++) {
        /* As the caller gave them: only what was written, and the last read of it. */
        const StorageBufferData &b = in.storage_buffers[i];
        StorageBufferData &out = from.storage_buffers[i];
        out.size = b.size;
        out.from_ticket = b.from_ticket;
        out.from_index = b.from_index;
        out.from_offset = b.from_offset;
    }
    for (const uint64_t ticket : reads) {
        if (std::none_of(from.storage_buffers.begin(), from.storage_buffers.end(),
                         [&](const StorageBufferData &b) { return b.ticket == ticket; })) {
            readbacks_.forget_read(ticket);
        }
    }
    in.storage_buffers = std::move(from.storage_buffers);
    in.images = std::move(from.images);
}

void MetalRenderer::take_outputs(DrawInput &in, DrawInput &from, const std::vector<uint64_t> &reads)
{
    take_storage(in, from, reads);
    in.stream_out_buffers = std::move(from.stream_out_buffers);
    in.stream_out_primitives = from.stream_out_primitives;
    in.stream_out_needed = from.stream_out_needed;
}

void MetalRenderer::next_layer(DrawInput &in)
{
    if (!in.more_layers && !layers_drawn_) {
        return;
    }
    if (!layers_drawn_) {
        layer_storage_.clear();
        for (const StorageBufferData &b : in.storage_buffers) {
            layer_storage_.push_back({ b.size, b.from_ticket, b.from_offset, b.from_index });
        }
    }
    for (const StorageBufferData &b : in.storage_buffers) {
        if (b.written && b.ticket && std::find(layer_reads_.begin(), layer_reads_.end(), b.ticket) == layer_reads_.end()) {
            layer_reads_.push_back(b.ticket);
        }
    }
    layers_drawn_ = in.more_layers;
    if (in.more_layers) {
        if (in.pipeline && in.pipeline->present[4] && writes_memory(in.pipeline->info[4])) {
            go_on_from(in, layer_reads_);
        }
        return;
    }
    /* As the caller gave them: only what was written, and the last read of it. */
    for (size_t i = 0; i < in.storage_buffers.size() && i < layer_storage_.size(); i++) {
        StorageBufferData &b = in.storage_buffers[i];
        b.size = layer_storage_[i].size;
        b.from_ticket = layer_storage_[i].from_ticket;
        b.from_offset = layer_storage_[i].from_offset;
        b.from_index = layer_storage_[i].from_index;
    }
    for (const uint64_t ticket : layer_reads_) {
        if (std::none_of(in.storage_buffers.begin(), in.storage_buffers.end(),
                         [&](const StorageBufferData &b) { return b.ticket == ticket; })) {
            readbacks_.forget_read(ticket);
        }
    }
    layer_reads_.clear();
}

bool MetalRenderer::writes_memory(const Shader::Info &info)
{
    for (const auto &d : info.storage_buffers_descriptors) {
        if (d.is_written) return true;
    }
    for (const auto &d : info.image_descriptors) {
        if (d.is_written) return true;
    }
    for (const auto &d : info.image_buffer_descriptors) {
        if (d.is_written) return true;
    }
    return false;
}

bool MetalRenderer::draw_by_instances(DrawInput &in, uint32_t chunk)
{
    core_.log_once("gpu: metal: a draw's captures over %zu MiB: drawn in parts of %u instances", kMaxCaptureBytes >> 20,
                   chunk);
    return draw_in_parts(in, in.call.instance_count, chunk, [&](DrawInput &part, uint32_t first, uint32_t count) {
        part.call.instance_count = count;
        part.call.base_instance = in.call.base_instance + first;
    });
}

bool MetalRenderer::draw_by_primitives(DrawInput &in, uint32_t total, uint32_t chunk)
{
    part_tess_prims_ = 0;
    core_.log_once("gpu: metal: a draw's captures over %zu MiB: drawn in parts of %u primitives",
                   kMaxCaptureBytes >> 20, chunk);
    return draw_in_parts(in, total, chunk, [&](DrawInput &, uint32_t first, uint32_t count) {
        prim_part_ = { first, count };
    });
}

bool MetalRenderer::draw(DrawInput &in)
{
    @autoreleasepool {
        draw_serial_++;
        run_marker_ = std::max(run_marker_, in.kept_marker);
        DrawnStamp drawn_stamp{ *this };
        /* copy_sampled_targets's views: the draw's, its parts' too (draw_in_parts). */
        draw_depth_++;
        struct FeedbackScope {
            MetalRenderer *r;
            DrawInput &in;
            ~FeedbackScope()
            {
                if (--r->draw_depth_ == 0) {
                    r->drawing_regions_.clear();
                    r->drawing_mirrors_.clear();
                    r->drawing_reads_.clear();
                    r->feedback_views_.clear();
                    if (in.written_ticket) {
                        r->readbacks_.name_written(in.storage_buffers, in.written_ticket);
                    }
                    r->next_layer(in);
                    if (!in.more_layers) {
                        r->readbacks_.drop_claims(in.serial);
                    }
                }
            }
        } feedback_scope{ this, in };
        /* What its steps pass on (DrawPlan). */
        DrawPlan dp{ draw_scratch_ };
        /* Its constant buffer regions' bytes first, drawn or not: once, not by its parts. */
        if (draw_depth_ == 1) {
            apply_uniforms(in);
            streamed_vertices_ = 0;
            if (!target_cache_.open_targets(in.textures, in.images)) {
                return false;
            }
            queries_.counted_before(layers_drawn_);
            queries_.rasterized((*in.regs)[kRasterizeEnable] != 0);
            queries_.limit_pending_counts();
            if (in.call.args_ticket || in.call.indices_ticket) {
                find_pending(in);
            }
        }
        /* Drawn with a predicate the GPU decides only as a plain draw (predicated); else waited for. */
        if (in.predicate && (!in.pipeline || in.pipeline->present[1] || in.pipeline->present[2] ||
                             in.pipeline->present[3] || in.stream_out || queries_.counting_primitives())) {
            if (!predicate_value(in.predicate)) {
                return false;
            }
            in.predicate = 0;
        }
        /*
         * Patches only tessellated: into triangles (Metal's only, with quads), or what the renderer's
         * tessellation makes (tessellation_software).
         */
        dp.tessellated = in.call.topology == Topology::Patches && in.pipeline && in.pipeline->present[2];
        dp.tess_software = dp.tessellated && in.pipeline->tess_software;
        dp.tess_vpp =
            dp.tess_software ? tessellation_primitive_vertices((*in.regs)[kTessellationParameters]) : 3;
        dp.prim = !dp.tessellated ? primitive_mode(in.call.topology)
                          : dp.tess_vpp == 1 ? std::optional(MTLPrimitiveTypePoint)
                          : dp.tess_vpp == 2 ? std::optional(MTLPrimitiveTypeLine)
                                          : std::optional(MTLPrimitiveTypeTriangle);
        /* (Another layer's or part's write-backs, which stay as they are if this is tried again.) */
        std::vector<std::pair<uint64_t, size_t>> given;
        for (size_t i = 0; dp.tessellated && i < in.storage_buffers.size(); i++) {
            given.emplace_back(in.storage_buffers[i].ticket, in.storage_buffers[i].index);
        }
        if (!dp.prim) {
            core_.log_once("gpu: metal: unimplemented: topology %u",
                           uint32_t(in.call.topology));
            return false;
        }
        if (!in.pipeline || !in.pipeline->present[0] || !in.pipeline->present[4]) {
            return false;
        }
        if (const auto done = draw_polygon_modes(in, dp)) {
            return *done;
        }
        if (in.pipeline->present[2] && !tessellation_drawable(in, dp)) {
            return false;
        }
        if (const auto done = draw_both_culled(in, dp)) {
            return *done;
        }
        if (draw_depth_ == 1) { /* (not between a draw's parts: they sample the same copies) */
            texture_cache_.make_chains();
        }
        if (!draw_programs(in, dp) || !draw_targets(in, dp)) {
            return false;
        }
        if (!leave_out_depth(in, dp)) {
            return false;
        }
        draw_vertex_layout(in, dp);
        if (!draw_pipeline_states(in, dp)) {
            return false;
        }
        if (const auto done = draw_captures(in, dp)) {
            return *done;
        }
        draw_hazards_and_uploads(in, dp);
        draw_stage_uniforms(in, dp);
        draw_stage_storage(in, dp);
        draw_stage_indices(in, dp);
        draw_stage_images(in, dp);
        if (dp.has_tess && dp.tess_software) {
            draw_tessellated_software(in, dp);
        } else if (dp.has_tess) {
            draw_tessellated(in, dp);
        } else if (dp.has_gs) {
            draw_geometry(in, dp);
        } else {
            count_primitives(in, dp);
            if (dp.fill_rect) {
                draw_rectangles(in, dp);
            } else {
                draw_plain(in, dp);
            }
        }
        finish_draw(in, dp);
        if (dp.tess_retry_instances || dp.tess_retry_patches) {
            /*
             * Nothing was drawn or written yet (it is only tried again if the programs that ran write no memory):
             * its write-backs are the parts' to make, and a pending write it took over is its own again until then.
             */
            for (size_t i = 0; i < in.storage_buffers.size(); i++) {
                StorageBufferData &b = in.storage_buffers[i];
                if (b.ticket != given[i].first) {
                    readbacks_.forget_read(b.ticket);
                    std::tie(b.ticket, b.index) = given[i];
                    if (b.from_ticket) {
                        readbacks_.supersede(b.from_ticket, b.from_index, false);
                    }
                }
            }
        }
        if (dp.tess_retry_instances) {
            return draw_by_instances(in, dp.tess_retry_instances);
        }
        if (dp.tess_retry_patches) {
            return draw_by_primitives(in, uint32_t(dp.prims.size() / dp.prim_vertices), dp.tess_retry_patches);
        }
        return true;
    }
}

id<MTLBuffer> MetalRenderer::quad_indices()
{
    if (!quad_indices_) {
        std::vector<uint32_t> vertices(DrawCall::kMostArgsVertices), list;
        for (uint32_t i = 0; i < DrawCall::kMostArgsVertices; i++) {
            vertices[i] = i;
        }
        assemble_primitives(Topology::Quads, false, vertices, list);
        quad_indices_ = [device_ newBufferWithBytes:list.data()
                                             length:list.size() * 4
                                            options:MTLResourceStorageModeShared];
    }
    return quad_indices_;
}

void MetalRenderer::count_primitives(DrawInput &in, const DrawPlan &dp)
{
    const DrawCall &call = in.call;
    if (!dp.prims.empty()) { /* captured: a part of them, maybe (prim_part_) */
        queries_.count(Counter::kPrimitivesOut, uint64_t(dp.prims.size() / dp.prim_vertices) * call.instance_count);
    } else if (queries_.counting_primitives()) {
        std::vector<uint32_t> counted;
        const uint32_t vpp = assemble_primitives(
            call.topology, false,
            draw_elements(call, cpu_indices(in), (*in.regs)[kPrimitiveRestartEnable] & 1,
                          (*in.regs)[kPrimitiveRestartIndex]),
            counted);
        queries_.count(Counter::kPrimitivesOut, vpp ? uint64_t(counted.size() / vpp) * call.instance_count : 0);
    }
}

/*
 * A list with the restart index in it: Metal, which restarts strips alone, would take that for a vertex's. Its whole
 * primitives without it.
 */
void MetalRenderer::leave_out_restarts(DrawInput &in)
{
    DrawCall &call = in.call;
    const uint32_t restart = (*in.regs)[kPrimitiveRestartIndex];
    if (!call.indexed || call.indices_ticket || (call.args_ticket && !call.args_instances) ||
        !((*in.regs)[kPrimitiveRestartEnable] & 1) ||
        (call.topology != Topology::Points && call.topology != Topology::Lines &&
         call.topology != Topology::Triangles)) {
        return;
    }
    const uint32_t size = 1u << std::min(call.index_format, 2u);
    if (size == 1) {
        const ReadBytes &indices = cpu_indices(in);
        if (std::find(indices.begin(), indices.end(), restart) == indices.end()) {
            return;
        }
    } else if (!in.indices.empty()) {
        IndexHeld sent{ .size = in.indices.size() };
        if (!kept_holds(sent, size, restart, in.indices.data())) {
            return;
        }
    } else {
        /* (in a buffer region: looked for once) */
        const auto it = uniform_regions_.find(in.index_region);
        if (it == uniform_regions_.end() || uint64_t(in.index_offset) + in.index_size > it->second.bytes ||
            !kept_holds(index_held(in.index_region, in.index_offset, in.index_size, it->second.version), size,
                        restart, static_cast<const uint8_t *>([it->second.buffer contents]) + in.index_offset)) {
            return;
        }
    }
    const std::vector<uint32_t> elements = draw_elements(call, cpu_indices(in), true, restart);
    std::vector<uint32_t> list;
    assemble_primitives(call.topology, false, elements, list);
    in.indices.resize(list.size() * 4);
    std::memcpy(in.indices.data(), list.data(), in.indices.size());
    in.index_region = 0;
    call.index_format = kIndexU32;
    call.count = uint32_t(list.size());
}

bool MetalRenderer::draws_triangles(const DrawInput &in, const DrawPlan &dp)
{
    return in.pipeline->present[3] ? in.pipeline->gs_output_topology == Shader::OutputTopology::TriangleStrip
           : dp.tessellated        ? dp.tess_vpp == 3
                                   : *dp.prim == MTLPrimitiveTypeTriangle || *dp.prim == MTLPrimitiveTypeTriangleStrip;
}

std::optional<bool> MetalRenderer::draw_both_culled(DrawInput &in, const DrawPlan &dp)
{
    const EngineRegs &r = *in.regs;
    if (!(r[kCullEnable] & 1) || r[kCullFace] != 0x0408 || !draws_triangles(in, dp)) {
        return std::nullopt;
    }
    const bool counts = dp.tessellated && !queries_.counted_before() &&
                        (queries_.counting_primitives() || queries_.counting(Counter::kTessInvocations) ||
                         queries_.counting(Counter::kTessPrimitives));
    bool stores = false; /* the vertex and tessellation programs */
    for (size_t s = 0; s < 3; s++) {
        stores |= in.pipeline->present[s] && writes_memory(in.pipeline->info[s]);
    }
    if (!in.pipeline->present[3] && !in.stream_out && !counts && !stores) {
        if (!dp.tessellated) {
            count_primitives(in, dp);
        }
        return true;
    }
    if (!r[kRasterizeEnable]) {
        return std::nullopt;
    }
    DrawInput p = in;
    const auto regs = std::make_unique<EngineRegs>(r);
    (*regs)[kRasterizeEnable] = 0;
    p.regs = regs.get();
    const bool ok = draw(p);
    take_outputs(in, p, {});
    return ok;
}

std::optional<bool> MetalRenderer::draw_polygon_modes(DrawInput &in, DrawPlan &dp)
{
    const EngineRegs &r = *in.regs;
    const bool triangles = draws_triangles(in, dp);
    const bool cull = r[kCullEnable] & 1;
    const uint32_t cf = r[kCullFace];
    const bool front = !(cull && (cf == 0x0404 || cf == 0x0408));
    const bool back = !(cull && (cf == 0x0405 || cf == 0x0408));
    const uint32_t front_mode = r[kPolygonModeFront], back_mode = r[kPolygonModeFront + 1];
    if (triangles && !polygon_split_ && front && back && front_mode != back_mode) {
        auto regs = std::make_unique<EngineRegs>(r);
        (*regs)[kCullEnable] = 1;
        (*regs)[kCullFace] = 0x0405;
        (*regs)[kPolygonModeFront] = (*regs)[kPolygonModeFront + 1] = front_mode;
        /*
         * The second draw goes on from what the first wrote (storage, images); streamed out (by the last: its
         * vertices may be there) and counted once.
         */
        DrawInput a = in;
        std::vector<uint64_t> reads;
        a.regs = regs.get();
        a.stream_out = false;
        polygon_split_ = true;
        bool ok = draw(a);
        go_on_from(a, reads);
        (*regs)[kCullFace] = 0x0404;
        (*regs)[kPolygonModeFront] = (*regs)[kPolygonModeFront + 1] = back_mode;
        a.stream_out = in.stream_out;
        const bool counted = queries_.counted_before();
        queries_.counted_before(counted || ok);
        ok = draw(a) && ok;
        queries_.counted_before(counted);
        polygon_split_ = false;
        take_outputs(in, a, reads);
        return ok;
    }
    const uint32_t mode = front ? front_mode : back_mode;
    if (triangles && !as_points_ && mode == 0x1b00 && (front || back)) {
        if (in.pipeline->present[3] || dp.tess_software) {
            dp.points_after = true;
            dp.points_cull_one = front != back;
        } else if (dp.tessellated) {
            /* Not the renderer's tessellation (tessellation_software): pipelines of before. */
            core_.log_once("gpu: metal: unimplemented: point polygon mode of Metal's tessellation (filled)");
        } else if (in.pipeline->points_by_face) {
            dp.points_by_face_draw = true;
        } else {
            /* Neither face culled, both points: every triangle's vertices. */
            std::vector<uint32_t> tri;
            assemble_primitives(in.call.topology, false,
                                draw_elements(in.call, cpu_indices(in), r[kPrimitiveRestartEnable] & 1,
                                              r[kPrimitiveRestartIndex]),
                                tri);
            DrawInput p = in;
            std::vector<uint64_t> reads;
            auto regs = std::make_unique<EngineRegs>(r);
            p.regs = regs.get();
            as_points_ = true;
            if (!in.stream_out) {
                count_primitives(in, dp);
            }
            p.stream_out = false;
            p.call.topology = Topology::Points;
            p.call.base_vertex = in.call.indexed ? in.call.base_vertex : 0;
            p.call.indexed = true;
            p.call.index_format = kIndexU32;
            p.call.first = 0;
            p.call.count = uint32_t(tri.size());
            p.index_region = 0;
            p.indices.resize(tri.size() * 4);
            std::memcpy(p.indices.data(), tri.data(), tri.size() * 4);
            (*regs)[kPrimitiveRestartEnable] = 0;
            /* (Counted as triangles, not as the points of their corners.) */
            const bool counted = queries_.counted_before();
            queries_.counted_before(true);
            bool ok = draw(p);
            queries_.counted_before(counted);
            if (in.stream_out) {
                /* Transform feedback of the triangles (before rasterization), not drawn. */
                go_on_from(p, reads);
                p.stream_out = true;
                p.call = in.call;
                p.index_region = in.index_region;
                p.indices = in.indices;
                (*regs)[kPrimitiveRestartEnable] = r[kPrimitiveRestartEnable];
                (*regs)[kRasterizeEnable] = 0;
                ok = draw(p) && ok;
            }
            as_points_ = false;
            take_outputs(in, p, reads);
            return ok;
        }
    }
    return std::nullopt;
}

bool MetalRenderer::tessellation_drawable(const DrawInput &in, const DrawPlan &dp)
{
    const uint32_t tess = (*in.regs)[kTessellationParameters];
    if (!dp.tessellated) {
        core_.log_once("gpu: metal: unimplemented: tessellation of topology %u", uint32_t(in.call.topology));
        return false;
    }
    if ((tess & 3) == 3) {
        core_.log_once("gpu: metal: unimplemented: tessellation of domain 3");
        return false;
    }
    if ((tess & 3) != 0 && ((tess >> 8) & 3) == 1) {
        core_.log_once("gpu: metal: unimplemented: tessellation into lines of domain %u (drawn as "
                       "triangles)", tess & 3);
    }
    if (!dp.tess_software && (((tess & 3) == 0) || ((tess >> 8) & 3) == 0 || in.pipeline->present[3] ||
                              in.stream_out)) {
        return false; /* translated for Metal's: the registers changed after (not a translation's key) */
    }
    return true;
}

bool MetalRenderer::draw_programs(DrawInput &in, DrawPlan &dp)
{
    /*
     * A vertex and a fragment program, drawn plainly: the core does not look into them, so their module and
     * state, if new, are made on the compile threads while it goes on (Metal's compiles are most of the time of a
     * frame with many new programs). The encoder waits for each (DrawOp::pending), in order.
     */
    dp.fill_rect = in.pipeline->fill_rectangle;
    if (in.predicate && (dp.points_by_face_draw || dp.fill_rect)) {
        if (!predicate_value(in.predicate)) {
            return false;
        }
        in.predicate = 0;
    }
    /* Its target's layer in a layered pass, with its vertex function's variant (layered_draw). */
    dp.layered = dp.prim && !dp.fill_rect ? layered_draw(in, *dp.prim, dp.points_by_face_draw) : nullptr;
    /*
     * Flat inputs of a primitive whose provoking vertex isn't Metal's (the first as Metal assembles it): drawn as a
     * list, each primitive's provoking vertex first (provoking_primitives). Metal's agrees for triangles, strips and
     * lines with the first vertex provoking, and for polygons and quads (as split) always.
     */
    if (!dp.fill_rect && !dp.layered && !dp.points_by_face_draw && !dp.tessellated && !in.pipeline->present[3]) {
        const Topology t = in.call.topology;
        const bool last = (*in.regs)[kProvokingVertexLast] & 1;
        if (t == Topology::TriangleFan || t == Topology::QuadStrip ||
            (last && t != Topology::Points && t != Topology::Polygon && t < Topology::LinesAdjacency)) {
            dp.provoking = in.pipeline->flat_generics;
        }
    }
    /* Not run by the console, which shows (only then looked at): without what is the program's own (kNotRun). */
    const bool not_run = in.pipeline->fragment_skippable && !fragment_runs(*in.pipeline, *in.regs);
    dp.deferred = !not_run && !in.pipeline->present[1] && !in.pipeline->present[2] && !in.pipeline->present[3] &&
                  !in.stream_out && !dp.points_by_face_draw && !dp.fill_rect && !dp.layered &&
                  !(queries_.counting(Counter::kFragmentInvocations) && queries_.fragment_counter());
    /*
     * A new pipeline state's for: programs compiled (or being), or as new as their translation. Only
     * for the stall log (its two lookups a draw cost much else).
     */
    stall_why_ = stall::kUnknown;
    if (stall::log()) {
        stall_why_ = pipelines_.has_module(in.pipeline->id)
                         ? stall::kPso
                         : stall::Why(in.pipeline->stall_why);
    }
    dp.mod = dp.deferred ? pipelines_.ready_module(*in.pipeline) : pipelines_.module(*in.pipeline);
    if (dp.deferred && !dp.mod) {
        dp.mod_async = pipelines_.module_async(*in.pipeline);
    } else if (!dp.mod || !dp.mod->vs || !dp.mod->fs) {
        return false;
    }
    dp.layered_vs = dp.layered ? layered_vertex(*in.pipeline) : nil;
    if (!dp.layered_vs) {
        dp.layered = nullptr;
    }
    /*
     * Its fragment function (PipelineDesc::fragment 1), or while PS_INVOCATIONS is counted its variant
     * counting them (2), with early tests unless alpha to coverage changes what they would (3).
     */
    dp.fs = dp.mod ? dp.mod->fragment() : FragmentFunction{};
    if (not_run) {
        if (FragmentFunction f = fragment_variant(*in.pipeline, kNotRun)) {
            dp.fs = f;
            dp.fragment_kind = 9;
        }
    } else if (queries_.counting(Counter::kFragmentInvocations) && queries_.fragment_counter() &&
               fragment_runs(*in.pipeline, *in.regs)) {
        const bool early = !(alpha_to_coverage(*in.regs) && (in.pipeline->colour_outputs & 1));
        const uint32_t alpha_func = (*in.regs)[0x4c5];
        const bool alpha_test = ((*in.regs)[0x4bb] & 1) && alpha_func != 8 && alpha_func != 0x207;
        /*
         * (One whose header says that it stores or kills runs where the depth test fails too, and under the alpha
         * test one that stores without saying so, or any if it writes the depth buffer: no_output_probe
         * e_first_kill_kp, e_first_gt, z_first_gt_fails.)
         */
        const bool writes_depth = (*in.regs)[kDepthTestEnable] && (*in.regs)[kDepthWriteEnable];
        if (early && alpha_test && !writes_depth && !in.pipeline->fragment_always_runs &&
            !in.pipeline->fragment_stores && !in.pipeline->info[4].stores_frag_depth && !dp.fill_rect && !dp.layered &&
            !dp.points_by_face_draw && !in.pipeline->present[1] && !in.pipeline->present[2] &&
            !in.pipeline->present[3] && !in.stream_out &&
            count_only_fragment()) {
            dp.prepass_counter = queries_.fragment_counter(); /* (count_prepass made with the draw's state) */
        } else if (FragmentFunction f = fragment_variant(*in.pipeline, early ? kCountingEarly : kCounting)) {
            dp.fs = f;
            dp.fragment_kind = early ? 3 : 2;
            dp.fragment_counter = queries_.fragment_counter();
        }
    }
    dp.tile_prepass = nil;
    return true;
}

bool MetalRenderer::draw_targets(DrawInput &in, DrawPlan &dp)
{
    /* A descriptor only for a new pass (render_encoder): most draws go on in the one open. */
    bool any_target = false, sized = false; /* (sized: target_width is the first one's, attached or left out) */
    /*
     * The area every attachment covers, which draws are kept within: the targets and the depth
     * buffer need not be of one size (with a dynamic resolution, each padded its own way).
     */
    dp.samples = pass_samples(in);
    dp.pt.counted_samples = std::max(target_samples(*in.regs) / dp.samples, 1u);
    /* Its samples where the console puts them (measured, raster_probe sample_locations; Metal's 4x default is also
     * the console's). Four in each word: of 16, or of a quad's pixels. */
    if (dp.samples > 1 && [device_ areProgrammableSamplePositionsSupported]) {
        dp.pt.sample_locations = (*in.regs)[kSampleLocations];
        dp.pt.location_samples = dp.samples;
        if (dp.samples > kMetalSamples) {
            dp.pt.sample_locations |= uint64_t((*in.regs)[kSampleLocations + 1]) << 32;
        }
    }
    /*
     * A draw not rasterized (RASTER_ENABLE off: for transform feedback, or what its programs store)
     * goes in a pass of no attachment: rasterized there (Metal's vertex functions that return their output
     * need that) with no fragment function, nothing is written or counted.
     */
    const bool discard = (*in.regs)[kRasterizeEnable] == 0;
    const bool one = (in.pipeline->colour_outputs & 1) && dual_source_blend(*in.regs); /* (the others left out) */
    TargetsBefore before;
    texture_cache_.drawing_none();
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        const bool left_out = in.targets[i].left_out || (one && i && in.targets[i].id);
        if (left_out && !discard) {
            if (!sized) {
                dp.target_width = in.targets[i].width;
                dp.target_height = in.targets[i].height;
                sized = true;
            }
            dp.pass_width = std::min(dp.pass_width, in.targets[i].width);
            dp.pass_height = std::min(dp.pass_height, in.targets[i].height);
        }
        auto it = in.targets[i].id && !left_out && !discard ? target_cache_.targets_.find(in.targets[i].id)
                                               : target_cache_.targets_.end();
        if (it == target_cache_.targets_.end() || !it->second.texture || writes_nothing_over_another(in, i)) {
            dp.rt_formats[i] = MTLPixelFormatInvalid;
            continue;
        }
        target_cache_.settle(it->second);
        dp.pt.color[i] = it->second.texture;
        dp.pt.color_root[i] = it->second.root();
        texture_cache_.drawing(in.targets[i].id, it->second);
        if (dp.layered == &it->second) {
            dp.pt.color_array[i] = it->second.array;
            dp.pt.layers = uint32_t(it->second.array.arrayLength);
        }
        if (dp.samples > 1) {
            dp.pt.color[i] = dp.pt.color_root[i] = target_ms(it->second, dp.samples);
            dp.pt.color_resolve[i] = it->second.texture;
            dp.pt.integer_resolve[i] = it->second.is_integer;
            dp.pt.color_later[i] = it->second.ms_later;
            if (!dp.pt.color[i]) {
                return false;
            }
        }
        /* (A multisample copy's generation is its target's: always as written.) */
        if (dp.samples == 1 && !it->second.array && !it->second.chain) {
            before.color[i] = it->second.generation;
        }
        if (dp.samples > 1 || writes_color(in, i)) {
            dp.writes |= 1u << i;
            it->second.generation = ++target_cache_.depth_generation_;
        }
        dp.rt_formats[i] = it->second.pixel_format;
        dp.rt_guest_formats[i] = it->second.format;
        if (!sized) {
            dp.target_width = it->second.width;
            dp.target_height = it->second.height;
            sized = true;
        }
        dp.pass_width = std::min(dp.pass_width, it->second.width);
        dp.pass_height = std::min(dp.pass_height, it->second.height);
        any_target = true;
    }
    texture_cache_.drawing_images(in.images);

    draw_writes_depth_ = false;
    /* Only where depth or stencil is tested, or depth bounds (else it is neither read nor written, and the draw
     * may be sampling it). */
    if (in.depth_target.key && !discard &&
        ((*in.regs)[kDepthTestEnable] || (*in.regs)[kStencilEnable] || in.pipeline->depth_bounds)) {
        DepthTarget *dt = target_cache_.get_depth_target(in.depth_target.key, in.depth_target.width,
                                                         in.depth_target.height, in.depth_target.format,
                                                         in.depth_target.layout);
        /* Also one smaller than the targets (pass_width, pass_height). */
        if (dt && dt->texture) {
            id<MTLTexture> attached = dt->texture;
            if (dp.samples > 1) {
                attached = depth_ms(*dt, dp.samples);
                dp.pt.depth_resolve = dt->texture;
                dp.pt.depth_later = dt->ms_later;
                if (!attached) {
                    return false;
                }
            }
            if (dp.samples == 1) {
                before.depth = dt->generation;
            }
            draw_writes_depth_ = (dt->has_depth && (*in.regs)[kDepthTestEnable] && (*in.regs)[kDepthWriteEnable]) ||
                                 (dt->has_stencil && (*in.regs)[kStencilEnable]);
            if (dp.samples > 1 || draw_writes_depth_) {
                dp.writes |= 1u << kNumRenderTargets;
                dt->generation = ++target_cache_.depth_generation_;
            }
            if (!sized) {
                dp.target_width = dt->width;
                dp.target_height = dt->height;
            }
            dp.pass_width = std::min(dp.pass_width, dt->width);
            dp.pass_height = std::min(dp.pass_height, dt->height);
            if (dt->has_depth) {
                dp.pt.depth = attached;
                dp.depth_fmt = dt->pixel_format;
                dp.has_depth = true;
            }
            if (dt->has_stencil) {
                dp.pt.stencil = attached;
                dp.stencil_fmt = dt->pixel_format;
                dp.has_stencil = true;
            }
        }
    }
    /*
     * One that tests neither depth nor stencil, over the targets of the pass open with a depth buffer:
     * drawn in it, the buffer attached but neither tested nor written (its formats, its state off), rather
     * than ending it for a pass without (games draw such between depth-tested draws on the same targets,
     * each then a pass of its own). Not if the draw samples the buffer, nor if it is smaller than the
     * targets (the draw is kept within the area every attachment covers).
     */
    dp.depth_attached = !dp.has_depth && !dp.has_stencil && any_target && attach_pass_depth(dp.pt, in,
                                                                                            dp.pass_width,
                                                                                            dp.pass_height);
    if (dp.depth_attached) {
        dp.depth_fmt = pass_depth_ ? pass_depth_.pixelFormat : MTLPixelFormatInvalid;
        dp.stencil_fmt = pass_stencil_ ? pass_stencil_.pixelFormat : MTLPixelFormatInvalid;
        for (const TextureData &t : in.textures) { /* (sampled too, perhaps: not written by this draw) */
            const auto dt = target_cache_.depth_targets_.find(t.depth_target);
            if (t.depth_target && dp.samples == 1 && dt != target_cache_.depth_targets_.end() &&
                dt->second.texture == (dp.pt.depth ? dp.pt.depth : dp.pt.stencil)) {
                before.depth = dt->second.generation;
            }
        }
    }
    if (!any_target && !dp.has_depth && !dp.has_stencil) {
        /*
         * None: drawn for what else it does (transform feedback, stores, samples counted), in a
         * pass of no attachment, of the screen's size (SURFACE_CLIP, which the hardware clips draws to) or its
         * targets' that were left out.
         */
        const uint32_t h = (*in.regs)[kSurfaceClip], v = (*in.regs)[kSurfaceClip + 1];
        if (!sized) {
            dp.target_width = dp.pass_width = std::clamp((h & 0xffff) + (h >> 16), 1u, 16384u);
            dp.target_height = dp.pass_height = std::clamp((v & 0xffff) + (v >> 16), 1u, 16384u);
        }
        dp.pt.width = std::min(dp.pass_width, kMaxTextureSize);
        dp.pt.height = std::min(dp.pass_height, kMaxTextureSize);
        dp.pt.samples = dp.samples;
    }
#ifdef SWVM_CHECK_ROOTS /* (TextureCache::attachable_of) */
    bool roots = (!dp.pt.depth || root_texture(dp.pt.depth) == dp.pt.depth) &&
                 (!dp.pt.stencil || root_texture(dp.pt.stencil) == dp.pt.stencil);
    for (uint32_t i = 0; i < kNumRenderTargets && roots; i++) {
        id<MTLTexture> chain = dp.pt.color[i] ? target_cache_.targets_[in.targets[i].id].chain : nil;
        const bool run = dp.pt.color[i] && target_cache_.targets_[in.targets[i].id].run;
        roots = !dp.pt.color[i] || run || root_texture(dp.pt.color[i]) == dp.pt.color_root[i] ||
                (chain && root_texture(dp.pt.color[i]) == chain && dp.pt.color[i] == dp.pt.color_root[i]);
    }
    if (!roots) {
        std::fprintf(stderr, "gpu: metal: an attachment's root is not as kept\n");
        std::abort();
    }
#endif
    texture_cache_.copy_sampled_targets(in, dp.pt, before);
    return true;
}

/*
 * GPU_BUILD_FLAGS=-DSWVM_CHECK_KEPT=1, for tests: a vertex layout or pipeline state kept is worked out again each time
 * it is found, and the process ended if it is not the same.
 */
#ifndef SWVM_CHECK_KEPT
#define SWVM_CHECK_KEPT 0
#endif
static void check_kept(bool same, const char *what)
{
    if (!same) {
        std::fprintf(stderr, "gpu: metal: a %s kept is not the draw's\n", what);
        std::abort();
    }
}

MetalRenderer::VertexLayout::StreamKey MetalRenderer::VertexLayout::stream_key(const VertexStreamData &d)
{
    if (!d.enabled) {
        return {};
    }
    return { 1, d.stride, d.divisor,
             d.stride ? 0 : std::min<uint32_t>(std::max<uint32_t>(uint32_t(d.size), 16u), 2048u) };
}

bool MetalRenderer::VertexLayout::of(const DrawInput &in) const
{
    if (pipeline != in.pipeline || pipeline_id != in.pipeline->id ||
        std::memcmp(formats, in.regs->data() + kVertexAttribFormat0, sizeof(formats))) {
        return false;
    }
    for (uint32_t s = named; s; s &= s - 1) {
        const uint32_t j = uint32_t(__builtin_ctz(s));
        if (stream_key(in.streams[j]) != streams[j]) {
            return false;
        }
    }
    return true;
}

MetalRenderer::VertexLayout &MetalRenderer::vertex_layout(const DrawInput &in)
{
    const size_t set = (uint64_t(uintptr_t(in.pipeline)) * 0x9E3779B97F4A7C15ull >> 32) % kLayoutSets;
    for (uint8_t i = 0; i < 2; i++) {
        VertexLayout &l = vertex_layouts_[2 * set + i];
        if (l.of(in)) {
            older_layout_[set] = i ^ 1;
            if (SWVM_CHECK_KEPT) {
                VertexLayout now;
                make_vertex_layout(in, now);
                check_kept(!std::memcmp(now.layouts, l.layouts, sizeof(l.layouts)) &&
                               !std::memcmp(now.attributes, l.attributes, sizeof(l.attributes)) &&
                               now.bound == l.bound && now.stream == l.stream && now.slot == l.slot &&
                               now.zero_slot == l.zero_slot && now.zeros == l.zeros,
                           "vertex layout");
            }
            return l;
        }
    }
    VertexLayout &l = vertex_layouts_[2 * set + older_layout_[set]];
    older_layout_[set] ^= 1;
    l = VertexLayout{};
    make_vertex_layout(in, l);
    return l;
}

void MetalRenderer::make_vertex_layout(const DrawInput &in, VertexLayout &l)
{
    l.pipeline = in.pipeline;
    l.pipeline_id = in.pipeline->id;
    l.serial = ++layout_serial_;
    std::memcpy(l.formats, in.regs->data() + kVertexAttribFormat0, sizeof(l.formats));
    int binding_of[kNumVertexStreams];
    std::fill(std::begin(binding_of), std::end(binding_of), -1);
    /* The buffer indices for streams (VertexStreamSlots). */
    std::array<uint8_t, 32> slots;
    uint32_t max_vertex_buffers = Shader::Backend::MSL::VertexStreamSlots(in.pipeline->info[0], slots);
    const StreamTable &table = in.pipeline->stream_table;
    if (table.streams) {
        max_vertex_buffers -= 1; /* (the table's) */
    }
    for (uint32_t i = 0; i < 32; i++) {
        const uint32_t format = l.formats[i];
        const uint32_t stream = format & 0x1f;
        const auto vf = vertex_format(format);
        if ((format & (1u << 6)) || !vf) {
            continue;
        }
        const VertexStreamData &d = in.streams[stream];
        l.named |= 1u << stream;
        l.streams[stream] = VertexLayout::stream_key(d);
        const bool used = d.enabled && (!table.loaded_only || in.pipeline->info[0].loads.Generic(i));
        /* (Attribute 31 past Metal's 31: fetched by the program, stream_table) */
        if (!used || (table.attributes & (1u << i)) || i >= 31) {
            continue;
        }
        if (binding_of[stream] < 0) {
            if (l.bound >= max_vertex_buffers) {
                core_.log_once("gpu: metal: unimplemented: more than %u vertex streams", max_vertex_buffers);
                continue;
            }
            const uint32_t buf_idx = slots[l.bound];
            binding_of[stream] = int(buf_idx);
            l.stream[l.bound] = uint8_t(stream);
            l.slot[l.bound++] = uint8_t(buf_idx);
            PipelineDesc::Layout &to = l.layouts[buf_idx];
            to.set = 1;
            if (d.stride == 0) {
                to.stride = l.streams[stream].size;
                to.step = MTLVertexStepFunctionConstant;
                to.rate = 0;
            } else {
                to.stride = d.stride;
                to.step = d.divisor ? MTLVertexStepFunctionPerInstance : MTLVertexStepFunctionPerVertex;
                to.rate = d.divisor ? d.divisor : 1;
            }
        }
        const uint32_t offset = (format >> 7) & 0x3fff;
        l.attributes[i] = { uint32_t(*vf), offset, uint32_t(binding_of[stream]) };
    }

    /* Satisfy any vertex shader attributes not bound by guest streams with constant zeros. */
    /*
     * At the next vertex buffer index free, of the type the program declares them (MslInputType, or
     * the raw one of AttributeFetch).
     */
    l.zero_slot = l.bound < max_vertex_buffers ? slots[l.bound] : 0;
    for (uint32_t i = 0; i < 31; i++) {
        const uint32_t format = l.formats[i];
        if (in.pipeline->info[0].loads.Generic(i) && !(table.attributes & (1u << i)) &&
            l.attributes[i].format == MTLVertexFormatInvalid) {
            if (l.bound >= max_vertex_buffers) {
                core_.log_once("gpu: metal: unimplemented: no vertex buffer index for attributes not fetched");
                break;
            }
            const uint32_t size = (format >> 21) & 0x3f, type = (format >> 27) & 7;
            const bool scaled32 = (type == 5 || type == 6) && (size == 0x01 || size == 0x02 || size == 0x04 ||
                                                               size == 0x12);
            MTLVertexFormat zf = MTLVertexFormatFloat4;
            if (size == 0x30 && type >= 3 && type <= 6) {
                zf = MTLVertexFormatUInt;
            } else if (type == 3 || (scaled32 && type == 6)) {
                zf = MTLVertexFormatInt4;
            } else if (type == 4 || (scaled32 && type == 5)) {
                zf = MTLVertexFormatUInt4;
            }
            l.attributes[i] = { uint32_t(zf), 0, l.zero_slot };
            l.zeros = true;
        }
    }
    if (l.zeros) {
        l.layouts[l.zero_slot] = { 1, 16, uint32_t(MTLVertexStepFunctionConstant), 0 };
    }
}

void MetalRenderer::draw_vertex_layout(DrawInput &in, DrawPlan &dp)
{
    static const PipelineDesc kNew{};
    std::memcpy(&dp.pdesc, &kNew, VertexLayout::kHead);
    dp.pdesc.pipeline_id = in.pipeline->id;
    dp.pdesc.multisample = std::min(dp.samples, kMetalSamples) - 1;
    dp.vertex_slices.clear();
    dp.stream_table = nil;
    /*
     * More streams than there are buffer indices for (stream_table): only those of attributes the program loads; past
     * all but two of those, the program fetches them itself from their table at the last (with their slices bound only
     * as resources).
     */
    const StreamTable &table = in.pipeline->stream_table;
    if (table.streams) {
        dp.stream_table_slot = uint8_t(table.slot);
        std::vector<Shader::Backend::MSL::StreamTableEntry> entries;
        for (uint32_t s = 0; s < kNumVertexStreams; s++) {
            if (!(table.streams & (1u << s))) {
                continue;
            }
            const VertexStreamData &d = in.streams[s];
            auto &e = entries.emplace_back();
            if (d.enabled) {
                const UmaSlice slice = stream_slice(d);
                e = { slice.buffer ? slice.buffer.gpuAddress + slice.offset : 0, d.stride, d.divisor };
                dp.vertex_slots[dp.vertex_slices.size()] = DrawPlan::kTableSlice;
                dp.vertex_slices.push_back(slice);
            }
        }
        const size_t bytes = entries.size() * sizeof(entries[0]);
        dp.stream_table = pool_.acquire_shared(bytes);
        std::memcpy([dp.stream_table contents], entries.data(), bytes);
        pending_bufs_.push_back(dp.stream_table);
    }
    VertexLayout &l = vertex_layout(in);
    dp.layout = &l;
    for (uint32_t i = 0; i < l.bound; i++) {
        dp.vertex_slots[dp.vertex_slices.size()] = l.slot[i];
        dp.vertex_slices.push_back(stream_slice(in.streams[l.stream[i]]));
    }
    dp.zero_vbuf_slot = l.zero_slot;
    dp.need_zero_vbuf = l.zeros;
}

const PipelineDesc &MetalRenderer::whole_desc(DrawPlan &dp)
{
    if (draw_scratch_.pdesc_layout != dp.layout->serial) {
        std::memcpy(dp.pdesc.layouts, dp.layout->layouts, sizeof(dp.pdesc.layouts));
        std::memcpy(dp.pdesc.attributes, dp.layout->attributes, sizeof(dp.pdesc.attributes));
        draw_scratch_.pdesc_layout = dp.layout->serial;
    }
    if (SWVM_CHECK_KEPT) {
        check_kept(!std::memcmp(dp.pdesc.layouts, dp.layout->layouts, sizeof(dp.pdesc.layouts)) &&
                       !std::memcmp(dp.pdesc.attributes, dp.layout->attributes, sizeof(dp.pdesc.attributes)),
                   "description's layout");
    }
    return dp.pdesc;
}

id<MTLRenderPipelineState> MetalRenderer::kept_state(DrawPlan &dp)
{
    for (const VertexLayout::State &s : dp.layout->states) {
        if (s.pso && !std::memcmp(s.head, &dp.pdesc, VertexLayout::kHead)) {
            if (SWVM_CHECK_KEPT) {
                id<MTLRenderPipelineState> now = nil;
                check_kept(pipelines_.ready_render_pipeline(whole_desc(dp), now) && now == s.pso, "pipeline state");
            }
            return s.pso;
        }
    }
    return nil;
}

void MetalRenderer::keep_state(DrawPlan &dp)
{
    VertexLayout &l = *dp.layout;
    VertexLayout::State &s = l.states[l.next_state];
    l.next_state = (l.next_state + 1) % l.states.size();
    std::memcpy(s.head, &dp.pdesc, VertexLayout::kHead);
    s.pso = dp.pso;
}

void MetalRenderer::give_back_streams(DrawPlan &dp)
{
    pending_slices_.insert(pending_slices_.end(), dp.vertex_slices.begin(), dp.vertex_slices.end());
    dp.vertex_slices.clear();
}

bool MetalRenderer::draw_pipeline_states(DrawInput &in, DrawPlan &dp)
{
    /* The vertex program only captures for the geometry program: none, nothing drawn. */
    if ((in.pipeline->present[3] && (!dp.mod->gs_pso || !dp.mod->gs_vs)) || (dp.fill_rect && !dp.mod->gs_vs)) {
        give_back_streams(dp);
        return false;
    }
    dp.has_gs = in.pipeline->present[3];
    /* Tessellation's programs, all compiled; else nothing drawn. */
    dp.has_tess = in.pipeline->present[2];
    dp.has_tcs = dp.has_tess && in.pipeline->present[1];
    if (dp.has_tess && (!dp.mod->tes || (dp.has_tcs && (!dp.mod->tcs_pso || !dp.mod->tess_factors_pso)))) {
        give_back_streams(dp);
        return false;
    }
    if (!dp.deferred) {
        whole_desc(dp);
    }
    /* The program before rasterization selects among all the viewports, or it is the first. */
    draw_viewports_ =
        in.pipeline->info[dp.has_gs ? 3 : dp.has_tess ? 2 : 0].stores[Shader::IR::Attribute::ViewportIndex] ? 16 : 1;
    if (dp.has_tess && dp.tess_software) {
        /*
         * The vertex program captured (no fragments); the evaluation program a vertex function over
         * the renderer's tessellation's points, drawn, or captured too for the geometry program, whose output
         * is drawn.
         */
        dp.pdesc.vertex_layout = 1;
        fill_targets(dp.pdesc, dp.rt_formats, dp.rt_guest_formats, MTLPixelFormatInvalid, MTLPixelFormatInvalid,
                     *in.regs);
        dp.vs_cap_pso = pipelines_.render_pipeline(dp.pdesc, dp.mod->vs, {}, stall_why_);
        PipelineDesc tes_desc{};
        std::memcpy(&tes_desc, &dp.pdesc, offsetof(PipelineDesc, layouts));
        tes_desc.vertex_layout = 0;
        tes_desc.vertex_function = 3;
        if (dp.has_gs) {
            dp.tes_cap_pso = pipelines_.render_pipeline(tes_desc, dp.mod->tes, {}, stall_why_);
            tes_desc.vertex_function = 1;
            tes_desc.fragment = dp.fragment_kind;
            tes_desc.rasterize = (*in.regs)[kRasterizeEnable] != 0;
            fill_targets(tes_desc, dp.rt_formats, dp.rt_guest_formats, dp.depth_fmt, dp.stencil_fmt, *in.regs,
                         in.pipeline->colour_outputs);
            dp.pso = pipelines_.render_pipeline(tes_desc, dp.mod->gs_vs, dp.fs, stall_why_);
        } else {
            if (dp.points_after && dp.points_cull_one) {
                /*
                 * The evaluation program captured first, for its triangles' faces: its output (it
                 * returns it, tess_points_by_face) rasterized into nothing (no fragments, no colour written).
                 */
                PipelineDesc cap_desc = tes_desc;
                cap_desc.rasterize = 1;
                for (PipelineDesc::Color &c : cap_desc.color) {
                    c.write_mask = 0;
                }
                dp.tes_points_pso = pipelines_.render_pipeline(cap_desc, dp.mod->tes, {}, stall_why_);
            }
            tes_desc.fragment = dp.fragment_kind;
            tes_desc.rasterize = (*in.regs)[kRasterizeEnable] != 0;
            fill_targets(tes_desc, dp.rt_formats, dp.rt_guest_formats, dp.depth_fmt, dp.stencil_fmt, *in.regs,
                         in.pipeline->colour_outputs);
            dp.pso = pipelines_.render_pipeline(tes_desc, dp.mod->tes, dp.fs, stall_why_);
        }
    } else if (dp.has_tess) {
        /* The vertex program captured (no fragments), then the patches drawn. */
        dp.pdesc.vertex_layout = 1;
        fill_targets(dp.pdesc, dp.rt_formats, dp.rt_guest_formats, MTLPixelFormatInvalid, MTLPixelFormatInvalid,
                     *in.regs);
        dp.vs_cap_pso = pipelines_.render_pipeline(dp.pdesc, dp.mod->vs, {}, stall_why_);
        PipelineDesc tess_desc{};
        std::memcpy(&tess_desc, &dp.pdesc, offsetof(PipelineDesc, layouts));
        tess_desc.vertex_layout = 0;
        tess_desc.vertex_function = tessellation_bits(*in.regs, dp.has_tcs);
        tess_desc.fragment = dp.fragment_kind;
        tess_desc.rasterize = (*in.regs)[kRasterizeEnable] != 0;
        fill_targets(tess_desc, dp.rt_formats, dp.rt_guest_formats, dp.depth_fmt, dp.stencil_fmt, *in.regs,
                     in.pipeline->colour_outputs);
        dp.pso = pipelines_.render_pipeline(tess_desc, dp.mod->tes, dp.fs, stall_why_);
    } else if (dp.has_gs || dp.fill_rect) {
        /* The vertex program captured (no fragments), then the geometry program's output (or the rectangles) drawn. */
        dp.pdesc.vertex_layout = 1;
        fill_targets(dp.pdesc, dp.rt_formats, dp.rt_guest_formats, MTLPixelFormatInvalid, MTLPixelFormatInvalid,
                     *in.regs);
        dp.vs_cap_pso = pipelines_.render_pipeline(dp.pdesc, dp.mod->vs, {}, stall_why_);
        PipelineDesc gs_desc{};
        std::memcpy(&gs_desc, &dp.pdesc, offsetof(PipelineDesc, layouts));
        gs_desc.vertex_layout = 0;
        gs_desc.vertex_function = 1;
        gs_desc.fragment = dp.fragment_kind;
        gs_desc.rasterize = (*in.regs)[kRasterizeEnable] != 0;
        fill_targets(gs_desc, dp.rt_formats, dp.rt_guest_formats, dp.depth_fmt, dp.stencil_fmt, *in.regs,
                     in.pipeline->colour_outputs);
        dp.pso = pipelines_.render_pipeline(gs_desc, dp.mod->gs_vs, dp.fs, stall_why_);
    } else {
        dp.pdesc.vertex_layout = 1;
        if (dp.points_by_face_draw) {
            /*
             * The vertex program captured first, for its triangles' faces: its output (it returns
             * it, VertexCapture::kWithOutput) rasterized into nothing (no fragments, no colour written).
             */
            fill_targets(dp.pdesc, dp.rt_formats, dp.rt_guest_formats, MTLPixelFormatInvalid, MTLPixelFormatInvalid,
                         *in.regs);
            dp.pdesc.rasterize = 1;
            for (PipelineDesc::Color &c : dp.pdesc.color) {
                c.write_mask = 0;
            }
            dp.vs_cap_pso = pipelines_.render_pipeline(dp.pdesc, dp.mod->vs, {}, stall_why_);
        }
        dp.pdesc.fragment = dp.fragment_kind;
        dp.pdesc.rasterize = (*in.regs)[kRasterizeEnable] != 0;
        fill_targets(dp.pdesc, dp.rt_formats, dp.rt_guest_formats, dp.depth_fmt, dp.stencil_fmt, *in.regs,
                     in.pipeline->colour_outputs);
        if (dp.layered) {
            dp.pdesc.vertex_function = 4 | uint32_t(MTLPrimitiveTopologyClassTriangle) << 8;
            dp.pso = pipelines_.render_pipeline(dp.pdesc, dp.layered_vs, dp.fs, stall_why_);
        } else if (dp.mod_async.valid()) {
            dp.pso_async = pipelines_.render_pipeline_async(whole_desc(dp), dp.mod_async);
        } else if (!dp.deferred) {
            dp.pso = pipelines_.render_pipeline(dp.pdesc, dp.mod->vs, dp.fs, stall_why_);
        } else if (dp.pso = kept_state(dp); !dp.pso) {
            if (pipelines_.ready_render_pipeline(whole_desc(dp), dp.pso)) {
                if (dp.pso) {
                    keep_state(dp);
                }
            } else {
                std::promise<ShaderModule> compiled;
                compiled.set_value(*dp.mod);
                dp.pso_async = pipelines_.render_pipeline_async(dp.pdesc, compiled.get_future().share());
            }
        }
        /* The prepasses' states: the draw's with nothing written, and no alpha to coverage or one. */
        const auto counted = [&](uint32_t fragment) {
            PipelineDesc d = dp.pdesc;
            d.fragment = fragment;
            d.multisample &= 0xff;
            d.unorm_kinds = 0;
            for (PipelineDesc::Color &c : d.color) {
                c = {}; /* (nor blended: their programs have no second source, which Metal would refuse) */
            }
            return d;
        };
        if (dp.prepass_counter && !dp.layered && !dp.deferred) {
            dp.count_prepass = pipelines_.render_pipeline(counted(4), dp.mod->vs, { count_only_fragment() }, stall_why_);
        }
        if (queries_.counting(Counter::kZcullTiles) && queries_.zcull_counter() && ((*in.regs)[0x547] & 1) &&
            !dp.layered && !dp.deferred && !dp.fill_rect && !dp.points_by_face_draw && !in.pipeline->present[1] &&
            !in.pipeline->present[2] && !in.pipeline->present[3] && (*in.regs)[kRasterizeEnable] != 0 &&
            tile_count_fragment()) {
            dp.tile_prepass = pipelines_.render_pipeline(counted(5), dp.mod->vs, { tile_count_fragment() }, stall_why_);
        }
    }
    if ((!dp.pso && !dp.pso_async.valid()) ||
        ((dp.has_gs || dp.has_tess || dp.points_by_face_draw || dp.fill_rect) && !dp.vs_cap_pso) ||
        (dp.has_tess && dp.tess_software && dp.has_gs && !dp.tes_cap_pso)) {
        give_back_streams(dp);
        return false;
    }
    return true;
}

std::optional<bool> MetalRenderer::draw_captures(DrawInput &in, DrawPlan &dp)
{
    using Shader::Backend::MSL::CaptureLayout;
    dp.capture = dp.has_gs || dp.has_tess || in.stream_out || in.pipeline->points_by_face || dp.fill_rect;
    if (dp.capture) {
        dp.vs_layout.emplace(in.pipeline->info[0].stores, false);
        dp.gs_layout.emplace(in.pipeline->info[3].stores, true);
        const std::vector<uint32_t> elements =
            draw_elements(in.call, cpu_indices(in), (*in.regs)[kPrimitiveRestartEnable] & 1,
                          (*in.regs)[kPrimitiveRestartIndex]);
        dp.prim_vertices = assemble_primitives(in.call.topology, dp.has_gs, elements, dp.prims,
                                               std::clamp((*in.regs)[kPatchSize] & 0xffu, 1u, 32u));
        if (!dp.prim_vertices) {
            core_.log_once("gpu: metal: unimplemented: topology %u with a geometry program or transform "
                           "feedback", uint32_t(in.call.topology));
            give_back_streams(dp);
            return false;
        }
        /* A part of the primitives (or patches) only (draw_by_primitives): their own vertices captured. */
        if (prim_part_) {
            const size_t from = std::min<size_t>(size_t(prim_part_->first) * dp.prim_vertices, dp.prims.size());
            const size_t to = std::min<size_t>(from + size_t(prim_part_->second) * dp.prim_vertices, dp.prims.size());
            dp.prims.erase(dp.prims.begin() + to, dp.prims.end());
            dp.prims.erase(dp.prims.begin(), dp.prims.begin() + from);
            dp.part_base = prim_part_->first;
        }
        uint32_t lo = UINT32_MAX, hi = 0;
        for (uint32_t &v : dp.prims) {
            v += in.call.indexed ? in.call.base_vertex : 0;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        if (!dp.prims.empty()) {
            dp.vid_base = lo;
            dp.vid_count = hi - lo + 1;
            for (uint32_t &v : dp.prims) {
                v -= lo;
            }
        }
        const uint64_t instances = in.call.instance_count;
        dp.capture_bytes = Shader::Backend::MSL::kCaptureHeaderWords * 4 +
                        size_t(instances * dp.vid_count * dp.vs_layout->words * 4);
        bool too_large = instances * dp.vid_count * dp.vs_layout->words * 4 > kMaxCaptureBytes;
        /* An instance's bytes, of the largest capture, and its geometry output's indices. */
        uint64_t instance_bytes = uint64_t(dp.vid_count) * dp.vs_layout->words * 4, instance_indices = 0;
        /* A primitive's largest capture (its vertices', its geometry program's output) and that output's indices. */
        uint64_t prim_bytes = uint64_t(dp.prim_vertices) * dp.vs_layout->words * 4, prim_indices = 0;
        if (dp.has_gs) {
            const uint64_t regions = uint64_t(dp.prims.size() / dp.prim_vertices) * instances *
                                     in.pipeline->gs_invocations;
            dp.gs_max_vertices = std::max(in.pipeline->gs_output_vertices, 1u);
            const uint64_t indices = in.pipeline->gs_output_topology == Shader::OutputTopology::PointList
                                         ? dp.gs_max_vertices : 2 * dp.gs_max_vertices;
            too_large |= regions * dp.gs_max_vertices * dp.gs_layout->words * 4 > kMaxCaptureBytes ||
                         regions * indices > UINT32_MAX / 4;
            const uint64_t instance_regions =
                uint64_t(dp.prims.size() / dp.prim_vertices) * in.pipeline->gs_invocations;
            instance_bytes = std::max(instance_bytes, instance_regions * dp.gs_max_vertices * dp.gs_layout->words * 4);
            instance_indices = instance_regions * indices;
            prim_bytes = std::max(prim_bytes, uint64_t(in.pipeline->gs_invocations) * dp.gs_max_vertices *
                                                  dp.gs_layout->words * 4);
            prim_indices = uint64_t(in.pipeline->gs_invocations) * indices;
            dp.gs_regions = uint32_t(std::min<uint64_t>(regions, UINT32_MAX));
            dp.gs_out_bytes = size_t(regions * dp.gs_max_vertices * dp.gs_layout->words * 4);
            dp.gs_index_count = size_t(regions * indices);
        }
        if (dp.has_tess) {
            const uint64_t regions = uint64_t(dp.prims.size() / dp.prim_vertices) * instances;
            const uint64_t tcs_words =
                dp.has_tcs ? uint64_t(in.pipeline->tess_output_vertices) *
                              CaptureLayout(in.pipeline->info[1].stores, false).words
                        : 0;
            too_large |= regions * (tcs_words + Shader::Backend::MSL::kTessPatchWords) * 4 > kMaxCaptureBytes;
            instance_bytes = std::max(instance_bytes, uint64_t(dp.prims.size() / dp.prim_vertices) *
                                                          (tcs_words + Shader::Backend::MSL::kTessPatchWords) * 4);
            prim_bytes = std::max<uint64_t>(prim_bytes, (tcs_words + Shader::Backend::MSL::kTessPatchWords) * 4);
            dp.tess_regions = uint32_t(std::min<uint64_t>(regions, UINT32_MAX));
            dp.tcs_out_bytes = size_t(regions * tcs_words * 4);
        }
        if (too_large) {
            give_back_streams(dp);
            /* Drawn as parts of as many instances as fit, if one does. */
            const uint64_t fit = std::min(kMaxCaptureBytes / std::max<uint64_t>(instance_bytes, 1),
                                          instance_indices ? (UINT32_MAX / 4) / instance_indices : UINT64_MAX);
            if (instances > 1) {
                /* Else each instance by itself, in parts of its primitives. */
                return draw_by_instances(in, uint32_t(std::clamp<uint64_t>(fit, 1, instances)));
            }
            const uint64_t prim_fit = std::min(kMaxCaptureBytes / std::max<uint64_t>(prim_bytes, 1),
                                               (UINT32_MAX / 4) / std::max<uint64_t>(prim_indices, 1));
            /*
             * Each part's vertex program runs for the vertices its primitives use: one that writes memory only where
             * no two parts share a vertex (lists, not indexed), so that no vertex is run twice.
             */
            const Topology t = in.call.topology;
            const bool disjoint = !in.call.indexed && (t == Topology::Points || t == Topology::Lines ||
                                                       t == Topology::Triangles || t == Topology::Quads ||
                                                       t == Topology::LinesAdjacency ||
                                                       t == Topology::TrianglesAdjacency || t == Topology::Patches);
            if (!prim_part_ && prim_fit >= 1 && (!writes_memory(in.pipeline->info[0]) || disjoint)) {
                const uint32_t total = uint32_t(dp.prims.size() / dp.prim_vertices);
                return draw_by_primitives(in, total, uint32_t(std::min<uint64_t>(prim_fit, total)));
            }
            core_.log_once("gpu: metal: unimplemented: geometry program, tessellation or transform feedback "
                           "draw of over %zu MiB a primitive, or one whose vertex program writes memory",
                           kMaxCaptureBytes >> 20);
            return false;
        }
        if ((dp.has_gs && !dp.gs_regions) || (dp.has_tess && !dp.tess_regions)) {
            give_back_streams(dp);
            return true; /* no primitive */
        }
    }
    return std::nullopt;
}

void MetalRenderer::draw_plain(DrawInput &in, DrawPlan &dp)
{
    const DrawCall &call = in.call;
    DrawOp &d = take_draw_op();
    d.binds.reserve(dp.binds_hint);
    d.pso = dp.pso;
    d.pending = dp.pso_async;
    d.stall_why = stall_why_;
    d.stall_id = in.pipeline->id;
    /*
     * With SWVM_SKIP_UNCOMPILED, left out if its state is still being made when encoded, if it draws into what is
     * drawn anew each frame: the next frames draw it again. Not one counting samples or streaming out (what it
     * leaves is kept), nor what a game draws once (into a texture it keeps, as the Mii editor's faces).
     */
    d.skippable = dp.pso_async.valid() && PipelineCache::skip_uncompiled() && in.into_redrawn && !dp.fragment_counter &&
                  !in.stream_out;
    /* Adjacency drawn as their primitives (assemble_primitives). */
    const bool adjacency = call.topology >= Topology::LinesAdjacency &&
                           call.topology <= Topology::TriangleStripAdjacency;
    const Topology drawn = dp.points_by_face_draw ? Topology::Points
                           : !adjacency                ? call.topology
                           : *dp.prim == MTLPrimitiveTypeLine ? Topology::Lines
                                                           : Topology::Triangles;
    dynamic_state(d.dynamic, *in.regs, dp.target_width, dp.target_height, dp.pass_width, dp.pass_height, dp.has_depth,
                  dp.has_stencil, drawn, dp.rt_guest_formats, dp.depth_attached);
    d.dstate = dp.dstate;
    d.fragment_counter = dp.fragment_counter;
    vertex_binds(d.binds, dp);
    if (dp.need_zero_vbuf) {
        d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, dp.zero_vbuf_slot, stand_ins_.zero_vbuf(), 0));
    }
    ubo_binds(d.binds, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list, dp.vs_ssbo_list.size());
    ubo_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list, dp.fs_ssbo_list.size());
    storage_binds(d.binds, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list.size(),
                  Shader::Backend::MSL::kStorageBufferBase, dp.vs_ssbo_list);
    storage_binds(d.binds, Bind::kFragmentBuffer, Shader::Stage::Fragment, dp.fs_ubo_list.size(),
                  Shader::Backend::MSL::kStorageBufferBase, dp.fs_ssbo_list);
    texture_binds(in, dp, d.binds, Bind::kVertexTexture, 0, dp.vs_tex_count);
    sampler_table(d.binds, Bind::kVertexBuffer, in.pipeline->info[0], in.textures, 0);
    texture_binds(in, dp, d.binds, Bind::kFragmentTexture, dp.vs_tex_count, SIZE_MAX);
    sampler_table(d.binds, Bind::kFragmentBuffer, in.pipeline->info[4], in.textures, dp.vs_tex_count);
    d.prim = *dp.prim;
    d.instances = call.instance_count;
    d.base_instance = call.base_instance;
    id<MTLBuffer> cap_buf = nil;
    if (dp.capture) {
        /*
         * Transform feedback, or the faces of triangles drawn as points (points_by_face): the
         * vertex program's outputs captured too (VertexCapture).
         */
        cap_buf = pool_.acquire_shared(dp.capture_bytes);
        const uint32_t header[Shader::Backend::MSL::kCaptureHeaderWords] = {
            call.base_instance, dp.vid_base, dp.vid_count, call.instance_count
        };
        std::memcpy([cap_buf contents], header, sizeof(header));
        d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, Shader::Backend::MSL::kGsCaptureBufferIndex,
                                          cap_buf, 0));
        if (in.stream_out) {
            dp.stream_out_bufs = { cap_buf, nil };
        } else {
            pending_bufs_.push_back(cap_buf);
        }
    } else if (in.pipeline->vs_captures) {
        /*
         * Streamed out by an earlier draw of the same triangles (polygon_modes): the program still captures, to a
         * header of no vertices, which writes nothing.
         */
        static_assert(Shader::Backend::MSL::kCaptureHeaderWords == 4, "zero_vbuf's words");
        d.binds.push_back(Bind::of_buffer(Bind::kVertexBuffer, Shader::Backend::MSL::kGsCaptureBufferIndex,
                                          stand_ins_.zero_vbuf(), 0));
    }

    if (dp.points_by_face_draw) {
        /*
         * The capture first, waited for; then, of each instance, the vertices of the triangles of
         * the face drawn (the other culled), as points.
         */
        end_pass();
        std::vector<Bind> cap;
        vertex_binds(cap, dp);
        if (dp.need_zero_vbuf) {
            cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, dp.zero_vbuf_slot, stand_ins_.zero_vbuf(), 0));
        }
        ubo_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list, dp.vs_ssbo_list.size());
        storage_binds(cap, Bind::kVertexBuffer, Shader::Stage::VertexB, dp.vs_ubo_list.size(),
                      Shader::Backend::MSL::kStorageBufferBase, dp.vs_ssbo_list);
        cap.push_back(Bind::of_buffer(Bind::kVertexBuffer, Shader::Backend::MSL::kGsCaptureBufferIndex,
                                      cap_buf, 0));
        texture_binds(in, dp, cap, Bind::kVertexTexture, 0, dp.vs_tex_count);
        sampler_table(cap, Bind::kVertexBuffer, in.pipeline->info[0], in.textures, 0);
        rec([pt = dp.pt, vs_cap_pso = dp.vs_cap_pso, cap = std::move(cap), dstate = dp.dstate, call,
             idx = dp.idx_slice, itype = dp.itype](EncCtx &x) {
            encode_vertex_capture(x, pt, vs_cap_pso, cap, dstate, call, idx, itype);
        });
        flush_cmd(true);
        draw_cmd();
        const std::vector<std::vector<uint32_t>> lists = points_of_face(*in.regs, *dp.vs_layout, cap_buf, dp.prims,
                                                                        dp.vid_base, dp.vid_count,
                                                                        call.instance_count);
        for (uint32_t i = 0; i < call.instance_count; i++) {
            if (lists[i].empty()) {
                continue;
            }
            UmaSlice list = pool_.stage_shared(lists[i].data(), lists[i].size() * 4);
            DrawOp e = d;
            e.prim = MTLPrimitiveTypePoint;
            e.call = DrawOp::kIndexed;
            e.count = lists[i].size();
            e.index_type = MTLIndexTypeUInt32;
            e.buffer = list.buffer;
            e.offset = list.offset;
            e.base_vertex = 0;
            e.instances = 1;
            e.base_instance = call.base_instance + i;
            render_encoder(dp.pt, in);
            rec([e = std::move(e)](EncCtx &x) { encode_draw(x, e); });
            pending_slices_.push_back(list);
        }
        d.call = DrawOp::kNone;
    }
    /* Metal has none of these: drawn as lists of their triangles or lines. */
    const bool expanded = call.topology == Topology::TriangleFan || call.topology == Topology::Polygon ||
                          call.topology == Topology::Quads || call.topology == Topology::LineLoop;
    if (dp.points_by_face_draw) {
        /* drawn above */
    } else if (dp.provoking) {
        std::vector<uint32_t> out_idx;
        const uint32_t vpp = provoking_primitives(call.topology, (*in.regs)[kProvokingVertexLast] & 1,
                                                  draw_elements(call, cpu_indices(in), dp.restart, dp.restart_index),
                                                  out_idx);
        d.call = DrawOp::kNone;
        if (!out_idx.empty()) {
            UmaSlice exp_slice = pool_.stage_shared(out_idx.data(), out_idx.size() * 4);
            d.prim = vpp == 2 ? MTLPrimitiveTypeLine : MTLPrimitiveTypeTriangle;
            d.call = DrawOp::kIndexed;
            d.count = out_idx.size();
            d.index_type = MTLIndexTypeUInt32;
            d.buffer = exp_slice.buffer;
            d.offset = exp_slice.offset;
            d.base_vertex = call.indexed ? call.base_vertex : 0;
            pending_slices_.push_back(exp_slice);
        }
    } else if (call.args_ticket && !call.args_instances) {
        d.call = DrawOp::kIndexed; /* (draw_indirect) */
    } else if (adjacency || expanded) {
        std::vector<uint32_t> out_idx;
        const uint32_t vpp = assemble_primitives(
            call.topology, false, draw_elements(call, cpu_indices(in), dp.restart, dp.restart_index), out_idx);
        if (!out_idx.empty()) {
            UmaSlice exp_slice = pool_.stage_shared(out_idx.data(), out_idx.size() * 4);
            d.prim = vpp == 2 ? MTLPrimitiveTypeLine : MTLPrimitiveTypeTriangle;
            d.call = DrawOp::kIndexed;
            d.count = out_idx.size();
            d.index_type = MTLIndexTypeUInt32;
            d.buffer = exp_slice.buffer;
            d.offset = exp_slice.offset;
            d.base_vertex = call.indexed ? call.base_vertex : 0;
            pending_slices_.push_back(exp_slice);
        }
    } else if (call.indexed) {
        if (dp.idx_slice.buffer) {
            d.call = DrawOp::kIndexed;
            d.count = call.count;
            d.index_type = dp.itype;
            d.buffer = dp.idx_slice.buffer;
            d.offset = dp.idx_slice.offset;
            d.base_vertex = call.indices_ticket ? 0 : call.base_vertex; /* (in those: pending_indices) */
        }
    } else {
        d.call = DrawOp::kPlain;
        d.first = call.first;
        d.count = call.count;
    }
    const bool conditional = in.predicate && predicated(d, in.predicate, in);
    if (in.predicate && !conditional) {
        d.call = DrawOp::kNone;
    }
    dp.pt.replaced = replaced_attachments(in, dp, d);
    render_encoder(dp.pt, in, dp.tile_prepass || dp.count_prepass);
    counts_in_ = 0;
    if (call.args_ticket) {
        draw_indirect(d, in); /* (render_encoder may have sent a batch: its arguments are of this one) */
    }
    if (conditional) {
        queries_.keep_predicate(in.predicate); /* (render_encoder may have sent a batch: the draw goes in the next) */
    }
    /* The prepasses (DrawPlan::count_prepass, tile_prepass), their samples not in an occlusion query's count. */
    const auto prepass = [&](DrawOp &&e) {
        e.pending = {};
        rec([e = std::move(e), visibility = pass_visibility_ != nil, counting = last_visibility_counting_,
             offset = last_visibility_offset_](EncCtx &x) {
            if (visibility) {
                x.count_samples(false, 0);
            }
            encode_draw(x, e);
            if (visibility) {
                x.count_samples(counting, offset);
            }
        });
    };
    if (dp.tile_prepass && d.call != DrawOp::kNone) {
        /* The draw's bitmap of tiles: the counter's address, the tiles a row, then a bit a tile. */
        const uint32_t across = (dp.target_width + 7) / 8, down = (dp.target_height + 7) / 8;
        const size_t bytes = 16 + size_t(across * down + 31) / 32 * 4;
        id<MTLBuffer> map = pool_.acquire_shared(bytes);
        auto *words = static_cast<uint32_t *>([map contents]);
        std::memset(words, 0, bytes);
        const uint64_t at = queries_.zcull_counter().gpuAddress;
        words[0] = uint32_t(at);
        words[1] = uint32_t(at >> 32);
        words[2] = across;
        pending_bufs_.push_back(map);
        DrawOp e = d;
        e.pso = dp.tile_prepass;
        e.dynamic.depth_stencil = true;
        e.dynamic.depth_stencil_state = no_tests_;
        e.dynamic.stencil_ref = false;
        e.binds.push_back(Bind::of_buffer(Bind::kFragmentBuffer, 0, map, 0));
        e.binds.push_back(Bind::of_buffer(Bind::kFragmentUse, 0, queries_.zcull_counter(), 0));
        prepass(std::move(e));
    }
    if (dp.count_prepass && d.call != DrawOp::kNone) {
        DrawOp e = d;
        e.pso = dp.count_prepass;
        if (e.dynamic.depth_stencil) {
            e.dynamic.depth_stencil_state =
                pipelines_.depth_stencil_state(*in.regs, dp.has_depth, dp.has_stencil, true);
        }
        e.dstate.fragment_counter = dp.prepass_counter.gpuAddress;
        e.fragment_counter = dp.prepass_counter;
        e.once = true;
        prepass(std::move(e));
    }
    const bool encoded = d.call != DrawOp::kNone; /* (@d goes with it) */
    rec([this, p = &d](EncCtx &x) { encode_draw(x, *p); give_draw_op(p); });
    /* (Of a layered draw with its last layer: the others' vertices may be there.) */
    if (in.stream_out && in.stream_out_placed && (encoded || dp.points_by_face_draw) && !in.more_layers) {
        place_stream_out(in, dp, cap_buf);
    }
}

void MetalRenderer::finish_draw(DrawInput &in, DrawPlan &dp)
{
    const DrawCall &call = in.call;
    if (!dp.atomic_copies.empty()) {
        end_pass();
        rec([atomic_copies = dp.atomic_copies](EncCtx &x) {
            TextureCache::encode_atomic_copies(x, atomic_copies, true);
        });
    }
    if (dp.idx_slice.buffer) pending_slices_.push_back(dp.idx_slice);
    for (auto &s : dp.ubo_slices) pending_slices_.push_back(s);
    for (auto &s : dp.vertex_slices) pending_slices_.push_back(s);
    for (id<MTLTexture> t : dp.image_temps) retire(t); /* */
    trim_buffers();
    /* What it streams out goes by the CPU (or its capture takes much memory: kMostCaptured). */
    const bool captured = in.stream_out && (!in.stream_out_placed || dp.capture_bytes > kMostCaptured);
    if (in.stream_out && !captured) {
        captured_bytes_ += dp.capture_bytes;
        pending_bufs_.push_back(dp.stream_out_bufs[0]);
        dp.stream_out_bufs[0] = nil;
    }

    if (dp.ssbo_written && !dp.need_wait && !captured) {
        /*
         * The storage buffers written, brought as reads (StorageBufferData::ticket) as a dispatch's: to
         * memory once the GPU is done and anything touches it, not waited for now.
         */
        AsyncRead r;
        r.ticket = readbacks_.next_ticket_++;
        r.batch = batch_;
        for (size_t i = 0; i < dp.ssbo_bufs.size(); i++) {
            StorageBufferData &b = in.storage_buffers[i];
            if (b.written && b.bytes()) {
                b.ticket = r.ticket;
                b.index = r.bufs.size();
                r.bufs.push_back({ b.index, dp.ssbo_bufs[i], 0, b.bytes(), nullptr, true });
                /* A pending write's buffer: this write-back brings that one's too. */
                if (b.from_ticket) {
                    r.bufs.back().shared = true;
                    readbacks_.supersede(b.from_ticket, b.from_index);
                }
                /* A kept copy written in place (storage_buffer): the copy's, a reference only. */
                if (b.key && !b.from_ticket) {
                    r.bufs.back().shared = true;
                }
                if (pass_open_) {
                    pass_writes_.push_back({ dp.ssbo_bufs[i], b.store_constant, b.store_value });
                }
            } else if (!dp.ssbo_kept[i]) {
                pending_bufs_.push_back(dp.ssbo_bufs[i]);
            }
        }
        readbacks_.async_reads_.push_back(std::move(r));
        readbacks_.publish_read(readbacks_.async_reads_.back());
        texture_cache_.unstage_images(in.images, dp.image_bufs, false);
        maybe_flush_batch();
    } else if (dp.need_wait || dp.ssbo_written || captured) {
        flush_cmd(true);
        for (size_t i = 0; i < dp.ssbo_bufs.size() && i < in.storage_buffers.size(); i++) {
            StorageBufferData &b = in.storage_buffers[i];
            if (b.written) {
                b.data.resize(b.bytes());
                std::memcpy(b.data.data(), [dp.ssbo_bufs[i] contents], b.data.size());
                b.pieces.clear(); /* (in it now: a draw that goes on from it does not take them again) */
            }
            if ((b.from_ticket || b.key) && b.written) {
                [dp.ssbo_bufs[i] release];
            } else if (!dp.ssbo_kept[i]) {
                pool_.recycle(dp.ssbo_bufs[i]);
            }
        }
        texture_cache_.unstage_images(in.images, dp.image_bufs, true);
        /* Transform feedback, from what the draw captured. */
        if (in.stream_out_placed) {
            /* there already (place_stream_out) */
        } else if (in.stream_out && dp.has_gs && dp.stream_out_bufs[0]) {
            stream_out_geometry(in, *dp.gs_layout, dp.gs_regions, dp.gs_index_count / dp.gs_regions,
                                dp.stream_out_bufs[0], dp.stream_out_bufs[1]);
        } else if (in.stream_out && dp.tess_software) {
            /* The tessellation's primitives, in order, of what the evaluation program captured. */
            const auto *v = dp.stream_out_bufs[0] ? static_cast<const float *>([dp.stream_out_bufs[0] contents]) +
                                                     Shader::Backend::MSL::kCaptureHeaderWords
                                               : nullptr;
            stream_out(in, *dp.tes_layout, dp.tess_vpp, v ? dp.tess_list.size() / dp.tess_vpp : 0,
                       [&](size_t p, uint32_t k) {
                           return v + size_t(dp.tess_list[p * dp.tess_vpp + k]) * dp.tes_layout->words;
                       });
        } else if (in.stream_out && !dp.has_gs) {
            const auto *v = static_cast<const float *>([dp.stream_out_bufs[0] contents]) +
                            Shader::Backend::MSL::kCaptureHeaderWords;
            const size_t count = dp.prims.size() / dp.prim_vertices;
            stream_out(in, *dp.vs_layout, dp.prim_vertices, count * call.instance_count,
                       [&](size_t p, uint32_t k) {
                           const size_t instance = p / count;
                           const uint32_t slot = dp.prims[(p % count) * dp.prim_vertices + k];
                           return v + (instance * dp.vid_count + slot) * dp.vs_layout->words;
                       });
        }
        for (id<MTLBuffer> b : dp.stream_out_bufs) {
            if (b) {
                pool_.recycle(b);
            }
        }
    } else {
        for (size_t i = 0; i < dp.ssbo_bufs.size(); i++) {
            if (!dp.ssbo_kept[i]) {
                pending_bufs_.push_back(dp.ssbo_bufs[i]);
            }
        }
        texture_cache_.unstage_images(in.images, dp.image_bufs, false);
        maybe_flush_batch();
    }
    texture_cache_.evict_textures();
}

} // namespace tegra_gpu::metal::impl
