/*
 * Tegra X1 GM20B GPU core: whether a draw covers a whole render target, from its shader and vertices alone.
 */
#include "coverage.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace tegra_gpu {

namespace {

using Op = ScreenPosition::Op;

/*
 * The programs are compiled with Metal's safe math (PipelineCache): each operation as IEEE has it, at most fused, not
 * reordered. With relaxed or fast math what is exact here would not be there.
 */
/* @v as the GPU may have it: what it rounds, a few steps of a float to either side, and denormals or 0. */
Interval around(Interval v, double steps)
{
    const auto widen = [steps](double x) { return std::abs(x) * steps * 0x1p-23 + 0x1p-120; };
    return { v.low - widen(v.low), v.high + widen(v.high) };
}

bool exact(const Interval &v)
{
    return v.low == v.high;
}

/* @v, all it may be known exactly (@sure) and a float: itself, else what rounding may make of it. */
Interval rounded(const Interval &v, bool sure)
{
    return sure && exact(v) && (v.low == 0.0 || std::abs(v.low) >= 0x1p-120) && double(float(v.low)) == v.low
               ? v
               : around(v, 2.0);
}

Interval product(const Interval &a, const Interval &b)
{
    const double all[4] = { a.low * b.low, a.low * b.high, a.high * b.low, a.high * b.high };
    return { *std::min_element(all, all + 4), *std::max_element(all, all + 4) };
}

Interval times(const Interval &a, const Interval &b)
{
    return rounded(product(a, b), true); /* (two floats' product is exact as a double) */
}

/* (Fused or not: an exact product is one float; what is not has room for either's rounding.) */
Interval plus(const Interval &a, const Interval &b)
{
    const Interval sum{ a.low + b.low, a.high + b.high };
    const bool sure = exact(a) && exact(b) && sum.low - a.low == b.low && sum.low - b.low == a.low;
    return rounded(sum, sure);
}

/* Whether @a is below @b (or the same, with @same): 1, 0, or -1 if that is not sure. */
int below(const Interval &a, const Interval &b, bool same)
{
    if (exact(a) && exact(b)) {
        return same ? a.low <= b.low : a.low < b.low;
    }
    return a.high < b.low ? 1 : a.low > b.high ? 0 : -1;
}

int equal(const Interval &a, const Interval &b)
{
    if (exact(a) && exact(b)) {
        return a.low == b.low;
    }
    return a.high < b.low || a.low > b.high ? 0 : -1;
}

} // namespace

bool find_position(const ScreenPosition &position, bool (*fetch)(void *, const ScreenPosition::Step &, float &), void *ctx,
                   Interval (&at)[4])
{
    Interval value[ScreenPosition::kMaxSteps];
    for (size_t s = 0; s < position.steps; s++) {
        const ScreenPosition::Step &step = position.step[s];
        const auto from = [&](int n) -> const Interval & { return value[step.from[n]]; };
        Interval v{};
        int holds = 0; /* what a comparison says */
        switch (step.op) {
        case Op::Constant:
        case Op::Attribute:
        case Op::Uniform: {
            float f = std::bit_cast<float>(step.constant);
            if (step.op != Op::Constant && !fetch(ctx, step, f)) {
                return false;
            }
            v = rounded({ f, f }, true);
            break;
        }
        case Op::Neg: v = { -from(0).high, -from(0).low }; break;
        case Op::Abs: {
            const Interval &a = from(0);
            v = a.low >= 0.0 ? a : a.high <= 0.0 ? Interval{ -a.high, -a.low } : Interval{ 0.0, std::max(-a.low, a.high) };
            break;
        }
        case Op::Saturate: v = { std::clamp(from(0).low, 0.0, 1.0), std::clamp(from(0).high, 0.0, 1.0) }; break;
        case Op::Recip:
            if (from(0).low <= 0.0 && from(0).high >= 0.0) {
                return false;
            }
            v = { 1.0 / from(0).high, 1.0 / from(0).low };
            v = exact(v) && std::abs(v.low) == 1.0 ? v : around(v, 4.0);
            break;
        case Op::Mul: v = times(from(0), from(1)); break;
        case Op::Add: v = plus(from(0), from(1)); break;
        case Op::Min: v = { std::min(from(0).low, from(1).low), std::min(from(0).high, from(1).high) }; break;
        case Op::Max: v = { std::max(from(0).low, from(1).low), std::max(from(0).high, from(1).high) }; break;
        case Op::Fma: v = plus(times(from(0), from(1)), from(2)); break;
        case Op::Equal: holds = equal(from(0), from(1)); break;
        case Op::NotEqual: holds = equal(from(0), from(1)); holds = holds < 0 ? -1 : !holds; break;
        case Op::Less: holds = below(from(0), from(1), false); break;
        case Op::LessEqual: holds = below(from(0), from(1), true); break;
        case Op::Greater: holds = below(from(1), from(0), false); break;
        case Op::GreaterEqual: holds = below(from(1), from(0), true); break;
        case Op::Select:
            if (!exact(from(0))) {
                return false;
            }
            v = from(0).low != 0.0 ? from(1) : from(2);
            break;
        }
        if (holds < 0) {
            return false;
        }
        if (step.op >= Op::Equal && step.op <= Op::GreaterEqual) {
            v = { double(holds), double(holds) };
        }
        /* (Nor NaN; and what is next to the largest float might not be finite.) */
        if (!(v.low >= -0x1p126 && v.high <= 0x1p126)) {
            return false;
        }
        value[s] = v;
    }
    for (int c = 0; c < 4; c++) {
        at[c] = value[position.out[c]];
    }
    return true;
}

uint32_t color_components(uint32_t format)
{
    switch (format) {
    case 0xe5: case 0xe3: case 0xe4:                                             /* R32 */
    case 0xee: case 0xef: case 0xf0: case 0xf1: case 0xf2:                       /* R16 */
    case 0xf3: case 0xf4: case 0xf5: case 0xf6:                                  /* R8 */
        return 0x0001;
    case 0xcb: case 0xcc: case 0xcd:                                             /* R32G32 */
    case 0xda: case 0xdb: case 0xdc: case 0xdd: case 0xde:                       /* R16G16 */
    case 0xea: case 0xeb: case 0xec: case 0xed:                                  /* R8G8 */
        return 0x0011;
    case 0xe0: case 0xe8:                                                        /* B10G11R11_FLOAT, R5G6B5 */
        return 0x0111;
    default: return 0x1111;
    }
}

bool covers_pixels(const WindowPoint *v, size_t n, uint32_t width, uint32_t height)
{
    constexpr double kMargin = 0.25, kFar = 32768; /* (a triangle over 16384 pixels has a corner there) */
    /* The pixels' centres, with the margin around them. */
    const double x0 = 0.5 - kMargin, y0 = 0.5 - kMargin, x1 = width - 0.5 + kMargin, y1 = height - 0.5 + kMargin;
    for (size_t i = 0; i < 3 * n; i++) {
        /* (Past that a GPU may clip, or have fewer bits for the edges. Nor NaN.) */
        if (!(std::abs(v[i].x) <= kFar && std::abs(v[i].y) <= kFar)) {
            return false;
        }
    }
    for (size_t t = 0; t < n; t++) {
        const WindowPoint *p = v + 3 * t;
        const double area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
        bool inside = area != 0.0;
        for (int e = 0; e < 3 && inside; e++) {
            const WindowPoint &a = p[e], &b = p[(e + 1) % 3];
            for (int c = 0; c < 4 && inside; c++) {
                const double x = c & 1 ? x1 : x0, y = c & 2 ? y1 : y0;
                const double side = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
                inside = area > 0.0 ? side >= 0.0 : side <= 0.0;
            }
        }
        if (inside) {
            return true;
        }
    }
    if (n != 2) {
        return false;
    }
    /*
     * Each triangle three of a rectangle's four corners, the one it lacks opposite the other's: halves with the
     * diagonal in common, the same two points, so no pixel between them is left out.
     */
    const auto [left, right] = std::minmax_element(v, v + 6, [](auto &a, auto &b) { return a.x < b.x; });
    const auto [top, bottom] = std::minmax_element(v, v + 6, [](auto &a, auto &b) { return a.y < b.y; });
    if (!(left->x <= x0 && right->x >= x1 && top->y <= y0 && bottom->y >= y1)) {
        return false;
    }
    int lacks[2];
    for (int t = 0; t < 2; t++) {
        uint32_t corners = 0;
        for (int i = 0; i < 3; i++) {
            const WindowPoint &p = v[3 * t + i];
            if ((p.x != left->x && p.x != right->x) || (p.y != top->y && p.y != bottom->y)) {
                return false;
            }
            corners |= 1u << ((p.x == right->x) | (p.y == bottom->y) << 1);
        }
        switch (corners ^ 0xf) {
        case 1: lacks[t] = 0; break;
        case 2: lacks[t] = 1; break;
        case 4: lacks[t] = 2; break;
        case 8: lacks[t] = 3; break;
        default: return false; /* (two the same) */
        }
    }
    return (lacks[0] ^ lacks[1]) == 3;
}

} // namespace tegra_gpu
