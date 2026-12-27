/*
 * Tegra X1 GM20B GPU core: whether a draw covers a whole render target, from its shader and vertices alone.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace Shader::IR {
struct Program;
}

namespace tegra_gpu {

/*
 * How a vertex program finds its position, when it does so in a few steps of plain arithmetic from its attributes'
 * components and constants, set once whatever else it does. Else not @known.
 */
struct ScreenPosition {
    enum class Op : uint8_t { Constant, Attribute, Uniform, Neg, Abs, Saturate, Recip, Mul, Add, Min, Max, Fma, Equal,
                              NotEqual, Less, Greater, LessEqual, GreaterEqual, Select };
    static constexpr size_t kMaxSteps = 96;
    struct Step {
        Op op;
        uint8_t from[3];   /* the steps whose results it takes; an attribute's number and component; a uniform's buffer */
        uint32_t constant; /* its bits; a uniform's offset */
    };
    bool known = false;
    uint8_t steps = 0;
    uint8_t out[4] = {}; /* the steps that are x, y, z, w */
    std::array<Step, kMaxSteps> step{};
};
ScreenPosition screen_position(const Shader::IR::Program &program);
/* All a value may be on the GPU, however it rounds or fuses what finds it; one value if that is exact. */
struct Interval {
    double low, high;
};
/*
 * The position it finds for a vertex, @fetch(@ctx) what an Attribute or a Uniform step takes; false if that is not to
 * be had, or if a value on the way may be not finite, or on either side of what a comparison asks.
 */
bool find_position(const ScreenPosition &position, bool (*fetch)(void *, const ScreenPosition::Step &, float &), void *ctx,
                   Interval (&at)[4]);

/* The components a render target of @format has, as SET_COLOR_TARGET_WRITE_MASK's bits (all, if not surely fewer). */
uint32_t color_components(uint32_t format);

struct WindowPoint {
    double x, y;
};
/*
 * Whether triangles @v (3 points each, @n of them: 1 or 2) cover the centre of every pixel of 0..@width, 0..@height:
 * one that holds them all, or the two halves of a rectangle that does. By a quarter of a pixel at least, far more
 * than the rasterizer's 1/256 grid or a shader's rounding moves an edge.
 */
bool covers_pixels(const WindowPoint *v, size_t n, uint32_t width, uint32_t height);

} // namespace tegra_gpu
