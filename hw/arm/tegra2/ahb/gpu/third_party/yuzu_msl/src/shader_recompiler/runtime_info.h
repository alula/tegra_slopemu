// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/varying_state.h"

namespace Shader {

enum class AttributeType : u8 {
    Float,
    SignedInt,
    UnsignedInt,
    SignedScaled,
    UnsignedScaled,
    Disabled,
};

/*
 * (swvm) How the host fetches a vertex attribute its formats cannot: as raw integers the program converts.
 * Scaled32: 32-bit components of a scaled type (no host conversion to float). Packed1010102: 10_10_10_2 of an
 * integer or scaled type, one word.
 */
enum class AttributeFetch : u8 {
    Direct,
    Scaled32,
    Packed1010102,
};

enum class InputTopology {
    Points,
    Lines,
    LinesAdjacency,
    Triangles,
    TrianglesAdjacency,
};

enum class CompareFunction {
    Never,
    Less,
    Equal,
    LessThanEqual,
    Greater,
    NotEqual,
    GreaterThanEqual,
    Always,
};

enum class TessPrimitive {
    Isolines,
    Triangles,
    Quads,
};

/*
 * (swvm) A target the fragment program blends itself: its kind (shader_blend_kind: 1 fp16, 2 unorm16, 3 RGB10A2,
 * 4 R5G6B5, 5 A1R5G5B5, 6 snorm8, 7 snorm16),
 * RGB's and alpha's equations (MTLBlendOperation's numbers: add, subtract, reverse subtract, min, max) and factors
 * (MTLBlendFactor's: zero, one, source colour, its one minus, source alpha, its, destination colour, its, destination
 * alpha, its, source alpha saturated, constant colour, its, constant alpha, its).
 */
struct ShaderBlend {
    u8 kind{};
    u8 rgb_eq{}, rgb_src{}, rgb_dst{};
    u8 alpha_eq{}, alpha_src{}, alpha_dst{};
    u8 reserved{};
};

struct RuntimeInfo {
    std::array<AttributeType, 32> generic_input_types{};
    std::array<AttributeFetch, 32> attribute_fetch{}; /* (swvm) */
    /*
     * (swvm) The vertex streams fetched by the vertex program itself (more than the buffer indices it leaves:
     * VertexStreamSlots), from the table at buffer @stream_table_slot (StreamTableEntry each, in stream order), with
     * the attributes' formats (SET_VERTEX_ATTRIBUTE_A).
     */
    u32 table_streams{};
    u32 table_attributes{}; /* (the attributes of those the program loads, fetched from their format) */
    u32 stream_table_slot{};
    std::array<u32, 32> attribute_formats{};
    VaryingState previous_stage_stores;
    std::map<IR::Attribute, IR::Attribute> previous_stage_legacy_stores_mapping;

    bool force_early_z{};

    TessPrimitive tess_primitive{};
    /*
     * (swvm) Of an evaluation program: run as a vertex function over the domain points the renderer tessellated
     * (TessellationSoftware), not after Metal's tessellator.
     */
    bool tess_software{};

    InputTopology input_topology{};

    std::optional<CompareFunction> alpha_test_func;
    float alpha_test_reference{};
    /// (swvm) Target 0 is blended with a second source: a program with a color output 0 gives it its output 1 so
    bool dual_source_blend{};
    /// (swvm) Alpha to coverage with the dither control on: color 0's alpha dithers fragments away (Ryujinx's)
    bool alpha_to_coverage_dither{};
    /// (swvm) Alpha to coverage is on: color 0's alpha goes to Metal as it is, for the coverage (BuildUnormStore)
    bool alpha_to_coverage{};
    /// (swvm) Viewport 0 has a coordinate swizzle (MslDrawState::swizzle): the last program before rasterization
    /// applies it to its position
    bool viewport_swizzle{};
    /// (swvm) The window's coordinates are not the targets' pixels (SET_WINDOW_OFFSET_X/Y set, or the origin at the
    /// lower left): the fragment program's window position read in the window's (MslDrawState::window_*)
    bool window_transform{};
    /// (swvm) Points rasterized with OpenGL's centre rule (SET_POINT_CENTER_MODE 0, sprites off: a square's right
    /// edge in, its left out; Metal's is Direct3D's): the last program before rasterization moves them right
    /// (MslDrawState::point_nudge)
    bool point_nudge{};
    /// (swvm) 1-pixel lines Metal draws, moved a subpixel step left and up (MslDrawState::point_nudge,
    /// line_nudge_y) so that their diamond ties are the console's
    bool line_nudge{};
    /// (swvm) Window clip rectangles (SET_WINDOW_CLIP_ENABLE): a fragment inside (or outside, or any)
    /// MslDrawState's rectangles discarded, as its mode
    bool window_clip{};
    /// (swvm) Depth bounds test: the depth stored at the pixel (a copy of the target at texture
    /// kDepthBoundsTextureIndex) against MslDrawState's bounds; a fragment outside them discarded
    bool depth_bounds{};
    /// (swvm) Conservative rasterization (tegra_gpu::conservative_raster): the fragment discarded unless its pixel's
    /// square, grown by the dilation, touches the primitive, as kConservativeTextureIndex's record of it
    /// (gl_PrimitiveID's) tells
    bool conservative{};
    /// (swvm) Mixed samples (tegra_gpu::raster_samples): the samples covered (of these, at sample_locations' bytes)
    /// counted against the same record as conservative's (without its growth); none covered discarded. Then,
    /// with coverage_modulation (1 RGB, 2 alpha, 3 RGBA), each colour output's components times the factor of
    /// the count (coverage_factors)
    u32 raster_samples{};
    std::array<u32, 4> sample_locations{};
    u32 coverage_modulation{};
    std::array<float, 32> coverage_factors{};
    /// (swvm) Smoothed lines (1) or points (2), or conservative points (3: discarded or not, no alpha factor)
    /// (tegra_gpu::smooth_primitives): swvm_cov the 5-bit coverage of the
    /// pixel's centre (0: discarded) by the record (as conservative's: kConservativeTextureIndex), coverage_modulation
    /// (2) and coverage_factors then giving alpha its factor
    u32 smooth{};
    /// (swvm) SET_HYBRID_ANTI_ALIAS_CONTROL: how many times the fragment program runs for a pixel, each for its share of
    /// the samples (sample s for s % sample_passes); centroid_per_pass: the centroid is of these alone. Metal runs it
    /// once or for each sample
    u32 sample_passes{1};
    bool centroid_per_pass{};
    /// (swvm) Of 8 samples (else 0): Metal draws them as two passes of 4, msl_state.first_sample the pass's first one's
    /// number, msl_state.total_samples the samples there are in all (fewer where the host makes do with one pass).
    /// 2: of filled triangles, whose coverage of the other pass's samples is worked out from their barycentrics
    u32 eight_samples{};
    /// (swvm) SET_VIEWPORT_PIXEL integer centres: the host's viewport moved half a pixel right and down, so
    /// coverage is found at the pixel's corner; the window position read is less that half pixel (an integer)
    bool integer_pixel_centers{};
    /// (swvm) Point sprites' (drawing points with them on): the point coordinate's origin at the bottom (t = 1 at the
    /// top row), and the fixed-function texture coordinates (a bit each) whose s and t are the point coordinate
    bool point_coord_lower_left{};
    u32 point_coord_generate{};
    /// (swvm) Points drawn as sprites (SET_POINT_SPRITE): else the point coordinate reads 0 (measured, raster_probe
    /// point_sprite)
    bool point_sprite{};
    /// (swvm) SET_SHADE_MODE flat: the colour inputs flat, as the provoking vertex's (measured, raster_probe
    /// fixed_colour; generics unaffected)
    bool flat_colors{};
    /// (swvm) SET_ATTRIBUTE_DEFAULT: what fixed-function inputs no previous stage writes read (bit 0 front diffuse
    /// 1111 / 0001, bit 1 front specular 0001 / 0000, bit 3 texture coordinates 0001 / 0000)
    u32 attribute_default{0x0e};
    /// (swvm) The previous stage's Info::legacy_declared: declared outputs it never writes read 0, not the default
    u32 previous_stage_legacy_declared{};
    /// (swvm) Polygon stipple, if on: row y of the window uses word y & 31, pixel x its bit 7 - (x & 7) of byte
    /// (x >> 3) & 3 (each byte from its top bit, as OpenGL's); a fragment of a clear bit is discarded
    std::optional<std::array<u32, 32>> polygon_stipple;
    /// (swvm) The samples each pixel of a 2x2 quad may cover (X0Y0, X1Y0, X0Y1, X1Y1), if any is masked
    std::optional<std::array<u32, 4>> sample_masks;
    /// (swvm) The logic op (GL's, less 0x1500), if enabled: applied to the stored bits of each target with
    /// logic_op_bits (its components' widths, a byte each), with what the target holds (framebuffer fetch)
    std::optional<u32> logic_op;
    std::array<u32, 8> logic_op_bits{};
    /// (swvm) Advanced blending: the blend microcode (its first blend_ucode_size words), run on each color output
    /// of blend_ucode_targets with what its target holds; bit 0 of blend_ucode_enable: it computes RGB, bit 1 alpha.
    /// blend_ucode_clamp: the targets whose outputs are clamped to [0, 1] first (normalized ones)
    u32 blend_ucode_enable{};
    u32 blend_ucode_size{};
    std::array<u32, 128> blend_ucode{};
    std::array<std::array<float, 3>, 8> blend_ucode_constants{};
    u32 blend_ucode_targets{};
    u32 blend_ucode_clamp{};
    /// (swvm) The targets the fragment program blends itself (shader_blend_targets), with what the target holds
    /// (framebuffer fetch), and how (ShaderBlend). shader_blend_constant: the blend constant's expression (a float4)
    std::array<ShaderBlend, 8> shader_blend{};
    /// (swvm) Polygon offset into a Z16 or 24-bit depth target, which the fragment program adds (as the console
    /// does: Metal's bias differs there) to the depth it writes, if it writes none of its own (shader_depth_bias)
    bool depth_bias{};
    u32 shader_blend_targets{};
    std::string shader_blend_constant{"float4(msl_state.blend_color[0], msl_state.blend_color[1], "
                                      "msl_state.blend_color[2], msl_state.blend_color[3])"};

    /// (swvm) Some draws do not run the fragment program (fragment_runs), which shows: compiled with SWVM_NOT_RUN
    /// (the renderer's, for those) it does only what is not the program's own (stipple, window clip, sample masks...)
    bool fragment_skippable{};
    /// (swvm) The fragment program's header has neither DoesGlobalStore nor KillsPixels, nor a depth or a sample mask
    /// put out: tested before it runs, so that fragments failing the depth test store nothing (measured, e_first)
    bool tested_before{};
    /// (swvm) The sample mask the fragment program puts out does not count (sample_mask_ignored)
    bool sample_mask_ignored{};

    /// What each fragment color output's render target holds (Float, SignedInt or UnsignedInt): the
    /// shader's raw 32-bit values are written as integers to integer targets
    std::array<AttributeType, 8> color_output_types{};
};

} // namespace Shader
