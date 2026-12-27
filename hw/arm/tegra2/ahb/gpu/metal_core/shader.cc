/*
 * Tegra X1 GM20B GPU core: Maxwell shader translation to Metal's shading language.
 *
 * Environment and pipeline setup follow yuzu's
 * video_core/shader_environment.cpp and renderer_opengl/gl_shader_cache.cpp
 * (Copyright 2021 yuzu Emulator Project, GPL-2.0-or-later).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "shader.h"
#include "stall_log.h"

#include <algorithm>
#include <bit>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <sys/stat.h>
#include <unistd.h>

#include "common/logging/log.h"
#include "core.h"
#include "memory.h"
#include "surface.h"
#include "unorm_tables.h"
#include "tessellate.h"
#include "shader_recompiler/backend/msl/emit_msl.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/runtime_info.h"

namespace tegra_gpu {

namespace {

/* Word offsets of 3D engine registers. */
enum : uint32_t {
    kVertexAttribFormat0 = 0x458, /* 32 attributes */
    kSamplerBinding = 0x48d,
    kPostVtgSkipMask = 0x490, /* 8 words */
    kTexHeaderAddress = 0x55d,
    kTexSamplerAddress = 0x557, /* */
    kTexSamplerLimit = 0x559,
    kTexHeaderLimit = 0x55f,
    kProgramRegion = 0x582,
    kViewportTransform0 = 0x280,
    kViewportExtents0 = 0x300,
    kDepthMode = 0x35f,
    kViewportScaleOffsetEnabled = 0x64b,
    kAlphaTestEnable = 0x4bb,
    kColorMaskCommon = 0x3e4,
    kColorMask0 = 0x680,
    kBlendPerTargetEnabled = 0x4b9,
    kEarlyZForce = 0x84,
    kAlphaToCoverageDither = 0x12e0 / 4, /* SET_ALPHA_TO_COVERAGE_DITHER_CONTROL */
    kAntiAliasAlphaControl = 0x153c / 4, /* SET_ANTI_ALIAS_ALPHA_CONTROL: bit 0 alpha to coverage, 4 alpha to one */
    kAntiAlias = 0x15d0 / 4,             /* SET_ANTI_ALIAS: bits 3:0 the targets' samples */
    kSampleMask = 0x0fa4 / 4,            /* SET_SAMPLE_MASK: bit 0 raster out, 4 color target */
    kSampleMaskX0Y0 = 0x0fbc / 4,        /* SET_SAMPLE_MASK_X0_Y0, then X1_Y0, X0_Y1, X1_Y1 */
    kBlend = 0x4cf,
    kBlendEnable0 = 0x4d8,
    kBlendPerTarget0 = 0x780,
    kBlendColor = 0x4c7,
    kZetaFormat = 0x3fa,
    kPolyOffsetPointEnable = 0x370, /* then line, fill */
    kBlendPerFormat = 0x1140 / 4, /* SET_BLEND_PER_FORMAT_ENABLE: bit 4 SNORM8_UNORM16_SNORM16 */
    kAlphaTestRef = 0x4c4,
    kAlphaTestFunc = 0x4c5,
    kRenderTarget0 = 0x200, /* 8 targets, 0x10 words each */
    kRtFormat = 4,
    kRtControl = 0x487,
    kPipeline0 = 0x800, /* 6 programs, 0x10 words each */
    kBindlessTextureSlot = 0x982,
    kStreamOutputEnable = 0x744 / 4, /* SET_STREAM_OUTPUT */
    /* SET_TESSELLATION_PARAMETERS: bits 1:0 the domain (isolines, triangles, quads), 5:4 spacing, 9:8 output */
    kTessellationParameters = 0x0320 / 4,
    kCullEnable = 0x1918 / 4,
    kCullFace = 0x1920 / 4,
    kPolygonModeFront = 0x0dac / 4, /* then back: 0x1b00 points, 0x1b01 lines, 0x1b02 fill */
    kFillRectangle = 0x113c / 4,    /* bit 1: triangles rasterized as their bounding rectangles (deko3d's) */
    kConservativeRaster = 0x1148 / 4, /* SET_CONSERVATIVE_RASTER: bit 0 */
    kRasterSamplesEnable = 0x0fb4 / 4, /* SET_MULTISAMPLE_RASTER_ENABLE, then _SAMPLES (an MSAA mode) */
    kCoverageModulation = 0x0fd4 / 4,  /* SET_MULTISAMPLE_COVERAGE_MODULATION_MODE (1 RGB, 2 alpha, 3 RGBA), then
                                          the table's enable and (0x1030) its 16 bytes */
    kCoverageModulationTable = 0x1030 / 4,
    kPolySmooth = 0x0db4 / 4,      /* SET_POLY_SMOOTH */
    kLineSmooth = 0x1570 / 4,      /* SET_ANTI_ALIASED_LINE */
    kPointSmooth = 0x1658 / 4,     /* SET_ANTI_ALIASED_POINT */
    kSampleLocations = 0x11e0 / 4, /* SET_MULTISAMPLE_SAMPLE_LOCATIONS (16 bytes: x 3:0, y 7:4 in sixteenths) */
    kPolygonStippleEnable = 0x168c / 4,
    kViewportPixelCenter = 0x1924 / 4, /* bit 0: pixel centres at integers, else at half integers */
    kDepthBoundsEnable = 0x19bc / 4,   /* SET_DEPTH_BOUNDS_TEST */
    kWindowClipEnable = 0x194c / 4,    /* SET_WINDOW_CLIP_ENABLE */
    kViewportSwizzle0 = 0x0a18 / 4,    /* viewport 0's SET_VIEWPORT_COORDINATE_SWIZZLE */
    kPointCenterMode = 0x165c / 4,     /* SET_POINT_CENTER_MODE: 0 OGL, 1 D3D */
    kAttributeDefault = 0x1610 / 4,    /* SET_ATTRIBUTE_DEFAULT (setup's 0x0e) */
    kShadeMode = 0x12d4 / 4,           /* SET_SHADE_MODE: FLAT 1, OGL_FLAT 0x1d00 flat */
    kProvokingVertex = 0x1684 / 4,     /* SET_PROVOKING_VERTEX: bit 0 last */
    kWindowOffsetX = 0x0df8 / 4,       /* SET_WINDOW_OFFSET_X, _Y */
    kWindowOrigin = 0x13ac / 4,        /* SET_WINDOW_ORIGIN: bit 0 lower left */
    kZetaEnable = 0x1538 / 4,
    kAntiAliasEnable = 0x1534 / 4,
    kHybridAntiAlias = 0x0754 / 4,       /* SET_HYBRID_ANTI_ALIAS_CONTROL: passes 3:0, 4: a centroid a pass */
    kAliasedLineWidthEnable = 0x020c / 4, /* bit 0: lines SET_ALIASED_LINE_WIDTH wide, else SET_SMOOTH_LINE_WIDTH */
    kLineWidthSmooth = 0x13b0 / 4,
    kLineWidthAliased = 0x13b4 / 4,
    kLineStippleEnable = 0x166c / 4,
    kPointSpriteEnable = 0x1520 / 4,
    kPointSpriteSelect = 0x1604 / 4, /* bit 2: origin at the top; bits 12:3: texture coordinates 0..9 generated */
    kPolygonStipplePattern = 0x1700 / 4, /* 32 words, a row each */
    kLogicOpEnable = 0x19c4 / 4, /* SET_LOGIC_OP, then SET_LOGIC_OP_FUNC (GL's ops) */
    kLogicOpFunc = 0x19c8 / 4,
    /*
     * Advanced blending (Ryujinx's names): the microcode's enable (bit 0 RGB, 1 alpha) and size, its
     * constants (8 of 4 words: R, G, B halves), and its RAM (threed.cc's kBlendUcodeRam).
     */
    kBlendUcodeEnable = 0xdd0 / 4,
    kBlendUcodeSize = 0xdd4 / 4,
    kBlendUcodeConstants = 0x1480 / 4,
    kBlendUcodeRam = 0x100,
};

/* Maxwell program slots; VertexA and VertexB share the host vertex stage. */
constexpr uint32_t kNumPrograms = 6;
static_assert(kNumPrograms == ShaderCache::kStages);
constexpr uint32_t kProgramVertexA = 0;
constexpr uint32_t kProgramVertexB = 1;
constexpr uint32_t kProgramTessControl = 2;
constexpr uint32_t kProgramTessEval = 3;
constexpr uint32_t kProgramGeometry = 4;
constexpr uint32_t kProgramFragment = 5;

constexpr size_t kSphWords = sizeof(Shader::ProgramHeader) / sizeof(uint64_t);

uint64_t reg64(const EngineRegs &regs, uint32_t hi)
{
    return (uint64_t(regs[hi]) << 32) | regs[hi + 1];
}

bool program_enabled(const EngineRegs &regs, uint32_t index)
{
    return index == kProgramVertexB || (regs[kPipeline0 + 0x10 * index] & 1);
}

constexpr size_t kMaxProgramWords = 0x100000 / sizeof(uint64_t);

ProgramPlaces program_places(const EngineRegs &regs)
{
    ProgramPlaces p{ reg64(regs, kProgramRegion) };
    for (uint32_t i = 0; i < kNumPrograms; i++) {
        p.offsets[i] = program_enabled(regs, i) ? regs[kPipeline0 + 0x10 * i + 1] : 0;
    }
    return p;
}

/* What finding a program's end takes of it: its instructions, @code its words as far as they are known. */
class EndEnvironment final : public Shader::Environment {
public:
    EndEnvironment(GpuMemory &memory, uint64_t region, uint32_t start, const std::vector<uint64_t> &code)
        : memory_(memory), region_(region), code_(code)
    {
        start_address = start;
    }

    u64 ReadInstruction(u32 address) override
    {
        if (++reads_ > kMaxProgramWords) {
            throw std::runtime_error("the program does not end");
        }
        const uint64_t index = (uint64_t(address) - start_address) / sizeof(uint64_t);
        if (address >= start_address && index < code_.size()) {
            words_ = std::max(words_, size_t(index) + 1);
            return instruction(code_[index]);
        }
        before_ = before_ || address < start_address;
        uint64_t inst = 0; /* (code before the program, a function's mostly) */
        if (address >= start_address || !memory_.read(region_ + address, &inst, sizeof(inst))) {
            throw std::runtime_error("the program goes on where nothing is mapped");
        }
        return instruction(inst);
    }

    u32 ReadCbufValue(u32, u32) override { throw std::runtime_error("the program branches by a table"); }
    Shader::TextureType ReadTextureType(u32) override { return {}; }
    bool IsTexturePixelFormatInteger(u32) override { return false; }
    u32 ReadViewportTransformState() override { return 1; }
    u32 TextureBoundBuffer() const override { return 0; }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override { return std::nullopt; }
    void Dump(u64, u64) override {}

    size_t words() const { return words_; }
    bool before() const { return before_; }

private:
    /* Memory without a program (zeros) is no way to the end of one after it. Decode has AL2P for what is unknown. */
    static uint64_t instruction(uint64_t inst)
    {
        if (Shader::Maxwell::Decode(inst) == Shader::Maxwell::Opcode::AL2P && (inst >> 51) != 0xefa0 >> 3) {
            throw std::runtime_error("the program has no instruction there");
        }
        return inst;
    }

    GpuMemory &memory_;
    const uint64_t region_;
    const std::vector<uint64_t> &code_;
    size_t words_ = 0; /* up to the last one read */
    size_t reads_ = 0;
    bool before_ = false; /* whether any before the program was read */
};

/*
 * The words of the program at @offset of program region @region, from its header (if @header) up to and including its
 * end marker, a branch to itself. Mesa's programs have none: where no marker follows (another program's is taken for
 * its own, and what is between them with it), up to the last instruction that can run. Code before its start that it
 * runs is not among them (Dependencies::code). None if it cannot be read: @scanned then is how many bytes from its
 * start on that depends on, 0 if on others too.
 */
std::vector<uint64_t> read_program(GpuMemory &memory, uint64_t region, uint32_t offset, bool header, size_t &scanned)
{
    constexpr uint64_t kPageSize = 0x1000;
    constexpr uint64_t kSelfBranchA = 0xE2400FFFFF87000FULL;
    constexpr uint64_t kSelfBranchB = 0xE2400FFFFF07000FULL;

    /*
     * Up to a page boundary at a time: a program may end right before the
     * end of its mapping, and the next page need not be mapped.
     */
    std::vector<uint64_t> code;
    while (code.size() < kMaxProgramWords) {
        const size_t old = code.size();
        const uint64_t at = region + offset + old * sizeof(uint64_t);
        const uint64_t bytes = kPageSize - (at & (kPageSize - 1));
        code.resize(old + bytes / sizeof(uint64_t));
        if (!memory.read(at, &code[old], bytes)) {
            code.resize(old);
            break;
        }
        for (size_t i = std::max(old, header ? kSphWords : 0); i < code.size(); i++) {
            if (code[i] == kSelfBranchA || code[i] == kSelfBranchB) {
                code.resize(i + 1);
                return code;
            }
        }
    }
    EndEnvironment env(memory, region, offset, code);
    bool ends = true;
    try {
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> blocks;
        Shader::Maxwell::Flow::CFG cfg(env, blocks, offset + uint32_t(header ? sizeof(Shader::ProgramHeader) : 0));
    } catch (const std::exception &) {
        ends = false;
    }
    scanned = env.before() ? 0 : code.size() * sizeof(uint64_t);
    code.resize(ends && env.words() > (header ? kSphWords : 0) ? env.words() : 0);
    return code;
}

/* The texture header pool of 3D engine registers @regs. */
TexturePool texture_pool(const EngineRegs &regs)
{
    return { reg64(regs, kTexHeaderAddress), regs[kTexHeaderLimit], bool(regs[kSamplerBinding] & 1),
             reg64(regs, kTexSamplerAddress), regs[kTexSamplerLimit] };
}

/* Reads the texture header (TIC entry) that @handle selects. */
bool read_tic(GpuMemory &memory, const TexturePool &pool, uint32_t handle, uint32_t tic[8],
              ShaderCache::Reads *reads = nullptr, GpuMemory::Windows *windows = nullptr)
{
    const uint32_t index = pool.via_header_index ? handle : handle & 0xfffff;
    if (index > pool.limit) {
        return false;
    }
    if (reads) {
        reads->emplace_back(pool.address + index * 32ull, 32);
    }
    return windows ? memory.read_windowed(*windows, pool.address + index * 32ull, tic, 32)
                   : memory.read(pool.address + index * 32ull, tic, 32);
}

Shader::TextureType texture_type(const uint32_t tic[8])
{
    using Shader::TextureType;
    const bool normalized = tic[5] >> 31;
    switch ((tic[4] >> 23) & 0xf) {
    case 0: return TextureType::Color1D;
    case 1: /* 2D */
    case 7: /* 2D, no mipmaps */
        return normalized ? TextureType::Color2D : TextureType::Color2DRect;
    case 2: return TextureType::Color3D;
    case 3: return TextureType::ColorCube;
    case 4: return TextureType::ColorArray1D;
    case 5: return TextureType::ColorArray2D;
    case 6: return TextureType::Buffer;
    case 8: return TextureType::ColorArrayCube;
    default: return TextureType::Color2D;
    }
}

uint64_t cbuf_key(uint32_t stage, uint32_t index, uint32_t offset)
{
    return (uint64_t(stage) << 40) | (uint64_t(index) << 32) | offset;
}

/* TextureDep.lhs of a handle that is a constant (TextureDep.rhs), not read from a constant buffer. */
constexpr uint64_t kConstantHandle = ~0ull;

/* Reads the sampler (TSC entry) that @handle selects. */
bool read_tsc(GpuMemory &memory, const TexturePool &pool, uint32_t handle, uint32_t tsc[8],
              ShaderCache::Reads *reads = nullptr, GpuMemory::Windows *windows = nullptr)
{
    const uint32_t index = pool.via_header_index ? handle : handle >> 20;
    if (!pool.sampler_address || index > pool.sampler_limit) {
        return false;
    }
    if (reads) {
        reads->emplace_back(pool.sampler_address + index * 32ull, 32);
    }
    return windows ? memory.read_windowed(*windows, pool.sampler_address + index * 32ull, tsc, 32)
                   : memory.read(pool.sampler_address + index * 32ull, tsc, 32);
}

bool is_sampler_property(TextureProperty what)
{
    return what >= kSamplerBorder && what != kTextureDepthBits && what != kTextureSrgb && what != kTextureOneLevel &&
           what != kTextureWord0 && what != kTextureSrgbBit && what != kTextureNoAlpha && what != kTextureSamples;
}

/* The components the swizzle of @tic makes float 1 (ONE_FLOAT), as kTextureSrgb has them (0xf000). */
static uint32_t float_ones(const Tic &tic)
{
    uint32_t ones = 0;
    for (uint32_t c = 0; c < 4; c++) {
        ones |= tic.swizzle(c) == 7 ? 0x1000u << c : 0u;
    }
    return ones;
}

/* (@tsc: the sampler's, for its properties.) */
uint32_t texture_property(const uint32_t tic[8], const uint32_t tsc[8], TextureProperty what)
{
    const uint32_t r_type = (tic[0] >> 7) & 7;
    switch (what) {
    case kSamplerBorder: {
        /* (Here only: this function runs for each property of a draw's textures.) */
        float border[4];
        return custom_border(tsc, border);
    }
    case kSamplerBorderR:
    case kSamplerBorderG:
    case kSamplerBorderB:
    case kSamplerBorderA:
        return clamps_to_border(tsc) ? tsc[4 + what - kSamplerBorderR] : 0;
    case kSamplerDepthBorder:
        return clamps_to_border(tsc) && ((tsc[0] >> 9) & 1) ? 1 + ((tsc[0] >> 10) & 7) : 0;
    case kSamplerBorderMode:
        return clamps_to_border(tsc);
    case kTextureType:
        return uint32_t(texture_type(tic));
    case kTextureInteger:
        return r_type == 3 || r_type == 4; /* SINT, UINT */
    case kTextureSigned:
        return r_type == 3;
    case kTextureNoAlpha:
        switch (tic[0] & 0x7f) {
        case 0x02: case 0x04: case 0x0c: case 0x0f: /* RGB32, RG32, RG16, R32 */
        case 0x18: case 0x1b: case 0x1d: case 0x21: /* RG8, R16, R8, R11G11B10 */
            return 1;
        default:
            return 0;
        }
    case kTextureSamples: {
        /* (MULTI_SAMPLE_COUNT, as SET_ANTI_ALIAS's) */
        static constexpr uint8_t kSamples[16] = { 1, 2, 4, 8, 8, 2, 16, 1, 4, 4, 8, 8, 1, 1, 1, 1 };
        return kSamples[(tic[7] >> 8) & 0xf];
    }
    case kTextureDepthBits: {
        const uint32_t texel_border = ((tic[4] >> 29) & 7) != 7 ? 0x100 : 0;
        switch (tic[0] & 0x7f) {
        case 0x0e: case 0x29: case 0x2a: case 0x2b: return 24 | texel_border; /* G24R8, Z24S8, X8Z24, S8Z24 */
        case 0x3a: return 16 | texel_border;                                  /* Z16 */
        default: return texel_border;
        }
    }
    case kSamplerCompareFunc:
        return (tsc[0] >> 10) & 7;
    case kTextureSrgb: {
        const Tic t{ { tic[0], tic[1], tic[2], tic[3], tic[4], tic[5], tic[6], tic[7] } };
        const uint32_t texel_border = t.border_size() != 7 ? 0x40 : 0;
        const auto format = texture_format(t);
        if (!format) {
            return texel_border | Shader::Environment::NO_TEXTURE;
        }
        if (samples_stencil(t, format->host)) {
            return texel_border | Shader::Environment::STENCIL_TEXTURE | float_ones(t);
        }
        if ((texture_property(tic, tsc, kTextureDepthBits) & 0xff) == 24) {
            /* (reads quantized: with gpu_exact; equal and not-equal compares are, always: DepthCompare::texels) */
            return (gpu_exact() ? 0x10 : 0) | texel_border;
        }
        if (host_integer(format->host)) {
            uint32_t mask = texel_border | 0x80 | (r_type == 3 ? 0x100 : 0);
            switch (t.format()) {
            case 0x01: case 0x02: case 0x04: case 0x0f: mask |= 0x400; break; /* RGBA32, RGB32, RG32, R32 */
            default: break;
            }
            return mask | float_ones(t);
        }
        if (!t.srgb() || !is_srgb_format(format->host) || !gpu_exact()) {
            return texel_border; /* (Metal's sRGB curve, but with gpu_exact: within 0.96/255 of the console's table) */
        }
        uint32_t mask = texel_border;
        for (uint32_t c = 0; c < 4; c++) {
            mask |= t.swizzle(c) >= 2 && t.swizzle(c) <= 4 ? 1u << c : 0u;
        }
        return mask;
    }
    case kSamplerSrgb:
        return (tsc[0] >> 13) & 1;
    case kSamplerNearest:
        return (tsc[1] & 3) == 1 && ((tsc[1] >> 4) & 3) == 1 && ((tsc[1] >> 6) & 3) <= 1 && !((tsc[0] >> 20) & 7);
    case kSamplerPcf: {
        if (!((tsc[0] >> 9) & 1) || (tsc[1] & 3) != 2 || ((tsc[1] >> 4) & 3) != 2 || ((tsc[0] >> 20) & 7)) {
            return 0;
        }
        /* Metal's filtered compare (edges 1-4 levels off), but with gpu_exact, or of D24 compared (not) equal. */
        const uint32_t func = (tsc[0] >> 10) & 7;
        if (!gpu_exact() && !((texture_property(tic, tsc, kTextureDepthBits) & 0xff) == 24 && (func == 2 || func == 5))) {
            return 0;
        }
        return ((tsc[1] >> 6) & 3) <= 1 ? 2 : 1;
    }
    case kSamplerLinear:
        if ((tsc[1] & 3) != 2 || ((tsc[1] >> 4) & 3) != 2 || ((tsc[0] >> 20) & 7)) {
            return 0;
        }
        return ((tsc[1] >> 6) & 3) <= 1 ? 2 : 1;
    case kSamplerFilters: {
        if ((tsc[0] >> 20) & 7) {
            return 0;
        }
        const uint32_t mip = (tsc[1] >> 6) & 3, across = (tsc[1] >> 8) & 3;
        return ((tsc[1] & 3) == 2 ? 1 : 0) | (((tsc[1] >> 4) & 3) == 2 ? 2 : 0) | (mip == 2 ? 4 : mip == 3 ? 8 : 0) |
               (across >= 2 ? 0 : !across && !(tsc[0] & 7) ? 16 : 32);
    }
    case kSamplerLevels:
        return tsc[2] & 0xffffff;
    case kTextureOneLevel: {
        const Tic t{ { tic[0], tic[1], tic[2], tic[3], tic[4], tic[5], tic[6], tic[7] } };
        return t.levels() == 1 || t.max_level() <= t.base_level();
    }
    case kTextureWord0:
        return tic[0];
    case kTextureSrgbBit:
        return (tic[4] >> 22) & 1;
    case kSamplerSrgbBorder:
        return tsc[2] >> 24 | ((tsc[3] >> 12) & 0xffff) << 8;
    }
    return 0;
}

/* The bits texture_property reads of a header (not its address, say) and, after them, of a sampler. */
constexpr std::array<uint32_t, 16> kPropertyWords = {
    ~0u, 0, 7u << 21, 0xfu << 28, 0x3ffu << 22, 1u << 31, 0, 0xfff, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u,
};

bool read_cbuf(GpuMemory &memory, const ConstBufferBindings &cbufs, uint32_t stage,
               uint32_t index, uint32_t offset, uint32_t &value, ShaderCache::Reads *reads = nullptr,
               GpuMemory::Windows *windows = nullptr)
{
    value = 0;
    if (index >= kNumConstBuffers) {
        return false;
    }
    const ConstBufferBinding &b = cbufs[stage][index];
    if (reads && offset < b.size) {
        reads->emplace_back(b.address + offset, 4);
    }
    return offset >= b.size || (windows ? memory.read_windowed(*windows, b.address + offset, &value, 4)
                                        : memory.read32(b.address + offset, value));
}

} // namespace

/*
 * What a translation read besides its code, in the order it read it: recorded when it reads memory, and
 * given back when the translation is made again from the disk cache. Translation is deterministic, so it then reads
 * the same in the same order; any other read means it changed since (a newer translator), and the translation made
 * again is not used.
 */
struct ShaderCache::Tape {
    enum Kind : uint32_t { kInstruction = 1, kCbuf, kTexture };
    struct Read {
        uint32_t kind;
        uint64_t arg, value;
    };
    std::vector<Read> reads;
    size_t next = 0;
    bool replay = false;

    template <typename F> uint64_t read(Kind kind, uint64_t arg, F &&live)
    {
        if (replay) {
            if (next == reads.size() || reads[next].kind != kind || reads[next].arg != arg) {
                throw std::runtime_error("not read as recorded");
            }
            return reads[next++].value;
        }
        const uint64_t value = live();
        reads.push_back({ kind, arg, value });
        return value;
    }
};

namespace {

class Environment final : public Shader::Environment {
public:
    /* Program @program of those @regs (3D engine registers) enable. @memory: nullptr when @tape gives what is read. */
    Environment(GpuMemory *memory, const EngineRegs &regs, const ConstBufferBindings &cbufs,
                uint32_t program, const std::vector<uint64_t> &code, uint32_t start,
                std::vector<TextureDep> &textures,
                std::vector<std::pair<uint64_t, uint32_t>> &cbuf_values, OtherCode &other_code, ShaderCache::Tape &tape)
        : Environment(memory, cbufs, code, reg64(regs, kProgramRegion), texture_pool(regs), textures, cbuf_values,
                      other_code, tape)
    {
        regs_ = &regs;
        static constexpr Shader::Stage kStages[kNumPrograms] = {
            Shader::Stage::VertexA,           Shader::Stage::VertexB,
            Shader::Stage::TessellationControl, Shader::Stage::TessellationEval,
            Shader::Stage::Geometry,          Shader::Stage::Fragment,
        };
        std::memcpy(&sph, code.data(), sizeof(sph));
        stage = kStages[program];
        cbuf_stage_ = program == kProgramVertexA ? 0 : program - 1;
        start_address = start;
        for (uint32_t i = 0; i < gp_passthrough_mask.size(); i++) {
            gp_passthrough_mask[i] = regs[kPostVtgSkipMask + i];
        }
        local_memory_size_ = uint32_t(sph.LocalMemorySize()) +
                             sph.common3.shader_local_memory_crs_size;
        texture_bound_ = regs[kBindlessTextureSlot];
        is_proprietary_driver = texture_bound_ == 2;
    }

    /*
     * A compute program, as yuzu's ComputeEnvironment: no header, its sizes from the QMD (@state), its
     * constant buffers @cbufs' first stage's.
     */
    Environment(GpuMemory *memory, const ComputeProgramState &state, const ConstBufferBindings &cbufs,
                const std::vector<uint64_t> &code, std::vector<TextureDep> &textures,
                std::vector<std::pair<uint64_t, uint32_t>> &cbuf_values, OtherCode &other_code, ShaderCache::Tape &tape)
        : Environment(memory, cbufs, code, state.program_region, state.textures, textures, cbuf_values, other_code,
                      tape)
    {
        stage = Shader::Stage::Compute;
        start_address = state.program_offset;
        local_memory_size_ = state.local_memory_size;
        shared_memory_size_ = state.shared_memory_size;
        workgroup_size_ = state.workgroup_size;
        texture_bound_ = state.bindless_slot;
        is_proprietary_driver = texture_bound_ == 2;
    }

    u64 ReadInstruction(u32 address) override
    {
        const uint64_t index = (uint64_t(address) - start_address) / sizeof(uint64_t);
        if (address >= start_address && index < code_.size()) {
            return code_[index];
        }
        const uint64_t inst = tape_.read(ShaderCache::Tape::kInstruction, address, [&] {
            uint64_t inst = 0;
            memory_->read(program_base_ + address, &inst, sizeof(inst));
            return inst;
        });
        other_code_.emplace(address, inst);
        return inst;
    }

    u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override
    {
        const uint32_t value = cbuf(cbuf_index, cbuf_offset);
        cbuf_values_.emplace_back(cbuf_key(cbuf_stage_, cbuf_index, cbuf_offset), value);
        return value;
    }

    /* Not a dependency itself: what the translation learns of the texture is (texture()). */
    u32 ReadTextureHandle(u32 index, u32 offset, u32 part, u32 secondary_index, u32 secondary_offset,
                          u32 secondary_part) override
    {
        const uint32_t lhs = cbuf(index, offset), rhs = cbuf(secondary_index, secondary_offset);
        handle_ = { cbuf_key(cbuf_stage_, index, offset), cbuf_key(cbuf_stage_, secondary_index, secondary_offset),
                    part, secondary_part, kTextureType, 0 };
        handle_value_ = Shader::TakePart(lhs, part) | Shader::TakePart(rhs, secondary_part);
        return handle_value_;
    }

    Shader::TextureType ReadTextureType(u32 raw_handle) override
    {
        return Shader::TextureType(texture(raw_handle, kTextureType));
    }

    bool IsTexturePixelFormatInteger(u32 raw_handle) override
    {
        return texture(raw_handle, kTextureInteger);
    }

    /*
     * The components Metal decodes as sRGB, by its own curve (kTextureSrgb), when the sampler converts too (as the
     * texture cache's views: resources.cc gather_texture). Of D24 depth: 0x10, 0x30 if samples are texels too
     * (kSamplerNearest): its reads quantized as the console's. With 0x40 if its border is texels. Of integers,
     * kTextureSrgb's bits, with 0x200 if the sampler filters linearly (kSamplerLinear) a level at a time (no mipmap
     * filter, or the texture has one level): filtered as the console filters them. If that takes more than the texels
     * around a point of a plane (linear between levels, or in 3D and cube textures), instead 0x10000 and kSamplerFilters
     * from bit 17 on.
     */
    u32 ReadTextureSrgb(u32 raw_handle) override
    {
        const uint32_t read = texture(raw_handle, kTextureSrgb);
        if (read & STENCIL_TEXTURE) {
            return read;
        }
        if (read & 0x80) {
            const Shader::TextureType type = Shader::TextureType(texture(raw_handle, kTextureType));
            const bool volume = type == Shader::TextureType::Color3D || type == Shader::TextureType::ColorCube ||
                                type == Shader::TextureType::ColorArrayCube;
            const uint32_t linear = texture(raw_handle, kSamplerLinear);
            if (!volume && (linear == 2 || (linear == 1 && texture(raw_handle, kTextureOneLevel)))) {
                return read | 0x200;
            }
            const bool cube = volume && type != Shader::TextureType::Color3D;
            const uint32_t filters = texture(raw_handle, kSamplerFilters) & (cube ? 0x3f : 0xf);
            const bool between = (filters & 8) && !texture(raw_handle, kTextureOneLevel);
            return read | ((filters & 3) || between ? 0x10000 | filters << 17 : 0);
        }
        const uint32_t texel_border = read & (0x40 | STENCIL_TEXTURE | NO_TEXTURE), mask = read & ~texel_border;
        if (mask == 0x10) {
            return texel_border | (texture(raw_handle, kSamplerNearest) ? 0x30 : 0x10);
        }
        return texel_border | (mask && texture(raw_handle, kSamplerSrgb) ? mask : 0);
    }

    u32 ReadTextureHeaderBits(u32 raw_handle) override
    {
        return texture(raw_handle, kTextureSrgb);
    }

    u32 ReadSamplerLevels(u32 raw_handle) override
    {
        return texture(raw_handle, kSamplerLevels);
    }

    bool IsTextureWithoutAlpha(u32 raw_handle) override
    {
        return texture(raw_handle, kTextureNoAlpha);
    }

    u32 ReadTextureSamples(u32 raw_handle) override
    {
        return texture(raw_handle, kTextureSamples);
    }

    /* Of images: their texels' component type. */
    bool IsTexturePixelFormatSigned(u32 raw_handle) override
    {
        return texture(raw_handle, kTextureSigned);
    }

    /*
     * Of a texture whose sampler clamps to its border: its header and sampler as far as borders go (the header's
     * format, types, swizzle and sRGB bit; the sampler's colour, sRGB border and sRGB conversion), each a property
     * of the one it is of (so as dependencies too).
     */
    void border_state(u32 raw_handle, uint32_t tic[8], uint32_t tsc[8])
    {
        std::fill_n(tic, 8, 0u);
        std::fill_n(tsc, 8, 0u);
        tic[0] = texture(raw_handle, kTextureWord0);
        tic[4] = texture(raw_handle, kTextureSrgbBit) << 22;
        tsc[0] = 3 | texture(raw_handle, kSamplerSrgb) << 13; /* (clamping to the border: CLAMP_TO_BORDER) */
        const uint32_t srgb_border = texture(raw_handle, kSamplerSrgbBorder);
        tsc[2] = srgb_border << 24;
        tsc[3] = (srgb_border >> 8) << 12;
        for (uint32_t i = 0; i < 4; i++) {
            tsc[4 + i] = texture(raw_handle, TextureProperty(kSamplerBorderR + i));
        }
    }

    /* What the shader adds of its sampler's border, if it is to (shader_border). */
    std::optional<std::array<f32, 4>> ReadTextureBorder(u32 raw_handle) override
    {
        if (!texture(raw_handle, kSamplerBorderMode)) {
            return std::nullopt;
        }
        uint32_t tic[8], tsc[8];
        border_state(raw_handle, tic, tsc);
        std::array<f32, 4> add;
        if (!shader_border(Tic{ { tic[0], tic[1], tic[2], tic[3], tic[4], tic[5], tic[6], tic[7] } }, tsc,
                           add.data())) {
            return std::nullopt;
        }
        return add;
    }

    /* Its sampler's border, if it clamps to one: whether the shader is to add it, its colour, its comparison. */
    std::optional<Shader::SamplerBorder> ReadSamplerBorder(u32 raw_handle, bool depth) override
    {
        Shader::SamplerBorder border;
        if (depth) {
            const uint32_t func = texture(raw_handle, kSamplerDepthBorder);
            if (!func) {
                return std::nullopt;
            }
            const uint32_t bits = texture(raw_handle, kSamplerBorderR);
            std::memcpy(&border.color[0], &bits, sizeof(bits));
            /* Compared against its depth (red) alone, at the texture's precision; Metal's 0 and 1 are exact. */
            border.color[0] = console_depth_border(texture(raw_handle, kTextureWord0) & 0x7f, border.color[0]);
            border.custom = border.color[0] != 0.0f && border.color[0] != 1.0f;
            border.compare_func = func - 1;
            return border;
        }
        if (!texture(raw_handle, kSamplerBorderMode)) {
            return std::nullopt;
        }
        uint32_t tic[8], tsc[8];
        border_state(raw_handle, tic, tsc);
        border.custom = shader_border(Tic{ { tic[0], tic[1], tic[2], tic[3], tic[4], tic[5], tic[6], tic[7] } }, tsc,
                                      border.color.data());
        return border;
    }

    /*
     * Of a depth-comparing texture: its unorm depth's bits, its sampler's compare function, whether swvm_pcf; of D24
     * compared equal or not equal, whether its samples are texels (kSamplerNearest).
     */
    Shader::DepthCompare ReadDepthCompare(u32 raw_handle) override
    {
        const uint32_t pcf = texture(raw_handle, kSamplerPcf);
        const uint32_t depth = texture(raw_handle, kTextureDepthBits), func = texture(raw_handle, kSamplerCompareFunc);
        const uint32_t bits = depth & 0xff;
        const bool equality = bits == 24 && (func == 2 || func == 5);
        return { bits, func, pcf == 2 || (pcf == 1 && texture(raw_handle, kTextureOneLevel)),
                 equality && texture(raw_handle, kSamplerNearest), (depth & 0x100) != 0 };
    }

    u32 ReadViewportTransformState() override { return regs_ ? (*regs_)[kViewportScaleOffsetEnabled] : 0; }
    u32 TextureBoundBuffer() const override { return texture_bound_; }
    u32 LocalMemorySize() const override { return local_memory_size_; }
    u32 SharedMemorySize() const override { return shared_memory_size_; }
    std::array<u32, 3> WorkgroupSize() const override { return workgroup_size_; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override
    {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

private:
    Environment(GpuMemory *memory, const ConstBufferBindings &cbufs, const std::vector<uint64_t> &code,
                uint64_t program_base, const TexturePool &pool, std::vector<TextureDep> &textures,
                std::vector<std::pair<uint64_t, uint32_t>> &cbuf_values, OtherCode &other_code, ShaderCache::Tape &tape)
        : memory_(memory), cbufs_(cbufs), code_(code), program_base_(program_base), pool_(pool),
          textures_(textures), cbuf_values_(cbuf_values), other_code_(other_code), tape_(tape)
    {
    }

    /* @what of the texture @raw_handle (from ReadTextureHandle) names, noted as a dependency. */
    uint32_t texture(uint32_t raw_handle, TextureProperty what)
    {
        TextureDep dep = handle_;
        dep.what = what;
        dep.value = uint32_t(tape_.read(ShaderCache::Tape::kTexture, raw_handle | uint64_t(what) << 32, [&] {
            uint32_t tic[8] = {}, tsc[8] = {};
            if (is_sampler_property(what)) {
                read_tsc(*memory_, pool_, raw_handle, tsc);
            } else {
                read_tic(*memory_, pool_, raw_handle, tic);
            }
            return texture_property(tic, tsc, what);
        }));
        if (raw_handle != handle_value_) {
            /* Not read through ReadTextureHandle: the handle itself, as a constant. */
            dep = { kConstantHandle, raw_handle, 0, 0, what, dep.value };
        }
        textures_.push_back(dep);
        return dep.value;
    }

    uint32_t cbuf(uint32_t index, uint32_t offset)
    {
        return uint32_t(tape_.read(ShaderCache::Tape::kCbuf, cbuf_key(cbuf_stage_, index, offset), [&] {
            uint32_t value;
            read_cbuf(*memory_, cbufs_, cbuf_stage_, index, offset, value);
            return value;
        }));
    }

    GpuMemory *memory_;
    const EngineRegs *regs_ = nullptr; /* a graphics program's */
    const ConstBufferBindings &cbufs_;
    const std::vector<uint64_t> &code_;
    uint64_t program_base_;
    TexturePool pool_;
    uint32_t cbuf_stage_ = 0;
    uint32_t local_memory_size_ = 0;
    uint32_t shared_memory_size_ = 0;
    std::array<u32, 3> workgroup_size_{ 1, 1, 1 };
    uint32_t texture_bound_ = 0;
    std::vector<TextureDep> &textures_;
    std::vector<std::pair<uint64_t, uint32_t>> &cbuf_values_;
    OtherCode &other_code_;
    TextureDep handle_{ kConstantHandle, 0, 0, 0, kTextureType, 0 }; /* where the last handle came from */
    uint32_t handle_value_ = 0;
    ShaderCache::Tape &tape_;
};

Shader::AttributeType attribute_type(uint32_t format)
{
    switch ((format >> 27) & 7) {
    case 3: return Shader::AttributeType::SignedInt;
    case 4: return Shader::AttributeType::UnsignedInt;
    case 5: return Shader::AttributeType::UnsignedScaled;
    case 6: return Shader::AttributeType::SignedScaled;
    default: return Shader::AttributeType::Float;
    }
}

/*
 * How the host fetches the attribute of @format (Metal has no format for these): 32-bit components of a
 * scaled type, or 10_10_10_2 of an integer or scaled type, as raw integers the vertex program converts.
 */
Shader::AttributeFetch attribute_fetch(uint32_t format)
{
    const uint32_t size = (format >> 21) & 0x3f, type = (format >> 27) & 7;
    if (size == 0x30 && type >= 3 && type <= 6) {
        return Shader::AttributeFetch::Packed1010102;
    }
    if ((type == 5 || type == 6) && (size == 0x01 || size == 0x02 || size == 0x04 || size == 0x12)) {
        return Shader::AttributeFetch::Scaled32;
    }
    return Shader::AttributeFetch::Direct;
}

/*
 * Whether attribute @format is fetched from its stream: not a constant one (bit 6), and of a size the host fetches
 * (the renderer's vertex_format).
 */
bool attribute_fetched(uint32_t format)
{
    switch ((format >> 21) & 0x3f) {
    case 0x01: case 0x02: case 0x04: case 0x12: case 0x03: case 0x05: case 0x0f: case 0x1b: case 0x0a: case 0x33:
    case 0x2f: case 0x13: case 0x18: case 0x1d: case 0x34: case 0x30: case 0x31:
        return !(format & (1u << 6));
    default:
        return false;
    }
}

/* Whether attribute @format is fetched and of 32-bit unorm or snorm components, which Metal has no formats of. */
bool attribute_norm32(uint32_t format)
{
    const uint32_t size = (format >> 21) & 0x3f, type = (format >> 27) & 7;
    return attribute_fetched(format) && (type == 1 || type == 2) &&
           (size == 0x01 || size == 0x02 || size == 0x04 || size == 0x12);
}

/*
 * The streams the attributes of @regs fetch from (attribute_fetched), each once, in the order the first fetches: of
 * those @loaded loads only (if given), short of attribute @skip.
 */
uint32_t fetched_streams(const EngineRegs &regs, std::array<uint8_t, 32> &order, const Shader::Info *loaded,
                         uint32_t skip = 32)
{
    uint32_t mask = 0, n = 0;
    for (uint32_t i = 0; i < 32; i++) {
        const uint32_t format = regs[kVertexAttribFormat0 + i];
        if (i != skip && attribute_fetched(format) && (!loaded || loaded->loads.Generic(i)) &&
            !(mask & (1u << (format & 0x1f)))) {
            mask |= 1u << (format & 0x1f);
            order[n++] = uint8_t(format & 0x1f);
        }
    }
    return n;
}

} // namespace

void stream_table(const Shader::Info &vs, const EngineRegs &regs, StreamTable &t)
{
    std::array<uint8_t, 32> slots, order;
    const uint32_t n = Shader::Backend::MSL::VertexStreamSlots(vs, slots);
    t = {};
    const uint32_t format31 = regs[kVertexAttribFormat0 + 31];
    const bool attribute31 = vs.loads.Generic(31) && attribute_fetched(format31);
    /* Streams of 32-bit unorm or snorm attributes (StreamFetch converts them). */
    uint32_t norm32 = 0;
    for (uint32_t i = 0; i < 32; i++) {
        const uint32_t format = regs[kVertexAttribFormat0 + i];
        if (vs.loads.Generic(i) && attribute_norm32(format)) {
            norm32 |= 1u << (format & 0x1f);
        }
    }
    if (!attribute31 && !norm32 && fetched_streams(regs, order, nullptr) <= n) {
        return;
    }
    t.loaded_only = true;
    const uint32_t loaded = fetched_streams(regs, order, &vs, 31);
    for (uint32_t k = n - 2; k < loaded; k++) {
        t.streams |= 1u << order[k];
    }
    if (attribute31) {
        t.streams |= 1u << (format31 & 0x1f);
    }
    t.streams |= norm32;
    for (uint32_t i = 0; i < 32 && t.streams; i++) {
        const uint32_t format = regs[kVertexAttribFormat0 + i];
        if (vs.loads.Generic(i) && attribute_fetched(format) && (t.streams & (1u << (format & 0x1f)))) {
            t.attributes |= 1u << i;
        }
    }
    t.slot = t.streams ? slots[n - 1] : 0;
}

namespace {

/*
 * The geometry program's input primitives: the draw's, or, after tessellation, what the tessellator makes
 * (points, isolines' lines, triangles).
 */
Shader::InputTopology input_topology(const EngineRegs &regs, Topology topology)
{
    if (program_enabled(regs, kProgramTessEval)) {
        const uint32_t vpp = tessellation_primitive_vertices(regs[kTessellationParameters]);
        return vpp == 1 ? Shader::InputTopology::Points
             : vpp == 2 ? Shader::InputTopology::Lines
                        : Shader::InputTopology::Triangles;
    }
    switch (topology) {
    case Topology::Points:
        return Shader::InputTopology::Points;
    case Topology::Lines:
    case Topology::LineLoop:
    case Topology::LineStrip:
        return Shader::InputTopology::Lines;
    case Topology::LinesAdjacency:
    case Topology::LineStripAdjacency:
        return Shader::InputTopology::LinesAdjacency;
    case Topology::TrianglesAdjacency:
    case Topology::TriangleStripAdjacency:
        return Shader::InputTopology::TrianglesAdjacency;
    default:
        return Shader::InputTopology::Triangles;
    }
}

/* The render target format of color output @index. */
uint32_t output_format(const EngineRegs &regs, uint32_t index)
{
    return regs[kRenderTarget0 + ((regs[kRtControl] >> (4 + 3 * index)) & 7) * 0x10 + kRtFormat];
}

/*
 * The format of color output @index's render target, 0 if there is none (its program then must not read what the target
 * holds: Metal refuses the pipeline).
 */
uint32_t bound_format(const EngineRegs &regs, uint32_t index)
{
    return index < std::min(regs[kRtControl] & 0xf, 8u) ? output_format(regs, index) : 0;
}

/*
 * bound_format of a target something is written of, 0 of one masked whole: a fragment program does not read what that
 * holds (framebuffer fetch: _dst<n>), to blend or for a logic op, so that it can be left out of the draw, as one bound
 * twice must be (MetalRenderer::writes_nothing_over_another).
 */
static uint32_t written_format(const EngineRegs &regs, uint32_t index)
{
    return regs[kColorMask0 + (regs[kColorMaskCommon] ? 0 : index)] & 0x1111 ? bound_format(regs, index) : 0;
}

/*
 * The alpha test the fragment shader runs, as Ryujinx's (in the shader: the hardware's, which the host APIs no
 * longer have): Always when disabled, or without target 0 (measured, no_output_probe a_first_unbound_never). The
 * functions are the depth test's, D3D (1-8) or OpenGL (0x200-0x207) style.
 */
Shader::CompareFunction alpha_test_func(const EngineRegs &regs)
{
    if (!(regs[kAlphaTestEnable] & 1) || !bound_format(regs, 0)) {
        return Shader::CompareFunction::Always;
    }
    const uint32_t f = regs[kAlphaTestFunc];
    if (f >= 1 && f <= 8) {
        return Shader::CompareFunction(f - 1);
    }
    if (f >= 0x200 && f <= 0x207) {
        return Shader::CompareFunction(f - 0x200);
    }
    return Shader::CompareFunction::Always;
}

/*
 * As Ryujinx's ShaderDefinitions.AlphaToCoverageDitherEnable: alpha to coverage on, and its dither. Not of a target 0 of
 * integers, as alpha to coverage itself (MetalRenderer::fill_targets).
 */
bool alpha_to_coverage_dither(const EngineRegs &regs)
{
    return alpha_to_coverage(regs) && regs[kAlphaToCoverageDither] != 0 && target_takes_floats(regs, 0);
}

} // namespace

uint32_t target_samples(const EngineRegs &regs)
{
    static constexpr uint8_t kSamples[16] = { 1, 2, 4, 8, 8, 2, 16, 1, 4, 4, 8, 8, 1, 1, 1, 1 };
    return kSamples[regs[kAntiAlias] & 0xf];
}

/*
 * The sample masks (SET_SAMPLE_MASK_X*_Y*), if on (SET_SAMPLE_MASK) and any masks one of the targets' samples
 * (SET_ANTI_ALIAS): ANDed into each fragment's coverage.
 */
std::optional<std::array<uint32_t, 4>> sample_masks(const EngineRegs &regs)
{
    if (!(regs[kSampleMask] & 0x11)) {
        return std::nullopt;
    }
    const uint32_t all = (1u << target_samples(regs)) - 1;
    std::array<uint32_t, 4> m;
    bool masked = false;
    for (uint32_t i = 0; i < 4; i++) {
        m[i] = regs[kSampleMaskX0Y0 + i] & all;
        masked |= m[i] != all;
    }
    if (!masked) {
        return std::nullopt;
    }
    return m;
}

bool sample_mask_ignored(const std::vector<uint64_t> &code, const EngineRegs &regs)
{
    Shader::ProgramHeader sph;
    if ((regs[kAntiAliasEnable] & 1) || code.size() * sizeof(code[0]) < sizeof(sph)) {
        return false;
    }
    std::memcpy(&sph, code.data(), sizeof(sph));
    return sph.ps.omap.sample_mask;
}

namespace {

/* The logic op (GL's, less 0x1500), if enabled. */
std::optional<uint32_t> logic_op(const EngineRegs &regs)
{
    return regs[kLogicOpEnable] & 1 ? std::optional(regs[kLogicOpFunc] & 0xf) : std::nullopt;
}

/* A half float's value. */
float half_to_float(uint16_t h)
{
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    const float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 0x400),
                                                                                                     int(e) - 25);
    return h & 0x8000 ? -v : v;
}

/* Whether render target format @f holds floats (else normalized values or integers). */
bool is_float_format(uint32_t f)
{
    switch (f) {
    case 0xc0: case 0xc3: case 0xca: case 0xce: case 0xcb: case 0xde: case 0xe0: case 0xe5: case 0xf2: return true;
    default: return false;
    }
}

} // namespace

bool alpha_to_coverage(const EngineRegs &regs)
{
    return (regs[kAntiAliasAlphaControl] & 1) && bound_format(regs, 0);
}

bool fragment_runs(const GraphicsPipeline &p, const EngineRegs &regs)
{
    if (p.fragment_always_runs) {
        return true;
    }
    for (uint32_t i = 0; i < 8; i++) {
        const uint32_t mask = regs[kColorMask0 + (regs[kColorMaskCommon] ? 0 : i)] & 0x1111;
        if (((p.header_outputs >> i) & 1) && mask && bound_format(regs, i)) {
            return true;
        }
    }
    return (p.header_outputs & 1) && (alpha_test_func(regs) != Shader::CompareFunction::Always ||
                                      alpha_to_coverage(regs));
}

/* What fragment_runs asks of the fragment program @info with the header @sph: in @p. */
static void fragment_facts(const Shader::ProgramHeader &sph, const Shader::Info &info, bool dual_source,
                           GraphicsPipeline &p)
{
    p.colour_outputs = p.header_outputs = 0;
    for (uint32_t i = 0; i < 8; i++) {
        p.colour_outputs |= uint32_t(info.stores_frag_color[i]) << i;
        p.header_outputs |= uint32_t(((sph.ps.omap.target >> (4 * i)) & 0xf) != 0) << i;
    }
    if (dual_source && (p.colour_outputs & 1)) { /* (the next output is a source too, target 0 the only target) */
        p.colour_outputs = 1;
    }
    p.fragment_always_runs = sph.common0.does_global_store || sph.common0.kills_pixels || sph.ps.omap.depth ||
                             sph.ps.omap.sample_mask;
    const auto written = [](const auto &descriptors) {
        return std::any_of(descriptors.begin(), descriptors.end(), [](const auto &d) { return d.is_written; });
    };
    p.fragment_stores = info.stores_global_memory || written(info.storage_buffers_descriptors) ||
                        written(info.image_descriptors) || written(info.image_buffer_descriptors);
    p.fragment_skippable = !p.fragment_always_runs && (info.uses_demote_to_helper_invocation || p.fragment_stores);
}

bool dual_source_blend(const EngineRegs &regs)
{
    const uint32_t format = written_format(regs, 0);
    if (!format || !regs[kBlendEnable0] || !target_takes_floats(regs, 0) ||
        (blend_per_format(format) && !((regs[kBlendPerFormat] >> 4) & 1)) ||
        ((regs[kLogicOpEnable] & 1) && logic_op_bits(format))) {
        return false; /* target 0 is not there, not written or not blended */
    }
    const uint32_t ucode = blend_ucode_targets(regs) & 1 ? blend_ucode_enable(regs) : 0;
    const bool own = regs[kBlendPerTargetEnabled];
    const uint32_t *b = &regs[own ? kBlendPerTarget0 : kBlend];
    const auto dual = [](uint32_t f) { return (f >= 0x10 && f <= 0x13) || (f >= 0xc900 && f <= 0xc903); };
    return (!(ucode & 1) && (dual(b[2]) || dual(b[3]))) || (!(ucode & 2) && (dual(b[5]) || dual(b[own ? 6 : 7])));
}

namespace {

/* What color output @index's render target holds: integer targets take the shader's raw values. */
Shader::AttributeType color_output_type(const EngineRegs &regs, uint32_t index)
{
    const uint32_t rt = (regs[kRtControl] >> (4 + 3 * index)) & 7;
    switch (regs[kRenderTarget0 + rt * 0x10 + kRtFormat]) {
    case 0xc1: case 0xc4: case 0xc8: case 0xcc: case 0xd8: case 0xdc: case 0xe3: case 0xec: case 0xf0:
    case 0xf5:
        return Shader::AttributeType::SignedInt;
    case 0xc2: case 0xc5: case 0xc9: case 0xcd: case 0xd2: case 0xd9: case 0xdd: case 0xe4: case 0xed:
    case 0xf1: case 0xf6:
        return Shader::AttributeType::UnsignedInt;
    default:
        return Shader::AttributeType::Float;
    }
}

/*
 * SET_POLYGON_STIPPLE: of filled triangles drawn plainly (not a geometry or tessellation program's, whose primitives
 * are known only after them).
 */
/* Point sprites' SET_POINT_SPRITE_SELECT, of points drawn plainly with sprites on (else 0: no effect). */
static uint32_t point_sprite_select(const EngineRegs &regs, Topology topology)
{
    return topology == Topology::Points && (regs[kPointSpriteEnable] & 1) && !program_enabled(regs, kProgramGeometry) &&
                   !program_enabled(regs, kProgramTessEval)
               ? 1u << 31 | (regs[kPointSpriteSelect] & 0x1ffc)
               : 0;
}

static bool polygon_stipple(const EngineRegs &regs, Topology topology)
{
    switch (topology) {
    case Topology::Triangles: case Topology::TriangleStrip: case Topology::TriangleFan: case Topology::Quads:
    case Topology::QuadStrip: case Topology::Polygon:
        break;
    default:
        return false;
    }
    return (regs[kPolygonStippleEnable] & 1) && regs[kPolygonModeFront] == 0x1b02 &&
           regs[kPolygonModeFront + 1] == 0x1b02 && !program_enabled(regs, kProgramGeometry) &&
           !program_enabled(regs, kProgramTessEval);
}

/*
 * Points drawn as such with OpenGL's centre rule (measured, raster_probe point_center: a pixel centre on a square's
 * right edge in, on its left out; Direct3D's, Metal's, the other way). Not point sprites: those have Direct3D's
 * rule whatever the mode and the sprite origin (point_rules).
 */
static bool point_nudge(const EngineRegs &regs, Topology topology)
{
    return topology == Topology::Points && !(regs[kPointCenterMode] & 1) && !(regs[kPointSpriteEnable] & 1) &&
           !program_enabled(regs, kProgramGeometry) && !program_enabled(regs, kProgramTessEval);
}

/*
 * 1-pixel lines drawn as such (not rebuilt: get() clears it for those), whose diamond ties follow the console's
 * (measured, raster_probe line_ties): a line exactly through a corner shared by two diamonds takes the pixel left
 * of a side corner and above a top/bottom one (each diamond holds its right and bottom corners). Metal takes the one
 * below: the line is moved a subpixel step left and up (RuntimeInfo::line_nudge), which moves a crossing of a
 * pixel's centre line left for a y-major line and up for an x-major one whatever its slope (45 degrees: unmoved).
 */
static bool line_nudge(const EngineRegs &regs, Topology topology)
{
    return (topology == Topology::Lines || topology == Topology::LineStrip || topology == Topology::LineLoop) &&
           !wide_lines(regs, topology) && !program_enabled(regs, kProgramGeometry) &&
           !program_enabled(regs, kProgramTessEval);
}

/* SET_SHADE_MODE flat: the colour inputs flat (RuntimeInfo::flat_colors). */
static bool flat_colors(const EngineRegs &regs)
{
    return regs[kShadeMode] == 1 || regs[kShadeMode] == 0x1d00;
}

/* Raster samples above the targets' are on (SET_RASTER_SAMPLES_ENABLE; else raster_samples may be polygon smoothing). */
static bool raster_samples_enabled(const EngineRegs &regs)
{
    return regs[kRasterSamplesEnable] & 1;
}

/* The targets have a sample a pixel (SET_ANTI_ALIAS). */
static bool single_sample(const EngineRegs &regs)
{
    return target_samples(regs) == 1;
}

/* Targets of 8 samples or more (RuntimeInfo::eight_samples). */
static uint32_t eight_samples(const EngineRegs &regs, Topology topology)
{
    static constexpr uint16_t kEight = 1 << 3 | 1 << 4 | 1 << 6 | 1 << 10 | 1 << 11;
    if (!(regs[kAntiAliasEnable] & 1) || !(kEight >> (regs[kAntiAlias] & 0xf) & 1)) {
        return 0;
    }
    switch (topology) {
    case Topology::Triangles: case Topology::TriangleStrip: case Topology::TriangleFan: case Topology::Quads:
    case Topology::QuadStrip: case Topology::Polygon:
        return regs[kPolygonModeFront] == 0x1b02 && regs[kPolygonModeFront + 1] == 0x1b02 &&
                       !(regs[kFillRectangle] & 2) && !program_enabled(regs, kProgramGeometry)
                   ? 2
                   : 1;
    default:
        return 1;
    }
}

/* The fragment program's runs for each pixel (RuntimeInfo::sample_passes). */
static uint32_t sample_passes(const EngineRegs &regs)
{
    if (!(regs[kAntiAliasEnable] & 1)) {
        return 1;
    }
    return std::clamp(regs[kHybridAntiAlias] & 0xf, 1u, target_samples(regs));
}

/* The window's coordinates are not the targets' pixels (MetalRenderer's window_x, window_y). */
static bool window_transform(const EngineRegs &regs)
{
    return (regs[kWindowOrigin] & 1) || regs[kWindowOffsetX] || regs[kWindowOffsetX + 1];
}

/*
 * Polygon smoothing (raster_samples) as the console's, measured (raster_probe smooth_sweep): 8 samples a pixel, at x
 * 1, 3, .., 15 sixteenths with y 7, 13, 3, 11, 5, 15, 9, 1 (no other pairing fits all 271 partial pixels of six
 * polygons; ties as the top-left rule), their count giving the alpha factor (RGBA8: 33, 66, 99, 132, 164, 197, 230,
 * 255 of 255; colour unchanged).
 */
static constexpr uint32_t kSmoothLocations[4] = { 0xB735D371, 0x1F9DFB59, 0, 0 };
/*
 * Smoothing's coverage is 5 bits (0..31: polygons 4 a sample, lines and points smooth_primitives' levels), its alpha
 * factor of 255 this (measured where any smoothing gave it, raster_probe smooth_sweep, smooth_detail: 0, 2-6, 8-10,
 * 12, 14-17, 19-21, 23-25, 27-29, 31; the rest v * 255 / 31 rounded, which the measured ones mostly but not all are).
 */
static constexpr uint8_t kSmoothAlpha[32] = { 0,   8,   16,  25,  33,  41,  49,  58,  66,  74,  82,
                                              90,  99,  107, 115, 123, 132, 140, 148, 156, 164, 173,
                                              181, 189, 197, 205, 214, 222, 230, 238, 247, 255 };

/* The factor of each count of raster samples covered (0..@samples), as coverage modulation's table has it. */
static std::array<float, 32> coverage_factors(const EngineRegs &regs, uint32_t samples)
{
    std::array<float, 32> f{};
    if (!raster_samples_enabled(regs)) { /* polygon smoothing's */
        for (uint32_t n = 0; n <= 8; n++) {
            f[n] = float(kSmoothAlpha[std::min(31u, 4 * n)]) / 255.0f;
        }
        return f;
    }
    for (uint32_t n = 1; n <= samples; n++) {
        if (regs[kCoverageModulation + 1] & 1) {
            const uint32_t i = n * 16 / samples - 1;
            f[n] = float((regs[kCoverageModulationTable + i / 4] >> (8 * (i % 4))) & 0xff) / 128.0f;
        } else {
            f[n] = float(n) / float(samples);
        }
    }
    return f;
}

/* Viewport 0 swizzles coordinates (0x6420: none; 0: never set, taken as none, as the renderer does). */
static bool viewport_swizzle(const EngineRegs &regs)
{
    const uint32_t s = regs[kViewportSwizzle0] & 0x7777;
    return s != 0x6420 && s != 0;
}

/* The logic op and advanced blending of a fragment program's RuntimeInfo. */
static void rop_runtime_info(const EngineRegs &regs, Shader::RuntimeInfo &info)
{
    info.logic_op = logic_op(regs);
    info.blend_ucode_targets = blend_ucode_targets(regs);
    if (info.blend_ucode_targets) {
        info.blend_ucode_enable = blend_ucode_enable(regs);
        info.blend_ucode_size = std::min(regs[kBlendUcodeSize], 128u);
        for (uint32_t i = 0; i < info.blend_ucode_size; i++) {
            info.blend_ucode[i] = regs[kBlendUcodeRam + i];
        }
        for (uint32_t i = 0; i < 8; i++) {
            for (uint32_t c = 0; c < 3; c++) {
                info.blend_ucode_constants[i][c] = half_to_float(uint16_t(regs[kBlendUcodeConstants + 4 * i + c]));
            }
        }
        for (uint32_t i = 0; i < 8; i++) {
            if (!is_float_format(output_format(regs, i))) {
                info.blend_ucode_clamp |= 1u << i;
            }
        }
    }
    for (uint32_t i = 0; i < 8 && info.logic_op; i++) {
        info.logic_op_bits[i] = logic_op_bits(written_format(regs, i));
    }
    info.shader_blend_targets = shader_blend_targets(regs);
    for (uint32_t i = 0; i < 8; i++) {
        if ((info.shader_blend_targets >> i) & 1) {
            info.shader_blend[i] = shader_blend(regs, i);
        }
    }
}

Shader::RuntimeInfo runtime_info(const Shader::IR::Program &program,
                                 const Shader::IR::Program *previous, const EngineRegs &regs,
                                 Topology topology)
{
    Shader::RuntimeInfo info;
    if (previous) {
        info.previous_stage_stores = previous->info.stores;
        info.previous_stage_legacy_stores_mapping = previous->info.legacy_stores_mapping;
        info.previous_stage_legacy_declared = previous->info.legacy_declared;
        /* Only a geometry program's primitive id reaches the fragment program (else the draw's own). */
        if (previous->stage != Shader::Stage::Geometry) {
            info.previous_stage_stores.Set(Shader::IR::Attribute::PrimitiveId, false);
        }
    } else {
        info.previous_stage_stores.mask.set();
    }
    if (program.stage == Shader::Stage::VertexB) {
        for (uint32_t i = 0; i < info.generic_input_types.size(); i++) {
            info.generic_input_types[i] = attribute_type(regs[kVertexAttribFormat0 + i]);
            info.attribute_fetch[i] = attribute_fetch(regs[kVertexAttribFormat0 + i]);
        }
        StreamTable t;
        stream_table(program.info, regs, t);
        info.table_streams = t.streams;
        info.table_attributes = t.attributes;
        info.stream_table_slot = t.slot;
        for (uint32_t i = 0; i < 32 && t.streams; i++) {
            info.attribute_formats[i] = regs[kVertexAttribFormat0 + i];
        }
    }
    if (program.stage == Shader::Stage::Fragment) {
        for (uint32_t i = 0; i < info.color_output_types.size(); i++) {
            info.color_output_types[i] = color_output_type(regs, i);
        }
        if (const Shader::CompareFunction f = alpha_test_func(regs); f != Shader::CompareFunction::Always) {
            info.alpha_test_func = f;
            std::memcpy(&info.alpha_test_reference, &regs[kAlphaTestRef], sizeof(float));
        }
        info.dual_source_blend = dual_source_blend(regs);
        info.integer_pixel_centers = regs[kViewportPixelCenter] & 1;
        info.sample_passes = sample_passes(regs);
        info.centroid_per_pass = info.sample_passes > 1 && (regs[kHybridAntiAlias] & 0x10);
        info.eight_samples = eight_samples(regs, topology);
        info.depth_bounds = depth_bounds(regs);
        info.conservative = conservative_raster(regs, topology);
        if (const uint32_t samples = raster_samples(regs, topology)) {
            const bool smooth = !raster_samples_enabled(regs);
            info.raster_samples = samples;
            std::copy_n(smooth ? kSmoothLocations : &regs[kSampleLocations], 4, info.sample_locations.begin());
            info.coverage_modulation = smooth ? 2 : regs[kCoverageModulation] & 3;
            if (info.coverage_modulation) {
                info.coverage_factors = coverage_factors(regs, samples);
            }
        }
        if ((info.smooth = smooth_primitives(regs, topology)) && info.smooth != 3) {
            info.coverage_modulation = 2;
            for (uint32_t v = 0; v < 32; v++) {
                info.coverage_factors[v] = float(kSmoothAlpha[v]) / 255.0f;
            }
        }
        info.depth_bias = shader_depth_bias(regs, topology);
        info.window_clip = regs[kWindowClipEnable] & 1;
        info.window_transform = window_transform(regs);
        info.flat_colors = flat_colors(regs);
        info.attribute_default = regs[kAttributeDefault];
        if (const uint32_t select = point_sprite_select(regs, topology)) {
            info.point_sprite = true;
            info.point_coord_lower_left = !(select & 4);
            info.point_coord_generate = (select >> 3) & 0x3ff;
        }
        if (polygon_stipple(regs, topology)) {
            info.polygon_stipple.emplace();
            std::copy_n(&regs[kPolygonStipplePattern], 32, info.polygon_stipple->begin());
        }
        info.force_early_z = regs[kEarlyZForce] & 1;
        info.alpha_to_coverage = alpha_to_coverage(regs);
        info.alpha_to_coverage_dither = alpha_to_coverage_dither(regs);
        info.sample_masks = sample_masks(regs);
        rop_runtime_info(regs, info);
    }
    info.input_topology = input_topology(regs, topology);
    info.tess_software = program.stage == Shader::Stage::TessellationEval && tessellation_software(regs);
    info.viewport_swizzle = viewport_swizzle(regs);
    info.point_nudge = point_nudge(regs, topology);
    info.line_nudge = line_nudge(regs, topology);
    /* The tessellation domain (SET_TESSELLATION_PARAMETERS). */
    if (program.stage == Shader::Stage::TessellationControl || program.stage == Shader::Stage::TessellationEval) {
        const uint32_t tess = regs[kTessellationParameters];
        info.tess_primitive = (tess & 3) == 2 ? Shader::TessPrimitive::Quads
            : (tess & 3) == 1                 ? Shader::TessPrimitive::Triangles
                                              : Shader::TessPrimitive::Isolines;
    }
    return info;
}

/* The recompiler logs through a plain function pointer. */
Core *log_core;
/* Translations made again from the disk cache run on several threads: their logging one at a time. */
std::mutex log_mutex;

void recompiler_log(Common::Log::Class, Common::Log::Level level, const char *, unsigned int,
                    const char *function, const char *message)
{
    if (log_core && level >= Common::Log::Level::Warning) {
        std::lock_guard lock(log_mutex);
        log_core->log_once("gpu: shader: %s: %s", function, message);
    }
}

uint64_t fnv1a(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; i++) {
        hash = (hash ^ p[i]) * 0x100000001b3ull;
    }
    return hash;
}

} // namespace

namespace {

/* Whether the faces drawn (of those culling leaves) are drawn as points: the front's, the back's. */
void face_points(const EngineRegs &regs, bool &front_points, bool &back_points)
{
    const bool cull = regs[kCullEnable] & 1;
    const uint32_t cf = regs[kCullFace];
    const bool front = !(cull && (cf == 0x0404 || cf == 0x0408)), back = !(cull && (cf == 0x0405 || cf == 0x0408));
    front_points = front && regs[kPolygonModeFront] == 0x1b00;
    back_points = back && regs[kPolygonModeFront + 1] == 0x1b00;
}

/* Tessellation into triangles (an evaluation program, its output primitives triangles). */
bool tessellates_triangles(const EngineRegs &regs)
{
    const uint32_t tess = regs[kTessellationParameters];
    return program_enabled(regs, kProgramTessEval) && (tess & 3) != 0 && ((tess >> 8) & 3) >= 2;
}

} // namespace

bool tessellation_software(const EngineRegs &regs)
{
    if (!program_enabled(regs, kProgramTessEval)) {
        return false;
    }
    const uint32_t tess = regs[kTessellationParameters];
    /* Also triangles drawn as points (polygon mode): of the renderer's tessellation's triangles. */
    bool front_points, back_points;
    face_points(regs, front_points, back_points);
    return (tess & 3) == 0 || ((tess >> 8) & 3) == 0 || program_enabled(regs, kProgramGeometry) ||
           (regs[kStreamOutputEnable] & 1) || (tessellates_triangles(regs) && (front_points || back_points));
}

bool tess_points_by_face(const EngineRegs &regs)
{
    if (!tessellates_triangles(regs) || program_enabled(regs, kProgramGeometry)) {
        return false;
    }
    bool front_points, back_points;
    face_points(regs, front_points, back_points);
    return front_points != back_points;
}

/*
 * SET_DEPTH_BOUNDS_TEST, of a depth target of one sample (of more: not tested; the renderer's copy of it is read as
 * a single-sample texture only).
 */
bool depth_bounds(const EngineRegs &regs)
{
    return (regs[kDepthBoundsEnable] & 1) && (regs[kZetaEnable] & 1) &&
           (!(regs[kAntiAliasEnable] & 1) || target_samples(regs) == 1);
}

bool fill_rectangle(const EngineRegs &regs, Topology topology)
{
    switch (topology) {
    case Topology::Triangles: case Topology::TriangleStrip: case Topology::TriangleFan: case Topology::Quads:
    case Topology::QuadStrip: case Topology::Polygon:
        break;
    default:
        return false;
    }
    return (regs[kFillRectangle] & 2) && regs[kPolygonModeFront] == 0x1b02 && regs[kPolygonModeFront + 1] == 0x1b02 &&
           !program_enabled(regs, kProgramGeometry) && !program_enabled(regs, kProgramTessEval) &&
           !(regs[kStreamOutputEnable] & 1);
}

float line_width(const EngineRegs &regs)
{
    return std::bit_cast<float>(regs[(regs[kAliasedLineWidthEnable] & 1) ? kLineWidthAliased : kLineWidthSmooth]);
}

bool conservative_raster(const EngineRegs &regs, Topology topology)
{
    switch (topology) {
    case Topology::Triangles: case Topology::TriangleStrip: case Topology::TriangleFan: case Topology::Quads:
    case Topology::QuadStrip: case Topology::Polygon:
        if ((regs[kFillRectangle] & 2) || regs[kPolygonModeFront] != 0x1b02 || regs[kPolygonModeFront + 1] != 0x1b02) {
            return false;
        }
        break;
    case Topology::Lines: case Topology::LineStrip: case Topology::LineLoop:
        if (regs[kLineStippleEnable] & 1) {
            return false;
        }
        break;
    default:
        return false;
    }
    return (regs[kConservativeRaster] & 1) && regs[kViewportScaleOffsetEnabled] && !viewport_swizzle(regs) &&
           !program_enabled(regs, kProgramGeometry) && !program_enabled(regs, kProgramTessEval) &&
           !(regs[kStreamOutputEnable] & 1);
}

uint32_t raster_samples(const EngineRegs &regs, Topology topology)
{
    static constexpr uint8_t kSamples[16] = { 1, 2, 4, 8, 8, 2, 16, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    switch (topology) {
    case Topology::Triangles: case Topology::TriangleStrip: case Topology::TriangleFan: case Topology::Quads:
    case Topology::QuadStrip: case Topology::Polygon:
        break;
    default:
        return 0;
    }
    /* Polygon smoothing: as 8 raster samples (kSmoothLocations), of single-sample targets. */
    const bool smooth = !raster_samples_enabled(regs) && (regs[kPolySmooth] & 1) && single_sample(regs);
    const uint32_t samples = smooth ? 8 : kSamples[regs[kRasterSamplesEnable + 1] & 0xf];
    if ((!raster_samples_enabled(regs) && !smooth) || samples <= target_samples(regs) ||
        (regs[kFillRectangle] & 2) || regs[kPolygonModeFront] != 0x1b02 || regs[kPolygonModeFront + 1] != 0x1b02 ||
        conservative_raster(regs, topology) || !regs[kViewportScaleOffsetEnabled] || viewport_swizzle(regs) ||
        program_enabled(regs, kProgramGeometry) || program_enabled(regs, kProgramTessEval) ||
        (regs[kStreamOutputEnable] & 1)) {
        return 0;
    }
    return samples;
}

uint32_t smooth_primitives(const EngineRegs &regs, Topology topology)
{
    uint32_t kind = 0;
    switch (topology) {
    case Topology::Lines: case Topology::LineStrip: case Topology::LineLoop:
        kind = (regs[kLineSmooth] & 1) && !(regs[kLineStippleEnable] & 1) ? 1 : 0;
        break;
    case Topology::Points:
        /* Conservative points (measured with sprites off): kind 3, the pixels whose centre is near enough. */
        kind = (regs[kPointSpriteEnable] & 1)       ? 0
               : (regs[kConservativeRaster] & 1)    ? 3
               : (regs[kPointSmooth] & 1)           ? 2
                                                    : 0;
        break;
    default:
        break;
    }
    if (!kind || conservative_raster(regs, topology) || !single_sample(regs) || !regs[kViewportScaleOffsetEnabled] ||
        viewport_swizzle(regs) || program_enabled(regs, kProgramGeometry) ||
        program_enabled(regs, kProgramTessEval) || (regs[kStreamOutputEnable] & 1)) {
        return 0;
    }
    return kind;
}

bool wide_lines(const EngineRegs &regs, Topology topology)
{
    if (topology != Topology::Lines && topology != Topology::LineStrip && topology != Topology::LineLoop) {
        return false;
    }
    return !conservative_raster(regs, topology) && !smooth_primitives(regs, topology) &&
           (line_width(regs) != 1.0f || (regs[kLineStippleEnable] & 1)) && regs[kViewportScaleOffsetEnabled] &&
           !program_enabled(regs, kProgramGeometry) && !program_enabled(regs, kProgramTessEval) &&
           !(regs[kStreamOutputEnable] & 1);
}

/*
 * Lines the last vertex provokes, drawn as such (else as wide_lines'): with flat inputs (flat_inputs), also drawn
 * from the vertex program's capture, in their own direction (Metal's provoking vertex is the first: reversed, a
 * line's half-open ends changed, measured raster_probe provoking).
 */
static bool last_provoking_lines(const EngineRegs &regs, Topology topology)
{
    if (topology != Topology::Lines && topology != Topology::LineStrip && topology != Topology::LineLoop) {
        return false;
    }
    return (regs[kProvokingVertex] & 1) && regs[kViewportScaleOffsetEnabled] &&
           !program_enabled(regs, kProgramGeometry) && !program_enabled(regs, kProgramTessEval) &&
           !(regs[kStreamOutputEnable] & 1);
}

/* A fragment program reads an input flat: a generic, or a colour or texture coordinate (ConvertLegacyToGeneric's). */
static bool flat_inputs(const Shader::Info &fs, const EngineRegs &regs)
{
    using Shader::IR::Attribute;
    for (uint32_t i = 0; i < Shader::IR::NUM_GENERICS; i++) {
        if (fs.loads.Generic(i) && fs.interpolation[i] == Shader::Interpolation::Flat) {
            return true;
        }
    }
    const auto legacy = [&](Attribute base, size_t k) {
        return fs.loads.AnyComponent(base) && fs.legacy_interpolation[k] == Shader::Interpolation::Flat;
    };
    const bool colours = fs.loads.AnyComponent(Attribute::ColorFrontDiffuseR) ||
                         fs.loads.AnyComponent(Attribute::ColorFrontSpecularR);
    if ((colours && flat_colors(regs)) || legacy(Attribute::ColorFrontDiffuseR, 0) ||
        legacy(Attribute::ColorFrontSpecularR, 1)) {
        return true;
    }
    for (size_t i = 0; i < 10; i++) {
        if (legacy(Attribute::FixedFncTexture0S + i * 4, 2 + i)) {
            return true;
        }
    }
    return false;
}

bool depth_zero_to_one(const EngineRegs &r)
{
    const auto real = [&](uint32_t method) { return std::bit_cast<float>(r[method]); };
    const float near = real(kViewportExtents0 + 2), far = real(kViewportExtents0 + 3);
    if (!std::isinf(near) && !std::isinf(far) && far - near != 0.0f) {
        const float translate_z = real(kViewportTransform0 + 5);
        return !(near != translate_z && far != translate_z);
    }
    return r[kDepthMode] & 1;
}

bool points_by_face(const EngineRegs &regs, Topology topology)
{
    switch (topology) {
    case Topology::Triangles: case Topology::TriangleStrip: case Topology::TriangleFan: case Topology::Quads:
    case Topology::QuadStrip: case Topology::Polygon: case Topology::TrianglesAdjacency:
    case Topology::TriangleStripAdjacency:
        break;
    default:
        return false;
    }
    if (program_enabled(regs, kProgramGeometry) || program_enabled(regs, kProgramTessEval)) {
        return false;
    }
    bool front_points, back_points;
    face_points(regs, front_points, back_points);
    return front_points != back_points;
}

uint32_t logic_op_bits(uint32_t format)
{
    const auto w = [](uint32_t r, uint32_t g, uint32_t b, uint32_t a) { return r | g << 8 | b << 16 | a << 24; };
    switch (format) {
    case 0xc1: case 0xc2: case 0xc4: case 0xc5: return w(32, 32, 32, 32);
    case 0xc6: case 0xc8: case 0xc9: return w(16, 16, 16, 16);
    case 0xcc: case 0xcd: return w(32, 32, 0, 0);
    case 0xcf: case 0xe6: case 0xd5: case 0xf9: case 0xd8: case 0xd9: return w(8, 8, 8, 8);
    case 0xfd: case 0xfe: return w(8, 8, 8, 0);
    case 0xd1: case 0xd2: return w(10, 10, 10, 2);
    case 0xda: case 0xdc: case 0xdd: return w(16, 16, 0, 0);
    case 0xe3: case 0xe4: return w(32, 0, 0, 0);
    case 0xe8: return w(5, 6, 5, 0);
    case 0xe9: return w(5, 5, 5, 1);
    case 0xf8: case 0xfb: case 0xfc: return w(5, 5, 5, 0);
    case 0xea: case 0xec: case 0xed: return w(8, 8, 0, 0);
    case 0xee: case 0xf0: case 0xf1: return w(16, 0, 0, 0);
    case 0xf3: case 0xf5: case 0xf6: return w(8, 0, 0, 0);
    default: return 0; /* float, snorm, sRGB: not applied */
    }
}

uint32_t blend_ucode_enable(const EngineRegs &regs)
{
    return regs[kBlendUcodeSize] ? regs[kBlendUcodeEnable] & 3 : 0;
}

uint32_t blend_ucode_targets(const EngineRegs &regs)
{
    if (!blend_ucode_enable(regs)) {
        return 0;
    }
    const auto lop = logic_op(regs);
    uint32_t mask = 0;
    for (uint32_t i = 0; i < 8; i++) {
        const bool enabled = regs[kBlendEnable0 + (regs[kBlendPerTargetEnabled] ? i : 0)] != 0;
        const uint32_t format = written_format(regs, i);
        if (enabled && rt_format_bytes(format) && color_output_type(regs, i) == Shader::AttributeType::Float &&
            !(lop && logic_op_bits(format))) {
            mask |= 1u << i;
        }
    }
    return mask;
}

bool shader_depth_bias(const EngineRegs &regs, Topology topology)
{
    const bool points = topology == Topology::Points;
    const bool lines = topology == Topology::Lines || topology == Topology::LineStrip ||
                       topology == Topology::LineLoop;
    const uint32_t f = regs[kZetaFormat];
    return gpu_exact() && (regs[kZetaEnable] & 1) && (f == 0x13 || (f >= 0x14 && f <= 0x16)) &&
           (regs[kPolyOffsetPointEnable + (points ? 0 : lines ? 1 : 2)] & 1);
}

/* Guest blend equation @eq and factor @f as MTLBlendOperation and MTLBlendFactor number them (formats.h's). */
static uint8_t blend_equation_number(uint32_t eq)
{
    switch (eq) {
    case 2: case 0x800a: return 1;
    case 3: case 0x800b: return 2;
    case 4: case 0x8007: return 3;
    case 5: case 0x8008: return 4;
    default: return 0;
    }
}

static uint8_t blend_factor_number(uint32_t f)
{
    switch (f) {
    case 0x1: case 0x4000: return 0;
    case 0x2: case 0x4001: return 1;
    case 0x3: case 0x4300: return 2;
    case 0x4: case 0x4301: return 3;
    case 0x5: case 0x4302: return 4;
    case 0x6: case 0x4303: return 5;
    case 0x9: case 0x4306: return 6;
    case 0xa: case 0x4307: return 7;
    case 0x7: case 0x4304: return 8;
    case 0x8: case 0x4305: return 9;
    case 0xb: case 0x4308: return 10;
    case 0xe: case 0xc001: return 11;
    case 0xf: case 0xc002: return 12;
    case 0xc003: return 13;
    case 0xc004: return 14;
    /* (the second source's colour and alpha, 0 for targets the fragment program blends) */
    case 0x10: case 0xc900: case 0x12: case 0xc902: return 0;
    default: return 1;
    }
}

uint32_t shader_blend_targets(const EngineRegs &regs)
{
    if (target_samples(regs) != 1) {
        return 0;
    }
    const bool dual = dual_source_blend(regs);
    const auto lop = logic_op(regs);
    const uint32_t ucode = blend_ucode_targets(regs);
    uint32_t mask = 0;
    for (uint32_t i = 0; i < 8; i++) {
        const uint32_t format = written_format(regs, i);
        /* (fp16 and unorm16: Metal's, but with gpu_exact; its rounding differs by an ulp) */
        const uint32_t kind = shader_blend_kind(format);
        if (regs[kBlendEnable0 + (regs[kBlendPerTargetEnabled] ? i : 0)] && kind && (kind > 2 || gpu_exact()) &&
            !(blend_per_format(format) && !((regs[kBlendPerFormat] >> 4) & 1)) &&
            color_output_type(regs, i) == Shader::AttributeType::Float && !(lop && logic_op_bits(format)) &&
            !((ucode >> i) & 1) && !(i == 0 && ((regs[kAntiAliasAlphaControl] & 1) || dual))) {
            mask |= 1u << i;
        }
    }
    return mask;
}

Shader::ShaderBlend shader_blend(const EngineRegs &regs, uint32_t index)
{
    uint32_t b[7];
    if (regs[kBlendPerTargetEnabled]) {
        for (uint32_t k = 0; k < 7; k++) b[k] = regs[kBlendPerTarget0 + 8 * index + k];
    } else {
        for (uint32_t k = 0; k < 6; k++) b[k] = regs[kBlend + k];
        b[6] = regs[kBlend + 7];
    }
    const uint32_t f = output_format(regs, index);
    Shader::ShaderBlend s{};
    s.kind = uint8_t(shader_blend_kind(f));
    s.rgb_eq = blend_equation_number(b[1]);
    s.rgb_src = blend_factor_number(filter_blend_factor(b[2], f));
    s.rgb_dst = blend_factor_number(filter_blend_factor(b[3], f));
    s.alpha_eq = blend_equation_number(b[4]);
    s.alpha_src = blend_factor_number(filter_blend_factor(b[5], f));
    s.alpha_dst = blend_factor_number(filter_blend_factor(b[6], f));
    return s;
}

std::string rop_epilogue(const EngineRegs &regs, uint32_t outputs, uint32_t &dst)
{
    Shader::RuntimeInfo info{};
    rop_runtime_info(regs, info);
    std::array<bool, 8> colors{};
    dst = 0;
    for (uint32_t i = 0; i < 8; i++) {
        colors[i] = (outputs >> i) & 1;
        info.color_output_types[i] = Shader::AttributeType::Float;
        if (colors[i] && ((info.logic_op && info.logic_op_bits[i]) ||
                          ((info.blend_ucode_targets | info.shader_blend_targets) >> i) & 1)) {
            dst |= 1u << i;
        }
    }
    std::string out;
    if (info.logic_op) {
        out += Shader::Backend::MSL::BuildLogicOp(info, colors);
    }
    if (info.blend_ucode_targets) {
        out += Shader::Backend::MSL::BuildBlendUcode(info, colors);
    }
    if (info.shader_blend_targets) {
        /* (The renderer's functions have no draw state: the constant as it is now.) */
        char k[160];
        std::snprintf(k, sizeof(k), "as_type<float4>(uint4(0x%08xu, 0x%08xu, 0x%08xu, 0x%08xu))", regs[kBlendColor],
                      regs[kBlendColor + 1], regs[kBlendColor + 2], regs[kBlendColor + 3]);
        info.shader_blend_constant = k;
        out += Shader::Backend::MSL::BuildShaderBlend(info, colors);
    }
    return out;
}

const std::string &rop_helpers()
{
    return Shader::Backend::MSL::FragmentHelpers();
}

bool target_takes_floats(const EngineRegs &regs, uint32_t index)
{
    return color_output_type(regs, index) == Shader::AttributeType::Float;
}

ShaderCache::ShaderCache(Core &core) : core_(core)
{
    log_core = &core;
    Common::Log::SetLogCallback(recompiler_log);
}

ShaderCache::~ShaderCache()
{
    if (log_core == &core_) {
        Common::Log::SetLogCallback(nullptr);
        log_core = nullptr;
    }
}

const ShaderCache::Program *ShaderCache::program(GpuMemory &memory, uint64_t region, uint32_t offset, bool header)
{
    const uint64_t address = region + offset;
    Program &p = programs_[address ^ (memory.pdb() * 0x9e3779b97f4a7c15ull)];
    uint64_t seq;
    const bool known = p.address == address && p.pdb == memory.pdb() && p.header == header;
    const bool same = known && !p.code.empty();
    RenderTargetCache &targets = core_.targets();
    /* Its runs unwritten since its last check, no target or pending write over them since: as it was. */
    Program::Check &c = p.check;
    if (same && c.n_runs && c.flushes == memory.flushes() && memory.runs_gen(c.runs, c.n_runs) == c.gen &&
        (c.changes == targets.changes() || !targets.changed_over({ c.runs, c.runs + c.n_runs }, c.changes))) {
        c.changes = targets.changes();
        return &p;
    }
    /* (Their version and the targets' changes before the checks: a write meanwhile shows next time.) */
    const auto note = [&](size_t bytes) {
        Program::Check n;
        if (memory.physical_runs(address, bytes, program_runs_, 4)) {
            std::copy(program_runs_.begin(), program_runs_.end(), n.runs);
            n.gen = memory.runs_gen(n.runs, program_runs_.size());
            n.n_runs = n.gen ? uint32_t(program_runs_.size()) : 0;
            n.flushes = memory.flushes();
            n.changes = targets.changes();
        }
        n.place = memory.place_key(address, bytes, 0) | 1;
        return n;
    };
    if (same) {
        const Program::Check before = note(p.code.size() * sizeof(uint64_t));
        /* (The same memory there: other pages mapped since may have been written longer ago.) */
        if (c.place == before.place && memory.write_seq(address, p.code.size() * sizeof(uint64_t), seq) && seq <= p.seq) {
            c = before;
            return &p;
        }
    }
    if (known && p.unreadable && p.check.flushes == memory.flushes() &&
        memory.write_seq(address, p.unreadable, seq) && seq <= p.seq) {
        return nullptr;
    }
    size_t scanned = 0, scanned_again = 0;
    std::vector<uint64_t> code = read_program(memory, region, offset, header, scanned);
    if (code.empty()) {
        p = {};
        /* Not looked at with each draw until written, or more is mapped (as below: read again after write_seq). */
        if (scanned && memory.write_seq(address, scanned, seq) &&
            read_program(memory, region, offset, header, scanned_again).empty() && scanned_again == scanned) {
            p.address = address;
            p.header = header;
            p.pdb = memory.pdb();
            p.seq = seq;
            p.unreadable = scanned;
            p.check.flushes = memory.flushes();
        }
        return nullptr;
    }
    /* Kept if it reads the same after write_seq (which then watches it): else read again with each draw. */
    const Program::Check before = note(code.size() * sizeof(uint64_t));
    const bool keep = memory.write_seq(address, code.size() * sizeof(uint64_t), seq) &&
                      read_program(memory, region, offset, header, scanned_again) == code;
    p.check = keep ? before : Program::Check{};
    p.address = address;
    p.header = header;
    p.pdb = memory.pdb();
    p.unreadable = 0;
    p.seq = keep ? seq : 0;
    p.version = ++program_versions_;
    p.hash = fnv1a(0xcbf29ce484222325ull, code.data(), code.size() * sizeof(uint64_t));
    p.code = std::move(code);
    return &p;
}

namespace {

std::vector<uint32_t> translation_registers();

/* What a pipeline's key has only for some: each with its name first, or two of one value were the same key. */
enum class KeyPart : uint32_t {
    kAttributeFormats = 0x100, kLastAttributeFormat, kLogicOp, kBlendUcode, kShaderBlend, kAlphaToCoverage,
    kPolygonStipple, kRasterSamples, kSamplePasses, kEightSamples, kPointSprite, kSmooth, kSampleMaskIgnored
};

uint64_t key_with(uint64_t key, KeyPart part, const void *data, size_t len)
{
    return fnv1a(fnv1a(key, &part, sizeof(part)), data, len);
}

/* The pipeline key: the programs and the state they are translated for. */
uint64_t pipeline_key(const std::array<uint64_t, kNumPrograms> &hashes, uint32_t enabled, const EngineRegs &regs,
                      Topology topology)
{
    uint64_t key = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < kNumPrograms; i++) {
        if (enabled & (1u << i)) {
            key = fnv1a(key, &i, sizeof(i));
            key = fnv1a(key, &hashes[i], sizeof(hashes[i]));
        }
    }
    for (uint32_t i = 0; i < 32; i++) {
        const uint32_t format = regs[kVertexAttribFormat0 + i];
        const uint32_t type = uint32_t(attribute_type(format)) | uint32_t(attribute_fetch(format)) << 8;
        key = fnv1a(key, &type, sizeof(type));
    }
    /*
     * Streams past the fewest buffer indices a vertex program leaves them (VertexStreamSlots): perhaps fetched by
     * the program itself (stream_table), as their attributes' formats say; as the streams of 32-bit normalized
     * attributes are.
     */
    bool norm32 = false;
    for (uint32_t i = 0; i < 32; i++) {
        norm32 |= attribute_norm32(regs[kVertexAttribFormat0 + i]);
    }
    if (std::array<uint8_t, 32> order;
        norm32 || fetched_streams(regs, order, nullptr) > Shader::Backend::MSL::kMaxVertexBuffers - 1) {
        key = key_with(key, KeyPart::kAttributeFormats, &regs[kVertexAttribFormat0], 32 * sizeof(uint32_t));
    } else if (attribute_fetched(regs[kVertexAttribFormat0 + 31])) {
        /* (attribute 31: past Metal's, always fetched so if loaded) */
        key = key_with(key, KeyPart::kLastAttributeFormat, &regs[kVertexAttribFormat0 + 31], sizeof(uint32_t));
    }
    uint32_t color_types = 0;
    for (uint32_t i = 0; i < 8; i++) {
        color_types |= uint32_t(color_output_type(regs, i)) << (2 * i);
    }
    const Shader::CompareFunction alpha_func = alpha_test_func(regs);
    const bool alpha_test = alpha_func != Shader::CompareFunction::Always;
    const auto masks = sample_masks(regs);
    const auto lop = logic_op(regs);
    if (lop) {
        uint32_t applied[9] = { *lop }; /* (the outputs' types: color_types, below) */
        for (uint32_t i = 0; i < 8; i++) {
            applied[1 + i] = logic_op_bits(written_format(regs, i));
        }
        key = key_with(key, KeyPart::kLogicOp, applied, sizeof(applied));
    }
    /* Advanced blending: its microcode, constants and targets. */
    if (const uint32_t ucode_targets = blend_ucode_targets(regs)) {
        const uint32_t head[3] = { ucode_targets, blend_ucode_enable(regs), std::min(regs[kBlendUcodeSize], 128u) };
        key = key_with(key, KeyPart::kBlendUcode, head, sizeof(head));
        key = fnv1a(key, &regs[kBlendUcodeRam], head[2] * sizeof(uint32_t));
        key = fnv1a(key, &regs[kBlendUcodeConstants], 32 * sizeof(uint32_t));
        for (uint32_t i = 0; i < 8; i++) {
            const uint32_t f = output_format(regs, i);
            key = fnv1a(key, &f, sizeof(f));
        }
    }
    /* Blending in the fragment program: its targets and their blending. */
    if (const uint32_t blended = shader_blend_targets(regs)) {
        key = key_with(key, KeyPart::kShaderBlend, &blended, sizeof(blended));
        for (uint32_t i = 0; i < 8; i++) {
            if ((blended >> i) & 1) {
                const Shader::ShaderBlend b = shader_blend(regs, i);
                key = fnv1a(key, &b, sizeof(b));
            }
        }
    }
    const uint32_t extra[12] = {
        (program_enabled(regs, kProgramGeometry) ? uint32_t(input_topology(regs, topology)) : 0) |
            (regs[kStreamOutputEnable] & 1) << 8 | /* transform feedback: the vertex program captures */
            (program_enabled(regs, kProgramTessEval) ? (regs[kTessellationParameters] & 3) << 9 : 0) | /* */
            uint32_t(tessellation_software(regs)) << 11 | uint32_t(points_by_face(regs, topology)) << 12 |
            uint32_t(tess_points_by_face(regs)) << 13 | uint32_t(fill_rectangle(regs, topology)) << 14 |
            uint32_t(polygon_stipple(regs, topology)) << 15 | uint32_t(wide_lines(regs, topology)) << 16 |
            (regs[kViewportPixelCenter] & 1) << 17 | uint32_t(depth_bounds(regs)) << 18 |
            (regs[kWindowClipEnable] & 1) << 19 | uint32_t(viewport_swizzle(regs)) << 20 |
            uint32_t(point_nudge(regs, topology)) << 21 | uint32_t(window_transform(regs)) << 22 |
            ((regs[kAttributeDefault] ^ 0x0e) & 0x3f) << 23 | uint32_t(flat_colors(regs)) << 29 | /* (0: setup's) */
            uint32_t(last_provoking_lines(regs, topology)) << 30 | uint32_t(line_nudge(regs, topology)) << 31,
        regs[kViewportScaleOffsetEnabled] | uint32_t(conservative_raster(regs, topology)) << 30 |
            uint32_t(shader_depth_bias(regs, topology)) << 31,
        color_types,
        uint32_t(alpha_func),
        alpha_test ? regs[kAlphaTestRef] : 0,
        dual_source_blend(regs),
        regs[kEarlyZForce] & 1,
        alpha_to_coverage_dither(regs),
        masks ? (*masks)[0] : ~0u, masks ? (*masks)[1] : ~0u, masks ? (*masks)[2] : ~0u, masks ? (*masks)[3] : ~0u,
    };
    key = fnv1a(key, extra, sizeof(extra));
    if (const uint32_t coverage = alpha_to_coverage(regs)) {
        key = key_with(key, KeyPart::kAlphaToCoverage, &coverage, sizeof(coverage));
    }
    if (polygon_stipple(regs, topology)) {
        key = key_with(key, KeyPart::kPolygonStipple, &regs[kPolygonStipplePattern], 32 * sizeof(uint32_t));
    }
    if (const uint32_t samples = raster_samples(regs, topology)) {
        const std::array<float, 32> f = coverage_factors(regs, samples);
        const bool smooth = !raster_samples_enabled(regs);
        const uint32_t *locations = smooth ? kSmoothLocations : &regs[kSampleLocations];
        const uint32_t mixed[6] = { samples, smooth ? 2 : regs[kCoverageModulation] & 3, locations[0], locations[1],
                                    locations[2], locations[3] };
        key = key_with(key, KeyPart::kRasterSamples, mixed, sizeof(mixed));
        key = fnv1a(key, f.data(), sizeof(f));
    }
    if (const uint32_t passes = sample_passes(regs); passes > 1) {
        const uint32_t hybrid = passes | (regs[kHybridAntiAlias] & 0x10);
        key = key_with(key, KeyPart::kSamplePasses, &hybrid, sizeof(hybrid));
    }
    if (const uint32_t eight = eight_samples(regs, topology)) {
        key = key_with(key, KeyPart::kEightSamples, &eight, sizeof(eight));
    }
    if (const uint32_t select = point_sprite_select(regs, topology)) {
        key = key_with(key, KeyPart::kPointSprite, &select, sizeof(select));
    }
    if (const uint32_t smooth = smooth_primitives(regs, topology)) {
        key = key_with(key, KeyPart::kSmooth, &smooth, sizeof(smooth));
    }
    return key;
}

/* translation_registers() less the blending microcode and its constants (KeyMemo). */
const std::vector<uint32_t> &key_registers()
{
    static const std::vector<uint32_t> r = [] {
        std::vector<uint32_t> all = translation_registers(), out;
        for (uint32_t x : all) {
            if (!(x >= kBlendUcodeRam && x < kBlendUcodeRam + 128) &&
                !(x >= kBlendUcodeConstants && x < kBlendUcodeConstants + 32)) {
                out.push_back(x);
            }
        }
        return out;
    }();
    return r;
}

} // namespace

static bool same_pool(const TexturePool &a, const TexturePool &b)
{
    return a.address == b.address && a.limit == b.limit && a.via_header_index == b.via_header_index &&
           a.sampler_address == b.sampler_address && a.sampler_limit == b.sampler_limit;
}

void ShaderCache::keep_last(GpuMemory &memory, const Variant &v, const TexturePool &pool)
{
    LastGet &l = last_get_;
    l.pipeline = nullptr;
    const ValidMemo &m = v.valid;
    /* (Reads it checks that runs_gen cannot tell (valid_now has no runs for them): not kept.) */
    const bool reads = !v.deps.textures.empty() || !v.deps.cbuf_values.empty() || !v.deps.code.empty();
    if (!v.pipeline || (reads && (m.runs.empty() || !m.gen)) || m.flushes != memory.flushes() ||
        (l.unkept == v.pipeline.get() && l.unkept_gen == m.gen)) {
        return;
    }
    constexpr size_t kMaxSlots = 128;
    const uint64_t *found[kMaxSlots];
    l.slots.clear();
    const auto add = [&](const std::pair<uint64_t, uint64_t> *runs, size_t n) {
        const size_t k = memory.gen_slots(runs, n, found, kMaxSlots);
        l.slots.insert(l.slots.end(), found, found + k);
        return k != 0;
    };
    std::vector<std::pair<uint64_t, uint64_t>> runs;
    for (uint32_t i = 0; i < kNumPrograms; i++) {
        const Program *p = l.programs[i];
        /* (One read again each draw, p->seq 0: never kept.) */
        if (p && (!p->seq || !memory.physical_runs(p->address, p->code.size() * sizeof(uint64_t), runs, 8) ||
                  !add(runs.data(), runs.size()))) {
            return;
        }
    }
    if (reads && !add(m.runs.data(), m.runs.size())) {
        l.unkept = v.pipeline.get();
        l.unkept_gen = m.gen;
        return;
    }
    l.slot_values.resize(l.slots.size());
    for (size_t i = 0; i < l.slots.size(); i++) {
        l.slot_values[i] = __atomic_load_n(l.slots[i], __ATOMIC_ACQUIRE);
    }
    /* (Nothing written since the checks, the values taken: else a write between could go unseen.) */
    if (reads && memory.runs_gen(m.runs) != m.gen) {
        return;
    }
    for (uint32_t i = 0; i < kNumPrograms; i++) {
        const Program *p = l.programs[i];
        uint64_t seq;
        if (p && (!memory.write_seq(p->address, p->code.size() * sizeof(uint64_t), seq) || seq > p->seq)) {
            return;
        }
    }
    l.pipeline = v.pipeline.get();
    l.flushes = memory.flushes();
    l.changes = m.changes;
    l.variants = variants_changes_;
    l.pool = pool;
    l.binds = m.binds;
    l.runs = m.runs;
}

/* @variants past the first @keep taken out, their pipelines freed when no draw queued names them (retired_). */
template <typename V> void ShaderCache::retire(std::vector<V> &variants, size_t keep)
{
    while (!retired_.empty() && core_.jobs_ran(retired_.front().first)) {
        retired_.pop_front();
    }
    while (variants.size() > keep) {
        if (variants.back().pipeline) {
            retired_.emplace_back(core_.jobs_posted(), std::move(variants.back().pipeline));
        }
        variants.pop_back();
    }
}

const GraphicsPipeline *ShaderCache::get(GpuMemory &memory, const EngineRegs &regs,
                                         const ConstBufferBindings &cbufs, Topology topology,
                                         const bool *key_changed)
{
    if (const GraphicsPipeline *p = last_pipeline(memory, regs, cbufs, topology, key_changed)) {
        return p;
    }
    if (last_get_.armed) {
        last_get_.armed = false;
        last_get_.backoff = std::min(last_get_.backoff * 2 + 1, 64u);
        last_get_.skip = last_get_.backoff;
    }
    last_get_.pipeline = nullptr;
    std::array<const Program *, kNumPrograms> programs{};
    uint64_t key = 0;
    Entry *entry = lookup_entry(memory, regs, topology, key_changed, programs, key);
    if (!entry) {
        return nullptr;
    }
    auto &variants = entry->variants;
    const TexturePool pool = texture_pool(regs);
    const ProgramPlaces places = program_places(regs);
    for (auto it = variants.begin(); it != variants.end(); ++it) {
        if (valid_now(*it, memory, pool, cbufs, places)) {
            std::rotate(variants.begin(), it, it + 1);
            /*
             * (Kept once found twice in a row, its group clean now: a variant found once, as the key changes draw to
             * draw, costs no slots; nor one whose state changes each draw, which the next draw could not use.)
             */
            if (key_changed && last_get_.entry == entry) {
                if (!*key_changed && last_get_.hit == variants.front().pipeline.get()) {
                    if (last_get_.skip) {
                        last_get_.skip--;
                    } else {
                        keep_last(memory, variants.front(), pool);
                        last_get_.armed = last_get_.pipeline != nullptr;
                    }
                }
                last_get_.hit = variants.front().pipeline.get();
            }
            return variants.front().pipeline.get();
        }
    }
    /* What is new (stall_log.h): a program, the state it is translated for, or what it reads. */
    stall::Why why = variants.empty() ? stall::kState : stall::kDeps;
    for (const Program *p : programs) {
        if (p && seen_programs_.insert(p->hash).second) {
            why = stall::kProgram;
        }
    }
    retire(variants, kMaxVariants - 1);
    variants.emplace(variants.begin());
    variants_changes_++;
    Tape tape;
    stall::Timer timer{ stall::kTranslate, why, key };
    if (translate(entry->code, variants.front(), &memory, regs, cbufs, topology, key, tape, pools_)) {
        save(memory.pdb(), variants.front().pipeline->id, key, topology, regs, entry->code, variants.front().deps, tape);
    }
    if (GraphicsPipeline *p = variants.front().pipeline.get()) {
        p->stall_why = why;
    }
    return variants.front().pipeline.get();
}

const GraphicsPipeline *ShaderCache::last_pipeline(GpuMemory &memory, const EngineRegs &regs,
                                                   const ConstBufferBindings &cbufs, Topology topology,
                                                   const bool *key_changed)
{
    /*
     * Its group clean and nothing the last pipeline rests on changed (LastGet): that one, with no program or
     * variant looked up, as Ryujinx's shader state while its group is not dirty.
     */
    if (key_changed && !*key_changed && last_get_.pipeline && last_get_.regs == &regs &&
        last_get_.pdb == memory.pdb() && last_get_.topology == topology && last_get_.flushes == memory.flushes() &&
        last_get_.variants == variants_changes_ && same_pool(last_get_.pool, texture_pool(regs))) {
        LastGet &l = last_get_;
        bool same = true;
        for (size_t i = 0; same && i < l.binds.size(); i++) {
            const ConstBufferBinding &b = cbufs[l.binds[i][0] >> 8][l.binds[i][0] & 0xff];
            same = b.address == l.binds[i][1] && b.size == l.binds[i][2];
        }
        for (size_t i = 0; same && i < l.slots.size(); i++) {
            same = __atomic_load_n(l.slots[i], __ATOMIC_ACQUIRE) == l.slot_values[i];
        }
        RenderTargetCache &targets = core_.targets();
        if (same && (l.changes == targets.changes() || !targets.changed_over(l.runs, l.changes))) {
            l.changes = targets.changes();
            l.armed = false;
            l.backoff = 0;
            return l.pipeline;
        }
    }
    return nullptr;
}

ShaderCache::Entry *ShaderCache::lookup_entry(GpuMemory &memory, const EngineRegs &regs, Topology topology,
                                              const bool *key_changed,
                                              std::array<const Program *, kNumPrograms> &programs, uint64_t &key)
{
    std::array<uint64_t, kStages> hashes{};
    uint32_t enabled = 0;
    const uint64_t program_base = reg64(regs, kProgramRegion);

    Entry *entry = nullptr;
    if (key_changed && last_get_.entry && last_get_.regs == &regs && last_get_.pdb == memory.pdb() &&
        last_get_.topology == topology) {
        bool same = !*key_changed;
        for (uint32_t i = 0; same && i < kNumPrograms; i++) {
            if (last_get_.enabled & (1u << i)) {
                programs[i] = program(memory, program_base, regs[kPipeline0 + 0x10 * i + 1]);
                same = programs[i] == last_get_.programs[i] && programs[i]->version == last_get_.versions[i];
            }
        }
        if (same) {
            key = last_get_.key;
            entry = last_get_.entry;
        } else {
            programs = {};
        }
    }
    if (!entry) {
        for (uint32_t i = 0; i < kNumPrograms; i++) {
            if (!program_enabled(regs, i)) {
                continue;
            }
            programs[i] = program(memory, program_base, regs[kPipeline0 + 0x10 * i + 1]);
            if (!programs[i]) {
                core_.log_once("gpu: shader: cannot read program %u at 0x%" PRIx64 "+0x%x", i,
                               program_base, regs[kPipeline0 + 0x10 * i + 1]);
                return nullptr;
            }
            hashes[i] = programs[i]->hash;
            enabled |= 1u << i;
        }
        const std::vector<uint32_t> &key_regs = key_registers();
        const auto same = [&](const KeyMemo &m) {
            if (m.enabled != enabled || m.hashes != hashes || m.topology != topology ||
                m.values.size() < key_regs.size()) {
                return false;
            }
            for (size_t i = 0; i < key_regs.size(); i++) {
                if (regs[key_regs[i]] != m.values[i]) {
                    return false;
                }
            }
            return !m.ucode ||
                   (std::memcmp(&m.values[key_regs.size()], &regs[kBlendUcodeRam], 128 * sizeof(uint32_t)) == 0 &&
                    std::memcmp(&m.values[key_regs.size() + 128], &regs[kBlendUcodeConstants],
                                32 * sizeof(uint32_t)) == 0);
        };
        bool known = false;
        for (const KeyMemo &m : key_memos_) {
            if (same(m)) {
                key = m.key;
                known = true;
                break;
            }
        }
        if (!known) {
            key = pipeline_key(hashes, enabled, regs, topology);
            /* (Of such a program only: others are the same with and without.) */
            if (programs[kProgramFragment] && sample_mask_ignored(programs[kProgramFragment]->code, regs)) {
                const uint32_t ignored = 1;
                key = key_with(key, KeyPart::kSampleMaskIgnored, &ignored, sizeof(ignored));
            }
            KeyMemo &m = key_memos_[key_memo_next_];
            key_memo_next_ = (key_memo_next_ + 1) % key_memos_.size();
            m.hashes = hashes;
            m.enabled = enabled;
            m.topology = topology;
            m.ucode = blend_ucode_enable(regs) != 0;
            m.values.resize(key_regs.size());
            for (size_t i = 0; i < key_regs.size(); i++) {
                m.values[i] = regs[key_regs[i]];
            }
            if (m.ucode) {
                m.values.insert(m.values.end(), &regs[kBlendUcodeRam], &regs[kBlendUcodeRam] + 128);
                m.values.insert(m.values.end(), &regs[kBlendUcodeConstants], &regs[kBlendUcodeConstants] + 32);
            }
            m.key = key;
        }

        entry = &cache_[key];
        std::array<uint64_t, kNumPrograms> versions{};
        for (uint32_t i = 0; i < kNumPrograms; i++) {
            versions[i] = programs[i] ? programs[i]->version : 0;
        }
        /* The code compared only when a program was read again since. */
        if (entry->versions != versions) {
            std::vector<std::vector<uint64_t>> code(kNumPrograms);
            for (uint32_t i = 0; i < kNumPrograms; i++) {
                if (programs[i]) {
                    code[i] = programs[i]->code;
                }
            }
            if (entry->code != code) {
                entry->code = std::move(code);
                retire(entry->variants, 0);
                variants_changes_++;
            }
            entry->versions = versions;
        }
        if (key_changed) {
            /* (Field by field: what keep_last holds keeps its room.) */
            LastGet &l = last_get_;
            l.regs = &regs;
            l.pdb = memory.pdb();
            l.topology = topology;
            l.enabled = enabled;
            l.programs = programs;
            l.versions = versions;
            l.key = key;
            l.entry = entry;
        }
    }
    return entry;
}

bool ShaderCache::still_valid(const Dependencies &deps, TextureChecks &checks, GpuMemory &memory,
                              const TexturePool &pool, const ConstBufferBindings &cbufs, const ProgramPlaces &places,
                              Reads *reads)
{
    /* A texture's properties are a dependency each: its handle's words, header and sampler read once for them all. */
    if (checks.empty()) {
        for (uint32_t i = 0; i < deps.textures.size(); i++) {
            const TextureDep &d = deps.textures[i];
            auto c = std::find_if(checks.begin(), checks.end(), [&](const TextureCheck &o) {
                return o.of.lhs == d.lhs && o.of.rhs == d.rhs && o.of.lhs_part == d.lhs_part &&
                       o.of.rhs_part == d.rhs_part;
            });
            if (c == checks.end()) {
                c = checks.insert(c, { .of = d });
            }
            (is_sampler_property(d.what) ? c->tsc : c->tic) = true;
            c->deps.push_back(i);
        }
    }
    GpuMemory::Windows windows; /* the pages these reads are in, each looked up once */
    for (TextureCheck &c : checks) {
        const TextureDep &t = c.of;
        uint32_t handle = uint32_t(t.rhs);
        if (t.lhs != kConstantHandle) {
            uint32_t lhs, rhs;
            read_cbuf(memory, cbufs, uint32_t(t.lhs >> 40), uint32_t(t.lhs >> 32) & 0xff, uint32_t(t.lhs), lhs, reads,
                      &windows);
            read_cbuf(memory, cbufs, uint32_t(t.rhs >> 40), uint32_t(t.rhs >> 32) & 0xff, uint32_t(t.rhs), rhs, reads,
                      &windows);
            handle = Shader::TakePart(lhs, t.lhs_part) | Shader::TakePart(rhs, t.rhs_part);
        }
        std::array<uint32_t, 16> words{}; /* (header, sampler; zeros if not read) */
        if (c.tic) {
            read_tic(memory, pool, handle, &words[0], reads, &windows);
        }
        if (c.tsc) {
            read_tsc(memory, pool, handle, &words[8], reads, &windows);
        }
        uint32_t differ = !c.known;
        for (size_t i = 0; i < words.size(); i++) {
            words[i] &= kPropertyWords[i];
            differ |= words[i] ^ c.words[i];
        }
        if (!differ) {
            continue; /* (each property as it was: they are of these words alone) */
        }
        static const uint32_t none[8] = {}; /* (the other's words: none, as each was read alone) */
        for (uint32_t i : c.deps) {
            const TextureDep &d = deps.textures[i];
            const bool sampler = is_sampler_property(d.what);
            if (texture_property(sampler ? none : &words[0], sampler ? &words[8] : none, d.what) != d.value) {
                return false;
            }
        }
        c.words = words;
        c.known = true;
    }
    for (const auto &[k, value] : deps.cbuf_values) {
        uint32_t now;
        read_cbuf(memory, cbufs, uint32_t(k >> 40), uint32_t(k >> 32) & 0xff, uint32_t(k), now, reads, &windows);
        if (now != value) {
            return false;
        }
    }
    if (!deps.code.empty() && deps.offsets != places.offsets) {
        return false;
    }
    for (const auto &[at, word] : deps.code) {
        const uint64_t va = places.region + at;
        uint64_t now = 0;
        memory.read_windowed(windows, va, &now, sizeof(now));
        if (now != word) {
            return false;
        }
        if (reads) { /* (one with those before it, but for the scheduling words between them) */
            const uint64_t end = reads->empty() ? 0 : reads->back().first + reads->back().second;
            if (va >= end && va <= end + sizeof(now)) {
                reads->back().second = uint32_t(va + sizeof(now) - reads->back().first);
            } else {
                reads->emplace_back(va, uint32_t(sizeof(now)));
            }
        }
    }
    return true;
}

bool ShaderCache::valid_now(Variant &v, GpuMemory &memory, const TexturePool &pool, const ConstBufferBindings &cbufs,
                            const ProgramPlaces &places)
{
    ValidMemo &m = v.valid;
    if (m.skip) {
        m.skip--;
        return still_valid(v.deps, v.checks, memory, pool, cbufs, places);
    }
    RenderTargetCache &targets = core_.targets();
    bool same = m.flushes == memory.flushes() && (v.deps.code.empty() || m.places == places) && same_pool(m.pool, pool);
    for (size_t i = 0; same && i < m.binds.size(); i++) {
        const ConstBufferBinding &b = cbufs[m.binds[i][0] >> 8][m.binds[i][0] & 0xff];
        same = b.address == m.binds[i][1] && b.size == m.binds[i][2];
    }
    /* (Before the reads: a write meanwhile shows next time.) */
    const uint64_t gen = same && !m.runs.empty() ? memory.runs_gen(m.runs) : 0;
    if (same && gen && gen == m.gen &&
        (m.changes == targets.changes() || !targets.changed_over(m.runs, m.changes))) {
        m.changes = targets.changes();
        m.misses = 0;
        return true;
    }
    reads_.clear();
    if (!still_valid(v.deps, v.checks, memory, pool, cbufs, places, &reads_)) {
        m.runs.clear();
        return false;
    }
    if (same && reads_ == m.reads) {
        /* (Their runs only once read twice the same: a variant drawn with other textures each time reads others.) */
        if (m.runs.empty()) {
            std::vector<std::pair<uint64_t, uint64_t>> runs;
            for (const auto &[va, n] : reads_) {
                if (!memory.physical_runs(va, n, runs, 4)) {
                    m.runs.clear();
                    break;
                }
                m.runs.insert(m.runs.end(), runs.begin(), runs.end());
            }
        }
        m.gen = gen;
    } else {
        if (++m.misses >= 2) {
            m.misses = 0;
            m.skip = 64;
        }
        m.gen = 0;
        m.flushes = memory.flushes();
        m.pool = pool;
        m.places = places;
        m.reads = reads_;
        m.binds.clear();
        const auto bind = [&](uint64_t k) {
            const uint32_t stage = uint32_t(k >> 40), index = uint32_t(k >> 32) & 0xff;
            if (index < kNumConstBuffers) {
                const ConstBufferBinding &b = cbufs[stage][index];
                m.binds.push_back({ uint64_t(stage) << 8 | index, b.address, b.size });
            }
        };
        for (const TextureDep &d : v.deps.textures) {
            if (d.lhs != kConstantHandle) {
                bind(d.lhs);
                bind(d.rhs);
            }
        }
        for (const auto &[k, value] : v.deps.cbuf_values) {
            bind(k);
        }
        m.runs.clear();
    }
    m.changes = targets.changes();
    return true;
}

void GraphicsPipeline::count_resources()
{
    resources = {};
    for (uint32_t s = 0; s < kNumHostStages; s++) {
        if (!present[s]) {
            continue;
        }
        const auto add = [](uint32_t &n, const auto &descs) {
            for (const auto &d : descs) {
                n += d.count;
            }
        };
        add(resources.cbufs, info[s].constant_buffer_descriptors);
        add(resources.textures, info[s].texture_buffer_descriptors);
        add(resources.textures, info[s].texture_descriptors);
        add(resources.storage, info[s].storage_buffers_descriptors);
        add(resources.images, info[s].image_buffer_descriptors);
        add(resources.storage, info[s].image_buffer_descriptors);
        add(resources.images, info[s].image_descriptors);
    }
}

bool ShaderCache::translate(const std::vector<std::vector<uint64_t>> &code, Variant &variant,
                            GpuMemory *memory, const EngineRegs &regs,
                            const ConstBufferBindings &cbufs, Topology topology, uint64_t key,
                            Tape &tape, Pools &pools)
{
    variant.deps = {};
    variant.checks.clear();
    variant.pipeline.reset();

    auto pipeline = std::make_unique<GraphicsPipeline>();
    try {
        std::array<Shader::IR::Program, kNumPrograms> programs;
        /* VertexA, if enabled, first: merged into VertexB after it, as yuzu's and Ryujinx's. */
        for (uint32_t i = kProgramVertexA; i < kNumPrograms; i++) {
            if (code[i].empty()) {
                continue;
            }
            const uint32_t start = regs[kPipeline0 + 0x10 * i + 1];
            Environment env(memory, regs, cbufs, i, code[i], start, variant.deps.textures,
                            variant.deps.cbuf_values, variant.deps.code, tape);
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow,
                                           start + uint32_t(sizeof(Shader::ProgramHeader)));
            programs[i] = Shader::Maxwell::TranslateProgram(pools.inst, pools.block, env, cfg);
            if (i == kProgramVertexB && !code[kProgramVertexA].empty()) {
                programs[i] = Shader::Maxwell::MergeDualVertexPrograms(programs[kProgramVertexA], programs[i], env);
            }
        }

        Shader::Backend::Bindings bindings;
        const Shader::IR::Program *previous = nullptr;
        /* Primitives the renderer rebuilds from the vertex program's capture (and last_provoking_lines'). */
        const bool rebuilt = rebuilt_primitives(regs, topology) ||
                             (last_provoking_lines(regs, topology) && !code[kProgramFragment].empty() &&
                              flat_inputs(programs[kProgramFragment].info, regs));
        for (uint32_t i = kProgramVertexB; i < kNumPrograms; i++) {
            if (code[i].empty()) {
                continue;
            }
            Shader::IR::Program &program = programs[i];
            const uint32_t stage = i - 1;
            Shader::RuntimeInfo info = runtime_info(program, previous, regs, topology);
            info.line_nudge = info.line_nudge && !rebuilt;     /* (the renderer's own lines: as measured already) */
            Shader::Maxwell::ConvertLegacyToGeneric(program, info);
            /*
             * The vertex program's outputs captured for the tessellation or geometry program (then not
             * drawn), or for transform feedback when it is the last before rasterization (also drawn).
             */
            using Shader::Backend::MSL::VertexCapture;
            VertexCapture capture = VertexCapture::kNone;
            if (i == kProgramVertexB && (!code[kProgramGeometry].empty() || !code[kProgramTessEval].empty())) {
                capture = VertexCapture::kOnly;
            } else if (i == kProgramVertexB && rebuilt) {
                capture = VertexCapture::kOnly;     /* the renderer makes the rectangles */
            } else if (i == kProgramVertexB && ((regs[kStreamOutputEnable] & 1) || points_by_face(regs, topology))) {
                capture = VertexCapture::kWithOutput;
            } else if (i == kProgramTessEval && info.tess_software) {
                /* Likewise the renderer's tessellation's evaluation program. */
                capture = !code[kProgramGeometry].empty()                                 ? VertexCapture::kOnly
                          : (regs[kStreamOutputEnable] & 1) || tess_points_by_face(regs) ? VertexCapture::kWithOutput
                                                                                         : VertexCapture::kNone;
            }
            if (i == kProgramTessEval) {
                pipeline->tes_captures = capture != VertexCapture::kNone;
            } else if (i == kProgramVertexB) {
                pipeline->vs_captures = capture == VertexCapture::kWithOutput;
            }
            if (i == kProgramFragment) {
                Shader::ProgramHeader sph;
                std::memcpy(&sph, code[i].data(), sizeof(sph));
                fragment_facts(sph, program.info, info.dual_source_blend, *pipeline);
                info.fragment_skippable = pipeline->fragment_skippable;
                info.tested_before = !pipeline->fragment_always_runs;
                info.sample_mask_ignored = sample_mask_ignored(code[i], regs);
            }
            pipeline->msl[stage] =
                Shader::Backend::MSL::EmitMSL(info, program, bindings, capture, i == kProgramVertexB && rebuilt);
            pipeline->info[stage] = program.info;
            if (i == kProgramFragment) {
                pipeline->writes_depth = program.info.stores_frag_depth || info.depth_bias;
            }
            pipeline->present[stage] = true;
            if (i == kProgramGeometry) {
                pipeline->gs_output_vertices = program.output_vertices;
                pipeline->gs_output_topology = program.output_topology;
                pipeline->gs_invocations = std::max(program.invocations, 1u);
                pipeline->gs_streams = Shader::Backend::MSL::UsesGeometryStreams(program);
            }
            if (i == kProgramTessControl) {
                pipeline->tess_output_vertices = std::clamp(program.invocations, 1u, 32u);
            }
            if (i == kProgramTessEval) {
                pipeline->tess_software = info.tess_software;
            }
            if (i == kProgramVertexB) {
                pipeline->points_by_face = points_by_face(regs, topology);
                pipeline->fill_rectangle = rebuilt;
                pipeline->depth_bounds = depth_bounds(regs);
                pipeline->conservative = conservative_raster(regs, topology);
                pipeline->raster_samples = raster_samples(regs, topology);
                pipeline->smooth = smooth_primitives(regs, topology);
                stream_table(program.info, regs, pipeline->stream_table);
                pipeline->position = screen_position(program);
            }
            previous = &program;
        }
    } catch (const std::exception &e) {
        std::lock_guard lock(log_mutex);
        core_.log_once("gpu: shader: translation of pipeline %016" PRIx64 "%s failed: %s", key,
                       tape.replay ? " from the disk cache" : "", e.what());
        pipeline.reset();
    }
    if (!variant.deps.code.empty()) {
        variant.deps.offsets = program_places(regs).offsets;
    }
    pools.inst.ReleaseContents();
    pools.block.ReleaseContents();
    pools.flow.ReleaseContents();
    if (pipeline && tape.replay && tape.next != tape.reads.size()) {
        std::lock_guard lock(log_mutex);
        core_.log_once("gpu: shader: translation of pipeline %016" PRIx64
                       " from the disk cache failed: not read as recorded", key);
        pipeline.reset();
    }

    if (!pipeline) {
        return false;
    }
    pipeline->count_resources();
    const Shader::Info &fs = pipeline->info[4];
    for (uint32_t i = 0; i < Shader::IR::NUM_GENERICS; i++) {
        pipeline->flat_generics |= fs.loads.Generic(i) && fs.interpolation[i] == Shader::Interpolation::Flat;
    }
    pipeline->id = 0xcbf29ce484222325ull;
    for (uint32_t s = 0; s < kNumHostStages; s++) {
        pipeline->id = fnv1a(pipeline->id, &s, sizeof(s));
        pipeline->id = fnv1a(pipeline->id, pipeline->msl[s].data(), pipeline->msl[s].size());
    }
    if (!tape.replay) {
        core_.log_once("gpu: shader: translated pipeline %016" PRIx64, key);
    }
    for (uint32_t s = 0; s < kNumHostStages; s++) {
        if (pipeline->present[s] && pipeline->info[s].uses_global_memory) {
            core_.log_once("gpu: shader: untracked global memory (found among the NVN storage buffers at run time)");
        }
    }
    std::lock_guard lock(log_mutex);
    if (!dump_dir_.empty()) {
        dump(key, *pipeline);
    }
    variant.pipeline = std::move(pipeline);
    return true;
}

const ComputePipeline *ShaderCache::get_compute(GpuMemory &memory, const ComputeProgramState &state,
                                                const ConstBufferBindings &cbufs)
{
    const Program *p = program(memory, state.program_region, state.program_offset, false);
    if (!p) {
        core_.log_once("gpu: shader: cannot read compute program at 0x%" PRIx64 "+0x%x", state.program_region,
                       state.program_offset);
        return nullptr;
    }
    /* As yuzu's: the code, and the sizes it is translated for. */
    uint64_t key = fnv1a(0xcbf29ce484222325ull, &p->hash, sizeof(p->hash));
    const uint32_t extra[7] = {
        state.workgroup_size[0], state.workgroup_size[1], state.workgroup_size[2], state.shared_memory_size,
        state.local_memory_size, state.bindless_slot, state.program_offset,
    };
    key = fnv1a(key, extra, sizeof(extra));

    ComputeEntry &entry = compute_cache_[key];
    if (entry.version != p->version) {
        if (entry.code != p->code) {
            entry.code = p->code;
            retire(entry.variants, 0);
        }
        entry.version = p->version;
    }
    auto &variants = entry.variants;
    for (auto it = variants.begin(); it != variants.end(); ++it) {
        if (still_valid(it->deps, it->checks, memory, state.textures, cbufs, { state.program_region })) {
            std::rotate(variants.begin(), it, it + 1);
            return variants.front().pipeline.get();
        }
    }
    retire(variants, kMaxVariants - 1);
    const bool fresh = variants.empty();
    variants.emplace(variants.begin());
    stall::Timer timer{ stall::kTranslate, fresh ? stall::kProgram : stall::kDeps, key };
    Tape tape;
    if (translate_compute(entry.code, variants.front(), &memory, state, cbufs, key, tape, pools_)) {
        save_compute(memory.pdb(), key, state, entry.code, variants.front().deps, tape);
    }
    return variants.front().pipeline.get();
}

/* ComputePipeline::stores of @program: known where each address is its buffer's and immediates added. */
static std::vector<ComputePipeline::Store> known_stores(const Shader::IR::Program &program)
{
    using Shader::IR::Opcode;
    std::vector<ComputePipeline::Store> out;
    if (program.info.stores_global_memory) {
        return out;
    }
    for (const Shader::IR::Block *block : program.blocks) {
        for (const Shader::IR::Inst &inst : block->Instructions()) {
            const Opcode op = inst.GetOpcode();
            const bool atomic = op >= Opcode::StorageAtomicIAdd32 && op <= Opcode::StorageAtomicSafeAdd64;
            if (!atomic && !(op >= Opcode::WriteStorageU8 && op <= Opcode::WriteStorage128)) {
                continue;
            }
            const auto made_by = [](const Shader::IR::Value &v, Opcode by) -> const Shader::IR::Inst * {
                const Shader::IR::Inst *i = v.IsImmediate() ? nullptr : v.InstRecursive();
                return i && i->GetOpcode() == by ? i : nullptr;
            };
            const Shader::IR::Inst *i = made_by(inst.Arg(1), Opcode::ISub32);
            if (!i || !inst.Arg(0).IsImmediate()) {
                return {};
            }
            Shader::IR::Value at = i->Arg(0);
            uint32_t offset = 0;
            while ((i = made_by(at, Opcode::IAdd32)) && i->Arg(1).IsImmediate()) {
                offset += i->Arg(1).U32();
                at = i->Arg(0);
            }
            /* The address: a word of a constant buffer, or the first of two read together. */
            const Shader::IR::Inst *word = made_by(at, Opcode::GetCbufU32);
            if (!word && (i = made_by(at, Opcode::CompositeExtractU32x2)) && i->Arg(1).IsImmediate() &&
                i->Arg(1).U32() == 0) {
                word = made_by(i->Arg(0), Opcode::GetCbufU32x2);
            }
            const uint32_t buffer = inst.Arg(0).U32();
            const auto &desc = program.info.storage_buffers_descriptors[buffer];
            if (!word || !word->Arg(0).IsImmediate() || !word->Arg(1).IsImmediate() || desc.count != 1 ||
                word->Arg(0).U32() != desc.cbuf_index || word->Arg(1).U32() != desc.cbuf_offset) {
                return {};
            }
            const bool one = op <= Opcode::WriteStorage32 ||
                             (op >= Opcode::StorageAtomicIAdd32 && op <= Opcode::StorageAtomicExchange32);
            out.push_back({ buffer, int32_t(offset), int64_t(int32_t(offset)) + (one ? 4 : 16) });
        }
    }
    /* Those that touch as one. */
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return std::tie(a.buffer, a.begin) < std::tie(b.buffer, b.begin);
    });
    size_t n = 0;
    for (const ComputePipeline::Store &s : out) {
        if (n && out[n - 1].buffer == s.buffer && s.begin <= out[n - 1].end) {
            out[n - 1].end = std::max(out[n - 1].end, s.end);
        } else {
            out[n++] = s;
        }
    }
    out.resize(n);
    return out;
}

bool ShaderCache::translate_compute(const std::vector<uint64_t> &code, ComputeVariant &variant, GpuMemory *memory,
                                    const ComputeProgramState &state, const ConstBufferBindings &cbufs, uint64_t key,
                                    Tape &tape, Pools &pools)
{
    variant.deps = {};
    variant.checks.clear();
    variant.pipeline.reset();
    auto pipeline = std::make_unique<ComputePipeline>();
    try {
        Environment env(memory, state, cbufs, code, variant.deps.textures, variant.deps.cbuf_values,
                        variant.deps.code, tape);
        Shader::Maxwell::Flow::CFG cfg(env, pools.flow, state.program_offset);
        Shader::IR::Program program = Shader::Maxwell::TranslateProgram(pools.inst, pools.block, env, cfg);
        pipeline->stores = known_stores(program);
        Shader::Backend::Bindings bindings;
        const Shader::RuntimeInfo info{};
        pipeline->code = Shader::Backend::MSL::EmitMSL(info, program, bindings);
        pipeline->info = program.info;
        pipeline->workgroup_size = state.workgroup_size;
        pipeline->shared_memory_size = state.shared_memory_size;
    } catch (const std::exception &e) {
        std::lock_guard lock(log_mutex);
        core_.log_once("gpu: shader: translation of compute program %016" PRIx64 "%s failed: %s", key,
                       tape.replay ? " from the disk cache" : "", e.what());
        pipeline.reset();
    }
    pools.inst.ReleaseContents();
    pools.block.ReleaseContents();
    pools.flow.ReleaseContents();
    if (pipeline && tape.replay && tape.next != tape.reads.size()) {
        std::lock_guard lock(log_mutex);
        core_.log_once("gpu: shader: translation of compute program %016" PRIx64
                       " from the disk cache failed: not read as recorded", key);
        pipeline.reset();
    }
    if (!pipeline) {
        return false;
    }
    pipeline->id = fnv1a(0xcbf29ce484222325ull, pipeline->code.data(), pipeline->code.size());
    std::lock_guard lock(log_mutex);
    if (!tape.replay) {
        core_.log_once("gpu: shader: translated compute program %016" PRIx64, key);
    }
    if (pipeline->info.uses_global_memory) {
        core_.log_once("gpu: shader: untracked global memory (found among the NVN storage buffers at run time)");
    }
    if (!dump_dir_.empty()) {
        dump(key, *pipeline);
    }
    variant.pipeline = std::move(pipeline);
    return true;
}

namespace {

/*
 * The registers translate() reads (itself, Environment and runtime_info()): those the disk cache keeps. One
 * read that is not here reads 0 when a translation is made again.
 */
std::vector<uint32_t> translation_registers()
{
    std::vector<uint32_t> r;
    for (uint32_t i = 0; i < 32; i++) {
        r.push_back(kVertexAttribFormat0 + i);
    }
    r.push_back(kColorMaskCommon);
    for (uint32_t i = 0; i < 8; i++) {
        r.push_back(kColorMask0 + i);
        r.push_back(kPostVtgSkipMask + i);
        r.push_back(kRenderTarget0 + 0x10 * i + kRtFormat);
    }
    for (uint32_t i = 0; i < kNumPrograms; i++) {
        r.push_back(kPipeline0 + 0x10 * i);
        r.push_back(kPipeline0 + 0x10 * i + 1);
    }
    r.insert(r.end(), { kAlphaTestEnable, kAlphaTestRef, kAlphaTestFunc, kBlendPerTargetEnabled, kEarlyZForce,
                        kAlphaToCoverageDither, kAntiAliasAlphaControl, kAntiAlias, kSampleMask, kSampleMaskX0Y0,
                        kSampleMaskX0Y0 + 1, kSampleMaskX0Y0 + 2, kSampleMaskX0Y0 + 3 });
    for (uint32_t k : { 1, 2, 3, 4, 5, 7 }) {
        r.push_back(kBlend + k);
    }
    r.insert(r.end(), { kBlendPerFormat, kZetaFormat, kPolyOffsetPointEnable, kPolyOffsetPointEnable + 1,
                        kPolyOffsetPointEnable + 2 });
    for (uint32_t i = 0; i < 8; i++) {
        r.push_back(kBlendEnable0 + i);
        for (uint32_t k : { 1, 2, 3, 4, 5, 6 }) {
            r.push_back(kBlendPerTarget0 + 8 * i + k);
        }
    }
    r.insert(r.end(), { kSamplerBinding, kProgramRegion, kProgramRegion + 1, kViewportScaleOffsetEnabled, kRtControl,
                        kBindlessTextureSlot, kStreamOutputEnable, kTessellationParameters, kLogicOpEnable,
                        kLogicOpFunc, kBlendUcodeEnable, kBlendUcodeSize, kCullEnable, kCullFace,
                        kPolygonModeFront, kPolygonModeFront + 1, kFillRectangle, kConservativeRaster,
                        kRasterSamplesEnable, kRasterSamplesEnable + 1, kCoverageModulation, kCoverageModulation + 1,
                        kCoverageModulationTable, kCoverageModulationTable + 1, kCoverageModulationTable + 2,
                        kCoverageModulationTable + 3, kSampleLocations, kSampleLocations + 1, kSampleLocations + 2,
                        kSampleLocations + 3, kPolySmooth, kLineSmooth, kPointSmooth, kPolygonStippleEnable,
                        kPointSpriteEnable, kPointSpriteSelect,
                        kAliasedLineWidthEnable, kLineWidthSmooth, kLineWidthAliased, kLineStippleEnable,
                        kViewportScaleOffsetEnabled, kViewportPixelCenter, kDepthBoundsEnable, kZetaEnable,
                        kAntiAliasEnable, kHybridAntiAlias, kWindowClipEnable, kViewportSwizzle0, kPointCenterMode, kWindowOffsetX,
                        kWindowOffsetX + 1, kWindowOrigin, kAttributeDefault, kShadeMode,
                        kProvokingVertex });
    for (uint32_t i = 0; i < 32; i++) {
        r.push_back(kPolygonStipplePattern + i);
    }
    for (uint32_t i = 0; i < 32; i++) {
        r.push_back(kBlendUcodeConstants + i);
    }
    for (uint32_t i = 0; i < 128; i++) {
        r.push_back(kBlendUcodeRam + i);
    }
    return r;
}

/*
 * A disk cache file: this, then records, each a u32 type, a u32 size, a u64 hash of the payload and the
 * payload. A pipeline's: u64 key, u32 topology, u32 count and that many u32 register index and value pairs, for each
 * of the six programs a u32 count and that many u64 words of code, u32 count and that many reads (Tape::Read: u32
 * kind, u64 arg, u64 value). A pipeline state's: the renderer's own. A compute program's: u64 key, its
 * ComputeProgramState (u64 program region, u32 offset, three u32 workgroup sizes, u32 shared and local memory sizes,
 * u64 texture pool, u32 limit, u32 via header index, u64 sampler pool, u32 limit, u32 bindless slot), u32 count and
 * that many u64 words of code, and its reads as a pipeline's.
 */
/* (The last number another one whenever pipeline_key makes other keys: a pipeline is filed under the one saved.) */
constexpr char kDiskMagic[8] = { 'S', 'W', 'V', 'M', 'S', 'H', 'C', '3' };
enum : uint32_t { kRecordPipeline = 1, kRecordState = 2, kRecordCompute = 3 };

struct Writer {
    std::vector<uint8_t> bytes;
    void put(const void *p, size_t n)
    {
        bytes.insert(bytes.end(), static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(p) + n);
    }
    void u32(uint32_t v) { put(&v, sizeof(v)); }
    void u64(uint64_t v) { put(&v, sizeof(v)); }
};

struct Reader {
    const uint8_t *p, *end;
    bool ok = true;
    template <typename T> T get()
    {
        T v{};
        if (size_t(end - p) < sizeof(v)) {
            ok = false;
            return v;
        }
        std::memcpy(&v, p, sizeof(v));
        p += sizeof(v);
        return v;
    }
};

void put_record(std::vector<uint8_t> &out, uint32_t type, const std::vector<uint8_t> &payload)
{
    Writer w;
    w.u32(type);
    w.u32(uint32_t(payload.size()));
    w.u64(fnv1a(0xcbf29ce484222325ull, payload.data(), payload.size()));
    out.insert(out.end(), w.bytes.begin(), w.bytes.end());
    out.insert(out.end(), payload.begin(), payload.end());
}

} // namespace

/*
 * What a record is for: its key, its code and what a hit is checked against (not all its translation read: the numbers
 * of textures, say, may be others each time).
 */
uint64_t ShaderCache::record_id(uint64_t key, std::span<const std::vector<uint64_t>> code, const Dependencies &deps)
{
    for (const auto &c : code) {
        const uint64_t n = c.size();
        key = fnv1a(fnv1a(key, &n, sizeof(n)), c.data(), n * sizeof(uint64_t));
    }
    for (const TextureDep &d : deps.textures) {
        const uint64_t dep[4] = { d.lhs, d.rhs, uint64_t(d.lhs_part) << 32 | d.rhs_part,
                                  uint64_t(d.what) << 32 | d.value };
        key = fnv1a(key, dep, sizeof(dep));
    }
    for (const auto &[at, value] : deps.cbuf_values) {
        const uint64_t dep[2] = { at, value };
        key = fnv1a(key, dep, sizeof(dep));
    }
    for (const auto &[at, word] : deps.code) {
        const uint64_t dep[2] = { at, word };
        key = fnv1a(key, dep, sizeof(dep));
    }
    if (!deps.code.empty()) {
        key = fnv1a(key, deps.offsets.data(), sizeof(deps.offsets));
    }
    return key;
}

struct ShaderCache::DiskCache {
    FILE *file = nullptr; /* added to; nullptr if it cannot be written */
    std::unordered_set<uint64_t> pipelines; /* the GraphicsPipeline::ids of its pipeline records */
    /*
     * Its records, compute ones too, by what they are for (record_id): some pipelines' have one id (the same programs
     * in the end), and each is wanted, as each is translated at its first draw otherwise.
     */
    std::unordered_set<uint64_t> records;
    ~DiskCache()
    {
        if (file) {
            std::fclose(file);
        }
    }
    void append(uint32_t type, const std::vector<uint8_t> &payload)
    {
        if (!file) {
            return;
        }
        std::vector<uint8_t> record;
        put_record(record, type, payload);
        /* One cut short (no room) ends what a load reads: taken away again, and none after it. */
        const off_t end = ftello(file);
        if (std::fwrite(record.data(), 1, record.size(), file) != record.size() || std::fflush(file) != 0) {
            const int fd = dup(fileno(file));
            std::fclose(file);
            file = nullptr;
            if (fd >= 0) {
                if (end >= 0) {
                    (void)!ftruncate(fd, end);
                }
                close(fd);
            }
        }
    }
};

void ShaderCache::set_disk_cache(uint64_t pdb, const std::string &path)
{
    if (path.empty()) {
        disk_by_pdb_.erase(pdb);
        return;
    }
    auto it = disk_by_path_.find(path);
    if (it == disk_by_path_.end()) {
        it = disk_by_path_.emplace(path, load_disk_cache(path)).first;
    }
    disk_by_pdb_[pdb] = it->second;
}

void ShaderCache::save(uint64_t pdb, uint64_t id, uint64_t key, Topology topology, const EngineRegs &regs,
                       const std::vector<std::vector<uint64_t>> &code, const Dependencies &deps, const Tape &tape)
{
    if (disk_by_path_.empty()) {
        return;
    }
    static const std::vector<uint32_t> registers = translation_registers();
    Writer w;
    w.u64(key);
    w.u32(uint32_t(topology));
    w.u32(uint32_t(registers.size()));
    for (uint32_t r : registers) {
        w.u32(r);
        w.u32(regs[r]);
    }
    for (const auto &c : code) {
        w.u32(uint32_t(c.size()));
        w.put(c.data(), c.size() * sizeof(uint64_t));
    }
    w.u32(uint32_t(tape.reads.size()));
    for (const Tape::Read &r : tape.reads) {
        w.u32(r.kind);
        w.u64(r.arg);
        w.u64(r.value);
    }
    /* (Kept for the disk caches of other address spaces that use it: add_states().) */
    auto it = disk_by_pdb_.find(pdb);
    const uint64_t record = record_id(key, code, deps);
    if (it != disk_by_pdb_.end() && it->second->records.insert(record).second) {
        it->second->pipelines.insert(id);
        it->second->append(kRecordPipeline, w.bytes);
    }
    pipeline_records_.try_emplace(id, PipelineRecord{ record, std::move(w.bytes) });
}

void ShaderCache::save_compute(uint64_t pdb, uint64_t key, const ComputeProgramState &state,
                               const std::vector<uint64_t> &code, const Dependencies &deps, const Tape &tape)
{
    auto it = disk_by_pdb_.find(pdb);
    if (it == disk_by_pdb_.end() || !it->second->records.insert(record_id(key, { &code, 1 }, deps)).second) {
        return;
    }
    Writer w;
    w.u64(key);
    w.u64(state.program_region);
    w.u32(state.program_offset);
    for (uint32_t n : state.workgroup_size) {
        w.u32(n);
    }
    w.u32(state.shared_memory_size);
    w.u32(state.local_memory_size);
    w.u64(state.textures.address);
    w.u32(state.textures.limit);
    w.u32(state.textures.via_header_index);
    w.u64(state.textures.sampler_address);
    w.u32(state.textures.sampler_limit);
    w.u32(state.bindless_slot);
    w.u32(uint32_t(code.size()));
    w.put(code.data(), code.size() * sizeof(uint64_t));
    w.u32(uint32_t(tape.reads.size()));
    for (const Tape::Read &r : tape.reads) {
        w.u32(r.kind);
        w.u64(r.arg);
        w.u64(r.value);
    }
    it->second->append(kRecordCompute, w.bytes);
}

void ShaderCache::add_states(uint64_t pdb, std::vector<std::vector<uint8_t>> &states)
{
    auto it = disk_by_pdb_.find(pdb);
    if (it != disk_by_pdb_.end()) {
        for (const auto &s : states) {
            uint64_t id = 0;
            if (s.size() >= sizeof(id)) {
                std::memcpy(&id, s.data(), sizeof(id));
            }
            auto record = pipeline_records_.find(id);
            if (record != pipeline_records_.end() && it->second->pipelines.insert(id).second &&
                it->second->records.insert(record->second.id).second) {
                it->second->append(kRecordPipeline, record->second.payload);
            }
            it->second->append(kRecordState, s);
        }
    }
    states.clear();
}

std::shared_ptr<ShaderCache::DiskCache> ShaderCache::load_disk_cache(const std::string &path)
{
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint8_t> data;
    if (std::ifstream f{ path, std::ios::binary }) {
        data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        struct stat st;
        if (stat(path.c_str(), &st) != 0 || uint64_t(st.st_size) != data.size()) {
            /* (Not read to its end: neither used nor written over.) */
            core_.log_once("gpu: shader: disk cache %s cannot be read", path.c_str());
            return std::make_shared<DiskCache>();
        }
    }
    struct Saved {
        uint64_t key = 0;
        Topology topology{};
        std::unique_ptr<EngineRegs> regs;
        std::vector<std::vector<uint64_t>> code;
        Tape tape;
        Variant variant;
        bool ok = false;
        std::vector<uint8_t> payload;
        /* A compute program's (kRecordCompute): code[0] its code. */
        bool compute = false;
        ComputeProgramState state;
        ComputeVariant compute_variant;
    };
    auto parse_reads = [](Reader &r, Saved &s) {
        const uint32_t n = r.get<uint32_t>();
        if (!r.ok || n > size_t(r.end - r.p) / 20) {
            return false;
        }
        s.tape.reads.resize(n);
        for (Tape::Read &read : s.tape.reads) {
            read.kind = r.get<uint32_t>();
            read.arg = r.get<uint64_t>();
            read.value = r.get<uint64_t>();
        }
        s.tape.replay = true;
        return r.ok && r.p == r.end;
    };
    auto parse_code = [](Reader &r, std::vector<uint64_t> &c) {
        const uint32_t n = r.get<uint32_t>();
        if (!r.ok || n > size_t(r.end - r.p) / sizeof(uint64_t)) {
            return false;
        }
        c.resize(n);
        std::memcpy(c.data(), r.p, n * sizeof(uint64_t));
        r.p += n * sizeof(uint64_t);
        return true;
    };
    auto parse_compute = [&](const std::vector<uint8_t> &payload, Saved &s) {
        Reader r{ payload.data(), payload.data() + payload.size() };
        s.compute = true;
        s.key = r.get<uint64_t>();
        ComputeProgramState &st = s.state;
        st.program_region = r.get<uint64_t>();
        st.program_offset = r.get<uint32_t>();
        for (uint32_t &n : st.workgroup_size) {
            n = r.get<uint32_t>();
        }
        st.shared_memory_size = r.get<uint32_t>();
        st.local_memory_size = r.get<uint32_t>();
        st.textures.address = r.get<uint64_t>();
        st.textures.limit = r.get<uint32_t>();
        st.textures.via_header_index = r.get<uint32_t>() != 0;
        st.textures.sampler_address = r.get<uint64_t>();
        st.textures.sampler_limit = r.get<uint32_t>();
        st.bindless_slot = r.get<uint32_t>();
        s.code.resize(1);
        return parse_code(r, s.code[0]) && parse_reads(r, s);
    };
    auto parse = [&](const std::vector<uint8_t> &payload, Saved &s) {
        Reader r{ payload.data(), payload.data() + payload.size() };
        s.key = r.get<uint64_t>();
        s.topology = Topology(r.get<uint32_t>());
        s.regs = std::make_unique<EngineRegs>();
        s.regs->fill(0);
        for (uint32_t n = r.get<uint32_t>(); r.ok && n; n--) {
            const uint32_t index = r.get<uint32_t>(), value = r.get<uint32_t>();
            r.ok = r.ok && index < s.regs->size();
            if (r.ok) {
                (*s.regs)[index] = value;
            }
        }
        s.code.resize(kNumPrograms);
        for (auto &c : s.code) {
            if (!parse_code(r, c)) {
                return false;
            }
        }
        return parse_reads(r, s);
    };

    /* What is not as written (another format, a record cut short, one twice) is left out of the file again. */
    std::vector<Saved> saved;
    std::vector<std::vector<uint8_t>> states;
    bool rewrite = !data.empty() && (data.size() < sizeof(kDiskMagic) ||
                                     std::memcmp(data.data(), kDiskMagic, sizeof(kDiskMagic)) != 0);
    size_t dropped = 0;
    if (!rewrite && !data.empty()) {
        std::unordered_set<uint64_t> seen;
        Reader file{ data.data() + sizeof(kDiskMagic), data.data() + data.size() };
        while (file.p != file.end) {
            const uint32_t type = file.get<uint32_t>(), size = file.get<uint32_t>();
            const uint64_t hash = file.get<uint64_t>();
            if (!file.ok || size > size_t(file.end - file.p) ||
                fnv1a(0xcbf29ce484222325ull, file.p, size) != hash) {
                rewrite = true;
                break;
            }
            std::vector<uint8_t> payload(file.p, file.p + size);
            file.p += size;
            if (!seen.insert(hash ^ type).second) {
                rewrite = true;
                continue;
            }
            if (type == kRecordState) {
                states.push_back(std::move(payload));
                continue;
            }
            Saved s;
            if (type == kRecordCompute ? !parse_compute(payload, s) : type != kRecordPipeline || !parse(payload, s)) {
                dropped++;
                rewrite = true;
                continue;
            }
            s.payload = std::move(payload);
            saved.push_back(std::move(s));
        }
    }

    /* Translated again on several threads, each with its own pools. */
    static const ConstBufferBindings no_cbufs{};
    std::atomic<size_t> next{ 0 };
    auto work = [&] {
        Pools pools;
        for (size_t i; (i = next++) < saved.size();) {
            Saved &s = saved[i];
            s.ok = s.compute ? translate_compute(s.code[0], s.compute_variant, nullptr, s.state, no_cbufs, s.key,
                                                 s.tape, pools)
                             : translate(s.code, s.variant, nullptr, *s.regs, no_cbufs, s.topology, s.key, s.tape,
                                         pools);
            s.regs.reset();
        }
    };
    std::vector<std::thread> threads;
    const unsigned workers = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    for (unsigned i = 1; i < workers && saved.size() > 1; i++) {
        threads.emplace_back(work);
    }
    work();
    for (std::thread &t : threads) {
        t.join();
    }

    std::vector<const GraphicsPipeline *> pipelines;
    std::vector<const ComputePipeline *> computes;
    std::unordered_set<uint64_t> ids, records; /* (DiskCache's) */
    for (Saved &s : saved) {
        if (!s.ok) {
            dropped++;
            rewrite = true;
            continue;
        }
        const uint64_t record = record_id(s.key, s.code, s.compute ? s.compute_variant.deps : s.variant.deps);
        if (!records.insert(record).second) {
            s.ok = false;       /* (one of these is enough) */
            rewrite = true;
            continue;
        }
        if (s.compute) {
            /* (Its version 0: compared with the code read at its first dispatch, kept if the same.) */
            ComputeEntry &entry = compute_cache_[s.key];
            if (entry.variants.empty()) {
                entry.code = s.code[0];
                entry.version = 0;
            }
            bool known = entry.code != s.code[0] || entry.variants.size() >= kMaxVariants;
            for (const ComputeVariant &v : entry.variants) {
                known = known || v.deps == s.compute_variant.deps;
            }
            if (!known) {
                computes.push_back(s.compute_variant.pipeline.get());
                entry.variants.push_back(std::move(s.compute_variant));
            }
            continue;
        }
        if (const GraphicsPipeline *p = s.variant.pipeline.get()) {
            ids.insert(p->id);
            pipeline_records_.try_emplace(p->id, PipelineRecord{ record, s.payload });
        }
        Entry &entry = cache_[s.key];
        if (entry.variants.empty()) {
            entry.code = s.code;
            entry.versions = {};
        }
        bool known = entry.code != s.code || entry.variants.size() >= kMaxVariants;
        for (const Variant &v : entry.variants) {
            known = known || v.deps == s.variant.deps;
        }
        for (const std::vector<uint64_t> &c : s.code) {
            if (!c.empty()) {
                seen_programs_.insert(fnv1a(0xcbf29ce484222325ull, c.data(), c.size() * sizeof(uint64_t)));
            }
        }
        if (!known) {
            pipelines.push_back(s.variant.pipeline.get());
            entry.variants.push_back(std::move(s.variant));
            variants_changes_++;
        }
    }
    const auto translated = std::chrono::steady_clock::now();

    /* The renderer's programs and pipeline states, made now; states of pipelines no longer there left out. */
    std::vector<bool> used(states.size(), true);
    size_t made = 0;
    if (core_.prepare_pipelines(pipelines, states, used)) {
        for (bool u : used) {
            rewrite = rewrite || !u;
            made += u;
        }
    }
    core_.prepare_compute(computes);

    if (rewrite) {
        std::vector<uint8_t> out(kDiskMagic, kDiskMagic + sizeof(kDiskMagic));
        for (const Saved &s : saved) {
            if (s.ok) {
                put_record(out, s.compute ? kRecordCompute : kRecordPipeline, s.payload);
            }
        }
        for (size_t i = 0; i < states.size(); i++) {
            if (used[i]) {
                put_record(out, kRecordState, states[i]);
            }
        }
        const std::string tmp = path + ".tmp";
        if (FILE *f = std::fopen(tmp.c_str(), "wb")) {
            const bool written = std::fwrite(out.data(), 1, out.size(), f) == out.size();
            if (std::fclose(f) == 0 && written) {
                std::rename(tmp.c_str(), path.c_str());
            }
        }
    }
    auto cache = std::make_shared<DiskCache>();
    cache->pipelines = std::move(ids);
    cache->records = std::move(records);
    cache->file = std::fopen(path.c_str(), "ab");
    if (!cache->file) {
        core_.log_once("gpu: shader: disk cache %s cannot be written", path.c_str());
    } else if (std::fseek(cache->file, 0, SEEK_END) == 0 && std::ftell(cache->file) == 0) {
        std::fwrite(kDiskMagic, 1, sizeof(kDiskMagic), cache->file);
        std::fflush(cache->file);
    }
    const auto end = std::chrono::steady_clock::now();
    core_.log_once("gpu: shader: disk cache %s: %zu pipelines and %zu compute programs translated (%zu left out) in "
                   "%.1f s, %zu of %zu pipeline states made in %.1f s",
                   path.c_str(), pipelines.size(), computes.size(), dropped,
                   std::chrono::duration<double>(translated - start).count(), made, states.size(),
                   std::chrono::duration<double>(end - translated).count());
    return cache;
}

void ShaderCache::dump(uint64_t key, const GraphicsPipeline &pipeline) const
{
    static const char *const kNames[kNumHostStages] = { "vert", "tesc", "tese", "geom", "frag" };
    for (uint32_t s = 0; s < kNumHostStages; s++) {
        if (!pipeline.present[s]) {
            continue;
        }
        char name[64];
        snprintf(name, sizeof(name), "/%016" PRIx64 ".%s", key, kNames[s]);
        std::ofstream(dump_dir_ + name) << pipeline.msl[s];
    }
}

void ShaderCache::dump(uint64_t key, const ComputePipeline &pipeline) const
{
    char name[64];
    snprintf(name, sizeof(name), "/%016" PRIx64 ".comp", key);
    std::ofstream(dump_dir_ + name) << pipeline.code;
}

std::vector<uint32_t> pipeline_registers()
{
    std::vector<uint32_t> r = translation_registers();
    r.push_back(kProgramRegion);
    r.push_back(kProgramRegion + 1);
    return r;
}

} // namespace tegra_gpu
