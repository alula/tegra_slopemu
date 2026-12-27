// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <format>
#include <map>
#include <string>
#include <unordered_map>
#include <string_view>
#include <utility>
#include <vector>

#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/backend/msl/emit_msl.h"
#include "shader_recompiler/backend/msl/msl_var_alloc.h"
#include "shader_recompiler/stage.h"
#include "shader_recompiler/shader_info.h"

namespace Shader {
struct Info;
struct RuntimeInfo;
} // namespace Shader

namespace Shader::Backend {
struct Bindings;
}

namespace Shader::IR {
class Inst;
struct Program;
} // namespace Shader::IR

namespace Shader::Backend::MSL {

struct TextureImageDefinition {
    u32 binding;
    u32 count;
    bool is_depth{};
    /* (swvm) A texture's coverage texture (kCoverageTextureBase), -1 if none; its border colour. */
    int coverage = -1;
    std::array<f32, 4> border{};
    u32 compare_func{}; /* (swvm) of a depth-comparing one (TextureDescriptor::compare_func) */
    DepthCompare depth_compare{}; /* (swvm) TextureDescriptor's */
    u32 srgb_mask{};              /* (swvm) TextureDescriptor's */
    u32 levels{};                 /* (swvm) likewise */
    std::vector<std::array<u32, 2>> element_reads{}; /* (swvm) likewise */
    /* (swvm) Its coverage texture(s), by name; an array of them has its borders in tables (swvm_border<coverage>,
     * swvm_cmpf<coverage>), indexed as the textures. */
    std::string cov;
    u32 components{}; /* (swvm) TextureDescriptor's */

    /* (swvm) Whether it is an array of textures of different components, declared one by one (tex<binding + k>). */
    [[nodiscard]] bool Mixed() const {
        return ComponentsDiffer(components, count);
    }
};

/*
 * (swvm) The component type of an image: of the format it is accessed as. Typed accesses' (SULD.D, SUST.D and the
 * atomics) are integers of their size; formatted ones' (Typeless), the texels' own (the texture header's).
 */
inline std::string_view MslImageComponent(ImageFormat format, bool is_integer, bool is_signed) {
    switch (format) {
    case ImageFormat::Typeless:
        return !is_integer ? "float" : is_signed ? "int" : "uint";
    case ImageFormat::R8_SINT:
    case ImageFormat::R16_SINT:
        return "int";
    default:
        return "uint";
    }
}

/// (swvm) How @inst rounds, as soft_float.inc numbers it: 0 to nearest, or not said
[[nodiscard]] inline u32 RoundingMode(const IR::Inst& inst) {
    const auto rounding{inst.Flags<IR::FpControl>().rounding};
    return rounding == IR::FpRounding::DontCare ? 0 : static_cast<u32>(rounding) - static_cast<u32>(IR::FpRounding::RN);
}

[[nodiscard]] inline bool FlushesDenormals(const IR::Inst& inst) {
    const auto mode{inst.Flags<IR::FpControl>().fmz_mode};
    return mode == IR::FmzMode::FTZ || mode == IR::FmzMode::FMZ;
}

class EmitContext {
public:
    explicit EmitContext(IR::Program& program, Bindings& bindings, const RuntimeInfo& runtime_info_, VertexCapture capture_ = VertexCapture::kNone);

    template <MslVarType type, typename... Args>
    void Add(const char* format_str, IR::Inst& inst, Args&&... args) {
        const auto var_def{var_alloc.AddDefine(inst, type)};
        if (var_def.empty()) {
            code += std::vformat(format_str + 3, std::make_format_args(args...));
        } else {
            code += std::vformat(format_str, std::make_format_args(var_def, args...));
        }
        code += '\n';
    }

    template <typename... Args>
    void AddU1(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::U1>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddF16x2(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::F16x2>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddU32(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::U32>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddF32(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::F32>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddU64(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::U64>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddF64(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::F64>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddU32x2(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::U32x2>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddF32x2(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::F32x2>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddU32x3(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::U32x3>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddF32x3(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::F32x3>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddU32x4(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::U32x4>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddF32x4(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::F32x4>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddPrecF32(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::PrecF32>(format_str, inst, args...);
    }

    template <typename... Args>
    void AddPrecF64(const char* format_str, IR::Inst& inst, Args&&... args) {
        Add<MslVarType::PrecF64>(format_str, inst, args...);
    }

    template <typename... Args>
    void Add(const char* format_str, Args&&... args) {
        code += std::vformat(format_str, std::make_format_args(args...));
        code += '\n';
    }

    std::string BuildEntrySignature(u32 shared_memory_size) const;
    std::string BuildReturnStatement() const;
    /*
     * (swvm) The vertex function that draws vertices laid out as @l (kGsPassthroughFunction): a geometry program's
     * output, or what the renderer makes of a vertex program's capture.
     */
    std::string BuildGsPassthrough(const CaptureLayout& l) const;
    /// (swvm) The color outputs that are what their targets get (BuildLogicOp and the blending's): not a second source
    std::array<bool, 8> TargetOutputs() const;
    std::string BuildLogicOp() const;
    std::string BuildUnormStore() const;
    std::string BuildBlendUcode() const;
    std::string BuildShaderBlend() const;
    std::string BuildLayerCull(std::string_view out, std::string_view layer) const;
    std::string BuildPredicateCull(std::string_view out) const;
    /* (swvm) Of a tessellation control program: the kernel kTessFactorsFunction. */
    std::string BuildTessFactors() const;
    /* (swvm) Of a tessellation program: input control point @vertex's slot (from a variable or the vertex 0). */
    std::string TessInputSlot(std::string_view vertex) const;

    std::string header;
    std::string code;
    VarAlloc var_alloc;
    const Info& info;
    /*
     * (swvm) Whether the depth and stencil tests made before the fragment program would leave all as it is: it
     * writes neither depth, coverage nor memory and discards nothing. The hardware tests early then, not running it
     * for the fragments that fail (PS_INVOCATIONS).
     */
    bool EarlyTestsUnchanged() const;
    /// (swvm) What is not the program's own code may leave a fragment, or samples of it, out
    [[nodiscard]] bool StateLeavesPixelsOut() const;
    /// (swvm) That, the program itself (KIL) or alpha to coverage may
    [[nodiscard]] bool LeavesPixelsOut() const;
    /// (swvm) What is not the program's own code may leave a fragment out or set its depth after it has run
    [[nodiscard]] bool StateDiscards() const;
    /// (swvm) The statement that kills the fragment, whatever it computed. A program that always kills, Metal does not
    /// run where the depth test fails, stores and all; the console does. So of one that stores, always, but in a way
    /// Metal cannot tell.
    [[nodiscard]] std::string_view Discard() const;
    /// (swvm) It writes a buffer or an image
    [[nodiscard]] bool StoresToMemory() const;
    /// (swvm) What color output @index is declared as (target 0's, if it is the second source)
    [[nodiscard]] AttributeType OutputType(u32 index) const;
    const RuntimeInfo& runtime_info;

    Stage stage{};
    std::string_view stage_name = "invalid";

    std::vector<TextureImageDefinition> texture_buffers;
    std::vector<TextureImageDefinition> image_buffers;
    std::vector<TextureImageDefinition> textures;
    /* (swvm) The samplers are read from the table at kSamplerTableIndex (swvm_samplers.s[slot]), not bound. */
    bool sampler_table{};
    bool coverage_table{}; /* (swvm) CoverageTable */
    std::vector<TextureImageDefinition> images;

    /* Per-stage parameter declarations collected for main0(...). */
    std::vector<std::string> entry_params;
    /* Mapping from Maxwell cbuf index -> local parameter name. */
    std::array<std::string, 18> cbuf_names{};
    /* Local SSBO parameter names. */
    std::vector<std::string> ssbo_names;

    u32 num_safety_loop_vars{};
    /* (swvm) A phi's own variable and the one its predecessors write; the copies of the block being emitted. */
    struct PhiVar {
        std::string name, next;
    };
    std::map<const IR::Inst*, PhiVar> phis;
    std::unordered_map<const IR::Inst*, IR::Inst*> passed_on_phis; /* (PassedOnPhis) */
    std::string phi_declarations; /* (in the order they were met: the text must not depend on addresses) */
    std::string phi_copies;
    void TakePhis() {
        code += std::exchange(phi_copies, {});
    }
    bool uses_cc_carry{};
    VertexCapture capture{}; /* (swvm) of a vertex program */
    /* (swvm) Vertex inputs fetched as raw integers: stage_in made from stage_in_raw by this, in the prologue. */
    bool stage_in_unpacked{};
    std::string stage_in_unpack;
    /*
     * (swvm) Of a geometry program: how the vertices it reads are laid out (the vertex program's stores), and those
     * it writes (its own); the most vertices it emits, of its output topology, how many it takes in, and how many
     * output indices each invocation of it has. (gs_in_layout also of the tessellation programs' input control
     * points.)
     */
    CaptureLayout gs_in_layout{VaryingState{}, false};
    CaptureLayout gs_out_layout{VaryingState{}, true};
    u32 gs_max_vertices{};
    u32 gs_output_primitive_vertices{};
    u32 gs_input_vertices{};
    u32 gs_invocations{};
    u32 gs_indices{};
    bool gs_streams{}; /* (swvm) UsesGeometryStreams */
    /* (swvm) Shared memory in device memory (kMaxThreadgroupMemory); the workgroup's size. */
    bool large_shared{};
    u32 local_words{}; /* (swvm) the size of lmem */
    bool fences_device{}; /* (swvm) the program has a MEMBAR for the device's memory */
    bool reduces_barriers{}; /* (swvm) it counts in them, or reads the result */
    bool reads_clock{};
    bool reads_coverage{};
    bool reads_centroid{};
    bool places_samples{};
    bool queries_lod{};
    bool rounded_products{};         /* (swvm) FMUL not to nearest */
    bool soft_floats{};              /* (swvm) doubles, or other singles not to nearest */
    bool places_inputs{}; /* (swvm) it needs swvm_ipa_at and the like */
    std::array<bool, 32> pulled_inputs{}; /* (swvm) a fragment program's read at places of the pixel */
    bool storage_table{}; /* (swvm) StorageTable */
    std::array<u32, 3> workgroup_size{};
    /*
     * (swvm) Of a tessellation control program: how its output control points are laid out (its stores) and how
     * many it has (a thread each). Of an evaluation program: whether its domain is quads (else triangles).
     */
    CaptureLayout tess_out_layout{VaryingState{}, false};
    u32 tess_output_vertices{};
    bool tess_quads{};
    bool has_stage_in{};
    bool has_stage_out{};
    std::array<bool, 32> generic_inputs{};
    std::array<bool, 32> generic_outputs{};
    std::array<bool, 8> frag_colors{};
    /// (swvm) Color output 1 is target 0's second source (RuntimeInfo::dual_source_blend)
    bool second_source{};
    /// (swvm) Color outputs with what their target holds as an input (swvm_kept_target)
    std::array<bool, 8> keeps_target{};
    bool stores_frag_depth{};
    bool stores_sample_mask{};
    bool stores_point_size{};
    bool stores_clip_distance{};
    u32 num_clip_distances{};

private:
    void DefineHelperFunctions();
    void SetupStageIO();
    void SetupConstantBuffers(Bindings& bindings);
    void SetupStorageBuffers(Bindings& bindings);
    void SetupTextures(Bindings& bindings);
    void SetupImages(Bindings& bindings);
};

} // namespace Shader::Backend::MSL
