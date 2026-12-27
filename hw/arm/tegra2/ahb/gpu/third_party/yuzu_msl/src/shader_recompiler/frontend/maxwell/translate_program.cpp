// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bitset>
#include <memory>
#include <vector>
#include <queue>
#include <set>

#include "common/div_ceil.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/post_order.h"
#include "shader_recompiler/frontend/maxwell/structured_control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate/translate.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Maxwell {
namespace {
IR::BlockList GenerateBlocks(const IR::AbstractSyntaxList& syntax_list) {
    size_t num_syntax_blocks{};
    for (const auto& node : syntax_list) {
        if (node.type == IR::AbstractSyntaxNode::Type::Block) {
            ++num_syntax_blocks;
        }
    }
    IR::BlockList blocks;
    blocks.reserve(num_syntax_blocks);
    u32 order_index{};
    for (const auto& node : syntax_list) {
        if (node.type == IR::AbstractSyntaxNode::Type::Block) {
            blocks.push_back(node.data.block);
            blocks.back()->SetOrder(order_index++);
        }
    }
    return blocks;
}

/// (swvm) Unreachable code, what follows the call of a function that always exits, taken out of @program: the passes
/// replace instructions only in the blocks reached, and the emitter goes through all.
void RemoveUnreachableCode(IR::Program& program) {
    const std::set<IR::Block*> reached(program.post_order_blocks.begin(), program.post_order_blocks.end());
    const auto is_unreachable{[&](const IR::Block* block) { return !reached.contains(const_cast<IR::Block*>(block)); }};
    if (std::ranges::none_of(program.blocks, [&](IR::Block* block) {
            return is_unreachable(block) && !block->Instructions().empty();
        })) {
        return;
    }
    // The condition of a node is made in the block before it
    bool unreachable{false};
    const IR::U1 never{IR::Value{false}};
    for (IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Block: {
            IR::Block& block{*node.data.block};
            unreachable = is_unreachable(&block);
            if (unreachable) {
                for (auto inst = block.rbegin(); inst != block.rend(); ++inst) {
                    inst->Invalidate();
                }
                block.Instructions().clear();
            } else {
                block.RemovePredecessors(is_unreachable);
            }
            break;
        }
        case IR::AbstractSyntaxNode::Type::If:
            if (unreachable) {
                node.data.if_node.cond = never;
            }
            break;
        case IR::AbstractSyntaxNode::Type::Repeat:
            if (unreachable) {
                node.data.repeat.cond = never;
            }
            break;
        case IR::AbstractSyntaxNode::Type::Break:
            if (unreachable) {
                node.data.break_node.cond = never;
            }
            break;
        default:
            break;
        }
    }
    std::erase_if(program.blocks, is_unreachable);
}

void RemoveUnreachableBlocks(IR::Program& program) {
    // Some blocks might be unreachable if a function call exists unconditionally
    // If this happens the number of blocks and post order blocks will mismatch
    if (program.blocks.size() == program.post_order_blocks.size()) {
        return;
    }
    const auto begin{program.blocks.begin() + 1};
    const auto end{program.blocks.end()};
    const auto pred{[](IR::Block* block) { return block->ImmPredecessors().empty(); }};
    program.blocks.erase(std::remove_if(begin, end, pred), end);
}

void CollectInterpolationInfo(Environment& env, IR::Program& program) {
    if (program.stage != Stage::Fragment) {
        return;
    }
    const ProgramHeader& sph{env.SPH()};
    for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
        std::optional<PixelImap> imap;
        for (const PixelImap value : sph.ps.GenericInputMap(static_cast<u32>(index))) {
            if (value == PixelImap::Unused) {
                continue;
            }
            if (imap && imap != value) {
                throw NotImplementedException("Per component interpolation");
            }
            imap = value;
        }
        if (!imap) {
            continue;
        }
        program.info.interpolation[index] = [&] {
            switch (*imap) {
            case PixelImap::Unused:
            case PixelImap::Perspective:
                return Interpolation::Smooth;
            case PixelImap::Constant:
                return Interpolation::Flat;
            case PixelImap::ScreenLinear:
                return Interpolation::NoPerspective;
            }
            throw NotImplementedException("Unknown interpolation {}", *imap);
        }();
    }
    // (swvm) The fixed-function inputs' (ConvertLegacyToGeneric gives them generics): each vector's first used
    // component's mode.
    const auto mode = [](u32 bits) {
        for (u32 c = 0; c < 4; ++c) {
            switch ((bits >> (2 * c)) & 3) {
            case 1:
                return Interpolation::Flat;
            case 3:
                return Interpolation::NoPerspective;
            case 2:
                return Interpolation::Smooth;
            default:
                break;
            }
        }
        return Interpolation::Smooth;
    };
    program.info.legacy_declared = ((sph.ps.imap_color & 0xff) ? 1u : 0u) | ((sph.ps.imap_color >> 8) ? 2u : 0u);
    for (u32 i = 0; i < 10; ++i) {
        program.info.legacy_declared |= sph.ps.imap_fixed_fnc_texture[i] ? 4u << i : 0u;
    }
    program.info.legacy_interpolation[0] = mode(sph.ps.imap_color & 0xff);
    program.info.legacy_interpolation[1] = mode(sph.ps.imap_color >> 8);
    for (u32 i = 0; i < 10; ++i) {
        program.info.legacy_interpolation[2 + i] = mode(sph.ps.imap_fixed_fnc_texture[i]);
    }
}

void AddNVNStorageBuffers(IR::Program& program) {
    if (!program.info.uses_global_memory) {
        return;
    }
    const u32 driver_cbuf{0};
    const u32 descriptor_size{0x10};
    const u32 num_buffers{16};
    const u32 base{[&] {
        switch (program.stage) {
        case Stage::VertexA:
        case Stage::VertexB:
            return 0x110u;
        case Stage::TessellationControl:
            return 0x210u;
        case Stage::TessellationEval:
            return 0x310u;
        case Stage::Geometry:
            return 0x410u;
        case Stage::Fragment:
            return 0x510u;
        case Stage::Compute:
            return 0x310u;
        }
        throw InvalidArgument("Invalid stage {}", program.stage);
    }()};
    auto& descs{program.info.storage_buffers_descriptors};
    for (u32 index = 0; index < num_buffers; ++index) {
        if (!program.info.nvn_buffer_used[index]) {
            continue;
        }
        const u32 offset{base + index * descriptor_size};
        const auto it{std::ranges::find(descs, offset, &StorageBufferDescriptor::cbuf_offset)};
        if (it != descs.end()) {
            it->is_written |= program.info.stores_global_memory;
            continue;
        }
        descs.push_back({
            .cbuf_index = driver_cbuf,
            .cbuf_offset = offset,
            .count = 1,
            .is_written = program.info.stores_global_memory,
        });
    }
    /*
     * (swvm) The backend finds the buffer an address is in at run time, from the descriptors in the driver's
     * constant buffer: bound, as far as they go.
     */
    auto& info{program.info};
    if (!(info.constant_buffer_mask & (1u << driver_cbuf))) {
        info.constant_buffer_mask |= 1u << driver_cbuf;
        auto& cbufs{info.constant_buffer_descriptors};
        cbufs.insert(std::ranges::lower_bound(cbufs, driver_cbuf, {}, &ConstantBufferDescriptor::index),
                     ConstantBufferDescriptor{.index = driver_cbuf, .count = 1});
    }
    info.constant_buffer_used_sizes[driver_cbuf] =
        std::max(info.constant_buffer_used_sizes[driver_cbuf], base + num_buffers * descriptor_size);
}

bool IsLegacyAttribute(IR::Attribute attribute) {
    return (attribute >= IR::Attribute::ColorFrontDiffuseR &&
            attribute <= IR::Attribute::ColorBackSpecularA) ||
           attribute == IR::Attribute::FogCoordinate ||
           (attribute >= IR::Attribute::FixedFncTexture0S &&
            attribute <= IR::Attribute::FixedFncTexture9Q);
}

/// (swvm) Of the input Arg(0) says
bool ReadsInput(const IR::Inst& inst) {
    return inst.GetOpcode() == IR::Opcode::GetAttribute || inst.GetOpcode() == IR::Opcode::GetAttributeAt;
}

std::map<IR::Attribute, IR::Attribute> GenerateLegacyToGenericMappings(
    const VaryingState& state, std::queue<IR::Attribute> unused_generics,
    const std::map<IR::Attribute, IR::Attribute>& previous_stage_mapping) {
    std::map<IR::Attribute, IR::Attribute> mapping;
    auto update_mapping = [&mapping, &unused_generics, previous_stage_mapping](IR::Attribute attr,
                                                                               size_t count) {
        if (previous_stage_mapping.find(attr) != previous_stage_mapping.end()) {
            for (size_t i = 0; i < count; ++i) {
                mapping.insert({attr + i, previous_stage_mapping.at(attr + i)});
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                mapping.insert({attr + i, unused_generics.front() + i});
            }
            unused_generics.pop();
        }
    };
    for (size_t index = 0; index < 4; ++index) {
        auto attr = IR::Attribute::ColorFrontDiffuseR + index * 4;
        if (state.AnyComponent(attr)) {
            update_mapping(attr, 4);
        }
    }
    if (state[IR::Attribute::FogCoordinate]) {
        update_mapping(IR::Attribute::FogCoordinate, 1);
    }
    for (size_t index = 0; index < IR::NUM_FIXEDFNCTEXTURE; ++index) {
        auto attr = IR::Attribute::FixedFncTexture0S + index * 4;
        if (state.AnyComponent(attr)) {
            update_mapping(attr, 4);
        }
    }
    return mapping;
}

void EmitGeometryPassthrough(IR::IREmitter& ir, const IR::Program& program,
                             const Shader::VaryingState& passthrough_mask,
                             bool passthrough_position) {
    for (u32 i = 0; i < program.output_vertices; i++) {
        // Assign generics from input
        for (u32 j = 0; j < 32; j++) {
            if (!passthrough_mask.Generic(j)) {
                continue;
            }

            const IR::Attribute attr = IR::Attribute::Generic0X + (j * 4);
            ir.SetAttribute(attr + 0, ir.GetAttribute(attr + 0, ir.Imm32(i)), ir.Imm32(0));
            ir.SetAttribute(attr + 1, ir.GetAttribute(attr + 1, ir.Imm32(i)), ir.Imm32(0));
            ir.SetAttribute(attr + 2, ir.GetAttribute(attr + 2, ir.Imm32(i)), ir.Imm32(0));
            ir.SetAttribute(attr + 3, ir.GetAttribute(attr + 3, ir.Imm32(i)), ir.Imm32(0));
        }

        if (passthrough_position) {
            // Assign position from input
            const IR::Attribute attr = IR::Attribute::PositionX;
            ir.SetAttribute(attr + 0, ir.GetAttribute(attr + 0, ir.Imm32(i)), ir.Imm32(0));
            ir.SetAttribute(attr + 1, ir.GetAttribute(attr + 1, ir.Imm32(i)), ir.Imm32(0));
            ir.SetAttribute(attr + 2, ir.GetAttribute(attr + 2, ir.Imm32(i)), ir.Imm32(0));
            ir.SetAttribute(attr + 3, ir.GetAttribute(attr + 3, ir.Imm32(i)), ir.Imm32(0));
        }

        // Emit vertex
        ir.EmitVertex(ir.Imm32(0));
    }
    ir.EndPrimitive(ir.Imm32(0));
}

u32 GetOutputTopologyVertices(OutputTopology output_topology) {
    switch (output_topology) {
    case OutputTopology::PointList:
        return 1;
    case OutputTopology::LineStrip:
        return 2;
    default:
        return 3;
    }
}

void LowerGeometryPassthrough(const IR::Program& program) {
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::Epilogue) {
                IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
                EmitGeometryPassthrough(
                    ir, program, program.info.passthrough,
                    program.info.passthrough.AnyComponent(IR::Attribute::PositionX));
            }
        }
    }
}

} // Anonymous namespace

IR::Program TranslateProgram(ObjectPool<IR::Inst>& inst_pool, ObjectPool<IR::Block>& block_pool,
                             Environment& env, Flow::CFG& cfg) {
    IR::Program program;
    program.syntax_list = BuildASL(inst_pool, block_pool, env, cfg);
    program.blocks = GenerateBlocks(program.syntax_list);
    program.post_order_blocks = PostOrder(program.syntax_list.front());
    program.stage = env.ShaderStage();
    program.local_memory_size = env.LocalMemorySize();
    switch (program.stage) {
    case Stage::TessellationControl: {
        const ProgramHeader& sph{env.SPH()};
        program.invocations = sph.common2.threads_per_input_primitive;
        break;
    }
    case Stage::Geometry: {
        const ProgramHeader& sph{env.SPH()};
        program.output_topology = sph.common3.output_topology;
        program.output_vertices = sph.common4.max_output_vertices;
        program.invocations = sph.common2.threads_per_input_primitive;
        program.is_geometry_passthrough = sph.common0.geometry_passthrough != 0;
        if (program.is_geometry_passthrough) {
            const auto& mask{env.GpPassthroughMask()};
            for (size_t i = 0; i < mask.size() * 32; ++i) {
                program.info.passthrough.mask[i] = ((mask[i / 32] >> (i % 32)) & 1) == 0;
            }

            program.output_vertices = GetOutputTopologyVertices(program.output_topology);
            LowerGeometryPassthrough(program);
        }
        break;
    }
    case Stage::Compute:
        program.workgroup_size = env.WorkgroupSize();
        program.shared_memory_size = env.SharedMemorySize();
        break;
    default:
        break;
    }
    RemoveUnreachableCode(program);
    RemoveUnreachableBlocks(program);

    // Replace instructions before the SSA rewrite
    Optimization::LowerFp16ToFp32(program);
    Optimization::SsaRewritePass(program);

    Optimization::ConstantPropagationPass(env, program);

    Optimization::PositionPass(env, program);

    Optimization::GlobalMemoryToStorageBufferPass(program);
    Optimization::TexturePass(env, program);

    Optimization::PhiCopyPass(program);
    Optimization::DeadCodeEliminationPass(program);
    Optimization::ZeroProductPass(program);
    Optimization::CollectShaderInfoPass(env, program);
    Optimization::VendorWorkaroundPass(program);

    CollectInterpolationInfo(env, program);
    if (program.stage != Stage::Fragment && program.stage != Stage::Compute) {
        // (swvm) The fixed-function outputs the header declares (Info::legacy_declared).
        const ProgramHeader& sph{env.SPH()};
        program.info.legacy_declared = ((sph.vtg.omap_color & 0xf) ? 1u : 0u) | ((sph.vtg.omap_color & 0xf0) ? 2u : 0u);
        for (u32 i = 0; i < 10; ++i) {
            program.info.legacy_declared |= ((sph.vtg.omap_fixed_fnc_texture[i / 2] >> (4 * (i % 2))) & 0xf) ? 4u << i : 0u;
        }
    }
    AddNVNStorageBuffers(program);
    return program;
}

/*
 * (swvm) As Ryujinx's (TranslatorContext.Combine): the generic attributes VertexA writes are not outputs but what
 * VertexB reads of them (the other inputs it reads are the vertex's attributes). Here they are kept in local memory
 * past both programs' own, at @base (in words), set to 0 first. Returns the components VertexA writes. (Indexed
 * stores and loads of them are not passed: VertexA's are outputs, VertexB's read the vertex's attributes.)
 */
static std::bitset<IR::NUM_GENERICS * 4> PassGenericsAToB(IR::Program& vertex_a, IR::Program& vertex_b, u32 base) {
    std::bitset<IR::NUM_GENERICS * 4> written;
    for (size_t i = 0; i < written.size(); ++i) {
        written[i] = vertex_a.info.stores.mask[static_cast<size_t>(IR::Attribute::Generic0X) + i];
    }
    const auto component = [](IR::Attribute attr) {
        return static_cast<u32>(attr) - static_cast<u32>(IR::Attribute::Generic0X);
    };
    for (IR::Block* const block : vertex_a.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::Prologue) {
                IR::IREmitter ir{*block, ++IR::Block::InstructionList::s_iterator_to(inst)};
                for (size_t i = 0; i < written.size(); ++i) {
                    if (written[i]) {
                        ir.WriteLocal(ir.Imm32(base + static_cast<u32>(i)), ir.Imm32(0u));
                    }
                }
            } else if (inst.GetOpcode() == IR::Opcode::SetAttribute && IR::IsGeneric(inst.Arg(0).Attribute())) {
                IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
                const IR::F32 value{inst.Arg(1)};
                ir.WriteLocal(ir.Imm32(base + component(inst.Arg(0).Attribute())), ir.BitCast<IR::U32>(value));
                inst.Invalidate();
            }
        }
    }
    for (IR::Block* const block : vertex_b.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() != IR::Opcode::GetAttribute || !IR::IsGeneric(inst.Arg(0).Attribute()) ||
                !written[component(inst.Arg(0).Attribute())]) {
                continue;
            }
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            const IR::U32 word{ir.LoadLocal(ir.Imm32(base + component(inst.Arg(0).Attribute())))};
            inst.ReplaceUsesWith(ir.BitCast<IR::F32>(word));
        }
    }
    return written;
}

IR::Program MergeDualVertexPrograms(IR::Program& vertex_a, IR::Program& vertex_b,
                                    Environment& env_vertex_b) {
    IR::Program result{};
    /* (swvm) VertexA's generics passed to VertexB in local memory (PassGenericsAToB), not written out. */
    const u32 local_base = Common::DivCeil(std::max(vertex_a.local_memory_size, vertex_b.local_memory_size), 4u);
    const auto passed = PassGenericsAToB(vertex_a, vertex_b, local_base);
    Optimization::VertexATransformPass(vertex_a);
    Optimization::VertexBTransformPass(vertex_b);
    for (const auto& term : vertex_a.syntax_list) {
        if (term.type != IR::AbstractSyntaxNode::Type::Return) {
            result.syntax_list.push_back(term);
        }
    }
    result.syntax_list.insert(result.syntax_list.end(), vertex_b.syntax_list.begin(),
                              vertex_b.syntax_list.end());
    result.blocks = GenerateBlocks(result.syntax_list);
    result.post_order_blocks = vertex_b.post_order_blocks;
    for (const auto& block : vertex_a.post_order_blocks) {
        result.post_order_blocks.push_back(block);
    }
    result.stage = Stage::VertexB;
    result.info = vertex_a.info;
    result.local_memory_size = (local_base + static_cast<u32>(passed.size())) * 4;
    for (size_t i = 0; i < passed.size(); ++i) {
        const size_t attr = static_cast<size_t>(IR::Attribute::Generic0X) + i;
        result.info.stores.mask[attr] = false;
        result.info.loads.mask[attr] =
            vertex_a.info.loads.mask[attr] || (vertex_b.info.loads.mask[attr] && !passed[i]);
        vertex_b.info.loads.mask[attr] = false;
    }
    result.info.loads.mask |= vertex_b.info.loads.mask;
    result.info.stores.mask |= vertex_b.info.stores.mask;

    Optimization::JoinTextureInfo(result.info, vertex_b.info);
    Optimization::JoinStorageInfo(result.info, vertex_b.info);
    Optimization::DeadCodeEliminationPass(result);
    Optimization::CollectShaderInfoPass(env_vertex_b, result);
    return result;
}

void ConvertLegacyToGeneric(IR::Program& program, const Shader::RuntimeInfo& runtime_info) {
    auto& stores = program.info.stores;
    if (stores.Legacy()) {
        std::queue<IR::Attribute> unused_output_generics{};
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            if (!stores.Generic(index)) {
                unused_output_generics.push(IR::Attribute::Generic0X + index * 4);
            }
        }
        program.info.legacy_stores_mapping =
            GenerateLegacyToGenericMappings(stores, unused_output_generics, {});
        for (IR::Block* const block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                switch (inst.GetOpcode()) {
                case IR::Opcode::SetAttribute: {
                    const auto attr = inst.Arg(0).Attribute();
                    if (IsLegacyAttribute(attr)) {
                        stores.Set(program.info.legacy_stores_mapping[attr], true);
                        inst.SetArg(0, Shader::IR::Value(program.info.legacy_stores_mapping[attr]));
                    }
                    break;
                }
                default:
                    break;
                }
            }
        }
    }

    auto& loads = program.info.loads;
    /* (swvm) Point sprites' generated texture coordinates: their s and t the point coordinate's. */
    for (u32 i = 0; i < 10 && program.stage == Stage::Fragment; ++i) {
        if (!(runtime_info.point_coord_generate & (1u << i))) {
            continue;
        }
        const auto s = IR::Attribute::FixedFncTexture0S + i * 4;
        for (IR::Block* const block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                if (ReadsInput(inst) &&
                    (inst.Arg(0).Attribute() == s || inst.Arg(0).Attribute() == s + 1)) {
                    const bool t = inst.Arg(0).Attribute() == s + 1;
                    inst.SetArg(0, Shader::IR::Value(t ? IR::Attribute::PointSpriteT : IR::Attribute::PointSpriteS));
                    loads.Set(t ? IR::Attribute::PointSpriteT : IR::Attribute::PointSpriteS, true);
                }
            }
        }
        loads.Set(s, false);
        loads.Set(s + 1, false);
    }
    /*
     * (swvm) Fixed-function inputs no previous stage writes: SET_ATTRIBUTE_DEFAULT's values (measured, raster_probe
     * texcoord_detail, texcoord_more; RuntimeInfo::attribute_default).
     */
    for (IR::Block* const block : program.post_order_blocks) {
        if (program.stage != Stage::Fragment) {
            break;
        }
        for (IR::Inst& inst : block->Instructions()) {
            if (!ReadsInput(inst)) {
                continue;
            }
            const auto attr = inst.Arg(0).Attribute();
            if (!IsLegacyAttribute(attr)) {
                continue;
            }
            // Its vector's Info::legacy_declared bit: an input the fragment header does not declare reads 0, as an
            // output the previous stage's declares and does not write.
            const u32 a = static_cast<u32>(attr);
            const u32 bit = attr >= IR::Attribute::FixedFncTexture0S && attr <= IR::Attribute::FixedFncTexture9Q
                                ? 4u << ((a - static_cast<u32>(IR::Attribute::FixedFncTexture0S)) / 4)
                            : attr >= IR::Attribute::ColorFrontDiffuseR && attr <= IR::Attribute::ColorFrontSpecularA
                                ? 1u << ((a - static_cast<u32>(IR::Attribute::ColorFrontDiffuseR)) / 4)
                                : 0u;
            const bool undeclared = bit && !(program.info.legacy_declared & bit);
            if (!undeclared && runtime_info.previous_stage_stores[attr]) {
                continue;
            }
            const u32 d = runtime_info.attribute_default;
            const bool w = (a & 3) == 3;
            f32 value = 0.0f;
            if (undeclared || (runtime_info.previous_stage_legacy_declared & bit)) {
                value = 0.0f;
            } else if (attr >= IR::Attribute::FixedFncTexture0S && attr <= IR::Attribute::FixedFncTexture9Q) {
                value = w && (d & 8) ? 1.0f : 0.0f;
            } else if (attr >= IR::Attribute::ColorFrontDiffuseR && attr <= IR::Attribute::ColorFrontDiffuseA) {
                value = (d & 1) || w ? 1.0f : 0.0f;
            } else if (attr >= IR::Attribute::ColorFrontSpecularR && attr <= IR::Attribute::ColorFrontSpecularA) {
                value = w && (d & 2) ? 1.0f : 0.0f;
            }
            inst.ReplaceUsesWith(IR::Value{value});
            loads.Set(attr, false);
        }
    }
    if (loads.Legacy()) {
        std::queue<IR::Attribute> unused_input_generics{};
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            const AttributeType input_type{runtime_info.generic_input_types[index]};
            if (!runtime_info.previous_stage_stores.Generic(index) || !loads.Generic(index) ||
                input_type == AttributeType::Disabled) {
                unused_input_generics.push(IR::Attribute::Generic0X + index * 4);
            }
        }
        auto mappings = GenerateLegacyToGenericMappings(
            loads, unused_input_generics, runtime_info.previous_stage_legacy_stores_mapping);
        // (swvm) The generics as the fragment header interpolates the inputs they stand for (colours flat with
        // RuntimeInfo::flat_colors).
        for (const auto& [legacy, generic] : mappings) {
            if (program.stage != Stage::Fragment || generic < IR::Attribute::Generic0X ||
                generic > IR::Attribute::Generic31W) {
                continue;
            }
            const size_t index = (static_cast<size_t>(generic) - static_cast<size_t>(IR::Attribute::Generic0X)) / 4;
            if (legacy >= IR::Attribute::ColorFrontDiffuseR && legacy <= IR::Attribute::ColorFrontSpecularA) {
                const bool specular = legacy >= IR::Attribute::ColorFrontSpecularR;
                program.info.interpolation[index] = runtime_info.flat_colors
                                                        ? Interpolation::Flat
                                                        : program.info.legacy_interpolation[specular ? 1 : 0];
            } else if (legacy >= IR::Attribute::FixedFncTexture0S && legacy <= IR::Attribute::FixedFncTexture9Q) {
                const size_t i = (static_cast<size_t>(legacy) - static_cast<size_t>(IR::Attribute::FixedFncTexture0S)) / 4;
                program.info.interpolation[index] = program.info.legacy_interpolation[2 + i];
            }
        }
        for (IR::Block* const block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                if (!ReadsInput(inst)) {
                    continue;
                }
                const auto attr = inst.Arg(0).Attribute();
                if (IsLegacyAttribute(attr)) {
                    loads.Set(mappings[attr], true);
                    inst.SetArg(0, Shader::IR::Value(mappings[attr]));
                }
            }
        }
    }
}

} // namespace Shader::Maxwell
