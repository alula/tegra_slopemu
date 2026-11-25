// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <format>
#include <string>
#include <tuple>
#include <type_traits>

#include "common/div_ceil.h"
#include "common/settings.h"
#include "shader_recompiler/backend/msl/emit_msl.h"
#include "shader_recompiler/backend/msl/emit_msl_instructions.h"
#include "shader_recompiler/backend/msl/msl_emit_context.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"

namespace Shader::Backend::MSL {
namespace {

template <class Func>
struct FuncTraits {};

template <class ReturnType_, class... Args>
struct FuncTraits<ReturnType_ (*)(Args...)> {
    using ReturnType = ReturnType_;
    static constexpr size_t NUM_ARGS = sizeof...(Args);
    template <size_t I>
    using ArgType = std::tuple_element_t<I, std::tuple<Args...>>;
};

template <typename ArgType>
auto Arg(EmitContext& ctx, const IR::Value& arg) {
    if constexpr (std::is_same_v<ArgType, std::string_view>) {
        return ctx.var_alloc.Consume(arg);
    } else if constexpr (std::is_same_v<ArgType, const IR::Value&>) {
        return arg;
    } else if constexpr (std::is_same_v<ArgType, u32>) {
        return arg.U32();
    } else if constexpr (std::is_same_v<ArgType, IR::Attribute>) {
        return arg.Attribute();
    } else if constexpr (std::is_same_v<ArgType, IR::Patch>) {
        return arg.Patch();
    } else if constexpr (std::is_same_v<ArgType, IR::Reg>) {
        return arg.Reg();
    }
}

template <auto func, bool is_first_arg_inst, size_t... I>
void Invoke(EmitContext& ctx, IR::Inst* inst, std::index_sequence<I...>) {
    using Traits = FuncTraits<decltype(func)>;
    if constexpr (is_first_arg_inst) {
        func(ctx, *inst, Arg<typename Traits::template ArgType<I + 2>>(ctx, inst->Arg(I))...);
    } else {
        func(ctx, Arg<typename Traits::template ArgType<I + 1>>(ctx, inst->Arg(I))...);
    }
}

template <auto func>
void Invoke(EmitContext& ctx, IR::Inst* inst) {
    using Traits = FuncTraits<decltype(func)>;
    static_assert(Traits::NUM_ARGS >= 1, "Insufficient arguments");
    if constexpr (Traits::NUM_ARGS == 1) {
        Invoke<func, false>(ctx, inst, std::make_index_sequence<0>{});
    } else {
        using FirstArgType = typename Traits::template ArgType<1>;
        static constexpr bool is_first_arg_inst = std::is_same_v<FirstArgType, IR::Inst&>;
        using Indices = std::make_index_sequence<Traits::NUM_ARGS - (is_first_arg_inst ? 2 : 1)>;
        Invoke<func, is_first_arg_inst>(ctx, inst, Indices{});
    }
}

void EmitInst(EmitContext& ctx, IR::Inst* inst) {
    switch (inst->GetOpcode()) {
#define OPCODE(name, result_type, ...)                                                             \
    case IR::Opcode::name:                                                                         \
        return Invoke<&Emit##name>(ctx, inst);
#include "shader_recompiler/frontend/ir/opcodes.inc"
#undef OPCODE
    }
    throw LogicError("Invalid opcode {}", inst->GetOpcode());
}

bool IsReference(IR::Inst& inst) {
    return inst.GetOpcode() == IR::Opcode::Reference;
}

void PrecolorInst(IR::Inst& phi) {
    const size_t num_args{phi.NumArgs()};
    for (size_t i = 0; i < num_args; ++i) {
        IR::Block& phi_block{*phi.PhiBlock(i)};
        auto it{std::find_if_not(phi_block.rbegin(), phi_block.rend(), IsReference).base()};
        IR::IREmitter ir{phi_block, it};
        const IR::Value arg{phi.Arg(i)};
        if (arg.IsImmediate()) {
            ir.PhiMove(phi, arg);
        } else {
            ir.PhiMove(phi, IR::Value{arg.InstRecursive()});
        }
    }
    for (size_t i = 0; i < num_args; ++i) {
        IR::IREmitter{*phi.PhiBlock(i)}.Reference(IR::Value{&phi});
    }
}

void Precolor(const IR::Program& program) {
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& phi : block->Instructions()) {
            if (!IR::IsPhi(phi)) {
                break;
            }
            PrecolorInst(phi);
        }
    }
}

void EmitCode(EmitContext& ctx, const IR::Program& program) {
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Block:
            for (IR::Inst& inst : node.data.block->Instructions()) {
                EmitInst(ctx, &inst);
            }
            break;
        case IR::AbstractSyntaxNode::Type::If:
            ctx.Add("if({}){{", ctx.var_alloc.Consume(node.data.if_node.cond));
            break;
        case IR::AbstractSyntaxNode::Type::EndIf:
            ctx.Add("}}");
            break;
        case IR::AbstractSyntaxNode::Type::Break:
            if (node.data.break_node.cond.IsImmediate()) {
                if (node.data.break_node.cond.U1()) {
                    ctx.Add("break;");
                }
            } else {
                ctx.Add("if({}){{break;}}", ctx.var_alloc.Consume(node.data.break_node.cond));
            }
            break;
        case IR::AbstractSyntaxNode::Type::Return:
        case IR::AbstractSyntaxNode::Type::Unreachable:
            ctx.Add("{}", ctx.BuildReturnStatement());
            break;
        case IR::AbstractSyntaxNode::Type::Loop:
            ctx.Add("for(;;){{");
            break;
        case IR::AbstractSyntaxNode::Type::Repeat:
            if (Settings::values.disable_shader_loop_safety_checks) {
                ctx.Add("if(!{}){{break;}}}}", ctx.var_alloc.Consume(node.data.repeat.cond));
            } else {
                ctx.Add("if(--loop{}<0 || !{}){{break;}}}}", ctx.num_safety_loop_vars++,
                        ctx.var_alloc.Consume(node.data.repeat.cond));
            }
            break;
        default:
            throw NotImplementedException("AbstractSyntaxNode Type {}", node.type);
        }
    }
}

void DefineVariables(const EmitContext& ctx, std::string& header) {
    for (u32 i = 0; i < static_cast<u32>(MslVarType::Void); ++i) {
        const auto type{static_cast<MslVarType>(i)};
        const auto& tracker{ctx.var_alloc.GetUseTracker(type)};
        const auto type_name{ctx.var_alloc.GetMslType(type)};
        if (tracker.uses_temp) {
            header += std::format("{} t{}={}(0);\n", type_name,
                                  ctx.var_alloc.Representation(0, type), type_name);
        }
        for (u32 index = 0; index < tracker.num_used; ++index) {
            header += std::format("{} {}={}(0);\n", type_name,
                                  ctx.var_alloc.Representation(index, type), type_name);
        }
    }
    for (u32 i = 0; i < ctx.num_safety_loop_vars; ++i) {
        header += std::format("int loop{}=0x2000;\n", i);
    }
}

std::string ZeroFlag(std::string_view expr) {
    return std::format("(({})==0u)", expr);
}

std::string SignFlag(std::string_view expr) {
    return std::format("(int({})<0)", expr);
}

} // namespace

// Control flow / SSA / Special
static void Alias(IR::Inst& inst, const IR::Value& value) {
    if (value.IsImmediate()) {
        return;
    }
    IR::Inst& value_inst{*value.InstRecursive()};
    value_inst.DestructiveAddUsage(inst.UseCount());
    value_inst.DestructiveRemoveUsage();
    inst.SetDefinition(value_inst.Definition<Id>());
}

void EmitPhi(EmitContext& ctx, IR::Inst& phi) {
    const size_t num_args{phi.NumArgs()};
    for (size_t i = 0; i < num_args; ++i) {
        ctx.var_alloc.Consume(phi.Arg(i));
    }
    if (!phi.Definition<Id>().is_valid) {
        ctx.var_alloc.PhiDefine(phi, phi.Type());
    }
}
void EmitVoid(EmitContext&) {}
void EmitIdentity(EmitContext&, IR::Inst& inst, const IR::Value& value) {
    Alias(inst, value);
}
void EmitConditionRef(EmitContext& ctx, IR::Inst& inst, const IR::Value& value) {
    inst.DestructiveAddUsage(1);
    const auto ret{ctx.var_alloc.Define(inst, MslVarType::U1)};
    const auto input{ctx.var_alloc.Consume(value)};
    if (ret != input) {
        ctx.Add("{}={};", ret, input);
    }
}
void EmitReference(EmitContext& ctx, const IR::Value& value) {
    (void)ctx.var_alloc.Consume(value);
}
void EmitPhiMove(EmitContext& ctx, const IR::Value& phi_value, const IR::Value& value) {
    IR::Inst& phi{*phi_value.InstRecursive()};
    const auto phi_type{phi.Type()};
    if (!phi.Definition<Id>().is_valid) {
        ctx.var_alloc.PhiDefine(phi, phi_type);
    }
    const auto phi_name = ctx.var_alloc.Consume(IR::Value{&phi});
    const auto val_name = ctx.var_alloc.Consume(value);
    if (phi_name != val_name) {
        ctx.Add("{}={};", phi_name, val_name);
    }
}
void EmitJoin(EmitContext&) { MslNotImplemented(); }
void EmitPrologue(EmitContext& ctx) {
    if (ctx.stage == Stage::VertexA || ctx.stage == Stage::VertexB) {
        ctx.Add("stage_out.gl_Position=float4(0.0f,0.0f,0.0f,1.0f);");
        for (u32 i = 0; i < 32; ++i) {
            if (ctx.generic_outputs[i]) {
                ctx.Add("stage_out.out_attr{}=float4(0.0f,0.0f,0.0f,1.0f);", i);
            }
        }
    } else if (ctx.stage == Stage::Geometry) {
        ctx.Add("stage_out.gl_Position=float4(0.0f,0.0f,0.0f,1.0f);");
        for (u32 i = 0; i < kMaxGsGenerics; ++i) {
            if (ctx.generic_outputs[i]) {
                ctx.Add("stage_out.attr[{}]=float4(0.0f,0.0f,0.0f,1.0f);", i);
            }
        }
    }
}
void EmitEpilogue(EmitContext&) {}
void EmitDemoteToHelperInvocation(EmitContext& ctx) { ctx.Add("discard_fragment();"); }
void EmitEmitVertex(EmitContext& ctx, const IR::Value& stream) {
    (void)ctx.var_alloc.Consume(stream);
    if (ctx.stage != Stage::Geometry) {
        return;
    }
    ctx.code +=
        "if (gs_params.out_topo == 0u) {\n"
        "  uint _d = atomic_fetch_add_explicit(&gs_indirect->vertex_count, 1u, memory_order_relaxed);\n"
        "  if (_d < gs_params.max_out_verts) { gs_out[_d] = stage_out; }\n"
        "} else if (gs_params.out_topo == 1u) {\n"
        "  if (gs_strip_n >= 1u) {\n"
        "    uint _d = atomic_fetch_add_explicit(&gs_indirect->vertex_count, 2u, memory_order_relaxed);\n"
        "    if (_d + 1u < gs_params.max_out_verts) { gs_out[_d] = gs_strip0; gs_out[_d + 1u] = stage_out; }\n"
        "  }\n"
        "  gs_strip0 = stage_out; gs_strip_n++;\n"
        "} else {\n"
        "  if (gs_strip_n >= 2u) {\n"
        "    uint _d = atomic_fetch_add_explicit(&gs_indirect->vertex_count, 3u, memory_order_relaxed);\n"
        "    if (_d + 2u < gs_params.max_out_verts) {\n"
        "      if ((gs_strip_n & 1u) == 0u) { gs_out[_d] = gs_strip0; gs_out[_d + 1u] = gs_strip1; gs_out[_d + 2u] = stage_out; }\n"
        "      else { gs_out[_d] = gs_strip1; gs_out[_d + 1u] = gs_strip0; gs_out[_d + 2u] = stage_out; }\n"
        "    }\n"
        "  }\n"
        "  gs_strip0 = gs_strip1; gs_strip1 = stage_out; gs_strip_n++;\n"
        "}\n";
}
void EmitEndPrimitive(EmitContext& ctx, const IR::Value& stream) {
    (void)ctx.var_alloc.Consume(stream);
    if (ctx.stage == Stage::Geometry) {
        ctx.Add("gs_strip_n = 0u;");
    }
}

// Undefined
void EmitUndefU1(EmitContext& ctx, IR::Inst& inst) { ctx.AddU1("{}=false;", inst); }
void EmitUndefU8(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=0u;", inst); }
void EmitUndefU16(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=0u;", inst); }
void EmitUndefU32(EmitContext& ctx, IR::Inst& inst) { ctx.AddU32("{}=0u;", inst); }
void EmitUndefU64(EmitContext& ctx, IR::Inst& inst) { ctx.AddU64("{}=0ull;", inst); }

// Logical
void EmitLogicalOr(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    ctx.AddU1("{}=({})||({});", inst, a, b);
}
void EmitLogicalAnd(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    ctx.AddU1("{}=({})&&({});", inst, a, b);
}
void EmitLogicalXor(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    ctx.AddU1("{}=({})!=({});", inst, a, b);
}
void EmitLogicalNot(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU1("{}=!({});", inst, value);
}

// Select
void EmitSelectU1(EmitContext& ctx, IR::Inst& inst, std::string_view cond, std::string_view t,
                  std::string_view f) {
    ctx.AddU1("{}=({})?({}):({});", inst, cond, t, f);
}
void EmitSelectU8(EmitContext&, std::string_view, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitSelectU16(EmitContext&, std::string_view, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitSelectU32(EmitContext& ctx, IR::Inst& inst, std::string_view cond, std::string_view t,
                   std::string_view f) {
    ctx.AddU32("{}=({})?({}):({});", inst, cond, t, f);
}
void EmitSelectU64(EmitContext& ctx, IR::Inst& inst, std::string_view cond, std::string_view t,
                   std::string_view f) {
    ctx.AddU64("{}=({})?({}):({});", inst, cond, t, f);
}
void EmitSelectF16(EmitContext&, std::string_view, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitSelectF32(EmitContext& ctx, IR::Inst& inst, std::string_view cond, std::string_view t,
                   std::string_view f) {
    ctx.AddF32("{}=({})?({}):({});", inst, cond, t, f);
}
void EmitSelectF64(EmitContext& ctx, IR::Inst& inst, std::string_view cond, std::string_view t,
                   std::string_view f) {
    ctx.AddF64("{}=({})?({}):({});", inst, cond, t, f);
}

// Bitwise conversions
void EmitBitCastU16F16(EmitContext&, IR::Inst&) { MslNotImplemented(); }
void EmitBitCastU32F32(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU32("{}=ftou({});", inst, value);
}
void EmitBitCastU64F64(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU64("{}=ulong(ftou({}));", inst, value);
}
void EmitBitCastF16U16(EmitContext&, IR::Inst&) { MslNotImplemented(); }
void EmitBitCastF32U32(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddF32("{}=utof({});", inst, value);
}
void EmitBitCastF64U64(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddF64("{}=utof(uint({}));", inst, value);
}
void EmitPackUint2x32(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU64("{}=packUint2x32({});", inst, value);
}
void EmitUnpackUint2x32(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU32x2("{}=unpackUint2x32({});", inst, value);
}
void EmitPackFloat2x16(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU32("{}=packFloat2x16({});", inst, value);
}
void EmitUnpackFloat2x16(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddF16x2("{}=unpackFloat2x16({});", inst, value);
}
void EmitPackHalf2x16(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU32("{}=packHalf2x16({});", inst, value);
}
void EmitUnpackHalf2x16(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddF32x2("{}=unpackHalf2x16({});", inst, value);
}
void EmitPackDouble2x32(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddF64("{}=utof(({}).x);", inst, value);
}
void EmitUnpackDouble2x32(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU32x2("{}=uint2(ftou({}),0u);", inst, value);
}

// Composite
static constexpr char kSwizzle[4] = {'x', 'y', 'z', 'w'};
void EmitCompositeConstructU32x2(EmitContext& ctx, IR::Inst& inst, std::string_view e1, std::string_view e2) {
    ctx.AddU32x2("{}=uint2({},{});", inst, e1, e2);
}
void EmitCompositeConstructU32x3(EmitContext& ctx, IR::Inst& inst, std::string_view e1, std::string_view e2, std::string_view e3) {
    ctx.AddU32x3("{}=uint3({},{},{});", inst, e1, e2, e3);
}
void EmitCompositeConstructU32x4(EmitContext& ctx, IR::Inst& inst, std::string_view e1, std::string_view e2, std::string_view e3, std::string_view e4) {
    ctx.AddU32x4("{}=uint4({},{},{},{});", inst, e1, e2, e3, e4);
}
void EmitCompositeExtractU32x2(EmitContext& ctx, IR::Inst& inst, std::string_view c, u32 idx) {
    ctx.AddU32("{}=({}).{};", inst, c, kSwizzle[idx & 3]);
}
void EmitCompositeExtractU32x3(EmitContext& ctx, IR::Inst& inst, std::string_view c, u32 idx) {
    ctx.AddU32("{}=({}).{};", inst, c, kSwizzle[idx & 3]);
}
void EmitCompositeExtractU32x4(EmitContext& ctx, IR::Inst& inst, std::string_view c, u32 idx) {
    ctx.AddU32("{}=({}).{};", inst, c, kSwizzle[idx & 3]);
}
void EmitCompositeInsertU32x2(EmitContext& ctx, IR::Inst& inst, std::string_view c, std::string_view o, u32 idx) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32x2);
    ctx.Add("{}={};{}.{}={};", d, c, d, kSwizzle[idx & 3], o);
}
void EmitCompositeInsertU32x3(EmitContext& ctx, IR::Inst& inst, std::string_view c, std::string_view o, u32 idx) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32x3);
    ctx.Add("{}={};{}.{}={};", d, c, d, kSwizzle[idx & 3], o);
}
void EmitCompositeInsertU32x4(EmitContext& ctx, IR::Inst& inst, std::string_view c, std::string_view o, u32 idx) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32x4);
    ctx.Add("{}={};{}.{}={};", d, c, d, kSwizzle[idx & 3], o);
}
void EmitCompositeConstructF32x2(EmitContext& ctx, IR::Inst& inst, std::string_view e1, std::string_view e2) {
    ctx.AddF32x2("{}=float2({},{});", inst, e1, e2);
}
void EmitCompositeConstructF32x3(EmitContext& ctx, IR::Inst& inst, std::string_view e1, std::string_view e2, std::string_view e3) {
    ctx.AddF32x3("{}=float3({},{},{});", inst, e1, e2, e3);
}
void EmitCompositeConstructF32x4(EmitContext& ctx, IR::Inst& inst, std::string_view e1, std::string_view e2, std::string_view e3, std::string_view e4) {
    ctx.AddF32x4("{}=float4({},{},{},{});", inst, e1, e2, e3, e4);
}
void EmitCompositeExtractF32x2(EmitContext& ctx, IR::Inst& inst, std::string_view c, u32 idx) {
    ctx.AddF32("{}=({}).{};", inst, c, kSwizzle[idx & 3]);
}
void EmitCompositeExtractF32x3(EmitContext& ctx, IR::Inst& inst, std::string_view c, u32 idx) {
    ctx.AddF32("{}=({}).{};", inst, c, kSwizzle[idx & 3]);
}
void EmitCompositeExtractF32x4(EmitContext& ctx, IR::Inst& inst, std::string_view c, u32 idx) {
    ctx.AddF32("{}=({}).{};", inst, c, kSwizzle[idx & 3]);
}
void EmitCompositeInsertF32x2(EmitContext& ctx, IR::Inst& inst, std::string_view c, std::string_view o, u32 idx) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::F32x2);
    ctx.Add("{}={};{}.{}={};", d, c, d, kSwizzle[idx & 3], o);
}
void EmitCompositeInsertF32x3(EmitContext& ctx, IR::Inst& inst, std::string_view c, std::string_view o, u32 idx) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::F32x3);
    ctx.Add("{}={};{}.{}={};", d, c, d, kSwizzle[idx & 3], o);
}
void EmitCompositeInsertF32x4(EmitContext& ctx, IR::Inst& inst, std::string_view c, std::string_view o, u32 idx) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::F32x4);
    ctx.Add("{}={};{}.{}={};", d, c, d, kSwizzle[idx & 3], o);
}
void EmitCompositeConstructF16x2(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitCompositeConstructF16x3(EmitContext&, std::string_view, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitCompositeConstructF16x4(EmitContext&, std::string_view, std::string_view, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitCompositeExtractF16x2(EmitContext&, std::string_view, u32) { MslNotImplemented(); }
void EmitCompositeExtractF16x3(EmitContext&, std::string_view, u32) { MslNotImplemented(); }
void EmitCompositeExtractF16x4(EmitContext&, std::string_view, u32) { MslNotImplemented(); }
void EmitCompositeInsertF16x2(EmitContext&, std::string_view, std::string_view, u32) { MslNotImplemented(); }
void EmitCompositeInsertF16x3(EmitContext&, std::string_view, std::string_view, u32) { MslNotImplemented(); }
void EmitCompositeInsertF16x4(EmitContext&, std::string_view, std::string_view, u32) { MslNotImplemented(); }
void EmitCompositeConstructF64x2(EmitContext&) { MslNotImplemented(); }
void EmitCompositeConstructF64x3(EmitContext&) { MslNotImplemented(); }
void EmitCompositeConstructF64x4(EmitContext&) { MslNotImplemented(); }
void EmitCompositeExtractF64x2(EmitContext&) { MslNotImplemented(); }
void EmitCompositeExtractF64x3(EmitContext&) { MslNotImplemented(); }
void EmitCompositeExtractF64x4(EmitContext&) { MslNotImplemented(); }
void EmitCompositeInsertF64x2(EmitContext&, std::string_view, std::string_view, u32) { MslNotImplemented(); }
void EmitCompositeInsertF64x3(EmitContext&, std::string_view, std::string_view, u32) { MslNotImplemented(); }
void EmitCompositeInsertF64x4(EmitContext&, std::string_view, std::string_view, u32) { MslNotImplemented(); }

// Floating point
void EmitFPAbs16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=abs({});", inst, v); }
void EmitFPAbs32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=abs({});", inst, v); }
void EmitFPAbs64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=abs({});", inst, v); }
void EmitFPAdd16(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF16x2("{}=({})+({});", inst, a, b); }
void EmitFPAdd32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF32("{}=({})+({});", inst, a, b); }
void EmitFPAdd64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF64("{}=({})+({});", inst, a, b); }
void EmitFPFma16(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b, std::string_view c) { ctx.AddF16x2("{}=fma({},{},{});", inst, a, b, c); }
void EmitFPFma32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b, std::string_view c) { ctx.AddF32("{}=fma({},{},{});", inst, a, b, c); }
void EmitFPFma64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b, std::string_view c) { ctx.AddF64("{}=fma({},{},{});", inst, a, b, c); }
void EmitFPMax32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF32("{}=fmax({},{});", inst, a, b); }
void EmitFPMax64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF64("{}=fmax({},{});", inst, a, b); }
void EmitFPMin32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF32("{}=fmin({},{});", inst, a, b); }
void EmitFPMin64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF64("{}=fmin({},{});", inst, a, b); }
void EmitFPMul16(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF16x2("{}=({})*({});", inst, a, b); }
void EmitFPMul32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF32("{}=({})*({});", inst, a, b); }
void EmitFPMul64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF64("{}=({})*({});", inst, a, b); }
void EmitFPNeg16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=-({});", inst, v); }
void EmitFPNeg32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=-({});", inst, v); }
void EmitFPNeg64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=-({});", inst, v); }
void EmitFPSin(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=sin({});", inst, v); }
void EmitFPCos(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=cos({});", inst, v); }
void EmitFPExp2(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=exp2({});", inst, v); }
void EmitFPLog2(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=log2({});", inst, v); }
void EmitFPRecip32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=1.0f/({});", inst, v); }
void EmitFPRecip64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=1.0f/({});", inst, v); }
void EmitFPRecipSqrt32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=rsqrt({});", inst, v); }
void EmitFPRecipSqrt64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=rsqrt({});", inst, v); }
void EmitFPSqrt(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=sqrt({});", inst, v); }
void EmitFPSaturate16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=saturate({});", inst, v); }
void EmitFPSaturate32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=saturate({});", inst, v); }
void EmitFPSaturate64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=saturate({});", inst, v); }
void EmitFPClamp16(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view lo, std::string_view hi) { ctx.AddF16x2("{}=clamp({},{},{});", inst, v, lo, hi); }
void EmitFPClamp32(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view lo, std::string_view hi) { ctx.AddF32("{}=clamp({},{},{});", inst, v, lo, hi); }
void EmitFPClamp64(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view lo, std::string_view hi) { ctx.AddF64("{}=clamp({},{},{});", inst, v, lo, hi); }
void EmitFPRoundEven16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=rint({});", inst, v); }
void EmitFPRoundEven32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=rint({});", inst, v); }
void EmitFPRoundEven64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=rint({});", inst, v); }
void EmitFPFloor16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=floor({});", inst, v); }
void EmitFPFloor32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=floor({});", inst, v); }
void EmitFPFloor64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=floor({});", inst, v); }
void EmitFPCeil16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=ceil({});", inst, v); }
void EmitFPCeil32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=ceil({});", inst, v); }
void EmitFPCeil64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=ceil({});", inst, v); }
void EmitFPTrunc16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=trunc({});", inst, v); }
void EmitFPTrunc32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=trunc({});", inst, v); }
void EmitFPTrunc64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=trunc({});", inst, v); }

void EmitFPOrdEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})==({});", inst, a, b); }
void EmitFPOrdEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})==({});", inst, a, b); }
void EmitFPUnordEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=(({})==({}))||isnan({})||isnan({});", inst, a, b, a, b); }
void EmitFPUnordEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=(({})==({}))||isnan({})||isnan({});", inst, a, b, a, b); }
void EmitFPOrdNotEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdNotEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=(({})!=({}))&&!isnan({})&&!isnan({});", inst, a, b, a, b); }
void EmitFPOrdNotEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=(({})!=({}))&&!isnan({})&&!isnan({});", inst, a, b, a, b); }
void EmitFPUnordNotEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordNotEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})!=({});", inst, a, b); }
void EmitFPUnordNotEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})!=({});", inst, a, b); }
void EmitFPOrdLessThan16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdLessThan32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})<({});", inst, a, b); }
void EmitFPOrdLessThan64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})<({});", inst, a, b); }
void EmitFPUnordLessThan16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordLessThan32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})>=({}));", inst, a, b); }
void EmitFPUnordLessThan64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})>=({}));", inst, a, b); }
void EmitFPOrdGreaterThan16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdGreaterThan32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})>({});", inst, a, b); }
void EmitFPOrdGreaterThan64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})>({});", inst, a, b); }
void EmitFPUnordGreaterThan16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordGreaterThan32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})<=({}));", inst, a, b); }
void EmitFPUnordGreaterThan64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})<=({}));", inst, a, b); }
void EmitFPOrdLessThanEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdLessThanEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})<=({});", inst, a, b); }
void EmitFPOrdLessThanEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})<=({});", inst, a, b); }
void EmitFPUnordLessThanEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordLessThanEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})>({}));", inst, a, b); }
void EmitFPUnordLessThanEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})>({}));", inst, a, b); }
void EmitFPOrdGreaterThanEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdGreaterThanEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})>=({});", inst, a, b); }
void EmitFPOrdGreaterThanEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})>=({});", inst, a, b); }
void EmitFPUnordGreaterThanEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordGreaterThanEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})<({}));", inst, a, b); }
void EmitFPUnordGreaterThanEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})<({}));", inst, a, b); }
void EmitFPIsNan16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU1("{}=any(isnan({}));", inst, v); }
void EmitFPIsNan32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU1("{}=isnan({});", inst, v); }
void EmitFPIsNan64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU1("{}=isnan({});", inst, v); }

// Integer
static void EmitIntFlags(EmitContext& ctx, IR::Inst& inst, std::string_view res) {
    if (IR::Inst* z = inst.GetAssociatedPseudoOperation(IR::Opcode::GetZeroFromOp)) {
        ctx.AddU1("{}={};", *z, ZeroFlag(res));
        z->Invalidate();
    }
    if (IR::Inst* s = inst.GetAssociatedPseudoOperation(IR::Opcode::GetSignFromOp)) {
        ctx.AddU1("{}={};", *s, SignFlag(res));
        s->Invalidate();
    }
}

void EmitIAdd32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    IR::Inst* carry = inst.GetAssociatedPseudoOperation(IR::Opcode::GetCarryFromOp);
    IR::Inst* overflow = inst.GetAssociatedPseudoOperation(IR::Opcode::GetOverflowFromOp);
    if (carry) {
        ctx.uses_cc_carry = true;
        const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
        ctx.Add("{}=uaddCarry({},{},carry);", d, a, b);
        ctx.AddU1("{}=carry!=0u;", *carry);
        carry->Invalidate();
        if (overflow) {
            ctx.AddU1("{}=int((~(({})^({}))&(({})^({}))))<0;", *overflow, a, b, a, d);
            overflow->Invalidate();
        }
        EmitIntFlags(ctx, inst, d);
        return;
    }
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=({})+({});", d, a, b);
    if (overflow) {
        ctx.AddU1("{}=int((~(({})^({}))&(({})^({}))))<0;", *overflow, a, b, a, d);
        overflow->Invalidate();
    }
    EmitIntFlags(ctx, inst, d);
}
void EmitIAdd64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    ctx.AddU64("{}=({})+({});", inst, a, b);
}
void EmitISub32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    IR::Inst* carry = inst.GetAssociatedPseudoOperation(IR::Opcode::GetCarryFromOp);
    if (carry) {
        ctx.uses_cc_carry = true;
        const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
        ctx.Add("{}=usubBorrow({},{},carry);", d, a, b);
        ctx.AddU1("{}=carry==0u;", *carry);
        carry->Invalidate();
        EmitIntFlags(ctx, inst, d);
        return;
    }
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=({})-({});", d, a, b);
    EmitIntFlags(ctx, inst, d);
}
void EmitISub64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    ctx.AddU64("{}=({})-({});", inst, a, b);
}
void EmitIMul32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    ctx.AddU32("{}=({})*({});", inst, a, b);
}
void EmitSDiv32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    ctx.AddU32("{}=uint(int({})/int({}));", inst, a, b);
}
void EmitUDiv32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    ctx.AddU32("{}=({})/({});", inst, a, b);
}
void EmitINeg32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU32("{}=uint(-int({}));", inst, v);
}
void EmitINeg64(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU64("{}=ulong(-long({}));", inst, v);
}
void EmitIAbs32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU32("{}=uint(abs(int({})));", inst, v);
}
void EmitShiftLeftLogical32(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view s) {
    ctx.AddU32("{}=({})<<({});", inst, b, s);
}
void EmitShiftLeftLogical64(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view s) {
    ctx.AddU64("{}=({})<<({});", inst, b, s);
}
void EmitShiftRightLogical32(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view s) {
    ctx.AddU32("{}=({})>>({});", inst, b, s);
}
void EmitShiftRightLogical64(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view s) {
    ctx.AddU64("{}=({})>>({});", inst, b, s);
}
void EmitShiftRightArithmetic32(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view s) {
    ctx.AddU32("{}=uint(int({})>>int({}));", inst, b, s);
}
void EmitShiftRightArithmetic64(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view s) {
    ctx.AddU64("{}=ulong(long({})>>int({}));", inst, b, s);
}
void EmitBitwiseAnd32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=({})&({});", d, a, b);
    EmitIntFlags(ctx, inst, d);
}
void EmitBitwiseOr32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=({})|({});", d, a, b);
    EmitIntFlags(ctx, inst, d);
}
void EmitBitwiseXor32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=({})^({});", d, a, b);
    EmitIntFlags(ctx, inst, d);
}
void EmitBitFieldInsert(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view ins, std::string_view off, std::string_view cnt) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=bitfieldInsert({},{},int({}),int({}));", d, b, ins, off, cnt);
    EmitIntFlags(ctx, inst, d);
}
void EmitBitFieldSExtract(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view off, std::string_view cnt) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=bitfieldSExtract({},int({}),int({}));", d, b, off, cnt);
    EmitIntFlags(ctx, inst, d);
}
void EmitBitFieldUExtract(EmitContext& ctx, IR::Inst& inst, std::string_view b, std::string_view off, std::string_view cnt) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=bitfieldUExtract({},int({}),int({}));", d, b, off, cnt);
    EmitIntFlags(ctx, inst, d);
}
void EmitBitReverse32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU32("{}=reverse_bits({});", inst, v);
}
void EmitBitCount32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU32("{}=popcount({});", inst, v);
}
void EmitBitwiseNot32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU32("{}=~({});", inst, v);
}
void EmitFindSMsb32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU32("{}=uint(findSMsb(int({})));", inst, v);
}
void EmitFindUMsb32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU32("{}=uint(findUMsb({}));", inst, v);
}
void EmitSMin32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU32("{}=uint(min(int({}),int({})));", inst, a, b); }
void EmitUMin32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU32("{}=min({},{});", inst, a, b); }
void EmitSMax32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU32("{}=uint(max(int({}),int({})));", inst, a, b); }
void EmitUMax32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU32("{}=max({},{});", inst, a, b); }
void EmitSClamp32(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view lo, std::string_view hi) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=uint(clamp(int({}),int({}),int({})));", d, v, lo, hi);
    EmitIntFlags(ctx, inst, d);
}
void EmitUClamp32(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view lo, std::string_view hi) {
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=clamp({},{},{});", d, v, lo, hi);
    EmitIntFlags(ctx, inst, d);
}
void EmitSLessThan(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=int({})<int({});", inst, a, b); }
void EmitULessThan(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})<({});", inst, a, b); }
void EmitIEqual(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})==({});", inst, a, b); }
void EmitSLessThanEqual(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=int({})<=int({});", inst, a, b); }
void EmitULessThanEqual(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})<=({});", inst, a, b); }
void EmitSGreaterThan(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=int({})>int({});", inst, a, b); }
void EmitUGreaterThan(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})>({});", inst, a, b); }
void EmitINotEqual(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})!=({});", inst, a, b); }
void EmitSGreaterThanEqual(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=int({})>=int({});", inst, a, b); }
void EmitUGreaterThanEqual(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})>=({});", inst, a, b); }

// Conversions
void EmitConvertS16F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(int(short(({}).x)));", inst, v); }
void EmitConvertS16F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(int(short({})));", inst, v); }
void EmitConvertS16F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(int(short({})));", inst, v); }
void EmitConvertS32F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(int(({}).x));", inst, v); }
void EmitConvertS32F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(int({}));", inst, v); }
void EmitConvertS32F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(int({}));", inst, v); }
void EmitConvertS64F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong(long(({}).x));", inst, v); }
void EmitConvertS64F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong(long({}));", inst, v); }
void EmitConvertS64F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong(long({}));", inst, v); }
void EmitConvertU16F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(ushort(({}).x));", inst, v); }
void EmitConvertU16F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(ushort({}));", inst, v); }
void EmitConvertU16F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(ushort({}));", inst, v); }
void EmitConvertU32F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(({}).x);", inst, v); }
void EmitConvertU32F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint({});", inst, v); }
void EmitConvertU32F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint({});", inst, v); }
void EmitConvertU64F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong(({}).x);", inst, v); }
void EmitConvertU64F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong({});", inst, v); }
void EmitConvertU64F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong({});", inst, v); }
void EmitConvertU64U32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong({});", inst, v); }
void EmitConvertU32U64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint({});", inst, v); }
void EmitConvertF16F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half({}),half(0));", inst, v); }
void EmitConvertF32F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(({}).x);", inst, v); }
void EmitConvertF32F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float({});", inst, v); }
void EmitConvertF64F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float({});", inst, v); }
void EmitConvertF16S8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half(char({})),half(0));", inst, v); }
void EmitConvertF16S16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half(short({})),half(0));", inst, v); }
void EmitConvertF16S32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half(int({})),half(0));", inst, v); }
void EmitConvertF16S64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half(long({})),half(0));", inst, v); }
void EmitConvertF16U8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half(uchar({})),half(0));", inst, v); }
void EmitConvertF16U16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half(ushort({})),half(0));", inst, v); }
void EmitConvertF16U32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half({}),half(0));", inst, v); }
void EmitConvertF16U64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half({}),half(0));", inst, v); }
void EmitConvertF32S8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(char({}));", inst, v); }
void EmitConvertF32S16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(short({}));", inst, v); }
void EmitConvertF32S32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(int({}));", inst, v); }
void EmitConvertF32S64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(long({}));", inst, v); }
void EmitConvertF32U8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(uchar({}));", inst, v); }
void EmitConvertF32U16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(ushort({}));", inst, v); }
void EmitConvertF32U32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float({});", inst, v); }
void EmitConvertF32U64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float({});", inst, v); }
void EmitConvertF64S8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float(char({}));", inst, v); }
void EmitConvertF64S16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float(short({}));", inst, v); }
void EmitConvertF64S32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float(int({}));", inst, v); }
void EmitConvertF64S64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float(long({}));", inst, v); }
void EmitConvertF64U8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float(uchar({}));", inst, v); }
void EmitConvertF64U16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float(ushort({}));", inst, v); }
void EmitConvertF64U32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float({});", inst, v); }
void EmitConvertF64U64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=float({});", inst, v); }

// Pseudo / lowered away
void EmitGetRegister(EmitContext&) { MslNotImplemented(); }
void EmitSetRegister(EmitContext&) { MslNotImplemented(); }
void EmitGetPred(EmitContext&) { MslNotImplemented(); }
void EmitSetPred(EmitContext&) { MslNotImplemented(); }
void EmitSetGotoVariable(EmitContext&) { MslNotImplemented(); }
void EmitGetGotoVariable(EmitContext&) { MslNotImplemented(); }
void EmitSetIndirectBranchVariable(EmitContext&) { MslNotImplemented(); }
void EmitGetIndirectBranchVariable(EmitContext&) { MslNotImplemented(); }
void EmitGetZFlag(EmitContext&) { MslNotImplemented(); }
void EmitGetSFlag(EmitContext&) { MslNotImplemented(); }
void EmitGetCFlag(EmitContext&) { MslNotImplemented(); }
void EmitGetOFlag(EmitContext&) { MslNotImplemented(); }
void EmitSetZFlag(EmitContext&) { MslNotImplemented(); }
void EmitSetSFlag(EmitContext&) { MslNotImplemented(); }
void EmitSetCFlag(EmitContext&) { MslNotImplemented(); }
void EmitSetOFlag(EmitContext&) { MslNotImplemented(); }
void EmitGetZeroFromOp(EmitContext&) {}
void EmitGetSignFromOp(EmitContext&) {}
void EmitGetCarryFromOp(EmitContext&) {}
void EmitGetOverflowFromOp(EmitContext&) {}
void EmitGetSparseFromOp(EmitContext&) {}
void EmitGetInBoundsFromOp(EmitContext&) {}

std::string EmitMSL(const Profile& profile, const RuntimeInfo& runtime_info, IR::Program& program,
                    Bindings& bindings, bool emit_gs_capture) {
    EmitContext ctx{program, bindings, profile, runtime_info, emit_gs_capture};
    Precolor(program);
    EmitCode(ctx, program);

    ctx.header += ctx.BuildEntrySignature(program.shared_memory_size);
    if (program.local_memory_size > 0) {
        ctx.header += std::format("uint lmem[{}];\n", Common::DivCeil(program.local_memory_size, 4U));
    }
    DefineVariables(ctx, ctx.header);
    if (ctx.uses_cc_carry) {
        ctx.header += "uint carry=0u;\n";
    }
    if (program.info.uses_subgroup_shuffles) {
        ctx.header += "bool shfl_in_bounds=false;\nuint shfl_result=0u;\n";
    }
    ctx.code.insert(0, ctx.header);
    ctx.code += ctx.BuildReturnStatement();
    ctx.code += "\n}\n";
    return ctx.code;
}

} // namespace Shader::Backend::MSL
