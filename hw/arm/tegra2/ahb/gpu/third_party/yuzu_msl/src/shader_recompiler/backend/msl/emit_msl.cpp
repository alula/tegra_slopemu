// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <format>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/div_ceil.h"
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

/*
 * (swvm) Phis whose value only the next one takes (a register that goes out of ifs within ifs), by the phi their
 * predecessors write instead: it is not copied from one to the other. Of a large program these copies were most of
 * the text, and half the time Metal took to compile it.
 *
 * A phi's variable (PhiVar::next) holds a value only from the end of a block before it to the phi. For one passed on it
 * does from the phi it replaces (@from) to the end of the block that would copy it (@to): nothing may write it in
 * between, those two blocks included; and no block may write it for two phis, of which it goes on to one or the other.
 * All are in the same loop, so what runs between them is what lies between them.
 */
std::unordered_map<const IR::Inst*, IR::Inst*> PassedOnPhis(const IR::Program& program) {
    struct Variable {
        std::vector<std::pair<size_t, size_t>> held; // [from, to]
        std::set<size_t> written;                    // by which blocks
    };
    struct Place {
        size_t at;
        size_t loop;      // the innermost around it (0: none; a header is in its own)
        bool loop_header;
    };
    std::unordered_map<const IR::Block*, Place> places;
    std::vector<size_t> open{0};
    size_t num_loops{};
    for (size_t n = 0; n < program.syntax_list.size(); ++n) {
        const IR::AbstractSyntaxNode& node{program.syntax_list[n]};
        if (node.type == IR::AbstractSyntaxNode::Type::Block) {
            const bool loop_header{n + 1 < program.syntax_list.size() &&
                                   program.syntax_list[n + 1].type == IR::AbstractSyntaxNode::Type::Loop};
            places.emplace(node.data.block, Place{n, loop_header ? num_loops + 1 : open.back(), loop_header});
        } else if (node.type == IR::AbstractSyntaxNode::Type::Loop) {
            open.push_back(++num_loops);
        } else if (node.type == IR::AbstractSyntaxNode::Type::Repeat) {
            open.pop_back();
        }
    }
    std::unordered_map<const IR::Inst*, IR::Inst*> passed_on;
    std::unordered_map<const IR::Inst*, Variable> variables; // (of those not passed on)
    std::unordered_map<const IR::Inst*, const IR::Block*> block_of;
    std::vector<IR::Inst*> phis;
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& phi : block->Instructions()) {
            if (!IR::IsPhi(phi)) {
                break;
            }
            phis.push_back(&phi);
            block_of.emplace(&phi, block);
            Variable& variable{variables[&phi]};
            for (size_t i = 0; i < phi.NumArgs(); ++i) {
                variable.written.insert(places.at(phi.PhiBlock(i)).at);
            }
        }
    }
    for (IR::Inst* const phi : phis) {
        IR::Inst* root{phi};
        for (auto it{passed_on.find(root)}; it != passed_on.end(); it = passed_on.find(root)) {
            root = it->second;
        }
        for (size_t i = 0; i < phi->NumArgs(); ++i) {
            const IR::Value arg{phi->Arg(i)};
            // (Taken by an Identity, it is not the phi alone that uses it.)
            if (arg.IsImmediate() || !arg.IsPhi()) {
                continue;
            }
            IR::Inst* const value{arg.Inst()};
            if (value == root || value->UseCount() != 1 || value->Type() != phi->Type() || !block_of.contains(value)) {
                continue;
            }
            const Place& from{places.at(block_of.at(value))};
            const Place& to{places.at(phi->PhiBlock(i))};
            if (from.loop_header || from.loop != to.loop || from.at > to.at) {
                continue;
            }
            Variable& into{variables.at(root)};
            Variable& own{variables.at(value)};
            into.written.erase(to.at);
            const std::pair held{from.at, to.at};
            const auto disturbs{[](const Variable& a, const Variable& b) { // (one of @a writes in what is held in @b)
                return std::ranges::any_of(b.held, [&](const auto& range) {
                    const auto it{a.written.lower_bound(range.first)};
                    return it != a.written.end() && *it <= range.second;
                });
            }};
            const bool both_write{std::ranges::any_of(own.written, [&](size_t at) { return into.written.contains(at); })};
            const Variable now{{held}, {}};
            if (both_write || disturbs(into, now) || disturbs(own, now) || disturbs(into, own) || disturbs(own, into)) {
                into.written.insert(to.at);
                continue;
            }
            if (into.written.size() < own.written.size()) {
                std::swap(into.written, own.written);
            }
            into.written.merge(own.written);
            into.held.insert(into.held.end(), own.held.begin(), own.held.end());
            into.held.push_back(held);
            variables.erase(value);
            passed_on.emplace(value, root);
        }
    }
    for (auto& [phi, into] : passed_on) { // (one passed on to one that was itself passed on after)
        for (auto it{passed_on.find(into)}; it != passed_on.end(); it = passed_on.find(into)) {
            into = it->second;
        }
    }
    return passed_on;
}

void PrecolorInst(EmitContext& ctx, IR::Inst& phi) {
    const size_t num_args{phi.NumArgs()};
    const auto passed_on{ctx.passed_on_phis.find(&phi)};
    IR::Inst& written{passed_on == ctx.passed_on_phis.end() ? phi : *passed_on->second};
    for (size_t i = 0; i < num_args; ++i) {
        IR::Block& phi_block{*phi.PhiBlock(i)};
        auto it{std::find_if_not(phi_block.rbegin(), phi_block.rend(), IsReference).base()};
        IR::IREmitter ir{phi_block, it};
        const IR::Value arg{phi.Arg(i)};
        if (arg.IsImmediate()) {
            ir.PhiMove(written, arg);
        } else if (!ctx.passed_on_phis.contains(arg.InstRecursive())) {
            ir.PhiMove(written, IR::Value{arg.InstRecursive()});
        }
    }
    for (size_t i = 0; i < num_args; ++i) {
        IR::IREmitter{*phi.PhiBlock(i)}.Reference(IR::Value{&written});
    }
}

void Precolor(EmitContext& ctx, const IR::Program& program) {
    ctx.passed_on_phis = PassedOnPhis(program);
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& phi : block->Instructions()) {
            if (!IR::IsPhi(phi)) {
                break;
            }
            PrecolorInst(ctx, phi);
        }
    }
}

/*
 * (swvm) What a loop reads of what was set before it is read in its next pass again: used once more where the loop ends
 * (Reference), for its variable not to be given to another value after the last use in the text (VarAlloc). Of loops
 * within loops, the outermost it was not set in. After Precolor, whose moves read as well.
 */
void HoldThroughLoops(const IR::Program& program) {
    struct Loop {
        size_t start;     // its header block's place
        IR::Block* last;
    };
    std::vector<Loop> loops;
    std::vector<size_t> open;
    std::unordered_map<const IR::Inst*, size_t> set_at;
    std::vector<std::pair<IR::Block*, std::vector<size_t>>> blocks; // (each with the loops around it, outermost first)
    IR::Block* last{};
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Block:
            last = node.data.block;
            for (const IR::Inst& inst : last->Instructions()) {
                set_at.emplace(&inst, blocks.size());
            }
            blocks.emplace_back(last, open);
            if (&node != &program.syntax_list.back() && (&node)[1].type == IR::AbstractSyntaxNode::Type::Loop) {
                blocks.back().second.push_back(loops.size()); // (a header is in its loop)
            }
            break;
        case IR::AbstractSyntaxNode::Type::Loop:
            open.push_back(loops.size());
            loops.push_back({blocks.size() - 1, nullptr});
            break;
        case IR::AbstractSyntaxNode::Type::Repeat:
            loops[open.back()].last = last;
            open.pop_back();
            break;
        default:
            break;
        }
    }
    if (loops.empty()) {
        return;
    }
    std::set<std::pair<size_t, const IR::Inst*>> held;
    std::vector<std::pair<IR::Block*, IR::Inst*>> uses; // (added after: not to what is being gone through)
    for (const auto& [block, around] : blocks) {
        if (around.empty()) {
            continue;
        }
        for (const IR::Inst& inst : block->Instructions()) {
            if (IR::IsPhi(inst)) {
                continue; // (its values are read by the moves)
            }
            for (size_t i = 0; i < inst.NumArgs(); ++i) {
                const IR::Value arg{inst.Arg(i)};
                if (arg.IsImmediate()) {
                    continue;
                }
                IR::Inst* const value{arg.InstRecursive()};
                const auto at{set_at.find(value)};
                if (at == set_at.end()) {
                    continue;
                }
                // (The header's phis are set anew in each pass.)
                const auto loop{std::ranges::find_if(around, [&](size_t n) {
                    return at->second < loops[n].start || (at->second == loops[n].start && !IR::IsPhi(*value));
                })};
                if (loop != around.end() && held.emplace(*loop, value).second) {
                    uses.emplace_back(loops[*loop].last, value);
                }
            }
        }
    }
    for (const auto& [block, value] : uses) {
        IR::IREmitter{*block}.Reference(IR::Value{value});
    }
}

void EmitCode(EmitContext& ctx, const IR::Program& program) {
    for (size_t n = 0; n < program.syntax_list.size(); ++n) {
        const IR::AbstractSyntaxNode& node{program.syntax_list[n]};
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Block: {
            /*
             * (swvm) A loop's header block comes before its Loop node, but runs in each pass: "for" goes before it. (It
             * can itself come before another's header, whose phis it then writes in each pass.)
             */
            const bool loop_header{n + 1 < program.syntax_list.size() &&
                                   program.syntax_list[n + 1].type == IR::AbstractSyntaxNode::Type::Loop};
            if (loop_header) {
                ctx.Add("for(;;){{");
            }
            for (IR::Inst& inst : node.data.block->Instructions()) {
                if (!IR::IsPhi(inst)) {
                    ctx.TakePhis();
                }
                EmitInst(ctx, &inst);
            }
            ctx.TakePhis();
            break;
        }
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
        case IR::AbstractSyntaxNode::Type::Loop: // (begun with its header)
            break;
        case IR::AbstractSyntaxNode::Type::Repeat:
            ctx.Add("if(--loop{}<0 || !{}){{break;}}}}", ctx.num_safety_loop_vars++,
                    ctx.var_alloc.Consume(node.data.repeat.cond));
            break;
        default:
            throw NotImplementedException("AbstractSyntaxNode Type {}", node.type);
        }
    }
}

/*
 * (swvm) So many passes a loop makes in one invocation at the most (however often it is entered). The console has no such
 * limit, but Metal does not end a program that never does: it keeps the GPU even after its process is gone, and macOS
 * then ends the login session. A compute program may well go through a whole buffer in one invocation; the others have
 * one for each vertex or pixel, and a million passes in each of a screen's would take the GPU for minutes.
 */
constexpr int MostLoopPasses(Stage stage) {
    return stage == Stage::Compute ? 1 << 20 : 1 << 16;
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
    header += ctx.phi_declarations;
    for (u32 i = 0; i < ctx.num_safety_loop_vars; ++i) {
        header += std::format("int loop{}={};\n", i, MostLoopPasses(ctx.stage));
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

/*
 * (swvm) All phis of a block take their values at once, those of the block before: each has a variable its predecessors
 * write (PhiMove), copied to its own as the block begins. Written straight to its own, a value would be lost that the
 * next copy still needs (two phis changing places in a loop), or that is used after the loop.
 */
static EmitContext::PhiVar& DefinePhi(EmitContext& ctx, IR::Inst& phi) {
    const auto [it, first]{ctx.phis.try_emplace(&phi)};
    if (first) {
        it->second.name = ctx.var_alloc.PhiDefine(phi, phi.Type());
        it->second.next = std::format("phi{}", ctx.phis.size() - 1);
        const auto type_name{ctx.var_alloc.GetMslType(phi.Type())};
        ctx.phi_declarations += std::format("{} {}={}(0);\n", type_name, it->second.next, type_name);
    }
    return it->second;
}
void EmitPhi(EmitContext& ctx, IR::Inst& phi) {
    const size_t num_args{phi.NumArgs()};
    for (size_t i = 0; i < num_args; ++i) {
        const IR::Value arg{phi.Arg(i)};
        if (arg.IsImmediate() || !ctx.passed_on_phis.contains(arg.InstRecursive())) {
            ctx.var_alloc.Consume(arg);
        }
    }
    if (ctx.passed_on_phis.contains(&phi)) {
        return;
    }
    const EmitContext::PhiVar& var{DefinePhi(ctx, phi)};
    if (!var.name.empty()) {
        ctx.phi_copies += std::format("{}={};\n", var.name, var.next);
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
    const std::string next{DefinePhi(ctx, phi).next};
    ctx.var_alloc.Consume(IR::Value{&phi});
    ctx.Add("{}={};", next, ctx.var_alloc.Consume(value));
}
void EmitJoin(EmitContext&) { MslNotImplemented(); }
void EmitPrologue(EmitContext& ctx) {
    if (ctx.stage == Stage::Fragment && ctx.reads_coverage && ctx.runtime_info.eight_samples) {
        /* (swvm) Of 8 samples: this pass's four as Metal has them, the other's by the triangle's barycentrics there. */
        ctx.Add("uint swvm_coverage=swvm_own<<msl_state.first_sample;");
        if (ctx.runtime_info.eight_samples == 2) {
            ctx.Add("if(msl_state.total_samples>4u){{const float3 _bx=dfdx(swvm_bary)/16.0f,_by=dfdy(swvm_bary)/16.0f;"
                    "for(uint _s=0u;_s<4u;++_s){{const uint _n=_s+4u-msl_state.first_sample;"
                    "const float2 _l=float2(swvm_place(msl_state.sample_places,_n));"
                    "if(all(swvm_bary+_bx*_l.x+_by*_l.y>=0.0f))swvm_coverage|=1u<<_n;}}}}");
        }
    }
    if (ctx.stage == Stage::VertexA || ctx.stage == Stage::VertexB || ctx.stage == Stage::TessellationEval) {
        if (ctx.stage_in_unpacked) {
            ctx.Add("StageIn stage_in;{}", ctx.stage_in_unpack);
        }
        ctx.Add("stage_out.gl_Position=float4(0.0f,0.0f,0.0f,1.0f);");
        ctx.Add("stage_out.gl_PointSize=msl_state.point_size;");
        for (u32 i = 0; i < 32; ++i) {
            if (ctx.generic_outputs[i]) {
                ctx.Add("stage_out.out_attr{}=float4(0.0f,0.0f,0.0f,1.0f);", i);
            }
        }
    } else if (ctx.stage == Stage::Fragment && ctx.runtime_info.conservative) {
        /* (swvm) Conservative rasterization: the pixel's centre against its primitive's record (in 1/512 pixels). */
        ctx.Add("{{const uint2 _cb=uint2((gl_PrimitiveID&1023u)*5u,gl_PrimitiveID>>10);"
                "const int2 _cp=int2(gl_FragCoord.xy*512.0f);const int4 _bb=as_type<int4>(swvm_cons.read(_cb));"
                "bool _cin=_cp.x>=_bb.x&&_cp.y>=_bb.y&&_cp.x<=_bb.z&&_cp.y<=_bb.w;"
                "for(uint _e=1u;_e<5u;++_e){{const uint4 _ed=swvm_cons.read(_cb+uint2(_e,0u));"
                "_cin=_cin&&long(as_type<int>(_ed.x))*long(_cp.x)+long(as_type<int>(_ed.y))*long(_cp.y)<="
                "as_type<long>(uint2(_ed.z,_ed.w));}}"
                "if(!_cin)discard_fragment();}}");
    } else if (ctx.stage == Stage::Fragment && ctx.runtime_info.raster_samples) {
        /* (swvm) Mixed samples: the samples of the pixel (in 1/512 pixels) its primitive covers, as its record has it. */
        std::string samples;
        for (u32 s = 0; s < ctx.runtime_info.raster_samples; ++s) {
            const u32 loc = (ctx.runtime_info.sample_locations[s / 4] >> (8 * (s % 4))) & 0xff;
            samples += std::format("{}int2({},{})", s ? "," : "", (loc & 15) * 32, (loc >> 4) * 32);
        }
        ctx.Add("uint swvm_cov=0u;{{const uint2 _cb=uint2((gl_PrimitiveID&1023u)*5u,gl_PrimitiveID>>10);"
                "const int4 _bb=as_type<int4>(swvm_cons.read(_cb));uint4 _ed[4];"
                "for(uint _e=0u;_e<4u;++_e)_ed[_e]=swvm_cons.read(_cb+uint2(_e+1u,0u));"
                "const int2 _sl[{}]={{{}}};const int2 _pp=int2(floor(gl_FragCoord.xy))*512;"
                "for(uint _s=0u;_s<{}u;++_s){{const int2 _cp=_pp+_sl[_s];"
                "bool _cin=_cp.x>=_bb.x&&_cp.y>=_bb.y&&_cp.x<=_bb.z&&_cp.y<=_bb.w;"
                "for(uint _e=0u;_e<4u;++_e)_cin=_cin&&long(as_type<int>(_ed[_e].x))*long(_cp.x)+"
                "long(as_type<int>(_ed[_e].y))*long(_cp.y)<=as_type<long>(_ed[_e].zw);"
                "swvm_cov+=uint(_cin);}}}}"
                "if(swvm_cov==0u)discard_fragment();",
                ctx.runtime_info.raster_samples, samples, ctx.runtime_info.raster_samples);
    } else if (ctx.stage == Stage::Fragment && ctx.runtime_info.smooth) {
        /*
         * (swvm) Smoothed lines or points (tegra_gpu::smooth_primitives): the pixel centre's 5-bit coverage, from its
         * primitive's record (after the box: a line's ends, half width, A, S, A's drop across; a point's centre,
         * r^2 + a, 16 / (size + b)).
         */
        ctx.Add("uint swvm_cov=0u;{{const uint2 _cb=uint2((gl_PrimitiveID&1023u)*5u,gl_PrimitiveID>>10);"
                "const float4 _r0=as_type<float4>(swvm_cons.read(_cb+uint2(1u,0u)));"
                "const float4 _r1=as_type<float4>(swvm_cons.read(_cb+uint2(2u,0u)));"
                "const float2 _p=floor(gl_FragCoord.xy)+0.5f;");
        if (ctx.runtime_info.smooth == 1) {
            ctx.Add("const float2 _e=_r0.zw-_r0.xy;const float _l=length(_e);const float2 _u=_e/_l;"
                    "const float2 _q=_p-_r0.xy;const float _d=dot(_q,float2(-_u.y,_u.x)),_s=dot(_q,_u);"
                    "const int _nc=clamp(int(floor((_d>0.0f?_r1.y:_r1.y-_r1.w)+_r1.z*(_r1.x-abs(_d)))),0,15);"
                    "const float _a=clamp(0.66f-max(-_s,_s-_l),0.0f,1.0f);"
                    "swvm_cov=uint(floor(float(2*_nc+(_nc>=8?1:0))*_a));}}");
        } else if (ctx.runtime_info.smooth == 3) {
            /* (Conservative points: the record's centre and the bound of the floored offset's square.) */
            ctx.Add("const float2 _q=floor((_p-_r0.xy)*16.0f)*0.0625f;swvm_cov=dot(_q,_q)<=_r0.z?31u:0u;}}");
        } else {
            ctx.Add("const float2 _q=_p-_r0.xy;const int _n=clamp(int(floor((_r0.z-dot(_q,_q))*_r0.w)),0,15);"
                    "swvm_cov=uint(2*_n+(_n>=8?1:0));}}");
        }
        ctx.Add("if(swvm_cov==0u)discard_fragment();");
    } else if (ctx.stage == Stage::Geometry) {
        ctx.Add("stage_out.gl_Position=float4(0.0f,0.0f,0.0f,1.0f);");
        for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
            if (ctx.generic_outputs[i]) {
                ctx.Add("stage_out.out_attr{}=float4(0.0f,0.0f,0.0f,1.0f);", i);
            }
        }
    }
    if (ctx.stage == Stage::Fragment && ctx.runtime_info.fragment_skippable) {
        /* (swvm) RuntimeInfo::fragment_skippable: all but the program itself. */
        ctx.Add("#ifdef SWVM_NOT_RUN\n{{{}}}\n#endif", ctx.BuildReturnStatement());
    }
}
void EmitEpilogue(EmitContext&) {}
/* (swvm) Of the other stages, the invocation ends, with what it wrote before (measured of vertex and compute). */
void EmitDemoteToHelperInvocation(EmitContext& ctx) {
    ctx.Add("{}", ctx.stage == Stage::Fragment ? std::string{ctx.Discard()} : ctx.BuildReturnStatement());
}
/*
 * (swvm) The geometry kernel's: each vertex at the next of its part of the output, and its index after those before
 * it; a primitive counted when its strip has enough vertices. Past the program's most, none, as the hardware's.
 */
void EmitEmitVertex(EmitContext& ctx, const IR::Value& stream) {
    const std::string stream_value{ctx.var_alloc.Consume(stream)};
    if (ctx.stage != Stage::Geometry) {
        return;
    }
    /*
     * Streams past 0 are not drawn, only streamed out: their vertices with stream 0's (the program's most counts them
     * all), their indices past the drawn ones (UsesGeometryStreams).
     */
    const bool immediate = stream.IsImmediate();
    const std::string s = immediate ? std::format("{}u", stream.U32() & 3) : std::format("(uint({})&3u)", stream_value);
    const CaptureLayout& l = ctx.gs_out_layout;
    std::string code = std::format("if(gs_nv<{}u){{device float* _o=gs_out+(gs_vbase+gs_nv)*{}u;",
                                   ctx.gs_max_vertices, l.words);
    const auto put = [&](IR::Attribute a, const std::string& value) {
        if (l.Offset(a) >= 0) {
            code += std::format("_o[{}]={};", l.Offset(a), value);
        }
    };
    for (u32 c = 0; c < 4; ++c) {
        put(IR::Attribute::PositionX + c, std::format("stage_out.gl_Position.{}", "xyzw"[c]));
    }
    put(IR::Attribute::PointSize, "stage_out.gl_PointSize");
    put(IR::Attribute::PrimitiveId, "stage_out.gl_PrimitiveID");
    put(IR::Attribute::Layer, "stage_out.gl_Layer");
    put(IR::Attribute::ViewportIndex, "stage_out.gl_ViewportIndex");
    for (u32 c = 0; c < 8; ++c) {
        put(IR::Attribute::ClipDistance0 + c, std::format("stage_out.gl_ClipDistance[{}]", c));
    }
    for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
        for (u32 c = 0; c < 4 && ctx.generic_outputs[i]; ++c) {
            put(IR::Attribute::Generic0X + i * 4 + c, std::format("stage_out.out_attr{}.{}", i, "xyzw"[c]));
        }
    }
    const std::string drawn = std::format("gs_out_idx[gs_ibase+gs_ni]=gs_vbase+gs_nv;++gs_ni;"
                                          "if(++gs_strip>={}u){{++gs_prims;}}",
                                          ctx.gs_output_primitive_vertices);
    if (!ctx.gs_streams) {
        code += drawn + "++gs_nv;}";
    } else if (immediate && (stream.U32() & 3) == 0) {
        code += drawn + "++gs_nv;}";
    } else {
        const std::string other = std::format("gs_out_idx[gs_sbase+gs_ns]=(gs_vbase+gs_nv)|({}<<{}u);++gs_ns;"
                                              "++gs_sstrip[{}];",
                                              s, kGsStreamShift, s);
        code += immediate ? other + "++gs_nv;}" : std::format("if({}==0u){{{}}}else{{{}}}++gs_nv;}}", s, drawn, other);
    }
    ctx.Add("{}", code);
}

bool UsesGeometryStreams(const IR::Program& program) {
    if (program.stage != Stage::Geometry) {
        return false;
    }
    for (const IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::EmitVertex || inst.GetOpcode() == IR::Opcode::EndPrimitive) {
                const IR::Value stream = inst.Arg(0);
                if (!stream.IsImmediate() || stream.U32() != 0) {
                    return true;
                }
            }
        }
    }
    return false;
}
/* (swvm) A restart ends the strip (points have none). */
void EmitEndPrimitive(EmitContext& ctx, const IR::Value& stream) {
    const std::string stream_value{ctx.var_alloc.Consume(stream)};
    if (ctx.stage != Stage::Geometry) {
        return;
    }
    const bool immediate = stream.IsImmediate();
    const std::string s = immediate ? std::format("{}u", stream.U32() & 3) : std::format("(uint({})&3u)", stream_value);
    const std::string drawn = ctx.gs_output_primitive_vertices == 1
                                  ? std::string("gs_strip=0u;")
                                  : std::string("if(gs_strip!=0u){gs_out_idx[gs_ibase+gs_ni]=0xffffffffu;++gs_ni;"
                                                "gs_strip=0u;}");
    if (!ctx.gs_streams || (immediate && (stream.U32() & 3) == 0)) {
        ctx.Add("{{{}}}", drawn);
        return;
    }
    /* Another stream's strip ends (points have no ends to mark). */
    const std::string other =
        ctx.gs_output_primitive_vertices == 1
            ? std::format("gs_sstrip[{}]=0u;", s)
            : std::format("if(gs_sstrip[{0}]!=0u){{gs_out_idx[gs_sbase+gs_ns]={1}u|{0};++gs_ns;gs_sstrip[{0}]=0u;}}", s,
                          kGsStreamEnd);
    ctx.Add("{}", immediate ? other : std::format("if({}==0u){{{}}}else{{{}}}", s, drawn, other));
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
    ctx.AddU64("{}={};", inst, value);
}
void EmitBitCastF16U16(EmitContext&, IR::Inst&) { MslNotImplemented(); }
void EmitBitCastF32U32(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddF32("{}=utof({});", inst, value);
}
void EmitBitCastF64U64(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddF64("{}={};", inst, value);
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
    ctx.AddF64("{}=packUint2x32({});", inst, value);
}
void EmitUnpackDouble2x32(EmitContext& ctx, IR::Inst& inst, std::string_view value) {
    ctx.AddU32x2("{}=unpackUint2x32({});", inst, value);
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

// Floating point. (swvm) Doubles, and singles not rounded to nearest: soft_float.inc
void EmitFPRoundToHalf(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddF32("{}=utof(swvm_fhalf(ftou({}),{}u,{}));", inst, v, RoundingMode(inst),
               FlushesDenormals(inst));
}
void EmitFPAbs16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=abs({});", inst, v); }
void EmitFPAbs32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=abs({});", inst, v); }
void EmitFPAbs64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=({})&0x7ffffffffffffffful;", inst, v); }
void EmitFPAdd16(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF16x2("{}=({})+({});", inst, a, b); }
void EmitFPAdd32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    if (const u32 mode = RoundingMode(inst)) {
        return ctx.AddF32("{}=utof(swvm_fadd(ftou({}),ftou({}),{}u,{}));", inst, a, b, mode, FlushesDenormals(inst));
    }
    ctx.AddF32("{}=({})+({});", inst, a, b);
}
void EmitFPAdd64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF64("{}=swvm_dadd({},{},{}u);", inst, a, b, RoundingMode(inst)); }
void EmitFPFma16(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b, std::string_view c) { ctx.AddF16x2("{}=fma({},{},{});", inst, a, b, c); }
/* (swvm) @value, operand @i of a product with @other: 0 if that is, where @value may be infinite (zero_product_pass.cpp) */
static std::string Factor(const IR::Inst& inst, u32 i, std::string_view value, std::string_view other) {
    return inst.Flags<IR::FpControl>().zero_beats >> i & 1 ? std::format("(({})==0.0f?0.0f:({}))", other, value)
                                                           : std::string{value};
}
void EmitFPFma32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b, std::string_view c) {
    if (const u32 mode = RoundingMode(inst)) {
        return ctx.AddF32("{}=utof(swvm_ffma_z(ftou({}),ftou({}),ftou({}),{}u));", inst, a, b, c, mode);
    }
    ctx.AddF32("{}=fma({},{},{});", inst, Factor(inst, 0, a, b), Factor(inst, 1, b, a), c);
}
void EmitFPFma64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b, std::string_view c) { ctx.AddF64("{}=swvm_dfma({},{},{},{}u);", inst, a, b, c, RoundingMode(inst)); }
void EmitFPMax32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF32("{}=fmax({},{});", inst, a, b); }
void EmitFPMax64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF64("{}=swvm_dpick({},{},true);", inst, a, b); }
void EmitFPMin32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF32("{}=fmin({},{});", inst, a, b); }
void EmitFPMin64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF64("{}=swvm_dpick({},{},false);", inst, a, b); }
void EmitFPMul16(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF16x2("{}=({})*({});", inst, a, b); }
void EmitFPMul32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) {
    if (const u32 mode = RoundingMode(inst)) {
        return ctx.AddF32("{}=swvm_product({},{},{}u);", inst, a, b, mode);
    }
    switch (inst.Flags<IR::FpControl>().zero_beats) { // (swvm) zero_product_pass.cpp
    case 0:
        return ctx.AddF32("{}=({})*({});", inst, a, b);
    case 1:
        return ctx.AddF32("{}=({})==0.0f?0.0f:({})*({});", inst, b, a, b);
    case 2:
        return ctx.AddF32("{}=({})==0.0f?0.0f:({})*({});", inst, a, a, b);
    default:
        return ctx.AddF32("{}=(({})==0.0f||({})==0.0f)?0.0f:({})*({});", inst, a, b, a, b);
    }
}
void EmitFPMul64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddF64("{}=swvm_dmul({},{},{}u);", inst, a, b, RoundingMode(inst)); }
void EmitFPNeg16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=-({});", inst, v); }
void EmitFPNeg32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=-({});", inst, v); }
void EmitFPNeg64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=({})^0x8000000000000000ul;", inst, v); }
void EmitFPSin(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=sin({});", inst, v); }
void EmitFPCos(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=cos({});", inst, v); }
void EmitFPExp2(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=exp2({});", inst, v); }
void EmitFPLog2(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=log2({});", inst, v); }
void EmitFPRecip32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=1.0f/({});", inst, v); }
void EmitFPRecip64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=ulong(swvm_rcp64h(uint(({})>>32)))<<32;", inst, v); }
void EmitFPRecipSqrt32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=rsqrt({});", inst, v); }
void EmitFPRecipSqrt64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=ulong(swvm_rsq64h(uint(({})>>32)))<<32;", inst, v); }
void EmitFPSqrt(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=sqrt({});", inst, v); }
void EmitFPSaturate16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=saturate({});", inst, v); }
void EmitFPSaturate32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=saturate({});", inst, v); }
void EmitFPSaturate64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_dpick(swvm_dpick({},0ul,true),0x3ff0000000000000ul,false);", inst, v); }
void EmitFPClamp16(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view lo, std::string_view hi) { ctx.AddF16x2("{}=clamp({},{},{});", inst, v, lo, hi); }
void EmitFPClamp32(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view lo, std::string_view hi) { ctx.AddF32("{}=clamp({},{},{});", inst, v, lo, hi); }
void EmitFPClamp64(EmitContext& ctx, IR::Inst& inst, std::string_view v, std::string_view lo, std::string_view hi) { ctx.AddF64("{}=swvm_dpick(swvm_dpick({},{},true),{},false);", inst, v, lo, hi); }
void EmitFPRoundEven16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=rint({});", inst, v); }
void EmitFPRoundEven32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=rint({});", inst, v); }
void EmitFPRoundEven64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_dint({},0u);", inst, v); }
void EmitFPFloor16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=floor({});", inst, v); }
void EmitFPFloor32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=floor({});", inst, v); }
void EmitFPFloor64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_dint({},1u);", inst, v); }
void EmitFPCeil16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=ceil({});", inst, v); }
void EmitFPCeil32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=ceil({});", inst, v); }
void EmitFPCeil64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_dint({},2u);", inst, v); }
void EmitFPTrunc16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=trunc({});", inst, v); }
void EmitFPTrunc32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=trunc({});", inst, v); }
void EmitFPTrunc64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_dint({},3u);", inst, v); }

void EmitFPOrdEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})==({});", inst, a, b); }
void EmitFPOrdEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=swvm_dcmp({},{})==0;", inst, a, b); }
void EmitFPUnordEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=(({})==({}))||isnan({})||isnan({});", inst, a, b, a, b); }
void EmitFPUnordEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=(swvm_dcmp({},{})&1)==0;", inst, a, b); }
void EmitFPOrdNotEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdNotEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=(({})!=({}))&&!isnan({})&&!isnan({});", inst, a, b, a, b); }
void EmitFPOrdNotEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=(swvm_dcmp({},{})&1)!=0;", inst, a, b); }
void EmitFPUnordNotEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordNotEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})!=({});", inst, a, b); }
void EmitFPUnordNotEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=swvm_dcmp({},{})!=0;", inst, a, b); }
void EmitFPOrdLessThan16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdLessThan32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})<({});", inst, a, b); }
void EmitFPOrdLessThan64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=swvm_dcmp({},{})<0;", inst, a, b); }
void EmitFPUnordLessThan16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordLessThan32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})>=({}));", inst, a, b); }
void EmitFPUnordLessThan64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=((swvm_dcmp({},{})+1)&3)%3==0;", inst, a, b); }
void EmitFPOrdGreaterThan16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdGreaterThan32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})>({});", inst, a, b); }
void EmitFPOrdGreaterThan64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=swvm_dcmp({},{})==1;", inst, a, b); }
void EmitFPUnordGreaterThan16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordGreaterThan32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})<=({}));", inst, a, b); }
void EmitFPUnordGreaterThan64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=swvm_dcmp({},{})>=1;", inst, a, b); }
void EmitFPOrdLessThanEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdLessThanEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})<=({});", inst, a, b); }
void EmitFPOrdLessThanEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=swvm_dcmp({},{})<=0;", inst, a, b); }
void EmitFPUnordLessThanEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordLessThanEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})>({}));", inst, a, b); }
void EmitFPUnordLessThanEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=swvm_dcmp({},{})!=1;", inst, a, b); }
void EmitFPOrdGreaterThanEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPOrdGreaterThanEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=({})>=({});", inst, a, b); }
void EmitFPOrdGreaterThanEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=uint(swvm_dcmp({},{}))<2u;", inst, a, b); }
void EmitFPUnordGreaterThanEqual16(EmitContext&, std::string_view, std::string_view) { MslNotImplemented(); }
void EmitFPUnordGreaterThanEqual32(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=!(({})<({}));", inst, a, b); }
void EmitFPUnordGreaterThanEqual64(EmitContext& ctx, IR::Inst& inst, std::string_view a, std::string_view b) { ctx.AddU1("{}=swvm_dcmp({},{})>=0;", inst, a, b); }
void EmitFPIsNan16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU1("{}=any(isnan({}));", inst, v); }
void EmitFPIsNan32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU1("{}=isnan({});", inst, v); }
void EmitFPIsNan64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU1("{}=swvm_disnan({});", inst, v); }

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
    if (overflow) {
        /* (swvm) First: the sum may take the variable of an operand. */
        ctx.AddU1("{}=int(~(({})^({}))&(({})^(({})+({}))))<0;", *overflow, a, b, a, a, b);
        overflow->Invalidate();
    }
    if (carry) {
        ctx.uses_cc_carry = true;
        const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
        ctx.Add("{}=uaddCarry({},{},carry);", d, a, b);
        ctx.AddU1("{}=carry!=0u;", *carry);
        carry->Invalidate();
        EmitIntFlags(ctx, inst, d);
        return;
    }
    const auto d = ctx.var_alloc.Define(inst, MslVarType::U32);
    ctx.Add("{}=({})+({});", d, a, b);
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
    ctx.AddU32("{}=0u-({});", inst, v); // unsigned: Metal takes it that a signed one does not overflow
}
void EmitINeg64(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    ctx.AddU64("{}=0ul-({});", inst, v);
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
void EmitConvertS16F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(swvm_d2i({}));", inst, v); }
void EmitConvertS32F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(int(({}).x));", inst, v); }
void EmitConvertS32F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(int({}));", inst, v); }
void EmitConvertS32F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(swvm_d2i({}));", inst, v); }
void EmitConvertS64F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong(long(({}).x));", inst, v); }
void EmitConvertS64F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong(long({}));", inst, v); }
void EmitConvertS64F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=swvm_d2i({});", inst, v); }
void EmitConvertU16F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(ushort(({}).x));", inst, v); }
void EmitConvertU16F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(ushort({}));", inst, v); }
void EmitConvertU16F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(swvm_d2i({}));", inst, v); }
void EmitConvertU32F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(({}).x);", inst, v); }
void EmitConvertU32F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint({});", inst, v); }
void EmitConvertU32F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint(swvm_d2i({}));", inst, v); }
void EmitConvertU64F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong(({}).x);", inst, v); }
void EmitConvertU64F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong({});", inst, v); }
void EmitConvertU64F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=swvm_d2i({});", inst, v); }
void EmitConvertU64U32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU64("{}=ulong({});", inst, v); }
void EmitConvertU32U64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddU32("{}=uint({});", inst, v); }
void EmitConvertF16F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF16x2("{}=half2(half({}),half(0));", inst, v); }
void EmitConvertF32F16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(({}).x);", inst, v); }
void EmitConvertF32F64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=utof(swvm_d2f({},{}u,false));", inst, v, RoundingMode(inst)); }
void EmitConvertF64F32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_f2d(ftou({}));", inst, v); }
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
void EmitConvertF32S32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    if (const u32 mode = RoundingMode(inst)) {
        return ctx.AddF32("{}=utof(swvm_i2f32({},{}u));", inst, v, mode);
    }
    ctx.AddF32("{}=float(int({}));", inst, v);
}
void EmitConvertF32S64(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    if (const u32 mode = RoundingMode(inst)) {
        return ctx.AddF32("{}=utof(swvm_i2f({},{}u));", inst, v, mode);
    }
    ctx.AddF32("{}=float(long({}));", inst, v);
}
void EmitConvertF32U8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(uchar({}));", inst, v); }
void EmitConvertF32U16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF32("{}=float(ushort({}));", inst, v); }
void EmitConvertF32U32(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    if (const u32 mode = RoundingMode(inst)) {
        return ctx.AddF32("{}=utof(swvm_u2f32({},false,{}u));", inst, v, mode);
    }
    ctx.AddF32("{}=float({});", inst, v);
}
void EmitConvertF32U64(EmitContext& ctx, IR::Inst& inst, std::string_view v) {
    if (const u32 mode = RoundingMode(inst)) {
        return ctx.AddF32("{}=utof(swvm_u2f({},false,{}u));", inst, v, mode);
    }
    ctx.AddF32("{}=float({});", inst, v);
}
void EmitConvertF64S8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_i2d(ulong(long(char({}))),{}u);", inst, v, RoundingMode(inst)); }
void EmitConvertF64S16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_i2d(ulong(long(short({}))),{}u);", inst, v, RoundingMode(inst)); }
void EmitConvertF64S32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_i2d(ulong(long(int({}))),{}u);", inst, v, RoundingMode(inst)); }
void EmitConvertF64S64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_i2d({},{}u);", inst, v, RoundingMode(inst)); }
void EmitConvertF64U8(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_u2d(uchar({}),false,{}u);", inst, v, RoundingMode(inst)); }
void EmitConvertF64U16(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_u2d(ushort({}),false,{}u);", inst, v, RoundingMode(inst)); }
void EmitConvertF64U32(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_u2d({},false,{}u);", inst, v, RoundingMode(inst)); }
void EmitConvertF64U64(EmitContext& ctx, IR::Inst& inst, std::string_view v) { ctx.AddF64("{}=swvm_u2d({},false,{}u);", inst, v, RoundingMode(inst)); }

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

std::string EmitMSL(const RuntimeInfo& runtime_info, IR::Program& program,
                    Bindings& bindings, VertexCapture capture, bool passthrough) {
    EmitContext ctx{program, bindings, runtime_info, capture};
    Precolor(ctx, program);
    HoldThroughLoops(program);
    EmitCode(ctx, program);

    if (program.stage == Stage::Fragment) {
        /*
         * (swvm) Compiled with SWVM_COUNT_FRAGMENTS (the renderer's, while PS_INVOCATIONS is counted): each
         * invocation counted at msl_state.fragment_counter (64 bits, carried), with the early tests that leave all
         * as it is (EarlyTestsUnchanged) where the pipeline allows them (SWVM_EARLY_ALLOWED: no alpha to coverage).
         */
        ctx.header += "#if defined(SWVM_COUNT_FRAGMENTS) && defined(SWVM_EARLY_ALLOWED)\n"
                      "#define SWVM_EARLY_TESTS [[early_fragment_tests]]\n"
                      "#else\n"
                      "#define SWVM_EARLY_TESTS\n"
                      "#endif\n";
    }
    ctx.header += ctx.BuildEntrySignature(program.shared_memory_size);
    if (program.stage == Stage::Fragment) {
        /* (Of 8 samples, with the first four: a fragment of the later four alone goes uncounted.) */
        ctx.header += "#ifdef SWVM_COUNT_FRAGMENTS\n";
        ctx.header += ctx.runtime_info.eight_samples ? "if (msl_state.first_sample == 0u && " : "if (";
        ctx.header += "!simd_is_helper_thread()) { device atomic_uint* swvm_fc = reinterpret_cast<device "
                      "atomic_uint*>(msl_state.fragment_counter); if (atomic_fetch_add_explicit(swvm_fc, 1u, "
                      "memory_order_relaxed) == 0xffffffffu) atomic_fetch_add_explicit(swvm_fc + 1, 1u, "
                      "memory_order_relaxed); }\n"
                      "#endif\n";
        /* (swvm) Polygon offset's slope (RuntimeInfo::depth_bias), before anything discards. */
        if (ctx.runtime_info.depth_bias && !program.info.stores_frag_depth) {
            ctx.header += "const float swvm_zslope = max(abs(dfdx(gl_FragCoord.z)), abs(dfdy(gl_FragCoord.z)));\n";
        }
    }
    if (program.local_memory_size > 0) {
        ctx.header += std::format("uint lmem[{}];\n", ctx.local_words);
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
    if (program.stage == Stage::Geometry) {
        ctx.code += ctx.BuildGsPassthrough(ctx.gs_out_layout);
    } else if (passthrough) {
        ctx.code += ctx.BuildGsPassthrough(CaptureLayout(program.info.stores, false));
    }
    if (program.stage == Stage::TessellationControl) {
        ctx.code += ctx.BuildTessFactors();
    }
    return ctx.code;
}

} // namespace Shader::Backend::MSL
