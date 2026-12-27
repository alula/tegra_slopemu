/*
 * Tegra X1 GM20B GPU core: how a vertex program finds its position (coverage.h), from its translation.
 */
#include "coverage.h"

#include <bit>
#include <optional>
#include <utility>
#include <vector>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/ir/value.h"

namespace tegra_gpu {

namespace {

namespace IR = Shader::IR;

using Op = ScreenPosition::Op;

/* The step of @out that finds @value (each instruction's once: @done), or none. */
std::optional<uint8_t> add_steps(ScreenPosition &out, std::vector<std::pair<const IR::Inst *, uint8_t>> &done,
                                 const IR::Value &value, int depth = 0)
{
    const IR::Value v = value.Resolve();
    const auto add = [&](Op op, std::array<uint8_t, 3> from, uint32_t constant = 0) -> std::optional<uint8_t> {
        if (out.steps == ScreenPosition::kMaxSteps) {
            return std::nullopt;
        }
        out.step[out.steps] = { op, { from[0], from[1], from[2] }, constant };
        return out.steps++;
    };
    if (v.IsImmediate()) {
        switch (v.Type()) {
        case IR::Type::F32: return add(Op::Constant, {}, std::bit_cast<uint32_t>(v.F32()));
        case IR::Type::U32: return add(Op::Constant, {}, v.U32());
        default: return std::nullopt;
        }
    }
    const IR::Inst *const i = v.InstRecursive();
    for (const auto &[inst, step] : done) {
        if (inst == i) {
            return step;
        }
    }
    if (depth > 48) {
        return std::nullopt;
    }
    const auto took = [&](Op op, size_t args) -> std::optional<uint8_t> {
        std::array<uint8_t, 3> from{};
        for (size_t n = 0; n < args; n++) {
            const auto step = add_steps(out, done, i->Arg(n), depth + 1);
            if (!step) {
                return std::nullopt;
            }
            from[n] = *step;
        }
        return add(op, from);
    };
    std::optional<uint8_t> step;
    switch (i->GetOpcode()) {
    case IR::Opcode::GetAttribute: {
        const IR::Attribute a = i->Arg(0).Attribute();
        if (IR::IsGeneric(a)) {
            step = add(Op::Attribute, { uint8_t(IR::GenericAttributeIndex(a)), uint8_t(IR::GenericAttributeElement(a)) });
        }
        break;
    }
    case IR::Opcode::GetCbufU32:
    case IR::Opcode::GetCbufF32: {
        const IR::Value buffer = i->Arg(0), offset = i->Arg(1);
        if (buffer.IsImmediate() && offset.IsImmediate() && buffer.U32() < 32 && !(offset.U32() & 3)) {
            step = add(Op::Uniform, { uint8_t(buffer.U32()) }, offset.U32());
        }
        break;
    }
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::BitCastU32F32: step = add_steps(out, done, i->Arg(0), depth + 1); break;
    case IR::Opcode::FPNeg32: step = took(Op::Neg, 1); break;
    case IR::Opcode::FPAbs32: step = took(Op::Abs, 1); break;
    case IR::Opcode::FPSaturate32: step = took(Op::Saturate, 1); break;
    case IR::Opcode::FPRecip32: step = took(Op::Recip, 1); break;
    case IR::Opcode::FPMin32: step = took(Op::Min, 2); break;
    case IR::Opcode::FPMax32: step = took(Op::Max, 2); break;
    case IR::Opcode::FPMul32: step = took(Op::Mul, 2); break;
    case IR::Opcode::FPAdd32: step = took(Op::Add, 2); break;
    case IR::Opcode::FPFma32: step = took(Op::Fma, 3); break;
    /* (Ordered or not: what is not a number ends it.) */
    case IR::Opcode::FPOrdEqual32:
    case IR::Opcode::FPUnordEqual32: step = took(Op::Equal, 2); break;
    case IR::Opcode::FPOrdNotEqual32:
    case IR::Opcode::FPUnordNotEqual32: step = took(Op::NotEqual, 2); break;
    case IR::Opcode::FPOrdLessThan32:
    case IR::Opcode::FPUnordLessThan32: step = took(Op::Less, 2); break;
    case IR::Opcode::FPOrdGreaterThan32:
    case IR::Opcode::FPUnordGreaterThan32: step = took(Op::Greater, 2); break;
    case IR::Opcode::FPOrdLessThanEqual32:
    case IR::Opcode::FPUnordLessThanEqual32: step = took(Op::LessEqual, 2); break;
    case IR::Opcode::FPOrdGreaterThanEqual32:
    case IR::Opcode::FPUnordGreaterThanEqual32: step = took(Op::GreaterEqual, 2); break;
    case IR::Opcode::SelectU32:
    case IR::Opcode::SelectF32: step = took(Op::Select, 3); break;
    default: break;
    }
    if (step) {
        done.emplace_back(i, *step);
    }
    return step;
}

} // namespace

ScreenPosition screen_position(const IR::Program &program)
{
    ScreenPosition out;
    /* Its position's components, each set at most once, where nothing the program decides leaves it out. */
    const IR::Inst *set[4] = {};
    int depth = 0;
    bool left = false; /* it may have ended before here (as after a jump by a table: what no entry leads to) */
    for (const IR::AbstractSyntaxNode &node : program.syntax_list) {
        using Type = IR::AbstractSyntaxNode::Type;
        switch (node.type) {
        case Type::Block:
            for (const IR::Inst &inst : node.data.block->Instructions()) {
                if (inst.GetOpcode() == IR::Opcode::SetAttributeIndexed) {
                    return out;
                }
                if (inst.GetOpcode() != IR::Opcode::SetAttribute) {
                    continue;
                }
                const uint32_t c = uint32_t(inst.Arg(0).Attribute()) - uint32_t(IR::Attribute::PositionX);
                if (c < 4) {
                    if (depth || left || set[c]) {
                        return out;
                    }
                    set[c] = &inst;
                }
            }
            break;
        case Type::If:
        case Type::Loop:
            depth++;
            break;
        case Type::EndIf:
        case Type::Repeat:
            depth--;
            break;
        case Type::Return:
        case Type::Unreachable:
            left = true; /* (what is set after it, not always) */
            break;
        case Type::Break:
            break;
        }
    }
    std::vector<std::pair<const IR::Inst *, uint8_t>> done;
    for (int c = 0; c < 4; c++) {
        /* (Not set: 0, 0, 0, 1.) */
        const auto step = add_steps(out, done, set[c] ? set[c]->Arg(1) : IR::Value{ c == 3 ? 1.0f : 0.0f });
        if (!step) {
            return out;
        }
        out.out[c] = *step;
    }
    out.known = true;
    return out;
}

} // namespace tegra_gpu
