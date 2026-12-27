#include <unordered_set>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/ir/opcodes.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"

// (swvm) Zero times anything is 0 in the console's shaders, infinity and what is not a number too: FMUL and FFMA in the
// state its drivers set up (measured in fragment and compute programs; games' SET_BLEND_FLOAT_OPTION is the same).
// normalize(0) is 0 there, and pow(0, 0) 1. Metal's product is not a number, and its test costs an instruction, so only
// products are tested that take what RCP, RSQ or LG2 give, infinity of 0: directly, or by way of choices, minima and
// maxima, and products with constants and uniforms. (By way of any sum or product it is most of what a lit surface's shader does.)

namespace Shader::Optimization {
namespace {
/// Whether @value is a constant or a uniform
bool IsUniform(const IR::Value& value) {
    if (value.IsImmediate()) {
        return true;
    }
    const IR::Inst& inst{*value.InstRecursive()};
    switch (inst.GetOpcode()) {
    case IR::Opcode::GetCbufF32:
    case IR::Opcode::GetCbufU32:
        return true;
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPAbs32:
        return IsUniform(inst.Arg(0));
    default:
        return false;
    }
}

/// Whether @inst passes an infinity of its operands on
bool PassesOn(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::Phi:
    case IR::Opcode::Identity:
    case IR::Opcode::BitCastF32U32: // (registers are words: so are their phis)
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::SelectU32:
    case IR::Opcode::SelectF32:
    case IR::Opcode::FPAbs32:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPMax32:
    case IR::Opcode::FPMin32:
        return true;
    case IR::Opcode::FPMul32:
        return IsUniform(inst.Arg(0)) || IsUniform(inst.Arg(1));
    default:
        return false;
    }
}
} // Anonymous namespace

void ZeroProductPass(IR::Program& program) {
    std::unordered_set<const IR::Inst*> infinite;
    const auto may_be{[&](const IR::Value& value) {
        return !value.IsImmediate() && infinite.contains(value.InstRecursive());
    }};
    // (Each round but the last adds to the set: phis take values of later blocks.)
    for (bool more = true; more;) {
        more = false;
        for (IR::Block* const block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                bool found{};
                switch (inst.GetOpcode()) {
                case IR::Opcode::FPRecip32:
                case IR::Opcode::FPRecipSqrt32:
                case IR::Opcode::FPLog2:
                    found = true;
                    break;
                default:
                    for (size_t i = 0; PassesOn(inst) && i < inst.NumArgs(); ++i) {
                        found = found || may_be(inst.Arg(i));
                    }
                    break;
                }
                more = found && infinite.insert(&inst).second || more;
            }
        }
        if (infinite.empty()) {
            return;
        }
    }
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() != IR::Opcode::FPMul32 && inst.GetOpcode() != IR::Opcode::FPFma32) {
                continue;
            }
            auto control{inst.Flags<IR::FpControl>()};
            // (A constant other than 0 beats nothing.)
            const auto beaten{[&](size_t operand, size_t other) {
                return may_be(inst.Arg(operand)) && (!inst.Arg(other).IsImmediate() || inst.Arg(other).F32() == 0.0f);
            }};
            control.zero_beats = static_cast<u8>((beaten(0, 1) ? 1 : 0) | (beaten(1, 0) ? 2 : 0));
            if (control.zero_beats != 0) {
                inst.SetFlags(control);
            }
        }
    }
}

} // namespace Shader::Optimization
