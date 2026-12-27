// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <iterator>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {

// (Of immediates, their bits: 0.0 and -0.0 are equal as numbers, and a NaN not even to itself.)
static bool IsSame(const IR::Value& a, const IR::Value& b) {
    if (a.IsImmediate() && b.IsImmediate() && !a.IsEmpty() && !b.IsEmpty() && a.Type() == b.Type()) {
        if (a.Type() == IR::Type::F32) {
            return std::bit_cast<u32>(a.F32()) == std::bit_cast<u32>(b.F32());
        }
        if (a.Type() == IR::Type::F64) {
            return std::bit_cast<u64>(a.F64()) == std::bit_cast<u64>(b.F64());
        }
    }
    return a == b;
}

// (swvm) Phis that only pass one value on, replaced by it. The SSA pass finds those whose operands are the same; not those
// made so by others' going, nor those that only pass it to each other (a register a loop within loops never writes), which
// with many registers and branches were most of a program. So here all are taken to be copies until two different values
// meet in one, until nothing changes.
void PhiCopyPass(IR::Program& program) {
    std::vector<IR::Inst*> phis;
    std::unordered_map<IR::Inst*, IR::Value> copy_of; // (empty: nothing known to reach it yet)
    for (auto block{program.post_order_blocks.rbegin()}; block != program.post_order_blocks.rend(); ++block) {
        for (IR::Inst& inst : (*block)->Instructions()) {
            if (IR::IsPhi(inst)) {
                phis.push_back(&inst);
                copy_of.emplace(&inst, IR::Value{});
            }
        }
    }
    const auto value_of{[&](const IR::Value& arg) {
        const auto it{copy_of.find(arg.TryInstRecursive())};
        return it == copy_of.end() ? arg.Resolve() : it->second;
    }};
    for (bool changed{true}; changed;) {
        changed = false;
        for (IR::Inst* const phi : phis) {
            IR::Value& now{copy_of.find(phi)->second};
            const IR::Value self{phi};
            if (IsSame(now, self)) {
                continue;
            }
            IR::Value same;
            for (size_t i = 0; i < phi->NumArgs(); ++i) {
                const IR::Value value{value_of(phi->Arg(i))};
                if (value.IsEmpty() || IsSame(value, same)) {
                    continue;
                }
                if (!same.IsEmpty()) {
                    same = self;
                    break;
                }
                same = value;
            }
            if (!IsSame(same, now)) {
                now = same;
                changed = true;
            }
        }
    }
    // (Every use of one is given the value itself: they are left with none, for the next pass to remove.)
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            for (size_t i = 0; i < inst.NumArgs(); ++i) {
                const auto it{copy_of.find(inst.Arg(i).TryInstRecursive())};
                if (it != copy_of.end() && !it->second.IsEmpty() && !IsSame(it->second, IR::Value{it->first})) {
                    inst.SetArg(i, it->second);
                }
            }
        }
    }
}

// (swvm) All that nothing with an effect uses, however it uses itself (phis of a loop that only feed each other).
void DeadCodeEliminationPass(IR::Program& program) {
    std::unordered_set<IR::Inst*> live;
    std::vector<IR::Inst*> to_visit;
    const auto keep{[&](IR::Inst* inst) {
        if (live.insert(inst).second) {
            to_visit.push_back(inst);
        }
    }};
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.MayHaveSideEffects()) {
                keep(&inst);
            }
        }
    }
    while (!to_visit.empty()) {
        IR::Inst* const inst{to_visit.back()};
        to_visit.pop_back();
        for (size_t i = 0; i < inst->NumArgs(); ++i) {
            // (Not resolved: an Identity is kept too, for what uses it by it.)
            const IR::Value arg{inst->Arg(i)};
            if (arg.IsIdentity() || (!arg.IsEmpty() && !arg.IsImmediate())) {
                keep(arg.Inst());
            }
        }
    }
    // Their uses of each other first, then they themselves
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!live.contains(&inst)) {
                inst.Invalidate();
            }
        }
    }
    for (IR::Block* const block : program.post_order_blocks) {
        for (auto it{block->begin()}; it != block->end();) {
            it = live.contains(&*it) ? std::next(it) : block->Instructions().erase(it);
        }
    }
}

} // namespace Shader::Optimization
