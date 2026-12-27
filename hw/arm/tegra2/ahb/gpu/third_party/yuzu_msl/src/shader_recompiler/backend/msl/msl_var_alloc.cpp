// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <bit>
#include <cmath>
#include <algorithm>
#include <format>
#include <string>
#include <string_view>

#include "shader_recompiler/backend/msl/msl_var_alloc.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/value.h"

namespace Shader::Backend::MSL {
namespace {

std::string TypePrefix(MslVarType type) {
    switch (type) {
    case MslVarType::U1:
        return "b_";
    case MslVarType::F16x2:
        return "h2_";
    case MslVarType::U32:
        return "u_";
    case MslVarType::F32:
        return "f_";
    case MslVarType::U64:
        return "u64_";
    case MslVarType::F64:
        return "d_";
    case MslVarType::U32x2:
        return "u2_";
    case MslVarType::F32x2:
        return "f2_";
    case MslVarType::U32x3:
        return "u3_";
    case MslVarType::F32x3:
        return "f3_";
    case MslVarType::U32x4:
        return "u4_";
    case MslVarType::F32x4:
        return "f4_";
    case MslVarType::PrecF32:
        return "pf_";
    case MslVarType::PrecF64:
        return "pd_";
    case MslVarType::Void:
        return "";
    default:
        throw NotImplementedException("Type {}", type);
    }
}

std::string FormatFloat(std::string_view value) {
    if (value == "nan" || value == "-nan") {
        return "utof(0x7fc00000u)";
    }
    if (value == "inf") {
        return "utof(0x7f800000u)";
    }
    if (value == "-inf") {
        return "utof(0xff800000u)";
    }
    if (value.find_first_of('e') != std::string_view::npos ||
        value.find_first_of('E') != std::string_view::npos) {
        return std::format("float({})", value);
    }
    const bool needs_dot{value.find_first_of('.') == std::string_view::npos};
    const bool needs_suffix{!value.ends_with('f')};
    return std::format("{}{}{}", value, needs_dot ? "." : "", needs_suffix ? "f" : "");
}

std::string MakeImm(const IR::Value& value) {
    switch (value.Type()) {
    case IR::Type::U1:
        return value.U1() ? "true" : "false";
    case IR::Type::U32:
        return std::format("{}u", value.U32());
    case IR::Type::F32:
        /* (swvm) A NaN as its own bits: the value may be an integer's (a raw register written to an integer target). */
        if (std::isnan(value.F32())) {
            return std::format("utof(0x{:08x}u)", std::bit_cast<u32>(value.F32()));
        }
        return FormatFloat(std::format("{}", value.F32()));
    case IR::Type::U64:
        return std::format("{}ull", value.U64());
    case IR::Type::F64:
        return std::format("0x{:x}ul", std::bit_cast<u64>(value.F64())); // (swvm) soft_float.inc
    case IR::Type::Void:
        return "";
    default:
        throw NotImplementedException("Immediate type {}", value.Type());
    }
}

} // namespace

std::string VarAlloc::Representation(u32 index, MslVarType type) const {
    return std::format("{}{}", TypePrefix(type), index);
}

std::string VarAlloc::Representation(Id id) const {
    return Representation(id.index, id.type);
}

std::string VarAlloc::Define(IR::Inst& inst, MslVarType type) {
    if (inst.HasUses()) {
        inst.SetDefinition<Id>(Alloc(type));
        return Representation(inst.Definition<Id>());
    }
    Id id{};
    id.type.Assign(type);
    GetUseTracker(type).uses_temp = true;
    inst.SetDefinition<Id>(id);
    return 't' + Representation(inst.Definition<Id>());
}

std::string VarAlloc::Define(IR::Inst& inst, IR::Type type) {
    return Define(inst, RegType(type));
}

std::string VarAlloc::PhiDefine(IR::Inst& inst, IR::Type type) {
    return AddDefine(inst, RegType(type));
}

std::string VarAlloc::AddDefine(IR::Inst& inst, MslVarType type) {
    if (inst.HasUses()) {
        inst.SetDefinition<Id>(Alloc(type));
        return Representation(inst.Definition<Id>());
    }
    return "";
}

std::string VarAlloc::Consume(const IR::Value& value) {
    return value.IsImmediate() ? MakeImm(value) : ConsumeInst(*value.InstRecursive());
}

std::string VarAlloc::ConsumeInst(IR::Inst& inst) {
    const Id id = inst.Definition<Id>();
    inst.DestructiveRemoveUsage();
    if (!inst.HasUses()) {
        if (id.is_valid == 0) {
            throw LogicError("Freeing invalid variable from opcode {}", inst.GetOpcode());
        }
        Free(id);
    }
    return Representation(id);
}

std::string VarAlloc::GetMslType(MslVarType type) const {
    switch (type) {
    case MslVarType::U1:
        return "bool";
    case MslVarType::F16x2:
        return "half2";
    case MslVarType::U32:
        return "uint";
    case MslVarType::F32:
    case MslVarType::PrecF32:
        return "float";
    case MslVarType::F64:
    case MslVarType::PrecF64:
    case MslVarType::U64:
        return "ulong";
    case MslVarType::U32x2:
        return "uint2";
    case MslVarType::F32x2:
        return "float2";
    case MslVarType::U32x3:
        return "uint3";
    case MslVarType::F32x3:
        return "float3";
    case MslVarType::U32x4:
        return "uint4";
    case MslVarType::F32x4:
        return "float4";
    case MslVarType::Void:
        return "void";
    default:
        throw NotImplementedException("MslVarType {}", type);
    }
}

std::string VarAlloc::GetMslType(IR::Type type) const {
    return GetMslType(RegType(type));
}

Id VarAlloc::Alloc(MslVarType type) {
    auto& use_tracker{GetUseTracker(type)};
    const auto num_vars{use_tracker.var_use.size()};
    for (size_t var = 0; var < num_vars; ++var) {
        if (use_tracker.var_use[var]) {
            continue;
        }
        use_tracker.num_used = std::max(use_tracker.num_used, var + 1);
        use_tracker.var_use[var] = true;
        Id ret{};
        ret.is_valid.Assign(1);
        ret.type.Assign(type);
        ret.index.Assign(static_cast<u32>(var));
        return ret;
    }
    use_tracker.var_use.push_back(true);
    Id ret{};
    ret.is_valid.Assign(1);
    ret.type.Assign(type);
    ret.index.Assign(static_cast<u32>(use_tracker.num_used));
    ++use_tracker.num_used;
    return ret;
}

void VarAlloc::Free(Id id) {
    if (id.is_valid == 0) {
        throw LogicError("Freeing invalid variable");
    }
    auto& use_tracker{GetUseTracker(id.type)};
    use_tracker.var_use[id.index] = false;
}

MslVarType VarAlloc::RegType(IR::Type type) const {
    switch (type) {
    case IR::Type::U1:
        return MslVarType::U1;
    case IR::Type::F16x2:
        return MslVarType::F16x2;
    case IR::Type::U32:
        return MslVarType::U32;
    case IR::Type::F32:
        return MslVarType::F32;
    case IR::Type::U64:
        return MslVarType::U64;
    case IR::Type::F64:
        return MslVarType::F64;
    case IR::Type::U32x2:
        return MslVarType::U32x2;
    case IR::Type::F32x2:
        return MslVarType::F32x2;
    case IR::Type::U32x3:
        return MslVarType::U32x3;
    case IR::Type::F32x3:
        return MslVarType::F32x3;
    case IR::Type::U32x4:
        return MslVarType::U32x4;
    case IR::Type::F32x4:
        return MslVarType::F32x4;
    default:
        throw NotImplementedException("IR type {}", type);
    }
}

const VarAlloc::UseTracker& VarAlloc::GetUseTracker(MslVarType type) const {
    return const_cast<VarAlloc*>(this)->GetUseTracker(type);
}

VarAlloc::UseTracker& VarAlloc::GetUseTracker(MslVarType type) {
    switch (type) {
    case MslVarType::U1:
        return var_bool;
    case MslVarType::F16x2:
        return var_f16x2;
    case MslVarType::U32:
        return var_u32;
    case MslVarType::F32:
        return var_f32;
    case MslVarType::U64:
        return var_u64;
    case MslVarType::F64:
        return var_f64;
    case MslVarType::U32x2:
        return var_u32x2;
    case MslVarType::F32x2:
        return var_f32x2;
    case MslVarType::U32x3:
        return var_u32x3;
    case MslVarType::F32x3:
        return var_f32x3;
    case MslVarType::U32x4:
        return var_u32x4;
    case MslVarType::F32x4:
        return var_f32x4;
    case MslVarType::PrecF32:
        return var_precf32;
    case MslVarType::PrecF64:
        return var_precf64;
    default:
        throw NotImplementedException("MslVarType {}", type);
    }
}

} // namespace Shader::Backend::MSL
