// SPDX-License-Identifier: GPL-2.0-or-later

// Replaces yuzu's common/settings.h for the vendored shader recompiler. Only the fields the
// recompiler reads are provided, as plain values. The embedding code may change them before
// translating shaders.

#pragma once

#include "common/common_types.h"

namespace Settings {

struct ResolutionScalingInfo {
    bool active{false};
    u32 up_scale{1};
    u32 down_shift{0};
    f32 up_factor{1.0f};
    f32 down_factor{1.0f};
};

struct Values {
    ResolutionScalingInfo resolution_info;
    bool renderer_debug{false};
    bool disable_shader_loop_safety_checks{false};
};

extern Values values;

} // namespace Settings
