// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Replaces yuzu's common/logging/formatter.h, which provided a generic fmt::formatter for enums.
// This is the std::format equivalent: enums are formatted as their underlying integer.

#pragma once

#include <format>
#include <type_traits>

template <typename T>
    requires std::is_enum_v<T>
struct std::formatter<T, char> : std::formatter<std::underlying_type_t<T>, char> {
    template <typename FormatContext>
    auto format(const T& value, FormatContext& ctx) const {
        return std::formatter<std::underlying_type_t<T>, char>::format(
            static_cast<std::underlying_type_t<T>>(value), ctx);
    }
};
