// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstdint>
#include <span>

namespace Tegra::Texture::ASTC {

/*
 * (swvm) Decodes ASTC blocks as the console samples them (astc_full): linear to RGBA16 unorm at fp16's precision,
 * sRGB to RGBA8 (the top byte of each 16-bit channel).
 */
void Decompress(std::span<const uint8_t> data, uint32_t width, uint32_t height, uint32_t depth,
                uint32_t block_width, uint32_t block_height, bool srgb, std::span<uint8_t> output);

} // namespace Tegra::Texture::ASTC
