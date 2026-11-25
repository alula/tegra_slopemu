/*
 * Tegra X1 GM20B GPU core: Metal renderer (macOS).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <memory>
#include <string>

#include "../renderer.h"

namespace tegra_gpu {
class Core;
}

namespace tegra_gpu::metal {

std::unique_ptr<Renderer> make_renderer(Core &core, std::string &error);

} // namespace tegra_gpu::metal
