/*
 * Tegra X1 GM20B GPU core: OpenGL renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <memory>

#include "../renderer.h"

namespace tegra_gpu {
class Core;
}

namespace tegra_gpu::gl {

/* Must be created, used and destroyed on the thread owning the GL context. */
std::unique_ptr<Renderer> make_renderer(Core &core);

} // namespace tegra_gpu::gl
