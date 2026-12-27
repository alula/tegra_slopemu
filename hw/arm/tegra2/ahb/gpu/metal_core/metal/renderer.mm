/*
 * Tegra X1 GM20B GPU core: Metal renderer (macOS / Apple Silicon UMA).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal {

namespace {

std::mutex g_shared_mutex;
id<MTLDevice> g_shared_device = nil;
id<MTLCommandQueue> g_shared_queue = nil;

} // namespace

using impl::MetalRenderer;

std::unique_ptr<Renderer> make_renderer(Core &core, std::string &error)
{
    @autoreleasepool {
        std::lock_guard lock(g_shared_mutex);
        if (!g_shared_device) {
            g_shared_device = MTLCreateSystemDefaultDevice();
            if (!g_shared_device) {
                error = "no Metal device available";
                return nullptr;
            }
            g_shared_queue = [g_shared_device newCommandQueue];
            if (!g_shared_queue) {
                error = "failed to create Metal command queue";
                return nullptr;
            }
        }
        core.log("gpu: renderer Metal (%s, UMA=%s)",
                 [[g_shared_device name] UTF8String],
                 [g_shared_device hasUnifiedMemory] ? "yes" : "no");
        return std::make_unique<MetalRenderer>(core, g_shared_device, g_shared_queue);
    }
}

} // namespace tegra_gpu::metal

extern "C" {

/* For the display compositor (dc_metal.mm). */
void *tegra_metal_shared_device(void)
{
    std::lock_guard lock(tegra_gpu::metal::g_shared_mutex);
    if (!tegra_gpu::metal::g_shared_device) {
        tegra_gpu::metal::g_shared_device = MTLCreateSystemDefaultDevice();
        if (tegra_gpu::metal::g_shared_device) {
            tegra_gpu::metal::g_shared_queue =
                [tegra_gpu::metal::g_shared_device newCommandQueue];
        }
    }
    return (__bridge void *)tegra_gpu::metal::g_shared_device;
}

void *tegra_metal_shared_queue(void)
{
    (void)tegra_metal_shared_device();
    std::lock_guard lock(tegra_gpu::metal::g_shared_mutex);
    return (__bridge void *)tegra_gpu::metal::g_shared_queue;
}

} // extern "C"
