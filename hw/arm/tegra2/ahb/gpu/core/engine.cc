/*
 * Tegra X1 GM20B GPU core: engine classes.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "engine.h"

#include "channel.h"

namespace tegra_gpu {

const char *class_name(uint32_t class_id)
{
    switch (class_id) {
    case kClassTwod: return "2d";
    case kClassInlineToMemory: return "i2m";
    case kClassGpfifo: return "fifo";
    case kClassDma: return "dma";
    case kClassThreed: return "3d";
    case kClassCompute: return "compute";
    default: return "?";
    }
}

std::unique_ptr<Engine> make_engine(Channel &channel, uint32_t class_id)
{
    switch (class_id) {
    case kClassThreed:
        return make_threed_engine(channel);
    default:
        return std::make_unique<Engine>(channel, class_id);
    }
}

} // namespace tegra_gpu
