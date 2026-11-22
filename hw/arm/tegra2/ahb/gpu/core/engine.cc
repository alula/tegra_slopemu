/*
 * Tegra X1 GM20B GPU core: engine classes.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "engine.h"

#include "channel.h"
#include "i2m.h"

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

namespace {

/* Classes of which only the inline to memory methods are implemented. */
class InlineToMemoryEngine : public Engine {
public:
    InlineToMemoryEngine(Channel &channel, uint32_t class_id)
        : Engine(channel, class_id), i2m_(channel) {}

protected:
    void on_write(uint32_t method, uint32_t value) override { i2m_.write(*this, method, value); }

private:
    InlineToMemory i2m_;
};

} // namespace

std::unique_ptr<Engine> make_engine(Channel &channel, uint32_t class_id)
{
    switch (class_id) {
    case kClassThreed:
        return make_threed_engine(channel);
    case kClassDma:
        return make_dma_engine(channel);
    case kClassInlineToMemory:
    case kClassCompute:
        return std::make_unique<InlineToMemoryEngine>(channel, class_id);
    default:
        return std::make_unique<Engine>(channel, class_id);
    }
}

} // namespace tegra_gpu
