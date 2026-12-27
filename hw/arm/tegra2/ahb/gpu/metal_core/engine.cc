/*
 * Tegra X1 GM20B GPU core: engine classes.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "engine.h"

#include <cstdlib>
#include <map>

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

/* The inline to memory class. */
class InlineToMemoryEngine : public Engine {
public:
    explicit InlineToMemoryEngine(Channel &channel)
        : Engine(channel, kClassInlineToMemory), i2m_(channel) {}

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
    case kClassTwod:
        return make_twod_engine(channel);
    case kClassCompute:
        return make_compute_engine(channel);
    case kClassInlineToMemory:
        return std::make_unique<InlineToMemoryEngine>(channel);
    default:
        return std::make_unique<Engine>(channel, class_id);
    }
}

/*
 * Registers read by the same users and in the same block share a group, the blocks as small as 63 groups
 * allow: a user is sent or looks again at those of its registers near the one that changed, not all of them.
 */
void Engine::make_groups()
{
    for (uint32_t shift = 6; shift < 16; shift++) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> ids;
        for (uint32_t r = 0; r < kFirstMacroMethod; r++) {
            uint32_t users = 0;
            for (uint32_t u = 0; u < kMaxUsers; u++) {
                users |= uint32_t(user_regs_[u][r >> 6] >> (r & 63) & 1) << u;
            }
            group_of_[r] = 0;
            if (users) {
                group_of_[r] = uint8_t(ids.try_emplace({ users, r >> shift }, uint32_t(ids.size() + 1)).first->second);
            }
        }
        if (ids.size() > 63) {
            continue;
        }
        for (uint32_t u = 0; u < kMaxUsers; u++) {
            user_masks_[u] = 0;
            for (auto &runs : group_ranges_[u].ranges) {
                runs.clear();
            }
        }
        for (uint32_t r = 0; r < kFirstMacroMethod; r++) {
            for (uint32_t u = 0; u < kMaxUsers; u++) {
                if (!(user_regs_[u][r >> 6] >> (r & 63) & 1)) {
                    continue;
                }
                const uint32_t g = group_of_[r];
                user_masks_[u] |= 1ull << g;
                auto &runs = group_ranges_[u].ranges[g];
                if (!runs.empty() && runs.back().second + 1 == r) {
                    runs.back().second = r;
                } else {
                    runs.push_back({ r, r });
                }
            }
        }
        mark_dirty_all();
        return;
    }
    std::abort();
}

} // namespace tegra_gpu
