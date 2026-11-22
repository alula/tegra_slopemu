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

namespace {

class ThreedEngine : public Engine {
public:
    explicit ThreedEngine(Channel &channel) : Engine(channel, kClassThreed) {}

protected:
    enum : uint32_t {
        kSyncptAction = 0xb2,
        kReportSemaphoreA = 0x6c0, /* address high */
        kReportSemaphoreC = 0x6c2, /* payload */
        kReportSemaphoreD = 0x6c3, /* operation, triggers */
        kFalcon4 = 0x8c4,
        kShadowScratch0 = 0xd00,
    };

    void on_write(uint32_t method, uint32_t value) override
    {
        switch (method) {
        case kSyncptAction:
            if (value & (1u << 20)) {
                channel_.syncpt_incr(value & 0xfff);
            }
            break;
        case kReportSemaphoreD:
            report_semaphore(value);
            break;
        case kFalcon4:
            /*
             * Firmware call 4 changes registers that don't matter here.
             * Macros wait for it by polling shadow scratch 0, as in yuzu.
             */
            set_reg(kShadowScratch0, 1);
            break;
        default:
            break;
        }
    }

private:
    void report_semaphore(uint32_t control)
    {
        const uint32_t operation = control & 0x3;
        const bool reduction = control & (1u << 3);
        const bool short_report = control & (1u << 28);
        const uint64_t va = reg64(kReportSemaphoreA);

        if (operation != 0) {
            /* TODO: report counters (operation 2) and acquire (operation 1). */
            channel_.log_unimp("3d: report semaphore operation %u", operation);
            return;
        }
        if (reduction) {
            channel_.log_unimp("3d: report semaphore reduction");
            return;
        }
        uint32_t payload = reg(kReportSemaphoreC);
        if (short_report) {
            channel_.mem_write(va, &payload, sizeof(payload));
        } else {
            /* Payload, then a 64-bit timestamp at +8. */
            uint64_t report[2] = { payload, channel_.timestamp() };
            channel_.mem_write(va, report, sizeof(report));
        }
    }
};

} // namespace

std::unique_ptr<Engine> make_engine(Channel &channel, uint32_t class_id)
{
    switch (class_id) {
    case kClassThreed:
        return std::make_unique<ThreedEngine>(channel);
    default:
        return std::make_unique<Engine>(channel, class_id);
    }
}

} // namespace tegra_gpu
