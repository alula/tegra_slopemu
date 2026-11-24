/*
 * Tegra X1 GM20B GPU core: channels (PFIFO/PBDMA front end).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "channel.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <vector>

#include "core.h"

namespace tegra_gpu {

namespace {

/* Pushbuffer method header, SEC_OP field. */
enum SecOp : uint32_t {
    kGrp0UseTert = 0,
    kIncMethod = 1,
    kGrp2UseTert = 2,
    kNonIncMethod = 3,
    kImmdDataMethod = 4,
    kOneInc = 5,
    kEndPbSegment = 7,
};

/* Host (GPFIFO class) methods, as word offsets. */
enum HostMethod : uint32_t {
    kSetObject = 0x00,
    kSemaphoreA = 0x04,
    kSemaphoreB = 0x05,
    kSemaphoreC = 0x06,
    kSemaphoreD = 0x07,
    kNonStallInterrupt = 0x08,
    kSyncpointA = 0x1c,
    kSyncpointB = 0x1d,
    kLoadMmeInstructionRamPointer = 0x45,
    kLoadMmeInstructionRam = 0x46,
    kLoadMmeStartAddressRamPointer = 0x47,
    kLoadMmeStartAddressRam = 0x48,
    kSetMmeShadowRamControl = 0x49,
};

enum SemaphoreOp : uint32_t {
    kSemAcquire = 1,
    kSemRelease = 2,
    kSemAcqGeq = 4,
    kSemAcqAnd = 8,
    kSemReduction = 16,
};

/* Longest pushbuffer segment we read in one go, in words. */
constexpr uint32_t kMaxSegmentWords = 0x200000;

} // namespace

Channel::Channel(Core &core, uint32_t id, uint64_t pdb, bool big_page_64k)
    : core_(core), id_(id), memory_(core.host(), pdb, big_page_64k)
{
}

void Channel::submit(uint64_t gpfifo_base, uint32_t entries, uint32_t get, uint32_t put)
{
    if (entries == 0) {
        return;
    }
    memory_.flush_tlb();
    for (uint32_t i = get % entries; i != put % entries; i = (i + 1) % entries) {
        uint32_t entry[2];
        if (!memory_.read(gpfifo_base + uint64_t(i) * 8, entry, sizeof(entry))) {
            core_.log("gpu: ch%u: cannot read GPFIFO entry %u at 0x%llx", id_, i,
                      (unsigned long long)(gpfifo_base + uint64_t(i) * 8));
            return;
        }
        const uint64_t va = (entry[0] & ~3u) | (uint64_t(entry[1] & 0xff) << 32);
        const uint32_t words = (entry[1] >> 10) & 0x1fffff;
        if (words == 0) {
            /* Control entry (NOP, ILLEGAL, CRC check). */
            continue;
        }
        process_segment(va, words);
    }
    flush_pending();
}

void Channel::process_segment(uint64_t va, uint32_t words)
{
    if (words > kMaxSegmentWords) {
        core_.log("gpu: ch%u: pushbuffer segment of 0x%x words at 0x%llx is too long",
                  id_, words, (unsigned long long)va);
        return;
    }
    std::vector<uint32_t> buf(words);
    if (!memory_.read(va, buf.data(), words * sizeof(uint32_t))) {
        core_.log("gpu: ch%u: cannot read pushbuffer at 0x%llx (0x%x words)", id_,
                  (unsigned long long)va, words);
        return;
    }

    for (uint32_t word : buf) {
        if (dma_.count != 0) {
            call_method(dma_.subchannel, dma_.method, word, dma_.count == 1);
            if (!dma_.non_incrementing) {
                dma_.method++;
            }
            if (dma_.increment_once) {
                dma_.non_incrementing = true;
            }
            dma_.count--;
            continue;
        }

        const uint32_t sec_op = word >> 29;
        const uint32_t method = word & 0xfff;
        const uint32_t subchannel = (word >> 13) & 0x7;
        const uint32_t count = (word >> 16) & 0x1fff;

        switch (sec_op) {
        case kIncMethod:
        case kNonIncMethod:
        case kOneInc:
            dma_.method = method;
            dma_.subchannel = subchannel;
            dma_.count = count;
            dma_.non_incrementing = sec_op == kNonIncMethod;
            dma_.increment_once = sec_op == kOneInc;
            break;
        case kImmdDataMethod:
            call_method(subchannel, method, count, true);
            break;
        case kEndPbSegment:
            return;
        case kGrp0UseTert:
            if (word == 0) {
                /* NOP */
                break;
            }
            [[fallthrough]];
        default:
            log_unimp("pushbuffer header 0x%08x", word);
            break;
        }
    }
}

void Channel::call_method(uint32_t subchannel, uint32_t method, uint32_t value, bool last_call)
{
    Engine *engine = subchannels_[subchannel];

    if (core_.trace()) {
        const char *target = method < kFirstEngineMethod ? "host"
                             : engine ? class_name(engine->class_id()) : "unbound";
        core_.log("gpu: ch%u sc%u %-7s %s 0x%03x (+0x%04x) = 0x%08x", id_, subchannel, target,
                  method < kFirstMacroMethod ? "mthd" : "macro", method, method * 4, value);
    }

    if (method < kFirstEngineMethod) {
        if (method == kSetObject) {
            const uint32_t class_id = value & 0xffff;
            auto &slot = engines_[class_id];
            if (!slot) {
                slot = make_engine(*this, class_id);
            }
            subchannels_[subchannel] = slot.get();
        }
        host_method(method, value);
    } else if (!engine) {
        log_unimp("method 0x%03x on unbound subchannel %u", method, subchannel);
    } else if (method < kFirstMacroMethod) {
        engine->write(method, value, host_regs_[kSetMmeShadowRamControl]);
    } else {
        macro_call(*engine, method, value, last_call);
    }
}

void Channel::macro_call(Engine &engine, uint32_t method, uint32_t value, bool last_call)
{
    if (macro_method_ == 0) {
        /* A call starts with the macro's method, its parameters follow on method + 1. */
        if (method & 1) {
            log_unimp("macro parameter 0x%03x without a macro call", method);
            return;
        }
        macro_method_ = method;
    } else if (method != macro_method_ && method != macro_method_ + 1) {
        log_unimp("macro call 0x%03x interrupted by 0x%03x", macro_method_, method);
        macro_method_ = method & ~1u;
        macro_params_.clear();
    }
    macro_params_.push_back(value);
    if (!last_call) {
        return;
    }

    const uint32_t index = (macro_method_ - kFirstMacroMethod) >> 1;
    macro_method_ = 0;
    mme_.execute(
        index, macro_params_,
        [&](uint32_t m, uint32_t v) { macro_send(engine, m, v); },
        [&](uint32_t m) { return macro_read(engine, m); },
        [&](const char *msg) { log_unimp("mme: %s", msg); });
    macro_params_.clear();
    engine.on_macro_done();
}

void Channel::macro_send(Engine &engine, uint32_t method, uint32_t value)
{
    if (core_.trace()) {
        core_.log("gpu: ch%u     %-7s mme  0x%03x (+0x%04x) = 0x%08x", id_,
                  class_name(engine.class_id()), method, method * 4, value);
    }
    if (method < kFirstEngineMethod) {
        host_method(method, value);
    } else if (method < kFirstMacroMethod) {
        engine.write(method, value, host_regs_[kSetMmeShadowRamControl]);
    } else {
        log_unimp("mme: macro sent macro method 0x%03x", method);
    }
}

uint32_t Channel::macro_read(Engine &engine, uint32_t method)
{
    method &= 0xfff;
    if (method < kFirstEngineMethod) {
        return host_regs_[method];
    }
    if (method < kFirstMacroMethod) {
        return engine.reg(method);
    }
    return 0;
}

void Channel::host_method(uint32_t method, uint32_t value)
{
    host_regs_[method] = value;

    switch (method) {
    case kSemaphoreD:
        semaphore(value);
        break;
    case kSyncpointB:
        if (value & 1) {
            syncpt_incr((value >> 8) & 0xfff);
        } else {
            /* TODO: syncpoint wait. The CPU side waits too, so skipping is mostly harmless. */
        }
        break;
    case kNonStallInterrupt:
        log_unimp("host: non-stall interrupt");
        break;
    case kLoadMmeInstructionRamPointer:
        mme_.set_code_pointer(value);
        break;
    case kLoadMmeInstructionRam:
        mme_.load_code(value);
        break;
    case kLoadMmeStartAddressRamPointer:
        mme_.set_start_pointer(value);
        break;
    case kLoadMmeStartAddressRam:
        mme_.load_start(value);
        break;
    default:
        break;
    }
}

void Channel::semaphore(uint32_t control)
{
    const uint64_t va = (uint64_t(host_regs_[kSemaphoreA] & 0xff) << 32) |
                        (host_regs_[kSemaphoreB] & ~3u);
    const uint32_t payload = host_regs_[kSemaphoreC];
    const uint32_t operation = control & 0x1f;

    switch (operation) {
    case kSemRelease:
        if (control & (1u << 24)) {
            release_write(va, &payload, sizeof(payload));
        } else {
            uint64_t report[2] = { payload, timestamp() };
            release_write(va, report, sizeof(report));
        }
        break;
    case kSemAcquire:
    case kSemAcqGeq:
    case kSemAcqAnd: {
        uint32_t current = 0;
        memory_.read32(va, current);
        const bool ok = operation == kSemAcquire ? current == payload
                        : operation == kSemAcqGeq ? int32_t(current - payload) >= 0
                        : (current & payload) != 0;
        if (!ok) {
            /* TODO: stall the channel until the semaphore is released. */
            log_unimp("host: semaphore acquire at 0x%llx not satisfied (0x%x vs 0x%x)",
                      (unsigned long long)va, current, payload);
        }
        break;
    }
    case kSemReduction: {
        uint32_t current = 0;
        memory_.read32(va, current);
        const bool is_signed = !(control & (1u << 31));
        uint32_t result;
        switch ((control >> 27) & 0xf) {
        case 0: result = is_signed ? uint32_t(std::min(int32_t(current), int32_t(payload)))
                                   : std::min(current, payload); break;
        case 1: result = is_signed ? uint32_t(std::max(int32_t(current), int32_t(payload)))
                                   : std::max(current, payload); break;
        case 2: result = current ^ payload; break;
        case 3: result = current & payload; break;
        case 4: result = current | payload; break;
        case 5: result = current + payload; break;
        case 6: result = current >= payload ? 0 : current + 1; break;
        case 7: result = current == 0 || current > payload ? payload : current - 1; break;
        default: log_unimp("host: semaphore reduction %u", (control >> 27) & 0xf); return;
        }
        memory_.write32(va, result);
        break;
    }
    default:
        log_unimp("host: semaphore operation 0x%x", operation);
        break;
    }
}

void Channel::flush_pending()
{
    for (auto &[id, engine] : engines_) {
        engine->flush_pending();
    }
}

void Channel::syncpt_incr(uint32_t id)
{
    flush_pending();
    core_.syncpt_incr(id);
}

bool Channel::mem_write(uint64_t va, const void *buf, size_t len)
{
    if (!memory_.write(va, buf, len)) {
        core_.log("gpu: ch%u: write to unmapped 0x%llx", id_, (unsigned long long)va);
        return false;
    }
    return true;
}

bool Channel::release_write(uint64_t va, const void *buf, size_t len)
{
    flush_pending();
    core_.targets().flush();
    return mem_write(va, buf, len);
}

uint64_t Channel::timestamp() const
{
    return core_.timestamp();
}

void Channel::log_unimp(const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    core_.log_once("gpu: ch%u: unimplemented: %s", id_, buf);
}

void Channel::log_once(const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    core_.log_once("gpu: ch%u: %s", id_, buf);
}

} // namespace tegra_gpu

namespace tegra_gpu {

void Channel::trace(const char *fmt, ...)
{
    if (!core_.trace()) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    core_.vlog(fmt, ap);
    va_end(ap);
}

} // namespace tegra_gpu
