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
#include "resources.h"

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
    kWaitForIdle = 0x44,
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

Channel::~Channel() = default;

BufferRegions &Channel::uniform_regions()
{
    if (!uniform_regions_) {
        uniform_regions_ = std::make_unique<BufferRegions>(*this, 0x20000, 384, 384ull << 17, true);
    }
    return *uniform_regions_;
}

BufferRegions &Channel::buffer_regions()
{
    if (!buffer_regions_) {
        buffer_regions_ = std::make_unique<BufferRegions>(*this, 0x10000, 2048, 256ull << 20, false);
    }
    return *buffer_regions_;
}

void Channel::submit_entries(const uint64_t *entries, uint32_t count, const uint32_t *words, uint32_t prefetched)
{
    if (ended_) {
        return;
    }
    memory_.flush_tlb_if_changed();
    const uint32_t *at = words;
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t n = uint32_t(entries[i] >> 42) & 0x1fffff;
        const uint32_t *pre = i < prefetched ? at : nullptr;
        if (pre) {
            at += n;
        }
        if (waiting_) {
            held_entries_.push_back({ entries[i], pre != nullptr,
                                      pre ? std::vector<uint32_t>(pre, pre + n) : std::vector<uint32_t>{}, {}, {} });
            continue;
        }
        const uint32_t entry[2] = { uint32_t(entries[i]), uint32_t(entries[i] >> 32) };
        process_entry(entry, pre);
        if (const TegraGpuHost &host = core_.host(); host.yield) {
            host.yield(host.opaque);
        }
    }
    flush_pending();
}

void Channel::process_entry(const uint32_t entry[2], const uint32_t *prefetched)
{
    const uint64_t va = (entry[0] & ~3u) | (uint64_t(entry[1] & 0xff) << 32);
    const uint32_t words = (entry[1] >> 10) & 0x1fffff;
    if (ended_) {
        return;
    }
    if (words == 0) {
        /* Control entry (NOP, ILLEGAL, CRC check). */
        return;
    }
    if (prefetched) {
        process_words(prefetched, words);
        return;
    }
    process_segment(va, words);
}

void Channel::process_segment(uint64_t va, uint32_t words)
{
    if (words > kMaxSegmentWords) {
        core_.log("gpu: ch%u: pushbuffer segment of 0x%x words at 0x%llx is too long",
                  id_, words, (unsigned long long)va);
        return;
    }
    if (draw_indirect(va, words)) {
        return;
    }
    /* Into one buffer, grown as needed, not one allocated (and zeroed) per segment. */
    if (segment_.size() < words) {
        segment_.resize(words);
    }
    if (!memory_.read(va, segment_.data(), words * sizeof(uint32_t))) {
        core_.log("gpu: ch%u: cannot read pushbuffer at 0x%llx (0x%x words)", id_,
                  (unsigned long long)va, words);
        return;
    }
    process_words(segment_.data(), words);
}

bool Channel::draw_indirect(uint64_t va, uint32_t words)
{
    const bool indexed = words == 5;
    if ((words != 4 && !indexed) || dma_.count != words || !dma_.non_incrementing || macro_params_.size() != 1 ||
        macro_method_ == 0 || dma_.method != macro_method_ + 1 || waiting_ || core_.trace()) {
        return false;
    }
    Engine *engine = storing_engine(dma_.subchannel);
    const uint32_t index = (macro_method_ - kFirstMacroMethod) >> 1, begin = macro_params_[0];
    if (!engine || engine->class_id() != kClassThreed ||
        mme_.known(index) != (indexed ? Mme::Known::draw_elements_ind : Mme::Known::draw_arrays_ind) ||
        macro_read(*engine, 0xd1b) != UINT32_MAX || !core_.targets().writes_pending(memory_, va, words * 4)) {
        return false;
    }
    uint32_t args[5];
    switch (engine->draw_indirect(begin, va, args, words)) {
    case Engine::Indirect::kWaits:
        return false;
    case Engine::Indirect::kInstances:
        macro_params_.insert(macro_params_.end(), args, args + words);
        macro_known(*engine, index);
        engine->flush_pending();
        break;
    case Engine::Indirect::kDrawn: /* (without indices) as the macro leaves it */
        macro_send(*engine, 0x50e, 0);
        macro_send(*engine, 0x8e3, 0x644);
        macro_send(*engine, 0x8e4, 0);
        break;
    }
    macro_method_ = 0;
    macro_params_.clear();
    dma_.count = 0;
    engine->on_macro_done();
    return true;
}

inline Engine *Channel::storing_engine(uint32_t subchannel) const
{
    Engine *engine = subchannels_[subchannel];
    return engine == fed_ && (dma_.subdev_mask & 1) && !core_.trace() &&
                   host_regs_[kSetMmeShadowRamControl] <= Engine::kShadowTrackWithFilter ? engine : nullptr;
}

size_t Channel::process_run(const uint32_t *words, size_t n)
{
    Engine *engine = storing_engine(dma_.subchannel);
    const uint32_t method = dma_.method;
    if (!engine || method < kFirstEngineMethod || n == 0 || dma_.count == 0) {
        return 0;
    }
    size_t took = 0;
    if (method >= kFirstMacroMethod) {
        /* A macro's parameters but the last, which calls it: only kept, as macro_call does each. */
        const bool rest = dma_.non_incrementing;
        if ((rest || dma_.increment_once) &&
            (macro_method_ ? method == macro_method_ || (rest && method == macro_method_ + 1) : !(method & 1))) {
            took = std::min<size_t>(dma_.count - 1, n);
            if (took) {
                macro_method_ = method & ~1u;
                macro_params_.insert(macro_params_.end(), words, words + took);
            }
        }
    } else if (dma_.non_incrementing) {
        const size_t count = std::min<size_t>(dma_.count, n);
        took = engine->write_quiet(method, words, count, 0);
        took = took || count < 2 ? took : engine->write_data(method, words, count);
    } else {
        took = engine->write_quiet(method, words, dma_.increment_once ? 1 : std::min<size_t>(dma_.count, n), 1);
    }
    if (took) {
        dma_.method += dma_.non_incrementing ? 0 : dma_.increment_once ? 1 : uint32_t(took);
        dma_.non_incrementing |= dma_.increment_once;
        dma_.count -= uint32_t(took);
    }
    return took;
}

void Channel::process_words(const uint32_t *words, size_t n)
{
    for (size_t k = 0; k < n && !ended_; k++) {
        if (waiting_) {
            held_words_.assign(words + k, words + n);
            return;
        }
        const uint32_t word = words[k];
        if (dma_.count != 0) {
            const bool first = dma_.increment_once && !dma_.non_incrementing;
            if (dma_.subdev_mask & 1) {
                call_method(dma_.subchannel, dma_.method, word, dma_.count == 1);
            }
            if (!dma_.non_incrementing) {
                dma_.method++;
            }
            if (dma_.increment_once) {
                dma_.non_incrementing = true;
            }
            dma_.count--;
            if (first && !waiting_ && !ended_) {
                k += process_run(words + k + 1, n - k - 1);
            }
            continue;
        }

        const uint32_t sec_op = word >> 29;
        if (sec_op == kImmdDataMethod || sec_op == kIncMethod) {
            /* Methods only stored (most of a pushbuffer) go in one loop, not each through call_method. */
            const uint32_t of = word & 0xe000;
            if (Engine *engine = storing_engine(of >> 13)) {
                if (const size_t took = engine->write_headers(words + k, n - k, uint32_t(kImmdDataMethod) << 29 | of,
                                                              uint32_t(kIncMethod) << 29 | of)) {
                    k += took - 1;
                    continue;
                }
                if (const uint32_t m = word & 0xfff; sec_op == kImmdDataMethod && m >= kFirstEngineMethod &&
                                                     m < kFirstMacroMethod) {
                    engine->write(m, (word >> 16) & 0x1fff, host_regs_[kSetMmeShadowRamControl]);
                    continue;
                }
            }
        }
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
            k += process_run(words + k + 1, n - k - 1);
            if (dma_.increment_once && dma_.non_incrementing) {
                k += process_run(words + k + 1, n - k - 1); /* (the first stored: the rest, for the next method) */
            }
            break;
        case kImmdDataMethod:
            if (dma_.subdev_mask & 1) {
                call_method(subchannel, method, count, true);
            }
            break;
        case kEndPbSegment:
            return;
        case kGrp0UseTert:
            /* TERT_OP (bits 17:16; clb06f.h): GRP0_INC_METHOD, the old incrementing header (count 28:18, method
               address 12:2; zero is a NOP); GRP0_SET_SUB_DEV_MASK (mask 15:4); GRP0_STORE_SUB_DEV_MASK;
               GRP0_USE_SUB_DEV_MASK (the stored one). */
            switch ((word >> 16) & 3) {
            case 0:
                dma_.method = (word >> 2) & 0x7ff;
                dma_.subchannel = subchannel;
                dma_.count = (word >> 18) & 0x7ff;
                dma_.non_incrementing = false;
                dma_.increment_once = false;
                break;
            case 1:
                dma_.subdev_mask = (word >> 4) & 0xfff;
                break;
            case 2:
                dma_.stored_subdev_mask = (word >> 4) & 0xfff;
                break;
            case 3:
                dma_.subdev_mask = dma_.stored_subdev_mask;
                break;
            }
            break;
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
        host_method(engine, method, value);
    } else if (!engine) {
        log_unimp("method 0x%03x on unbound subchannel %u", method, subchannel);
    } else {
        /*
         * Host waits for the engine it last fed to idle before methods go to another one, so what that one
         * held back (a draw waiting to see whether instances follow) executes first: else a copy engine reading the
         * render target just drawn (a readback the CPU waits for) reads it as it was before the draw.
         */
        if (engine != fed_) {
            flush_pending();
            fed_ = engine;
        }
        if (ended_) {
            return; /* (by a draw held back) */
        }
        if (method < kFirstMacroMethod) {
            engine->write(method, value, host_regs_[kSetMmeShadowRamControl]);
        } else {
            macro_call(*engine, method, value, last_call);
        }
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
    if (macro_known(engine, index)) {
        macro_params_.clear();
        engine.on_macro_done();
        return;
    }
    mme_.execute(
        index, macro_params_,
        [&](uint32_t m, uint32_t v) { macro_send(engine, m, v); },
        [&](uint32_t m) { return macro_read(engine, m); },
        [&](const char *msg) { log_unimp("mme: %s", msg); });
    macro_params_.clear();
    engine.on_macro_done();
}

/*
 * Macro @index run natively if it is one Mme::known knows, with its parameters as the driver calls it: the
 * same methods sent, in the same order, as interpreting it does (what it reads read as it reads them). False (nothing
 * done) if not, or called otherwise; it is interpreted then.
 */
bool Channel::macro_known(Engine &engine, uint32_t index)
{
    const std::vector<uint32_t> &p = macro_params_;
    const auto send = [&](uint32_t m, uint32_t v) { macro_send(engine, m, v); };
    const auto read = [&](uint32_t m) { return macro_read(engine, m); };
    /* Constant buffer selection: its size, address (as 256-byte units: high byte, then the rest shifted up). */
    const auto select = [&](uint32_t size, uint32_t address) {
        send(0x8e0, size);
        send(0x8e1, address >> 24);
        send(0x8e2, address << 8);
    };
    /*
     * A draw of @instances instances (bits 26-27 of the topology mark one past the first), each its own begin, count
     * method and end. Past kMaxInstances the interpreter's step limit could stop it first: interpreted then.
     */
    constexpr uint32_t kMaxInstances = 1u << 16;
    const auto instances = [&](uint32_t topology, uint32_t count_method, uint32_t count, uint32_t n) {
        for (uint32_t i = 0; i < n; i++) {
            send(0x586, topology);
            send(count_method, count);
            send(0x585, 0);
            topology = (topology & ~(3u << 26)) | (1u << 26);
        }
    };
    const Mme::Known what = mme_.known(index);
    switch (what) {
    case Mme::Known::none:
        return false;
    case Mme::Known::update_cbuf:
        /* Buffer @p[0]'s address and size from the driver's scratch registers (5 of each). */
        if (p.size() != 1 || p[0] >= 5) {
            return false;
        }
        select(read(0xd2f + p[0]), read(0xd2a + p[0]));
        return true;
    case Mme::Known::update_cbuf_cbu:
    case Mme::Known::update_cbuf_cbu_v2: {
        /* Its buffer, of a fixed size, at the scratch register's address, its offset @p[0] words. */
        const uint32_t size = what == Mme::Known::update_cbuf_cbu ? 0x5f00 : 0x7000;
        if (p.size() != 1 || p[0] >= size / 4) {
            return false;
        }
        select(size, read(0xd18));
        send(0x8e3, p[0] << 2);
        return true;
    }
    case Mme::Known::bind_program: {
        /* Program @p[0]: id p[1] at offset p[2] (nothing if that id is bound), its stage p[3]'s constants at p[4]. */
        if (p.size() != 5 || p[0] >= 6 || (p[3] & 0x7f) >= 5) {
            return false;
        }
        if (read(0xd1c + p[0]) == p[1]) {
            return true;
        }
        send(0x801 + p[0] * 0x10, p[2]);
        send(0xd1c + p[0], p[1]);
        send(0xd22 + p[0], p[2]);
        select(0x10000, p[4]);
        send(0x904 + (p[3] & 0x7f) * 8, 0x11);
        return true;
    }
    case Mme::Known::blend_enables:
        /* Logic op off, and each target's blend enable from bits 8-15. */
        if (p.size() != 1) {
            return false;
        }
        send(0x671, 0);
        for (uint32_t i = 0; i < 8; i++) {
            send(0x4d8 + i, (p[0] >> (i + 8)) & 1);
        }
        return true;
    case Mme::Known::draw_elements:
        /* One instance: topology p[0], index buffer at p[1]:p[2] of type p[3], p[4] indices from the first. */
        if (p.size() != 5) {
            return false;
        }
        send(0x586, p[0]);
        send(0x5f2, p[1]);
        send(0x5f3, p[2]);
        send(0x5f6, p[3]);
        send(0x5f7, 0);
        send(0x5f8, p[4]);
        send(0x585, 0);
        return true;
    case Mme::Known::draw_arrays_inst:
    case Mme::Known::draw_arrays_ind: {
        /*
         * Topology p[0], p[1] vertices from p[3], p[2] instances (as the driver's mask allows) from p[4]; the indirect
         * one with that base in the driver's constant buffer (at 0x644) as well, back to 0 after.
         */
        if (p.size() != 5) {
            return false;
        }
        const uint32_t n = read(0xd1b) & p[2];
        if (n > kMaxInstances) {
            return false;
        }
        const bool ind = what == Mme::Known::draw_arrays_ind;
        const auto base = [&](uint32_t instance) {
            send(0x50e, instance);
            if (ind) {
                send(0x8e3, 0x644);
                send(0x8e4, instance);
            }
        };
        send(0x35d, p[3]);
        base(p[4]);
        instances(p[0], 0x35e, p[1], n);
        base(0);
        return true;
    }
    case Mme::Known::draw_elements_inst:
    case Mme::Known::draw_elements_ind: {
        /*
         * Topology p[0], p[1] indices from p[3], vertex base p[4], p[2] instances from p[5]; the indirect one with
         * those bases in the driver's constant buffer (at 0x640) as well, both back to 0 after.
         */
        if (p.size() != 6) {
            return false;
        }
        const uint32_t n = read(0xd1b) & p[2];
        if (n > kMaxInstances) {
            return false;
        }
        const bool ind = what == Mme::Known::draw_elements_ind;
        send(0x5f7, p[3]);
        send(0x446, p[4]);
        send(0x50d, p[4]);
        send(0x50e, p[5]);
        if (ind) {
            send(0x8e3, 0x640);
            send(0x8e4, p[4]);
            send(0x8e5, p[5]);
        }
        instances(p[0], 0x5f8, p[1], n);
        send(0x446, 0);
        send(0x50d, 0);
        send(0x50e, 0);
        if (ind) {
            send(0x8e3, 0x640);
            send(0x8e4, 0);
            send(0x8e5, 0);
        }
        return true;
    }
    case Mme::Known::color_masks:
        /* Two targets' masks from each parameter's halves. */
        if (p.size() != 4) {
            return false;
        }
        for (uint32_t i = 0; i < 4; i++) {
            send(0x680 + 2 * i, p[i] & 0x1fff);
            send(0x681 + 2 * i, (p[i] >> 16) & 0x1fff);
        }
        return true;
    }
    return false;
}

void Channel::macro_send(Engine &engine, uint32_t method, uint32_t value)
{
    if (ended_) {
        return;
    }
    if (core_.trace()) {
        core_.log("gpu: ch%u     %-7s mme  0x%03x (+0x%04x) = 0x%08x", id_,
                  class_name(engine.class_id()), method, method * 4, value);
    }
    if (method < kFirstEngineMethod) {
        host_method(&engine, method, value);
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
        engine.learn(method);
        return engine.reg(method);
    }
    return 0;
}

void Channel::host_method(const Engine *engine, uint32_t method, uint32_t value)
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
            /* Until the syncpoint reaches SYNCPOINT_A's payload. */
            flush_pending();
            wait_syncpt((value >> 8) & 0xfff, host_regs_[kSyncpointA]);
        }
        break;
    case kWaitForIdle:
        /* As Ryujinx's WaitForIdle: what the engines held back executes. */
        flush_pending();
        /* The 3D engine's: what is sampled after it sees what was drawn before, as after a texture barrier. */
        if (engine && engine->class_id() == kClassThreed) {
            core_.texture_barrier();
        }
        break;
    case kNonStallInterrupt:
        /*
         * Raises the GPU's non-stall interrupt, which wakes the driver's own semaphore waiters: nothing the guest
         * sees waits on it (a channel's events are its SM exceptions and error notifier; waits are on syncpoints).
         */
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
        /* Not satisfied: the channel waits (resume()), what it was given since held. */
        const Acquire a{ va, payload, operation, std::chrono::steady_clock::now() };
        if (!acquired(a, false) && !acquired(a, true) && !ended_) {
            waiting_ = a;
        }
        break;
    }
    case kSemReduction: {
        /* As a release: what was drawn before is in memory first. */
        flush_pending();
        core_.targets().make_visible();
        uint32_t current = 0;
        memory_.read32_live(va, current);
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
        if (mem_write(va, &result, sizeof(result))) {
            released(va, result);
        }
        break;
    }
    default:
        log_unimp("host: semaphore operation 0x%x", operation);
        break;
    }
}

void Channel::release_reduce(uint64_t va, uint32_t op, bool is_signed, uint32_t payload)
{
    flush_pending();
    core_.targets().make_visible();
    uint32_t current = 0;
    memory_.read32_live(va, current);
    uint32_t result = current;
    switch (op & 7) {
    case 0: result = current + payload; break;
    case 1: result = is_signed ? uint32_t(std::min(int32_t(current), int32_t(payload))) : std::min(current,
                                                                                                   payload); break;
    case 2: result = is_signed ? uint32_t(std::max(int32_t(current), int32_t(payload))) : std::max(current,
                                                                                                   payload); break;
    case 3: result = current >= payload ? 0 : current + 1; break;
    case 4: result = current == 0 || current > payload ? payload : current - 1; break;
    case 5: result = current & payload; break;
    case 6: result = current | payload; break;
    case 7: result = current ^ payload; break;
    }
    if (mem_write(va, &result, sizeof(result))) {
        released(va, result);
    }
}

void Channel::refuse(uint32_t class_id, uint32_t method, uint32_t value)
{
    if (ended_) {
        return;
    }
    if (!core_.host().channel_error) {
        /* The guest would not hear of it and wait for the channel's fences for good. */
        log_once("class %04x refuses 0x%x in method 0x%x", class_id, value, method * 4);
        return;
    }
    ended_ = true;
    waiting_.reset();
    uint32_t subchannel = 0;
    while (subchannel < 7 && !(subchannels_[subchannel] && subchannels_[subchannel]->class_id() == class_id)) {
        subchannel++;
    }
    core_.log("gpu: ch%u: ended by an error: class %04x refuses 0x%x in method 0x%x", id_, class_id, value, method * 4);
    if (const TegraGpuHost &host = core_.host(); host.channel_error) {
        const TegraGpuChannelError error = { 0x100000, subchannel << 16 | method * 4, 0, value, class_id };
        host.channel_error(host.opaque, id_, &error);
    }
}

void Channel::acquire(uint64_t va, uint32_t payload, bool greater_or_equal)
{
    const Acquire a{ va, payload, greater_or_equal ? uint32_t(kSemAcqGeq) : uint32_t(kSemAcquire),
                     std::chrono::steady_clock::now() };
    if (!acquired(a, false) && !acquired(a, true) && !ended_) {
        waiting_ = a;
    }
}

void Channel::wait_syncpt(uint32_t id, uint32_t threshold)
{
    const Acquire a{ id, threshold, 0, std::chrono::steady_clock::now(), true };
    if (ended_) {
        return;
    }
    if (waiting_) {
        held_entries_.push_back({ 0, false, {}, a, {} });
    } else if (!acquired(a, false)) {
        waiting_ = a;
        if (const TegraGpuHost &host = core_.host(); host.syncpt_wait) {
            host.syncpt_wait(host.opaque, id_, id, threshold);
        }
    }
}

bool Channel::hold_fence(uint32_t id, uint32_t value)
{
    if (!waiting_ || !core_.host().fence_reached) {
        return false;
    }
    held_entries_.push_back({ 0, false, {}, {}, std::pair(id, value) });
    return true;
}

void Channel::drop_fences()
{
    for (const HeldEntry &e : held_entries_) {
        if (e.fence) {
            core_.host().fence_reached(core_.host().opaque, e.fence->first, e.fence->second);
        }
    }
    held_entries_.clear();
}

size_t Channel::held_fences() const
{
    return size_t(std::count_if(held_entries_.begin(), held_entries_.end(),
                                [](const HeldEntry &e) { return e.fence.has_value(); }));
}

bool Channel::acquired(const Acquire &a, bool flush)
{
    if (a.syncpt) {
        const TegraGpuHost &host = core_.host();
        return !host.syncpt_reached || host.syncpt_reached(host.opaque, uint32_t(a.va), a.payload);
    }
    /* With @flush, what was drawn or counted before (this channel's, or another's) in memory first. */
    if (flush) {
        flush_pending();
        core_.targets().complete_done();
    }
    const auto satisfies = [&](uint32_t current) {
        return a.operation == kSemAcquire ? current == a.payload
               : a.operation == kSemAcqGeq ? int32_t(current - a.payload) >= 0
                                           : (current & a.payload) != 0;
    };
    uint32_t current = 0;
    memory_.read32_live(a.va, current);
    if (!satisfies(current)) {
        return false;
    }
    /*
     * By a value written after the work was submitted (the CPU's release, for it to go on): what was written
     * before it is for the work too. The host is asked first, as the read as submitted has it watch the word
     * (and always, as it looks for what the CPU has written); what the GPU's own last release there satisfies is not
     * the CPU's.
     */
    const TegraGpuHost &host = core_.host();
    if (!host.acquired_late) {
        return true;
    }
    uint64_t left = 0;
    const auto pa = host.acquire_unseen ? memory_.translate(a.va, false, left) : std::nullopt;
    uint32_t then = 0;
    const auto unseen = [&] {
        const bool cpus = host.acquire_unseen(host.opaque, *pa);
        const auto released = core_.last_release(*pa);
        return cpus && !(released && satisfies(*released));
    };
    if ((pa && unseen()) || (memory_.read32(a.va, then) && !satisfies(then))) {
        flush_pending(); /* (what came before the acquire reads memory as submitted) */
        host.acquired_late(host.opaque);
    }
    return true;
}

bool Channel::resume(bool force)
{
    if (!waiting_) {
        return false;
    }
    /* (Mapped again meanwhile, perhaps: as for work submitted now.) */
    memory_.flush_tlb_if_changed();
    Acquire &a = *waiting_;
    if (!acquired(a, true) && !force) {
        if (!a.syncpt && !a.logged && std::chrono::steady_clock::now() - a.since > std::chrono::seconds(2)) {
            a.logged = true;
            core_.log("gpu: ch%u: waits for the semaphore at 0x%llx to be 0x%x (operation %u) for 2 s now", id_,
                      (unsigned long long)a.va, a.payload, a.operation);
        }
        return true;
    }
    if (const TegraGpuHost &host = core_.host(); host.held_goes_on) {
        host.held_goes_on(host.opaque);
    }
    waiting_.reset();
    const std::vector<uint32_t> words = std::move(held_words_);
    held_words_.clear();
    process_words(words.data(), words.size());
    while (!waiting_ && !held_entries_.empty()) {
        const HeldEntry e = std::move(held_entries_.front());
        held_entries_.pop_front();
        if (e.wait) {
            wait_syncpt(uint32_t(e.wait->va), e.wait->payload);
            continue;
        }
        if (e.fence) {
            flush_pending();
            core_.finish_submit(); /* (as at the end of a submission that is not held) */
            core_.host().fence_reached(core_.host().opaque, e.fence->first, e.fence->second);
            continue;
        }
        const uint32_t entry[2] = { uint32_t(e.entry), uint32_t(e.entry >> 32) };
        process_entry(entry, e.prefetched ? e.words.data() : nullptr);
        if (const TegraGpuHost &host = core_.host(); host.yield) {
            host.yield(host.opaque);
        }
    }
    flush_pending();
    return waiting_.has_value();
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
    if (!ended_) {
        core_.syncpt_incr(id);
    }
}

bool Channel::mem_write(uint64_t va, const void *buf, size_t len)
{
    if (ended_) {
        return false; /* (by a draw held back until now) */
    }
    if (!memory_.write(va, buf, len)) {
        core_.log("gpu: ch%u: write to unmapped 0x%llx", id_, (unsigned long long)va);
        return false;
    }
    return true;
}

bool Channel::release_write(uint64_t va, const void *buf, size_t len)
{
    flush_pending();
    core_.targets().make_visible();
    if (!mem_write(va, buf, len)) {
        return false;
    }
    if (uint32_t payload; len >= sizeof(payload)) {
        memcpy(&payload, buf, sizeof(payload));
        released(va, payload);
    }
    return true;
}

void Channel::released(uint64_t va, uint32_t value)
{
    uint64_t left = 0;
    if (const auto pa = core_.host().acquire_unseen ? memory_.translate(va, false, left) : std::nullopt) {
        core_.released(*pa, value);
    }
}

void Channel::release_report(uint64_t va, size_t len, uint64_t ticket, uint64_t timestamp,
                             std::optional<uint32_t> payload)
{
    flush_pending();
    if (ended_) {
        return;
    }
    core_.targets().make_visible();
    core_.targets().defer_report(memory_, va, len, ticket, timestamp, payload);
    if (payload) {
        released(va, *payload);
    }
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
