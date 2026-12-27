/*
 * Tegra X1 GM20B GPU core: engine classes.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace tegra_gpu {

class Channel;

/* Object classes, as bound with SET_OBJECT. */
enum ClassId : uint32_t {
    kClassTwod = 0x902D,          /* FERMI_TWOD_A */
    kClassInlineToMemory = 0xA140, /* KEPLER_INLINE_TO_MEMORY_B */
    kClassGpfifo = 0xB06F,        /* MAXWELL_CHANNEL_GPFIFO_A */
    kClassDma = 0xB0B5,           /* MAXWELL_DMA_COPY_A */
    kClassThreed = 0xB197,        /* MAXWELL_B */
    kClassCompute = 0xB1C0,       /* MAXWELL_COMPUTE_B */
};

const char *class_name(uint32_t class_id);

/* Engine methods are word offsets 0x60..0xdff, MME calls start at 0xe00. */
constexpr uint32_t kFirstEngineMethod = 0x60;
constexpr uint32_t kFirstMacroMethod = 0xe00;

using EngineRegs = std::array<uint32_t, kFirstMacroMethod>;
/* A bit per register. */
using RegisterBits = std::array<uint64_t, kFirstMacroMethod / 64>;

/*
 * An engine's state groups (Engine::make_groups), as Ryujinx's StateUpdater: of each (bit of a dirty mask), the
 * registers in it a user reads, as runs [first, last] (Engine::group_ranges).
 */
struct RegisterGroups {
    std::array<std::vector<std::pair<uint32_t, uint32_t>>, 64> ranges;
};

class Engine {
public:
    Engine(Channel &channel, uint32_t class_id) : channel_(channel), class_id_(class_id) {}
    virtual ~Engine() = default;

    uint32_t class_id() const { return class_id_; }

    /*
     * A draw from @begin's topology (as SET_BEGIN has it) of the @words arguments at @va that the GPU is still to write
     * (count, instances, first vertex or index, the base vertex if indexed, base instance): kDrawn without waiting for
     * them. Or kInstances: all but the instances are known, in @args with 1 instance, and the next draw is one of as
     * many as the GPU writes. Or neither can be, and nothing was done (kWaits).
     */
    enum class Indirect { kWaits, kInstances, kDrawn };
    virtual Indirect draw_indirect(uint32_t begin, uint64_t va, uint32_t *args, uint32_t words)
    {
        (void)begin; (void)va; (void)args; (void)words;
        return Indirect::kWaits;
    }
    /* Before register @method (kAnyMethod: all) is read: its value found out, if such a draw left it unknown. */
    static constexpr uint32_t kAnyMethod = UINT32_MAX;
    void learn(uint32_t method)
    {
        if (unknown_regs_) {
            learn_reg(method);
        }
    }

    /* How engine method writes use the shadow copy of the registers. */
    enum ShadowRamControl : uint32_t {
        kShadowTrack = 0,
        kShadowTrackWithFilter = 1,
        kShadowPassthrough = 2,
        kShadowReplay = 3,
    };

    /* @method is a word offset. */
    void write(uint32_t method, uint32_t value, uint32_t shadow_control)
    {
        if (shadow_control == kShadowTrack || shadow_control == kShadowTrackWithFilter) {
            shadow_[method] = value;
        } else if (shadow_control == kShadowReplay) {
            value = shadow_[method];
        }
        /* Quiet (quiet_): only stored, not through before_write and on_write. */
        if (stores(method, value)) {
            store(method, value);
            return;
        }
        before_write(method, value);
        store(method, value);
        on_write(method, value);
    }
    /*
     * The first of the @count values at @values, for the methods from @method on (@step 1) or all for @method
     * (@step 0), as far as those are quiet: stored in order as write() does each, with the shadow control tracking.
     * Returns how many it took.
     */
    size_t write_quiet(uint32_t method, const uint32_t *values, size_t count, uint32_t step)
    {
        uint64_t dirty = 0;
        size_t i = 0;
        for (; i < count && method < kFirstMacroMethod && stores(method, values[i]); i++) {
            dirty |= track(method, values[i]);
            method += step;
        }
        dirty_groups_ |= dirty;
        return i;
    }
    /*
     * The first of the pushbuffer's @words, as far as they are immediate methods and whole runs of incrementing ones
     * (as @immediate and @incrementing, their headers less method and count, say), all quiet: most of a pushbuffer, in
     * one loop. As write_quiet does; returns how many words it took.
     */
    size_t write_headers(const uint32_t *words, size_t n, uint32_t immediate, uint32_t incrementing)
    {
        if (!quiet_on_) {
            return 0;
        }
        uint64_t dirty = 0;
        size_t i = 0;
        while (i < n) {
            const uint32_t head = words[i] & 0xe000e000, method = words[i] & 0xfff, arg = (words[i] >> 16) & 0x1fff;
            if (method < kFirstEngineMethod || method >= kFirstMacroMethod) {
                break;
            }
            if (head == immediate && quiet(method)) {
                dirty |= track(method, arg);
                i++;
            } else if (head == incrementing && arg < n - i && quiet(method, arg)) {
                const uint32_t *values = words + i + 1;
                for (uint32_t k = 0; k < arg; k++) {
                    dirty |= track(method + k, values[k]);
                }
                i += 1 + arg;
            } else {
                break;
            }
        }
        dirty_groups_ |= dirty;
        return i;
    }
    /*
     * The first of the @count values at @values, all for @method, if the engine does as write() for each of them in
     * one step (none: 0, each to be written). With the shadow control tracking.
     */
    virtual size_t write_data(uint32_t method, const uint32_t *values, size_t count)
    {
        (void)method; (void)values; (void)count;
        return 0;
    }
    uint32_t reg(uint32_t method) const { return regs_[method]; }
    const EngineRegs &regs() const { return regs_; }

    /* A macro call has finished executing. */
    virtual void on_macro_done() {}

    /* (traces) The engine's state, registers included; load() takes what save() gave. */
    void save(std::vector<uint8_t> &out) const;
    bool load(const uint8_t *&p, const uint8_t *end);
    /* Execute work held back for batching, before others look at memory. */
    virtual void flush_pending() {}

protected:
    /* State besides the registers. */
    virtual void save_extra(std::vector<uint8_t> &out) const { (void)out; }
    virtual bool load_extra(const uint8_t *&p, const uint8_t *end) { (void)p; (void)end; return true; }

    bool unknown_regs_ = false; /* some are: learn_reg */
    virtual void learn_reg(uint32_t method) { (void)method; }

    /* Before @value is stored in the registers. */
    virtual void before_write(uint32_t method, uint32_t value) { (void)method; (void)value; }
    virtual void on_write(uint32_t method, uint32_t value) { (void)method; (void)value; }

    void set_reg(uint32_t method, uint32_t value)
    {
        regs_[method] = value;
        dirty_groups_ |= 1ull << group_of_[method];
    }
    /* A reset value, in the registers and their shadow copy. */
    void set_default(uint32_t method, uint32_t value)
    {
        regs_[method] = shadow_[method] = value;
        dirty_groups_ |= 1ull << group_of_[method];
    }

    /*
     * @value in register @method, its group marked dirty if it changes. A write of the value a register has
     * (most of them: macros write a draw's state again each draw) changes nothing, so marks nothing.
     */
    void store(uint32_t method, uint32_t value)
    {
        if (regs_[method] != value) {
            regs_[method] = value;
            dirty_groups_ |= 1ull << group_of_[method];
        }
    }

    /* store() and the shadow copy, the group to mark dirty returned, not marked. */
    uint64_t track(uint32_t method, uint32_t value)
    {
        shadow_[method] = value;
        const uint64_t dirty = uint64_t(regs_[method] != value) << group_of_[method];
        regs_[method] = value;
        return dirty;
    }
    bool quiet(uint32_t method) const { return quiet_[method >> 6] >> (method & 63) & 1; }
    /* Whether the @count methods from @method on are, of up to 64 (more: no). */
    bool quiet(uint32_t method, uint32_t count) const
    {
        if (count > 64 || method + count > kFirstMacroMethod) {
            return false;
        }
        const uint32_t at = method >> 6, shift = method & 63;
        const uint64_t next = shift && at + 1 < quiet_.size() ? quiet_[at + 1] << (64 - shift) : 0;
        return !(~(quiet_[at] >> shift | next) & (count == 64 ? ~0ull : (1ull << count) - 1));
    }
    /* Whether a write of @value to @method (one of the engine's) only stores it (quiet_). */
    bool stores(uint32_t method, uint32_t value) const
    {
        return quiet(method) && (quiet_on_ || regs_[method] == value);
    }

    /*
     * State groups, as Ryujinx's StateUpdater. Each user (up to kMaxUsers: what looks at registers again only
     * when they change) names the registers it reads (add_user_regs); make_groups then splits the registers into
     * groups (registers read by the same users, near each other) and a write that changes one marks its group dirty,
     * for each user, until the user takes its groups (take_dirty).
     */
    static constexpr uint32_t kMaxUsers = 4;
    void add_user_regs(uint32_t user, uint32_t first, uint32_t last)
    {
        for (uint32_t r = first; r <= last && r < kFirstMacroMethod; r++) {
            user_regs_[user][r >> 6] |= 1ull << (r & 63);
        }
    }
    void make_groups();
    /* The groups of user @user changed since it last took them (a mask: group_ranges' indices). */
    uint64_t take_dirty(uint32_t user)
    {
        collect_dirty();
        const uint64_t dirty = pending_[user] & user_masks_[user];
        pending_[user] = 0;
        return dirty;
    }
    /* Those groups, not taken: for a taker of its own (Core's render thread transport), which clears them. */
    uint64_t &dirty_of(uint32_t user)
    {
        collect_dirty();
        pending_[user] &= user_masks_[user];
        return pending_[user];
    }
    /* Of each group, the registers user @user reads, as runs. */
    const RegisterGroups &group_ranges(uint32_t user) const { return group_ranges_[user]; }
    void mark_dirty_all() { dirty_groups_ = ~0ull; }
    void mark_dirty(uint64_t groups) { dirty_groups_ |= groups; }

    uint64_t reg64(uint32_t hi_method) const
    {
        return (uint64_t(regs_[hi_method]) << 32) | regs_[hi_method + 1];
    }

    Channel &channel_;
    /*
     * Methods whose before_write and on_write do nothing (an engine's: none by default), most of a pushbuffer's:
     * stored without the two calls. While not quiet_on_, only if written with the value they have.
     */
    RegisterBits quiet_{};
    bool quiet_on_ = false;

private:
    uint32_t class_id_;
    EngineRegs regs_{};
    EngineRegs shadow_{};
    /* The groups marked dirty since a user last took its own (each user's pending_). */
    void collect_dirty()
    {
        if (dirty_groups_) {
            for (uint64_t &p : pending_) {
                p |= dirty_groups_;
            }
            dirty_groups_ = 0;
        }
    }
    std::array<uint8_t, std::tuple_size_v<EngineRegs>> group_of_{};
    uint64_t dirty_groups_ = ~0ull;
    std::array<uint64_t, kMaxUsers> pending_{}, user_masks_{};
    std::array<RegisterBits, kMaxUsers> user_regs_{};
    std::array<RegisterGroups, kMaxUsers> group_ranges_;
};

std::unique_ptr<Engine> make_engine(Channel &channel, uint32_t class_id);
std::unique_ptr<Engine> make_threed_engine(Channel &channel);
std::unique_ptr<Engine> make_dma_engine(Channel &channel);
std::unique_ptr<Engine> make_twod_engine(Channel &channel); /* swvm */
std::unique_ptr<Engine> make_compute_engine(Channel &channel); /* swvm */

} // namespace tegra_gpu
