/*
 * Tegra X1 GM20B GPU core: channels (PFIFO/PBDMA front end).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "engine.h"
#include "memory.h"
#include "mme.h"

namespace tegra_gpu {

class Core;
class BufferRegions;

class Channel {
public:
    Channel(Core &core, uint32_t id, uint64_t pdb, bool big_page_64k);
    ~Channel();

    uint32_t id() const { return id_; }
    Core &core() { return core_; }
    GpuMemory &memory() { return memory_; }
    /*
     * Its address space's buffer cache (BufferRegions), as Ryujinx's belongs to the memory manager: one for
     * constant buffers and one for vertex and index buffers and buffer textures, which the 3D and compute engines
     * share. It outlives the engines, made again when a class is bound again.
     */
    BufferRegions &uniform_regions();
    BufferRegions &buffer_regions();

    /*
     * @words: the words of entries [0, @prefetched) in turn, read when they were submitted (as the GPU's
     * pushbuffer fetch reads ahead of what it runs); the others are read when they run.
     */
    void submit_entries(const uint64_t *entries, uint32_t count, const uint32_t *words = nullptr,
                        uint32_t prefetched = 0);

    /*
     * Waiting on a semaphore acquire not yet satisfied, or a syncpoint not yet reached (as the GPU's channel, which
     * stalls while others go on, for as long as it takes): its work since held. resume() goes on with it once it is
     * (@force: as if it were); true while still waiting.
     */
    bool waiting() const { return waiting_.has_value(); }
    bool waits_syncpt() const { return waiting_ && waiting_->syncpt; }
    bool resume(bool force = false);
    /* The channel's work from here on waits until syncpoint @id reaches @threshold. */
    void wait_syncpt(uint32_t id, uint32_t threshold);
    /*
     * The fence of what was submitted so far: held behind it if the channel waits (true), TegraGpuHost::fence_reached
     * called once the work before it has run, or is dropped with the channel (drop_fences).
     */
    bool hold_fence(uint32_t id, uint32_t value);
    void drop_fences();
    /* How many fences are held: the submissions not run, or not to their end. */
    size_t held_fences() const;

    /* (traces) The channel's state, between submissions; load() takes what save() gave. */
    void save(std::vector<uint8_t> &out) const;
    bool load(const uint8_t *&p, const uint8_t *end);

    /*
     * The method @method (a word offset) with @value of class @class_id, which the console's class refuses: the
     * channel ends there (TegraGpuHost::channel_error).
     */
    void refuse(uint32_t class_id, uint32_t method, uint32_t value);
    bool ended() const { return ended_; }

    /* Services for engines. */
    void syncpt_incr(uint32_t id);
    const std::unordered_map<uint32_t, std::unique_ptr<Engine>> &engines() const { return engines_; }
    /* Execute draws the engines held back. */
    void flush_pending();
    bool mem_write(uint64_t va, const void *buf, size_t len);
    /* A semaphore release: whatever was rendered becomes visible in memory first. */
    bool release_write(uint64_t va, const void *buf, size_t len);
    /*
     * An engine's semaphore reduction (as release_write): the word at @va made @op (the classes' REDUCTION_OP:
     * add, min, max, inc, dec, and, or, xor) of itself and @payload, of @is_signed values for min and max.
     */
    void release_reduce(uint64_t va, uint32_t op, bool is_signed, uint32_t payload);
    /* An engine's semaphore acquire: the channel waits (waiting()) until the word at @va is, or is >=, @payload. */
    void acquire(uint64_t va, uint32_t payload, bool greater_or_equal);
    /* release_write of a samples-passed report the renderer has yet to count (RenderTargetCache::defer_report). */
    void release_report(uint64_t va, size_t len, uint64_t ticket, uint64_t timestamp,
                        std::optional<uint32_t> payload = std::nullopt);
    /* The GPU released @value at @va (Core::released). */
    void released(uint64_t va, uint32_t value);
    uint64_t timestamp() const;
    void log_unimp(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
    /* Log each distinct message once. */
    void log_once(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
    /* Log only when method tracing is on. */
    void trace(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

private:
    struct DmaState {
        uint32_t method = 0;
        uint32_t subchannel = 0;
        uint32_t count = 0;
        bool non_incrementing = false;
        bool increment_once = false;
        /* GRP0_SET/STORE/USE_SUB_DEV_MASK: which subdevices run the methods that follow (only bit 0, this GPU,
           matters) and the stored mask. */
        uint32_t subdev_mask = 0xfff, stored_subdev_mask = 0xfff;
    };

    struct Acquire {
        uint64_t va = 0; /* (a syncpoint's: its id) */
        uint32_t payload = 0, operation = 0;
        std::chrono::steady_clock::time_point since;
        bool syncpt = false;
        bool logged = false; /* (that it waits for long) */
    };

    void process_entry(const uint32_t entry[2], const uint32_t *prefetched = nullptr);
    /*
     * Segment @va of @words words if it is all the parameters but the first of one of the driver's indirect draws
     * (Mme::Known::draw_arrays_ind, draw_elements_ind), which the GPU is still to write: drawn without waiting for
     * them (Engine::draw_indirect). False (nothing done) if not.
     */
    bool draw_indirect(uint64_t va, uint32_t words);
    void process_segment(uint64_t va, uint32_t words);
    /* Pushbuffer words; those after an acquire it waits on are held (held_words_). */
    void process_words(const uint32_t *words, size_t count);
    bool acquired(const Acquire &a, bool flush);
    /*
     * The engine call_method would only pass @subchannel's methods on to (as Engine::write_quiet and write_headers
     * do several at once), null if there is more to do.
     */
    Engine *storing_engine(uint32_t subchannel) const;
    /* The first of the @n data words at @words of the method being run (dma_), those done in one step: how many. */
    size_t process_run(const uint32_t *words, size_t n);
    void call_method(uint32_t subchannel, uint32_t method, uint32_t value, bool last_call);
    /* @engine: the one of its subchannel, or null. */
    void host_method(const Engine *engine, uint32_t method, uint32_t value);
    void macro_call(Engine &engine, uint32_t method, uint32_t value, bool last_call);
    void macro_send(Engine &engine, uint32_t method, uint32_t value);
    bool macro_known(Engine &engine, uint32_t index);
    uint32_t macro_read(Engine &engine, uint32_t method);
    void semaphore(uint32_t control);

    Core &core_;
    uint32_t id_;
    GpuMemory memory_;
    std::unique_ptr<BufferRegions> uniform_regions_, buffer_regions_; /* (before engines_: they outlive them) */
    DmaState dma_;
    std::array<uint32_t, 0x60> host_regs_{};
    std::array<Engine *, 8> subchannels_{};
    std::unordered_map<uint32_t, std::unique_ptr<Engine>> engines_;
    Engine *fed_ = nullptr; /* The engine the last engine method went to. */

    Mme mme_;
    uint32_t macro_method_ = 0; /* Macro being collected, 0 if none. */
    std::vector<uint32_t> macro_params_;
    bool ended_ = false; /* by an error (refuse) */
    /* The acquire waited on (waiting()), and the work held since: the rest of its segment, then entries. */
    std::optional<Acquire> waiting_;
    std::vector<uint32_t> held_words_;
    std::vector<uint32_t> segment_; /* process_segment's words (process_words copies what it holds) */
    struct HeldEntry {
        uint64_t entry;
        bool prefetched;
        std::vector<uint32_t> words; /* (if prefetched) */
        std::optional<Acquire> wait; /* no entry, but a wait_syncpt between them */
        std::optional<std::pair<uint32_t, uint32_t>> fence; /* or a hold_fence: syncpoint and value */
    };
    std::deque<HeldEntry> held_entries_;
};

} // namespace tegra_gpu
