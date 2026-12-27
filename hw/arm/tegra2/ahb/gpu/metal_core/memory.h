/*
 * Tegra X1 GM20B GPU core: GPU virtual memory (GMMU).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
#include <unordered_map>
#include <memory>
#include <vector>

#include "gpu_core.h"

namespace tegra_gpu {

class GpuMemory;

/*
 * Counts by chunk number (of physical memory), most of them in a table indexed by it (two levels, made as
 * used: no hashing), the rest (far up) in a map. add tells whether the chunk went from none to some or back.
 */
class ChunkTable {
public:
    /* +1: it had none and has some now; -1: it had some and has none now; 0: either way, as it was. */
    int add(uint64_t chunk, int delta)
    {
        uint32_t *n = nullptr;
        if (chunk < kChunks) {
            std::unique_ptr<uint32_t[]> &leaf = leaves_[chunk >> kLeafBits];
            if (!leaf) {
                leaf.reset(new uint32_t[size_t(1) << kLeafBits]());
            }
            n = &leaf[chunk & ((uint64_t(1) << kLeafBits) - 1)];
        } else {
            n = &far_[chunk];
        }
        const bool had = *n != 0;
        *n += delta;
        const bool has = *n != 0;
        if (!has && chunk >= kChunks) {
            far_.erase(chunk);
        }
        nonzero_ += int64_t(has) - int64_t(had);
        return int(has) - int(had);
    }
    bool has(uint64_t chunk) const
    {
        if (chunk < kChunks) {
            const std::unique_ptr<uint32_t[]> &leaf = leaves_[chunk >> kLeafBits];
            return leaf && leaf[chunk & ((uint64_t(1) << kLeafBits) - 1)];
        }
        return far_.count(chunk) != 0;
    }
    bool empty() const { return nonzero_ == 0; }

private:
    static constexpr unsigned kLeafBits = 12;
    static constexpr uint64_t kChunks = uint64_t(1) << 24; /* (of 64 KiB: physical memory below 1 TiB) */
    std::vector<std::unique_ptr<uint32_t[]>> leaves_ = std::vector<std::unique_ptr<uint32_t[]>>(kChunks >> kLeafBits);
    std::unordered_map<uint64_t, uint32_t> far_;
    int64_t nonzero_ = 0;
};

/* Told about each access before it happens. */
class MemoryObserver {
public:
    virtual ~MemoryObserver() = default;
    virtual void on_access(GpuMemory &memory, uint64_t va, size_t len, bool is_write) = 0;

    /*
     * The observer has (@delta > 0) or no longer has something in kObserveShift-sized @chunk of physical
     * memory. Accesses to chunks with nothing skip it, through whatever address maps them (as Ryujinx tracks
     * physical memory), with a bit test, not a call that looks it up.
     */
    static constexpr unsigned kObserveShift = 16;
    void observe_chunk(uint64_t chunk, int delta);
    bool observes_any() const { return !observed_counts_.empty(); }
    /* Whether something may be in physical [@pa, @pa + @len): no false "no". */
    bool observes(uint64_t pa, uint64_t len) const
    {
        const uint64_t first = pa >> kObserveShift, last = (pa + len - 1) >> kObserveShift;
        if (last - first >= 4096) {
            return true; /* (not looked at) */
        }
        for (uint64_t c = first; c <= last; c++) {
            const uint64_t i = c & kObserveMask;
            if (observed_bits_[i / 64] >> (i % 64) & 1) {
                return true;
            }
        }
        return false;
    }

private:
    /*
     * observe_chunk's counts, and a bit per chunk with any (folded: a bit may stand for several, a chunk in
     * the bits' range and those far up on it).
     */
    static constexpr uint64_t kObserveMask = (1ull << 24) - 1;
    ChunkTable observed_counts_;
    std::unordered_map<uint64_t, uint32_t> observed_folds_; /* the chunks far up (past the mask) on each bit */
    std::vector<uint64_t> observed_bits_ = std::vector<uint64_t>((kObserveMask + 1) / 64);
};

class GpuMemory {
public:
    GpuMemory(const TegraGpuHost &host, uint64_t pdb, bool big_page_64k)
        : host_(host), pdb_(pdb), big_page_64k_(big_page_64k) {}

    uint64_t pdb() const { return pdb_; }
    /* The kind of the page of @va (TegraGpuHost::page_kind; 0xff unmapped); whether a kind is a pitch one. */
    uint32_t page_kind(uint64_t va);
    static bool pitch_kind(uint32_t kind) { return kind == 0x00 || kind == 0xfd; }
    bool big_page_64k() const { return big_page_64k_; }

    void set_observer(MemoryObserver *observer) { observer_ = observer; }
    /* Whether the observer may have something in [va, va + len), by the physical memory mapped there. */
    bool observed(uint64_t va, size_t len);

    bool read(uint64_t va, void *buf, size_t len);
    /* Like read(), but zero-fills unmapped pages and returns bytes read from mapped pages. */
    size_t read_partial(uint64_t va, void *buf, size_t len);
    bool write(uint64_t va, const void *buf, size_t len);

    /*
     * A number that grows when [va, va + len) is written by anyone, see
     * TegraGpuHost::write_seq. Counts as a read for the observer.
     */
    bool write_seq(uint64_t va, size_t len, uint64_t &seq);
    /* write_seq unseen by the observer: for a caller that knows it has nothing there. */
    bool write_seq_unobserved(uint64_t va, size_t len, uint64_t &seq);
    /*
     * [va, va + len) as runs of pages contiguous in physical memory (address, length): false if not all
     * mapped or in more than @max runs. They stay while flushes() does; write_seq_runs then is write_seq_unobserved
     * without the translations.
     */
    bool physical_runs(uint64_t va, size_t len, std::vector<std::pair<uint64_t, uint64_t>> &runs, size_t max);
    /*
     * The physical memory [va, va + len) maps, as runs (address, length) in address order, those of pages
     * not mapped left out: what is there for other addresses to share. The answer as last worked out for the
     * range, while flushes() stays: valid until the next call (it may be another range's then).
     */
    const std::vector<std::pair<uint64_t, uint64_t>> &mapped_runs_kept(uint64_t va, size_t len);
    /* How many bytes from @va on are mapped and readable, up to @len. */
    uint64_t mapped_prefix(uint64_t va, uint64_t len);
    /* The same if all of the range is mapped and readable, else nullptr. */
    const std::vector<std::pair<uint64_t, uint64_t>> *readable_runs_kept(uint64_t va, size_t len)
    {
        const RunsMemo &m = runs_memo(va, len);
        return m.readable ? &m.runs : nullptr;
    }
    /*
     * A key of the physical memory [va, va + len) maps (its runs, and the holes between them), mixed into
     * @seed: the same through any address mapping it the same way, another once the address maps other memory (as
     * Ryujinx's buffer and texture caches find theirs by physical address). By the address if none of it is mapped.
     */
    uint64_t place_key(uint64_t va, uint64_t len, uint64_t seed);
    uint64_t write_seq_runs(const std::vector<std::pair<uint64_t, uint64_t>> &runs) const;

    bool read32(uint64_t va, uint32_t &out) { return read(va, &out, sizeof(out)); }
    /*
     * Reads are of memory as it was when the work being run was submitted (TegraGpuHost.phys_read_submitted);
     * these of memory as it is (semaphores).
     */
    bool read_live(uint64_t va, void *buf, size_t len);
    bool read32_live(uint64_t va, uint32_t &out) { return read_live(va, &out, sizeof(out)); }
    bool write32(uint64_t va, uint32_t value) { return write(va, &value, sizeof(value)); }

    /*
     * Translations are cached until this is called; page tables are
     * expected to stay put during a submission.
     */
    void flush_tlb()
    {
        flushes_ = next_flushes(); /* (the page table's blocks are cleared when next used) */
    }
    /* The host's write_generation (0 if it has none): while it stays, so do all write_seq answers. */
    uint64_t write_generation() const { return host_.write_generation ? host_.write_generation(host_.opaque) : 0; }
    /*
     * The host's version of physical @runs (gen_table): the newest of their blocks' and all memory's; while
     * it stays, so do their write_seq answers. Without the table, write_generation; 0 if not known.
     */
    uint64_t runs_gen(const std::pair<uint64_t, uint64_t> *runs, size_t n) const;
    uint64_t runs_gen(const std::vector<std::pair<uint64_t, uint64_t>> &runs) const
    {
        return runs_gen(runs.data(), runs.size());
    }
    /*
     * The versions runs_gen(@runs, @n) takes the newest of (all memory's first), at most @max into @out: their
     * number, 0 if more or not known. slots_gen of them is runs_gen's answer, with none of its walk.
     */
    size_t gen_slots(const std::pair<uint64_t, uint64_t> *runs, size_t n, const uint64_t **out, size_t max) const;
    static uint64_t slots_gen(const uint64_t *const *slots, size_t n)
    {
        uint64_t v = 0;
        for (size_t i = 0; i < n; i++) {
            v = std::max(v, __atomic_load_n(slots[i], __ATOMIC_ACQUIRE));
        }
        return v;
    }
    /* Another with each flush_tlb, and never another memory's: while it stays, so do the translations. */
    uint64_t flushes() const { return flushes_; }
    /* At a submission: flush_tlb, unless the host says no translation changed (as_generation). */
    void flush_tlb_if_changed()
    {
        const uint64_t gen = host_.as_generation ? host_.as_generation(host_.opaque) : 0;
        if (!host_.as_generation || gen != tlb_gen_) {
            flush_tlb();
            tlb_gen_ = gen;
        }
    }

    /* GPU virtual to GPU physical. Also returns the bytes left in the page. */
    std::optional<uint64_t> translate(uint64_t va, bool is_write, uint64_t &page_left);

    /*
     * If [va, va + len) maps to contiguous host RAM, returns the host pointer
     * (for UMA zero-copy); otherwise nullptr.
     */
    /* Whether [pa, pa + len) is read as it was when the work was submitted, not from a host pointer. */
    bool kept(uint64_t pa, uint64_t len) const { return host_.phys_kept && host_.phys_kept(host_.opaque, pa, len); }
    /* Whether phys_read_submitted would read [@pa, @pa + @len) as it is (TegraGpuSubmittedState). */
    bool plain_submitted(uint64_t pa, size_t len) const
    {
        const TegraGpuSubmittedState *s = host_.submitted_state;
        if (!s || (pa & (s->page_bytes - 1)) + len > s->page_bytes) {
            return false;
        }
        const uint64_t page = (pa - s->base) / s->page_bytes;
        if (pa < s->base || page >= s->pages) {
            return true;
        }
        return __atomic_load_n(&s->watched[page], __ATOMIC_RELAXED) &&
               (__atomic_load_n(s->count, __ATOMIC_SEQ_CST) == 0 || __atomic_load_n(s->job,
                                                                                    __ATOMIC_SEQ_CST) == ~0ull ||
                __atomic_load_n(&s->kept[page], __ATOMIC_RELAXED) == 0);
    }
    /*
     * @va's page, if in host memory, readable and nothing observing it (MemoryObserver::observes): read_window
     * reads in it as read would, without the page lookup and the observer's check. Valid while the translations and
     * what the observer observes stay.
     */
    struct Window {
        uint64_t va = 0, len = 0, pa = 0;
        const uint8_t *host = nullptr;
    };
    bool page_window(uint64_t va, Window &w);
    bool read_window(const Window &w, uint64_t va, void *buf, size_t len)
    {
        const uint64_t off = va - w.va, pa = w.pa + off;
        if (host_.phys_read_submitted) {
            if (plain_submitted(pa, len)) {
                std::memcpy(buf, w.host + off, len);
                return true;
            }
            return host_.phys_read_submitted(host_.opaque, pa, buf, len);
        }
        if (!kept(pa, len)) {
            std::memcpy(buf, w.host + off, len);
            return true;
        }
        return host_.phys_read(host_.opaque, pa, buf, len);
    }
    /*
     * A few page_windows, made as reads ask for them (read_windowed): a caller's, for a run of small reads (a
     * gather's, a shader's dependencies), in which nothing changes the translations or what the observer observes.
     */
    struct Windows {
        std::array<Window, 4> w;
        uint32_t n = 0;
    };
    bool read_windowed(Windows &ws, uint64_t va, void *buf, size_t len)
    {
        for (uint32_t i = 0; i < ws.n; i++) {
            const Window &w = ws.w[i];
            if (va - w.va < w.len && w.len - (va - w.va) >= len) {
                return read_window(w, va, buf, len);
            }
        }
        if (ws.n < ws.w.size() && page_window(va, ws.w[ws.n])) {
            const Window &w = ws.w[ws.n++];
            if (w.len - (va - w.va) >= len) {
                return read_window(w, va, buf, len);
            }
        }
        return read(va, buf, len);
    }
    void *host_ptr(uint64_t va, size_t len, bool is_write);
    /* As host_ptr, without telling the observer: pending writes there need not have landed. */
    void *host_run(uint64_t va, size_t len, bool is_write);
    /*
     * host_run in pieces, each contiguous in host memory, in address order: (offset in [va, va + len), host
     * pointer, length). False if some of it is not in host memory, or it is in more than @max pieces.
     */
    struct HostRun {
        size_t offset;
        uint8_t *at;
        size_t size;
    };
    bool host_runs(uint64_t va, size_t len, bool is_write, std::vector<HostRun> &runs, size_t max);
    /* [va, va + len) was written in place (not through write): as if by write, for write_seq. */
    bool wrote(uint64_t va, size_t len);

private:
    static constexpr unsigned kSmallPageShift = 12;

    /* What walk finds for a page. */
    struct Translation {
        unsigned shift = 0; /* of the page size */
        uint64_t pa = 0;
        bool readable = false;
        bool writable = false;
    };
    /* @kind: also the page's kind (TegraGpuHost::page_kind), if found. */
    bool walk(uint64_t va, Translation &out, uint32_t *kind = nullptr);
    /*
     * The page table, as Ryujinx's GPU MemoryManager: every 4 KiB page's translation (a big page's in each of
     * its 4 KiB pages), walked when first asked for and kept until the address space changes (flushes_), those not
     * mapped too; 64 MiB of pages to a block, allocated when first used.
     */
    static constexpr unsigned kPageBlockShift = 26;
    static constexpr size_t kPageBlockPages = size_t(1) << (kPageBlockShift - kSmallPageShift);
    static constexpr uint64_t kPageKnown = 1, kPageMapped = 2, kPageReadable = 4, kPageWritable = 8;
    static constexpr unsigned kPageShiftAt = 4, kPagePaAt = 12;
    struct Page {
        /* 0: not known yet; else known, and if mapped its flags, page shift and address (the page's start) */
        uint64_t word = 0;
        /* The page in host memory (phys_ram_ptr), if all of it is in one region: read from in place. */
        const uint8_t *host = nullptr;
        unsigned shift() const { return unsigned(word >> kPageShiftAt) & 0x3f; }
        uint64_t pa() const { return word >> kPagePaAt << kSmallPageShift; }
        bool readable() const { return word & kPageReadable; }
        bool writable() const { return word & kPageWritable; }
    };
    /* @va's page; nullptr if not mapped. Valid until the next call. */
    const Page *page(uint64_t va);
    struct PageBlock {
        std::unique_ptr<Page[]> pages;
        uint64_t flushes = 0;
    };
    std::vector<PageBlock> page_blocks_ = std::vector<PageBlock>(size_t(1) << (38 - kPageBlockShift));
    Page beyond_; /* (page's answer for an address past the table) */
    template <typename F> bool access(uint64_t va, size_t len, bool is_write, F &&fn);

    const TegraGpuHost &host_;
    uint64_t pdb_;
    bool big_page_64k_;
    MemoryObserver *observer_ = nullptr;
    /*
     * write_seq's last answers, by range: its physical runs (at most kSeqRuns, as of flushes_) and their
     * version (runs_gen) then; while that stays, so does the answer, without translating or asking the host.
     */
    static constexpr size_t kSeqRuns = 4;
    struct SeqMemo {
        uint64_t va = 0, len = 0, flushes = ~0ull, gen = 0, seq = 0;
        uint32_t n = 0;
        std::array<std::pair<uint64_t, uint64_t>, kSeqRuns> runs;
    };
    static constexpr size_t kSeqMemos = 4096; /* (a constant: indexed by a mask, not a division) */
    std::vector<SeqMemo> seq_memo_ = std::vector<SeqMemo>(kSeqMemos);
    bool page_write_seq(uint64_t va, uint64_t pa, size_t len, uint64_t &seq);
    /* place_key's last answers of ranges of more than a page, by range: they stay while flushes_ does. */
    struct PlaceMemo {
        uint64_t va = 0, len = 0, seed = 0, flushes = ~0ull, key = 0;
    };
    static constexpr size_t kPlaceMemos = 4096;
    std::vector<PlaceMemo> place_memo_ = std::vector<PlaceMemo>(kPlaceMemos);
    /* mapped_runs_kept's, by range. */
    struct RunsMemo {
        uint64_t va = 0, len = 0, flushes = ~0ull;
        std::vector<std::pair<uint64_t, uint64_t>> runs;
        bool readable = false, writable = false; /* all of it mapped and readable, writable */
    };
    const RunsMemo &runs_memo(uint64_t va, size_t len) { return runs_memo_in(runs_memo_, va, len); }
    const RunsMemo &runs_memo_in(std::vector<RunsMemo> &table, uint64_t va, size_t len);
    static constexpr size_t kRunsMemos = 4096;
    std::vector<RunsMemo> runs_memo_ = std::vector<RunsMemo>(kRunsMemos);
    /*
     * physical_runs' own (it copies its answer at once): runs_memo_'s answers are held by callers across calls
     * that could come here (mapped_runs_kept, host_runs), which an answer here must not overwrite.
     */
    std::vector<RunsMemo> phys_memo_ = std::vector<RunsMemo>(kRunsMemos);
    uint64_t tlb_gen_ = 0;
    static uint64_t next_flushes()
    {
        static std::atomic<uint64_t> last{ 0 };
        return last.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    uint64_t flushes_ = next_flushes();
};

} // namespace tegra_gpu
