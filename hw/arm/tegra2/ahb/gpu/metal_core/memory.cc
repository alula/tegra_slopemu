/*
 * Tegra X1 GM20B GPU core: GPU virtual memory (GMMU).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "memory.h"

#include <algorithm>
#include <cstring>

#include "surface.h"

namespace tegra_gpu {

namespace {

constexpr unsigned kVaBits = 38;

} // namespace

const GpuMemory::Page *GpuMemory::page(uint64_t va)
{
    const auto word = [](const Translation &t) {
        return kPageKnown | kPageMapped | (t.readable ? kPageReadable : 0) | (t.writable ? kPageWritable : 0) |
               uint64_t(t.shift) << kPageShiftAt | t.pa >> kSmallPageShift << kPagePaAt;
    };
    const auto host = [&](const Translation &t) {
        return host_.phys_ram_ptr ? static_cast<const uint8_t *>(
                                        host_.phys_ram_ptr(host_.opaque, t.pa, 1ull << t.shift, false))
                                  : nullptr;
    };
    const uint64_t b = va >> kPageBlockShift;
    if (b >= page_blocks_.size()) {
        Translation t;
        if (!walk(va, t)) {
            return nullptr;
        }
        beyond_ = { word(t), host(t) };
        return &beyond_;
    }
    PageBlock &block = page_blocks_[b];
    if (!block.pages) {
        block.pages.reset(new Page[kPageBlockPages]);
        block.flushes = flushes_;
    } else if (block.flushes != flushes_) {
        std::fill_n(block.pages.get(), kPageBlockPages, Page{});
        block.flushes = flushes_;
    }
    Page &p = block.pages[(va >> kSmallPageShift) % kPageBlockPages];
    if (!p.word) {
        Translation t;
        if (!walk(va, t)) {
            p.word = kPageKnown;
            return nullptr;
        }
        const Page found{ word(t), host(t) };
        /* (Its 4 KiB pages in this block, all of a big one's.) */
        const uint64_t first = va >> t.shift << t.shift;
        for (uint64_t a = first; a < first + (1ull << t.shift); a += 1ull << kSmallPageShift) {
            if (a >> kPageBlockShift == b) {
                block.pages[(a >> kSmallPageShift) % kPageBlockPages] = found;
            }
        }
    }
    return p.word & kPageMapped ? &p : nullptr;
}

std::optional<uint64_t> GpuMemory::translate(uint64_t va, bool is_write, uint64_t &page_left)
{
    const Page *found = page(va);
    if (!found) {
        return std::nullopt;
    }
    if (is_write ? !found->writable() : !found->readable()) {
        return std::nullopt;
    }
    const uint64_t page_mask = (1ULL << found->shift()) - 1;
    page_left = (page_mask + 1) - (va & page_mask);
    return found->pa() + (va & page_mask); /* a host's big page need not be aligned (translate_run) */
}

/*
 * A PDE points to a small page table, a big page table or both; a VA is
 * mapped by whichever has a valid PTE for it.
 */
uint32_t GpuMemory::page_kind(uint64_t va)
{
    Translation t;
    uint32_t kind = 0;
    return walk(va, t, &kind) ? kind : 0xff;
}

bool GpuMemory::walk(uint64_t va, Translation &entry, uint32_t *kind)
{
    if (kind && (host_.translate_run || host_.translate)) {
        *kind = host_.page_kind ? host_.page_kind(host_.opaque, pdb_, va & ~((1ULL << kSmallPageShift) - 1)) : 0;
    }
    /* A big page's worth mapped contiguously: one entry for all of it. */
    const unsigned big = big_page_64k_ ? 16 : 17;
    if (host_.translate_run) {
        const uint64_t block = va & ~((1ULL << big) - 1);
        uint64_t pa, run;
        bool writable;
        if (host_.translate_run(host_.opaque, pdb_, block, &pa, &writable, &run) && run >= (1ULL << big)) {
            entry.shift = big;
            entry.writable = writable;
            entry.readable = true;
            entry.pa = pa;
            return true;
        }
    }
    if (host_.translate) {
        uint64_t pa;
        bool writable;
        if (!host_.translate(host_.opaque, pdb_, va & ~((1ULL << kSmallPageShift) - 1), &pa, &writable)) {
            return false;
        }
        entry.shift = kSmallPageShift;
        entry.writable = writable;
        entry.readable = true;
        entry.pa = pa;
        return true;
    }
    const unsigned pde_shift = big_page_64k_ ? 26 : 27;
    const unsigned big_shift = big_page_64k_ ? 16 : 17;
    const uint64_t pde_index = (va & ((1ULL << kVaBits) - 1)) >> pde_shift;
    const uint64_t in_pde = va & ((1ULL << pde_shift) - 1);

    uint32_t pde[2];
    if (!host_.phys_read(host_.opaque, pdb_ + pde_index * 8, pde, sizeof(pde))) {
        return false;
    }

    struct {
        bool valid;
        uint64_t base;
        unsigned shift;
    } tables[2] = {
        /* Small page table, video memory aperture, volatile. */
        { (pde[1] & 0x1) && (pde[1] & 0x4), uint64_t(pde[1] >> 4) << 12, kSmallPageShift },
        /* Big page table, video memory aperture, volatile. */
        { (pde[0] & 0x1) && (pde[1] & 0x8), uint64_t(pde[0] >> 4) << 12, big_shift },
    };
    for (const auto &t : tables) {
        uint32_t pte[2];
        if (!t.valid ||
            !host_.phys_read(host_.opaque, t.base + (in_pde >> t.shift) * 8, pte, sizeof(pte)) ||
            !(pte[0] & 0x1)) {
            continue;
        }
        entry.shift = t.shift;
        /* Read-only, or read disabled. */
        entry.writable = !(pte[0] & 0x4);
        entry.readable = !(pte[1] & 0x40000000);
        entry.pa = uint64_t(pte[0] >> 4) << 12;
        if (kind) {
            *kind = (pte[1] >> 4) & 0xff;
        }
        return true;
    }
    return false;
}

template <typename F>
bool GpuMemory::access(uint64_t va, size_t len, bool is_write, F &&fn)
{
    size_t done = 0;
    while (done < len) {
        uint64_t page_left;
        auto pa = translate(va + done, is_write, page_left);
        if (!pa) {
            return false;
        }
        size_t chunk = std::min<uint64_t>(len - done, page_left);
        if (!fn(*pa, done, chunk)) {
            return false;
        }
        done += chunk;
    }
    return true;
}

bool GpuMemory::read(uint64_t va, void *buf, size_t len)
{
    /* In one page (most reads, a few bytes): the observer asked of it as found, not walked for again. */
    const Page *e = page(va);
    if (observer_ && observer_->observes_any()) {
        const uint64_t off = e ? va & ((1ull << e->shift()) - 1) : 0;
        if (e && off + len <= (1ull << e->shift()) ? len && observer_->observes(e->pa() + off, len) : observed(va,
                                                                                                               len)) {
            observer_->on_access(*this, va, len, false);
            e = page(va); /* (what it did may have changed the table) */
        }
    }
    auto *out = static_cast<uint8_t *>(buf);
    /* In one page in host memory (most reads, a few bytes): from there, as phys_read would. */
    if (e && e->readable() && e->host) {
        const uint64_t off = va & ((1ull << e->shift()) - 1);
        if (off + len <= (1ull << e->shift())) {
            /*
             * The host's read of it, which knows whether the work reads it as it was: asked once; or read
             * here when the host would read it as it is (TegraGpuSubmittedState).
             */
            if (host_.phys_read_submitted) {
                if (plain_submitted(e->pa() + off, len)) {
                    std::memcpy(out, e->host + off, len);
                    return true;
                }
                return host_.phys_read_submitted(host_.opaque, e->pa() + off, out, len);
            }
            if (!kept(e->pa() + off, len)) {
                std::memcpy(out, e->host + off, len);
                return true;
            }
        }
    }
    const auto phys_read = host_.phys_read_submitted ? host_.phys_read_submitted : host_.phys_read;
    return access(va, len, false, [&](uint64_t pa, size_t off, size_t chunk) {
        return phys_read(host_.opaque, pa, out + off, chunk);
    });
}

bool GpuMemory::page_window(uint64_t va, Window &w)
{
    const Page *e = page(va);
    if (!e || !e->readable() || !e->host) {
        return false;
    }
    const uint64_t size = 1ull << e->shift();
    if (observer_ && observer_->observes_any() && observer_->observes(e->pa(), size)) {
        return false;
    }
    w = { va & ~(size - 1), size, e->pa(), e->host };
    return true;
}

bool GpuMemory::read_live(uint64_t va, void *buf, size_t len)
{
    if (observer_ && observed(va, len)) {
        observer_->on_access(*this, va, len, false);
    }
    auto *out = static_cast<uint8_t *>(buf);
    return access(va, len, false, [&](uint64_t pa, size_t off, size_t chunk) {
        return host_.phys_read(host_.opaque, pa, out + off, chunk);
    });
}

size_t GpuMemory::read_partial(uint64_t va, void *buf, size_t len)
{
    const auto phys_read = host_.phys_read_submitted ? host_.phys_read_submitted : host_.phys_read;
    if (observer_ && observed(va, len)) {
        observer_->on_access(*this, va, len, false);
    }
    auto *out = static_cast<uint8_t *>(buf);
    size_t done = 0;
    size_t mapped = 0;
    while (done < len) {
        /* Step at 4 KiB granularity because SMMU maps 4 KiB pages inside 64/128 KiB GMMU big pages. */
        const uint64_t small_left =
            (1ULL << kSmallPageShift) - ((va + done) & ((1ULL << kSmallPageShift) - 1));
        uint64_t page_left = 0;
        auto pa = translate(va + done, false, page_left);
        const size_t chunk = std::min<uint64_t>(len - done, pa ? std::min(page_left, small_left) : small_left);
        /* In host memory, read as it is (plain_submitted): from there, as read's one-page reads. */
        const Page *e = pa && host_.phys_read_submitted ? page(va + done) : nullptr;
        if (e && e->readable() && e->host && plain_submitted(*pa, chunk)) {
            std::memcpy(out + done, e->host + ((va + done) & ((1ull << e->shift()) - 1)), chunk);
            mapped += chunk;
        } else if (pa && phys_read(host_.opaque, *pa, out + done, chunk)) {
            mapped += chunk;
        } else {
            std::memset(out + done, 0, chunk);
        }
        done += chunk;
    }
    return mapped;
}

bool GpuMemory::write(uint64_t va, const void *buf, size_t len)
{
    if (observer_ && observed(va, len)) {
        observer_->on_access(*this, va, len, true);
    }
    auto *in = static_cast<const uint8_t *>(buf);
    return access(va, len, true, [&](uint64_t pa, size_t off, size_t chunk) {
        return host_.phys_write(host_.opaque, pa, in + off, chunk);
    });
}

bool GpuMemory::wrote(uint64_t va, size_t len)
{
    /*
     * By physical run (runs_memo: kept while the mappings stay), a call each: a write-back landing tells the
     * host of a few runs, not of each page with a walk for it. Page by page if the host will not take a run whole.
     */
    const RunsMemo &m = runs_memo(va, len);
    if (len && m.writable) {
        size_t done = 0;
        for (const auto &[pa, n] : m.runs) {
            if (!host_.phys_write(host_.opaque, pa, nullptr, n)) {
                break;
            }
            done += n;
        }
        if (done == len) {
            return true;
        }
    }
    return access(va, len, true, [&](uint64_t pa, size_t, size_t chunk) {
        return host_.phys_write(host_.opaque, pa, nullptr, chunk);
    });
}

bool GpuMemory::write_seq(uint64_t va, size_t len, uint64_t &seq)
{
    /* In one page (each constant buffer's, page by page): found once, for the observer, the memo and the host. */
    if (const Page *e = page(va); e && len && (va & ((1ull << e->shift()) - 1)) + len <= 1ull << e->shift()) {
        const uint64_t pa = e->pa() + (va & ((1ull << e->shift()) - 1));
        const bool readable = e->readable();
        if (!observer_ || !observer_->observes_any() || !observer_->observes(pa, len)) {
            return readable ? page_write_seq(va, pa, len, seq) : write_seq_unobserved(va, len, seq);
        }
        observer_->on_access(*this, va, len, false); /* (which may change the table) */
    } else if (observer_ && observed(va, len)) {
        observer_->on_access(*this, va, len, false);
    }
    return write_seq_unobserved(va, len, seq);
}

/* write_seq_unobserved of a range in one page, readable, at physical @pa: the same memo and the same question. */
bool GpuMemory::page_write_seq(uint64_t va, uint64_t pa, size_t len, uint64_t &seq)
{
    /* In a small page: the host answers for a clean one as fast as the memo is found (else it has its own). */
    if ((pa & 0xfff) + len <= 0x1000) {
        seq = host_.write_seq(host_.opaque, pa, len);
        return true;
    }
    SeqMemo &m = seq_memo_[(va >> 8 ^ len * 0x9E3779B97F4A7C15ull >> 40) % kSeqMemos];
    const std::pair<uint64_t, uint64_t> run{ pa, len };
    const uint64_t gen = host_.gen_table ? runs_gen(&run, 1) : 0; /* (before asking) */
    const bool same = m.va == va && m.len == len;
    if (gen && same && m.n && m.flushes == flushes_ && m.gen == gen) {
        seq = m.seq;
        return true;
    }
    seq = host_.write_seq(host_.opaque, pa, len);
    if (gen) {
        m.va = va;
        m.len = len;
        m.flushes = flushes_;
        m.gen = gen;
        m.seq = seq;
        m.n = 1;
        m.runs[0] = run;
    } else if (same) {
        m.n = 0;
    }
    return true;
}

void MemoryObserver::observe_chunk(uint64_t chunk, int delta)
{
    const int went = observed_counts_.add(chunk, delta);
    if (!went) {
        return;
    }
    const uint64_t i = chunk & kObserveMask;
    const bool far = chunk > kObserveMask;
    if (went > 0) {
        if (far) {
            observed_folds_[i]++;
        }
        observed_bits_[i / 64] |= 1ull << (i % 64);
        return;
    }
    if (far) {
        auto it = observed_folds_.find(i);
        if (--it->second == 0) {
            observed_folds_.erase(it);
        }
    }
    /* (Another chunk folded onto the same bit keeps it: the one in range, or one far up.) */
    if (observed_folds_.count(i) || (far && observed_counts_.has(i))) {
        return;
    }
    observed_bits_[i / 64] &= ~(1ull << (i % 64));
}

bool GpuMemory::observed(uint64_t va, size_t len)
{
    if (!observer_ || !observer_->observes_any() || !len) {
        return false;
    }
    /* Larger ones by their physical runs, kept: walked once while the mapping stays. */
    if (len > 2 << kSmallPageShift) {
        for (const auto &[pa, n] : mapped_runs_kept(va, len)) {
            if (observer_->observes(pa, n)) {
                return true;
            }
        }
        return false;
    }
    for (uint64_t at = va, end = va + len; at < end;) {
        const Page *e = page(at);
        const uint64_t page = 1ull << (e ? e->shift() : kSmallPageShift);
        const uint64_t n = std::min<uint64_t>(end - at, page - (at & (page - 1)));
        if (e && observer_->observes(e->pa() + (at & (page - 1)), n)) {
            return true;
        }
        at += n;
    }
    return false;
}

uint64_t GpuMemory::mapped_prefix(uint64_t va, uint64_t len)
{
    uint64_t done = 0, left;
    while (done < len && translate(va + done, false, left)) {
        done += left;
    }
    return std::min(done, len);
}

const std::vector<std::pair<uint64_t, uint64_t>> &GpuMemory::mapped_runs_kept(uint64_t va, size_t len)
{
    return runs_memo(va, len).runs;
}

const GpuMemory::RunsMemo &GpuMemory::runs_memo_in(std::vector<RunsMemo> &table, uint64_t va, size_t len)
{
    RunsMemo &memo = table[(va >> 8 ^ len * 0x9E3779B97F4A7C15ull >> 40) % kRunsMemos];
    if (memo.va != va || memo.len != len || memo.flushes != flushes_) {
        /* (The mapped runs, also telling whether all of it is there to read.) */
        memo.runs.clear();
        memo.readable = memo.writable = true;
        for (uint64_t at = va, end = va + len; at < end;) {
            const Page *e = page(at);
            const uint64_t page = 1ull << (e ? e->shift() : kSmallPageShift);
            const uint64_t n = std::min<uint64_t>(end - at, page - (at & (page - 1)));
            memo.readable = memo.readable && e && e->readable();
            memo.writable = memo.writable && e && e->writable();
            if (e) {
                const uint64_t pa = e->pa() + (at & (page - 1));
                if (!memo.runs.empty() && memo.runs.back().first + memo.runs.back().second == pa) {
                    memo.runs.back().second += n;
                } else {
                    memo.runs.push_back({ pa, n });
                }
            }
            at += n;
        }
        memo.va = va;
        memo.len = len;
        memo.flushes = flushes_;
    }
    return memo;
}

uint64_t GpuMemory::place_key(uint64_t va, uint64_t len, uint64_t seed)
{
    PlaceMemo *memo = nullptr;
    if (len > (1ull << kSmallPageShift)) {
        memo = &place_memo_[(va >> 8 ^ len * 0x9E3779B97F4A7C15ull >> 40 ^ seed) % kPlaceMemos];
        if (memo->va == va && memo->len == len && memo->seed == seed && memo->flushes == flushes_) {
            return memo->key;
        }
    }
    uint64_t h = seed, run[2] = { 0, 0 };
    bool mapped = false;
    const auto put = [&](uint64_t a, uint64_t n) {
        if (run[1]) {
            h = hash_bytes(run, sizeof(run), h);
        }
        run[0] = a;
        run[1] = n;
    };
    for (uint64_t at = va, end = va + std::max<uint64_t>(len, 1); at < end;) {
        const Page *e = page(at);
        const uint64_t page = 1ull << (e ? e->shift() : kSmallPageShift);
        const uint64_t n = std::min<uint64_t>(end - at, page - (at & (page - 1)));
        if (!e) {
            put(~0ull, n); /* (a hole: where the next run starts in the range matters) */
        } else if (const uint64_t pa = e->pa() + (at & (page - 1)); run[1] && run[0] != ~0ull &&
                   run[0] + run[1] == pa) {
            run[1] += n;
        } else {
            put(pa, n);
        }
        mapped = mapped || e;
        at += n;
    }
    put(0, 0);
    if (!mapped) {
        const uint64_t at[2] = { va, pdb_ };
        h = hash_bytes(at, sizeof(at), h ^ 0xa5a5a5a5a5a5a5a5ull);
    }
    if (memo) {
        *memo = { va, len, seed, flushes_, h };
    }
    return h;
}

size_t GpuMemory::gen_slots(const std::pair<uint64_t, uint64_t> *runs, size_t n, const uint64_t **out,
                            size_t max) const
{
    const TegraGpuGenTable *t = host_.gen_table;
    if (!t || !max) {
        return 0;
    }
    size_t k = 0;
    out[k++] = t->global;
    for (size_t i = 0; i < n; i++) {
        const auto [pa, len] = runs[i];
        const int r = pa - t->base[0] < t->size[0] ? 0 : pa - t->base[1] < t->size[1] ? 1 : -1;
        if (r < 0 || !len || len > t->size[r] - (pa - t->base[r])) {
            return 0;
        }
        const uint64_t page = t->first_page[r] + ((pa - t->base[r]) >> t->page_shift);
        const uint64_t last = t->first_page[r] + ((pa - t->base[r] + len - 1) >> t->page_shift);
        const uint64_t group = t->supers ? 1ull << t->super_blocks_log2 : 0;
        for (uint64_t b = page >> t->block_pages_log2, end = last >> t->block_pages_log2; b <= end;) {
            if (k == max) {
                return 0;
            }
            if (group && !(b & (group - 1)) && end - b >= group - 1) {
                out[k++] = &t->supers[b >> t->super_blocks_log2];
                b += group;
            } else {
                out[k++] = &t->blocks[b];
                b++;
            }
        }
    }
    return k;
}

uint64_t GpuMemory::runs_gen(const std::pair<uint64_t, uint64_t> *runs, size_t n) const
{
    const TegraGpuGenTable *t = host_.gen_table;
    if (!t) {
        return write_generation();
    }
    uint64_t v = __atomic_load_n(t->global, __ATOMIC_ACQUIRE);
    for (size_t i = 0; i < n; i++) {
        const auto [pa, len] = runs[i];
        const int r = pa - t->base[0] < t->size[0] ? 0 : pa - t->base[1] < t->size[1] ? 1 : -1;
        if (r < 0 || !len || len > t->size[r] - (pa - t->base[r])) {
            return 0;
        }
        const uint64_t page = t->first_page[r] + ((pa - t->base[r]) >> t->page_shift);
        const uint64_t last = t->first_page[r] + ((pa - t->base[r] + len - 1) >> t->page_shift);
        /* A group of blocks it covers all of by the group's own (supers). */
        const uint64_t group = t->supers ? 1ull << t->super_blocks_log2 : 0;
        for (uint64_t b = page >> t->block_pages_log2, end = last >> t->block_pages_log2; b <= end;) {
            if (group && !(b & (group - 1)) && end - b >= group - 1) {
                v = std::max(v, __atomic_load_n(&t->supers[b >> t->super_blocks_log2], __ATOMIC_ACQUIRE));
                b += group;
            } else {
                v = std::max(v, __atomic_load_n(&t->blocks[b], __ATOMIC_ACQUIRE));
                b++;
            }
        }
    }
    return v;
}

bool GpuMemory::write_seq_unobserved(uint64_t va, size_t len, uint64_t &seq)
{
    SeqMemo &m = seq_memo_[(va >> 8 ^ len * 0x9E3779B97F4A7C15ull >> 40) % kSeqMemos];
    if (host_.gen_table && m.n && m.va == va && m.len == len && m.flushes == flushes_) {
        const uint64_t gen = runs_gen(m.runs.data(), m.n);
        if (gen && gen == m.gen) {
            seq = m.seq;
            return true;
        }
    }
    /* Pages contiguous in physical memory asked as one run: a big texture is one host call, not one a page. */
    std::array<std::pair<uint64_t, uint64_t>, kSeqRuns> runs;
    size_t n = 0;
    bool more = false; /* (runs past kSeqRuns: asked as they come, not kept) */
    seq = 0;
    uint64_t run_pa = 0, run_len = 0;
    const auto add = [&](uint64_t pa, size_t, size_t chunk) {
        if (run_len && pa == run_pa + run_len) {
            run_len += chunk;
            return true;
        }
        if (run_len) {
            if (n < kSeqRuns) {
                runs[n++] = { run_pa, run_len };
            } else {
                more = true;
                seq = std::max(seq, host_.write_seq(host_.opaque, run_pa, run_len));
            }
        }
        run_pa = pa;
        run_len = chunk;
        return true;
    };
    /* Larger ones by their physical runs, kept (as access would walk them: all there to read, or not). */
    if (len > 2 << kSmallPageShift) {
        const RunsMemo &kept = runs_memo(va, len);
        if (!kept.readable) {
            return false;
        }
        for (const auto &[pa, chunk] : kept.runs) {
            add(pa, 0, chunk);
        }
    } else if (!access(va, len, false, add)) {
        return false;
    }
    if (run_len) {
        if (n < kSeqRuns) {
            runs[n++] = { run_pa, run_len };
        } else {
            more = true;
            seq = std::max(seq, host_.write_seq(host_.opaque, run_pa, run_len));
        }
    }
    const uint64_t gen = more || !host_.gen_table ? 0 : runs_gen(runs.data(), n); /* (before asking) */
    for (size_t i = 0; i < n; i++) {
        seq = std::max(seq, host_.write_seq(host_.opaque, runs[i].first, runs[i].second));
    }
    if (gen && n) {
        m = { va, len, flushes_, gen, seq, uint32_t(n), runs };
    } else if (m.va == va && m.len == len) {
        m.n = 0;
    }
    return true;
}

bool GpuMemory::physical_runs(uint64_t va, size_t len, std::vector<std::pair<uint64_t, uint64_t>> &runs, size_t max)
{
    /* Memoized (phys_memo_): the walk once while the mappings stay (constant buffer rings, bound each frame). */
    if (!len) {
        runs.clear();
        return true;
    }
    /* (In one page: its translation, kept itself.) */
    if (const Page *e = page(va); e && (va & ((1ull << e->shift()) - 1)) + len <= 1ull << e->shift()) {
        runs.clear();
        if (!e->readable() || !max) {
            return false;
        }
        runs.push_back({ e->pa() + (va & ((1ull << e->shift()) - 1)), len });
        return true;
    }
    const RunsMemo &memo = runs_memo_in(phys_memo_, va, len);
    if (!memo.readable || memo.runs.size() > max) {
        runs.clear();
        return false;
    }
    runs.assign(memo.runs.begin(), memo.runs.end());
    return true;
}

uint64_t GpuMemory::write_seq_runs(const std::vector<std::pair<uint64_t, uint64_t>> &runs) const
{
    uint64_t seq = 0;
    for (const auto &[pa, n] : runs) {
        seq = std::max(seq, host_.write_seq(host_.opaque, pa, n));
    }
    return seq;
}

void *GpuMemory::host_ptr(uint64_t va, size_t len, bool is_write)
{
    if (!host_.phys_ram_ptr || len == 0) {
        return nullptr;
    }
    /* An access like read and write: pending writes there land first. */
    if (observer_ && observed(va, len)) {
        observer_->on_access(*this, va, len, is_write);
    }
    return host_run(va, len, is_write);
}

void *GpuMemory::host_run(uint64_t va, size_t len, bool is_write)
{
    if (!host_.phys_ram_ptr || len == 0) {
        return nullptr;
    }
    uint8_t *base = nullptr;
    const bool ok = access(va, len, is_write, [&](uint64_t pa, size_t off, size_t chunk) {
        /* Not read in place where the work reads memory as it was (kept). */
        auto *p = is_write || !kept(pa, chunk)
                      ? static_cast<uint8_t *>(host_.phys_ram_ptr(host_.opaque, pa, chunk, is_write))
                      : nullptr;
        if (!p) {
            return false;
        }
        if (off == 0) {
            base = p;
        } else if (p != base + off) {
            return false;
        }
        return true;
    });
    return ok ? base : nullptr;
}

bool GpuMemory::host_runs(uint64_t va, size_t len, bool is_write, std::vector<HostRun> &runs, size_t max)
{
    runs.clear();
    if (!host_.phys_ram_ptr || len == 0) {
        return false;
    }
    /*
     * Larger ones by their physical runs, kept: a run in one span of host memory asked once. One across spans
     * goes as below, a page at a time.
     */
    if (len > 2 << kSmallPageShift) {
        const RunsMemo &m = runs_memo(va, len);
        if (!(is_write ? m.writable : m.readable)) {
            return false;
        }
        bool whole = true;
        size_t off = 0;
        for (const auto &[pa, chunk] : m.runs) {
            if (!is_write && kept(pa, chunk)) {
                runs.clear();
                return false;
            }
            auto *p = static_cast<uint8_t *>(host_.phys_ram_ptr(host_.opaque, pa, chunk, is_write));
            if (!p) {
                whole = false;
                break;
            }
            if (!runs.empty() && runs.back().at + runs.back().size == p) {
                runs.back().size += chunk;
            } else {
                runs.push_back({ off, p, chunk });
                if (runs.size() > max) {
                    runs.clear();
                    return false;
                }
            }
            off += chunk;
        }
        if (whole) {
            return true;
        }
        runs.clear();
    }
    const bool ok = access(va, len, is_write, [&](uint64_t pa, size_t off, size_t chunk) {
        /* (As host_run.) */
        auto *p = is_write || !kept(pa, chunk)
                      ? static_cast<uint8_t *>(host_.phys_ram_ptr(host_.opaque, pa, chunk, is_write))
                      : nullptr;
        if (!p) {
            return false;
        }
        if (!runs.empty() && runs.back().at + runs.back().size == p) {
            runs.back().size += chunk;
            return true;
        }
        runs.push_back({ off, p, chunk });
        return runs.size() <= max;
    });
    if (!ok) {
        runs.clear();
    }
    return ok;
}

} // namespace tegra_gpu
