/*
 * Tegra X1 GM20B GPU core: render targets kept on the renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "targets.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>

#include "core.h"
#include "settings.h"

namespace tegra_gpu {

namespace {

/*
 * A race draws ~170 cube faces at new addresses each frame: with 128, their eviction took the frame's large
 * targets too (written back and loaded again each frame).
 */
constexpr size_t kMaxTargets = 2048;
constexpr size_t kMaxWidths = 4 * kMaxTargets; /* (widths_) */
constexpr unsigned kChunkBits = MemoryObserver::kObserveShift; /* (the observed chunks of physical memory are ours) */
constexpr uint64_t kMaxTargetBytes = 512ull << 20;
/*
 * Of those limits, what held targets (RenderTargetCache::Held) may have: they count as targets too, so that both together
 * take no more of the host's memory than targets alone might. Needed is what a frame displaces before it draws over it
 * again, 4 to 26 MB in the frames measured, of 17 to 27 targets; a quarter, 128 MB, is some fifteen 1080p targets of 32
 * bits. No more than 128 of them, as each target displaced and each access there may look through them all: some 20 us a
 * frame then. Past it, those nothing is drawn over any more (a scene's before this one) go to memory, the oldest first.
 */
constexpr size_t kMaxHeld = kMaxTargets / 16;
constexpr uint64_t kMaxHeldBytes = kMaxTargetBytes / 4;

/*
 * Whether @s has every texel of @part where memory has it: the same texels at the same addresses, maybe with
 * more around them. Block linear rows are laid out by their width in GOBs, so a narrower surface of as many is the
 * same; and a slice of a 3D surface starts where the surface's height has it.
 */
bool holds(const Surface &s, const Surface &part)
{
    return s.address == part.address && s.width >= part.width && s.height >= part.height &&
           s.bytes_per_pixel == part.bytes_per_pixel && s.pitch_linear == part.pitch_linear &&
           s.ms_x == part.ms_x && s.ms_y == part.ms_y &&
           (s.pitch_linear ? s.pitch == part.pitch
                           : s.block_height_log2 == part.block_height_log2 && s.gobs_x() == part.gobs_x() &&
            s.block_depth_log2 == part.block_depth_log2 && s.offset_bytes(0, 0) == part.offset_bytes(0, 0));
}

/* Whether @s, moved to @e's address, is @e but wider, its rows as many GOBs (so that a wider @e would hold it). */
bool only_wider(const Surface &s, const Surface &e)
{
    Surface wide = e, there = s;
    wide.width = s.width;
    there.address = e.address;
    return !s.pitch_linear && s.width > e.width &&
           s.gobs_x() == e.gobs_x() && holds(wide, there);
}

/* A place, and @s's GOBs across and bytes a texel: what the widths of targets made too narrow are kept by. */
uint64_t width_key(uint64_t pa, const Surface &s)
{
    /* (13 bits of GOBs: rows of 16384 texels of 16 bytes.) */
    return pa << 16 | uint64_t(__builtin_ctz(s.bytes_per_pixel | 32)) << 13 | s.gobs_x();
}

/* @s as at @address: another address mapping the same memory. */
Surface moved(const Surface &s, uint64_t address)
{
    Surface m = s;
    m.address = address;
    return m;
}

/*
 * Of a 2D surface @s, the byte offsets from its address of its GOBs (pitch linear: rows) that are all its
 * texels (@full), or that have any of them, in address order, adjacent ones merged.
 */
void texel_ranges(const Surface &s, bool full, std::vector<std::pair<uint64_t, uint64_t>> &out)
{
    out.clear();
    const auto put = [&](uint64_t begin, uint64_t end) {
        if (begin >= end) {
            return;
        }
        if (!out.empty() && out.back().second == begin) {
            out.back().second = end;
        } else {
            out.push_back({ begin, end });
        }
    };
    const uint64_t row_bytes = uint64_t(s.width) * s.bytes_per_pixel;
    if (s.pitch_linear) {
        for (uint32_t y = 0; y < s.height; y++) {
            put(uint64_t(y) * s.pitch, uint64_t(y) * s.pitch + row_bytes);
        }
        return;
    }
    /* Rows of blocks, each a GOB (64 bytes) across and 2^block_height GOBs (of 8 rows) down, one after another. */
    const uint64_t cols = full ? row_bytes / 64 : (row_bytes + 63) / 64;
    const uint32_t gobs = 1u << s.block_height_log2, rows = 8u << s.block_height_log2;
    const uint64_t block = uint64_t(512) << s.block_height_log2, block_row = uint64_t(s.gobs_x()) * block;
    for (uint32_t r = 0; uint64_t(r) * rows < s.height; r++) {
        const uint32_t left = s.height - r * rows;
        const uint32_t n = std::min(gobs, full ? left / 8 : (left + 7) / 8); /* GOBs down with (all) texels */
        const uint64_t base = uint64_t(r) * block_row;
        if (n == gobs) {
            put(base, base + cols * block);
            continue;
        }
        for (uint64_t c = 0; c < cols; c++) {
            put(base + c * block, base + c * block + uint64_t(n) * 512);
        }
    }
}

/* Ranges sorted, those that meet merged. */
void merge_ranges(std::vector<std::pair<uint64_t, uint64_t>> &r)
{
    std::sort(r.begin(), r.end());
    size_t n = 0;
    for (const auto &x : r) {
        if (n && r[n - 1].second >= x.first) {
            r[n - 1].second = std::max(r[n - 1].second, x.second);
        } else {
            r[n++] = x;
        }
    }
    r.resize(n);
}

/*
 * The byte offsets of a 2D surface @s's pixels from its address, to the byte, sorted and merged: its whole GOBs
 * (texel_ranges), and of those cut by its right and lower edges the runs of 16 bytes in it.
 */
void pixel_ranges(const Surface &s, std::vector<std::pair<uint64_t, uint64_t>> &out)
{
    texel_ranges(s, true, out);
    if (!s.pitch_linear) {
        const uint32_t row_bytes = s.width * s.bytes_per_pixel;
        const auto cut = [&](uint32_t xb0, uint32_t y0) {
            for (uint32_t y = y0; y < s.height; y++) {
                for (uint32_t xb = xb0; xb < row_bytes; xb += 16) {
                    const uint64_t at = s.offset_bytes(xb, y);
                    out.push_back({ at, at + std::min(16u, row_bytes - xb) });
                }
            }
        };
        if (row_bytes % 64) {
            cut(row_bytes / 64 * 64, 0);
        }
        if (s.height % 8) {
            cut(0, s.height / 8 * 8);
        }
    }
    merge_ranges(out);
}

/* What of @from is not in @less, both sorted and apart. */
void subtract_ranges(std::vector<std::pair<uint64_t, uint64_t>> &from,
                     const std::vector<std::pair<uint64_t, uint64_t>> &less)
{
    std::vector<std::pair<uint64_t, uint64_t>> rest;
    auto it = less.begin();
    for (auto [at, end] : from) {
        while (it != less.end() && it->second <= at) {
            ++it;
        }
        for (auto k = it; at < end && k != less.end() && k->first < end; ++k) {
            if (at < k->first) {
                rest.push_back({ at, k->first });
            }
            at = std::max(at, k->second);
        }
        if (at < end) {
            rest.push_back({ at, end });
        }
    }
    from.swap(rest);
}

/* Offset ranges of a span laid on physical @runs (the span all mapped), as physical ranges [begin, end). */
void physical_ranges(const std::vector<std::pair<uint64_t, uint64_t>> &offsets,
                     const std::vector<std::pair<uint64_t, uint64_t>> &runs,
                     std::vector<std::pair<uint64_t, uint64_t>> &out)
{
    out.clear();
    for (const auto &[o0, o1] : offsets) {
        uint64_t at = 0;
        for (const auto &[pa, len] : runs) {
            const uint64_t x0 = std::max(o0, at), x1 = std::min(o1, at + len);
            if (x0 < x1) {
                out.push_back({ pa + (x0 - at), pa + (x1 - at) });
            }
            at += len;
        }
    }
}

/* Of a span laid on physical @runs {pa, len}, those of its @len bytes from @offset. */
void physical_runs(const std::vector<std::pair<uint64_t, uint64_t>> &runs, uint64_t offset, uint64_t len,
                   std::vector<std::pair<uint64_t, uint64_t>> &out)
{
    uint64_t at = 0;
    for (const auto &[pa, n] : runs) {
        const uint64_t from = std::max(offset, at), to = std::min(offset + len, at + n);
        if (from < to) {
            out.push_back({ pa + (from - at), to - from });
        }
        at += n;
    }
}

/* What of ranges [begin, end) @from is in runs {pa, len} @runs, sorted if both are. */
void keep_ranges(const std::vector<std::pair<uint64_t, uint64_t>> &from,
                 const std::vector<std::pair<uint64_t, uint64_t>> &runs, std::vector<std::pair<uint64_t, uint64_t>> &out)
{
    for (const auto &[pa, len] : runs) {
        for (const auto &[begin, end] : from) {
            if (begin < pa + len && pa < end) {
                out.push_back({ std::max(begin, pa), std::min(end, pa + len) });
            }
        }
    }
    std::sort(out.begin(), out.end());
}

uint64_t mapped_bytes(const std::vector<std::pair<uint64_t, uint64_t>> &runs)
{
    uint64_t n = 0;
    for (const auto &r : runs) {
        n += r.second;
    }
    return n;
}

/*
 * Whether 2D surface @s, all of its texels written (physical @s_phys, of its span from its address), replaces
 * every GOB @old (@old_phys) has texels in: then what @old has never reaches memory. Through any address mapping
 * them, in any layout or format.
 */
bool replaces(const Surface &s, const std::vector<std::pair<uint64_t, uint64_t>> &s_phys, const Surface &old,
              const std::vector<std::pair<uint64_t, uint64_t>> &old_phys)
{
    if (s.block_depth_log2 || old.block_depth_log2) {
        return false;
    }
    uint64_t begin, end, old_begin, old_end;
    s.row_span(s.width * s.bytes_per_pixel, 0, s.height, begin, end);
    old.row_span(old.width * old.bytes_per_pixel, 0, old.height, old_begin, old_end);
    if (begin || old_begin || mapped_bytes(s_phys) != end || mapped_bytes(old_phys) != old_end) {
        return false;
    }
    std::vector<std::pair<uint64_t, uint64_t>> offsets, covered, touched;
    texel_ranges(s, true, offsets);
    physical_ranges(offsets, s_phys, covered);
    texel_ranges(old, false, offsets);
    physical_ranges(offsets, old_phys, touched);
    merge_ranges(covered);
    for (const auto &[t0, t1] : touched) {
        auto it = std::upper_bound(covered.begin(), covered.end(), std::make_pair(t0, ~0ull));
        if (it == covered.begin() || (--it)->second < t1) {
            return false;
        }
    }
    return true;
}

/* SWVM_TARGET_LOG=1: what becomes of targets and their memory on stderr, for debugging. */
bool target_log()
{
    return setting_on(SET_TARGET_LOG);
}

/* Physical @runs for it: address+length, with commas between. */
std::string runs_text(const std::vector<std::pair<uint64_t, uint64_t>> &runs)
{
    std::string out;
    char one[48];
    for (const auto &[pa, len] : runs) {
        std::snprintf(one, sizeof(one), "%s%llx+%llx", out.empty() ? "" : ",", (unsigned long long)pa,
                      (unsigned long long)len);
        out += one;
    }
    return out;
}

/* Whether physical @part is all in @whole. */
bool within(const std::vector<std::pair<uint64_t, uint64_t>> &part,
            const std::vector<std::pair<uint64_t, uint64_t>> &whole)
{
    for (const auto &[pa, len] : part) {
        bool in = false;
        for (const auto &[wa, wl] : whole) {
            in = in || (wa <= pa && pa + len <= wa + wl);
        }
        if (!in) {
            return false;
        }
    }
    return true;
}

} // namespace

bool RenderTargetCache::overlap(const Runs &a, const Runs &b)
{
    for (const auto &[pa, len] : a) {
        for (const auto &[qa, ql] : b) {
            if (pa < qa + ql && qa < pa + len) {
                return true;
            }
        }
    }
    return false;
}

RenderTargetCache::Runs RenderTargetCache::runs_of(const GpuMemory &memory, uint64_t va, uint64_t len)
{
    /* (The translations are cached: no change to the memory. So are a range's runs, as long as they stay.) */
    return const_cast<GpuMemory &>(memory).mapped_runs_kept(va, len);
}

uint64_t RenderTargetCache::physical(GpuMemory &memory, uint64_t address)
{
    uint64_t left;
    const auto pa = memory.translate(address, false, left);
    return pa ? *pa : ~0ull;
}

void RenderTargetCache::log_sampled(std::span<const TextureData> textures)
{
    const auto one = [](uint64_t id) {
        if (id) {
            std::fprintf(stderr, ", samples %llu", (unsigned long long)id);
        }
    };
    for (const TextureData &t : textures) {
        one(t.target);
        one(t.depth_target);
        std::for_each(t.depth_layers.begin(), t.depth_layers.end(), one);
        std::for_each(t.parts.begin(), t.parts.end(), one);
    }
}

void RenderTargetCache::log_acquired(const Entry &e, bool overwrite) const
{
    const Surface &s = e.surface;
    std::fprintf(stderr, "target acquire %llu: fmt 0x%x %ux%u at 0x%llx, %llu bytes in %s: %s\n",
                 (unsigned long long)e.id, e.format, s.width, s.height, (unsigned long long)s.address,
                 (unsigned long long)(e.end - e.begin), runs_text(e.phys).c_str(),
                 overwrite ? "overwritten" : loaded_from_);
}

void RenderTargetCache::log_pending(const char *what, const Pending &p) const
{
    std::fprintf(stderr, "target %s %llu:", what, (unsigned long long)p.order);
    for (size_t i = 0; i < p.ranges.size(); i++) {
        std::fprintf(stderr, " %s %llu bytes in %s;", p.report ? "report" : p.buffers ? "buffer" : "target",
                     (unsigned long long)(p.ranges[i].second - p.ranges[i].first), runs_text(p.phys[i]).c_str());
    }
    if (asked_by_) {
        std::fprintf(stderr, " for %s", asked_by_);
        if (asked_len_) {
            std::fprintf(stderr, " 0x%llx+%llx", (unsigned long long)asked_at_, (unsigned long long)asked_len_);
        }
    }
    std::fputc('\n', stderr);
}

uint64_t RenderTargetCache::acquire(GpuMemory &memory, const Surface &surface, uint32_t format,
                                    bool overwrite, bool partly)
{
    if (!core_.supports_target(format)) {
        failure_ = "format unsupported";
        return 0;
    }
    uint64_t begin, end;
    surface.row_span(surface.width * surface.bytes_per_pixel, 0, surface.height, begin, end);
    /* (Its samples side by side: they are a texture too, TargetCache::upload_samples.) */
    if (end - begin > kMaxSurfaceSize || std::max(surface.width, surface.height) > kMaxTextureSize) {
        failure_ = "too large";
        return 0;
    }
    begin += surface.address;
    end += surface.address;

    /* On to another target: those drawn that the CPU will read are read now. */
    if (!early_.empty()) {
        read_early();
    }
    /*
     * Drawn where it was, as it was: the only one there (none overlap), none to drop. Where it was is its
     * physical memory, at this address or another mapping it.
     */
    Entry *e = entry_at(memory, surface.address, &surface);
    if (e && e->format != format) {
        e = nullptr;
    }
    const bool found = e != nullptr;
    const Runs phys = found ? Runs() : runs_of(memory, begin, end - begin);
    if (partly && !(e && e->dirty)) {
        for (const auto &[pa, len] : found ? e->phys : phys) {
            for (const uint64_t at : written_) {
                if (at >= pa && at < pa + len) {
                    failure_ = "written by the CPU since the submit";
                    return 0;
                }
            }
        }
    }
    /* None other there (the chunk index tells): no need to look through them all. */
    const bool near = !found && may_overlap(phys);
    const Bounds bounds = bounds_of(phys);
    for (size_t i = 0; near && (i = next_near(entry_bounds_, i, entries_.size(), bounds)) < entries_.size();) {
        Entry &o = entries_[i];
        const bool here = o.memory == &memory; /* (the same addresses for the same memory) */
        if (o.format == format && o.surface == moved(surface, o.surface.address) && o.phys == phys) {
            e = &o; /* (also from another address mapping it: the same target, read and written where it was) */
        } else if (overlap(o.phys, phys) && !(here && o.surface.slices_apart(surface))) {
            if (o.first_pa == physical(memory, surface.address) && note_width(o, surface) && o.last_use > draw_use_) {
                outgrow(o, surface);
            }
            /*
             * The same memory seen differently: memory has to tell. Unless the caller replaces every
             * texel the old target has: then they are gone either way. Another slice of the same 3D blocks
             * (drawn with it, a target each) is not over it. One at another address mapping it is as much over
             * it: it goes to memory now, in the order the GPU drew them; or as if now, once something looks (Held).
             */
            if (overwrite && ((here && holds(surface, o.surface)) || replaces(surface, phys, o.surface, o.phys))) {
                o.dirty = false;
            }
            displaced_ |= o.last_use > draw_use_;
            const bool held = may_hold(o);
            if (target_log()) {
                std::fprintf(stderr, "target displaced %llu: %s, by fmt 0x%x %ux%u at 0x%llx\n",
                             (unsigned long long)o.id,
                             !o.dirty ? "not newer than memory" : held ? "held" : "written back", format,
                             surface.width, surface.height, (unsigned long long)surface.address);
            }
            if (held) {
                hold(i);
            } else {
                drop(i);
            }
            e = nullptr;
            i = 0;
            continue;
        }
        i++;
    }
    if (!e) {
        entries_.push_back({ next_id_++, &memory, surface, format, begin, end, phys });
        e = &entries_.back();
        index(*e, 1);
        place(entries_.size() - 1);
        expect_read(*e);
    }
    e->last_use = ++use_;
    const uint64_t id = e->id;
    /* Pending writes whose reads are done, so that they do not pile up. */
    complete_done();
    /*
     * First the guard: the CPU writes no more there. What it wrote since the submit shows in the pages kept for the
     * work; a page the host did not watch has none, but then the load, only now, reads its write with the rest.
     */
    partly = partly && !e->dirty;
    if (partly && !e->guarded && core_.host().guard) {
        guard(*e);
    }
    const bool lost = partly && written_since_submit(e->phys);
    if (lost) {
        failure_ = "written by the CPU since the submit";
    }
    if (!e->dirty) {
        if (lost || !sync(*e, overwrite, partly)) {
            drop(e - entries_.data());
            return 0;
        }
        if (target_log()) {
            log_acquired(*e, overwrite);
        }
    }
    evict();
    return id;
}

uint32_t RenderTargetCache::drawn_width(GpuMemory &memory, const Surface &surface, uint32_t drawn)
{
    const uint32_t bpp = surface.bytes_per_pixel;
    if (drawn >= surface.width) {
        return surface.width; /* (most) */
    }
    /* (Multisampled: the clip counts pixels, the width samples. A 3D surface's slices share GOBs' blocks.) */
    if (surface.pitch_linear || surface.block_depth_log2 || surface.ms_x || surface.ms_y || !bpp || !surface.width || 64 % bpp ||
        surface.width * bpp % 64) {
        return surface.width; /* (not padded: its own) */
    }
    const uint32_t shortest = surface.width - 64 / bpp + 1;
    const uint64_t pa = physical(memory, surface.address);
    if (pa == ~0ull) {
        return surface.width;
    }
    if (!cpu_reads_.empty() && surface.covers_all_bytes() && cpu_reads_.count(pa)) {
        return surface.width; /* (the CPU reads it: read early for it only as whole GOBs, expect_read) */
    }
    const auto kept = widths_.find(width_key(pa, surface));
    const uint32_t noted = kept == widths_.end() ? 0 : std::min(kept->second.width, surface.width);
    if (const Entry *e = entry_at(memory, surface.address)) {
        Surface there = moved(surface, e->surface.address);
        there.width = e->surface.width;
        if (there == e->surface && there.width >= std::max(shortest, noted) && there.width <= surface.width &&
            (there.width >= drawn || there.width == surface.width)) {
            return there.width;
        }
    }
    /* (Drawn less far: a part of it, which says nothing of its width.) */
    return drawn < shortest ? surface.width : std::max(drawn, noted);
}

uint32_t RenderTargetCache::noted_width(GpuMemory &memory, const Surface &surface) const
{
    if (widths_.empty() || surface.pitch_linear || surface.block_depth_log2 || surface.ms_x || surface.ms_y) {
        return surface.width;
    }
    const auto it = widths_.find(width_key(physical(memory, surface.address), surface));
    return it == widths_.end() ? surface.width : std::max(surface.width, it->second.width);
}

bool RenderTargetCache::widen_outgrown()
{
    if (outgrown_.empty()) {
        return false;
    }
    for (const uint64_t id : outgrown_) {
        if (const auto it = by_id_.find(id); it != by_id_.end()) {
            drop(it->second);
        }
    }
    outgrown_.clear();
    return true;
}

bool RenderTargetCache::note_width(const Entry &e, const Surface &surface)
{
    if (!only_wider(surface, e.surface)) {
        return false;
    }
    if (widths_.size() >= kMaxWidths) { /* (what was forgotten is found again) */
        widths_.clear();
    }
    uint32_t &noted = widths_[width_key(e.first_pa, surface)].width;
    if (noted < surface.width) {
        noted = surface.width;
        changed(e); /* (a draw it is bound to binds it again, as wide) */
    }
    return true;
}

void RenderTargetCache::outgrow(const Entry &e, const Surface &surface)
{
    uint32_t &outgrown = widths_[width_key(e.first_pa, surface)].outgrown;
    if (outgrown < surface.width) {
        outgrown = surface.width;
        outgrown_.push_back(e.id);
    }
}

uint64_t RenderTargetCache::acquire_drawn(GpuMemory &memory, const Surface &surface, uint32_t format,
                                          bool (*covers)(void *), void *ctx, bool &unloaded)
{
    covers_ = covers;
    covers_ctx_ = ctx;
    unloaded_ = false;
    const uint64_t id = acquire(memory, surface, format);
    covers_ = nullptr;
    unloaded = id && unloaded_;
    unloaded_ = false; /* (the next sync is of another) */
    return id;
}

bool RenderTargetCache::load(uint64_t id)
{
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) {
        return false;
    }
    const size_t at = it->second;
    if (entries_[at].dirty || entries_[at].synced || sync(entries_[at], false)) {
        return true;
    }
    drop(at);
    return false;
}

void RenderTargetCache::changed(const Runs *phys)
{
    Change &c = change_log_[changes_ % kChangeLog];
    c.all = !phys || phys->size() > kChangeRuns;
    c.n = 0;
    for (size_t i = 0; !c.all && i < phys->size(); i++) {
        c.runs[c.n++] = (*phys)[i];
    }
    changes_++;
    if (!phys) {
        change_all_ = changes_;
        watched_changes_++;
        return;
    }
    bool watched = false;
    for (const auto &[pa, len] : *phys) {
        for (uint64_t r = pa >> kChangeRegionShift; len && r <= (pa + len - 1) >> kChangeRegionShift; r++) {
            (r < kChangeRegions ? change_regions_[r] : far_change_regions_[r]) = changes_;
            watched = watched || (r < kChangeRegions ? watched_regions_[r] != 0 : far_watched_.count(r) != 0);
        }
    }
    watched_changes_ += watched;
}

void RenderTargetCache::watch(std::span<const std::pair<uint64_t, uint64_t>> phys)
{
    for (const auto &[pa, len] : phys) {
        for (uint64_t r = pa >> kChangeRegionShift; len && r <= (pa + len - 1) >> kChangeRegionShift; r++) {
            if (r < kChangeRegions) {
                watched_regions_[r] = 1;
            } else {
                far_watched_.insert(r);
            }
        }
    }
}

bool RenderTargetCache::changed_over(const GpuMemory &memory, uint64_t begin, uint64_t end, uint64_t since) const
{
    if (since == changes_) {
        return false;
    }
    if (since > changes_ || changes_ - since > kChangeLog) {
        return true;
    }
    /* By the physical memory there: a change through another address mapping it is one there. */
    return changed_over(runs_of(memory, begin, end - begin), since);
}

bool RenderTargetCache::changed_over(std::span<const std::pair<uint64_t, uint64_t>> phys, uint64_t since) const
{
    if (since == changes_) {
        return false;
    }
    if (change_all_ <= since && since <= changes_) {
        bool any = false;
        for (const auto &[pa, len] : phys) {
            for (uint64_t r = pa >> kChangeRegionShift; !any && len && r <= (pa + len - 1) >> kChangeRegionShift; r++) {
                if (r < kChangeRegions) {
                    any = change_regions_[r] > since;
                } else if (auto it = far_change_regions_.find(r); it != far_change_regions_.end()) {
                    any = it->second > since;
                }
            }
        }
        if (!any) {
            return false;
        }
    }
    if (since > changes_ || changes_ - since > kChangeLog) {
        return true;
    }
    for (uint64_t n = since; n < changes_; n++) {
        const Change &c = change_log_[n % kChangeLog];
        if (c.all) {
            return true;
        }
        for (uint32_t i = 0; i < c.n; i++) {
            const auto [pa, len] = c.runs[i];
            for (const auto &[qa, ql] : phys) {
                if (pa < qa + ql && qa < pa + len) {
                    return true;
                }
            }
        }
    }
    return false;
}

namespace {

/* The bytes of @s in [@begin, @end), its span there: a slice of blocks deeper than a GOB, its GOB runs. */
void own_runs(const Surface &s, uint64_t begin, uint64_t end, std::vector<std::pair<uint64_t, uint64_t>> &own)
{
    own.clear();
    if (s.pitch_linear || !s.block_depth_log2) {
        own.push_back({ begin, end });
        return;
    }
    const uint64_t run = uint64_t(512) << s.block_height_log2; /* (a GOB's bytes, down the block) */
    const uint64_t block = run << s.block_depth_log2;
    for (uint64_t off = (s.z & ((1u << s.block_depth_log2) - 1)) * run; begin + off < end; off += block) {
        own.push_back({ begin + off, std::min(begin + off + run, end) });
    }
}

} // namespace

bool RenderTargetCache::sync(Entry &e, bool overwrite, bool anew)
{
    changed(e);
    const Asking asking(*this, "a load of target", e.id);
    loaded_from_ = "not loaded, as memory";
    e.synced = e.synced && !anew;
    e.whole = false;
    const Surface &s = e.surface;
    e.from_read = 0;
    e.from_memory = false;
    if (covers_ && !overwrite) {
        size_t over;
        uint64_t now;
        const bool due = !e.synced || (in_chunks(pending_chunks_, e.phys) && pending_over(e, over)) ||
                         !e.memory->write_seq_unobserved(e.begin, e.end - e.begin, now) || now > e.seq;
        overwrite = unloaded_ = due && covers_(covers_ctx_);
    }
    if (!overwrite) {
        release_over(e.phys);
    }
    /*
     * Its memory is all in one target dropped but not yet written there (a smaller target drawn where a
     * larger one was), the last of those pending there to land: from that, on the renderer, so as not to wait
     * for it. (What lands before it there, it writes over.) Else memory with the pending writes' bytes put over
     * it, also those written through another address mapping the same memory.
     */
    if (!overwrite && in_chunks(pending_chunks_, e.phys) && pending_same_place(*e.memory, e.begin, e.end, e.phys)) {
        const Pending *from = nullptr;
        size_t index = 0, overlaps = 0;
        /* (Another slice's window has ours as it was before. One read straight into memory is memory itself.) */
        for (const auto &p : pending_) {
            for (size_t i = 0; i < p->windows.size(); i++) {
                if (p->memories[i] == e.memory && p->ranges[i].first < e.end && e.begin < p->ranges[i].second &&
                    (p->buffers || p->seqs[i] == kSeqInPlace || !p->surfaces[i].slices_apart(s))) {
                    overlaps++;
                    from = p.get();
                    index = i;
                }
            }
        }
        /*
         * Between the pixels of what is there (if any of it is ours) it is as memory: so far, and only as long as the
         * CPU does not write there.
         */
        const bool own = !overlaps || from->buffers || from->surfaces[index].covers_all_bytes() ||
                         holds(from->surfaces[index], s);
        uint64_t seq = 0; /* (before the check) */
        const bool known = own || ((from->seqs[index] == kSeqInPlace || !from->surfaces[index].block_depth_log2) &&
                                   e.memory->write_seq_unobserved(e.begin, e.end - e.begin, seq));
        size_t oldest;
        if (overlaps && known && from->ok[index] && !from->has_before(index) &&
            (own || between_as_memory(*from, index)) &&
            from->ranges[index].first <= e.begin && e.end <= from->ranges[index].second &&
            core_.upload_target_from_read(e.id, e.format, s, from->ticket, index, e.begin - from->ranges[index].first,
                                          e.end - e.begin)) {
            /* As of no write: memory catches up when the target is written. */
            e.synced = true;
            e.seq = 0;
            e.from_count = pending_over(e, oldest, &e.from_newest);
            e.from_read = from_ticket(pending_[oldest]->ticket);
            e.from_memory = !own;
            e.from_seq = seq;
            loaded_from_ = "loaded from a pending write";
            return true;
        }
    }
    size_t oldest;
    if (!overwrite && in_chunks(pending_chunks_, e.phys) && pending_over(e, oldest) && sync_over_reads(e)) {
        loaded_from_ = "loaded from memory and pending writes";
        return true;
    }
    /*
     * All replaced (and so drawn, and its seq then that of its write): pending writes there may land
     * later, not to wait for their reads.
     */
    uint64_t seq;
    const bool busy = busy_, raw = raw_;
    if (overwrite) {
        busy_ = raw_ = true;
    }
    const bool known = e.memory->write_seq(e.begin, e.end - e.begin, seq);
    busy_ = busy;
    raw_ = raw;
    if (!known) {
        failure_ = "memory unmapped";
        return false;
    }
    if (overwrite) {
        core_.upload_target(e.id, e.format, s, nullptr);
        loaded_from_ = "unloaded, its draw covers it";
    } else if (!e.synced || seq > e.seq) {
        /*
         * Of a slice of blocks deeper than a GOB only its own GOBs, not the other slices' between them (all of a
         * volume's slices loaded would read it as many times as its blocks are deep): one after another they are a
         * surface of blocks a GOB deep. Its target made first, as what it is.
         */
        Surface from = s;
        if (s.block_depth_log2 && !s.pitch_linear) {
            from = s.slice();
            from.address = 0;
            from.block_depth_log2 = 0;
            core_.upload_target(e.id, e.format, s, nullptr);
        }
        SurfaceWindow window = window_for(from);
        busy_ = true;
        bool loaded;
        if (from == s) {
            loaded = window.load(*e.memory, s, s.width * s.bytes_per_pixel, 0, s.height);
        } else {
            std::vector<std::pair<uint64_t, uint64_t>> own;
            own_runs(s, e.begin, e.end, own);
            loaded = window.place(from, s.width * s.bytes_per_pixel, 0, s.height);
            uint8_t *to = window.raw().data();
            for (size_t i = 0; i < own.size() && loaded; i++) {
                const uint64_t n = own[i].second - own[i].first;
                loaded = e.memory->read(own[i].first, to, n);
                to += n;
            }
        }
        busy_ = false;
        if (loaded) {
            core_.upload_target(e.id, e.format, from, &window.raw());
            loaded_from_ = "loaded from memory";
        }
        recycle(window);
        if (!loaded) {
            failure_ = "memory unreadable";
            return false;
        }
    }
    e.synced = !unloaded_; /* (else once drawn: mark_dirty) */
    e.whole = overwrite;
    e.seq = seq;
    return true;
}

/*
 * Whether window @i of @p has nothing but what memory will have once it lands: what it has between its surface's pixels
 * is not in it (read straight into memory), or memory has not changed there since it was read.
 */
bool RenderTargetCache::between_as_memory(const Pending &p, size_t i) const
{
    if (p.buffers || p.surfaces[i].covers_all_bytes() || p.seqs[i] == kSeqInPlace) {
        return true;
    }
    const auto [begin, end] = p.ranges[i];
    uint64_t seq;
    return p.memories[i]->write_seq_unobserved(begin, end - begin, seq) && seq == p.seqs[i];
}

/*
 * The bytes of the pending writes in [@begin, @end) of @memory, as pieces of their reads (where several have a
 * byte, the last: it has those before it), @to from @begin. A 3D surface's slice has only its own GOBs (as it lands:
 * SurfaceWindow::store); its read has the other slices' as they were. So with what is between any target's pixels, if
 * memory has changed there since. False if some are not reads (reports), failed, are not whole words, or are too many.
 */
bool RenderTargetCache::pieces_in(const GpuMemory *memory, uint64_t begin_at, uint64_t end_at,
                                  std::vector<Renderer::ReadPiece> &pieces, const Surface *only) const
{
    pieces.clear();
    const Runs at = runs_of(*memory, begin_at, end_at - begin_at);
    std::vector<std::pair<uint64_t, uint64_t>> taken; /* sorted, apart: what later writes have */
    std::vector<std::pair<uint64_t, uint64_t>> own, wanted;
    std::vector<Segment> segments, both;
    if (only) {
        own_runs(*only, begin_at, end_at, wanted);
    }
    for (size_t k = pending_.size(); k-- > 0;) {
        const Pending &p = *pending_[k];
        for (size_t i = p.ranges.size(); i-- > 0;) { /* (its windows are written in order: the last one's bytes stand) */
            const auto [begin, end] = p.ranges[i];
            const bool here = p.memories[i] == memory && begin < end_at && begin_at < end;
            if (!here && !overlap(p.phys[i], at)) {
                continue;
            }
            if (p.report || !p.ok[i] || p.has_before(i)) {
                return false;
            }
            if (i < p.surfaces.size()) {
                own_runs(p.surfaces[i], begin, end, own);
            } else if (i < p.in_place.size() && !p.in_place[i]) {
                own_runs(p.windows[i].surface(), begin, end, own);
            } else {
                own.assign(1, { begin, end });
            }
            /* (Between its pixels: nothing @only has, if it is all pixels of it.) */
            if (!(here && only && !p.buffers && holds(p.surfaces[i], *only)) && !between_as_memory(p, i)) {
                constexpr size_t kMostRuns = 1024;
                if (!p.surfaces[i].pixel_runs(kMostRuns, own)) {
                    return false;
                }
                for (auto &[o0, o1] : own) {
                    o0 += p.surfaces[i].address;
                    o1 += p.surfaces[i].address;
                }
            }
            /*
             * Its bytes where they are among ours: at the same addresses, or through the physical memory
             * both are in when it was written through another address mapping it (memory pools mapped twice).
             */
            segments.clear();
            if (here) {
                for (const auto &[o0, o1] : own) {
                    segments.push_back({ o0, o1, o0 - begin });
                }
            } else if (!aliased_segments(p.phys[i], begin, end, own, at, begin_at, end_at, segments)) {
                return false;
            }
            std::sort(segments.begin(), segments.end(),
                      [](const Segment &a, const Segment &b) { return a.begin < b.begin; });
            if (only) {
                /* Of those, what @only has. */
                both.clear();
                size_t w = 0;
                for (const auto &g : segments) {
                    while (w < wanted.size() && wanted[w].second <= g.begin) {
                        w++;
                    }
                    for (size_t k = w; k < wanted.size() && wanted[k].first < g.end; k++) {
                        const uint64_t a = std::max(g.begin, wanted[k].first), b = std::min(g.end, wanted[k].second);
                        both.push_back({ a, b, g.from + (a - g.begin) });
                    }
                }
                segments.swap(both);
            }
            /* Their parts there, less what is taken. */
            const size_t before = taken.size();
            size_t t = 0;
            uint64_t last = begin_at; /* (rows further than the pitch have some bytes twice) */
            const auto put = [&](const Segment &g, uint64_t a, uint64_t b) {
                const uint64_t from = g.from + (a - g.begin);
                if (from % 4 || (a - begin_at) % 4 || (b - a) % 4) {
                    return false;
                }
                pieces.push_back({ p.ticket, i, from, a - begin_at, b - a, a });
                taken.push_back({ a, b });
                return true;
            };
            for (const auto &g : segments) {
                uint64_t lo = std::max(g.begin, last);
                const uint64_t hi = std::min(g.end, end_at);
                last = std::max(last, hi);
                while (t < before && taken[t].second <= lo) {
                    t++;
                }
                for (size_t k = t; k < before && taken[k].first < hi; k++) {
                    const auto [t0, t1] = taken[k]; /* (not a reference: put adds to it) */
                    if (t0 > lo && !put(g, lo, t0)) {
                        return false;
                    }
                    lo = std::max(lo, t1);
                }
                if (lo < hi && !put(g, lo, hi)) {
                    return false;
                }
            }
            std::inplace_merge(taken.begin(), taken.begin() + before, taken.end());
        }
    }
    return core_.reads_over_reads();
}

/*
 * Of a pending window's own byte ranges (@own, addresses in [@begin, @end), laid on physical @window), those in
 * ours ([@begin_at, @end_at) laid on @at), at our addresses, with their offsets in the window. False if either has
 * unmapped holes (then the offsets do not follow).
 */
bool RenderTargetCache::aliased_segments(const Runs &window, uint64_t begin, uint64_t end,
                                         const std::vector<std::pair<uint64_t, uint64_t>> &own, const Runs &at,
                                         uint64_t begin_at, uint64_t end_at, std::vector<Segment> &out)
{
    uint64_t window_bytes = 0, at_bytes = 0;
    for (const auto &r : window) {
        window_bytes += r.second;
    }
    for (const auto &r : at) {
        at_bytes += r.second;
    }
    if (window_bytes != end - begin || at_bytes != end_at - begin_at) {
        return false;
    }
    for (const auto &[o0, o1] : own) {
        uint64_t va = begin;
        for (const auto &[pa, len] : window) {
            const uint64_t x0 = std::max(va, o0), x1 = std::min(va + len, o1);
            if (x0 < x1) {
                const uint64_t p0 = pa + (x0 - va), p1 = p0 + (x1 - x0);
                uint64_t ta = begin_at;
                for (const auto &[tpa, tlen] : at) {
                    const uint64_t y0 = std::max(p0, tpa), y1 = std::min(p1, tpa + tlen);
                    if (y0 < y1) {
                        out.push_back({ ta + (y0 - tpa), ta + (y1 - tpa), (x0 - begin) + (y0 - p0) });
                    }
                    ta += tlen;
                }
            }
            va += len;
        }
    }
    return true;
}

/* Of memory as it is, with the pending writes' bytes put over it on the renderer: not waiting for them. */
/*
 * Of @window (placed over @e's bytes), what memory has where none of @pieces goes: the renderer puts those
 * over the rest (most targets synced so are all in pending writes: a smaller one drawn where others were).
 */
bool RenderTargetCache::load_between(SurfaceWindow &window, const Entry &e,
                                     const std::vector<Renderer::ReadPiece> &pieces)
{
    std::vector<std::pair<uint64_t, uint64_t>> covered;
    covered.reserve(pieces.size());
    for (const Renderer::ReadPiece &piece : pieces) {
        covered.push_back({ piece.to, piece.to + piece.size });
    }
    std::sort(covered.begin(), covered.end());
    std::vector<uint8_t> &raw = window.raw();
    const uint64_t base = window.address() - e.begin; /* (0: the window is over [e.begin, e.end)) */
    uint64_t at = 0;
    const auto read = [&](uint64_t to) {
        return to <= at || e.memory->read(window.address() + at, raw.data() + at, to - at);
    };
    for (const auto &[c0, c1] : covered) {
        if (c0 < base || c1 - base > raw.size()) {
            return false;
        }
        if (!read(c0 - base)) {
            return false;
        }
        at = std::max(at, c1 - base);
    }
    return read(raw.size());
}

bool RenderTargetCache::sync_over_reads(Entry &e)
{
    changed(e);
    std::vector<Renderer::ReadPiece> pieces;
    /*
     * Only those in its own bytes (none, if only other slices' pending writes are there): memory, read as it
     * is (raw_, not waiting for those), has the rest.
     */
    if (!pieces_in(e.memory, e.begin, e.end, pieces, &e.surface)) {
        return false;
    }
    const Surface &s = e.surface;
    busy_ = raw_ = true;
    uint64_t seq;
    const bool known = e.memory->write_seq(e.begin, e.end - e.begin, seq); /* (before: a write meanwhile shows) */
    /* All of it the pieces' (a target drawn over all of one pending): no window of memory to stage. */
    std::vector<std::pair<uint64_t, uint64_t>> covered;
    for (const Renderer::ReadPiece &piece : pieces) {
        covered.push_back({ piece.to, piece.to + piece.size });
    }
    std::sort(covered.begin(), covered.end());
    uint64_t at = 0;
    for (const auto &[c0, c1] : covered) {
        if (c0 > at) {
            break;
        }
        at = std::max(at, c1);
    }
    if (at >= e.end - e.begin) {
        busy_ = raw_ = false;
        std::vector<uint8_t> none;
        if (!core_.upload_target_over_reads(e.id, e.format, s, none, e.end - e.begin, pieces)) {
            return false;
        }
    } else {
        SurfaceWindow window = window_for(s);
        const bool loaded =
            window.place(s, s.width * s.bytes_per_pixel, 0, s.height) && load_between(window, e, pieces);
        busy_ = raw_ = false;
        const bool uploaded =
            loaded && core_.upload_target_over_reads(e.id, e.format, s, window.raw(), window.raw().size(), pieces);
        recycle(window);
        if (!uploaded) {
            return false;
        }
    }
    /* As of no write: memory catches up when the target is written. */
    e.synced = true;
    e.seq = 0;
    size_t oldest;
    e.from_count = known ? pending_over(e, oldest, &e.from_newest) : 0;
    e.from_read = e.from_count ? from_ticket(pending_[oldest]->ticket) : 0;
    e.from_memory = true;
    e.from_seq = seq;
    return true;
}

size_t RenderTargetCache::pending_over(const Entry &e, size_t &oldest, uint64_t *newest) const
{
    size_t count = 0;
    const Bounds near = bounds_of(e.phys);
    const size_t n = pending_.size();
    for (size_t k = 0; (k = next_near(pending_bounds_, k, n, near)) < n; k++) {
        const Pending &p = *pending_[k];
        for (size_t i = 0; i < p.ranges.size(); i++) {
            if (overlap(p.phys[i], e.phys)) {
                oldest = count++ ? oldest : k;
                if (newest) {
                    *newest = p.order;
                }
                break;
            }
        }
    }
    return count;
}

std::unique_ptr<RenderTargetCache::Pending> RenderTargetCache::new_pending(size_t n)
{
    std::unique_ptr<Pending> p;
    if (spare_pending_.empty()) {
        p = std::make_unique<Pending>();
    } else {
        p = std::move(spare_pending_.back());
        spare_pending_.pop_back();
    }
    if (p->ok_room < n) {
        p->ok.reset(new bool[n]);
        p->ok_room = n;
    }
    return p;
}

void RenderTargetCache::drop_pending(size_t index)
{
    std::unique_ptr<Pending> p = std::move(pending_[index]);
    pending_.erase(pending_.begin() + index);
    pending_bounds_.erase(pending_bounds_.begin() + index);
    if (spare_pending_.size() >= 64) {
        return;
    }
    /* (As made: the vectors emptied, their room kept.) */
    p->ticket = 0;
    p->memories.clear();
    p->windows.clear();
    p->ranges.clear();
    p->phys.clear();
    p->report = p->buffers = false;
    p->order = p->timestamp = 0;
    p->payload.reset();
    p->guarded_pages.clear();
    p->unguarded.clear();
    p->before.clear();
    p->stored.clear();
    p->in_place.clear();
    p->surfaces.clear();
    p->seqs.clear();
    spare_pending_.push_back(std::move(p));
}

void RenderTargetCache::add_pending(std::unique_ptr<Pending> p)
{
    p->order = ++pending_order_;
    index_pending(*p, 1);
    Bounds &all = pending_bounds_.emplace_back();
    for (const Runs &r : p->phys) {
        all.add(r);
    }
    if (target_log()) {
        log_pending("pending", *p);
    }
    pending_.push_back(std::move(p));
}

bool RenderTargetCache::from_reads_pending(Entry &e)
{
    if (!e.synced || e.seq != 0 || !e.from_read) {
        return false;
    }
    /* Pending writes land oldest first: the oldest still there, and as many, are the same ones. */
    size_t oldest;
    uint64_t newest = 0;
    if (pending_over(e, oldest, &newest) != e.from_count || pending_[oldest]->ticket != e.from_read ||
        newest != e.from_newest || pending_[oldest]->report) {
        return false;
    }
    if (e.from_memory) {
        const bool busy = busy_, raw = raw_;
        busy_ = raw_ = true;
        uint64_t seq;
        const bool known = e.memory->write_seq(e.begin, e.end - e.begin, seq);
        busy_ = busy;
        raw_ = raw;
        return known && seq == e.from_seq;
    }
    return true;
}

bool RenderTargetCache::as_memory(Entry &e)
{
    uint64_t seq;
    return !e.from_memory && (from_reads_pending(e) ||
                              (e.synced && e.memory->write_seq(e.begin, e.end - e.begin, seq) && seq == e.seq));
}

void RenderTargetCache::mark_dirty(uint64_t id)
{
    if (const size_t at = index_of(id); at != ~size_t(0)) {
        Entry &e = entries_[at];
        if (!e.dirty) {
            changed(e);
            if (e.whole) {
                e.whole = false;
                cover(e);
            }
        }
        e.dirty = e.synced = true;
        if (e.draws++ == e.seen_draws) {
            drawn_.push_back(id);
        }
        if (e.draws == e.read_at) {
            early_.push_back(id);
        }
        marks_++;
    }
}

void RenderTargetCache::place(size_t i)
{
    Entry &e = entries_[i];
    changed(e);
    if (e.first_pa == ~0ull) {
        e.first_pa = physical(*e.memory, e.surface.address);
    }
    at_.emplace(e.first_pa, i);
    by_id_[e.id] = i;
    id_slots_[e.id % kIdSlots] = { e.id, i };
    for (const auto &[pa, len] : e.phys) {
        by_begin_.emplace(pa, std::make_pair(pa + len, e.id));
        if (e.surface.block_depth_log2) {
            longest_deep_ = deep_++ ? std::max(longest_deep_, len) : len;
        }
    }
    entry_bounds_.resize(std::max(entry_bounds_.size(), i + 1));
    entry_bounds_[i] = bounds_of(e.phys);
}

void RenderTargetCache::unplace(size_t i)
{
    Entry &e = entries_[i];
    changed(e);
    by_id_.erase(e.id);
    if (IdSlot &s = id_slots_[e.id % kIdSlots]; s.id == e.id) {
        s = {};
    }
    for (const auto &[pa, len] : e.phys) {
        auto [it, end] = by_begin_.equal_range(pa);
        for (; it != end; ++it) {
            if (it->second.second == e.id) {
                by_begin_.erase(it);
                deep_ -= e.surface.block_depth_log2 != 0;
                longest_deep_ = deep_ ? longest_deep_ : 0;
                break;
            }
        }
    }
    auto [it, end] = at_.equal_range(e.first_pa);
    for (; it != end; ++it) {
        if (it->second == i) {
            at_.erase(it);
            break;
        }
    }
}

RenderTargetCache::Entry *RenderTargetCache::entry_at(GpuMemory &memory, uint64_t address, const Surface *surface)
{
    const uint64_t pa = physical(memory, address);
    if (pa == ~0ull) {
        return nullptr;
    }
    auto [it, end] = at_.equal_range(pa);
    Runs phys;
    bool have = false;
    for (; it != end; ++it) {
        Entry &e = entries_[it->second];
        if (!surface || (e.memory == &memory && e.surface == *surface)) {
            return &e;
        }
        if (!(e.surface == moved(*surface, e.surface.address))) {
            continue;
        }
        /* (Another address mapping it: the same physical memory all through.) */
        if (!have) {
            uint64_t begin, end_at;
            surface->row_span(surface->width * surface->bytes_per_pixel, 0, surface->height, begin, end_at);
            phys = runs_of(memory, address + begin, end_at - begin);
            have = true;
        }
        if (phys == e.phys) {
            return &e;
        }
    }
    return nullptr;
}

bool RenderTargetCache::holds_at(const Entry &e, GpuMemory &memory, const Surface &surface)
{
    if (!holds(e.surface, moved(surface, e.surface.address))) {
        note_width(e, surface);
        return false;
    }
    if (e.memory == &memory && e.surface.address == surface.address) {
        return true;
    }
    uint64_t begin, end;
    surface.row_span(surface.width * surface.bytes_per_pixel, 0, surface.height, begin, end);
    return physical(memory, surface.address) == e.first_pa &&
           within(runs_of(memory, surface.address + begin, end - begin), e.phys);
}

/* Whether zeta formats @a and @b have the same depths in memory (stencil or not), if both are ones. */
static bool same_depths(uint32_t a, uint32_t b)
{
    const auto pa = pack_depth(a, 0.7f, 0), pb = pack_depth(b, 0.7f, 0);
    return pa && pb && pa->bytes_per_pixel == pb->bytes_per_pixel && pa->pixel == pb->pixel;
}

uint64_t RenderTargetCache::find_depth(GpuMemory &memory, const Surface &surface, uint32_t format)
{
    Entry *e = entry_at(memory, surface.address);
    if (!e || !pack_depth(e->format, 1.0f, 0) || !(e->dirty || e->synced)) {
        return 0;
    }
    const bool used = e->last_use > draw_use_;
    uint64_t seq;
    if (!used && ((format && e->format != format && !same_depths(e->format, format)) ||
                  (!e->dirty && !from_reads_pending(*e) &&
                   !(e->memory->write_seq(e->begin, e->end - e->begin, seq) && seq == e->seq)))) {
        return 0; /* (other depths, or memory written since) */
    }
    if (!holds_at(*e, memory, surface)) {
        if (!used) {
            return 0; /* (made again so, from memory) */
        }
        const Surface s = moved(surface, e->surface.address);
        if (only_wider(s, e->surface)) {
            outgrow(*e, s);
        }
    }
    e->last_use = ++use_;
    return e->id;
}

uint64_t RenderTargetCache::find_presented(uint64_t pdb, const Surface &surface)
{
    for (Entry &e : entries_) {
        const Surface &s = e.surface;
        /*
         * Or a target holding it (a dynamic resolution's larger buffer): its top left corner shown. One synced only
         * while memory still has what it does (as find_target): a frame the CPU wrote over since shows from memory.
         */
        uint64_t seq;
        if (e.memory->pdb() == pdb && s.address == surface.address) {
            note_width(e, surface);
        }
        if (e.memory->pdb() != pdb || !holds(s, surface) || pack_depth(e.format, 1.0f, 0) ||
            (!e.dirty && !from_reads_pending(e) &&
             !(e.synced && e.memory->write_seq(e.begin, e.end - e.begin, seq) && seq == e.seq))) {
            continue;
        }
        e.last_use = ++use_;
        if (marks_ != frame_marks_) {
            frame_marks_ = marks_;
            frames_++;
        }
        if (presented_pa_.size() > 256) {
            presented_pa_.clear();
            presents_++;
        }
        presents_ += presented_pa_.insert(e.first_pa).second;
        if (target_log()) {
            std::fprintf(stderr, "target shown %llu\n", (unsigned long long)e.id);
        }
        return e.id;
    }
    return 0;
}

bool RenderTargetCache::was_presented(GpuMemory &memory, uint64_t address)
{
    const Entry *e = entry_at(memory, address);
    return e && presented_pa_.count(e->first_pa);
}

uint64_t RenderTargetCache::find_texture(GpuMemory &memory, const Surface &surface,
                                         const TextureFormat &format, bool image)
{
    /*
     * Only one can be at its address (its physical memory, through any address mapping it). Or one written
     * back, not yet landed (memory will have what it does).
     */
    Entry *at = entry_at(memory, surface.address);
    if (at) {
        Entry &e = *at;
        const Surface &s = e.surface;
        const Surface m = moved(surface, s.address);
        if (s.width != m.width || s.height != m.height ||
            s.bytes_per_pixel != m.bytes_per_pixel ||
            s.pitch_linear != m.pitch_linear || s.ms_x != m.ms_x || s.ms_y != m.ms_y ||
            (s.pitch_linear ? s.pitch != m.pitch
                            : s.block_height_log2 != m.block_height_log2 ||
             s.block_depth_log2 != m.block_depth_log2 || s.z != m.z) ||
            !holds_at(e, memory, surface) || !core_.can_sample_target(e.id, format)) {
            return 0;
        }
        if (!e.dirty && !(image || core_.opens_target(e.format, format) ? as_memory(e) : from_reads_pending(e)) &&
            !(image && e.last_use > draw_use_ && sync(e, false, false))) {
            return 0;
        }
        e.last_use = ++use_;
        return e.id;
    }
    return 0;
}

bool RenderTargetCache::opens(uint64_t id, const TextureFormat &format) const
{
    const auto it = by_id_.find(id);
    return it != by_id_.end() && core_.opens_target(entries_[it->second].format, format);
}

void RenderTargetCache::write_back_async(const std::vector<Entry *> &list)
{
    std::vector<Entry *> dirty;
    for (Entry *e : list) {
        if (e->dirty) {
            dirty.push_back(e);
        }
    }
    if (!dirty.empty()) {
        release_under(dirty);
        add_pending(read_async(dirty, false));
    }
}

bool RenderTargetCache::may_hold(const Entry &e)
{
    /* (Slices of 3D blocks lie between one another: written back at once.) */
    if (!e.dirty || !setting_on(SET_HOLD_DISPLACED) || !core_.host().guard || e.surface.block_depth_log2 ||
        e.phys.empty()) {
        return false;
    }
    /* One waited for whose read cannot be made ahead (Held::read): written at once. */
    const auto it = cpu_reads_.find(e.phys[0].first);
    if (it != cpu_reads_.end() && it->second.ahead && !e.surface.covers_all_bytes()) {
        it->second.ahead--;
        return false;
    }
    return true;
}

void RenderTargetCache::note_read(uint64_t pa, bool cpu)
{
    if (cpu_reads_.size() >= kMaxCpuReads && !cpu_reads_.count(pa)) {
        cpu_reads_.clear();
    }
    CpuRead &r = cpu_reads_[pa];
    r.ahead = kCpuReads;
    if (cpu) {
        r.left = kCpuReads;
    }
}

void RenderTargetCache::index_held(const Held &h, int delta)
{
    held_bytes_ += delta > 0 ? h.bytes : -h.bytes;
    changed(h.e);
    for (const auto &[pa, len] : h.e.phys) {
        for (uint64_t c = pa >> kChunkBits; c <= (pa + len - 1) >> kChunkBits; c++) {
            held_chunks_.add(c, delta);
            observe_chunk(c, delta);
        }
    }
}

void RenderTargetCache::hold(size_t index)
{
    auto held = std::make_unique<Held>();
    Held &h = *held;
    h.e = take(index);
    h.origin = h.e.phys[0].first;
    h.bytes = h.e.bytes();
    h.read = take_prefetch(h.e);
    if (const auto it = cpu_reads_.find(h.origin); it != cpu_reads_.end() && it->second.ahead) {
        it->second.ahead--;
        if (!h.read) {
            h.read = read_async({ &h.e }, true);
        }
    }
    index_held(h, 1);
    held_bounds_.push_back(bounds_of(h.e.phys));
    held_.push_back(std::move(held));
}

bool RenderTargetCache::held_over(const Runs &phys) const
{
    if (held_.empty() || !in_chunks(held_chunks_, phys)) {
        return false;
    }
    const Bounds near = bounds_of(phys);
    for (size_t i = 0, n = held_.size(); (i = next_near(held_bounds_, i, n, near)) < n; i++) {
        if (overlap(held_[i]->e.phys, phys)) {
            return true;
        }
    }
    return false;
}

void RenderTargetCache::issue(std::vector<bool> hit)
{
    /* The older ones over any of them too (by all its memory, not only what is left): they were written before it. */
    std::vector<size_t> over;
    for (size_t i = held_.size(); i-- > 0;) {
        for (size_t l = 0; !hit[i] && l < over.size(); l++) {
            hit[i] = held_bounds_[i].meets(held_bounds_[over[l]]) && overlap(held_[i]->e.phys, held_[over[l]]->e.phys);
        }
        if (hit[i]) {
            over.push_back(i);
        }
    }
    if (over.empty()) {
        return;
    }
    std::vector<std::unique_ptr<Held>> list;
    size_t n = over.back(); /* (those before the first stay where they are) */
    for (size_t i = n; i < held_.size(); i++) {
        if (hit[i]) {
            list.push_back(std::move(held_[i]));
        } else {
            if (n != i) {
                held_[n] = std::move(held_[i]);
                held_bounds_[n] = held_bounds_[i];
            }
            n++;
        }
    }
    held_.resize(n);
    held_bounds_.resize(n);
    /*
     * (Inside another access, maybe. Those held after one stay so, though it reads memory they are over: what is
     * between its own pixels, which it leaves as it is.)
     */
    const bool busy = busy_, raw = raw_, issuing = issuing_;
    raw_ = false;
    issuing_ = true;
    for (const auto &held : list) {
        Held &h = *held;
        if (target_log()) {
            std::fprintf(stderr, "target issued %llu: for %s 0x%llx+%llx\n", (unsigned long long)h.e.id,
                         asked_by_ ? asked_by_ : "the core", (unsigned long long)asked_at_,
                         (unsigned long long)asked_len_);
        }
        if (!h.read) {
            h.read = read_async({ &h.e }, false); /* (which has its guard now) */
        } else if (h.e.guarded) {
            h.read->unguarded.clear();
            h.read->guarded_pages = std::move(h.e.guarded_pages);
        }
        add_pending(std::move(h.read));
        index_held(h, -1);
    }
    /* (Once all are read: some may be parts of one target, let go with the last.) */
    for (size_t i = 0; i < list.size(); i++) {
        const auto of_it = [&](const auto &h) { return h->e.id == list[i]->e.id; };
        if (const auto next = list[i]->cuts ? std::find_if(list.begin() + i + 1, list.end(), of_it) : list.end();
            next != list.end()) {
            (*next)->bytes += list[i]->bytes;
        } else {
            drop_held_target(*list[i]);
        }
    }
    busy_ = busy;
    raw_ = raw;
    issuing_ = issuing;
}

template <typename Hit> void RenderTargetCache::issue_if(const Hit &hit)
{
    std::vector<bool> hits; /* (made once there is one) */
    for (size_t i = 0; i < held_.size(); i++) {
        if (hit(*held_[i])) {
            hits.resize(held_.size());
            hits[i] = true;
        }
    }
    if (!hits.empty()) {
        issue(std::move(hits));
    }
}

void RenderTargetCache::release_over(const Runs &phys)
{
    if (held_.empty() || !in_chunks(held_chunks_, phys)) {
        return;
    }
    /* The newest first: of an older one what is issued of those after it is wanted too, as issue has it. */
    Runs wanted = phys;
    Bounds near = bounds_of(phys);
    std::vector<const Held *> list;
    for (size_t i = held_.size(); i-- > 0;) {
        if (!held_bounds_[i].meets(near) || !overlap(held_[i]->e.phys, wanted)) {
            continue;
        }
        const size_t at = cut_held(i, wanted);
        if (at == ~size_t(0)) {
            continue;
        }
        const Held &h = *held_[at];
        list.push_back(&h);
        if (i) {
            wanted.insert(wanted.end(), h.e.phys.begin(), h.e.phys.end());
            near.add(h.e.phys);
        }
    }
    if (list.empty()) {
        return;
    }
    std::vector<bool> hits(held_.size());
    for (size_t i = 0; i < held_.size(); i++) {
        hits[i] = std::find(list.begin(), list.end(), held_[i].get()) != list.end();
    }
    issue(std::move(hits));
}

void RenderTargetCache::drop_held_target(const Held &h)
{
    const auto part = [&](const auto &o) { return o->e.id == h.e.id; };
    if (const auto it = h.cuts ? std::find_if(held_.begin(), held_.end(), part) : held_.end(); it != held_.end()) {
        (*it)->bytes += h.bytes;
        held_bytes_ += h.bytes;
        return;
    }
    core_.drop_target(h.e.id);
}

size_t RenderTargetCache::cut_held(size_t index, const Runs &phys)
{
    /*
     * So often at most, each part being a write-back of its own; and only if at least half stays held: what may never be
     * written.
     */
    constexpr uint32_t kMaxCuts = 8;
    Held &h = *held_[index];
    const Entry &e = h.e;
    const Surface &s = e.surface;
    const uint64_t size = e.end - e.begin;
    if (h.read || h.cuts >= kMaxCuts || s.pitch_linear || s.block_depth_log2 || s.ms_x || s.ms_y ||
        e.begin != s.address || mapped_bytes(e.phys) != size) {
        return index;
    }
    /* The bytes of it from the first to the last wanted. */
    uint64_t from = size, to = 0, at = 0;
    for (const auto &[pa, len] : e.phys) {
        for (const auto &[qa, ql] : phys) {
            if (pa < qa + ql && qa < pa + len) {
                from = std::min(from, at + std::max(pa, qa) - pa);
                to = std::max(to, at + std::min(pa + len, qa + ql) - pa);
            }
        }
        at += len;
    }
    const uint32_t block_rows = 8u << s.block_height_log2;
    const uint64_t row_size = size / ((s.height + block_rows - 1) / block_rows); /* (of blocks) */
    const uint32_t y0 = uint32_t(from / row_size) * block_rows;
    const uint32_t y1 = uint32_t(std::min<uint64_t>((to + row_size - 1) / row_size * block_rows, s.height));
    if (y1 <= y0 || uint64_t(y1 - y0) * 2 > s.height) {
        return index;
    }
    /* (The same memory twice in it: its rows of blocks are not apart.) */
    auto runs = e.phys;
    std::sort(runs.begin(), runs.end());
    for (size_t i = 1; i < runs.size(); i++) {
        if (runs[i - 1].first + runs[i - 1].second > runs[i].first) {
            return index;
        }
    }
    std::vector<std::unique_ptr<Held>> parts;
    size_t wanted = ~size_t(0);
    const std::unique_ptr<Held> whole = std::move(held_[index]);
    for (const auto &[top, bottom] : { std::pair(0u, y0), std::pair(y0, y1), std::pair(y1, s.height) }) {
        const std::optional<Surface> part = s.part({ 0, top, s.width, bottom });
        if (!part) {
            continue; /* (none there) */
        }
        auto p = std::make_unique<Held>();
        p->origin = h.origin;
        p->cuts = h.cuts + 1;
        p->e = { e.id, e.memory, *part, e.format, part->address, part->address, {} };
        p->e.surface.beside = { s.beside.above + top, s.beside.below + (s.height - bottom) };
        const uint64_t offset = part->address - e.begin;
        p->e.end += std::min(size - offset, uint64_t((bottom - top + block_rows - 1) / block_rows) * row_size);
        physical_runs(e.phys, offset, p->e.end - p->e.begin, p->e.phys);
        p->e.first_pa = p->e.phys[0].first;
        p->e.dirty = true;
        p->e.draws = e.draws;
        p->e.last_use = e.last_use;
        if (h.counted) {
            p->counted = true;
            keep_ranges(h.left, p->e.phys, p->left);
            if (p->left.empty()) {
                continue; /* (as cover has it) */
            }
        }
        if (e.guarded) {
            guard(p->e);
        }
        if (top == y0) {
            wanted = index + parts.size();
        }
        parts.push_back(std::move(p));
    }
    if (target_log()) {
        std::fprintf(stderr, "target cut %llu: rows %u to %u of %u, for %s 0x%llx+%llx\n", (unsigned long long)e.id, y0, y1,
                     s.height, asked_by_ ? asked_by_ : "the core", (unsigned long long)asked_at_,
                     (unsigned long long)asked_len_);
    }
    if (e.guarded) {
        unguard(h.e);
    }
    index_held(h, -1);
    parts[0]->bytes = h.bytes;
    std::vector<Bounds> bounds;
    for (const auto &p : parts) {
        index_held(*p, 1);
        bounds.push_back(bounds_of(p->e.phys));
    }
    held_.erase(held_.begin() + index);
    held_bounds_.erase(held_bounds_.begin() + index);
    held_.insert(held_.begin() + index, std::make_move_iterator(parts.begin()), std::make_move_iterator(parts.end()));
    held_bounds_.insert(held_bounds_.begin() + index, bounds.begin(), bounds.end());
    return wanted;
}

void RenderTargetCache::release_under(const std::vector<Entry *> &list)
{
    for (const Entry *e : list) {
        if (e->dirty) {
            release_over(e->phys);
        }
    }
}

bool RenderTargetCache::pixel_bytes(const Entry &e, std::vector<std::pair<uint64_t, uint64_t>> &out)
{
    const Surface &s = e.surface;
    if (s.block_depth_log2 || e.begin != s.address || mapped_bytes(e.phys) != e.end - e.begin) {
        return false;
    }
    const std::array<uint32_t, 6> shape = { s.width * s.bytes_per_pixel, s.height, s.pitch_linear, s.pitch,
                                            s.block_height_log2, s.tile_width_log2 };
    auto it = pixel_offsets_.find(shape);
    if (it == pixel_offsets_.end()) {
        if (pixel_offsets_.size() >= 1024) {
            pixel_offsets_.clear();
        }
        it = pixel_offsets_.try_emplace(shape).first;
        pixel_ranges(s, it->second);
    }
    physical_ranges(it->second, e.phys, out);
    if (e.phys.size() > 1) {
        merge_ranges(out);
    }
    return true;
}

void RenderTargetCache::cover(const Entry &e)
{
    if (!held_over(e.phys)) {
        return;
    }
    std::vector<std::pair<uint64_t, uint64_t>> bytes;
    if (!pixel_bytes(e, bytes)) {
        return;
    }
    const Bounds near = bounds_of(e.phys);
    for (size_t i = 0; (i = next_near(held_bounds_, i, held_.size(), near)) < held_.size();) {
        Held &h = *held_[i];
        if (!overlap(h.e.phys, e.phys) || (!h.counted && !pixel_bytes(h.e, h.left))) {
            i++;
            continue;
        }
        h.counted = true;
        subtract_ranges(h.left, bytes);
        if (!h.left.empty()) {
            i++;
            continue;
        }
        if (target_log()) {
            std::fprintf(stderr, "target covered %llu: %llu bytes not written, last by %llu\n",
                         (unsigned long long)h.e.id, (unsigned long long)(h.e.end - h.e.begin),
                         (unsigned long long)e.id);
        }
        if (h.e.guarded) {
            unguard(h.e);
        }
        if (h.read) {
            dropped_.push_back(std::move(h.read));
        }
        index_held(h, -1);
        const std::unique_ptr<Held> gone = std::move(held_[i]);
        held_.erase(held_.begin() + i);
        held_bounds_.erase(held_bounds_.begin() + i);
        drop_held_target(*gone);
    }
}

void RenderTargetCache::limit_held()
{
    /* As evict, down to three quarters at once, the oldest first: not one written, and the others moved, with each new. */
    if (held_.empty()) {
        return;
    }
    if (held_.size() <= kMaxHeld && held_bytes_ <= kMaxHeldBytes && entries_.size() + held_.size() <= kMaxTargets &&
        bytes_ + held_bytes_ <= kMaxTargetBytes) {
        return;
    }
    const size_t count = kMaxTargets - std::min(entries_.size(), kMaxTargets);
    const uint64_t room = kMaxTargetBytes - std::min(bytes_, kMaxTargetBytes);
    const size_t keep = std::min(kMaxHeld, count) * 3 / 4;
    const uint64_t keep_bytes = std::min(kMaxHeldBytes, room) * 3 / 4;
    size_t n = 0;
    for (uint64_t bytes = held_bytes_; held_.size() - n > keep || bytes > keep_bytes; n++) {
        /* (Its target's bytes with the last of its parts.) */
        const auto of_it = [&](const auto &h) { return h->e.id == held_[n]->e.id; };
        if (held_[n]->cuts && std::any_of(held_.begin() + n + 1, held_.end(), of_it)) {
            continue;
        }
        for (size_t i = 0; i <= n; i++) {
            bytes -= of_it(held_[i]) ? held_[i]->bytes : 0;
        }
    }
    const Asking asking(*this, "the limit of those held");
    std::vector<bool> hits(held_.size());
    std::fill_n(hits.begin(), n, true);
    issue(std::move(hits));
}

std::unique_ptr<RenderTargetCache::Pending> RenderTargetCache::read_async(const std::vector<Entry *> &dirty, bool keep)
{
    const size_t n = dirty.size();
    auto p = new_pending(n);
    p->windows.resize(n);
    /* Kept from call to call, with their room (read_scratch_: Core::read_targets_async copies what it keeps). */
    auto &ids = read_scratch_.ids;
    auto &surfaces = read_scratch_.surfaces;
    auto &raws = read_scratch_.raws;
    /* What the reads do not replace: memory as it is, with the pending writes' bytes put over it there. */
    auto &pieces = read_scratch_.pieces;
    auto &raw = read_scratch_.raw;
    auto &in_place = read_scratch_.in_place;
    ids.assign(n, 0);
    surfaces.resize(n);
    raws.assign(n, nullptr);
    raw.assign(n, false);
    if (pieces.size() < n) {
        pieces.resize(n);
        in_place.resize(n);
    }
    for (size_t i = 0; i < n; i++) {
        pieces[i].clear();
        in_place[i].pieces.clear();
    }
    p->in_place.resize(n);
    p->seqs.assign(n, 0);
    busy_ = true;
    /* Memory's version, for between_as_memory: asked before anything of it is looked at. */
    const auto seq_of = [&](Entry &e) {
        uint64_t seq;
        return e.memory->write_seq_unobserved(e.begin, e.end - e.begin, seq) ? seq : kSeqUnknown;
    };
    for (size_t i = 0; i < n; i++) {
        Entry &e = *dirty[i];
        const Surface &s = e.surface;
        if (!keep) {
            e.dirty = false;
            changed(e);
        }
        surfaces[i] = s;
        raws[i] = &p->windows[i].raw();
        raw[i] = false;
        /* (A prefetch is not in memory until it is a write-back.) */
        if (!keep && in_place_at(e, in_place[i])) {
            /* Straight into memory: no window, and the bytes it leaves are memory's own. */
            p->in_place[i] = true;
            ids[i] = e.id;
            /* (Of more pieces, by way of a buffer that memory's bytes are gathered in first.) */
            p->seqs[i] = in_place[i].pieces.size() == 1 ? kSeqInPlace : s.covers_all_bytes() ? 0 : seq_of(e);
        } else {
            const bool read = !s.covers_all_bytes();
            if (read) {
                p->seqs[i] = seq_of(e);
                raw[i] = pieces_in(e.memory, e.begin, e.end, pieces[i]);
            }
            if (read && !raw[i]) {
                /* The writes there land now: not in fill, which the renderer calls with the reads half made. */
                land_over(e.phys, pending_.size());
                pieces[i].clear();
                for (size_t k = 0; k < i; k++) { /* (fill reads theirs from memory) */
                    std::erase_if(pieces[k], [&](const Renderer::ReadPiece &piece) {
                        return std::none_of(pending_.begin(), pending_.end(),
                                            [&](const auto &q) { return q->ticket == piece.ticket; });
                    });
                }
                p->seqs[i] = seq_of(e);
            }
            /* Too large: id 0, which the renderer does not have. Memory is read by fill, below. */
            SurfaceWindow &w = p->windows[i] = window_for(s);
            ids[i] = w.place(s, s.width * s.bytes_per_pixel, 0, s.height) ? e.id : 0;
        }
        p->memories.push_back(e.memory);
        p->ranges.push_back({ e.begin, e.end });
        p->phys.push_back(e.phys);
        if (!e.guarded || keep) { /* (a prefetch gets its target's guard once it is the write-back) */
            p->unguarded.push_back(i);
        } else {
            p->guarded_pages.insert(p->guarded_pages.end(), e.guarded_pages.begin(), e.guarded_pages.end());
            e.guarded_pages.clear();
            e.guarded = false;
        }
    }
    busy_ = false;
    p->surfaces = surfaces;
    /* Memory as it is, read straight into the renderer's buffer, not into the window and copied there. */
    const Renderer::ReadFill fill = [&](size_t i, uint8_t *dst) {
        const SurfaceWindow &w = p->windows[i];
        busy_ = true;
        raw_ = raw[i];
        const bool ok = p->memories[i]->read(w.address(), dst, w.raw().size());
        busy_ = raw_ = false;
        return ok;
    };
    p->ticket = core_.read_targets_async(n, ids.data(), surfaces.data(), raws.data(), p->ok.get(), pieces.data(),
                                         &fill, in_place.data());
    return p;
}

void RenderTargetCache::prefetch(Entry &e)
{
    auto it = prefetches_.find(e.id);
    if (it != prefetches_.end() && it->second.draws == e.draws) {
        return;
    }
    if (it != prefetches_.end()) {
        dropped_.push_back(std::move(it->second.read));
    }
    prefetches_[e.id] = { read_async({ &e }, true), e.draws };
}

void RenderTargetCache::expect_read(Entry &e)
{
    e.read_at = 0;
    if (cpu_reads_.empty() || e.phys.empty() || !e.surface.covers_all_bytes()) {
        return;
    }
    auto it = cpu_reads_.find(e.phys[0].first);
    if (it != cpu_reads_.end() && it->second.left && it->second.steady) {
        e.read_at = e.draws + it->second.draws;
    }
}

void RenderTargetCache::read_early()
{
    bool any = false;
    for (const uint64_t id : early_) {
        auto at = by_id_.find(id);
        if (at == by_id_.end() || !entries_[at->second].dirty) {
            continue;
        }
        Entry &e = entries_[at->second];
        auto it = cpu_reads_.find(e.phys[0].first);
        if (it != cpu_reads_.end() && it->second.left) {
            it->second.left--;
            prefetch(e);
            any = true;
        }
    }
    early_.clear();
    if (any && early_starts_ < kMaxEarlyStarts) {
        early_starts_++;
        core_.start_queued();
    }
}

std::unique_ptr<RenderTargetCache::Pending> RenderTargetCache::take_prefetch(const Entry &e)
{
    auto it = prefetches_.find(e.id);
    if (it == prefetches_.end()) {
        return nullptr;
    }
    std::unique_ptr<Pending> read = std::move(it->second.read);
    const bool same = it->second.draws == e.draws;
    prefetches_.erase(it);
    if (!same) {
        dropped_.push_back(std::move(read));
    }
    return same ? std::move(read) : nullptr;
}

void RenderTargetCache::drop_prefetches()
{
    for (auto it = prefetches_.begin(); it != prefetches_.end();) {
        auto at = by_id_.find(it->first);
        if (at == by_id_.end() || !entries_[at->second].dirty || entries_[at->second].draws != it->second.draws) {
            dropped_.push_back(std::move(it->second.read));
            it = prefetches_.erase(it);
        } else {
            ++it;
        }
    }
    for (size_t i = 0; i < dropped_.size();) {
        if (core_.reads_done(dropped_[i]->ticket)) {
            core_.finish_reads_to(dropped_[i]->ticket, [](size_t, const uint8_t *) {});
            for (SurfaceWindow &w : dropped_[i]->windows) {
                recycle(w);
            }
            dropped_.erase(dropped_.begin() + i);
        } else {
            i++;
        }
    }
}

bool RenderTargetCache::in_place_at(const Entry &e, Renderer::ReadInPlace &out) const
{
    out.pieces.clear();
    const uint64_t len = e.end - e.begin;
    if (e.begin != e.surface.address || len % 4) {
        return false;
    }
    /* The chunk index first: mostly no pending write is near it. */
    const Bounds near = bounds_of(e.phys);
    for (size_t k = 0, n = in_chunks(pending_chunks_, e.phys) ? pending_.size() : 0; k < n; k++) {
        const Pending *p = pending_bounds_[k].meets(near) ? pending_[k].get() : nullptr;
        for (size_t i = 0; p && i < p->ranges.size(); i++) {
            if (overlap(p->phys[i], e.phys) && (p->report || i >= p->in_place.size() || !p->in_place[i])) {
                return false;
            }
        }
    }
    /*
     * Where it is in host memory, in pieces each in one span of GPU RAM: however its pages lie (not all in
     * one run, or across a span), the renderer puts them together and back.
     */
    static constexpr size_t kMaxPieces = 64;
    thread_local std::vector<GpuMemory::HostRun> runs;
    thread_local std::vector<size_t> spans;
    if (!e.memory->host_runs(e.begin, len, true, runs, kMaxPieces)) {
        return false;
    }
    for (const GpuMemory::HostRun &r : runs) {
        if (reinterpret_cast<uintptr_t>(r.at) % 4 || r.size % 4 || !core_.gpu_ram_pieces(r.at, r.size, spans) ||
            out.pieces.size() + spans.size() > kMaxPieces) {
            out.pieces.clear();
            return false;
        }
        size_t off = 0;
        for (const size_t n : spans) {
            out.pieces.push_back({ r.offset + off, r.at + off, n });
            off += n;
        }
    }
    return true;
}

void RenderTargetCache::defer_report(GpuMemory &memory, uint64_t va, size_t len, uint64_t ticket,
                                     uint64_t timestamp, std::optional<uint32_t> payload)
{
    /* A target drawn there goes to memory first (defer_writes): written back later, it would go over the report. */
    write_back_over(runs_of(memory, va, len));
    auto p = new_pending(0);
    p->ticket = ticket;
    p->report = true;
    p->timestamp = timestamp;
    p->payload = payload;
    p->memories.push_back(&memory);
    p->ranges.push_back({ va, va + len });
    p->phys.push_back(runs_of(memory, va, len));
    add_pending(std::move(p));
    /* The CPU may look now: guarded, else written. */
    if (!core_.host().guard) {
        complete(pending_.size() - 1);
        return;
    }
    Pending &q = *pending_.back();
    q.guarded_pages = guard_range(memory, va, va + len);
}

bool RenderTargetCache::read_runs(bool submitted, const Runs &phys, ReadBytes &out) const
{
    const TegraGpuHost &host = core_.host();
    const auto read = submitted ? host.phys_read_submitted : host.phys_read;
    uint64_t at = 0;
    for (const auto &[pa, n] : phys) {
        if (!read(host.opaque, pa, out.data() + at, n)) {
            return false;
        }
        at += n;
    }
    return true;
}

bool RenderTargetCache::changed_since_submit(const Runs &phys, uint64_t len, size_t earlier, ReadBytes &before)
{
    const TegraGpuHost &host = core_.host();
    before.clear();
    if (!host.phys_kept || !host.phys_read_submitted) {
        return false;
    }
    bool kept = false;
    uint64_t there = 0;
    for (const auto &[pa, n] : phys) {
        kept = kept || host.phys_kept(host.opaque, pa, n);
        there += n;
    }
    if (!kept || there != len) {
        return false;
    }
    /* (Kept by the page: what changed may be other data next to it.) */
    before.resize(len);
    ReadBytes now(len);
    if (!read_runs(true, phys, before) || !read_runs(false, phys, now) || before == now) {
        before.clear();
        return false;
    }
    /* With the bytes of the writes before it, which the work read too. */
    if (land_over(phys, earlier) && !read_runs(true, phys, before)) {
        before.clear();
        return false;
    }
    return true;
}

bool RenderTargetCache::written_since_submit(const Runs &phys)
{
    const TegraGpuHost &host = core_.host();
    if (!host.phys_kept || !host.phys_read_submitted) {
        return false;
    }
    for (const auto &[pa, len] : phys) {
        if (!host.phys_kept(host.opaque, pa, len)) {
            continue;
        }
        /* (Kept by the page: what changed may be other data next to it.) */
        uint8_t then[0x1000], now[0x1000];
        for (uint64_t at = pa, end = pa + len; at < end;) {
            const uint64_t n = std::min<uint64_t>(end - at, 0x1000 - (at & 0xfff));
            if (host.phys_kept(host.opaque, at, n)) {
                const bool read = host.phys_read_submitted(host.opaque, at, then, n) &&
                                  host.phys_read(host.opaque, at, now, n);
                if (!read || std::memcmp(then, now, n) != 0) {
                    written_.push_back(at + (read ? std::mismatch(then, then + n, now).first - then : 0));
                    return true;
                }
            }
            at += n;
        }
    }
    return false;
}

bool RenderTargetCache::cpu_changed(const Pending &p, size_t i, uint64_t from, uint64_t to)
{
    if (!p.has_before(i)) {
        return false;
    }
    /* (All of them, not only those that differed when @before was taken: the CPU may have changed one and back.) */
    seen_.resize(to - from);
    return !read_runs(true, runs_of(*p.memories[i], p.ranges[i].first + from, to - from), seen_) ||
           std::memcmp(seen_.data(), &p.before[i][from], to - from) != 0;
}

void RenderTargetCache::store_changed(GpuMemory &memory, const Runs &phys, uint64_t va, const uint8_t *data,
                                      const ReadBytes &before)
{
    const size_t n = before.size();
    ReadBytes now(n);
    const bool known = read_runs(false, phys, now);
    const auto differ = [&](const uint8_t *a, const uint8_t *b, size_t i) {
        return std::memcmp(a + i, b + i, std::min<size_t>(4, n - i)) != 0;
    };
    for (size_t i = 0; i < n;) {
        if (i + 64 <= n && std::memcmp(data + i, &before[i], 64) == 0) {
            i += 64;
            continue;
        }
        if (!differ(data, before.data(), i)) {
            i += 4;
            continue;
        }
        /* On over a few words not changed, where memory has them as they were. */
        const size_t first = i;
        size_t end = i + 4;
        for (i = end; i < n && i - end < 64; i += 4) {
            if (differ(data, before.data(), i)) {
                end = i + 4;
            } else if (!known || differ(now.data(), before.data(), i)) {
                break;
            }
        }
        end = std::min(end, n);
        memory.write(va + first, data + first, end - first);
        i = end;
    }
}

void RenderTargetCache::write_storage(GpuMemory &memory, uint64_t va, const ReadBytes &data,
                                      const std::vector<BytesBefore> &partly)
{
    const Runs phys = runs_of(memory, va, data.size());
    release_over(phys);
    for (const BytesBefore &b : partly) {
        if (b.address == va && b.bytes.size() == data.size()) {
            store_changed(memory, phys, va, data.data(), b.bytes);
            return;
        }
    }
    ReadBytes before;
    /* (Not guarded, unlike defer_writes: what the CPU writes from this look on to the store is lost.) */
    if (changed_since_submit(phys, data.size(), pending_.size(), before)) {
        store_changed(memory, phys, va, data.data(), before);
    } else {
        memory.write(va, data.data(), data.size());
    }
}

void RenderTargetCache::defer_writes(GpuMemory &memory, const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
                                     uint64_t ticket, std::vector<BytesBefore> partly,
                                     const std::vector<std::pair<uint64_t, uint64_t>> &stored)
{
    /* The targets there go to memory first, as for a write now; pending writes there land before these. */
    for (const auto &[va, len] : ranges) {
        write_back_over(runs_of(memory, va, len));
    }
    const size_t n = ranges.size();
    auto p = new_pending(n);
    p->ticket = ticket;
    p->buffers = true;
    p->windows.resize(n);
    p->in_place.resize(n);
    for (size_t i = 0; i < n; i++) {
        const auto [va, len] = ranges[i];
        Surface s;
        s.address = va;
        s.width = s.pitch = uint32_t(len);
        s.height = s.bytes_per_pixel = 1;
        s.pitch_linear = true;
        p->windows[i] = window_for(s);
        p->ok[i] = p->windows[i].place(s, s.width, 0, 1);
        p->memories.push_back(&memory);
        p->ranges.push_back({ va, va + len });
        p->phys.push_back(runs_of(memory, va, len));
    }
    p->stored = stored;
    for (BytesBefore &b : partly) {
        const auto at = std::find(ranges.begin(), ranges.end(), std::pair<uint64_t, uint64_t>(b.address, b.bytes.size()));
        if (at != ranges.end()) {
            p->before.resize(n);
            p->before[size_t(at - ranges.begin())] = std::move(b.bytes);
        }
    }
    add_pending(std::move(p));
    /* The CPU may look now: guarded, else written. */
    if (!core_.host().guard) {
        complete(pending_.size() - 1);
        return;
    }
    Pending &q = *pending_.back();
    for (const auto &[va, len] : ranges) {
        const auto pages = guard_range(memory, va, va + len);
        q.guarded_pages.insert(q.guarded_pages.end(), pages.begin(), pages.end());
    }
    /* (What the CPU writes from now on lands these first.) */
    for (size_t i = 0; i < n; i++) {
        ReadBytes before;
        if (!q.has_before(i) && changed_since_submit(q.phys[i], ranges[i].second, pending_.size() - 1, before)) {
            q.before.resize(n);
            q.before[i] = std::move(before);
        }
    }
}

RenderTargetCache::PendingAt RenderTargetCache::pending_at(const GpuMemory &memory, uint64_t va, uint64_t &ticket,
                                                           std::optional<uint32_t> &payload) const
{
    if (pending_.empty() && held_.empty()) {
        return kNoPending;
    }
    const Runs phys = runs_of(memory, va, 8);
    if (held_over(phys)) {
        return kOther;
    }
    if (!in_chunks(pending_chunks_, phys)) {
        return kNoPending;
    }
    /* (What was drawn or copied there since is newer than any pending: drawn over one, a target lets it be.) */
    if (may_overlap(phys)) {
        const Bounds near = bounds_of(phys);
        for (size_t i = 0, n = entries_.size(); (i = next_near(entry_bounds_, i, n, near)) < n; i++) {
            if (entries_[i].dirty && overlap(entries_[i].phys, phys)) {
                return kOther;
            }
        }
    }
    for (size_t i = pending_.size(); i-- > 0;) {
        const Pending &p = *pending_[i];
        for (size_t w = 0; w < p.ranges.size(); w++) {
            if (!overlap(p.phys[w], phys)) {
                continue;
            }
            if (!p.report || p.memories[0] != &memory || p.ranges[0].first != va || p.ranges[0].second != va + 16) {
                return kOther;
            }
            ticket = p.ticket;
            payload = p.payload;
            return kReport;
        }
    }
    return kNoPending;
}

bool RenderTargetCache::done(const Pending &p)
{
    return p.report ? core_.samples_done(p.ticket) : core_.reads_done(p.ticket);
}

void RenderTargetCache::complete_done()
{
    size_t n = 0;
    while (n < pending_.size() && done(*pending_[n])) {
        n++;
    }
    if (n) {
        const Asking asking(*this, "nothing (the GPU is done with it)");
        complete(n - 1);
    }
}

void RenderTargetCache::complete(size_t last)
{
    for (size_t k = 0; k <= last && !pending_.empty(); k++) {
        complete_one(0);
    }
}

std::vector<size_t> RenderTargetCache::landing(const std::vector<bool> &hit) const
{
    std::vector<size_t> list;
    for (size_t k = pending_.size(); k-- > 0;) {
        const Pending &p = *pending_[k];
        bool in = hit[k];
        for (size_t l = 0; l < list.size() && !in; l++) {
            if (!pending_bounds_[k].meets(pending_bounds_[list[l]])) {
                continue;
            }
            const Pending &q = *pending_[list[l]];
            for (size_t a = 0; a < p.ranges.size() && !in; a++) {
                for (size_t b = 0; b < q.ranges.size() && !in; b++) {
                    in = overlap(p.phys[a], q.phys[b]); /* by physical memory: through any address */
                }
            }
        }
        if (in) {
            list.push_back(k);
        }
    }
    std::reverse(list.begin(), list.end());
    return list;
}

void RenderTargetCache::complete(const std::vector<size_t> &list)
{
    /* (Each one landed, those after it move down.) */
    for (size_t l = 0; l < list.size(); l++) {
        complete_one(list[l] - l);
    }
}

void RenderTargetCache::complete_one(size_t index)
{
    Pending &p = *pending_[index];
    if (target_log()) {
        log_pending("landed", p);
    }
    const bool busy = busy_; /* (it may be inside one of our accesses) */
    if (p.report) {
        const uint64_t count = core_.finish_samples(p.ticket);
        const uint64_t report[2] = { p.payload ? uint64_t(uint32_t(count)) << 32 | *p.payload : count,
                                     p.timestamp };
        const uint64_t va = p.ranges[0].first;
        uint32_t value = uint32_t(count);
        const size_t len = p.ranges[0].second - va;
        completing_ = busy_ = true;
        if (!p.memories[0]->write(va, len == sizeof(value) ? static_cast<const void *>(&value) : report, len)) {
            core_.log_once("gpu: cannot write a report at 0x%llx", (unsigned long long)va);
        }
        completing_ = false;
        busy_ = busy;
        unguard_pages(p.guarded_pages);
        index_pending(p, -1);
        drop_pending(index);
        return;
    }
    completing_ = busy_ = true;
    /* From the renderer's buffers, not copied into the windows first. */
    /*
     * Storage buffers' bytes: the renderer's copies then kept as memory has them now (ReadAdopt). Not one that
     * another stored after it lies over (the same memory bound at two addresses): memory has that one's there.
     */
    const auto stored_over = [&](size_t i) {
        for (size_t j = i + 1; j < p.windows.size(); j++) {
            if (p.ok[j] && overlap(p.phys[i], p.phys[j])) {
                return true;
            }
        }
        return false;
    };
    const auto adopt = [&](std::vector<Renderer::ReadAdopt> &out) {
        for (size_t i = 0; i < p.windows.size(); i++) {
            const auto [va, end] = p.ranges[i];
            uint64_t len = end - va, seq;
            if (p.ok[i] && !p.has_before(i) && !stored_over(i) && p.memories[i]->write_seq(va, len, seq)) {
                out.push_back({ i, hash_bytes(&len, sizeof(len), p.memories[i]->place_key(va, len, 0)) | 1, seq, len });
            }
        }
    };
    const bool stored = core_.finish_reads_to(
        p.ticket,
        [&](size_t i, const uint8_t *data) {
            if (p.ok[i] && p.has_before(i)) {
                store_changed(*p.memories[i], p.phys[i], p.ranges[i].first, data, p.before[i]);
            } else if (p.ok[i]) {
                p.windows[i].store(*p.memories[i], data);
            }
        },
        p.buffers ? std::function<void(std::vector<Renderer::ReadAdopt> &)>(adopt) : nullptr);
    for (size_t i = 0; i < p.windows.size(); i++) {
        if (p.ok[i]) {
            if (i < p.in_place.size() && p.in_place[i]) {
                p.memories[i]->wrote(p.ranges[i].first, p.ranges[i].second - p.ranges[i].first);
            } else if (!stored && p.has_before(i)) {
                store_changed(*p.memories[i], p.phys[i], p.ranges[i].first, p.windows[i].raw().data(), p.before[i]);
            } else if (!stored) {
                p.windows[i].store(*p.memories[i]);
            }
        } else {
            core_.log_once("gpu: cannot write render target at 0x%llx",
                           (unsigned long long)p.ranges[i].first);
        }
        recycle(p.windows[i]);
    }
    /*
     * Targets synced from pending writes, this the oldest (write_back_kept's, sync's): the last of them,
     * memory now has what they do; else they are synced from the others still (those there land oldest first).
     */
    std::vector<Entry *> from;
    /* Only if one may have it (from_ticket): most write-backs no target is synced from. */
    const bool any_from = from_tickets_.erase(p.ticket) > 0;
    for (Entry &e : entries_) {
        if (!any_from) {
            break;
        }
        if (e.synced && !e.seq && e.from_read == p.ticket && !e.from_memory) {
            if (e.from_count == 1) {
                e.from_read = 0;
                e.memory->write_seq(e.begin, e.end - e.begin, e.seq);
            } else {
                from.push_back(&e);
            }
        }
    }
    completing_ = false;
    busy_ = busy;
    unguard_pages(p.guarded_pages);
    index_pending(p, -1);
    drop_pending(index);
    for (Entry *e : from) {
        size_t oldest;
        uint64_t newest = 0;
        if (pending_over(*e, oldest, &newest) == e->from_count - 1 && newest == e->from_newest) {
            e->from_count--;
            e->from_read = from_ticket(pending_[oldest]->ticket);
        }
    }
}

uint64_t RenderTargetCache::find_part(GpuMemory &memory, const Surface &surface,
                                      const TextureFormat &format, bool &dirty)
{
    Entry *at = entry_at(memory, surface.address); /* (as in find_texture) */
    if (at) {
        Entry &e = *at;
        if (!holds_at(e, memory, surface) || !core_.can_sample_target(e.id, format)) {
            return 0;
        }
        /* Or one written back, while memory still has what it does: the others with it (a cube's faces). */
        uint64_t seq;
        if (!e.dirty && !from_reads_pending(e) &&
            !(e.synced && e.memory->write_seq(e.begin, e.end - e.begin, seq) && seq == e.seq)) {
            return 0;
        }
        e.last_use = ++use_;
        dirty = e.dirty;
        return e.id;
    }
    return 0;
}

bool RenderTargetCache::touch_dirty(uint64_t id)
{
    return touch_dirty_at(id) != ~size_t(0);
}

size_t RenderTargetCache::touch_dirty_at(uint64_t id)
{
    const size_t at = index_of(id);
    if (at == ~size_t(0) || !entries_[at].dirty) {
        return ~size_t(0);
    }
    entries_[at].last_use = ++use_;
    return at;
}

bool RenderTargetCache::touch_found(uint64_t id, bool written_back, bool &dirty)
{
    const size_t at = index_of(id);
    if (at == ~size_t(0)) {
        return false;
    }
    Entry &e = entries_[at];
    uint64_t seq;
    if (!e.dirty && !from_reads_pending(e) &&
        !(written_back && e.synced && e.memory->write_seq_unobserved(e.begin, e.end - e.begin, seq) &&
          seq == e.seq)) {
        return false;
    }
    e.last_use = ++use_;
    dirty = e.dirty;
    return true;
}

bool RenderTargetCache::displaces(GpuMemory &memory, const Surface &surface, uint32_t format)
{
    if (!core_.supports_target(format)) {
        return false;
    }
    const Entry *there = entry_at(memory, surface.address, &surface);
    if (there && there->format == format && there->dirty) {
        return false;
    }
    uint64_t begin, end;
    surface.row_span(surface.width * surface.bytes_per_pixel, 0, surface.height, begin, end);
    if (end - begin > kMaxSurfaceSize) {
        return false;
    }
    const Runs phys = runs_of(memory, surface.address + begin, end - begin);
    if (mapped_bytes(phys) != end - begin) {
        return false; /* (acquire refuses it, or not: as if this had not been asked) */
    }
    if (held_over(phys)) {
        return true;
    }
    if (!may_overlap(phys)) {
        return false;
    }
    const Bounds near = bounds_of(phys);
    for (size_t i = 0, n = entries_.size(); (i = next_near(entry_bounds_, i, n, near)) < n; i++) {
        /* (As acquire has it. Not that target itself: entry_at, also of one made at another address mapping its memory.) */
        const Entry &o = entries_[i];
        if (o.dirty && overlap(o.phys, phys) && !(o.memory == &memory && o.surface.slices_apart(surface))) {
            return true;
        }
    }
    return false;
}

uint64_t RenderTargetCache::find_target(GpuMemory &memory, const Surface &surface, uint32_t format)
{
    Entry *e = entry_at(memory, surface.address);
    uint64_t seq;
    if (!e || e->format != format || !holds_at(*e, memory, surface) ||
        (!e->dirty && !from_reads_pending(*e) &&
         !(e->synced && e->memory->write_seq(e->begin, e->end - e->begin, seq) && seq == e->seq))) {
        return 0;
    }
    e->last_use = ++use_;
    return e->id;
}

bool RenderTargetCache::more_than_memory(GpuMemory &memory, const Surface &surface)
{
    uint64_t begin, end;
    surface.row_span(surface.width * surface.bytes_per_pixel, 0, surface.height, begin, end);
    const Runs phys = runs_of(memory, surface.address + begin, end - begin);
    return may_overlap(phys) && std::ranges::any_of(entries_, [&](const Entry &e) {
        return (e.surface.ms_x || e.surface.ms_y || pack_depth(e.format, 1.0f, 0)) && overlap(e.phys, phys);
    });
}

uint32_t RenderTargetCache::drawn_at(GpuMemory &memory, uint64_t address, uint32_t &format)
{
    const Entry *e = entry_at(memory, address);
    if (!e || !e->dirty || pack_depth(e->format, 1.0f, 0)) {
        return 0;
    }
    format = e->format;
    return e->surface.bytes_per_pixel;
}

bool RenderTargetCache::target_size(uint64_t id, uint32_t &width, uint32_t &height, uint32_t &format) const
{
    auto it = by_id_.find(id);
    if (it == by_id_.end()) {
        return false;
    }
    const Entry &e = entries_[it->second];
    width = e.surface.host_width();
    height = e.surface.host_height();
    format = e.format;
    return true;
}

bool RenderTargetCache::newer_than_memory(GpuMemory &memory, uint64_t va, uint64_t len)
{
    /* Kept: nothing here asks for other runs. */
    const Runs &phys = memory.mapped_runs_kept(va, len);
    if (held_over(phys)) {
        return true;
    }
    if (!may_overlap(phys)) {
        return false;
    }
    const Bounds near = bounds_of(phys);
    for (size_t i = 0, n = entries_.size(); (i = next_near(entry_bounds_, i, n, near)) < n; i++) {
        if (entries_[i].dirty && overlap(entries_[i].phys, phys)) {
            return true;
        }
    }
    for (size_t k = 0, n = pending_.size(); (k = next_near(pending_bounds_, k, n, near)) < n; k++) {
        for (const Runs &r : pending_[k]->phys) {
            if (overlap(r, phys)) {
                return true;
            }
        }
    }
    return false;
}

void RenderTargetCache::write_back(Entry &e)
{
    if (!e.dirty) {
        return; /* the usual case (a target sampled): no list to make */
    }
    write_back(std::vector<Entry *>{ &e });
}

void RenderTargetCache::write_back(const std::vector<Entry *> &list)
{
    std::vector<Entry *> dirty;
    for (Entry *e : list) {
        if (e->dirty) {
            dirty.push_back(e);
        }
    }
    if (dirty.empty()) {
        return;
    }
    release_under(dirty);
    if (target_log()) {
        for (const Entry *e : dirty) {
            std::fprintf(stderr, "target written %llu: %llu bytes, waited for by %s 0x%llx+%llx\n",
                         (unsigned long long)e->id, (unsigned long long)(e->end - e->begin),
                         asked_by_ ? asked_by_ : "the core", (unsigned long long)asked_at_,
                         (unsigned long long)asked_len_);
        }
    }
    const size_t n = dirty.size();
    std::vector<SurfaceWindow> windows(n);
    std::vector<uint64_t> ids(n);
    std::vector<Surface> surfaces(n);
    std::vector<std::vector<uint8_t> *> raws(n);
    std::unique_ptr<bool[]> ok(new bool[n]);
    std::vector<Renderer::ReadInPlace> in_place(n);
    busy_ = true;
    for (size_t i = 0; i < n; i++) {
        Entry &e = *dirty[i];
        const Surface &s = e.surface;
        e.dirty = false;
        changed(e);
        ids[i] = e.id;
        surfaces[i] = s;
        raws[i] = &windows[i].raw();
        if (in_place_at(e, in_place[i])) {
            ok[i] = true;
            continue;
        }
        windows[i] = window_for(s);
        const uint32_t xb_end = s.width * s.bytes_per_pixel;
        ok[i] = s.covers_all_bytes() ? windows[i].place(s, xb_end, 0, s.height)
                                     : windows[i].load(*e.memory, s, xb_end, 0, s.height);
    }
    /* Those whose memory could not be read are left out: id 0, which the renderer does not have. */
    std::vector<bool> loaded(ok.get(), ok.get() + n);
    for (size_t i = 0; i < n; i++) {
        if (!loaded[i]) {
            ids[i] = 0;
        }
    }
    core_.finish_reads(core_.read_targets_async(n, ids.data(), surfaces.data(), raws.data(), ok.get(), nullptr,
                                                nullptr, in_place.data()));
    for (size_t i = 0; i < n; i++) {
        Entry &e = *dirty[i];
        if (loaded[i] && ok[i]) {
            if (!in_place[i].pieces.empty()) {
                e.memory->wrote(e.begin, e.end - e.begin);
            } else {
                windows[i].store(*e.memory);
            }
            /* Our own write: memory now matches. */
            e.memory->write_seq(e.begin, e.end - e.begin, e.seq);
            changed(e);
        } else {
            core_.log_once("gpu: cannot write render target at 0x%llx",
                           (unsigned long long)e.surface.address);
        }
        recycle(windows[i]);
    }
    busy_ = false;
}

SurfaceWindow RenderTargetCache::window_for(const Surface &s)
{
    uint64_t begin, end;
    s.row_span(s.width * s.bytes_per_pixel, 0, s.height, begin, end);
    SurfaceWindow window;
    auto it = spare_.find(end - begin);
    if (it != spare_.end() && !it->second.empty()) {
        spare_count_--;
        spare_bytes_ -= it->second.back().size();
        window.adopt(std::move(it->second.back()));
        it->second.pop_back();
    }
    return window;
}

void RenderTargetCache::recycle(SurfaceWindow &window)
{
    recycle(window.take());
}

void RenderTargetCache::recycle(std::vector<uint8_t> storage)
{
    constexpr size_t kMaxSpare = 1024, kMaxSpareBytes = 64u << 20;
    if (storage.empty() || storage.size() > kMaxSpareBytes / 4) {
        return;
    }
    /*
     * Room by count from the smallest storages, the cheapest to make again (a window's cost is its bytes' fresh
     * pages, zeroed), and none for one no larger than those: kept small ones (a row each, by the hundred) pushed out
     * the large ones, which then came back fresh at each use.
     */
    while (spare_count_ >= kMaxSpare) {
        auto it = spare_.begin();
        while (it != spare_.end() && it->second.empty()) {
            it = spare_.erase(it);
        }
        if (it == spare_.end() || it->first >= storage.size()) {
            return;
        }
        spare_count_--;
        spare_bytes_ -= it->first;
        it->second.pop_back();
    }
    /* Room by bytes from other sizes, the largest first: those the game uses now come back, those it used once do not. */
    for (auto it = spare_.end(); it != spare_.begin() && spare_bytes_ + storage.size() > kMaxSpareBytes;) {
        --it;
        while (it->first != storage.size() && !it->second.empty() &&
               spare_bytes_ + storage.size() > kMaxSpareBytes) {
            spare_count_--;
            spare_bytes_ -= it->first;
            it->second.pop_back();
        }
    }
    if (spare_count_ < kMaxSpare && spare_bytes_ + storage.size() <= kMaxSpareBytes) {
        spare_count_++;
        spare_bytes_ += storage.size();
        spare_[storage.size()].push_back(std::move(storage));
    }
}

std::vector<std::pair<uint64_t, uint64_t>> RenderTargetCache::guard_range(GpuMemory &memory, uint64_t begin,
                                                                          uint64_t end)
{
    const TegraGpuHost &host = core_.host();
    std::vector<std::pair<uint64_t, uint64_t>> runs;
    /* All of its pages there to read: their runs as kept (by the 4 KiB page, so whole pages), no walk each. */
    const uint64_t first = begin & ~0xfffull, last = (end + 0xfff) & ~0xfffull;
    if (const auto *kept = end > begin ? memory.readable_runs_kept(first, last - first) : nullptr) {
        runs = *kept;
    }
    for (uint64_t va = runs.empty() ? first : end; va < end; va += 0x1000) {
        uint64_t left;
        const auto pa = memory.translate(va, false, left);
        if (!pa) {
            continue; /* nothing there for the CPU to see */
        }
        const uint64_t page = *pa & ~0xfffull;
        if (!runs.empty() && runs.back().first + runs.back().second == page) {
            runs.back().second += 0x1000;
        } else {
            runs.push_back({ page, 0x1000 });
        }
    }
    for (const auto &[pa, len] : runs) {
        host.guard(host.opaque, pa, len, true);
    }
    return runs;
}

void RenderTargetCache::unguard_pages(std::vector<std::pair<uint64_t, uint64_t>> &pages)
{
    const TegraGpuHost &host = core_.host();
    for (const auto &[pa, len] : pages) {
        host.guard(host.opaque, pa, len, false);
    }
    pages.clear();
}

void RenderTargetCache::guard(Entry &e)
{
    e.guarded = true;
    e.guarded_pages = guard_range(*e.memory, e.begin, e.end);
}

void RenderTargetCache::unguard(Entry &e)
{
    unguard_pages(e.guarded_pages);
    e.guarded = false;
}

void RenderTargetCache::make_visible()
{
    const Asking asking(*this, "the CPU, which may look (no guard)");
    if (target_log()) {
        std::fputs("target visible\n", stderr);
    }
    written_.clear();
    if (!core_.host().guard) {
        drawn_.clear();
        flush();
        return;
    }
    drop_prefetches();
    early_.clear();
    early_starts_ = 0;
    /*
     * Only those drawn since the last: any other not guarded is not dirty. In entries_' order: that of the guards and
     * of the reads started. (Those dropped meanwhile have no index.)
     */
    for (uint64_t &d : drawn_) {
        d = index_of(d);
    }
    std::sort(drawn_.begin(), drawn_.end());
    for (const uint64_t at : drawn_) {
        if (at == ~0ull) {
            break;
        }
        Entry &e = entries_[at];
        if (e.dirty && !e.guarded) {
            guard(e);
        }
        const uint64_t drawn = e.draws - e.seen_draws;
        e.seen_draws = e.draws;
        auto it = cpu_reads_.find(e.phys.empty() ? ~0ull : e.phys[0].first);
        if (it != cpu_reads_.end() && it->second.left && e.surface.covers_all_bytes()) {
            it->second.steady = it->second.draws == drawn;
            it->second.draws = drawn;
        }
        expect_read(e);
        /* Those the CPU reads, drawn since their last prefetch: another. */
        if (e.dirty && it != cpu_reads_.end() && it->second.left && e.surface.covers_all_bytes()) {
            auto at = prefetches_.find(e.id);
            if (at == prefetches_.end() || at->second.draws != e.draws) {
                it->second.left--;
                prefetch(e);
            }
        }
    }
    drawn_.clear();
    for (auto &p : pending_) {
        for (const size_t i : p->unguarded) {
            const auto runs = guard_range(*p->memories[i], p->ranges[i].first, p->ranges[i].second);
            p->guarded_pages.insert(p->guarded_pages.end(), runs.begin(), runs.end());
        }
        p->unguarded.clear();
    }
    for (const auto &h : held_) {
        if (!h->e.guarded) {
            guard(h->e);
        }
    }
}

void RenderTargetCache::cpu_access(uint64_t pa, uint64_t len)
{
    const Asking asking(*this, "the CPU or a device at physical", pa, len);
    const auto hits = [&](const Entry &e) {
        return std::any_of(e.guarded_pages.begin(), e.guarded_pages.end(),
                           [&](const auto &run) { return run.first < pa + len && pa < run.first + run.second; });
    };
    issue_if([&](const Held &h) { return hits(h.e); }); /* (pending now, with their guard) */
    std::vector<bool> hit(pending_.size());
    bool any = false;
    for (size_t i = 0; i < pending_.size(); i++) {
        for (const auto &[p, l] : pending_[i]->guarded_pages) {
            hit[i] = hit[i] || (p < pa + len && pa < p + l);
        }
        any = any || hit[i];
    }
    if (any) {
        complete(landing(hit));
    }
    /* (Together: the slices of a volume's block share pages, and the GPU is waited for once.) */
    std::vector<Entry *> there;
    for (Entry &e : entries_) {
        if (hits(e)) {
            there.push_back(&e);
        }
    }
    write_back(there);
    for (Entry *e : there) {
        unguard(*e);
    }
}

void RenderTargetCache::write_back_kept(const std::vector<Entry *> &list)
{
    release_under(list);
    /* Those whose prefetch is of them as they are: that is their write-back. */
    std::vector<Entry *> rest;
    for (Entry *e : list) {
        std::unique_ptr<Pending> p = take_prefetch(*e);
        if (!p) {
            rest.push_back(e);
            continue;
        }
        e->dirty = false;
        changed(*e);
        if (e->guarded) {
            p->unguarded.clear();
            p->guarded_pages = std::move(e->guarded_pages);
            e->guarded_pages.clear();
            e->guarded = false;
        }
        add_pending(std::move(p));
    }
    write_back_async(rest);
    for (Entry *e : list) {
        size_t oldest;
        e->synced = true;
        e->seq = 0;
        e->from_memory = false;
        e->from_count = pending_over(*e, oldest, &e->from_newest);
        e->from_read = e->from_count ? from_ticket(pending_[oldest]->ticket) : 0;
    }
}

uint64_t RenderTargetCache::cpu_access_begin(uint64_t pa, uint64_t len)
{
    const Asking asking(*this, "the CPU or a device at physical", pa, len);
    const auto hits = [&](const std::vector<std::pair<uint64_t, uint64_t>> &pages) {
        for (const auto &[p, l] : pages) {
            if (p < pa + len && pa < p + l) {
                return true;
            }
        }
        return false;
    };
    /*
     * (One with bytes between its pixels lands what is pending over them first, and waits for that right here, in the
     * host's lock: as dirty targets do below. So may the older ones issued with it.)
     */
    issue_if([&](const Held &h) {
        const bool hit = hits(h.e.guarded_pages);
        if (hit) {
            note_read(h.origin, true);
        }
        return hit;
    });
    std::vector<Entry *> list;
    for (Entry &e : entries_) {
        if (hits(e.guarded_pages)) {
            list.push_back(&e);
        }
    }
    std::vector<Entry *> dirty;
    for (Entry *e : list) {
        if (e->dirty) {
            dirty.push_back(e);
        }
    }
    /* Their guards go to the pending write. */
    write_back_kept(dirty);
    for (Entry *e : list) {
        if (e->guarded) {
            unguard(*e);
        }
    }
    std::vector<bool> hit(pending_.size());
    bool any = false;
    for (size_t i = 0; i < pending_.size(); i++) {
        hit[i] = hits(pending_[i]->guarded_pages);
        any = any || hit[i];
    }
    if (!any) {
        return 0;
    }
    /* Read again: those of targets go on being written back as soon as the CPU may look. */
    for (size_t i = 0; i < pending_.size(); i++) {
        for (size_t w = 0; hit[i] && w < pending_[i]->ranges.size(); w++) {
            const uint64_t key = pending_[i]->phys[w].empty() ? ~0ull : pending_[i]->phys[w][0].first;
            if (!pending_[i]->report && key != ~0ull && by_begin_.count(key)) {
                note_read(key, true);
            }
        }
    }
    const std::vector<size_t> land = landing(hit);
    uint64_t token = 0;
    for (size_t k : land) {
        if (done(*pending_[k])) {
            continue;
        }
        if (pending_[k]->report) {
            token = std::max(token, core_.samples_started(pending_[k]->ticket));
            continue;
        }
        token = std::max(token, core_.reads_started(pending_[k]->ticket));
    }
    if (!token) {
        complete(land);
    }
    return token;
}

bool RenderTargetCache::over_reads(GpuMemory &memory, uint64_t va, uint64_t len, ReadBytes &raw,
                                   std::vector<ReadPiece> &pieces, uint64_t &seq)
{
    /* (@seq first: a write meanwhile shows.) */
    if (!over_reads_pieces(memory, va, len, pieces, seq)) {
        return false;
    }
    raw.resize(len);
    busy_ = raw_ = true;
    const bool ok = memory.read(va, raw.data(), len);
    busy_ = raw_ = false;
    if (!ok) {
        pieces.clear();
    }
    return ok;
}

bool RenderTargetCache::read_between(GpuMemory &memory, uint64_t va, uint8_t *to, uint64_t len,
                                     std::vector<std::pair<uint64_t, uint64_t>> &covered)
{
    std::sort(covered.begin(), covered.end());
    const bool busy = busy_, was_raw = raw_;
    busy_ = raw_ = true;
    uint64_t at = 0;
    bool ok = true;
    const auto read = [&](uint64_t end) { return end <= at || memory.read(va + at, to + at, end - at); };
    for (const auto &[c0, c1] : covered) {
        ok = ok && c1 <= len && read(c0);
        at = std::max(at, c1);
    }
    ok = ok && read(len);
    busy_ = busy;
    raw_ = was_raw;
    return ok;
}

bool RenderTargetCache::over_reads_pieces(GpuMemory &memory, uint64_t va, uint64_t len,
                                          std::vector<ReadPiece> &pieces, uint64_t &seq)
{
    if (!core_.host().guard || completing_ || !len || (entries_.empty() && pending_.empty() && held_.empty())) {
        return false;
    }
    const Runs phys = runs_of(memory, va, len);
    const Asking asking(*this, "a texture or buffer at", va, len);
    release_over(phys);
    std::vector<Entry *> dirty;
    if (may_overlap(phys)) {
        for (Entry &e : entries_) {
            if (e.dirty && overlap(e.phys, phys)) {
                dirty.push_back(&e);
            }
        }
    }
    write_back_kept(dirty);
    if (!in_chunks(pending_chunks_, phys)) {
        return false;
    }
    uint64_t newest = 0;
    for (const auto &p : pending_) {
        for (size_t i = 0; i < p->ranges.size(); i++) {
            if (overlap(p->phys[i], phys)) {
                newest = std::max(newest, p->order);
            }
        }
    }
    if (!newest || !pieces_in(&memory, va, va + len, pieces)) {
        pieces.clear();
        return false;
    }
    if (target_log()) {
        std::fprintf(stderr, "target read 0x%llx+%llx: a texture or buffer, from pending writes in %zu pieces\n",
                     (unsigned long long)va, (unsigned long long)len, pieces.size());
    }
    uint64_t at = 0;
    busy_ = raw_ = true;
    const bool ok = memory.write_seq(va, len, at);
    busy_ = raw_ = false;
    if (!ok) {
        pieces.clear();
    }
    /* (As of memory and the newest write over it: either changing makes it another.) */
    seq = (uint64_t(1) << 63) | ((at * 0x9e3779b97f4a7c15ull) ^ newest);
    return ok;
}

bool RenderTargetCache::drawn_over(const Runs &phys) const
{
    if (!may_overlap(phys)) {
        return false;
    }
    for (const auto &[pa, n] : phys) {
        for (auto it = first_near(pa); it != by_begin_.end() && it->first < pa + n; ++it) {
            if (pa < it->second.first && entries_[by_id_.at(it->second.second)].dirty) {
                return true;
            }
        }
    }
    return false;
}

bool RenderTargetCache::read_unchanged(GpuMemory &memory, uint64_t va, void *to, uint64_t len)
{
    const Runs phys = runs_of(memory, va, len);
    if (completing_ || held_over(phys) || drawn_over(phys)) {
        return false;
    }
    for (const auto &p : pending_) {
        if (std::none_of(p->phys.begin(), p->phys.end(), [&](const Runs &r) { return overlap(r, phys); })) {
            continue;
        }
        const auto over = [&](const std::pair<uint64_t, uint64_t> &r) {
            return overlap(runs_of(*p->memories[0], r.first, r.second - r.first), phys);
        };
        if (p->stored.empty() || std::any_of(p->stored.begin(), p->stored.end(), over)) {
            return false;
        }
    }
    busy_ = raw_ = true;
    const bool ok = memory.read(va, to, len);
    busy_ = raw_ = false;
    return ok;
}

const std::vector<std::pair<uint64_t, uint64_t>> *RenderTargetCache::stored(uint64_t ticket) const
{
    for (const auto &p : pending_) {
        if (!p->report && p->ticket == ticket) {
            return &p->stored;
        }
    }
    return nullptr;
}

bool RenderTargetCache::read_over(GpuMemory &memory, uint64_t va, uint64_t len, uint64_t &ticket, size_t &index,
                                  uint64_t &offset)
{
    if (!len || completing_ || pending_.empty()) {
        return false;
    }
    /* Kept: nothing here asks for other runs. */
    const Runs &phys = const_cast<GpuMemory &>(memory).mapped_runs_kept(va, len);
    if (!in_chunks(pending_chunks_, phys) || held_over(phys)) { /* (one held there is newer than what is pending) */
        return false;
    }
    const Bounds near = bounds_of(phys);
    for (size_t k = pending_.size(); k-- > 0;) {
        if (!pending_bounds_[k].meets(near)) {
            continue;
        }
        const Pending &p = *pending_[k];
        /* Its windows land in order: the last one there is what memory gets. */
        for (size_t w = p.ranges.size(); w-- > 0;) {
            const auto [begin, end] = p.ranges[w];
            if (!overlap(p.phys[w], phys)) {
                continue;
            }
            /* Not one there through another address: the offsets in its read are not ours. */
            if (p.report || !p.ok[w] || p.memories[w] != &memory || va < begin || end < va + len ||
                !core_.draws_from_read(p.ticket, w) || cpu_changed(p, w, va - begin, va + len - begin)) {
                return false;
            }
            /* Targets drawn there since: memory gets theirs (write_back_over). */
            if (drawn_over(phys)) {
                return false;
            }
            ticket = p.ticket;
            index = w;
            offset = va - begin;
            return true;
        }
    }
    return false;
}

bool RenderTargetCache::read_pending(uint64_t ticket) const
{
    return std::any_of(pending_.begin(), pending_.end(),
                       [&](const auto &p) { return !p->report && p->ticket == ticket; });
}

bool RenderTargetCache::writes_pending(const GpuMemory &memory, uint64_t va, uint64_t len) const
{
    if (!len || (pending_.empty() && held_.empty())) {
        return false;
    }
    /* Kept: nothing here asks for other runs. */
    const Runs &phys = const_cast<GpuMemory &>(memory).mapped_runs_kept(va, len);
    if (held_over(phys)) {
        return true;
    }
    if (!in_chunks(pending_chunks_, phys)) {
        return false;
    }
    const Bounds near = bounds_of(phys);
    const size_t n = pending_.size();
    for (size_t k = 0; (k = next_near(pending_bounds_, k, n, near)) < n; k++) {
        for (const Runs &r : pending_[k]->phys) {
            if (overlap(r, phys)) {
                return true;
            }
        }
    }
    return false;
}

bool RenderTargetCache::pending_same_place(const GpuMemory &memory, uint64_t begin, uint64_t end,
                                           const Runs &phys) const
{
    if (!in_chunks(pending_chunks_, phys)) {
        return true;
    }
    const Bounds near = bounds_of(phys);
    const size_t n = pending_.size();
    for (size_t k = 0; (k = next_near(pending_bounds_, k, n, near)) < n; k++) {
        const Pending *p = pending_[k].get();
        for (size_t w = 0; w < p->ranges.size(); w++) {
            if (overlap(p->phys[w], phys) &&
                !(p->memories[w] == &memory && p->ranges[w].first < end && begin < p->ranges[w].second)) {
                return false;
            }
        }
    }
    return true;
}

void RenderTargetCache::index(const Entry &e, int delta)
{
    bytes_ += delta > 0 ? e.bytes() : -e.bytes();
    for (const auto &[pa, len] : e.phys) {
        for (uint64_t c = pa >> kChunkBits; c <= (pa + len - 1) >> kChunkBits; c++) {
            chunks_.add(c, delta);
            observe_chunk(c, delta);
        }
    }
}

void RenderTargetCache::index_pending(const Pending &p, int delta)
{
    if (p.ranges.empty()) {
        changed(nullptr);
    }
    for (size_t i = 0; i < p.ranges.size(); i++) {
        changed(&p.phys[i]);
        for (const auto &[pa, len] : p.phys[i]) {
            for (uint64_t c = pa >> kChunkBits; c <= (pa + len - 1) >> kChunkBits; c++) {
                pending_chunks_.add(c, delta);
                observe_chunk(c, delta);
            }
        }
    }
}

/* Whether something of @chunks may be in physical @phys: no false "no". */
bool RenderTargetCache::in_chunks(const ChunkCounts &chunks, const Runs &phys)
{
    if (chunks.empty()) {
        return false;
    }
    for (const auto &[pa, len] : phys) {
        const uint64_t first = pa >> kChunkBits, last = (pa + len - 1) >> kChunkBits;
        if (last - first > 64) {
            return true;
        }
        for (uint64_t c = first; c <= last; c++) {
            if (chunks.has(c)) {
                return true;
            }
        }
    }
    return false;
}

/* Whether a target may be in physical @phys: no false "no". */
bool RenderTargetCache::may_overlap(const Runs &phys) const
{
    return in_chunks(chunks_, phys);
}

void RenderTargetCache::drop(size_t index)
{
    /* Its contents go to memory without waiting for them (write_back_async). */
    write_back_async({ &entries_[index] });
    if (entries_[index].guarded) {
        unguard(entries_[index]);
    }
    core_.drop_target(entries_[index].id);
    take(index);
}

RenderTargetCache::Entry RenderTargetCache::take(size_t index)
{
    this->index(entries_[index], -1);
    /* The last one moved into its place (callers dropping several go from the last one down). */
    unplace(index);
    Entry e = std::move(entries_[index]);
    const size_t last = entries_.size() - 1;
    if (index != last) {
        unplace(last);
        entries_[index] = std::move(entries_[last]);
        place(index);
    }
    entries_.pop_back();
    return e;
}

void RenderTargetCache::evict()
{
    limit_held();
    uint64_t bytes = bytes_;
    /* (Never those of the draw being gathered, however many: it could not be made with them gone.) */
    const auto evictable = [&](const Entry &e) { return e.last_use <= draw_use_; };
    if ((entries_.size() <= kMaxTargets && bytes <= kMaxTargetBytes) || std::ranges::none_of(entries_, evictable)) {
        return;
    }
    /*
     * The least recently used, down to three quarters of the limits at once: a game drawing small
     * targets at new addresses each frame (cube maps) would otherwise have one evicted, and the renderer
     * waited for, with each new one.
     */
    std::vector<size_t> order(entries_.size());
    for (size_t i = 0; i < order.size(); i++) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return entries_[a].last_use < entries_[b].last_use; });
    std::vector<size_t> victims;
    std::vector<Entry *> list;
    size_t left = entries_.size();
    for (size_t i : order) {
        if (!evictable(entries_[i]) || (left <= kMaxTargets * 3 / 4 && bytes <= kMaxTargetBytes * 3 / 4)) {
            break;
        }
        victims.push_back(i);
        list.push_back(&entries_[i]);
        bytes -= entries_[i].bytes();
        left--;
    }
    write_back_async(list);
    std::sort(victims.rbegin(), victims.rend());
    for (size_t i : victims) {
        drop(i); /* written back already */
    }
}

void RenderTargetCache::load_part(GpuMemory &memory, const Surface &surface, uint64_t like)
{
    /*
     * One there holding it, not drawn since memory changed under it (a level drawn, then written by other
     * means): from memory again (acquire syncs it, dropping none), as a draw to it would.
     */
    if (Entry *at = entry_at(memory, surface.address); at && !at->dirty && holds_at(*at, memory, surface)) {
        const Surface s = at->surface;
        acquire(memory, s, at->format, false);
        return;
    }
    /*
     * Not over a target there already (one not drawn yet, or seen differently): acquire would drop it, though it
     * may be the very one the draw renders to.
     */
    uint64_t begin, end;
    surface.row_span(surface.width * surface.bytes_per_pixel, 0, surface.height, begin, end);
    const Runs phys = runs_of(memory, surface.address + begin, end - begin);
    if (may_overlap(phys)) {
        for (const Entry &e : entries_) {
            if (overlap(e.phys, phys) && !(e.memory == &memory && e.surface.slices_apart(surface))) {
                return;
            }
        }
    }
    if (auto it = by_id_.find(like); it != by_id_.end()) {
        const uint32_t format = entries_[it->second].format;
        acquire(memory, surface, format, false);
    }
}

void RenderTargetCache::flush()
{
    const Asking asking(*this, "a flush");
    issue_if([](const Held &) { return true; });
    if (!pending_.empty()) {
        complete(pending_.size() - 1);
    }
    std::vector<Entry *> list;
    for (Entry &e : entries_) {
        list.push_back(&e);
    }
    write_back(list);
}

void RenderTargetCache::forget(GpuMemory &memory)
{
    const Asking asking(*this, "the end of its channel");
    issue_if([&](const Held &h) { return h.e.memory == &memory; });
    for (size_t i = entries_.size(); i-- > 0;) {
        if (entries_[i].memory == &memory) {
            drop(i);
        }
    }
    if (!pending_.empty()) {
        complete(pending_.size() - 1);
    }
}

void RenderTargetCache::unmap(uint64_t pdb, uint64_t va, uint64_t len)
{
    const Asking asking(*this, "an unmap at", va, len);
    issue_if([&](const Held &h) {
        return h.e.memory->pdb() == pdb && h.e.begin < va + len && va < h.e.end;
    });
    std::vector<size_t> there;
    std::vector<Entry *> list;
    for (size_t i = 0; i < entries_.size(); i++) {
        Entry &e = entries_[i];
        if (e.memory->pdb() == pdb && e.begin < va + len && va < e.end) {
            there.push_back(i);
            list.push_back(&e);
        }
    }
    write_back(list);
    std::vector<bool> hit(pending_.size());
    bool any = false;
    for (size_t k = 0; k < pending_.size(); k++) {
        const Pending &p = *pending_[k];
        for (size_t w = 0; w < p.ranges.size() && !hit[k]; w++) {
            hit[k] = p.memories[w]->pdb() == pdb && p.ranges[w].first < va + len && va < p.ranges[w].second;
        }
        any = any || hit[k];
    }
    if (any) {
        complete(landing(hit));
    }
    for (size_t i = there.size(); i-- > 0;) {
        drop(there[i]); /* (written back: nothing to write) */
    }
}

void RenderTargetCache::on_access(GpuMemory &memory, uint64_t va, size_t len, bool is_write)
{
    const Asking asking(*this, is_write ? "a write at" : "a read at", va, len);
    /* By the physical memory there: through this address or any other mapping it. */
    const Runs phys = runs_of(memory, va, len);
    /* Pending writes first (also before our own accesses but raw_ ones), and those before them there. */
    if (!completing_ && !raw_) {
        if (!issuing_ && held_over(phys)) {
            for (const auto &h : held_) {
                if (overlap(h->e.phys, phys)) {
                    note_read(h->origin, false);
                }
            }
            release_over(phys);
        }
        land_over(phys, pending_.size());
    }
    if (!busy_) {
        write_back_over(phys);
    }
}

bool RenderTargetCache::land_over(const Runs &phys, size_t n)
{
    if (!in_chunks(pending_chunks_, phys)) {
        return false;
    }
    const Bounds near = bounds_of(phys);
    std::vector<bool> hit; /* (made once there is one) */
    for (size_t i = 0; (i = next_near(pending_bounds_, i, n, near)) < n; i++) {
        for (const Runs &r : pending_[i]->phys) {
            if (overlap(r, phys)) {
                hit.resize(pending_.size());
                hit[i] = true;
                break;
            }
        }
    }
    if (hit.empty()) {
        return false;
    }
    complete(landing(hit));
    return true;
}

void RenderTargetCache::write_back_over(const Runs &phys)
{
    if (!issuing_) {
        release_over(phys);
    }
    if (!may_overlap(phys)) {
        return; /* (the chunk index: most accesses are nowhere near one, and it answers sooner than by_begin_) */
    }
    std::vector<uint64_t> ids;
    for (const auto &[pa, len] : phys) {
        for (auto it = first_near(pa); it != by_begin_.end() && it->first < pa + len; ++it) {
            if (pa < it->second.first && std::find(ids.begin(), ids.end(), it->second.second) == ids.end()) {
                ids.push_back(it->second.second);
            }
        }
    }
    for (uint64_t id : ids) {
        /* Writes then show up in write_seq. */
        write_back(entries_[by_id_.at(id)]);
    }
}

} // namespace tegra_gpu
