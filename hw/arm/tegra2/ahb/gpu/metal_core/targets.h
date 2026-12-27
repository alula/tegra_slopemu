/*
 * Tegra X1 GM20B GPU core: render targets kept on the renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "memory.h"
#include "renderer.h"
#include "surface.h"
#include "texture.h"

namespace tegra_gpu {

class Core;

/* The bytes at @address before a draw or dispatch wrote to some of them (StorageBufferData::partial). */
struct BytesBefore {
    uint64_t address;
    ReadBytes bytes;
};

/*
 * Render targets stay on the renderer between draws. Their memory is
 * written only when something may look at it: an access by another engine,
 * or the CPU after a semaphore release, a syncpoint increment or the end of
 * a submission (with the host's guard: when it touches the memory; else at
 * once). They are read again only when their memory was written since.
 */
class RenderTargetCache final : public MemoryObserver {
public:
    explicit RenderTargetCache(Core &core) : core_(core) {}

    /*
     * The renderer's id for @surface as a target of @format, with the
     * contents of memory unless @overwrite (the caller replaces them all).
     * 0 if the renderer cannot render to it.
     * @partly: the caller writes only some of the contents, and the CPU may write to the rest. For the write-back not
     * to go over that, 0 also if the CPU has changed some since the submit; from here on it waits (a guard).
     */
    uint64_t acquire(GpuMemory &memory, const Surface &surface, uint32_t format,
                     bool overwrite = false, bool partly = false);
    /*
     * As acquire, for a draw's colour target: if it is to be loaded, @covers(@ctx) says whether the draw replaces it
     * all. Then it is not (@unloaded set), and the renderer has anything there: until it is drawn (mark_dirty) no
     * lookup finds it, as memory has what it was, and if it never is, the next acquire loads it.
     */
    uint64_t acquire_drawn(GpuMemory &memory, const Surface &surface, uint32_t format, bool (*covers)(void *),
                           void *ctx, bool &unloaded);
    /*
     * Target @id, which acquire_drawn left unloaded, loaded after all, before it is drawn. False, the target gone, if
     * it cannot be.
     */
    bool load(uint64_t id);
    /*
     * How wide to have the target at @surface, whose draws end before column @drawn (SURFACE_CLIP's end; drivers give
     * its register the width padded to whole GOBs, and textures of it their own). If the draws end in the row's last GOB,
     * that far, as Ryujinx's size hint: then a texture of it is as wide as the target and is sampled where it is, not
     * from a copy. What memory has past it stays. As wide as the target there already is, if that does; and wide enough
     * for all that was found to want more there (note_width). Never past @surface's width.
     */
    uint32_t drawn_width(GpuMemory &memory, const Surface &surface, uint32_t drawn);
    /* @surface's width, or if more of its rows was found to be wanted there (note_width), that. */
    uint32_t noted_width(GpuMemory &memory, const Surface &surface) const;
    /*
     * A draw or dispatch begins to gather what it uses (or a copy or clear begins): targets used from now on are its
     * own, not evicted for one another. If one of them turns out to be narrower than something else it uses needs it
     * (find_depth, acquire), widen_outgrown, asked once all is gathered, is true: that target is in memory then, and
     * all is to be gathered again, which makes it as wide.
     */
    void begin_draw()
    {
        draw_use_ = use_;
        outgrown_.clear();
        displaced_ = false;
    }
    bool widen_outgrown();
    /* Since then a target it had used was dropped for another, over the same memory: it cannot have both. */
    bool displaced() const { return displaced_; }
    /*
     * Why the last acquire returned 0, for logs: "format unsupported", "too large", "memory unmapped", "memory
     * unreadable" or "written by the CPU since the submit".
     */
    const char *failure() const { return failure_; }
    /* The renderer changed target @id. */
    void mark_dirty(uint64_t id);
    /*
     * Grows with each change of the targets (one added, dropped, drawn to anew, synced, written back) or
     * of the pending writes: while it stays, so do their answers for memory that does not change.
     */
    uint64_t changes() const { return changes_; }
    /*
     * Whether the changes since changes() was @since were over [begin, end) of @memory (or too many ago to
     * tell): if not, their answers there stand.
     */
    bool changed_over(const GpuMemory &memory, uint64_t begin, uint64_t end, uint64_t since) const;
    /* The same over physical @phys (the runs of such a range while its translations stay). */
    bool changed_over(std::span<const std::pair<uint64_t, uint64_t>> phys, uint64_t since) const;
    /*
     * Physical @phys watched from now on (by the MiB, for good): watched_changes() grows with each change over
     * any watched memory, so that a binding there knows with one compare that none was over it (as Ryujinx's tracking
     * tells a buffer it was modified), and changed_over only once one was.
     */
    void watch(std::span<const std::pair<uint64_t, uint64_t>> phys);
    uint64_t watched_changes() const { return watched_changes_; }
    /*
     * A target newer than memory that is exactly @surface and can be sampled
     * as @format, so the texture need not go through memory; 0 if none. One written back is found while that is
     * pending; bound as an image (@image), or in a format it may be made anew for (opens), as long as memory has what
     * it does: how long a write-back is pending is up to the GPU's pace, which must not decide what is made anew. An
     * image's also if the draw or dispatch uses it already: acquire would drop it.
     */
    uint64_t find_texture(GpuMemory &memory, const Surface &surface, const TextureFormat &format, bool image = false);
    /* Whether target @id may be made anew to be sampled as @format (Renderer::opens_target). */
    bool opens(uint64_t id, const TextureFormat &format) const;
    /*
     * A target that holds @surface where memory has it: the same texels at the same addresses, maybe with
     * more around them (a texture smaller than the target); newer than memory (@dirty), or as memory is. 0 if none.
     */
    uint64_t find_part(GpuMemory &memory, const Surface &surface, const TextureFormat &format, bool &dirty);
    /*
     * Whether acquire, for @surface in @format, would have others written to memory: targets newer than memory that are
     * over it, or were (Held). (Not for writes on their way there: how long they are is up to the GPU's pace.)
     */
    bool displaces(GpuMemory &memory, const Surface &surface, uint32_t format);
    /*
     * As find_part, a target of render target format @format: for the renderer to copy from (the 2D
     * engine's blits).
     */
    uint64_t find_target(GpuMemory &memory, const Surface &surface, uint32_t format);
    /*
     * Whether a depth or multisampled target lies over @surface: the renderer has more of it than memory's bytes (depth
     * as floats, its samples), lost if a target of another format is made there.
     */
    bool more_than_memory(GpuMemory &memory, const Surface &surface);
    /* The bytes per pixel and @format of the colour target drawn at @address, newer than memory; 0 if there is none. */
    uint32_t drawn_at(GpuMemory &memory, uint64_t address, uint32_t &format);
    /* Target @id's size on the renderer (its surface's host size) and format; false if there is none. */
    bool target_size(uint64_t id, uint32_t &width, uint32_t &height, uint32_t &format) const;
    /*
     * Whether memory is not yet what the GPU made of [@va, @va + @len) of @memory: a target drawn there since
     * (dirty), or a write there pending.
     */
    bool newer_than_memory(GpuMemory &memory, uint64_t va, uint64_t len);
    /*
     * A target that holds @surface (by address in any channel of address space @pdb) as the GPU drew it or
     * memory has it, for showing; 0 if none.
     */
    uint64_t find_presented(uint64_t pdb, const Surface &surface);
    /*
     * If the target at @address has been shown (find_presented), by its physical memory: a frame the display
     * shows again, drawn anew each time (SWVM_SKIP_UNCOMPILED leaves out draws into those, and those of redrawn).
     */
    bool was_presented(GpuMemory &memory, uint64_t address);
    /* Grows when the targets shown (was_presented's answers) change. */
    uint64_t presents() const { return presents_; }
    /* Whether target @id is there, newer than memory; and if so, used now (as acquire would). */
    bool touch_dirty(uint64_t id);
    /*
     * touch_dirty, giving where @id is (~0 if not there newer than memory): while changes() stays it stays there
     * and newer than memory (each drop, move and write-back counts one), and touch_at uses it now without a lookup.
     */
    size_t touch_dirty_at(uint64_t id);
    void touch_at(size_t index) { entries_[index].last_use = ++use_; }
    /*
     * Target @id drawn to now: whether it has been drawn in each of the last frames (3 at least, frames counted as
     * find_presented does, up to 8 apart), and if so, @fresh set if it has also been cleared whole in each and this
     * one is (mark_cleared). Drawn anew each frame, none of it kept: a frame's scene, its shadows, not something drawn
     * once (or a piece at a time, as an atlas) and kept. SWVM_SKIP_UNCOMPILED leaves out draws into those.
     */
    bool redrawn(uint64_t id, bool &fresh)
    {
        const size_t at = index_of(id);
        return at != ~size_t(0) && redrawn_at(at, fresh);
    }
    /* As redrawn, the target at @index (touch_dirty_at's). */
    bool redrawn_at(size_t index, bool &fresh)
    {
        Entry &e = entries_[index];
        seed_streak(e);
        if (!e.drawn.frames || e.drawn.frame != frames_) {
            e.drawn.count(frames_);
            keep_streak(e);
        }
        if (e.drawn.frames < 3) {
            return false;
        }
        fresh = fresh || (e.cleared.frames >= 3 && e.cleared.frame == frames_);
        return true;
    }
    /* Target @id cleared whole (none of what it held kept): see redrawn. */
    void mark_cleared(uint64_t id)
    {
        auto it = by_id_.find(id);
        if (it == by_id_.end()) {
            return;
        }
        Entry &e = entries_[it->second];
        seed_streak(e);
        if (!e.cleared.frames || e.cleared.frame != frames_) {
            e.cleared.count(frames_);
            keep_streak(e);
        }
    }
    /* The physical memory of the target at @index (touch_dirty_at's), while it is there. */
    const std::vector<std::pair<uint64_t, uint64_t>> &phys_at(size_t index) const { return entries_[index].phys; }
    uint64_t entry_id(size_t index) const { return entries_[index].id; }
    /*
     * Whether target @id, found by find_texture (@written_back false) or find_part (true) before and no
     * change since (changes()), would still be found so: newer than memory, landing from pending reads, or (find_part)
     * written back with memory unchanged since. If so, used now, and @dirty is whether it is newer than memory.
     * (Memory looked at unobserved: with no change since, no pending write or other target is over it to land.)
     */
    bool touch_found(uint64_t id, bool written_back, bool &dirty);
    /*
     * The depth target (one of a zeta format) that holds depth texture @surface, drawn or as memory still has it; 0 if
     * none does (it is smaller, or its rows and blocks lie otherwise; as wide as is wanted it is made next: note_width),
     * or if its depths lie otherwise in memory than zeta format @format's (0: any). But one the draw uses already is it
     * all the same, and the draw to be gathered again if it is too narrow (widen_outgrown).
     */
    uint64_t find_depth(GpuMemory &memory, const Surface &surface, uint32_t format);
    /* @surface from memory, as a target of the format target @like has (for find_part). */
    void load_part(GpuMemory &memory, const Surface &surface, uint64_t like);

    /* Write every changed target to memory. */
    void flush();
    /*
     * A report of the samples passed (Core::samples_passed_async @ticket) to memory at @va: @len bytes,
     * the count, then if 16 the @timestamp. Written once anything reads it, as targets dropped are.
     */
    void defer_report(GpuMemory &memory, uint64_t va, size_t len, uint64_t ticket, uint64_t timestamp,
                      std::optional<uint32_t> payload = std::nullopt);
    /*
     * What a dispatch wrote to [@ranges[i].first, + .second) of @memory, as read i of the renderer's @ticket
     * brings it (StorageBufferData::ticket): written once anything touches it, as reports are. Of the ranges in
     * @partly, only the words that are not as they were. @stored: all it may have changed ([begin, end); none: not
     * known): of the rest the read brings what was there.
     */
    void defer_writes(GpuMemory &memory, const std::vector<std::pair<uint64_t, uint64_t>> &ranges, uint64_t ticket,
                      std::vector<BytesBefore> partly = {},
                      const std::vector<std::pair<uint64_t, uint64_t>> &stored = {});
    /* The same for a buffer whose bytes are here already (a dispatch or draw waited for). */
    void write_storage(GpuMemory &memory, uint64_t va, const ReadBytes &data,
                       const std::vector<BytesBefore> &partly = {});
    /* Write what was deferred and need not be waited for now. */
    void complete_done();
    /*
     * What memory will have at [@va, @va + 8) of @memory once the pending writes land: kNoPending if nothing
     * pending writes there (memory has it now); kReport if the last pending write there is a long report (of 16
     * bytes at @va): its @ticket and @payload; else kOther.
     */
    enum PendingAt { kNoPending, kReport, kOther };
    PendingAt pending_at(const GpuMemory &memory, uint64_t va, uint64_t &ticket,
                         std::optional<uint32_t> &payload) const;
    /* The CPU may look at the targets from now on: guard them, or else flush. */
    void make_visible();
    /* The CPU is about to access GPU physical [pa, pa + len): write back the guarded targets there. */
    void cpu_access(uint64_t pa, uint64_t len);
    /*
     * cpu_access, if it need not wait for the GPU: 0 once done. Else the targets there are written back
     * without waiting, and it returns Core::reads_started's (or samples_started's) token for what it waits for: call
     * it again after it.
     */
    uint64_t cpu_access_begin(uint64_t pa, uint64_t len);
    /*
     * For [@va, @va + @len) of @memory, to be read now (a texture, a vertex stream): the targets drawn there
     * written back without waiting for them, and, with the pending writes there, @raw (memory as it is) and @pieces
     * (theirs, to put over it on the renderer), @seq for that (never a write_seq of memory). False if none are there
     * (memory has it all) or they cannot be pieces: read memory then, which waits for them.
     */
    bool over_reads(GpuMemory &memory, uint64_t va, uint64_t len, ReadBytes &raw, std::vector<ReadPiece> &pieces,
                    uint64_t &seq);
    /* As over_reads, but for @raw: for a caller that may have it already (by @seq), else reads what it needs. */
    bool over_reads_pieces(GpuMemory &memory, uint64_t va, uint64_t len, std::vector<ReadPiece> &pieces, uint64_t &seq);
    /*
     * Of [@va, @va + @len) of @memory as it is (pending writes not waited for), what is not in @covered (ranges in
     * it, from 0; sorted here), into @to: the rest of @to is not set. False if one is past the end, or not mapped.
     */
    bool read_between(GpuMemory &memory, uint64_t va, uint8_t *to, uint64_t len,
                      std::vector<std::pair<uint64_t, uint64_t>> &covered);
    /*
     * Whether [@va, @va + @len) of @memory, as the GPU sees it, is all in what the newest pending write over
     * it reads (Renderer::draws_from_read: what the dispatch that wrote it had there): read @index of @ticket, from
     * @offset. The renderer can then draw from that before it lands. (Those before it there it had landed: its
     * dispatch read memory.) False too if the CPU changed some there that the work running now sees (cpu_changed).
     */
    bool read_over(GpuMemory &memory, uint64_t va, uint64_t len, uint64_t &ticket, size_t &index, uint64_t &offset);
    /*
     * The @len bytes at @va into @to if what is pending there changes none of them (Pending::stored): memory's, not
     * waited for. False if something may, or a target was drawn there.
     */
    bool read_unchanged(GpuMemory &memory, uint64_t va, void *to, uint64_t len);
    /* What defer_writes was told that the pending write of read @ticket may have changed; null if it is not pending. */
    const std::vector<std::pair<uint64_t, uint64_t>> *stored(uint64_t ticket) const;
    /* Whether the write that read @ticket of the renderer brings is still pending (else landed: the read given back). */
    bool read_pending(uint64_t ticket) const;
    /* Whether a pending write is in [@va, @va + @len) of @memory (reading it would wait for that). */
    bool writes_pending(const GpuMemory &memory, uint64_t va, uint64_t len) const;
    /* Storage of a window's bytes, done with (Core::upload_target took them): kept for others, or freed. */
    void recycle(std::vector<uint8_t> storage);
    /* Forget the targets in @memory, whose channel goes away. */
    void forget(GpuMemory &memory);
    /*
     * [@va, @va + @len) of address space @pdb is about to be unmapped or mapped to other memory: the targets
     * there go to memory through the mapping they have now, with the pending writes there, and are forgotten there
     * (as Ryujinx's texture cache on an unmap). Their memory has them: one drawn or sampled there again, or at any
     * address mapping it, is made from that.
     */
    void unmap(uint64_t pdb, uint64_t va, uint64_t len);
    /* (traces) Call @fn with each target's memory and the bytes it covers. */
    template <typename F> void for_each(F &&fn)
    {
        for (Entry &e : entries_) {
            fn(*e.memory, e.begin, e.end - e.begin);
        }
    }

    void on_access(GpuMemory &memory, uint64_t va, size_t len, bool is_write) override;

    /* SWVM_TARGET_LOG: the targets @textures are, on the line begun. */
    static void log_sampled(std::span<const TextureData> textures);

private:
    /*
     * Physical memory as runs (address, length), in the order of the addresses mapping them: what targets
     * and pending writes are, wherever they are mapped (as Ryujinx's MultiRange). A game may map the same memory at
     * several addresses and draw different targets there in turn: those are over one another as much as targets at
     * the same addresses.
     */
    using Runs = std::vector<std::pair<uint64_t, uint64_t>>;
    static bool overlap(const Runs &a, const Runs &b);
    /* The physical memory mapped at [@va, @va + @len) of @memory, unmapped pages left out. */
    static Runs runs_of(const GpuMemory &memory, uint64_t va, uint64_t len);
    /* A pending window's bytes among a target's: [begin, end) of the target's addresses, @from in the window. */
    struct Segment {
        uint64_t begin, end, from;
    };
    static bool aliased_segments(const Runs &window, uint64_t begin, uint64_t end,
                                 const std::vector<std::pair<uint64_t, uint64_t>> &own, const Runs &at,
                                 uint64_t begin_at, uint64_t end_at, std::vector<Segment> &out);

    /* The physical memory runs are within: looked at first, so that a search reads only those that may be there. */
    struct Bounds {
        uint64_t lo = ~0ull, hi = 0; /* (none: over nothing) */
        void add(const Runs &phys)
        {
            for (const auto &[pa, len] : phys) {
                lo = std::min(lo, pa);
                hi = std::max(hi, pa + len);
            }
        }
        bool meets(const Bounds &o) const { return lo < o.hi && o.lo < hi; }
    };
    /* Frames (frames_) a target was drawn in, or cleared in: the last, and how many in a row (8 frames apart at most). */
    struct Streak {
        uint64_t frame = 0;
        uint32_t frames = 0;
        void count(uint64_t now)
        {
            frames = frames && now - frame <= 8 ? frames + 1 : 1;
            frame = now;
        }
    };
    struct Entry {
        uint64_t id;
        GpuMemory *memory;
        Surface surface;
        uint32_t format;
        uint64_t begin, end; /* the bytes it covers */
        Runs phys; /* and the physical memory they are */
        /* Its own of them: slices of blocks deeper than a GOB lie between one another. */
        uint64_t bytes() const { return (end - begin) >> surface.block_depth_log2; }
        uint64_t first_pa = ~0ull; /* that of its first texel (surface.address): its key in at_ */
        /* The renderer has the contents of memory as of write_seq @seq. */
        bool synced = false;
        uint64_t seq = 0;
        /*
         * Synced from pending writes' reads (seq 0): the oldest one's ticket (0 if not), how many were over
         * it, and if memory showed between them, its write_seq then. See from_reads_pending.
         */
        uint64_t from_read = 0;
        size_t from_count = 0;
        uint64_t from_newest = 0; /* the newest one's order: none newer since (some land out of order) */
        bool from_memory = false;
        uint64_t from_seq = 0;
        bool dirty = false; /* the renderer's copy is newer */
        uint64_t last_use = 0;
        Streak drawn, cleared; /* redrawn's, mark_cleared's */
        bool streak_seeded = false; /* (seed_streak) */
        uint64_t draws = 0; /* mark_dirty's: drawn since its prefetch was read? */
        uint64_t seen_draws = 0; /* draws, as make_visible last looked at it (fewer: it is in drawn_) */
        /* Synced with nothing of memory's, as all of it is about to be written: once it is drawn (mark_dirty), it was. */
        bool whole = false;
        uint64_t read_at = 0; /* draws, once it is as the CPU will read it (CpuRead): read early then; 0 if not known */
        /* Under the host's guard: its GPU physical pages, in runs {pa, len}. */
        bool guarded = false;
        std::vector<std::pair<uint64_t, uint64_t>> guarded_pages;
    };

    /*
     * Targets dropped while the renderer reads them (write_back_async): written to memory, in the order
     * they were dropped, once anything touches their memory (the GPU, or the CPU through their guard), at a
     * flush, or when the read is done anyway. So dropping a target need not wait for the GPU.
     */
    struct Pending {
        uint64_t ticket = 0;
        std::vector<GpuMemory *> memories;
        std::vector<SurfaceWindow> windows;
        std::vector<std::pair<uint64_t, uint64_t>> ranges; /* each window's [begin, end) */
        std::vector<Runs> phys; /* and the physical memory each is */
        std::unique_ptr<bool[]> ok;
        size_t ok_room = 0; /* ok's room (new_pending: kept) */
        /*
         * Or a report (defer_report): at ranges[0], no windows. A long one with @payload: the payload, then the
         * count as 32 bits (ZPASS_PIXEL_CNT's, measured), else the count as 64.
         */
        bool report = false;
        bool buffers = false; /* storage buffers' writes (defer_writes): kept by the renderer once landed */
        uint64_t order = 0; /* add_pending's: of those made before it, lower */
        uint64_t timestamp = 0;
        std::optional<uint32_t> payload;
        std::vector<std::pair<uint64_t, uint64_t>> guarded_pages; /* the targets', or its own */
        /*
         * The ranges, by index, none of guarded_pages is for: of a target drawn since make_visible last looked, which may
         * be read back with others that were guarded. make_visible guards them, before the CPU may look.
         */
        std::vector<size_t> unguarded;
        /*
         * Per range of a storage buffers' write (none: empty): its bytes as the work read them (the writes before it
         * landed), where the CPU changed some between the submit and now. Only what the shaders changed of them lands
         * (store_changed).
         */
        std::vector<ReadBytes> before;
        /* All the work may have changed (defer_writes), of the ranges' address space; none: not known. */
        std::vector<std::pair<uint64_t, uint64_t>> stored;
        bool has_before(size_t i) const { return i < before.size() && !before[i].empty(); }
        /* Per window: read straight into memory (in_place_at), so not stored when complete. */
        std::vector<bool> in_place;
        /*
         * Per window, of a target's read: its surface, also of one read in place (no window then). That too
         * writes only the target's own words (Detiler: words of no pixel left alone), so pieces_in takes its runs.
         */
        std::vector<Surface> surfaces;
        /* So too: memory's write_seq before it was read into the window, or one of these (between_as_memory). */
        std::vector<uint64_t> seqs;
    };
    /*
     * Targets displaced by others drawn over their memory (acquire) while newer than it: not targets any more, but not
     * written to memory either, which is what a target drawn there next mostly makes needless (a frame's targets
     * share their memory). Each stays on the renderer under its id, so that nothing else gets its texture, and
     * guarded, until
     * - something looks at its memory or writes there, or it is to be unmapped (release_over and the others that
     *   call issue): then it becomes a pending write as if it had been one since it was displaced; or
     * - targets written whole (Entry::whole) since have had all its bytes: then nothing can see them (cover).
     * What the GPU wants of it may be a small part: then only the rows of blocks with that are issued, and the rest stays
     * held, as parts of their own in its place (cut_held).
     * Oldest first. Whatever becomes a pending write, or is written, over the memory of one of these comes after it: so
     * those of these over that are issued first, each after the older ones over it. A target not dirty has none over it.
     */
    struct Held {
        Entry e;
        /* The bytes no later target has had, as physical [begin, end), sorted, apart; once one is over it. */
        std::vector<std::pair<uint64_t, uint64_t>> left;
        bool counted = false; /* (left is known) */
        uint64_t origin = ~0ull; /* the first physical address of the target displaced (cpu_reads_), @e a part of it or all */
        /*
         * How many times it was cut (cut_held): parts share the target on the renderer. And what that takes there, all of
         * it, counted for one of its parts, 0 for the others (held_bytes_).
         */
        uint32_t cuts = 0;
        uint64_t bytes = 0;
        /*
         * Its read, made as it was displaced, if it is of a place that is waited for (cpu_reads_): its write once issued,
         * done by then or on its way. (Prefetch, whose target it was.)
         */
        std::unique_ptr<Pending> read;
    };
    std::vector<std::unique_ptr<Held>> held_; /* (behind pointers: taking the oldest out moves the others) */
    std::vector<Bounds> held_bounds_; /* (as pending_bounds_) */
    ChunkTable held_chunks_;
    uint64_t held_bytes_ = 0;
    bool issuing_ = false; /* issue's own accesses: of memory before those held after it */
    /* Whether @e, being displaced, is to be held; hold then does. (Asked once: it uses up one of CpuRead::ahead.) */
    bool may_hold(const Entry &e);
    void hold(size_t index);
    void index_held(const Held &h, int delta);
    /* Whether one is over physical @phys. */
    bool held_over(const Runs &phys) const;
    /* Those @hit marks, and the older ones over them: pending writes from now on, in their order. */
    void issue(std::vector<bool> hit);
    template <typename Hit> void issue_if(const Hit &hit); /* (of a Held) */
    /* Those over physical @phys, or their parts that are. */
    void release_over(const Runs &phys);
    /*
     * The one at @index, over @phys, made parts: the rows of blocks from the first to the last that @phys has some of, and
     * those before and after. Where the first of these is then; ~0 if nothing can see them any more (cover). As it was, at
     * @index, if it is not to be cut.
     */
    size_t cut_held(size_t index, const Runs &phys);
    /* @h, not in held_ any more: the renderer's target let go, unless a part of it is held yet (that has its bytes then). */
    void drop_held_target(const Held &h);
    /* Those over the targets of @list that are dirty, which are about to be written back. */
    void release_under(const std::vector<Entry *> &list);
    /* @e, all of its pixels just written: what it has of those held need not be written. */
    void cover(const Entry &e);
    /* The oldest issued, as far as the limits have it. */
    void limit_held();
    /* The bytes of 2D @e's pixels, as Held::left; false if some of it is not mapped. */
    bool pixel_bytes(const Entry &e, std::vector<std::pair<uint64_t, uint64_t>> &out);
    /* Of surfaces of a shape, pixel_bytes as offsets. */
    std::map<std::array<uint32_t, 6>, std::vector<std::pair<uint64_t, uint64_t>>> pixel_offsets_;
    /* The entry at @index, no longer in entries_. */
    Entry take(size_t index);
    static constexpr uint64_t kSeqUnknown = ~0ull, kSeqInPlace = ~0ull - 1;

    /* A window over all of @s, with storage from spare_ if it has some; recycle gives it back. */
    SurfaceWindow window_for(const Surface &s);
    void recycle(SurfaceWindow &window);

    /*
     * Whether the CPU has changed the @len bytes at @phys since the work was submitted: them as the work read them to
     * @before then (Pending::before), the first @earlier pending writes there landed.
     */
    bool changed_since_submit(const Runs &phys, uint64_t len, size_t earlier, ReadBytes &before);
    /* Only whether it has changed any there; noted in written_ then. */
    bool written_since_submit(const Runs &phys);
    /* (Physical) bytes found so, one of each picture looked at, until make_visible: not to look again for each copy. */
    std::vector<uint64_t> written_;
    /*
     * Whether the work running now sees others in range @i's bytes [@from, @to) of @p than @p's read has: ones the
     * CPU wrote after @p's work was submitted. The rest of the same submit does not see those (unless it had to wait
     * for a semaphore or syncpoint, and so sees memory as it is).
     */
    bool cpu_changed(const Pending &p, size_t i, uint64_t from, uint64_t to);
    /*
     * Of @data for @va, only the words not as @before: whole ones, as shaders store them (and as the CPU does: a mix
     * of both's bytes would be neither's).
     */
    void store_changed(GpuMemory &memory, const Runs &phys, uint64_t va, const uint8_t *data, const ReadBytes &before);
    /* The bytes at @phys as submitted, or as memory has them now. */
    bool read_runs(bool submitted, const Runs &phys, ReadBytes &out) const;
    /* The first @n pending writes, those over @phys and what must land before them: landed. False if none is there. */
    bool land_over(const Runs &phys, size_t n);
    /* (@anew: loaded even if it was before.) */
    bool sync(Entry &e, bool overwrite, bool anew = false);
    bool (*covers_)(void *) = nullptr; /* acquire_drawn's, while it runs */
    void *covers_ctx_ = nullptr;
    bool unloaded_ = false;
    bool load_between(SurfaceWindow &window, const Entry &e, const std::vector<Renderer::ReadPiece> &pieces);
    /*
     * Whether @e, not drawn since, has what memory will once the pending writes land: those it was synced
     * from are all still to land (so they go over anything written there meanwhile), no other is over it, and
     * memory between them is as it was. Not waiting for them, as write_seq would.
     */
    bool from_reads_pending(Entry &e);
    /*
     * Whether @e, not dirty, has what memory has or will have, by the commands alone: the same before and after its
     * write-back lands. (Not one synced from others' pending writes and memory between: once they land that is not
     * known.)
     */
    bool as_memory(Entry &e);
    /* The pending writes over @e: how many, the index of the oldest, and the newest's order. */
    size_t pending_over(const Entry &e, size_t &oldest, uint64_t *newest = nullptr) const;
    /* @p made pending (indexed, in order). */
    void add_pending(std::unique_ptr<Pending> p);
    /*
     * An empty Pending with @n ok, from those done before (their vectors' room kept: a dispatch's or draw's
     * write-back is a dozen allocations otherwise); drop_pending erases pending_[@index] and keeps it for that.
     */
    std::unique_ptr<Pending> new_pending(size_t n);
    void drop_pending(size_t index);
    std::vector<std::unique_ptr<Pending>> spare_pending_;
    ReadBytes seen_; /* cpu_changed's, its room kept */
    uint64_t pending_order_ = 0;
    void write_back(Entry &e);
    /* Of the targets over physical @phys, as a write there has them first (on_access). */
    void write_back_over(const Runs &phys);
    /* Of several, waiting for the renderer once. */
    void write_back(const std::vector<Entry *> &list);
    /* Of several, not waiting: they become a Pending, which takes over their guard. */
    void write_back_async(const std::vector<Entry *> &list);
    /*
     * Where the renderer can write @e's read straight into memory (@out's pieces, each in one span of GPU RAM:
     * Core::gpu_ram_pieces); false if it cannot, or a pending write the CPU stores (so landing after it) is over it.
     */
    bool in_place_at(const Entry &e, Renderer::ReadInPlace &out) const;
    /* Write pending_[0..last] to memory. */
    void complete(size_t last);
    /*
     * The pending writes @hit marks, and those before them over the same bytes (of physical memory: through
     * any address), indices from the first: they land in that order, the others as they are.
     */
    std::vector<size_t> landing(const std::vector<bool> &hit) const;
    /* Write those to memory. */
    void complete(const std::vector<size_t> &list);
    void complete_one(size_t index);
    bool done(const Pending &p);
    std::vector<std::pair<uint64_t, uint64_t>> guard_range(GpuMemory &memory, uint64_t begin, uint64_t end);
    void unguard_pages(std::vector<std::pair<uint64_t, uint64_t>> &pages);
    void guard(Entry &e);
    void unguard(Entry &e);
    void drop(size_t index);
    void evict();
    /*
     * The pieces of the pending writes in [@begin, @end); with @only (the surface there), only those in its own
     * bytes (a slice of blocks deeper than a GOB: its GOB runs), not the other slices' between them.
     */
    bool pieces_in(const GpuMemory *memory, uint64_t begin, uint64_t end, std::vector<Renderer::ReadPiece> &pieces,
                   const Surface *only = nullptr) const;
    bool between_as_memory(const Pending &p, size_t i) const;
    bool sync_over_reads(Entry &e);
    /* Of chunks_: which kChunk-byte chunks of physical memory targets are in, so that most accesses scan none. */
    void index(const Entry &e, int delta);
    bool may_overlap(const Runs &phys) const;
    /* Whether a target newer than memory is over physical @phys. */
    bool drawn_over(const Runs &phys) const;
    /*
     * Where entries are in entries_, by the physical address of their first texel (none overlap, so one at
     * most there, but for slices of the same 3D blocks) and by id: the lookups of each draw scan none. An entry
     * erased has the last one moved into its place.
     */
    std::unordered_multimap<uint64_t, size_t> at_;
    std::unordered_map<uint64_t, size_t> by_id_;
    /*
     * by_id_'s answers, by the id's low bits: a draw looks up each target it draws to and samples, one load here, three
     * dependent ones there. The last id placed or looked up has the slot, also one by_id_ does not have (no id is
     * used again).
     */
    static constexpr size_t kIdSlots = 512;
    struct IdSlot {
        uint64_t id = 0; /* (0: none) */
        size_t index = 0; /* (~0: not in entries_) */
    };
    mutable std::array<IdSlot, kIdSlots> id_slots_{};
    /* Where target @id is in entries_, ~0 if it is not. */
    size_t index_of(uint64_t id) const
    {
        if (!id) {
            return ~size_t(0);
        }
        IdSlot &s = id_slots_[id % kIdSlots];
        if (s.id != id) {
            const auto it = by_id_.find(id);
            s = { id, it != by_id_.end() ? it->second : ~size_t(0) };
        }
        return s.index;
    }
    /* Each entry's physical runs: their end and its id by their first byte, in order (over a range: no scan). */
    std::multimap<uint64_t, std::pair<uint64_t, uint64_t>> by_begin_;
    /*
     * Where to look from for all over physical @pa and on: the last one starting at or before it, as none overlap, but
     * slices of blocks deeper than a GOB, which lie between one another: from the first that may reach it.
     */
    std::multimap<uint64_t, std::pair<uint64_t, uint64_t>>::const_iterator first_near(uint64_t pa) const
    {
        auto it = by_begin_.upper_bound(pa);
        if (it != by_begin_.begin()) {
            --it;
        }
        while (it != by_begin_.begin() && std::prev(it)->first + longest_deep_ > pa) {
            --it;
        }
        return it;
    }
    uint64_t longest_deep_ = 0; /* the longest run any such slice had, since there was last none */
    size_t deep_ = 0; /* such slices' runs in it */
    uint64_t bytes_ = 0; /* of entries_ */
    void place(size_t i);
    void unplace(size_t i);
    /*
     * The entry whose first texel is in the physical memory @address of @memory has (by any address mapping
     * it); with @surface, only one of that layout there in the same physical memory (one of another, some other
     * texture over it).
     */
    Entry *entry_at(GpuMemory &memory, uint64_t address, const Surface *surface = nullptr);
    /*
     * Whether @e has every texel of @surface of @memory where memory has it (holds), in the same physical
     * memory: at the same addresses, or at others mapping it.
     */
    bool holds_at(const Entry &e, GpuMemory &memory, const Surface &surface);
    /*
     * If @surface, at @e's place, is of its layout and only wider, within the same GOBs: true, and the next target there
     * is as wide (drawn_width, noted_width).
     */
    bool note_width(const Entry &e, const Surface &surface);
    /*
     * @e, which the draw at hand uses, is narrower than @surface (note_width true): the draw is to be gathered again
     * (widen_outgrown). Once for a width: a target that stays narrow (its register's own width) would be found so each time.
     */
    void outgrow(const Entry &e, const Surface &surface);
    /* The physical address @address of @memory maps, ~0 if none. */
    static uint64_t physical(GpuMemory &memory, uint64_t address);

    Core &core_;
    std::vector<Entry> entries_;
    /* Counts by chunk (of physical memory, kChunkBits each). */
    using ChunkCounts = ChunkTable;
    /*
     * The tickets entries' from_read were given (by from_ticket, which returns it), until that write-back
     * completes (complete_one): one not here, no entry has.
     */
    std::unordered_set<uint64_t> from_tickets_;
    std::unordered_set<uint64_t> presented_pa_; /* first_pa of the targets shown */
    uint64_t presents_ = 0;
    /* The widest that was wanted of targets found too narrow (note_width), by place, GOBs across and texel size (width_key). */
    struct WantedWidth {
        uint32_t width = 0;
        uint32_t outgrown = 0; /* up to where a draw was gathered again for it (outgrow) */
    };
    std::unordered_map<uint64_t, WantedWidth> widths_;
    /* Frames shown: find_presented finding a target with any drawn (mark_dirty: marks_) since the last. */
    uint64_t frames_ = 0, marks_ = 0, frame_marks_ = 0;
    /*
     * The streaks of the targets there have been, by first_pa, format and size: a target dropped and made again goes
     * on with its own (some games make several in turn over the same memory each frame, as a chain of smaller ones).
     */
    using StreakKey = std::tuple<uint64_t, uint32_t, uint32_t, uint32_t>;
    std::map<StreakKey, std::pair<Streak, Streak>> streaks_;
    static StreakKey streak_key(const Entry &e) { return { e.first_pa, e.format, e.surface.width, e.surface.height }; }
    void seed_streak(Entry &e)
    {
        if (e.streak_seeded) {
            return;
        }
        e.streak_seeded = true;
        auto it = streaks_.find(streak_key(e));
        if (it != streaks_.end()) {
            e.drawn = it->second.first;
            e.cleared = it->second.second;
        }
    }
    void keep_streak(const Entry &e)
    {
        if (streaks_.size() > 1024) {
            streaks_.clear();
        }
        streaks_[streak_key(e)] = { e.drawn, e.cleared };
    }
    uint64_t from_ticket(uint64_t ticket)
    {
        from_tickets_.insert(ticket);
        return ticket;
    }
    ChunkCounts chunks_; /* entries in each chunk */
    ChunkCounts pending_chunks_; /* the same for pending_'s windows */
    void index_pending(const Pending &p, int delta);
    static bool in_chunks(const ChunkCounts &chunks, const Runs &phys);
    /*
     * The pending writes over physical @phys: whether all that are there are at the same addresses of @memory
     * (the byte offsets of one are those of the other), so that their bytes can be taken as pieces; not if some are
     * there through other addresses.
     */
    bool pending_same_place(const GpuMemory &memory, uint64_t begin, uint64_t end, const Runs &phys) const;
    uint64_t next_id_ = 1;
    const char *failure_ = "";
    uint64_t use_ = 0;
    uint64_t draw_use_ = 0; /* begin_draw's */
    bool displaced_ = false;
    std::vector<uint64_t> outgrown_; /* widen_outgrown's: ids, some dropped already */
    uint64_t changes_ = 0;
    /* A change (changes_ grows) over physical @phys (null: all), logged for changed_over. */
    void changed(const Runs *phys);
    void changed(const Entry &e) { changed(&e.phys); }
    /* (Its first kChangeRuns runs; with more, all of memory.) */
    static constexpr size_t kChangeRuns = 2;
    struct Change {
        bool all = true;
        uint32_t n = 0;
        std::array<std::pair<uint64_t, uint64_t>, kChangeRuns> runs{};
    };
    static constexpr size_t kChangeLog = 1024;
    std::array<Change, kChangeLog> change_log_{}; /* change n at n % kChangeLog */
    /*
     * Of each MiB of physical memory, changes_ after the last change over it (far ones by map), and after the
     * last over all of memory: changed_over's first answer, none since for memory none of them was over (also past
     * the log), else the log's.
     */
    static constexpr unsigned kChangeRegionShift = 20;
    static constexpr uint64_t kChangeRegions = uint64_t(1) << 16; /* (below 64 GiB) */
    std::vector<uint64_t> change_regions_ = std::vector<uint64_t>(kChangeRegions);
    std::unordered_map<uint64_t, uint64_t> far_change_regions_;
    uint64_t change_all_ = 0;
    std::vector<uint8_t> watched_regions_ = std::vector<uint8_t>(kChangeRegions); /* watch's, by MiB */
    std::unordered_set<uint64_t> far_watched_;
    uint64_t watched_changes_ = 0;
    bool busy_ = false; /* our own accesses */
    bool raw_ = false; /* our own accesses of memory as it is, pending writes or not */
    std::vector<std::unique_ptr<Pending>> pending_;
    /*
     * SWVM_TARGET_LOG: what asks for memory now ("reads" a texture, a buffer or an engine), and where; for the lines of
     * the writes that land for it. The first of those nested stands.
     */
    struct Asking {
        RenderTargetCache &cache;
        const bool set;
        Asking(RenderTargetCache &c, const char *by, uint64_t at = 0, uint64_t len = 0) : cache(c), set(!c.asked_by_)
        {
            if (set) {
                c.asked_by_ = by;
                c.asked_at_ = at;
                c.asked_len_ = len;
            }
        }
        ~Asking()
        {
            if (set) {
                cache.asked_by_ = nullptr;
            }
        }
    };
    const char *asked_by_ = nullptr;
    uint64_t asked_at_ = 0, asked_len_ = 0;
    const char *loaded_from_ = ""; /* sync's, for the log */
    void log_acquired(const Entry &e, bool overwrite) const;
    void log_pending(const char *what, const Pending &p) const;
    /*
     * Of each of pending_ (same index), all its ranges'.
     */
    std::vector<Bounds> pending_bounds_;
    static Bounds bounds_of(const Runs &phys)
    {
        Bounds b;
        b.add(phys);
        return b;
    }
    /*
     * The first of @all's from @k on, before @n, that meets @near (@n if none): four at a time, without a branch
     * for each, as most are apart, below or above it as it comes.
     */
    static size_t next_near(const std::vector<Bounds> &all, size_t k, size_t n, const Bounds &near)
    {
        for (; k + 4 <= n; k += 4) {
            uint32_t any = 0;
            for (size_t j = 0; j < 4; j++) {
                any |= uint32_t(all[k + j].lo < near.hi) & uint32_t(near.lo < all[k + j].hi);
            }
            if (any) {
                break;
            }
        }
        while (k < n && !all[k].meets(near)) {
            k++;
        }
        return k;
    }
    /* Each entry's, by its place in entries_ (place): acquire looks at those near only. */
    std::vector<Bounds> entry_bounds_;
    /* read_async's, kept with their room. */
    struct ReadScratch {
        std::vector<uint64_t> ids;
        std::vector<Surface> surfaces;
        std::vector<std::vector<uint8_t> *> raws;
        std::vector<std::vector<Renderer::ReadPiece>> pieces;
        std::vector<char> raw;
        std::vector<Renderer::ReadInPlace> in_place;
    } read_scratch_;
    /*
     * Targets the CPU has read (cpu_access_begin), by memory and first byte: read without waiting as soon as
     * the CPU may look at them (make_visible; or sooner: early_), a prefetch, so that its read finds them read, or
     * on their way, rather than starting that then and waiting for all the GPU was given since. For kCpuReads more
     * times after each read; at most kMaxCpuReads of them.
     * A held one that had to be waited for is noted too, and as many displaced there next are read at once (Held::read),
     * but held all the same: how fast the CPU looks decides what is read ahead, not what is held or written. Except of
     * surfaces with bytes between their pixels, which cannot be read ahead: so many of those are written at once. Where
     * only the core itself waited (on_access) no target still there is read ahead, just those displaced.
     */
    struct CpuRead {
        uint32_t left = 0; /* prefetches more */
        uint32_t ahead = 0; /* displaced ones more to read at once */
        uint64_t draws = 0; /* times drawn in the last period (make_visible to make_visible) it was drawn in */
        bool steady = false; /* and as often in the one before */
    };
    std::map<uint64_t, CpuRead> cpu_reads_; /* (by physical first byte) */
    /*
     * Those drawn as often now as in the last two periods (CpuRead::steady): prefetched at the next target acquired,
     * and the GPU given what is queued so far, not at make_visible after the rest of the frame: the CPU, waiting for a
     * small target drawn midway (a frame's exposure), would wait for all drawn after it too. Drawn again after all,
     * make_visible prefetches it again.
     */
    std::vector<uint64_t> early_; /* (ids) */
    /* The targets drawn since make_visible last looked, once each (ids): all it has to look at. */
    std::vector<uint64_t> drawn_;
    /* The GPU given work early that often in a period at most: a few batches of those the renderer has in flight. */
    static constexpr uint32_t kMaxEarlyStarts = 4;
    uint32_t early_starts_ = 0;
    void read_early();
    /* A target whose memory begins at physical @pa was waited for, by the CPU or the core itself. */
    void note_read(uint64_t pa, bool cpu);
    /* When to read @e early, by what is known of the targets there. */
    void expect_read(Entry &e);
    static constexpr uint32_t kCpuReads = 8;
    static constexpr size_t kMaxCpuReads = 256;
    /*
     * A target's prefetch, by id: what its write-back would be, not one yet. The target stays dirty and
     * guarded, so the CPU sees no more of it than without one, and when it looks, the prefetch is its write-back
     * if the target was not drawn since (@draws). Else it is dropped: never written to memory, which would show the
     * CPU the target as it was then, not as it is when it looks. Only of targets that cover all their bytes, so
     * that it has none of memory as it was then.
     */
    struct Prefetch {
        std::unique_ptr<Pending> read;
        uint64_t draws = 0;
    };
    std::map<uint64_t, Prefetch> prefetches_;
    std::vector<std::unique_ptr<Pending>> dropped_; /* prefetches dropped, until their reads are done */
    /* The renderer's reads of @list (dirty) as a pending write; @keep: not written back (as a prefetch). */
    std::unique_ptr<Pending> read_async(const std::vector<Entry *> &list, bool keep);
    void prefetch(Entry &e);
    /* Prefetches of @e as it now is, if any: taken (to be its pending write), else null; stale ones dropped. */
    std::unique_ptr<Pending> take_prefetch(const Entry &e);
    void drop_prefetches();
    /*
     * write_back_async of targets that stay (their prefetches, if of them as they are): synced from those
     * writes (complete then has them synced).
     */
    void write_back_kept(const std::vector<Entry *> &list);
    /*
     * Windows' storage by size, for window_for: of the size asked, as growing one zeroes what it adds. Ordered:
     * recycle makes room by count from the smallest.
     */
    std::map<size_t, std::vector<std::vector<uint8_t>>> spare_;
    size_t spare_count_ = 0, spare_bytes_ = 0;
    bool completing_ = false;
};

} // namespace tegra_gpu
