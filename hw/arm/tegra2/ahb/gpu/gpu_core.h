/*
 * Tegra X1 GM20B GPU core: command processing.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 *
 * C interface between the QEMU device (gpu.c) and the C++ core. Only
 * standard C types are used here, so that the core does not need any
 * QEMU headers.
 *
 * Two cores implement it, one of which is built: metal_core/, which
 * renders with Metal, and core/, with OpenGL. core/ only has the functions
 * gpu.c calls and ignores the optional host services.
 */

#ifndef TEGRA_GPU_CORE_H
#define TEGRA_GPU_CORE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * What ended a channel, a method the class refuses, as the graphics engine's registers then have it: the interrupt
 * (bit 20: a class error), the method (its byte address, the subchannel in bits 18:16), its data, the class.
 */
typedef struct TegraGpuChannelError {
    uint32_t interrupt, method, data_high, data, class_id;
} TegraGpuChannelError;

/* Services the QEMU device provides to the core. */
typedef struct TegraGpuHost {
    void *opaque;
    /* Access GPU physical memory. Returns true on success. */
    bool (*phys_read)(void *opaque, uint64_t addr, void *buf, uint64_t len);
    /* Without @buf, the memory was written already (through phys_ram_ptr): only marks it so. */
    bool (*phys_write)(void *opaque, uint64_t addr, const void *buf, uint64_t len);
    /*
     * If [addr, addr + len) lies in a single contiguous host RAM region,
     * returns the host pointer (for UMA zero-copy); otherwise NULL.
     */
    void *(*phys_ram_ptr)(void *opaque, uint64_t addr, uint64_t len, bool is_write);
    /*
     * A number that grows whenever [addr, addr + len) is written, by
     * anyone: it changed since a previous call if the result is larger.
     */
    uint64_t (*write_seq)(void *opaque, uint64_t addr, uint64_t len);
    void (*syncpt_incr)(void *opaque, uint32_t id);
    void (*log)(void *opaque, const char *msg);
    /*
     * Optional: translates the 4 KiB page of GPU virtual address @va
     * in address space @pdb to GPU physical, for a host that keeps its own
     * map of each address space instead of GMMU page tables. Returns false
     * if the page is unmapped. Without it the core walks the page tables.
     */
    bool (*translate)(void *opaque, uint64_t pdb, uint64_t va, uint64_t *pa, bool *writable);
    /*
     * Optional: @on, the CPU must not access [addr, addr + len)
     * without calling tegra_gpu_core_cpu_access first; else it may again.
     * Render targets are then written to memory only when the CPU looks at
     * them; without it, at every semaphore release and submission end.
     */
    void (*guard)(void *opaque, uint64_t addr, uint64_t len, bool on);
    /*
     * Optional: translate, also giving in @run how many bytes from
     * @va on are mapped contiguously in GPU physical memory (at least the
     * rest of the page), so that the core can keep larger pages in its TLB.
     */
    bool (*translate_run)(void *opaque, uint64_t pdb, uint64_t va, uint64_t *pa, bool *writable,
                          uint64_t *run);
    /*
     * Optional: the GPU timer now, as semaphore and query reports
     * carry it; without it, host nanoseconds.
     */
    uint64_t (*timestamp)(void *opaque);
    /*
     * Optional: a number that grows whenever a translation of any
     * address space may have changed. The core then keeps its translations
     * across submissions while it stays the same; without it, it drops them
     * at each submission.
     */
    uint64_t (*as_generation)(void *opaque);
    /*
     * Optional: whether syncpoint @id has reached @threshold. A channel
     * that waits for it (SYNCPOINT_B, tegra_gpu_core_wait_syncpt) holds its
     * work until the host, told by syncpt_wait, has it go on
     * (tegra_gpu_core_go_on). Without it, no channel does.
     */
    bool (*syncpt_reached)(void *opaque, uint32_t id, uint32_t threshold);
    void (*syncpt_wait)(void *opaque, uint32_t channel, uint32_t id, uint32_t threshold);
    /*
     * Optional, for tegra_gpu_core_hold_fence: syncpoint @id is to be at least @value, the work held before that
     * fence run.
     */
    void (*fence_reached)(void *opaque, uint32_t id, uint32_t value);
    /*
     * Optional: called between the GPFIFO entries of a submission (or of work held: tegra_gpu_core_resume),
     * where the host may call tegra_gpu_core_cpu_access_begin (for the CPU's
     * accesses to guarded memory that need not wait for its end).
     */
    void (*yield)(void *opaque);
    /*
     * Optional: a number that grows whenever write_seq of any range
     * may have changed. While it stays the same, the core takes the
     * write_seq it last had for a range instead of asking again.
     */
    uint64_t (*write_generation)(void *opaque);
    /*
     * Optional: the versions behind write_generation, for the core to
     * read itself, without a call (as Ryujinx's memory tracking handles).
     */
    const struct TegraGpuGenTable *gen_table;
    /*
     * Optional: phys_read as memory was when the work being run was
     * submitted: the CPU's writes since, before the work ran, left out (as a
     * GPU that runs the work as it comes sees it), the GPU's own in. What the
     * work reads goes through it but for semaphores (phys_read: as memory is).
     * phys_kept: the work is about to read [addr, addr + len) (the host then
     * watches the CPU's writes there, as through phys_read_submitted); whether
     * some of it is kept as it was, read so and not from phys_ram_ptr's
     * pointers. acquired_late: a semaphore acquire was
     * satisfied by a value written after the work was submitted (the CPU's
     * release): the rest of it reads memory as it is.
     */
    bool (*phys_read_submitted)(void *opaque, uint64_t addr, void *buf, uint64_t len);
    bool (*phys_kept)(void *opaque, uint64_t addr, uint64_t len);
    void (*acquired_late)(void *opaque);
    /*
     * Optional: what phys_read_submitted looks at first, for the core
     * to read a page itself, without a call, when it would be read as it is.
     */
    const struct TegraGpuSubmittedState *submitted_state;
    /*
     * Optional, with translate: the page kind (the PTE's KIND: 0x00 pitch, 0xfd pitch without swizzle, 0xff
     * unmapped, others block linear) of the page of @va in address space @pdb. Without it, pages a host translates
     * are pitch; walked page tables give their PTE's.
     */
    uint32_t (*page_kind)(void *opaque, uint64_t pdb, uint64_t va);
    /*
     * Optional: @channel ended by an error, as on the console. What it had left and is given from now on does not
     * run, its fences counted as reached, until it is closed (tegra_gpu_core_close_channel).
     */
    void (*channel_error)(void *opaque, uint32_t channel, const TegraGpuChannelError *error);
    /*
     * Optional, with acquired_late (not asked without it): a semaphore acquire was satisfied by the word at @addr.
     * Whether the CPU may have written it after the work was submitted without phys_read_submitted being able to
     * tell (the host did not watch it yet): the acquire then counts as late, unless the GPU's own last release
     * there satisfies it. The host watches the word from here on.
     */
    bool (*acquire_unseen)(void *opaque, uint64_t addr);
    /*
     * Optional: work that a channel held (for a semaphore or a syncpoint) goes on, during a submission or in
     * tegra_gpu_core_resume. Outside a submission it reads memory as it is.
     */
    void (*held_goes_on)(void *opaque);
} TegraGpuHost;

/*
 * phys_read_submitted reads [addr, addr + len), in one page of
 * @page_bytes, as memory is (phys_ram_ptr's) and with nothing to do first if
 * the page is outside [@base, @base + @pages * @page_bytes), or watched
 * already (@watched[page] nonzero) with no snapshot kept for the work run
 * (*@count zero, *@job all ones, or @kept[page] zero). Read atomically.
 */
typedef struct TegraGpuSubmittedState {
    const uint8_t *watched;
    const uint16_t *kept;
    const uint64_t *count, *job;
    uint64_t base, pages, page_bytes;
} TegraGpuSubmittedState;

/*
 * A version per block of physical memory, set (atomically) to
 * write_generation's value after a change there; @global likewise for all
 * memory. While neither grew for any block of a range, its write_seq stays
 * as it was. Two regions: page i of region r (@base[r], @size[r] bytes) is
 * in block (first_page[r] + i) >> block_pages_log2.
 */
typedef struct TegraGpuGenTable {
    const uint64_t *blocks;
    const uint64_t *global;
    uint64_t base[2], size[2], first_page[2];
    uint32_t page_shift, block_pages_log2;
    /* Optional: block b's group's newest (supers[b >> super_blocks_log2]), set with each of its blocks. */
    const uint64_t *supers;
    uint32_t super_blocks_log2;
} TegraGpuGenTable;

/* A channel: its id, address space and GPFIFO, from its instance block. */
typedef struct TegraGpuChannelDesc {
    uint32_t id;
    uint64_t pdb;           /* Page directory base, GPU physical */
    bool big_page_64k;      /* Big page size is 64 KiB instead of 128 KiB */
    /* For tegra_gpu_core_submit only. */
    uint64_t gpfifo_base;   /* GPU virtual address */
    uint32_t gpfifo_entries;
} TegraGpuChannelDesc;

typedef struct TegraGpuCore TegraGpuCore;

TegraGpuCore *tegra_gpu_core_new(const TegraGpuHost *host);
void tegra_gpu_core_free(TegraGpuCore *core);

/*
 * Create the host renderer (Metal, and its render thread unless
 * SWVM_RENDER_THREAD=0; or OpenGL). @drm_device selects a GPU by DRM node
 * path for OpenGL; NULL or "" picks one. Logs the renderer or the reason it is
 * unavailable; without it, draws are not executed.
 */
bool tegra_gpu_core_init_gl(TegraGpuCore *core, const char *drm_device);

/*
 * Host memory the renderer may use in place: [@base, @base + @size), page-aligned, where phys_ram_ptr's
 * pointers are. Render targets are then written back straight into it. Call once the renderer is up.
 */
void tegra_gpu_core_set_gpu_ram(TegraGpuCore *core, void *base, uint64_t size);

/* Write the MSL or GLSL of translated shaders to files in @dir; NULL disables. */
void tegra_gpu_core_set_shader_dump_dir(TegraGpuCore *core, const char *dir);
/*
 * The shader disk cache of address space @pdb (TegraGpuChannelDesc.pdb): the file @path, one per program as
 * the host likes (NULL: none). The first time a file is named, the pipelines it holds are made again, before this
 * returns; those made from then on for @pdb are added to it. Call on the thread that submits.
 */
void tegra_gpu_core_set_shader_cache(TegraGpuCore *core, uint64_t pdb, const char *path);

/* Log every method call, by class. */
void tegra_gpu_core_set_trace(TegraGpuCore *core, bool enable);

/*
 * The CPU is about to access GPU physical [addr, addr + len), which a guard
 * covers: write what the GPU drew there to memory and lift those guards.
 */
void tegra_gpu_core_cpu_access(TegraGpuCore *core, uint64_t addr, uint64_t len);

/*
 * [addr, addr + len) of address space @pdb (TegraGpuChannelDesc.pdb) is
 * about to be unmapped, or mapped to other memory: what the GPU drew there
 * goes to memory through the mapping it has now. Call before the change, as
 * the rest of the core, not while another thread is in it.
 */
void tegra_gpu_core_unmap(TegraGpuCore *core, uint64_t pdb, uint64_t addr, uint64_t len);

/*
 * tegra_gpu_core_cpu_access, if it need not wait for the GPU: returns
 * 0 once done. Else it starts what that would wait for and returns a token:
 * pass it to tegra_gpu_core_cpu_access_wait, then call this again.
 */
uint64_t tegra_gpu_core_cpu_access_begin(TegraGpuCore *core, uint64_t addr, uint64_t len);

/*
 * Waits for tegra_gpu_core_cpu_access_begin's @token, for @ns at most (0: as
 * long as it takes); whether it is done. Unlike the rest of the core, while
 * another thread is in it (as it runs a submit).
 */
bool tegra_gpu_core_cpu_access_wait(TegraGpuCore *core, uint64_t token, uint64_t ns);

/* Process GPFIFO entries [get, put) of a channel. */
void tegra_gpu_core_submit(TegraGpuCore *core, const TegraGpuChannelDesc *desc,
                           uint32_t get, uint32_t put);

/* Process @count GPFIFO entries of a channel (nvdrv's SubmitGpfifo passes them inline). */
void tegra_gpu_core_submit_entries(TegraGpuCore *core, const TegraGpuChannelDesc *desc,
                                   const uint64_t *entries, uint32_t count);

/*
 * tegra_gpu_core_submit_entries, with the words of entries [0, @prefetched) read when they were submitted
 * (@words, each entry's in turn), as the GPU's pushbuffer fetch reads them ahead of what it runs: the application
 * may write that memory again once it has submitted. The other entries are read when they run.
 */
void tegra_gpu_core_submit_prefetched(TegraGpuCore *core, const TegraGpuChannelDesc *desc, const uint64_t *entries,
                                      uint32_t count, const uint32_t *words, uint32_t prefetched);

/*
 * A channel waiting on a semaphore acquire not yet satisfied holds its work (as the GPU's stalls, for as long as it
 * takes) until a submission or this finds it so (by another channel's work, or the CPU's writes). Returns true while
 * one still waits, for the host to call it again a little later, and before the next submission.
 */
bool tegra_gpu_core_resume(TegraGpuCore *core);
/* All that waits goes on as if satisfied, syncpoint waits too: for a replay, where nothing else will satisfy it. */
void tegra_gpu_core_resume_unsatisfied(TegraGpuCore *core);
/* What is submitted to channel @desc from now on waits until syncpoint @id reaches @threshold. */
void tegra_gpu_core_wait_syncpt(TegraGpuCore *core, const TegraGpuChannelDesc *desc, uint32_t id, uint32_t threshold);
/*
 * The syncpoint that channel @id waits for (TegraGpuHost::syncpt_wait) has reached its value: the work held runs, up
 * to the next wait. Nothing if it has not, or the channel waits for none.
 */
void tegra_gpu_core_go_on(TegraGpuCore *core, uint32_t id);
/* Whether channel @id waits so (its work held). */
bool tegra_gpu_core_channel_waiting(TegraGpuCore *core, uint32_t id);
/*
 * The fence of what channel @channel was submitted last: false if the channel does not wait (the work has run: the
 * host's to reach now), else TegraGpuHost::fence_reached is called for it, in the order of the channel's work.
 */
bool tegra_gpu_core_hold_fence(TegraGpuCore *core, uint32_t channel, uint32_t id, uint32_t value);
/*
 * Channel @id is closed: its engines' state goes, and work it still holds is not run, its fences reached. The next channel with the id
 * starts as the hardware's do.
 */
void tegra_gpu_core_close_channel(TegraGpuCore *core, uint32_t id);

/*
 * Traces (gpu_trace.h): from now on, record the core's work to @path
 * from its current state. @regions: @count {pa, size} pairs, the host's
 * memory. Call between submissions.
 */
bool tegra_gpu_core_trace_start(TegraGpuCore *core, const char *path, const uint64_t *regions,
                                uint32_t count);
/* The host presented a buffer of @npages pages at @pages, as @present says. */
struct TegraGpuTracePresent;
void tegra_gpu_core_trace_present(TegraGpuCore *core, const struct TegraGpuTracePresent *present,
                                  const uint64_t *pages);
void tegra_gpu_core_trace_stop(TegraGpuCore *core);
/* Take the channels' state from a trace's TEGRA_GPU_TRACE_STATE record. */
/*
 * Showing frames: @fn gets the texture (an id<MTLTexture>, valid for the call: retain it to keep it) that
 * holds a frame tegra_gpu_core_present found, once the GPU has drawn it, with its transform and the display layer
 * it was presented to. Called on a Metal thread, or, for a frame drawn already, on the presenting one.
 */
typedef void (*TegraGpuPresenter)(void *ctx, void *texture, uint32_t transform, uint32_t layer);
void tegra_gpu_core_set_presenter(TegraGpuCore *core, TegraGpuPresenter fn, void *ctx);

/*
 * The frame in address space @pdb at @va (4 bytes a pixel: @pitch or block linear), cropped to @crop
 * {left, top, right, bottom} (empty: all of it), to the presenter as display layer @layer's (each layer's frames
 * stay valid while the others present: below TEGRA_GPU_PRESENT_LAYERS): false if no render target holds it (it was
 * not drawn by the GPU, or not in a format shown so), when the caller shows it from memory. Call between submissions.
 */
#define TEGRA_GPU_PRESENT_LAYERS 16
bool tegra_gpu_core_present(TegraGpuCore *core, uint64_t pdb, uint64_t va, uint32_t width, uint32_t height,
                            uint32_t pitch, bool block_linear, uint32_t block_height_log2, const int32_t crop[4],
                            uint32_t transform, uint32_t layer);
/*
 * As tegra_gpu_core_present, the whole frame to @fn (with @ctx) instead of the presenter, and not as a frame shown:
 * an engine's read of what the GPU drew (the VIC's). @layer as present's, its textures apart from the display's.
 */
bool tegra_gpu_core_capture(TegraGpuCore *core, uint64_t pdb, uint64_t va, uint32_t width, uint32_t height,
                            uint32_t pitch, bool block_linear, uint32_t block_height_log2, uint32_t layer,
                            TegraGpuPresenter fn, void *ctx);

bool tegra_gpu_core_load_state(TegraGpuCore *core, const void *data, uint64_t size);
/* The version of the trace replayed (TEGRA_GPU_TRACE_MAGIC's digit), before loading its state. */
void tegra_gpu_core_set_trace_version(TegraGpuCore *core, uint32_t version);

#ifdef __cplusplus
}
#endif

#endif
