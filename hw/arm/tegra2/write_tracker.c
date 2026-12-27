/*
 * Writes to Tegra DRAM, for device models that keep copies of memory.
 *
 * QEMU's VGA dirty log tells which pages were written since it was last
 * cleared. Since several devices look at the same pages, the log is
 * folded into a write sequence number per page, which each of them can
 * compare against what it saw before.
 *
 * This work is licensed under the GNU GPL license version 2 or later.
 */

#include "qemu/osdep.h"
#include "qemu/lockable.h"
#include "qemu/rcu.h"
#include "qemu/thread.h"
#include "exec/ram_addr.h"
#include "write_tracker.h"

/*
 * The dirty log is cleared by whole words of its bitmap, whatever the range
 * asked for. DRAM starts at a multiple of this (find_ram_offset()).
 */
#define DIRTY_LOG_ALIGN ((hwaddr)BITS_PER_LONG << TARGET_PAGE_BITS)

static struct {
    QemuMutex lock;
    MemoryRegion *dram;
    uint64_t *page_seq;
    uint64_t seq;
} tracker;

void tegra_write_tracker_init(MemoryRegion *dram)
{
    qemu_mutex_init(&tracker.lock);
    tracker.dram = dram;
    tracker.page_seq = g_new0(uint64_t, memory_region_size(dram) >> TARGET_PAGE_BITS);
    memory_region_set_log(dram, true, DIRTY_MEMORY_VGA);
}

/* Bytes [offset, offset + len) of DRAM; called with the lock held. */
static uint64_t tegra_dram_write_seq(hwaddr offset, hwaddr len)
{
    ram_addr_t base = memory_region_get_ram_addr(tracker.dram);
    uint64_t first = offset >> TARGET_PAGE_BITS;
    uint64_t last = (offset + len - 1) >> TARGET_PAGE_BITS;
    uint64_t seq = 0;

    if (cpu_physical_memory_get_dirty(base + offset, len, DIRTY_MEMORY_VGA)) {
        hwaddr start = QEMU_ALIGN_DOWN(offset, DIRTY_LOG_ALIGN);
        hwaddr end = MIN(QEMU_ALIGN_UP(offset + len, DIRTY_LOG_ALIGN),
                         memory_region_size(tracker.dram));
        g_autofree DirtyBitmapSnapshot *snap =
            cpu_physical_memory_snapshot_and_clear_dirty(tracker.dram, start, end - start,
                                                         DIRTY_MEMORY_VGA);
        uint64_t next = ++tracker.seq;

        /* Also the pages around the range: their writes are not in the log any more. */
        for (uint64_t page = start >> TARGET_PAGE_BITS; page < end >> TARGET_PAGE_BITS; page++) {
            if (cpu_physical_memory_snapshot_get_dirty(snap,
                    base + (page << TARGET_PAGE_BITS), TARGET_PAGE_SIZE)) {
                tracker.page_seq[page] = next;
            }
        }
    }
    for (uint64_t page = first; page <= last; page++) {
        seq = MAX(seq, tracker.page_seq[page]);
    }
    return seq;
}

uint64_t tegra_write_seq(AddressSpace *as, hwaddr addr, hwaddr len)
{
    uint64_t seq = 0;
    hwaddr run_start = 0, run_len = 0;

    if (!tracker.dram) {
        return qatomic_fetch_inc(&tracker.seq) + 1;
    }
    RCU_READ_LOCK_GUARD();
    QEMU_LOCK_GUARD(&tracker.lock);
    /*
     * Clearing the dirty log resets the TLBs of every vCPU whatever the
     * length, and an IOMMU translates a page at a time: look at physically
     * contiguous runs as a whole.
     */
    while (len) {
        hwaddr xlat, plen = len;
        MemoryRegion *mr = address_space_translate(as, addr, &xlat, &plen, false,
                                                   MEMTXATTRS_UNSPECIFIED);

        if (mr != tracker.dram || plen == 0) {
            return ++tracker.seq;
        }
        if (run_len && xlat == run_start + run_len) {
            run_len += plen;
        } else {
            if (run_len) {
                seq = MAX(seq, tegra_dram_write_seq(run_start, run_len));
            }
            run_start = xlat;
            run_len = plen;
        }
        addr += plen;
        len -= plen;
    }
    if (run_len) {
        seq = MAX(seq, tegra_dram_write_seq(run_start, run_len));
    }
    return seq;
}
