/*
 * Writes to Tegra DRAM, for device models that keep copies of memory.
 *
 * This work is licensed under the GNU GPL license version 2 or later.
 */

#ifndef TEGRA_WRITE_TRACKER_H
#define TEGRA_WRITE_TRACKER_H

#include "exec/memory.h"

/* Start logging writes to @dram, the RAM region DRAM is. */
void tegra_write_tracker_init(MemoryRegion *dram);

/*
 * A number that grows whenever [@addr, @addr + @len) of @as is written, by
 * a CPU or by DMA: the range changed since a previous call if the result
 * is larger. Memory other than DRAM always counts as changed. Callable
 * from any thread.
 */
uint64_t tegra_write_seq(AddressSpace *as, hwaddr addr, hwaddr len);

#endif
