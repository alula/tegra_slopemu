/*
 * Tegra X1 GM20B GPU core: memory for what is read from the guest's.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "blocks.h"

#include <bit>
#include <mutex>

namespace tegra_gpu {

namespace {

/* Kept by size, a power of two: 32 KiB (smaller ones malloc keeps itself) to 16 MiB. */
constexpr size_t kSmallest = 15, kLargest = 24;
/* What all those kept take at most: beyond it, those given back longest ago make room. */
constexpr size_t kMostKept = 32u << 20;

/* A kept block's first bytes. */
struct Kept {
    Kept *older, *newer;
    uint64_t given; /* (gives before it) */
};

/* Those of a size, the one given back last first: it is taken first, being the likeliest in the caches. */
struct Size {
    Kept *newest, *oldest;
};

[[clang::no_destroy]] std::mutex mutex; /* (threads still take and give as the process exits) */
Size kept[kLargest + 1];
uint64_t gives;
size_t kept_bytes;

/* The power of two of a block for @size bytes; 0 for one that is not kept. */
size_t power_of(size_t size)
{
    const size_t power = size <= size_t(1) << kSmallest ? kSmallest : size_t(std::bit_width(size - 1));
    return size > (size_t(1) << kSmallest) / 2 && power <= kLargest ? power : 0;
}

/* The block of all given back longest ago, no longer kept. */
Kept *forget_oldest()
{
    size_t of = 0;
    for (size_t power = kSmallest; power <= kLargest; power++) {
        if (kept[power].oldest && (!of || kept[power].oldest->given < kept[of].oldest->given)) {
            of = power;
        }
    }
    Kept *block = kept[of].oldest;
    kept[of].oldest = block->newer;
    (block->newer ? block->newer->older : kept[of].newest) = nullptr;
    kept_bytes -= size_t(1) << of;
    return block;
}

} // namespace

void *take_block(size_t size)
{
    const size_t power = power_of(size);
    if (!power) {
        return ::operator new(size);
    }
    {
        std::lock_guard lock(mutex);
        if (Kept *block = kept[power].newest) {
            kept[power].newest = block->older;
            (block->older ? block->older->newer : kept[power].oldest) = nullptr;
            kept_bytes -= size_t(1) << power;
            return block;
        }
    }
    return ::operator new(size_t(1) << power);
}

void give_block(void *block, size_t size)
{
    const size_t power = power_of(size);
    if (!power) {
        ::operator delete(block);
        return;
    }
    Kept *freed = nullptr; /* (chained by @older; returned to the system without the lock) */
    {
        std::lock_guard lock(mutex);
        while (kept_bytes + (size_t(1) << power) > kMostKept) {
            Kept *oldest = forget_oldest();
            oldest->older = freed;
            freed = oldest;
        }
        Size &same = kept[power];
        Kept *k = new (block) Kept{ same.newest, nullptr, gives++ };
        (same.newest ? same.newest->newer : same.oldest) = k;
        same.newest = k;
        kept_bytes += size_t(1) << power;
    }
    while (freed) {
        ::operator delete(std::exchange(freed, freed->older));
    }
}

} // namespace tegra_gpu
