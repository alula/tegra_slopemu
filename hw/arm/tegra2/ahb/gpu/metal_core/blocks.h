/*
 * Tegra X1 GM20B GPU core: memory for what is read from the guest's.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

namespace tegra_gpu {

/*
 * At least @size bytes, uninitialized; given back with the same @size, on any thread. Large ones are kept for the next
 * taker: fresh from the system each time, their pages' first touches took longer than reading guest memory into them.
 */
void *take_block(size_t size);
void give_block(void *block, size_t size);

/* A vector's allocator of such blocks, its elements left uninitialized: for bytes that are read over at once. */
template <typename T> struct BlockAllocator {
    using value_type = T;
    BlockAllocator() = default;
    template <typename U> BlockAllocator(const BlockAllocator<U> &) {}
    T *allocate(size_t n) { return static_cast<T *>(take_block(n * sizeof(T))); }
    void deallocate(T *p, size_t n) { give_block(p, n * sizeof(T)); }
    template <typename U> void construct(U *p) { ::new (static_cast<void *>(p)) U; }
    template <typename U, typename... Args> void construct(U *p, Args &&...args)
    {
        ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
    }
    bool operator==(const BlockAllocator &) const { return true; }
};
using ReadBytes = std::vector<uint8_t, BlockAllocator<uint8_t>>;

} // namespace tegra_gpu
