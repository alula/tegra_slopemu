/*
 * Tegra X1 GM20B GPU core: Apple Silicon UMA buffer management.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <deque>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
using id = void *;
#endif

namespace tegra_gpu::metal {

struct UmaSlice {
    id<MTLBuffer> buffer = nil;
    size_t offset = 0;
    size_t size = 0;
    bool owned = false; /* true if created by wrap_no_copy and should be released after use */
    size_t chunk = SIZE_MAX; /* the chunk it was carved from, or SIZE_MAX */
};

/*
 * Manages Metal buffers on Apple Silicon UMA:
 * - Contiguous page-aligned guest RAM ranges are wrapped zero-copy via
 *   newBufferWithBytesNoCopy (MTLResourceStorageModeShared).
 * - Other allocations use reusable MTLResourceStorageModeShared staging buffers
 *   to avoid per-draw allocations and driver staging copies.
 * - Small staged slices are carved from a few large chunks, each reused
 *   once all its slices are released (their command buffers have run): a draw
 *   stages several, and making a Metal buffer for each was a fifth of the time.
 */
class UmaBufferPool {
public:
    explicit UmaBufferPool(id<MTLDevice> device);
    ~UmaBufferPool();

    UmaBufferPool(const UmaBufferPool &) = delete;
    UmaBufferPool &operator=(const UmaBufferPool &) = delete;

    /* Always copy into a pooled MTLResourceStorageModeShared buffer (safe across batched draws). */
    UmaSlice stage_shared(const void *host_ptr, size_t size);
    /* As stage_shared, of @padded bytes: @size from @host_ptr, then zeros. */
    UmaSlice stage_padded(const void *host_ptr, size_t size, size_t padded);
    /* As stage_shared, its @size bytes not set: for a caller that sets all of them (on the GPU). */
    UmaSlice stage_unset(size_t size);

    /* Allocate a shared buffer of at least @size bytes (rounded up to 256B). */
    id<MTLBuffer> acquire_shared(size_t size);

    /* Return a shared buffer to the reusable pool. */
    void recycle(id<MTLBuffer> buffer);

    /* Release a slice obtained from stage_* (recycles or releases). */
    void release_slice(UmaSlice &slice);

private:
    struct Chunk {
        id<MTLBuffer> buffer = nil;
        size_t used = 0;
        size_t live = 0; /* slices not yet released */
    };
    UmaSlice carve(const void *host_ptr, size_t size, size_t padded = 0, bool set = true);

    id<MTLDevice> device_ = nil;
    /* A buffer not in use, and when it was given back (gives_): the longest unused is let go for another. */
    using Idle = std::pair<id<MTLBuffer>, uint64_t>;
    uint64_t gives_ = 0;
    std::vector<Idle> free_buffers_;
    /*
     * Small buffers by size (in 256 bytes): a race takes hundreds a frame (visibility results), which the
     * few above, mostly large, could not keep.
     */
    std::array<std::vector<id<MTLBuffer>>, 16> small_buffers_;
    /* Larger ones of 2^n bytes, by n (acquire_shared), and their bytes. */
    std::array<std::deque<Idle>, 23> classed_buffers_; /* each in the order given back */
    size_t classed_bytes_ = 0;
    std::vector<Chunk> chunks_;
    size_t current_ = SIZE_MAX;
};

} // namespace tegra_gpu::metal
