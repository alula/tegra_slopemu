/*
 * Tegra X1 GM20B GPU core: Apple Silicon UMA buffer management.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstddef>
#include <cstdint>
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
};

/*
 * Manages Metal buffers on Apple Silicon UMA:
 * - Contiguous page-aligned guest RAM ranges are wrapped zero-copy via
 *   newBufferWithBytesNoCopy (MTLResourceStorageModeShared).
 * - Other allocations use reusable MTLResourceStorageModeShared staging buffers
 *   to avoid per-draw allocations and driver staging copies.
 */
class UmaBufferPool {
public:
    explicit UmaBufferPool(id<MTLDevice> device);
    ~UmaBufferPool();

    UmaBufferPool(const UmaBufferPool &) = delete;
    UmaBufferPool &operator=(const UmaBufferPool &) = delete;

    /*
     * Wrap [host_ptr, host_ptr + size) zero-copy if possible (only safe when
     * @host_ptr stays alive until the GPU finishes reading it).
     */
    UmaSlice wrap_or_stage(const void *host_ptr, size_t size);

    /* Always copy into a pooled MTLResourceStorageModeShared buffer (safe across batched draws). */
    UmaSlice stage_shared(const void *host_ptr, size_t size);

    /* Allocate a shared buffer of at least @size bytes (rounded up to 256B). */
    id<MTLBuffer> acquire_shared(size_t size);

    /* Return a shared buffer to the reusable pool. */
    void recycle(id<MTLBuffer> buffer);

    /* Release a slice obtained from wrap_or_stage (recycles or releases). */
    void release_slice(UmaSlice &slice);

private:
    id<MTLDevice> device_ = nil;
    std::vector<id<MTLBuffer>> free_buffers_;
};

} // namespace tegra_gpu::metal
