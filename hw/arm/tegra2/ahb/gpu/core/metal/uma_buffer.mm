/*
 * Tegra X1 GM20B GPU core: Apple Silicon UMA buffer management.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "uma_buffer.h"

#include <algorithm>
#include <cstring>
#include <mach/vm_page_size.h>

namespace tegra_gpu::metal {

namespace {

size_t align_up(size_t v, size_t a)
{
    return (v + a - 1) & ~(a - 1);
}

constexpr size_t kMaxPooledBuffers = 32;

} // namespace

UmaBufferPool::UmaBufferPool(id<MTLDevice> device) : device_([device retain]) {}

UmaBufferPool::~UmaBufferPool()
{
    for (id<MTLBuffer> buf : free_buffers_) {
        [buf release];
    }
    free_buffers_.clear();
    [device_ release];
}

UmaSlice UmaBufferPool::wrap_or_stage(const void *host_ptr, size_t size)
{
    UmaSlice slice{};
    if (!host_ptr || size == 0) {
        return slice;
    }

    const size_t page = vm_page_size;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    const uintptr_t aligned_addr = addr & ~(page - 1);
    const size_t sub_offset = addr - aligned_addr;
    const size_t aligned_len = align_up(sub_offset + size, page);

    /*
     * Only wrap no-copy when the pointer is already page-aligned and sized to
     * a multiple of page size (safe against reading past unmapped tail pages).
     */
    if (sub_offset == 0 && (size & (page - 1)) == 0) {
        id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:reinterpret_cast<void *>(aligned_addr)
                                                       length:aligned_len
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        if (buf) {
            slice.buffer = buf;
            slice.offset = 0;
            slice.size = size;
            slice.owned = true;
            return slice;
        }
    }

    return stage_shared(host_ptr, size);
}

UmaSlice UmaBufferPool::stage_shared(const void *host_ptr, size_t size)
{
    UmaSlice slice{};
    if (!host_ptr || size == 0) {
        return slice;
    }
    id<MTLBuffer> buf = acquire_shared(size);
    if (buf) {
        std::memcpy([buf contents], host_ptr, size);
        slice.buffer = buf;
        slice.offset = 0;
        slice.size = size;
        slice.owned = false;
    }
    return slice;
}

id<MTLBuffer> UmaBufferPool::acquire_shared(size_t size)
{
    const size_t alloc_size = std::max<size_t>(align_up(size, 256), 256);
    size_t best_idx = free_buffers_.size();
    size_t best_len = SIZE_MAX;

    for (size_t i = 0; i < free_buffers_.size(); i++) {
        const size_t len = [free_buffers_[i] length];
        if (len >= alloc_size && len < best_len && len <= alloc_size * 4) {
            best_len = len;
            best_idx = i;
        }
    }
    if (best_idx < free_buffers_.size()) {
        id<MTLBuffer> buf = free_buffers_[best_idx];
        free_buffers_[best_idx] = free_buffers_.back();
        free_buffers_.pop_back();
        return buf;
    }
    return [device_ newBufferWithLength:alloc_size options:MTLResourceStorageModeShared];
}

void UmaBufferPool::recycle(id<MTLBuffer> buffer)
{
    if (!buffer) {
        return;
    }
    if (free_buffers_.size() < kMaxPooledBuffers) {
        free_buffers_.push_back(buffer);
    } else {
        [buffer release];
    }
}

void UmaBufferPool::release_slice(UmaSlice &slice)
{
    if (!slice.buffer) {
        return;
    }
    if (slice.owned) {
        [slice.buffer release];
    } else {
        recycle(slice.buffer);
    }
    slice = {};
}

} // namespace tegra_gpu::metal
