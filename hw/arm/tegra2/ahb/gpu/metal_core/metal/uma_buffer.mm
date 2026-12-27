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
constexpr size_t kSmallBuffer = 4096; /* and smaller: by size */
constexpr size_t kMaxSmallBuffers = 1024; /* of each */
/*
 * Larger, up to kMaxClassed: by power of two (allocations rounded up to one), those last used kept, as many as
 * stay within kClassedBudget (those of sizes no longer asked for go first). A field with many storage buffers took
 * hundreds of tens of KB a frame, beyond the kMaxPooledBuffers: each allocated and freed again (~4% of the GPU
 * thread).
 */
constexpr size_t kMaxClassed = 4 << 20;
constexpr size_t kClassedBudget = 256 << 20;
constexpr size_t kChunkSize = 4 << 20;
constexpr size_t kMaxCarved = 1 << 20; /* larger slices get buffers of their own */
constexpr size_t kSliceAlign = 256;

} // namespace

UmaBufferPool::UmaBufferPool(id<MTLDevice> device) : device_([device retain]) {}

UmaBufferPool::~UmaBufferPool()
{
    for (const Idle &idle : free_buffers_) {
        [idle.first release];
    }
    free_buffers_.clear();
    for (auto &list : small_buffers_) {
        for (id<MTLBuffer> buf : list) {
            [buf release];
        }
    }
    for (auto &list : classed_buffers_) {
        for (const Idle &idle : list) {
            [idle.first release];
        }
    }
    for (Chunk &c : chunks_) {
        [c.buffer release];
    }
    [device_ release];
}

UmaSlice UmaBufferPool::carve(const void *host_ptr, size_t size, size_t padded, bool set)
{
    UmaSlice slice{};
    const size_t data = size;
    size = std::max(size, padded);
    size_t offset = current_ < chunks_.size() ? align_up(chunks_[current_].used, kSliceAlign) : kChunkSize;
    if (offset + size > kChunkSize) {
        /* A chunk none of whose slices is still in use, else a new one. */
        current_ = SIZE_MAX;
        for (size_t i = 0; i < chunks_.size() && current_ == SIZE_MAX; i++) {
            if (chunks_[i].live == 0) {
                current_ = i;
            }
        }
        if (current_ == SIZE_MAX) {
            id<MTLBuffer> buf = [device_ newBufferWithLength:kChunkSize options:MTLResourceStorageModeShared];
            if (!buf) {
                return slice;
            }
            chunks_.push_back({ buf, 0, 0 });
            current_ = chunks_.size() - 1;
        }
        chunks_[current_].used = 0;
        offset = 0;
    }
    Chunk &c = chunks_[current_];
    uint8_t *dst = static_cast<uint8_t *>([c.buffer contents]) + offset;
    if (data && set) {
        std::memcpy(dst, host_ptr, data);
    }
    if (set) {
        std::memset(dst + data, 0, size - data);
    }
    c.used = offset + size;
    c.live++;
    slice.buffer = c.buffer;
    slice.offset = offset;
    slice.size = size;
    slice.chunk = current_;
    return slice;
}

UmaSlice UmaBufferPool::stage_shared(const void *host_ptr, size_t size)
{
    UmaSlice slice{};
    if (!host_ptr || size == 0) {
        return slice;
    }
    if (size <= kMaxCarved) {
        return carve(host_ptr, size);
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

UmaSlice UmaBufferPool::stage_unset(size_t size)
{
    UmaSlice slice{};
    if (size == 0) {
        return slice;
    }
    if (size <= kMaxCarved) {
        return carve(nullptr, size, 0, false);
    }
    if (id<MTLBuffer> buf = acquire_shared(size)) {
        slice.buffer = buf;
        slice.offset = 0;
        slice.size = size;
        slice.owned = false;
    }
    return slice;
}

UmaSlice UmaBufferPool::stage_padded(const void *host_ptr, size_t size, size_t padded)
{
    if (padded <= size) {
        return stage_shared(host_ptr, size);
    }
    if (padded <= kMaxCarved) {
        return carve(host_ptr, size, padded);
    }
    UmaSlice slice{};
    id<MTLBuffer> buf = acquire_shared(padded);
    if (buf) {
        if (size) {
            std::memcpy([buf contents], host_ptr, size);
        }
        std::memset(static_cast<uint8_t *>([buf contents]) + size, 0, padded - size);
        slice.buffer = buf;
        slice.offset = 0;
        slice.size = padded;
        slice.owned = false;
    }
    return slice;
}

id<MTLBuffer> UmaBufferPool::acquire_shared(size_t size)
{
    const size_t alloc_size = std::max<size_t>(align_up(size, 256), 256);
    if (alloc_size <= kSmallBuffer) {
        auto &list = small_buffers_[alloc_size / 256 - 1];
        if (!list.empty()) {
            id<MTLBuffer> buf = list.back();
            list.pop_back();
            return buf;
        }
        return [device_ newBufferWithLength:alloc_size options:MTLResourceStorageModeShared];
    }
    if (alloc_size <= kMaxClassed) {
        const unsigned cls = 64 - __builtin_clzll(alloc_size - 1);
        auto &list = classed_buffers_[cls];
        if (!list.empty()) {
            id<MTLBuffer> buf = list.back().first;
            list.pop_back();
            classed_bytes_ -= size_t(1) << cls;
            return buf;
        }
        return [device_ newBufferWithLength:size_t(1) << cls options:MTLResourceStorageModeShared];
    }
    size_t best_idx = free_buffers_.size();
    size_t best_len = SIZE_MAX;

    for (size_t i = 0; i < free_buffers_.size(); i++) {
        const size_t len = [free_buffers_[i].first length];
        if (len >= alloc_size && len < best_len && len <= alloc_size * 4) {
            best_len = len;
            best_idx = i;
        }
    }
    if (best_idx < free_buffers_.size()) {
        id<MTLBuffer> buf = free_buffers_[best_idx].first;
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
    const size_t len = [buffer length];
    if (len <= kSmallBuffer && len % 256 == 0) {
        auto &list = small_buffers_[len / 256 - 1];
        if (list.size() < kMaxSmallBuffers) {
            list.push_back(buffer);
        } else {
            [buffer release];
        }
    } else if (len <= kMaxClassed && !(len & (len - 1))) {
        classed_buffers_[__builtin_ctzll(len)].push_back({ buffer, ++gives_ });
        classed_bytes_ += len;
        while (classed_bytes_ > kClassedBudget) {
            std::deque<Idle> *oldest = nullptr;
            for (auto &list : classed_buffers_) {
                if (!list.empty() && (!oldest || list.front().second < oldest->front().second)) {
                    oldest = &list;
                }
            }
            id<MTLBuffer> buf = oldest->front().first;
            oldest->pop_front();
            classed_bytes_ -= [buf length];
            [buf release];
        }
    } else if (len <= kMaxClassed) {
        [buffer release]; /* (not made here, of its data's own size: none asks for that, and it is no large one) */
    } else {
        if (free_buffers_.size() >= kMaxPooledBuffers) {
            auto oldest = std::min_element(free_buffers_.begin(), free_buffers_.end(),
                                           [](const Idle &a, const Idle &b) { return a.second < b.second; });
            [oldest->first release];
            *oldest = free_buffers_.back();
            free_buffers_.pop_back();
        }
        free_buffers_.push_back({ buffer, ++gives_ });
    }
}

void UmaBufferPool::release_slice(UmaSlice &slice)
{
    if (!slice.buffer) {
        return;
    }
    if (slice.chunk < chunks_.size()) {
        chunks_[slice.chunk].live--;
    } else if (slice.owned) {
        [slice.buffer release];
    } else {
        recycle(slice.buffer);
    }
    slice = {};
}

} // namespace tegra_gpu::metal
