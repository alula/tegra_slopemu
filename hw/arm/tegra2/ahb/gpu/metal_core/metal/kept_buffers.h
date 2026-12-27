/*
 * Tegra X1 GM20B GPU core: the Metal renderer's kept buffers as the engine's thread knows them (KeptNotices),
 * and those let go, for reuse (SpareBuffers).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "flat_map.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

class MetalRenderer;

/*
 * Kept buffers as the engine's thread knows them (kept(): kept ones only), its own: the renderer's thread tells it
 * of each change (publish_buffer, trim_buffers) through notices_, a ring with one writer and one reader, not
 * under a lock both take many times a draw. eng_head_: how far it took them (marker()).
 */
class KeptNotices {
public:
    /* The engine's thread: what it was told of kept buffer @key, its write_seq @seq and @size (0 if none). */
    bool kept(uint64_t key, uint64_t &seq, uint64_t &size) const;

    /* The engine's thread: how far it took the notices (ShaderResources::kept_marker). */
    uint64_t marker() const { return eng_head_; }

    /*
     * The renderer's thread: a notice of a kept buffer (@size not 0) or none of @key. False if the ring is full:
     * not given, and the engine forgets all it was told.
     */
    bool give(uint64_t key, uint64_t seq, uint64_t size);

    /* The renderer's thread: where the next notice goes, and whether the ring is full there. */
    uint64_t head() const { return notice_head_.load(std::memory_order_relaxed); }
    bool full(uint64_t head) const { return head - notice_tail_.load(std::memory_order_acquire) >= kNotices; }

    /* The renderer's thread: each notice, given or not (KeptBuffer::notice). */
    uint64_t made() const { return notices_made_; }

private:
    /* The engine's thread: notices_ given since it last looked, into eng_buf_ (all forgotten if some were not). */
    void take_notices() const;

    struct BufRes {
        uint64_t seq = 0, size = 0;
    };
    struct BufNotice {
        uint64_t key, seq, size; /* size 0: not kept */
    };
    static constexpr size_t kNotices = 8192;
    std::unique_ptr<BufNotice[]> notices_ = std::make_unique<BufNotice[]>(kNotices);
    alignas(64) std::atomic<uint64_t> notice_head_{ 0 }; /* the renderer's */
    mutable std::atomic<bool> notice_overflow_{ false };
    alignas(64) mutable std::atomic<uint64_t> notice_tail_{ 0 }; /* the engine's */
    mutable FlatMap<BufRes> eng_buf_;
    mutable uint64_t eng_head_ = 0;
    alignas(64) uint64_t notices_made_ = 0; /* the renderer's: each notice, given or not (KeptBuffer::notice) */
};

/*
 * Kept buffers let go, by size, with the batch last drawn from them: made again of once it is done (not a
 * buffer made and freed with each change, as of uniforms rewritten each frame). At most kMaxBytes.
 */
class SpareBuffers {
public:
    explicit SpareBuffers(MetalRenderer &renderer) : renderer_(renderer) {}

    SpareBuffers(const SpareBuffers &) = delete;
    SpareBuffers &operator=(const SpareBuffers &) = delete;

    /* @b, of @size bytes, last drawn from in @batch: kept, or released if there are enough (drop_idle). */
    void add(id<MTLBuffer> b, uint64_t size, uint64_t batch);

    /* One of @size the GPU is done with (its bytes to be set), or nil. */
    id<MTLBuffer> reuse(uint64_t size);

private:
    MetalRenderer &renderer_; /* batch_done */
    struct Size {
        /* Each with its batch, in the order let go: about the order the GPU is done with them (reuse). */
        std::deque<std::pair<id<MTLBuffer>, uint64_t>> spares;
        uint64_t asked; /* the batch one of this size was last asked for in (or, not since, first added) */
    };
    /* Those of sizes not asked for in kIdleBatches released: at most once a batch, when there is no room. */
    void drop_idle();

    std::unordered_map<uint64_t, Size> sizes_;
    uint64_t looked_ = 0; /* drop_idle's last batch */
    uint64_t bytes_ = 0;
    static constexpr uint64_t kMaxBytes = 32ull << 20;
    /*
     * Of one size at most: 64 (fewer than a few frames in flight let go of a small one: the rest freed, and as many
     * made), or as many as kMaxSizeBytes holds up to 256. (Else those of a large size let go together would leave the
     * others no room for as long as it is asked for at all.)
     */
    static constexpr size_t kMinPerSize = 64, kMaxPerSize = 256;
    static constexpr uint64_t kMaxSizeBytes = kMaxBytes / 4;
    static constexpr uint64_t kIdleBatches = 2048; /* (some seconds of a busy scene, of 10-20 a frame) */
};

} // namespace tegra_gpu::metal::impl
