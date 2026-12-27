/*
 * Tegra X1 GM20B GPU core: the Metal renderer's kept buffers as the engine's thread knows them (KeptNotices),
 * and those let go, for reuse (SpareBuffers).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

bool KeptNotices::kept(uint64_t key, uint64_t &seq, uint64_t &size) const
{
    take_notices();
    auto it = eng_buf_.find(key);
    seq = it ? it->second.seq : 0;
    size = it ? it->second.size : 0;
    /* Volatile ones too: their draws name the key and write_seq, so that one unchanged is kept again. */
    return true;
}

void KeptNotices::take_notices() const
{
    const uint64_t head = notice_head_.load(std::memory_order_acquire);
    if (head == eng_head_ && !notice_overflow_.load(std::memory_order_relaxed)) {
        return;
    }
    if (notice_overflow_.exchange(false, std::memory_order_acquire)) {
        eng_buf_.clear();
    } else {
        for (uint64_t i = eng_head_; i < head; i++) {
            const BufNotice &n = notices_[i % kNotices];
            if (n.size) {
                BufRes &r = eng_buf_[n.key];
                r.seq = n.seq;
                r.size = n.size;
            } else {
                eng_buf_.erase(n.key);
            }
        }
    }
    eng_head_ = head;
    notice_tail_.store(head, std::memory_order_release);
}

bool KeptNotices::give(uint64_t key, uint64_t seq, uint64_t size)
{
    notices_made_++;
    const uint64_t head = notice_head_.load(std::memory_order_relaxed);
    if (head - notice_tail_.load(std::memory_order_acquire) >= kNotices) {
        notice_overflow_.store(true, std::memory_order_release);
        return false;
    }
    notices_[head % kNotices] = { key, seq, size };
    notice_head_.store(head + 1, std::memory_order_release);
    return true;
}

/*
 * Not the oldest spares: those are the first the GPU is done with. But sizes a scene left behind took all the room
 * for good, and the sizes of the one now were made and released again each frame.
 */
void SpareBuffers::drop_idle()
{
    const uint64_t now = renderer_.batch_;
    if (looked_ == now) {
        return;
    }
    looked_ = now;
    for (auto it = sizes_.begin(); it != sizes_.end();) {
        if (now - it->second.asked < kIdleBatches) {
            ++it;
            continue;
        }
        for (const auto &spare : it->second.spares) {
            [spare.first release];
            bytes_ -= it->first;
        }
        it = sizes_.erase(it);
    }
}

void SpareBuffers::add(id<MTLBuffer> b, uint64_t size, uint64_t batch)
{
    if (!b) {
        return;
    }
    if (bytes_ + size > kMaxBytes && size <= kMaxBytes) {
        drop_idle();
    }
    Size &s = sizes_.try_emplace(size, Size{ {}, renderer_.batch_ }).first->second;
    const size_t n = s.spares.size();
    if (bytes_ + size > kMaxBytes || n >= kMaxPerSize || (n >= kMinPerSize && (n + 1) * size > kMaxSizeBytes)) {
        [b release];
        return;
    }
    s.spares.push_back({ b, batch });
    bytes_ += size;
}

id<MTLBuffer> SpareBuffers::reuse(uint64_t size)
{
    auto it = sizes_.find(size);
    if (it == sizes_.end()) {
        return nil;
    }
    it->second.asked = renderer_.batch_;
    auto &v = it->second.spares;
    /* Only the one let go first: if the GPU is not done with it, hardly with those after. */
    if (v.empty() || !renderer_.batch_done(v.front().second, MetalRenderer::kLagSpares)) {
        return nil;
    }
    id<MTLBuffer> b = v.front().first;
    v.pop_front();
    bytes_ -= size;
    return b;
}

} // namespace tegra_gpu::metal::impl
