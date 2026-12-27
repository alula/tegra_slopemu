/*
 * Tegra X1 GM20B GPU core: Metal renderer. Command buffers (batches), the encoder thread, pacing and flushes.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"
#include "settings.h"

namespace tegra_gpu::metal::impl {

void MetalRenderer::flush()
{
    flush_cmd(true);
}

void MetalRenderer::flush_async()
{
    flush_cmd(false);
    unpin(end_pins());
}

uint64_t MetalRenderer::end_pins()
{
    std::lock_guard lock(res_mutex_);
    return pin_gen_++;
}

void MetalRenderer::flush_async_to(uint64_t pins)
{
    flush_cmd(false);
    unpin(pins);
}

void MetalRenderer::unpin(uint64_t pins)
{
    std::lock_guard lock(res_mutex_);
    unpinned_ = std::max(unpinned_, pins);
}

void MetalRenderer::ensure_cmd(bool counted)
{
    const bool cut = !counted && (pass_open_ || pass_cut_);
    if (!counted && pass_open_) {
        std::copy(std::begin(pass_color_), std::end(pass_color_), cut_.color);
        std::copy(std::begin(pass_color_array_), std::end(pass_color_array_), cut_.color_array);
        cut_.depth = pass_depth_;
        cut_.stencil = pass_stencil_;
        cut_.slots = pass_visibility_ ? kVisibilitySlots - pass_slots_ : 0;
        cut_.layers = pass_layers_;
        cut_.empty = pass_empty_;
        cut_.sample_locations = pass_sample_locations_;
        cut_.stores.swap(pass_stores_); /* (cleared as the pass ends) */
        cut_.barriers = pass_barriers_;
    }
    end_pass();
    pass_cut_ = cut;
    open_ = true;
    pending_ops_ += counted;
}

bool MetalRenderer::CutPass::goes_on(const PassTargets &pt, bool counting) const
{
    if (counting && !slots) {
        return false;
    }
    for (uint32_t i = 0; i < kNumRenderTargets; i++) {
        if (pt.color_array[i] ? pt.color_array[i] != color_array[i] : pt.color[i] != color[i]) {
            return false;
        }
    }
    /* (Without depth of its own it would have had the open pass's: attach_pass_depth.) */
    const bool any_depth = !pt.depth && !pt.stencil && !pt.layers;
    return (any_depth || (pt.depth == depth && pt.stencil == stencil)) && pt.layers == layers &&
           empty == std::array<uint32_t, 3>{ pt.width, pt.height, pt.samples } &&
           pt.sample_locations == sample_locations;
}

void MetalRenderer::draw_cmd()
{
    open_ = true;
    pending_draws_++;
}

void MetalRenderer::flush_cmd(bool wait)
{
    end_pass();
    pending_draws_ = pending_passes_ = 0;
    captured_bytes_ = 0;
    if (open_) {
        const uint64_t b = batch_++;
        batch_pub_.store(batch_, std::memory_order_release);
        /*
         * Not written in place (apply_uniforms), nor its read buffers given back (finish_reads_at), while
         * the rest of the draw under way may read them.
         */
        for (UniformRegion *g : drawing_regions_) {
            g->batch = batch_;
        }
        for (const uint64_t key : drawing_mirrors_) {
            if (auto it = mirrors_.find(key); it != mirrors_.end()) {
                it->second.batch = batch_;
            }
        }
        for (const uint64_t ticket : drawing_reads_) {
            for (AsyncRead &r : readbacks_.async_reads_) {
                if (r.ticket == ticket) {
                    r.user = batch_;
                    readbacks_.publish_read(r);
                }
            }
        }
        if (pass_log()) {
            std::fprintf(stderr, "batch %llu commit: draw %llu%s\n", (unsigned long long)b,
                         (unsigned long long)draw_serial_, wait ? " wait" : "");
        }
        /*
         * SWVM_GPU_SLOW=ms: a batch done that long after its commit is logged with when it ran on the GPU (ms,
         * CLOCK_UPTIME_RAW: as the host's own logs) and how many draws it holds.
         */
        static const uint64_t slow_ns = uint64_t(setting_number(SET_GPU_SLOW) * 1e6);
        const uint64_t draws = draw_serial_ - batch_draw_serial_;
        batch_draw_serial_ = draw_serial_;
        rec([this, b, draws](EncCtx &x) {
            id<MTLCommandBuffer> cmd = x.cmd();
            const uint64_t committed = slow_ns ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
            /* What goes before it (EncCtx::before) first: the batch is done once both are. */
            auto left = std::make_shared<std::atomic<int>>(1);
            if (id<MTLCommandBuffer> before = x.before.take()) {
                left->store(2, std::memory_order_relaxed);
                [before addCompletedHandler:^(id<MTLCommandBuffer>) {
                    if (left->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        batch_completed(b);
                    }
                }];
                [before commit];
                [before release];
            }
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> c) {
                if (slow_ns) {
                    const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    if (now - committed >= slow_ns) {
                        uint64_t tid = 0;
                        pthread_threadid_np(nullptr, &tid);
                        std::fprintf(stderr, "[gpu-slow] %.3f ms: batch %llu (%llu draws) committed %.3f, GPU %.3f..%.3f (%.3f ms), handler %.3f ms after (thread %llu qos %#x)\n",
                                     now / 1e6, (unsigned long long)b, (unsigned long long)draws, committed / 1e6,
                                     c.GPUStartTime * 1e3, c.GPUEndTime * 1e3, (c.GPUEndTime - c.GPUStartTime) * 1e3,
                                     now / 1e6 - c.GPUEndTime * 1e3, (unsigned long long)tid, unsigned(qos_class_self()));
                    }
                }
                if (left->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    batch_completed(b);
                }
            }];
            if (x.chain) {
                [cmd encodeSignalEvent:x.chain value:++x.chain_n];
            }
            [cmd commit];
            [cmd release];
            x.cmd_ = nil;
        });
        /*
         * Committed partway through a draw or dispatch: what it staged so far is read by its commands still to
         * be recorded, in the next batch, so given back with that one (DrawnStamp). Not with this one: once it was
         * done, they were staged over while the next still read them (a post-process draw's sampler table, as a
         * pass change ended the batch between its binds and its encoding).
         */
        std::vector<UmaSlice> carried_slices;
        std::vector<id<MTLBuffer>> carried_bufs;
        if (pending_from_.first < pending_slices_.size()) {
            carried_slices.assign(pending_slices_.begin() + ptrdiff_t(pending_from_.first), pending_slices_.end());
            pending_slices_.resize(pending_from_.first);
        }
        if (pending_from_.second < pending_bufs_.size()) {
            carried_bufs.assign(pending_bufs_.begin() + ptrdiff_t(pending_from_.second), pending_bufs_.end());
            pending_bufs_.resize(pending_from_.second);
        }
        in_flight_.push_back(
            { b, std::move(pending_slices_), std::move(pending_bufs_), std::move(target_cache_.pending_words_) });
        open_ = false;
        pending_ops_ = 0;
        pending_slices_.clear();
        pending_bufs_.clear();
        target_cache_.pending_words_.clear();
        if (!spare_lists_.empty()) {
            pending_slices_.swap(spare_lists_.back().slices);
            pending_bufs_.swap(spare_lists_.back().bufs);
            spare_lists_.pop_back();
        }
        if (drawn_stamps_) {
            pending_slices_.insert(pending_slices_.end(), carried_slices.begin(), carried_slices.end());
            pending_bufs_.insert(pending_bufs_.end(), carried_bufs.begin(), carried_bufs.end());
            pending_from_ = { 0, 0 };
        }
    }
    hand_off();
    while (!in_flight_.empty()) {
        InFlight &f = in_flight_.front();
        if (wait || in_flight_.size() > kMaxInFlight || (gpu_lag() >= 0 && f.batch + gpu_lag() < batch_)) {
            wait_batch(f.batch);
        } else if (!batch_done(f.batch, kLagMemory)) {
            break;
        }
        for (auto &s : f.slices) {
            pool_.release_slice(s);
        }
        for (id<MTLBuffer> b : f.bufs) {
            pool_.recycle(b);
        }
        for (id<MTLTexture> t : f.words) {
            target_cache_.spare_words(t);
        }
        retired_batch_ = f.batch;
        if (spare_lists_.size() < kSpareLists) {
            f.slices.clear();
            f.bufs.clear();
            spare_lists_.push_back({ std::move(f.slices), std::move(f.bufs) });
        }
        in_flight_.pop_front();
    }
    lag_pub_.store(batch_, std::memory_order_release); /* (gpu_lag: the batches before it waited for) */
    queries_.finish_spare_samples();
}

void MetalRenderer::rec(Op &&op)
{
    if (holds_reads() || holds_uploads()) {
        rec_surfaces();
    }
    push_op(std::move(op));
}

void MetalRenderer::push_op(Op &&op)
{
    ops_.push_back(std::move(op));
    if (ops_.size() >= kOpsPerHandOff) {
        /* Woken for few only if the GPU has nothing left to run: else what it encodes now would only wait there. */
        hand_off(done_.load(std::memory_order_relaxed) + 1 >= batch_);
    }
}

void MetalRenderer::hand_off(bool wake)
{
    {
        std::lock_guard lock(enc_mutex_);
        if (enc_ops_.empty()) {
            enc_ops_.swap(ops_);
        } else {
            std::move(ops_.begin(), ops_.end(), std::back_inserter(enc_ops_));
            ops_.clear();
        }
        /* (Those handed over before without waking it count: with none new, it may still be asleep over them.) */
        wake = enc_waits_ && (wake ? !enc_ops_.empty() : enc_ops_.size() >= kOpsPerWake);
        enc_waits_ = enc_waits_ && !wake;
    }
    if (wake) {
        enc_cv_.notify_one();
    }
}

void MetalRenderer::retire(id obj)
{
    if (obj) {
        rec([obj](EncCtx &x) { x.release_after_pass(obj); });
    }
}

void MetalRenderer::encode_loop()
{
    pthread_setname_np("gpu-encoder");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    EncCtx x;
    x.queue = queue_;
    /*
     * SWVM_GPU_CHAIN=1, for checks: each batch starts on the GPU once the one before is done. Batches overlapping
     * there (the next one's vertex work under the last one's fragments), a long render pass now and then comes out
     * with polygon edges a level or two off all over (implicit derivatives: how the GPU groups fragments), more
     * often while other GPU work runs; same commands, so a replay frame that differs so is not a change of ours.
     */
    if (setting_on(SET_GPU_CHAIN)) {
        x.chain = [device_ newSharedEvent];
    }
    std::vector<Op> ops;
    for (;;) {
        {
            std::unique_lock lock(enc_mutex_);
            while (enc_ops_.empty() && !enc_stop_) {
                enc_waits_ = true;
                enc_cv_.wait(lock, [&] { return !enc_waits_ || enc_stop_; });
            }
            enc_waits_ = false;
            if (enc_ops_.empty()) {
                break;
            }
            ops.swap(enc_ops_);
        }
        @autoreleasepool {
            for (Op &op : ops) {
                op(x);
            }
        }
        ops.clear();
        give_draw_ops();
    }
    [x.before.take() release];
    [x.cmd_ release];
}

void MetalRenderer::batch_completed(uint64_t b)
{
    /* (Notified with the lock held: a waiter may destroy the renderer once it is done.) */
    std::lock_guard lock(done_mutex_);
    completed_.insert(b);
    uint64_t done = done_.load(std::memory_order_relaxed);
    while (!completed_.empty() && *completed_.begin() == done + 1) {
        completed_.erase(completed_.begin());
        done++;
    }
    done_.store(done, std::memory_order_release);
    done_cv_.notify_all();
}

int MetalRenderer::gpu_lag()
{
    return std::clamp(setting_level(SET_GPU_LAG), -1, int(kMaxInFlight));
}

bool MetalRenderer::lag_real(unsigned site)
{
    const int real = setting_level(SET_GPU_LAG_REAL);
    return site & (real >= 0 ? unsigned(real) : unsigned(kLagBuffers | kLagMemory | kLagFaults | kLagSpares));
}

bool MetalRenderer::pass_log()
{
    return setting_on(SET_PASS_LOG);
}

bool MetalRenderer::batch_done(uint64_t b, unsigned site) const
{
    if (gpu_lag() >= 0 && !lag_real(site)) {
        return !b || b + gpu_lag() < batch_;
    }
    return !b || (b < batch_ && done_.load(std::memory_order_acquire) >= b);
}

void MetalRenderer::wait_batch(uint64_t b)
{
    b = std::min(b, last_batch());
    if (!b || done_.load(std::memory_order_acquire) >= b) { /* (not batch_done: by the count with gpu_lag) */
        return;
    }
    std::unique_lock lock(done_mutex_);
    done_cv_.wait(lock, [&] { return done_.load(std::memory_order_relaxed) >= b; });
}

void MetalRenderer::maybe_flush_batch()
{
    if (pass_open_ && pending_draws_ < kMaxPassDraws && captured_bytes_ < kMostCaptured) {
        return;
    }
    if (pending_ops_ >= 32 || pending_draws_ >= 256 || captured_bytes_ >= kMostCaptured) {
        flush_cmd(false);
    }
}

void MetalRenderer::flush_at_pass_change()
{
    if (open_ && counts_in_ == batch_) {
        return;
    }
    const bool enough = pending_draws_ >= kBatchDraws ||
                        (pending_draws_ >= kPassChangeDraws && pending_passes_ + pending_ops_ >= kBatchPasses);
    if (pending_ops_ >= 32 || enough) {
        flush_cmd(false);
    }
}

uint64_t MetalRenderer::reads_progress() const
{
    return batch_pub_.load(std::memory_order_acquire) + done_.load(std::memory_order_acquire);
}

bool MetalRenderer::wait_done(uint64_t token, uint64_t ns)
{
    std::unique_lock lock(done_mutex_);
    const auto done = [&] { return done_.load(std::memory_order_relaxed) >= token; };
    if (ns) {
        return done_cv_.wait_for(lock, std::chrono::nanoseconds(ns), done);
    }
    done_cv_.wait(lock, done);
    return true;
}

} // namespace tegra_gpu::metal::impl
