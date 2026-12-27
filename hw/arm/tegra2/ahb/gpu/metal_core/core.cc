/*
 * Tegra X1 GM20B GPU core.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <pthread.h>
#include <thread>
#include "core.h"
#include "settings.h"
#include "stall_log.h"
#include "gpu_trace.h"

#ifdef TEGRA_GPU_HAVE_METAL
#include "metal/renderer.h"
#endif

#include <cstdio>

namespace tegra_gpu {

namespace {

std::vector<uint64_t> sizes_of(const std::vector<std::pair<uint64_t, uint64_t>> &ranges)
{
    std::vector<uint64_t> sizes;
    for (const auto &r : ranges) {
        sizes.push_back(r.second);
    }
    return sizes;
}

} // namespace


void Core::submit(const TegraGpuChannelDesc &desc, uint32_t get, uint32_t put)
{
    if (desc.gpfifo_entries == 0) {
        return;
    }
    GpuMemory &memory = bind_channel(desc).memory();
    memory.flush_tlb_if_changed();
    std::vector<uint64_t> entries;
    for (uint32_t i = get % desc.gpfifo_entries; i != put % desc.gpfifo_entries; i = (i + 1) % desc.gpfifo_entries) {
        const uint64_t va = desc.gpfifo_base + uint64_t(i) * 8;
        uint64_t entry;
        if (!memory.read(va, &entry, sizeof(entry))) {
            log("gpu: ch%u: cannot read GPFIFO entry %u at 0x%llx", desc.id, i, (unsigned long long)va);
            break;
        }
        entries.push_back(entry);
    }
    submit_entries(desc, entries.data(), uint32_t(entries.size()));
}

void Core::submit_entries(const TegraGpuChannelDesc &desc, const uint64_t *entries, uint32_t count,
                          const uint32_t *words, uint32_t prefetched)
{
    Channel &channel = bind_channel(desc);
    /* (A trace has the pushbuffer as read when run: its replay reads it from memory then.) */
    channel.submit_entries(entries, count, recorder_ ? nullptr : words, recorder_ ? 0 : prefetched);
    resume(); /* (what waited on this work) */
    finish_submit();
    /* After what it read, which a replay puts in memory first. */
    trace_submit(desc, entries, count);
}

Channel &Core::bind_channel(const TegraGpuChannelDesc &desc)
{
    auto &channel = channels_[desc.id];
    if (!channel || channel->memory().pdb() != desc.pdb ||
        channel->memory().big_page_64k() != desc.big_page_64k) {
        /* New channel, or the channel was bound to another address space. */
        if (channel) {
            forget_channel(*channel);
        }
        channel = std::make_unique<Channel>(*this, desc.id, desc.pdb, desc.big_page_64k);
        channel->memory().set_observer(&targets_);
    }
    return *channel;
}

void Core::close_channel(uint32_t id)
{
    auto it = channels_.find(id);
    if (it == channels_.end()) {
        return;
    }
    trace_close(id);
    if (it->second) {
        forget_channel(*it->second);
        it->second->drop_fences();
    }
    channels_.erase(it);
}

void Core::forget_channel(Channel &channel)
{
    render_sync("forget channel");
    targets_.forget(channel.memory());
    for (const auto &[id, engine] : channel.engines()) {
        const EngineRegs *regs = &engine->regs();
        sets_sent_.erase(regs);
        host_sent_.erase(regs);
        kept_inputs_.erase(regs);
        if (render_thread_) {
            render_thread_->mirrors.erase(regs);
        }
    }
    sent_for_ = host_sent_for_ = nullptr;
}

bool Core::resume(bool finish, bool force)
{
    bool waiting = false, went_on = false;
    for (bool progress = true; progress;) {
        progress = false;
        waiting = false;
        for (auto &[id, channel] : channels_) {
            if (channel && channel->waiting() && (force || !channel->waits_syncpt())) {
                /* (On to a syncpoint wait: that is go_on's.) */
                const bool still = channel->resume(force) && (force || !channel->waits_syncpt());
                progress |= !still;
                waiting |= still;
            }
        }
        went_on |= progress;
    }
    trace_held();
    if (finish && went_on) {
        finish_submit();
    }
    return waiting;
}

void Core::go_on(uint32_t id)
{
    auto it = channels_.find(id);
    if (it != channels_.end() && it->second && it->second->waits_syncpt()) {
        it->second->resume();
        resume();
        finish_submit();
    }
}
void Core::finish_submit()
{
    targets_.complete_done();
    targets_.make_visible();
    if (renderer_) {
        /* In order after the draws queued, not waiting for them: woken, as nothing else may be posted. */
        if (render_thread_) {
            RenderThread::Job *job = &render_job();
            job->op = RenderThread::Job::Op::flush;
            job->target = renderer_->end_pins();
            pins_++;
            render_post(true);
            return;
        }
        (render_sync("flush_async"), renderer_)->flush_async();
        pins_++;
    }
}

void Core::start_queued()
{
    if (!renderer_) {
        return;
    }
    /* (As finish_submit's flush, but letting go of nothing: a draw may be half gathered.) */
    if (render_thread_) {
        RenderThread::Job *job = &render_job();
        job->op = RenderThread::Job::Op::flush;
        job->target = 0;
        render_post(true);
        return;
    }
    renderer_->flush_async_to(0);
}

bool Core::init_gl(const std::string &drm_device)
{
#ifdef TEGRA_GPU_HAVE_METAL
    std::string metal_error;
    renderer_ = metal::make_renderer(*this, metal_error);
    if (renderer_) {
        host_poison_ = setting_on(SET_HOST_POISON);
        if (setting_on(SET_RENDER_THREAD)) {
            render_start();
        }
        return true;
    }
    log("gpu: no Metal renderer: %s", metal_error.c_str());
#endif
    (void)drm_device;
#ifndef TEGRA_GPU_HAVE_METAL
    log("gpu: no host renderer: built without Metal");
#endif
    return false;
}

Core::~Core()
{
    trace_stop();
    if (render_thread_) {
        render_sync("stop");
        {
            std::lock_guard lock(render_thread_->mutex);
            render_thread_->stop = true;
        }
        render_thread_->cv.notify_one();
        render_thread_->thread.join();
        render_thread_.reset();
    }
    renderer_.reset();
    /* Channels before the members they report to (their regions dropped: uniform_drops_, declared after). */
    channels_.clear();
}

bool Core::draw(DrawInput &input, uint64_t pdb, bool reused)
{
    if (!renderer_) {
        return false;
    }
    forget_textures(input.textures);
    /* Constant buffer regions dropped since the last draw or dispatch handed over. */
    if (!uniform_drops_.empty()) {
        input.uniform_drops.insert(input.uniform_drops.end(), uniform_drops_.begin(), uniform_drops_.end());
        uniform_drops_.clear();
    }
    input.texture_barriers = texture_barriers_;
    input.serial = ++render_serial_;
    /* A draw handed over again (layers) as it was gathered: as of its first time. */
    const bool again = kept_reuse_;
    input.kept_marker = again ? kept_job_marker_ : kept_next_marker_;
    kept_job_marker_ = input.kept_marker;
    kept_reuse_ = input.more_layers = reused;
    kept_next_marker_ = renderer_->kept_marker();
    take_render_states();
    /*
     * Without outputs (images written, transform feedback not placed) on the render thread: a copy of it. Storage
     * buffers written come back with a ticket of ours (DrawInput::written_ticket), in their order
     * (StorageBufferData::index); those of a draw made layer after layer go from each to the next, with the renderer's.
     */
    bool outputs = input.stream_out && !input.stream_out_placed, written = false;
    for (const StorageBufferData &b : input.storage_buffers) {
        written |= b.written;
    }
    for (const ImageData &img : input.images) {
        outputs |= img.written && img.storage < 0; /* (an image buffer: written as storage) */
    }
    if (render_thread_ && render_thread_->ran.load(std::memory_order_acquire) == render_thread_->posted) {
        clear_pending();
    }
    if (render_thread_ && !outputs && !(written && (reused || again))) {
        return post_draw(input, pdb, reused, written);
    }
    return draw_synchronously(input, pdb, reused);
}

void Core::take_render_states()
{
    if (render_states_any_.load(std::memory_order_acquire)) {
        std::vector<std::pair<uint64_t, std::vector<std::vector<uint8_t>>>> states;
        {
            std::lock_guard lock(render_states_mutex_);
            states.swap(render_states_);
            render_states_any_.store(false, std::memory_order_relaxed);
        }
        for (auto &[p, s] : states) {
            shaders_.add_states(p, s);
        }
    }
}

void Core::clear_pending()
{
    /*
     * None queued: none of them pending. (A clear walks all buckets, as many as the map once needed:
     * a few entries are erased one by one.)
     */
    const auto clear = [](auto &map) {
        if (map.size() * 8 < map.bucket_count()) {
            while (!map.empty()) {
                map.erase(map.begin());
            }
        } else {
            map.clear();
        }
    };
    clear(render_targets_pending_);
    render_depth_key_ = 0;
    clear(render_reads_pending_);
    clear(render_textures_pending_);
    clear(render_depth_formats_);
    clear(render_made_pending_);
    clear(render_made_formats_);
    clear(render_tickets_pending_);
    clear(render_written_ranges_);
}

bool Core::post_draw(DrawInput &input, uint64_t pdb, bool reused, bool written)
{
    uint64_t written_ticket = 0;
    std::vector<std::pair<uint64_t, uint64_t>> written_ranges;
    if (written) {
        written_ticket = next_render_ticket_++;
        for (const StorageBufferData &b : input.storage_buffers) {
            if (b.written && b.bytes()) {
                written_ranges.push_back({ b.address, b.bytes() });
            }
        }
    }
    RenderThread::Job *job = &render_job();
    /* Its engine's sets kept by the render thread (kept_inputs_), as of those handed over. */
    note_sent(input);
    /* The groups of the registers the renderer reads changed since the engine's last draw queued. */
    job->source = input.regs;
    /*
     * Of those groups, only the registers not as last sent (host_sent: as the render thread's mirror has
     * them), as (index, value): a few words a draw, as Ryujinx's commands carry only the state that changed.
     */
    job->host_changes.clear();
    const EngineRegs &regs = *input.regs;
    EngineRegs &sent = host_sent(input.regs);
    for (uint64_t g = *input.host_dirty; g; g &= g - 1) {
        for (const auto &[first, last] : input.host_groups->ranges[__builtin_ctzll(g)]) {
            for (uint32_t i = first; i <= last; i++) {
                if (regs[i] != sent[i]) {
                    sent[i] = regs[i];
                    job->host_changes.push_back({ i, regs[i] });
                }
            }
        }
    }
    *input.host_dirty = 0;
    /* The engine's input from now on: the draw_input it goes on with, if this was it. */
    DrawInput *after = &input;
    if (reused) {
        *job->input = input;
    } else {
        if (&input == draw_input_.get()) {
            /* Handed over as it is; the engine's next draw is made in the job's last input, reset once drawn. */
            std::swap(job->input, draw_input_);
            after = draw_input_.get();
        } else {
            /* The job's last input back, emptied, its room for the engine's next draw (take_room). */
            std::swap(*job->input, input);
            renew_input(input);
        }
        after->targets = job->input->targets;
        after->depth_target = job->input->depth_target;
        after->call = job->input->call;
    }
    job->input->written_ticket = written_ticket;
    job->claims = std::move(render_thread_->claims);
    render_thread_->claims.clear();
    if (written_ticket) {
        render_tickets_pending_[written_ticket] = render_thread_->posted + 1;
        render_written_ranges_[written_ticket] = written_ranges;
        read_kind(written_ticket, sizes_of(written_ranges));
        after->written_ticket = written_ticket;
        after->written_ranges = std::move(written_ranges);
    }
    /* The engine's until it runs (draw_depth_target below asks them), then the mirror's. */
    job->input->regs = input.regs;
    job->pdb = pdb;
    const uint64_t n = render_thread_->posted + 1;
    if (job->input->call.args_ticket) {
        render_reads_pending_[job->input->call.args_ticket] = n;
    }
    if (job->input->call.indices_ticket) {
        render_reads_pending_[job->input->call.indices_ticket] = n;
    }
    for (const TextureData &t : job->input->textures) {
        if (!t.data.empty()) {
            render_textures_pending_[t.key] = n;
        }
        if (t.from_ticket) {
            render_reads_pending_[t.from_ticket] = n;
        }
        reads_queued(t.pieces, n);
    }
    /* Depth targets are made by the draws that draw to them (has_depth_target). */
    const uint64_t depth = job->input->depth_target.key;
    if (depth) {
        if (depth != render_depth_key_) {
            render_depth_key_ = depth;
            render_depth_pending_ = &render_targets_pending_[depth];
            const auto [it, made] = render_depth_formats_.try_emplace(depth, 0);
            render_depth_format_ = &it->second;
            render_depth_made_ = made;
        }
        *render_depth_pending_ = n;
        const int has = renderer_->draw_depth_target(*job->input);
        /* (Not made by this one: as it is before, which is as the draw before left it, if one.) */
        if (has >= 0 || render_depth_made_) {
            *render_depth_format_ = has;
        }
        render_depth_made_ = false;
    }
    /* (Those set only: a large struct each, and the others are as reset.) */
    for (uint32_t t = job->input->streams_touched; t; t &= t - 1) {
        const VertexStreamData &d = job->input->streams[__builtin_ctz(t)];
        if (d.read_ticket) {
            render_reads_pending_[d.read_ticket] = n;
        }
        reads_queued(d.pieces, n);
    }
    for (const StorageBufferData &b : job->input->storage_buffers) {
        if (b.from_ticket) {
            render_reads_pending_[b.from_ticket] = n;
        }
        reads_queued(b.pieces, n);
    }
    render_post();
    return true;
}

bool Core::draw_synchronously(DrawInput &input, uint64_t pdb, bool reused)
{
    if (render_thread_ && !render_thread_->claims.empty()) {
        render_sync("draw");
        render_claim(render_thread_->claims, input.serial);
        render_thread_->claims.clear();
    }
    render_sync("draw");
    /* Sets as kept (kept_inputs_: the render thread idle now), or kept from now on. */
    DrawInput &kept = kept_input(input.regs);
    note_sent(input);
    const auto swap_same = [&] {
        if (input.streams_same) {
            swap_streams(input, kept);
        }
        if (input.uniforms_same) {
            input.uniform_ranges.swap(kept.uniform_ranges);
        }
    };
    swap_same();
    const bool drawn = renderer_->draw(input);
    swap_same();
    /* (A copy if a layered draw's input is drawn again, layer after layer; else moved.) */
    if (!input.streams_same && input.streams_id) {
        if (reused) {
            copy_streams(kept, input);
        } else {
            swap_streams(input, kept);
        }
    }
    if (!input.uniforms_same && input.uniforms_id) {
        if (reused) {
            kept.uniform_ranges = input.uniform_ranges;
        } else {
            input.uniform_ranges.swap(kept.uniform_ranges);
        }
    }
    if ((render_sync("take_states"), renderer_)->take_states(new_states_)) {
        shaders_.add_states(pdb, new_states_);
    }
    return drawn;
}

void Core::note_sent(const DrawInput &input)
{
    SentSets &sent = sets_sent_[input.regs];
    sent_for_ = input.regs;
    sent_last_ = &sent;
    if (!input.streams_same) {
        sent.streams = input.streams_id;
    }
    if (!input.uniforms_same) {
        sent.uniforms = input.uniforms_id;
    }
}

std::unique_ptr<EngineRegs> Core::new_host_regs() const
{
    auto m = std::make_unique<EngineRegs>();
    if (host_poison_) {
        m->fill(0xa5a5a5a5u); /* (a read of a register not sent shows) */
    }
    return m;
}

EngineRegs &Core::host_sent(const EngineRegs *regs)
{
    if (regs != host_sent_for_) {
        std::unique_ptr<EngineRegs> &s = host_sent_[regs];
        if (!s) {
            s = new_host_regs();
        }
        host_sent_for_ = regs;
        host_sent_last_ = s.get();
    }
    return *host_sent_last_;
}

DrawInput &Core::kept_input(const EngineRegs *regs)
{
    std::unique_ptr<DrawInput> &k = kept_inputs_[regs];
    if (!k) {
        k = std::make_unique<DrawInput>();
    }
    return *k;
}

/* The claims of queued draws' write-backs (RenderThread::claims), for draw or dispatch @serial. */
void Core::render_claim(const std::vector<RenderThread::Claim> &claims, uint64_t serial)
{
    for (const RenderThread::Claim &c : claims) {
        if (!renderer_->claim_read(c.ticket, c.index, c.offset, c.size, c.whole, serial)) {
            log_once("gpu: a claim of a queued draw's write-back failed");
        }
    }
}

bool Core::render_pending(const std::unordered_map<uint64_t, uint64_t> &pending, uint64_t key) const
{
    if (!render_thread_) {
        return false;
    }
    auto it = pending.find(key);
    return it != pending.end() && it->second > render_thread_->ran.load(std::memory_order_acquire);
}

void Core::render_pending_sync(const std::unordered_map<uint64_t, uint64_t> &pending, uint64_t key,
                               const char *why) const
{
    if (render_pending(pending, key)) {
        render_sync(why);
    }
}

static constexpr size_t kRenderWakeJobs = 32;
/*
 * How long the render thread looks for more jobs before it sleeps, and render_sync for the queue to run
 * before it does: while a frame is submitted, draws come every few microseconds; a sleeping render thread is woken
 * only every kRenderWakeJobs, and each wake (as each of render_sync's) costs about a draw's work.
 */
static constexpr auto kRenderSpin = std::chrono::microseconds(200);
static constexpr auto kRenderSyncSpin = std::chrono::milliseconds(2);

/*
 * Until @a is no longer @seen, or a moment has passed (the caller looks again, and at the time). The core dozes
 * meanwhile: the load marks the address, a write to it by another core ends the wait, and so does the timer's event
 * (every 1.3 us). Seen as soon as by a loop reading it, for much less power.
 */
static void wait_change(const std::atomic<uint64_t> &a, uint64_t seen)
{
#if defined(__aarch64__)
    static_assert(sizeof(a) == sizeof(uint64_t) && std::atomic<uint64_t>::is_always_lock_free);
    if (__builtin_arm_ldaex(reinterpret_cast<const volatile uint64_t *>(&a)) == seen) {
        __builtin_arm_wfe();
    } else {
        __builtin_arm_clrex();
    }
#else
    (void)a;
    (void)seen;
#endif
}

/* A job to post: one run before, its data freed here (where the engine allocates it again), or new. */
/* The next job to post (render_post), once the one before it in its place has run (all, if the ring is full). */
Core::RenderThread::Job &Core::render_job()
{
    RenderThread &r = *render_thread_;
    /* Full: until the job in this slot has run, not all of them (the render thread goes on meanwhile). */
    if (r.posted - r.ran.load(std::memory_order_acquire) >= RenderThread::kRing) {
        render_wait(r.posted - RenderThread::kRing + 1);
    }
    std::unique_ptr<RenderThread::Job> &job = r.ring[r.posted % RenderThread::kRing];
    if (!job) {
        job = std::make_unique<RenderThread::Job>();
    }
    job->drop = 0;
    job->op = RenderThread::Job::Op::none;
    job->dispatch = false;
    job->read = false;
    job->claims.clear();
    /* (The bytes it uploaded: not kept here, a target's worth in each slot.) */
    if (!job->raw.empty()) {
        targets_.recycle(std::move(job->raw));
        job->raw.clear();
    }
    return *job;
}

void Core::render_post(bool wake)
{
    RenderThread &r = *render_thread_;
    r.queued.store(++r.posted, std::memory_order_seq_cst);
    /* Woken now (as render_sync, not waiting): what was posted is not to wait for more. */
    if (wake) {
        r.urgent.store(true, std::memory_order_seq_cst);
        if (r.sleeping.load(std::memory_order_seq_cst)) {
            { std::lock_guard lock(r.mutex); }
            r.cv.notify_one();
        }
        return;
    }
    /*
     * Woken by many at once (a wake costs about as much as a draw's work there), or by render_sync. (It
     * sets sleeping, then looks at queued; this the other way round: one of the two sees the other's.)
     */
    if (r.sleeping.load(std::memory_order_seq_cst) &&
        r.posted - r.ran.load(std::memory_order_acquire) >= kRenderWakeJobs) {
        { std::lock_guard lock(r.mutex); } /* (not between its look and its wait) */
        r.cv.notify_one();
    }
}

/* Not inlined: profiles show its waits as its own. */
__attribute__((noinline)) void Core::render_sync(const char *why) const
{
    if (!render_thread_) {
        return;
    }
    (void)why;
    render_wait(render_thread_->queued.load(std::memory_order_acquire));
}

void Core::render_wait(uint64_t posted) const
{
    RenderThread &r = *render_thread_;
    if (r.ran.load(std::memory_order_acquire) >= posted) {
        return;
    }
    r.urgent.store(true, std::memory_order_seq_cst);
    if (r.sleeping.load(std::memory_order_seq_cst)) {
        { std::lock_guard lock(r.mutex); }
        r.cv.notify_one();
    }
    const auto until = std::chrono::steady_clock::now() + kRenderSyncSpin;
    for (uint64_t ran; (ran = r.ran.load(std::memory_order_acquire)) < posted && std::chrono::steady_clock::now() < until;) {
        wait_change(r.ran, ran);
    }
    if (r.ran.load(std::memory_order_acquire) >= posted) {
        return;
    }
    /* (It looks at waiters after each job, having counted it in ran: one of the two sees the other's.) */
    std::unique_lock lock(r.mutex);
    r.waiters.fetch_add(1, std::memory_order_seq_cst);
    r.done_cv.wait(lock, [&] { return r.ran.load(std::memory_order_seq_cst) >= posted; });
    r.waiters.fetch_sub(1, std::memory_order_relaxed);
}

void Core::render_start()
{
    render_thread_ = std::make_unique<RenderThread>();
    RenderThread &r = *render_thread_;
    r.thread = std::thread([this, &r] {
        pthread_setname_np("gpu-render");
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::vector<std::vector<uint8_t>> states;
        uint64_t ran = 0;
        for (;;) {
            uint64_t queued = r.queued.load(std::memory_order_acquire);
            if (ran == queued) {
                /* None: looked for a while, then asleep until woken (render_post, render_sync). */
                const auto until = std::chrono::steady_clock::now() + kRenderSpin;
                while (r.queued.load(std::memory_order_acquire) == ran && std::chrono::steady_clock::now() < until) {
                    wait_change(r.queued, ran);
                }
                if (r.queued.load(std::memory_order_acquire) == ran) {
                    std::unique_lock lock(r.mutex);
                    r.sleeping.store(true, std::memory_order_seq_cst);
                    r.cv.wait(lock, [&] {
                        return r.stop || r.urgent.load(std::memory_order_seq_cst) ||
                               r.queued.load(std::memory_order_seq_cst) - ran >= kRenderWakeJobs;
                    });
                    r.sleeping.store(false, std::memory_order_relaxed);
                    r.urgent.store(false, std::memory_order_relaxed);
                    if (r.stop && r.queued.load(std::memory_order_acquire) == ran) {
                        return;
                    }
                }
                continue;
            }
            for (; ran < queued; ran++) {
                RenderThread::Job *job = r.ring[ran % RenderThread::kRing].get();
                /* Queries first (RenderLock), between two jobs. */
                while (r.want.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                {
                    std::lock_guard exec(r.exec);
                    run_job(r, job, states);
                }
                /*
                 * (Its data is freed on the GPU thread, as it fills the job again: there the engine allocates.) A
                 * render_sync waiting woken (it counts itself in waiters, then looks at ran: see render_sync).
                 */
                r.ran.store(ran + 1, std::memory_order_seq_cst);
                if (r.waiters.load(std::memory_order_seq_cst)) {
                    { std::lock_guard lock(r.mutex); }
                    r.done_cv.notify_all();
                }
            }
        }
    });
}

void Core::run_job(RenderThread &r, RenderThread::Job *job, std::vector<std::vector<uint8_t>> &states)
{
    if (job->drop) {
        renderer_->drop_target(job->drop);
    } else if (job->op == RenderThread::Job::Op::make_target) {
        renderer_->upload_target(job->target, job->format, job->surface, nullptr);
    } else if (job->op == RenderThread::Job::Op::upload) {
        renderer_->upload_target(job->target, job->format, job->surface, &job->raw);
    } else if (job->op == RenderThread::Job::Op::from_read) {
        if (!renderer_->upload_target_from_read(job->target, job->format, job->surface, job->from_ticket,
                                                job->from_index, job->from_offset, job->from_size)) {
            log_once("render thread: target not made from read %llu (index %zu)",
                     (unsigned long long)job->from_ticket, job->from_index);
        }
    } else if (job->op == RenderThread::Job::Op::over_reads) {
        if (!renderer_->upload_target_over_reads(job->target, job->format, job->surface, job->raw,
                                                 job->from_size,
                                                 job->pieces)) {
            log_once("render thread: target not made over reads (%zu pieces)", job->pieces.size());
        }
    } else if (job->op == RenderThread::Job::Op::clear_target) {
        renderer_->clear_target(job->target, job->clear);
    } else if (job->op == RenderThread::Job::Op::copy) {
        const uint32_t *c = job->copy;
        if (!renderer_->copy_target(job->copy_from, job->target, c[0], c[1], c[2], c[3], c[4], c[5])) {
            log_once("render thread: target %llu not copied into %llu",
                     (unsigned long long)job->copy_from, (unsigned long long)job->target);
        }
    } else if (job->op == RenderThread::Job::Op::blit) {
        if (!renderer_->blit_target(job->copy_from, job->target, job->blit)) {
            log_once("render thread: target %llu not blitted into %llu",
                     (unsigned long long)job->copy_from, (unsigned long long)job->target);
        }
    } else if (job->op == RenderThread::Job::Op::reset_samples) {
        renderer_->reset_samples();
    } else if (job->op == RenderThread::Job::Op::count) {
        renderer_->count_counter(Counter(job->format), job->from_size);
    } else if (job->op == RenderThread::Job::Op::predicate) {
        if (!renderer_->make_predicate_as(job->target, job->condition, job->tickets, job->payloads,
                                          job->values)) {
            log_once("render thread: predicate not made (condition %u)", job->condition);
        }
    } else if (job->op == RenderThread::Job::Op::release_reads) {
        renderer_->release_reads(job->target, job->adopts);
    } else if (job->op == RenderThread::Job::Op::samples) {
        renderer_->samples_passed_async_as(job->target);
    } else if (job->op == RenderThread::Job::Op::flush) {
        renderer_->flush_async_to(job->target);
    } else if (job->op == RenderThread::Job::Op::clear_depth) {
        if (!renderer_->clear_depth_target(job->depth_clear)) {
            log_once("render thread: depth target of format 0x%x not cleared", job->depth_clear.format);
        }
    } else if (job->read) {
        RenderThread::Job::Read &rd = *job->read_input;
        const size_t n = rd.ids.size();
        if (rd.ok_size < n) {
            rd.ok.reset(new bool[n]);
            rd.ok_size = n;
        }
        renderer_->read_targets_async(n, rd.ids.data(), rd.surfaces.data(), rd.raws.data(), rd.ok.get(),
                                      rd.pieces.empty() ? nullptr : rd.pieces.data(), nullptr,
                                      rd.in_place.empty() ? nullptr : rd.in_place.data(), rd.ticket);
        for (size_t i = 0; i < n; i++) {
            if (rd.ids[i] && !rd.ok[i]) {
                r.reads_missing.fetch_add(1, std::memory_order_relaxed);
            }
        }
    } else if (job->dispatch) {
        if (!job->claims.empty()) {
            render_claim(job->claims, job->compute->serial);
        }
        renderer_->dispatch(*job->compute);
        reset_input(*job->compute);
    } else {
        run_draw_job(r, job, states);
    }
}

void Core::run_draw_job(RenderThread &r, RenderThread::Job *job, std::vector<std::vector<uint8_t>> &states)
{
    if (!job->claims.empty()) {
        render_claim(job->claims, job->input->serial);
    }
    /* The engine's registers as the renderer reads them, the groups sent applied. */
    std::unique_ptr<EngineRegs> &m = r.mirrors[job->source];
    if (!m) {
        m = new_host_regs();
    }
    for (const auto &[i, value] : job->host_changes) {
        (*m)[i] = value;
    }
    job->input->regs = m.get();
    /* Its sets as kept for its engine if the same, else kept from now on. */
    DrawInput &in = *job->input, &kept = kept_input(job->source);
    if (in.streams_same) {
        swap_streams(in, kept);
    }
    if (in.uniforms_same) {
        in.uniform_ranges.swap(kept.uniform_ranges);
    }
    renderer_->draw(in);
    swap_streams(in, kept);
    in.uniform_ranges.swap(kept.uniform_ranges);
    /* Reset here, where it is in cache, not where the engine takes it back. */
    reset_input(*job->input);
    if (renderer_->take_states(states)) {
        std::lock_guard lock(render_states_mutex_);
        render_states_.emplace_back(job->pdb, std::move(states));
        render_states_any_.store(true, std::memory_order_release);
        states.clear();
    }
}

bool Core::dispatch(ComputeInput &input)
{
    if (!renderer_) {
        return false;
    }
    forget_textures(input.textures);
    if (!uniform_drops_.empty()) {
        input.uniform_drops.insert(input.uniform_drops.end(), uniform_drops_.begin(), uniform_drops_.end());
        uniform_drops_.clear();
    }
    input.serial = ++render_serial_;
    input.kept_marker = kept_next_marker_;
    kept_reuse_ = false;
    kept_next_marker_ = renderer_->kept_marker();
    /*
     * Without images written, on the render thread, as draws (Core::draw): its storage buffers written come
     * back with a ticket of ours (ComputeInput::written_ticket), in their order; the input taken, emptied.
     */
    bool images = false;
    for (const ImageData &img : input.images) {
        images |= img.written && img.storage < 0; /* (an image buffer: written as storage) */
    }
    if (render_thread_ && !images) {
        if (!input.pipeline->expected) {
            input.pipeline->expected = true;
            renderer_->expect_compute(*input.pipeline);
        }
        uint64_t written_ticket = 0;
        std::vector<std::pair<uint64_t, uint64_t>> written_ranges;
        for (const StorageBufferData &b : input.storage_buffers) {
            if (b.written && b.bytes()) {
                written_ranges.push_back({ b.address, b.bytes() });
            }
        }
        if (!written_ranges.empty()) {
            written_ticket = next_render_ticket_++;
        }
        RenderThread::Job *job = &render_job();
        job->dispatch = true;
        if (!job->compute) {
            job->compute = std::make_unique<ComputeInput>();
        }
        /* The job's last input (reset by the render thread) given back, as draws' are. */
        std::swap(*job->compute, input);
        job->compute->written_ticket = written_ticket;
        job->claims = std::move(render_thread_->claims);
        render_thread_->claims.clear();
        const uint64_t n = render_thread_->posted + 1;
        if (written_ticket) {
            render_tickets_pending_[written_ticket] = n;
            render_written_ranges_[written_ticket] = written_ranges;
            read_kind(written_ticket, sizes_of(written_ranges));
            input.written_ticket = written_ticket;
            input.written_ranges = std::move(written_ranges);
        }
        for (const TextureData &t : job->compute->textures) {
            if (!t.data.empty()) {
                render_textures_pending_[t.key] = n;
            }
            if (t.from_ticket) {
                render_reads_pending_[t.from_ticket] = n;
            }
            reads_queued(t.pieces, n);
        }
        for (const StorageBufferData &b : job->compute->storage_buffers) {
            if (b.from_ticket) {
                render_reads_pending_[b.from_ticket] = n;
            }
            reads_queued(b.pieces, n);
        }
        render_post();
        return true;
    }
    if (render_thread_ && !render_thread_->claims.empty()) {
        render_sync("dispatch");
        render_claim(render_thread_->claims, input.serial);
        render_thread_->claims.clear();
    }
    return (render_sync("dispatch"), renderer_)->dispatch(input);
}

bool Core::prepare_pipelines(const std::vector<const GraphicsPipeline *> &pipelines,
                             const std::vector<std::vector<uint8_t>> &states, std::vector<bool> &used)
{
    if (!renderer_) {
        return false;
    }
    (render_sync("prepare"), renderer_)->prepare(pipelines, states, used);
    return true;
}

void Core::prepare_compute(const std::vector<const ComputePipeline *> &pipelines)
{
    if (renderer_ && !pipelines.empty()) {
        (render_sync("prepare_compute"), renderer_)->prepare_compute(pipelines);
    }
}

/* Without a renderer there are no targets: supports_target() is false. */
void Core::upload_target(uint64_t id, uint32_t format, const Surface &surface, std::vector<uint8_t> *raw)
{
    if (!renderer_) {
        return;
    }
    /*
     * Made in order after the draws queued, its bytes (none: all of it set next, by a clear or drawn over) taken with
     * the job: queries about it (has_depth_target, can_sample_target) wait for that job, or know what it makes.
     */
    if (render_thread_) {
        RenderThread::Job *job = &render_job();
        job->op = raw ? RenderThread::Job::Op::upload : RenderThread::Job::Op::make_target;
        if (raw) {
            job->raw.swap(*raw);
        }
        job->target = id;
        job->format = format;
        job->surface = surface;
        render_targets_pending_[id] = render_made_pending_[id] = render_thread_->posted + 1;
        render_made_formats_[id] = format;
        render_depth_formats_[id] = std::max(renderer_->depth_format(format), 0);
        render_post();
        return;
    }
    renderer_->upload_target(id, format, surface, raw);
}

bool Core::present(uint64_t pdb, const Surface &surface, const int32_t crop[4], uint32_t transform, uint32_t layer)
{
    stall::frame(); /* SWVM_STALL_LOG */
    if (!renderer_ || !presenter_) {
        return false;
    }
    uint32_t x = 0, y = 0, w = surface.width, h = surface.height;
    if (crop[2] > crop[0] && crop[3] > crop[1] && crop[0] >= 0 && crop[1] >= 0 && uint32_t(crop[2]) <= surface.width &&
        uint32_t(crop[3]) <= surface.height) {
        x = crop[0], y = crop[1], w = crop[2] - crop[0], h = crop[3] - crop[1];
    }
    return show(pdb, surface, x, y, w, h, transform, layer, presenter_, presenter_ctx_);
}

bool Core::capture(uint64_t pdb, const Surface &surface, uint32_t layer, TegraGpuPresenter fn, void *ctx)
{
    return renderer_ && show(pdb, surface, 0, 0, surface.width, surface.height, 0, layer, fn, ctx);
}

bool Core::show(uint64_t pdb, const Surface &surface, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                uint32_t transform, uint32_t layer, TegraGpuPresenter fn, void *ctx)
{
    const uint64_t id = targets_.find_presented(pdb, surface);
    if (!id) {
        return false;
    }
    if (!(render_sync("present_target"), renderer_)->present_target(id, x, y, w, h, transform, layer, fn, ctx)) {
        return false;
    }
    (render_sync("flush_async"), renderer_)->flush_async();
    pins_++;
    return true;
}

bool Core::read_target(uint64_t id, const Surface &surface, std::vector<uint8_t> &raw)
{
    if (!renderer_) {
        return false;
    }
    return (render_sync("read_target"), renderer_)->read_target(id, surface, raw);
}

void Core::read_targets(size_t n, const uint64_t *ids, const Surface *surfaces, std::vector<uint8_t> *const *raws,
                        bool *ok)
{
    if (!renderer_) {
        std::fill_n(ok, n, false);
        return;
    }
    (render_sync("read_targets"), renderer_)->read_targets(n, ids, surfaces, raws, ok);
}

bool Core::reads_over_reads() const
{
    return renderer_ && renderer_->reads_over_reads() /* of the renderer, not its state */;
}

uint64_t Core::read_targets_async(size_t n, const uint64_t *ids, const Surface *surfaces,
                                  std::vector<uint8_t> *const *raws, bool *ok,
                                  const std::vector<Renderer::ReadPiece> *pieces, const Renderer::ReadFill *fill,
                                  const Renderer::ReadInPlace *in_place)
{
    if (!renderer_) {
        std::fill_n(ok, n, false);
        return 0;
    }
    /* (Of several pieces: through a buffer of the read's own.) */
    const bool into_memory = in_place && std::any_of(in_place, in_place + n, [](const Renderer::ReadInPlace &p) {
        return p.pieces.size() == 1;
    });
    /*
     * Behind queued draws: a job of its own, in order after them, not a wait for them. As the renderer would
     * on its thread: what fill puts there first (in the raws, as it is now), and each read made (a target the cache
     * reads back is one the renderer has: drawn, or made by a draw queued before); the job counts any it had not.
     */
    if (render_thread_ && renderer_->reads_as_ticket() &&
        render_thread_->ran.load(std::memory_order_acquire) < render_thread_->posted) {
        if (const uint64_t missing = render_thread_->reads_missing.exchange(0, std::memory_order_relaxed)) {
            log_once("gpu: %llu queued reads of render targets the renderer had none of", (unsigned long long)missing);
        }
        RenderThread::Job *job = &render_job();
        if (!job->read_input) {
            job->read_input = std::make_unique<RenderThread::Job::Read>();
        }
        RenderThread::Job::Read &rd = *job->read_input;
        rd.ticket = next_render_ticket_++;
        rd.ids.assign(ids, ids + n);
        rd.surfaces.assign(surfaces, surfaces + n);
        rd.raws.assign(raws, raws + n);
        rd.pieces.clear();
        rd.in_place.clear();
        if (pieces) {
            rd.pieces.assign(pieces, pieces + n);
        }
        if (in_place) {
            rd.in_place.assign(in_place, in_place + n);
        }
        for (size_t i = 0; i < n; i++) {
            const bool placed = in_place && !in_place[i].pieces.empty();
            ok[i] = placed || !fill || surfaces[i].covers_all_bytes() || (*fill)(i, raws[i]->data());
            if (!ok[i]) {
                rd.ids[i] = 0;
            }
        }
        job->read = true;
        render_reads_pending_[rd.ticket] = render_thread_->posted + 1;
        for (const auto &from : rd.pieces) {
            reads_queued(from, render_thread_->posted + 1);
        }
        render_post();
        read_kind(rd.ticket, {});
        if (into_memory) {
            reads_into_memory_.insert(rd.ticket);
        }
        return rd.ticket;
    }
    const uint64_t ticket =
        (render_sync("read_targets_async"), renderer_)->read_targets_async(n, ids, surfaces, raws, ok, pieces, fill,
                                                                           in_place);
    if (render_thread_ && ticket) {
        read_kind(ticket, {});
        if (into_memory) {
            reads_into_memory_.insert(ticket);
        }
    }
    return ticket;
}

void Core::set_gpu_ram(void *base, uint64_t size)
{
    if (renderer_ && (gpu_ram_span_ = (render_sync("set_gpu_ram"), renderer_)->set_gpu_ram(base, size))) {
        gpu_ram_ = static_cast<const uint8_t *>(base);
        gpu_ram_size_ = size;
    }
}

bool Core::reads_done(uint64_t ticket)
{
    /* Not while a queued draw is to read from it, or to make it. */
    if (render_pending(render_reads_pending_, ticket) || render_pending(render_tickets_pending_, ticket)) {
        return false;
    }
    if (!renderer_) {
        return true;
    }
    /* Both before asking: a change meanwhile shows next time. */
    const uint64_t progress = renderer_->reads_progress();
    const uint64_t ran = render_thread_ ? render_thread_->ran.load(std::memory_order_acquire) : 0;
    if (!progress || progress != reads_not_done_progress_ || ran != reads_not_done_ran_) {
        reads_not_done_.clear();
        reads_not_done_progress_ = progress;
        reads_not_done_ran_ = ran;
    } else if (std::find(reads_not_done_.begin(), reads_not_done_.end(), ticket) != reads_not_done_.end()) {
        return false;
    }
    if (renderer_->reads_done(ticket)) {
        return true;
    }
    if (progress && reads_not_done_.size() < 16) {
        reads_not_done_.push_back(ticket);
    }
    return false;
}

bool Core::draws_from_read(uint64_t ticket, size_t index)
{
    /*
     * Of reads made by calls that wait for the render thread, or queued draws': their write-backs, of storage
     * buffers each (DrawInput::written_ranges).
     */
    if (auto it = read_kinds_.find(ticket); it != read_kinds_.end()) {
        return index < it->second.size();
    }
    if (render_pending(render_tickets_pending_, ticket)) {
        auto it = render_written_ranges_.find(ticket);
        return it != render_written_ranges_.end() && index < it->second.size();
    }
    RenderLock lock(*this);
    return renderer_ && renderer_->draws_from_read(ticket, index);
}

bool Core::claim_read(uint64_t ticket, size_t index, uint64_t offset, uint64_t size, bool whole)
{
    /*
     * For the next draw or dispatch (render_serial_ then): those queued before leave it. Of a queued draw's
     * write-back: whole storage buffers, of their sizes (Renderer::claim_read's); claimed just before that one.
     */
    /* Or a write-back known here (read_kinds_), queued or not: claimed with the next draw too. */
    auto known = read_kinds_.find(ticket);
    if (render_thread_ && known != read_kinds_.end()) {
        if (index >= known->second.size()) {
            return false;
        }
        const uint64_t bytes = known->second[index];
        if (whole ? offset != 0 || bytes != size : bytes < offset + size) {
            return false;
        }
        render_thread_->claims.push_back({ ticket, index, offset, size, whole });
        return true;
    }
    if (render_pending(render_tickets_pending_, ticket)) {
        auto it = render_written_ranges_.find(ticket);
        if (it == render_written_ranges_.end() || index >= it->second.size()) {
            return false;
        }
        const uint64_t bytes = it->second[index].second;
        if (whole ? offset != 0 || bytes != size : bytes < offset + size) {
            return false;
        }
        render_thread_->claims.push_back({ ticket, index, offset, size, whole });
        return true;
    }
    RenderLock lock(*this);
    return renderer_ && renderer_->claim_read(ticket, index, offset, size, whole, render_serial_ + 1);
}

uint64_t Core::reads_started(uint64_t ticket)
{
    return renderer_ ? (render_sync("reads_started"), renderer_)->reads_started(ticket) : 0;
}

uint64_t Core::samples_started(uint64_t ticket)
{
    return renderer_ ? (render_sync("samples_started"), renderer_)->samples_started(ticket) : 0;
}

bool Core::wait_done(uint64_t token, uint64_t ns)
{
    /* Of a batch committed (reads_started): needs not the render thread. Also of vCPU threads. */
    return !renderer_ || renderer_->wait_done(token, ns);
}

void Core::finish_reads(uint64_t ticket)
{
    read_kinds_.erase(ticket);
    reads_into_memory_.erase(ticket);
    if (renderer_) {
        claims_before_finish(ticket);
        (render_sync("finish_reads"), renderer_)->finish_reads(ticket);
    }
}

bool Core::finish_reads_to(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use,
                           const std::function<void(std::vector<Renderer::ReadAdopt> &)> &adopt)
{
    read_kinds_.erase(ticket);
    reads_into_memory_.erase(ticket);
    if (renderer_) {
        claims_before_finish(ticket);
    }
    /*
     * Done, and nothing queued uses it: its bytes taken here, its buffers given back in order after the jobs
     * queued (nothing after them uses it either), not waiting for them.
     */
    if (render_thread_ && renderer_ && use && reads_done(ticket) && renderer_->take_reads(ticket, use)) {
        RenderThread::Job &job = render_job();
        job.op = RenderThread::Job::Op::release_reads;
        job.target = ticket;
        job.adopts.clear();
        if (adopt) {
            adopt(job.adopts);
        }
        render_post();
        return true;
    }
    return renderer_ && (render_sync("finish_reads_to"), renderer_)->finish_reads_to(ticket, use);
}

void Core::claims_before_finish(uint64_t ticket)
{
    if (!render_thread_) {
        return;
    }
    auto &claims = render_thread_->claims;
    if (std::none_of(claims.begin(), claims.end(), [&](const RenderThread::Claim &c) { return c.ticket == ticket; })) {
        return;
    }
    render_sync("claims_before_finish");
    std::vector<RenderThread::Claim> now;
    for (size_t i = 0; i < claims.size();) {
        if (claims[i].ticket == ticket) {
            now.push_back(claims[i]);
            claims.erase(claims.begin() + i);
        } else {
            i++;
        }
    }
    render_claim(now, render_serial_ + 1);
}

bool Core::upload_target_over_reads(uint64_t id, uint32_t format, const Surface &surface,
                                    std::vector<uint8_t> &raw, uint64_t size,
                                    const std::vector<Renderer::ReadPiece> &pieces)
{
    /*
     * In order after the draws queued, as upload_target_from_read: of reads not finished (read_kinds_), of a
     * format the renderer makes; not waiting for the render thread to run all queued before it (a heavy frame making
     * ~60 targets so, where other targets were, waited ~35 us for each).
     */
    if (render_thread_ && renderer_ && renderer_->supports_target(format) &&
        std::all_of(pieces.begin(), pieces.end(),
                    [&](const Renderer::ReadPiece &p) { return read_kinds_.count(p.ticket) != 0; })) {
        RenderThread::Job *job = &render_job();
        job->op = RenderThread::Job::Op::over_reads;
        job->target = id;
        job->format = format;
        job->surface = surface;
        job->raw.swap(raw);
        job->from_size = size;
        job->pieces = pieces;
        reads_queued(pieces, render_thread_->posted + 1);
        render_targets_pending_[id] = render_made_pending_[id] = render_thread_->posted + 1;
        render_made_formats_[id] = format;
        render_depth_formats_[id] = std::max(renderer_->depth_format(format), 0);
        render_post();
        return true;
    }
    return renderer_ && (render_sync("upload_target_over_reads"), renderer_)->upload_target_over_reads(id, format,
                                                                                                       surface, raw,
                                                                                                       size, pieces);
}

bool Core::upload_volume_over_reads(const TextureData &t, const ReadBytes &raw,
                                    const std::vector<Renderer::ReadPiece> &pieces,
                                    const std::vector<TextureVolumeLevel> &levels)
{
    return renderer_ && (render_sync("upload_volume_over_reads"), renderer_)->upload_volume_over_reads(t, raw, pieces,
                                                                                                       levels);
}

bool Core::upload_target_from_read(uint64_t id, uint32_t format, const Surface &surface, uint64_t ticket,
                                   size_t index, uint64_t offset, uint64_t size)
{
    /*
     * In order after the draws queued, as make_target: of a read not finished (read_kinds_; finish_reads
     * waits for the render thread before the renderer lets it go), of a format the renderer makes, the bytes in a
     * range of it the caller found; that it brings them, as the caller takes the read's ok (else logged).
     */
    if (render_thread_ && renderer_ && read_kinds_.count(ticket) && renderer_->supports_target(format)) {
        RenderThread::Job *job = &render_job();
        job->op = RenderThread::Job::Op::from_read;
        job->target = id;
        job->format = format;
        job->surface = surface;
        job->from_ticket = ticket;
        job->from_index = index;
        job->from_offset = offset;
        job->from_size = size;
        if (reads_into_memory_.count(ticket)) {
            render_reads_pending_[ticket] = render_thread_->posted + 1;
        }
        render_targets_pending_[id] = render_made_pending_[id] = render_thread_->posted + 1;
        render_made_formats_[id] = format;
        render_depth_formats_[id] = std::max(renderer_->depth_format(format), 0);
        render_post();
        return true;
    }
    return renderer_ && (render_sync("upload_target_from_read"), renderer_)->upload_target_from_read(id, format,
                                                                                                     surface, ticket,
                                                                                                     index, offset,
                                                                                                     size);
}

void Core::clear_target(uint64_t id, const TargetClear &clear)
{
    if (!renderer_) {
        return;
    }
    /* In order after the draws queued; what is in the target is read only after render_sync. */
    if (render_thread_) {
        RenderThread::Job *job = &render_job();
        job->op = RenderThread::Job::Op::clear_target;
        job->target = id;
        job->clear = clear;
        render_post();
        return;
    }
    (render_sync("clear_target"), renderer_)->clear_target(id, clear);
}

uint64_t Core::make_predicate(uint32_t condition, const uint64_t tickets[2],
                              const std::optional<uint32_t> payloads[2], const uint64_t values[2])
{
    /*
     * In order after the draws queued, by an id of ours, when the renderer makes them so (asked once): what
     * asks for its value waits for the render thread.
     */
    if (render_thread_ && renderer_ && condition >= 2 && condition <= 4) {
        if (predicates_as_ < 0) {
            predicates_as_ = (render_sync("predicates_as"), renderer_)->predicates_as();
        }
        if (predicates_as_) {
            const uint64_t id = next_render_ticket_++;
            RenderThread::Job *job = &render_job();
            job->op = RenderThread::Job::Op::predicate;
            job->target = id;
            job->condition = condition;
            for (int k = 0; k < 2; k++) {
                job->tickets[k] = tickets[k];
                job->values[k] = values[k];
                job->payloads[k] = payloads[k];
            }
            render_post();
            return id;
        }
    }
    return renderer_ ? (render_sync("make_predicate"), renderer_)->make_predicate(condition, tickets, payloads,
                                                                                  values) : 0;
}

bool Core::predicate_value(uint64_t id)
{
    return !renderer_ || (render_sync("predicate_value"), renderer_)->predicate_value(id);
}

bool Core::copy_target(uint64_t src, uint64_t dst, uint32_t sx, uint32_t sy, uint32_t dx, uint32_t dy, uint32_t w,
                       uint32_t h)
{
    /*
     * In order after the draws queued, not waiting for them: when the renderer is sure to do it, as it does
     * when both are its colour targets of the same texel format (each its surface's size: the cache has them) and
     * the rectangles in them (or the texture could not be made: logged).
     */
    if (render_thread_ && renderer_ && src != dst && w && h) {
        uint32_t sw, sh, sf, dw, dh, df;
        if (targets_.target_size(src, sw, sh, sf) && targets_.target_size(dst, dw, dh, df)) {
            const uint32_t pf = renderer_->target_pixel_format(sf);
            if (pf && pf == renderer_->target_pixel_format(df) && uint64_t(sx) + w <= sw && uint64_t(sy) + h <= sh &&
                uint64_t(dx) + w <= dw && uint64_t(dy) + h <= dh) {
                RenderThread::Job *job = &render_job();
                job->op = RenderThread::Job::Op::copy;
                job->target = dst;
                job->copy_from = src;
                const uint32_t rect[6] = { sx, sy, dx, dy, w, h };
                std::copy(std::begin(rect), std::end(rect), job->copy);
                render_post();
                return true;
            }
        }
    }
    return renderer_ && (render_sync("copy_target"), renderer_)->copy_target(src, dst, sx, sy, dx, dy, w, h);
}

bool Core::blit_target(uint64_t src, uint64_t dst, const TargetBlit &blit)
{
    /* In order after the draws queued, as copy_target: the renderer is sure to do it (if Metal makes the pipeline). */
    uint32_t sw, sh, sf, dw, dh, df;
    if (!renderer_ || src == dst || !targets_.target_size(src, sw, sh, sf) ||
        !targets_.target_size(dst, dw, dh, df) || !renderer_->can_blit_target(sf, df, blit.filter) ||
        !blit.width || !blit.height || blit.width > sw || blit.height > sh || blit.x0 >= blit.x1 ||
        blit.y0 >= blit.y1 || blit.x1 > dw || blit.y1 > dh) {
        return false;
    }
    if (render_thread_) {
        RenderThread::Job *job = &render_job();
        job->op = RenderThread::Job::Op::blit;
        job->target = dst;
        job->copy_from = src;
        job->blit = blit;
        render_post();
        return true;
    }
    return renderer_->blit_target(src, dst, blit);
}

bool Core::clear_depth_target(const DepthClear &clear)
{
    if (!renderer_) {
        return false;
    }
    /*
     * In order after the draws queued, cleared as the renderer says of the format (depth_format): it fails
     * of no other (but a texture not made, as a draw's, or too large). It makes the target as draws do
     * (has_depth_target).
     */
    const int has_depth = renderer_->depth_format(clear.format);
    if (render_thread_ && has_depth >= 0 && clear.width && clear.height &&
        std::max(clear.width, clear.height) <= kMaxTextureSize) {
        RenderThread::Job *job = &render_job();
        job->op = RenderThread::Job::Op::clear_depth;
        job->depth_clear = clear;
        render_targets_pending_[clear.key] = render_made_pending_[clear.key] = render_thread_->posted + 1;
        render_made_formats_[clear.key] = clear.format;
        render_depth_formats_[clear.key] = has_depth;
        render_post();
        return true;
    }
    return (render_sync("clear_depth_target"), renderer_)->clear_depth_target(clear);
}

void Core::reset_samples()
{
    if (!renderer_) {
        return;
    }
    /* In order after the draws queued: what reads the counts waits for the render thread first. */
    if (render_thread_) {
        render_job().op = RenderThread::Job::Op::reset_samples;
        render_post();
        return;
    }
    (render_sync("reset_samples"), renderer_)->reset_samples();
}

bool Core::samples_passed(uint64_t &count)
{
    if (!renderer_) {
        return false;
    }
    return (render_sync("samples_passed"), renderer_)->samples_passed(count);
}

void Core::reset_counter(Counter c)
{
    if (!renderer_) {
        return;
    }
    primitives_counted_ |= c == Counter::kPrimitivesOut || c == Counter::kClipperPrimitives;
    (render_sync("reset_counter"), renderer_)->reset_counter(c);
}

void Core::count_counter(Counter c, uint64_t n)
{
    if (!renderer_) {
        return;
    }
    if (render_thread_) {
        RenderThread::Job *job = &render_job();
        job->op = RenderThread::Job::Op::count;
        job->format = uint32_t(c);
        job->from_size = n;
        render_post();
        return;
    }
    (render_sync("count_counter"), renderer_)->count_counter(c, n);
}

bool Core::counter(Counter c, uint64_t &count)
{
    if (!renderer_) {
        return false;
    }
    primitives_counted_ |= c == Counter::kPrimitivesOut || c == Counter::kClipperPrimitives;
    return (render_sync("counter"), renderer_)->counter(c, count);
}

uint64_t Core::samples_passed_async()
{
    /* In order after the draws queued, by a ticket of ours: what waits for it waits for the render thread. */
    if (render_thread_ && renderer_ && renderer_->async_samples_as()) {
        const uint64_t ticket = next_render_ticket_++;
        RenderThread::Job *job = &render_job();
        job->op = RenderThread::Job::Op::samples;
        job->target = ticket;
        render_post();
        return ticket;
    }
    return renderer_ ? (render_sync("samples_passed_async"), renderer_)->samples_passed_async() : 0;
}

bool Core::samples_done(uint64_t ticket)
{
    return !renderer_ || (render_sync("samples_done"), renderer_)->samples_done(ticket);
}

uint64_t Core::finish_samples(uint64_t ticket)
{
    return renderer_ ? (render_sync("finish_samples"), renderer_)->finish_samples(ticket) : 0;
}

void Core::drop_target(uint64_t id)
{
    if (!renderer_) {
        return;
    }
    /* In order after the draws queued (no draw after uses it: ids are not used again). */
    if (render_thread_) {
        RenderThread::Job *job = &render_job();
        job->drop = id;
        render_targets_pending_[id] = render_thread_->posted + 1;
        render_depth_formats_[id] = 0;
        render_post();
        return;
    }
    (render_sync("drop_target"), renderer_)->drop_target(id);
}

uint64_t Core::timestamp() const
{
    if (host_.timestamp) {
        return host_.timestamp(host_.opaque);
    }
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

void Core::vlog(const char *fmt, va_list ap)
{
    char buf[512];
    vsnprintf(buf, sizeof(buf), fmt, ap);
    host_.log(host_.opaque, buf);
}

void Core::log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vlog(fmt, ap);
    va_end(ap);
}

void Core::log_once(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::lock_guard lock(logged_mutex_); /* also of the render thread */
    if (logged_.insert(buf).second) {
        host_.log(host_.opaque, buf);
    }
}

void take_room(DrawInput &to, DrawInput &from)
{
    const auto take = [](auto &a, auto &b) {
        b.clear();
        a.swap(b);
    };
    take(to.uniform_ranges, from.uniform_ranges);
    take(to.uniform_updates, from.uniform_updates);
    take(to.uniform_bytes, from.uniform_bytes);
    take(to.uniform_drops, from.uniform_drops);
    take(to.textures, from.textures);
    take(to.storage_buffers, from.storage_buffers);
    take(to.images, from.images);
    take(to.written_ranges, from.written_ranges);
}

void reset_input(DrawInput &in)
{
    static_assert(sizeof(DrawInput) == 6056, "a field added to DrawInput or what it holds: reset it here");
    /* Byte buffers larger than this freed, not kept (a pooled input each). */
    constexpr size_t kKeep = 1 << 20;
    const auto keep = [](auto &v) {
        if (v.capacity() > kKeep) {
            std::remove_reference_t<decltype(v)>().swap(v);
        } else {
            v.clear();
        }
    };
    in.serial = 0;
    in.kept_marker = 0;
    in.uniform_ranges.clear();
    in.uniform_updates.clear();
    keep(in.uniform_bytes);
    in.uniform_drops.clear();
    in.textures.clear();
    in.storage_buffers.clear();
    in.images.clear();
    in.pipeline = nullptr;
    in.regs = nullptr;
    in.host_dirty = nullptr;
    in.host_groups = nullptr;
    in.call = DrawCall{};
    in.layer = 0;
    in.layer_cull = false;
    keep(in.indices);
    in.index_region = in.index_seq = 0;
    in.index_offset = in.index_size = 0;
    for (uint32_t touched = in.streams_touched; touched; touched &= touched - 1) {
        VertexStreamData &s = in.streams[__builtin_ctz(touched)];
        ReadBytes data = std::move(s.data);
        keep(data);
        s = VertexStreamData{};
        s.data = std::move(data);
    }
    in.streams_touched = 0;
    in.targets = {};
    in.depth_target = {};
    in.into_presented = false;
    in.into_redrawn = false;
    in.replaced = in.replaced_width = in.replaced_height = 0;
    /* Set only for a draw that streams out (gather_stream_out): else as reset. */
    if (in.stream_out) {
        for (StreamOutData &b : in.stream_out_buffers) {
            b = StreamOutData{};
        }
    }
    in.stream_out = in.stream_out_placed = false;
    in.stream_out_primitives = {};
    in.stream_out_needed = {};
    in.predicate = 0;
    in.conservative_dilation = 0;
    in.texture_barriers = 0;
    in.more_layers = false;
    in.written_ticket = 0;
    in.written_ranges.clear();
    in.streams_same = in.uniforms_same = false;
    in.streams_id = in.uniforms_id = 0;
}

void reset_input(ComputeInput &in)
{
    static_assert(sizeof(ComputeInput) == 240, "a field added to ComputeInput or what it holds: reset it here");
    constexpr size_t kKeep = 1 << 20;
    in.serial = 0;
    in.kept_marker = 0;
    in.uniform_ranges.clear();
    in.uniform_updates.clear();
    if (in.uniform_bytes.capacity() > kKeep) {
        ReadBytes().swap(in.uniform_bytes);
    } else {
        in.uniform_bytes.clear();
    }
    in.uniform_drops.clear();
    in.textures.clear();
    in.storage_buffers.clear();
    in.images.clear();
    in.pipeline = nullptr;
    in.grid = {};
    in.written_ticket = 0;
    in.written_ranges.clear();
}

/* (std::swap makes a third of them, its lists moved and freed each time: twice for each stream of each draw.) */
static void swap_stream(VertexStreamData &a, VertexStreamData &b)
{
    static_assert(sizeof(VertexStreamData) == 152, "a field added to VertexStreamData: swap it here");
    std::swap(a.enabled, b.enabled);
    std::swap(a.stride, b.stride);
    std::swap(a.divisor, b.divisor);
    a.data.swap(b.data);
    std::swap(a.size, b.size);
    std::swap(a.region, b.region);
    std::swap(a.region_offset, b.region_offset);
    std::swap(a.used, b.used);
    std::swap(a.read_ticket, b.read_ticket);
    std::swap(a.read_offset, b.read_offset);
    std::swap(a.read_index, b.read_index);
    a.pieces.swap(b.pieces);
    std::swap(a.fetch, b.fetch);
    a.zero.swap(b.zero);
}

void swap_streams(DrawInput &a, DrawInput &b)
{
    for (uint32_t t = a.streams_touched | b.streams_touched; t; t &= t - 1) {
        const uint32_t j = __builtin_ctz(t);
        swap_stream(a.streams[j], b.streams[j]);
    }
    std::swap(a.streams_touched, b.streams_touched);
}

void copy_streams(DrawInput &to, const DrawInput &from)
{
    for (uint32_t t = to.streams_touched | from.streams_touched; t; t &= t - 1) {
        const uint32_t j = __builtin_ctz(t);
        to.streams[j] = from.streams[j];
    }
    to.streams_touched = from.streams_touched;
}

void renew_input(DrawInput &in)
{
    DrawInput fresh;
    take_room(fresh, in);
    in = std::move(fresh);
}

} // namespace tegra_gpu

using tegra_gpu::Core;

struct TegraGpuCore {
    Core core;
};

extern "C" {

TegraGpuCore *tegra_gpu_core_new(const TegraGpuHost *host)
{
    return new TegraGpuCore{ Core(*host) };
}

void tegra_gpu_core_free(TegraGpuCore *core)
{
    delete core;
}

void tegra_gpu_core_set_gpu_ram(TegraGpuCore *core, void *base, uint64_t size)
{
    core->core.set_gpu_ram(base, size);
}

bool tegra_gpu_core_init_gl(TegraGpuCore *core, const char *drm_device)
{
    return core->core.init_gl(drm_device ? drm_device : "");
}

void tegra_gpu_core_set_shader_dump_dir(TegraGpuCore *core, const char *dir)
{
    if (!dir || !*dir) {
        dir = std::getenv("TEGRA_GPU_SHADER_DUMP_DIR");
    }
    std::string path = dir ? dir : "";
    if (!path.empty() && path.back() != '/') {
        path += '/';
    }
    core->core.shaders().set_dump_dir(path);
}

void tegra_gpu_core_set_shader_cache(TegraGpuCore *core, uint64_t pdb, const char *path)
{
    core->core.shaders().set_disk_cache(pdb, path ? path : "");
}

void tegra_gpu_core_set_trace(TegraGpuCore *core, bool enable)
{
    core->core.set_trace(enable);
}

void tegra_gpu_core_submit(TegraGpuCore *core, const TegraGpuChannelDesc *desc,
                           uint32_t get, uint32_t put)
{
    core->core.submit(*desc, get, put);
}

void tegra_gpu_core_submit_entries(TegraGpuCore *core, const TegraGpuChannelDesc *desc,
                                   const uint64_t *entries, uint32_t count)
{
    core->core.submit_entries(*desc, entries, count);
}

void tegra_gpu_core_submit_prefetched(TegraGpuCore *core, const TegraGpuChannelDesc *desc, const uint64_t *entries,
                                      uint32_t count, const uint32_t *words, uint32_t prefetched)
{
    core->core.submit_entries(*desc, entries, count, words, prefetched);
}

void tegra_gpu_core_wait_syncpt(TegraGpuCore *core, const TegraGpuChannelDesc *desc, uint32_t id, uint32_t threshold)
{
    core->core.wait_syncpt(*desc, id, threshold);
}

void tegra_gpu_core_go_on(TegraGpuCore *core, uint32_t id)
{
    core->core.go_on(id);
}

bool tegra_gpu_core_channel_waiting(TegraGpuCore *core, uint32_t id)
{
    return core->core.channel_waiting(id);
}

bool tegra_gpu_core_hold_fence(TegraGpuCore *core, uint32_t channel, uint32_t id, uint32_t value)
{
    return core->core.hold_fence(channel, id, value);
}

void tegra_gpu_core_close_channel(TegraGpuCore *core, uint32_t id)
{
    core->core.close_channel(id);
}

bool tegra_gpu_core_resume(TegraGpuCore *core)
{
    return core->core.resume(true);
}

void tegra_gpu_core_resume_unsatisfied(TegraGpuCore *core)
{
    while (core->core.resume(true, true)) {
    }
}

void tegra_gpu_core_cpu_access(TegraGpuCore *core, uint64_t addr, uint64_t len)
{
    core->core.targets().cpu_access(addr, len);
}

void tegra_gpu_core_unmap(TegraGpuCore *core, uint64_t pdb, uint64_t addr, uint64_t len)
{
    core->core.targets().unmap(pdb, addr, len);
}

uint64_t tegra_gpu_core_cpu_access_begin(TegraGpuCore *core, uint64_t addr, uint64_t len)
{
    return core->core.targets().cpu_access_begin(addr, len);
}

bool tegra_gpu_core_cpu_access_wait(TegraGpuCore *core, uint64_t token, uint64_t ns)
{
    return core->core.wait_done(token, ns);
}

bool tegra_gpu_core_trace_start(TegraGpuCore *core, const char *path, const uint64_t *regions,
                                uint32_t count)
{
    return core->core.trace_start(path, regions, count);
}

void tegra_gpu_core_trace_present(TegraGpuCore *core, const TegraGpuTracePresent *present,
                                  const uint64_t *pages)
{
    core->core.trace_present(*present, pages);
}

void tegra_gpu_core_trace_stop(TegraGpuCore *core)
{
    core->core.trace_stop();
}

void tegra_gpu_core_set_presenter(TegraGpuCore *core, TegraGpuPresenter fn, void *ctx)
{
    core->core.set_presenter(fn, ctx);
}

bool tegra_gpu_core_present(TegraGpuCore *core, uint64_t pdb, uint64_t va, uint32_t width, uint32_t height,
                            uint32_t pitch, bool block_linear, uint32_t block_height_log2, const int32_t crop[4],
                            uint32_t transform, uint32_t layer)
{
    tegra_gpu::Surface s;
    s.address = va;
    s.width = width;
    s.height = height;
    s.bytes_per_pixel = 4;
    s.pitch_linear = !block_linear;
    s.pitch = pitch;
    s.block_height_log2 = block_linear ? block_height_log2 : 0;
    return core->core.present(pdb, s, crop, transform, layer);
}

bool tegra_gpu_core_capture(TegraGpuCore *core, uint64_t pdb, uint64_t va, uint32_t width, uint32_t height,
                            uint32_t pitch, bool block_linear, uint32_t block_height_log2, uint32_t layer,
                            TegraGpuPresenter fn, void *ctx)
{
    tegra_gpu::Surface s;
    s.address = va;
    s.width = width;
    s.height = height;
    s.bytes_per_pixel = 4;
    s.pitch_linear = !block_linear;
    s.pitch = pitch;
    s.block_height_log2 = block_linear ? block_height_log2 : 0;
    return core->core.capture(pdb, s, layer, fn, ctx);
}

void tegra_gpu_core_set_trace_version(TegraGpuCore *core, uint32_t version)
{
    core->core.set_trace_version(version);
}

bool tegra_gpu_core_load_state(TegraGpuCore *core, const void *data, uint64_t size)
{
    const auto *p = static_cast<const uint8_t *>(data);
    return core->core.load_state(p, p + size);
}

} // extern "C"
