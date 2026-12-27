/*
 * Tegra X1 GM20B GPU core.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstdarg>
#include <cstdint>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <thread>
#include <tuple>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "channel.h"
#include "gpu_core.h"
#include "renderer.h"
#include "shader.h"
#include "targets.h"


struct TegraGpuTracePresent;

namespace tegra_gpu {

class TraceRecorder;
/* (Core's constructor is inline, where the recorder is incomplete.) */
struct TraceRecorderDeleter {
    void operator()(TraceRecorder *recorder) const;
};

class Core {
public:
    explicit Core(const TegraGpuHost &host) : host_(host), shaders_(*this), targets_(*this) {}
    ~Core();

    bool init_gl(const std::string &drm_device);
    /* Whether draws can be executed. */
    bool has_renderer() const { return renderer_ != nullptr; }
    /* Execute a draw on the renderer's thread; false if nothing was drawn. */
    /* @pdb: the address space drawing (whose disk cache takes the pipeline states the draw made). */
    /*
     * @reused: the caller draws @input again (another layer); else, with the render thread, its data may be
     * taken (what it reads after: its targets, call and outputs, which such draws have none of).
     */
    bool draw(DrawInput &input, uint64_t pdb, bool reused = false);
    /*
     * Where the engine makes its next draw's input (reset_input): drawn by the render thread, it is handed to
     * it as it is (no copy of its 5 KB), and this becomes another, with what the engine reads after the draw (its
     * targets, call, written ranges). Valid until the next draw.
     */
    DrawInput &draw_input() { return *draw_input_; }
    /* Run a compute dispatch on the renderer; false if it was not run. */
    bool dispatch(ComputeInput &input);
    /* Renderer::prepare; false without a renderer. */
    bool prepare_pipelines(const std::vector<const GraphicsPipeline *> &pipelines,
                           const std::vector<std::vector<uint8_t>> &states, std::vector<bool> &used);
    /* Renderer::prepare_compute. */
    void prepare_compute(const std::vector<const ComputePipeline *> &pipelines);
    /*
     * Of engine @regs, the numbers of the last sets it handed over (DrawInput), kept by Core (kept_inputs_): streams
     * and constant buffer ranges; 0 if none.
     */
    struct SentSets {
        uint64_t streams = 0, uniforms = 0;
    };
    const SentSets &sets_sent(const EngineRegs *regs) const
    {
        static const SentSets none;
        /* (The last engine's looked up once: asked a few times each draw.) */
        if (regs == sent_for_) {
            return *sent_last_;
        }
        const auto it = sets_sent_.find(regs);
        if (it == sets_sent_.end()) {
            return none;
        }
        sent_for_ = regs;
        sent_last_ = &it->second;
        return it->second;
    }
    /*
     * A number for a set an engine hands over (sets_sent's), never given before: Core's own, as engines come
     * and go (a class bound again) and a new one at an old one's address must not match what that one sent.
     */
    uint64_t new_set_id() { return ++set_ids_; }
    /* These two: the renderer's answer kept apart from what its draws touch (no RenderLock). */
    bool has_texture(uint64_t key, uint64_t seq) const
    {
        /*
         * Answered yes for @seq since the renderer's pins last ended (pins_): pinned by that answer, so still
         * there, as it was unless sent again since (forget_textures, revalidate_texture). Not asked again: its lock and
         * table are the render thread's too.
         */
        HasMemo &m = has_memo_[(key * 0x9E3779B97F4A7C15ull) >> 52];
        if (m.key == key && m.seq == seq && m.pins == pins_) {
            return true;
        }
        render_pending_sync(render_textures_pending_, key, "has_texture");
        const bool has = renderer_ && renderer_->has_texture(key, seq);
        if (has) {
            m = { key, seq, pins_ };
        }
        return has;
    }
    bool kept_buffer(uint64_t key, uint64_t &seq, uint64_t &size) const
    {
        return renderer_ && renderer_->kept_buffer(key, seq, size);
    }
    /*
     * Constant buffer regions (ShaderResources::UniformRange) an engine no longer keeps: dropped by the
     * renderer before the next draw or dispatch handed over (uniform_drops). A region's number, from 1, never reused.
     */
    void drop_uniform_region(uint64_t region) { uniform_drops_.push_back(region); }
    uint64_t next_uniform_region() { return ++uniform_regions_made_; }
    /* The 3D engine registers the renderer reads (Renderer::host_registers), as runs. */
    void host_registers(std::vector<std::pair<uint32_t, uint32_t>> &out) const
    {
        if (renderer_) {
            renderer_->host_registers(out);
        }
    }
    bool revalidate_texture(uint64_t key, uint64_t seq, uint64_t hash)
    {
        forget_texture(key);
        render_pending_sync(render_textures_pending_, key, "revalidate_texture");
        RenderLock lock(*this);
        return renderer_ && renderer_->revalidate_texture(key, seq, hash);
    }
    bool has_depth_target(uint64_t key, uint32_t width, uint32_t height) const
    {
        /* One a queued draw draws to: as it makes it (get_depth_target's). Else no RenderLock (has_texture's). */
        if (render_pending(render_targets_pending_, key)) {
            auto it = render_depth_formats_.find(key);
            if (it != render_depth_formats_.end() && it->second >= 0) {
                return it->second;
            }
            render_sync("has_depth_target");
        }
        return renderer_ && renderer_->has_depth_target(key, width, height);
    }
    ShaderCache &shaders() { return shaders_; }

    /* Render targets, run on the renderer's thread. */
    RenderTargetCache &targets() { return targets_; }
    bool supports_target(uint32_t format) const
    {
        return renderer_ && renderer_->supports_target(format);
    }
    /* (With the render thread, @raw's bytes are taken: it uploads them.) */
    void upload_target(uint64_t id, uint32_t format, const Surface &surface, std::vector<uint8_t> *raw);
    bool read_target(uint64_t id, const Surface &surface, std::vector<uint8_t> &raw);
    /* tegra_gpu_core_set_presenter, tegra_gpu_core_present. */
    void set_presenter(TegraGpuPresenter fn, void *ctx)
    {
        presenter_ = fn;
        presenter_ctx_ = ctx;
    }
    bool present(uint64_t pdb, const Surface &surface, const int32_t crop[4], uint32_t transform, uint32_t layer);
    /* tegra_gpu_core_capture. */
    bool capture(uint64_t pdb, const Surface &surface, uint32_t layer, TegraGpuPresenter fn, void *ctx);
    void read_targets(size_t n, const uint64_t *ids, const Surface *surfaces, std::vector<uint8_t> *const *raws,
                      bool *ok);
    bool reads_over_reads() const;
    uint64_t read_targets_async(size_t n, const uint64_t *ids, const Surface *surfaces,
                                std::vector<uint8_t> *const *raws, bool *ok,
                                const std::vector<Renderer::ReadPiece> *pieces = nullptr,
                                const Renderer::ReadFill *fill = nullptr,
                                const Renderer::ReadInPlace *in_place = nullptr);
    /*
     * tegra_gpu_core_set_gpu_ram; in_gpu_ram: whether [@p, @p + @len) is in it, in one of the renderer's spans
     * (and reads go there).
     */
    void set_gpu_ram(void *base, uint64_t size);
    bool in_gpu_ram(const void *p, size_t len) const
    {
        const auto *b = static_cast<const uint8_t *>(p);
        return gpu_ram_ && b >= gpu_ram_ && len && len <= gpu_ram_size_ &&
        size_t(b - gpu_ram_) <= gpu_ram_size_ - len &&
               size_t(b - gpu_ram_) / gpu_ram_span_ == (size_t(b - gpu_ram_) + len - 1) / gpu_ram_span_;
    }
    /* [@p, @p + @len) in GPU RAM as pieces each in one span (in_gpu_ram): their lengths, in order. */
    bool gpu_ram_pieces(const void *p, size_t len, std::vector<size_t> &out) const
    {
        const auto *b = static_cast<const uint8_t *>(p);
        out.clear();
        if (!gpu_ram_ || b < gpu_ram_ || !len || len > gpu_ram_size_ || size_t(b - gpu_ram_) > gpu_ram_size_ - len) {
            return false;
        }
        for (size_t at = b - gpu_ram_, end = at + len; at < end;) {
            const size_t n = std::min<size_t>(end, (at / gpu_ram_span_ + 1) * gpu_ram_span_) - at;
            out.push_back(n);
            at += n;
        }
        return true;
    }
    bool reads_done(uint64_t ticket);
    uint64_t reads_started(uint64_t ticket);
    /* The GPU given what is queued, not waiting for more: the submit under way goes on. */
    void start_queued();
    uint64_t samples_started(uint64_t ticket);
    bool draws_from_read(uint64_t ticket, size_t index);
    bool claim_read(uint64_t ticket, size_t index, uint64_t offset, uint64_t size, bool whole);
    bool wait_done(uint64_t token, uint64_t ns);
    void finish_reads(uint64_t ticket);
    /* @adopt, if given: after @use, the buffers the renderer is to keep (Renderer::ReadAdopt). */
    bool finish_reads_to(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use,
                         const std::function<void(std::vector<Renderer::ReadAdopt> &)> &adopt = nullptr);
    /* With the render thread, @raw's bytes may be taken. */
    bool upload_target_over_reads(uint64_t id, uint32_t format, const Surface &surface, std::vector<uint8_t> &raw,
                                  uint64_t size, const std::vector<Renderer::ReadPiece> &pieces);
    bool upload_target_from_read(uint64_t id, uint32_t format, const Surface &surface, uint64_t ticket,
                                 size_t index, uint64_t offset, uint64_t size);
    bool upload_volume_over_reads(const TextureData &t, const ReadBytes &raw,
                                  const std::vector<Renderer::ReadPiece> &pieces,
                                  const std::vector<TextureVolumeLevel> &levels);
    void clear_target(uint64_t id, const TargetClear &clear);
    /*
     * TEXTURE_BARRIER (and _TILED) methods of the 3D engine, its WAIT_FOR_IDLE and its invalidates of the texture data
     * cache, counted: texture reads after one see what was drawn before it. Without one, a draw's reads of a target its
     * pass draws into need not see that pass's earlier draws (Ryujinx's renderers barrier for these reads only at a
     * texture barrier too).
     */
    void texture_barrier() { texture_barriers_++; }
    uint64_t texture_barriers() const { return texture_barriers_; }
    /* Renderer::make_predicate, predicate_value. */
    uint64_t make_predicate(uint32_t condition, const uint64_t tickets[2], const std::optional<uint32_t> payloads[2],
                            const uint64_t values[2]);
    bool predicate_value(uint64_t id);
    /* Renderer::copy_target. */
    bool copy_target(uint64_t src, uint64_t dst, uint32_t sx, uint32_t sy, uint32_t dx, uint32_t dy, uint32_t w,
                     uint32_t h);
    /* Renderer::blit_target. */
    bool blit_target(uint64_t src, uint64_t dst, const TargetBlit &blit);
    bool can_blit_target(uint32_t from, uint32_t to, bool filter) const
    {
        return renderer_ && renderer_->can_blit_target(from, to, filter);
    }
    bool clear_depth_target(const DepthClear &clear);
    void reset_samples();
    bool samples_passed(uint64_t &count);
    uint64_t samples_passed_async();
    bool samples_done(uint64_t ticket);
    uint64_t finish_samples(uint64_t ticket);
    void reset_counter(Counter c); /* */
    void count_counter(Counter c, uint64_t n); /* in order after the draws queued */
    bool counter(Counter c, uint64_t &count);
    /* Whether the primitives drawn are counted (from the first reset or report on): with the indices on the CPU. */
    bool primitives_counted() const { return primitives_counted_; }
    void drop_target(uint64_t id);
    bool can_sample_target(uint64_t id, const TextureFormat &format) const
    {
        /*
         * Targets are made by calls that wait for the render thread or by queued jobs (render_made_pending_,
         * waited for), not by draws, and dropped in order after the draws queued (no draw after uses them): the
         * renderer's answer, kept apart from what its draws touch (no RenderLock, as has_texture's).
         */
        if (render_pending(render_made_pending_, id)) {
            /* As the queued job makes it (has_depth_target's), not waited for. */
            auto it = render_made_formats_.find(id);
            const int can = it != render_made_formats_.end() && renderer_
                                ? renderer_->can_sample_made_target(it->second, format)
                                : -1;
            if (can >= 0) {
                return can;
            }
            render_sync("can_sample_target");
        }
        return renderer_ && renderer_->can_sample_target(id, format);
    }

    bool opens_target(uint32_t target_format, const TextureFormat &format) const /* Renderer's */
    {
        return renderer_ && renderer_->opens_target(target_format, format);
    }

    const TegraGpuHost &host() const { return host_; }

    /* Traces (trace.cc, gpu_trace.h). */
    bool trace_start(const char *path, const uint64_t *regions, uint32_t count);
    void trace_stop();
    void trace_present(const TegraGpuTracePresent &present, const uint64_t *pages);
    void save_state(std::vector<uint8_t> &out);
    bool load_state(const uint8_t *p, const uint8_t *end);
    /* (traces) The version of the trace loaded from (its magic's digit). */
    uint32_t trace_version() const { return trace_version_; }
    void set_trace_version(uint32_t v) { trace_version_ = v; }
    bool trace() const { return trace_; }
    void set_trace(bool enable) { trace_ = enable; }

    /* GPFIFO entries [@get, @put) of the channel's ring. */
    void submit(const TegraGpuChannelDesc &desc, uint32_t get, uint32_t put);
    void submit_entries(const TegraGpuChannelDesc &desc, const uint64_t *entries, uint32_t count,
                        const uint32_t *words = nullptr, uint32_t prefetched = 0);
    /*
     * Channel::resume() each channel waiting on a semaphore acquire; true if one still waits. With @finish, what went
     * on is finished as a submission's is. @force: those waiting on a syncpoint too, and as if all were satisfied.
     */
    bool resume(bool finish = false, bool force = false);
    /* Channel::resume() of a channel waiting on a syncpoint, and what that lets go on. */
    void go_on(uint32_t id);
    /* The end of a submission: what is done lands, what was drawn can be seen, and the renderer starts on it. */
    void finish_submit();
    /* The channel is gone, with its engines' state and the work it holds. */
    void close_channel(uint32_t id);
    bool channel_waiting(uint32_t id) const
    {
        auto it = channels_.find(id);
        return it != channels_.end() && it->second && it->second->waiting();
    }
    /* Channel::hold_fence() of the channel. */
    bool hold_fence(uint32_t channel, uint32_t id, uint32_t value)
    {
        auto it = channels_.find(channel);
        return it != channels_.end() && it->second && it->second->hold_fence(id, value);
    }

    void syncpt_incr(uint32_t id)
    {
        targets_.make_visible();
        host_.syncpt_incr(host_.opaque, id);
    }
    /*
     * The GPU's semaphore releases, for the acquires (Channel::acquired) to know its own from the CPU's: the value
     * last released at physical address @pa, unless another address has taken its place.
     */
    void released(uint64_t pa, uint32_t value) { releases_[release_slot(pa)] = { pa, value }; }
    std::optional<uint32_t> last_release(uint64_t pa) const
    {
        const Release &r = releases_[release_slot(pa)];
        return r.pa == pa ? std::optional(r.value) : std::nullopt;
    }
    /* What is submitted to the channel from now on waits until the syncpoint reaches @threshold. */
    void wait_syncpt(const TegraGpuChannelDesc &desc, uint32_t id, uint32_t threshold)
    {
        bind_channel(desc).wait_syncpt(id, threshold);
    }
    uint64_t timestamp() const;

    void log(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
    void vlog(const char *fmt, va_list ap);
    /* The jobs queued for the render thread so far, and whether it ran the first @n of them (without one: yes). */
    uint64_t jobs_posted() const { return render_thread_ ? render_thread_->posted : 0; }
    bool jobs_ran(uint64_t n) const
    {
        return !render_thread_ || render_thread_->ran.load(std::memory_order_acquire) >= n;
    }
    /* Like log(), but each distinct message is only logged once. */
    void log_once(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

private:
    uint32_t trace_version_ = 2;
    /* present's and capture's: [@x, @x + @w) x [@y, @y + @h) of the target holding @surface to @fn. */
    bool show(uint64_t pdb, const Surface &surface, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
              uint32_t transform, uint32_t layer, TegraGpuPresenter fn, void *ctx);
    friend class TraceRecorder;
    Channel &bind_channel(const TegraGpuChannelDesc &desc);
    void trace_submit(const TegraGpuChannelDesc &desc, const uint64_t *entries, uint32_t count);
    /*
     * Submissions a syncpoint wait held as a trace was recorded: a replay has no such waits, so they are written once
     * they ran, after the memory they read then. trace_held: those that did (their fences are held no more; @all: all).
     */
    struct HeldTrace {
        TegraGpuChannelDesc desc;
        std::vector<uint64_t> entries;
    };
    std::vector<HeldTrace> held_traces_;
    void trace_held(bool all = false);
    void trace_close(uint32_t id);
    TegraGpuHost host_;
    std::unique_ptr<TraceRecorder, TraceRecorderDeleter> recorder_;
    bool trace_ = false;
    std::unordered_map<uint32_t, std::unique_ptr<Channel>> channels_;
    struct Release {
        uint64_t pa;
        uint32_t value;
    };
    static size_t release_slot(uint64_t pa) { return size_t((pa >> 2) * 0x9E3779B97F4A7C15ULL >> 52); }
    std::array<Release, 4096> releases_{}; /* released's */
    std::unordered_set<std::string> logged_;
    std::mutex logged_mutex_;
    ShaderCache shaders_;
    RenderTargetCache targets_;
    std::unique_ptr<Renderer> renderer_;
    std::vector<uint64_t> uniform_drops_; /* drop_uniform_region's, not yet handed over */
    uint64_t uniform_regions_made_ = 0;
    bool host_poison_ = false; /* SWVM_HOST_POISON=1: registers not sent poisoned on the render thread */
    std::vector<std::vector<uint8_t>> new_states_; /* Renderer::take_states */
    const uint8_t *gpu_ram_ = nullptr;
    uint64_t gpu_ram_size_ = 0, gpu_ram_span_ = 0;
    uint64_t texture_barriers_ = 0;
    uint64_t render_serial_ = 0; /* draws and dispatches given to the renderer (ShaderResources::serial) */
    /*
     * ShaderResources::kept_marker: the renderer's as the last draw or dispatch was handed over (the next one
     * is gathered after), the last one given, and whether the last draw is handed over again.
     */
    uint64_t kept_next_marker_ = 0, kept_job_marker_ = 0;
    bool kept_reuse_ = false;
    /*
     * Draws without outputs run on a thread of their own, in order (draw), as do dispatches, target drops,
     * clears and reads; every other call of the renderer first waits for those before it (render_sync), but for
     * the questions answered between draws (RenderLock) or from what the renderer keeps apart for them
     * (has_texture, kept_buffer, reads_done). On unless SWVM_RENDER_THREAD=0: without it all runs on the engine's
     * thread, in order, which tells a fault of the ordering from one of the renderer's.
     */
    struct RenderThread {
        std::thread thread;
        std::mutex mutex;
        std::condition_variable cv, done_cv;
        /* A draw queued: copies of what it reads (not value-initialized: made from the engine's). */
        /* A claim_read of a queued draw's write-back: made just before the draw or dispatch it is for. */
        struct Claim {
            uint64_t ticket, index, offset, size;
            bool whole;
        };
        struct Job {
            /*
             * The registers the renderer reads that changed since engine @source's last draw queued (of the
             * groups DrawInput::host_dirty), as (index, value): applied to the render thread's copy of them (mirrors)
             * before the draw. Its sets kept by engine (kept_input) too.
             */
            const EngineRegs *source = nullptr;
            std::vector<std::pair<uint32_t, uint32_t>> host_changes;
            std::unique_ptr<DrawInput> input = std::make_unique<DrawInput>(); /* by pointer: draw_input */
            std::vector<Renderer::ReadAdopt> adopts; /* of release_reads */
            uint64_t pdb;
            std::vector<Claim> claims;
            uint64_t drop = 0; /* not 0: drop_target of it, not a draw */
            /*
             * Not a draw either, with @op: upload_target of @target without bytes (made, for a caller that
             * sets all of it) or with them (@raw), upload_target_from_read of it (@from_ticket...),
             * upload_target_over_reads of it (@raw, @from_size, @pieces), clear_target of it (@clear), or
             * clear_depth_target (@depth_clear).
             */
            enum class Op : uint8_t {
                none,
                make_target,
                upload,
                from_read,
                over_reads,
                clear_target,
                clear_depth,
                flush, /* flush_async_to(target) */
                copy,  /* copy_target(copy_from, target, copy[0..5]) */
                blit,  /* blit_target(copy_from, target, blit) */
                reset_samples,
                samples,  /* samples_passed_async_as(target) */
                predicate, /* make_predicate_as(target, ...) */
                release_reads, /* release_reads(target) */
                count /* count_counter(Counter(format), from_size) */
            } op = Op::none;
            uint64_t target = 0;
            uint32_t format = 0;
            Surface surface;
            uint64_t from_ticket = 0, from_offset = 0, from_size = 0;
            uint64_t copy_from = 0;
            uint32_t copy[6] = {};
            TargetBlit blit{};
            uint32_t condition = 0;
            uint64_t tickets[2] = {}, values[2] = {};
            std::optional<uint32_t> payloads[2];
            size_t from_index = 0;
            std::vector<uint8_t> raw;
            std::vector<Renderer::ReadPiece> pieces;
            TargetClear clear;
            DepthClear depth_clear;
            std::unique_ptr<ComputeInput> compute; /* with dispatch: a dispatch of it, not a draw */
            bool dispatch = false;
            /* With read: read_targets_async of it (Read), not a draw. */
            struct Read {
                uint64_t ticket = 0;
                std::vector<uint64_t> ids;
                std::vector<Surface> surfaces;
                std::vector<std::vector<uint8_t> *> raws;
                std::vector<std::vector<Renderer::ReadPiece>> pieces; /* (none: without) */
                std::vector<Renderer::ReadInPlace> in_place;          /* (none: without) */
                std::unique_ptr<bool[]> ok;
                size_t ok_size = 0;
            };
            std::unique_ptr<Read> read_input;
            bool read = false;
        };
        std::vector<Claim> claims; /* for the next draw or dispatch */
        /* Each engine's registers as of the last draw run (Job::host_changes), the render thread's. */
        std::unordered_map<const EngineRegs *, std::unique_ptr<EngineRegs>> mirrors;
        /*
         * Jobs posted, in a ring (Job n in ring[n % kRing], made once, used again): the engine's thread fills
         * one (render_job) only once the job there before has run (ran), and posts it (queued); no lock between the
         * two threads but to sleep and wake (mutex). Few enough that a job is filled again while its buffers (the
         * input's vectors, uniform_bytes) are still in cache: with 1024 each came back cold, the render thread
         * being seldom far behind.
         */
        static constexpr size_t kRing = 128;
        std::array<std::unique_ptr<Job>, kRing> ring;
        uint64_t posted = 0; /* the engine thread's (queued, the render thread's view of it) */
        bool stop = false;
        std::mutex exec;               /* held while a job runs: a query takes it between two (RenderLock) */
        /* Each on a cache line of its own (128 bytes here): one thread writes it as the other reads. */
        alignas(128) std::atomic<int> want{ 0 };    /* queries waiting for exec */
        alignas(128) std::atomic<uint64_t> ran{ 0 }; /* jobs run (done, without the lock) */
        alignas(128) std::atomic<uint64_t> queued{ 0 }; /* posted */
        alignas(128) std::atomic<bool> sleeping{ false }; /* the render thread waits on cv */
        std::atomic<bool> urgent{ false };                /* a render_sync wants it awake */
        std::atomic<int> waiters{ 0 };                    /* render_syncs waiting on done_cv */
        std::atomic<uint64_t> reads_missing{ 0 }; /* Job::Read's targets the renderer had none of */
        alignas(128) char end_ = 0;
    };

    std::unique_ptr<RenderThread> render_thread_; /* (its state mutable: render_sync is const) */
    std::unordered_map<const EngineRegs *, SentSets> sets_sent_;
    mutable const EngineRegs *sent_for_ = nullptr; /* sets_sent's last, the engine's thread's */
    mutable const SentSets *sent_last_ = nullptr;
    uint64_t set_ids_ = 0; /* new_set_id's */
    /*
     * draw's parts. take_render_states: pipeline states the renderer made, to the shader cache's disk cache.
     * clear_pending: the maps of what the render thread has yet to do, emptied while it has nothing queued.
     * post_draw: @input queued for the render thread (its written storage buffers given a ticket: @written).
     * draw_synchronously: drawn now, with the sets kept for its engine.
     */
    void take_render_states();
    void clear_pending();
    bool post_draw(DrawInput &input, uint64_t pdb, bool reused, bool written);
    bool draw_synchronously(DrawInput &input, uint64_t pdb, bool reused);
    /* The sets of @input not the same as kept, kept: what Core keeps for its engine from now on. */
    void note_sent(const DrawInput &input);
    /*
     * Each engine's vertex streams and constant buffer ranges as its last draw handed over had them (by its
     * registers: DrawInput::regs as given): the render thread's while there is one (the engine's thread's only while
     * it waits for it, render_sync). kept_input: engine @regs', made if none.
     */
    std::unordered_map<const EngineRegs *, std::unique_ptr<DrawInput>> kept_inputs_;
    DrawInput &kept_input(const EngineRegs *regs);
    /*
     * The engine's thread's copy of engine @regs' registers as the render thread's mirror has them (sent, as
     * Job::host_changes), and a new such copy (zeros, or poison with host_poison_).
     */
    EngineRegs &host_sent(const EngineRegs *regs);
    /* What is kept for @channel, about to go: its targets, and its engines' (by their registers) here and there. */
    void forget_channel(Channel &channel);
    std::unique_ptr<EngineRegs> new_host_regs() const;
    std::unordered_map<const EngineRegs *, std::unique_ptr<EngineRegs>> host_sent_;
    const EngineRegs *host_sent_for_ = nullptr;
    EngineRegs *host_sent_last_ = nullptr;
    std::unique_ptr<DrawInput> draw_input_ = std::make_unique<DrawInput>();
    void render_sync(const char *why) const;
    /* Until the render thread has run @upto jobs (render_sync: all those posted). */
    void render_wait(uint64_t upto) const;
    /* The renderer to itself between the render thread's jobs, for a call that needs not wait for them. */
    struct RenderLock {
        RenderThread *r;
        explicit RenderLock(const Core &core) : r(core.render_thread_.get())
        {
            if (r) {
                r->want++;
                r->exec.lock();
            }
        }
        ~RenderLock()
        {
            if (r) {
                r->exec.unlock();
                r->want--;
            }
        }
    };
    bool primitives_counted_ = false;
    /*
     * Of targets (ids, depth keys) and reads (tickets) the queued jobs use: the last job using each (its
     * number, RenderThread::posted). A query about one waits for that job (render_pending_sync).
     */
    std::unordered_map<uint64_t, uint64_t> render_targets_pending_, render_reads_pending_;
    /*
     * Textures queued draws upload: what has_texture or revalidate_texture would answer of one comes after
     * (the upload replaces it; a revalidation by hash can match what is there before).
     */
    std::unordered_map<uint64_t, uint64_t> render_textures_pending_;
    /* has_texture's yes answers, by key (as of pins_: grows as the renderer's pins end, end_pins/flush_async). */
    struct HasMemo {
        uint64_t key = 0, seq = 0, pins = 0;
    };
    mutable std::array<HasMemo, 4096> has_memo_{};
    uint64_t pins_ = 1;
    void forget_texture(uint64_t key)
    {
        HasMemo &m = has_memo_[(key * 0x9E3779B97F4A7C15ull) >> 52];
        if (m.key == key) {
            m.key = 0;
        }
    }
    /* Textures sent to the renderer with their bytes (or made of parts): has_texture asks of them again. */
    void forget_textures(const std::vector<TextureData> &textures)
    {
        for (const TextureData &t : textures) {
            if (!t.data.empty() || !t.parts.empty() || !t.pieces.empty()) {
                forget_texture(t.key);
            }
        }
    }
    std::unordered_map<uint64_t, int> render_depth_formats_; /* of render_targets_pending_: draw_depth_target's */
    /*
     * The last draw's depth target and its entries in those two (kept while the maps are not cleared: their
     * values stay where they are), for the next draw to the same one without the lookups; @render_depth_made_ while
     * its format entry is the one made for it.
     */
    uint64_t render_depth_key_ = 0;
    uint64_t *render_depth_pending_ = nullptr;
    int *render_depth_format_ = nullptr;
    bool render_depth_made_ = false;
    /* Targets queued jobs make (upload_target, clear_depth_target): the last job making each. */
    std::unordered_map<uint64_t, uint64_t> render_made_pending_;
    std::unordered_map<uint64_t, uint32_t> render_made_formats_; /* (of render_made_pending_: their formats) */
    /* Tickets of queued draws' write-backs (DrawInput::written_ticket), from far above the renderer's. */
    std::unordered_map<uint64_t, uint64_t> render_tickets_pending_;
    uint64_t next_render_ticket_ = uint64_t(1) << 62;
    int predicates_as_ = -1; /* the renderer's predicates_as(), once asked */
    /*
     * Reads the renderer said were not done (reads_done), as of its reads_progress and the jobs run then:
     * while neither has moved, not asked again (its answer takes a lock the render thread takes too).
     */
    std::vector<uint64_t> reads_not_done_;
    uint64_t reads_not_done_progress_ = 0, reads_not_done_ran_ = 0;
    /*
     * What draws_from_read answers on the engine's thread, as Ryujinx's GPU thread never asks its renderer's:
     * the reads it made a ticket for or was given one of, until finished: storage write-backs (each one's bytes, its
     * buffer's from 0, as the renderer names them: name_written), target reads (none, none drawn from). claim_read
     * then sends its claim with the next draw, as of a queued draw's write-back.
     */
    std::unordered_map<uint64_t, std::vector<uint64_t>> read_kinds_;
    void read_kind(uint64_t ticket, std::vector<uint64_t> storage)
    {
        if (read_kinds_.size() >= (1u << 16)) {
            read_kinds_.clear(); /* (those not finished through us, if any: asked of the renderer again) */
        }
        read_kinds_[ticket] = std::move(storage);
    }
    /* Before @ticket's read is finished: claims of it not yet sent, made now (the render thread waited for). */
    void claims_before_finish(uint64_t ticket);

    void render_claim(const std::vector<RenderThread::Claim> &claims, uint64_t serial);
    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>> render_written_ranges_;
    bool render_pending(const std::unordered_map<uint64_t, uint64_t> &pending, uint64_t key) const;
    /*
     * Reads not finished that go straight into guest memory (ReadInPlace): what copies from them reads that memory, so
     * they do not land, after which the guest may write there, before it has (the queued job @n that takes @pieces).
     */
    std::unordered_set<uint64_t> reads_into_memory_;
    void reads_queued(const std::vector<Renderer::ReadPiece> &pieces, uint64_t n)
    {
        for (const Renderer::ReadPiece &p : pieces) {
            if (reads_into_memory_.count(p.ticket)) {
                render_reads_pending_[p.ticket] = n;
            }
        }
    }
    void render_pending_sync(const std::unordered_map<uint64_t, uint64_t> &pending, uint64_t key,
                             const char *why) const;
    void render_post(bool wake = false);
    RenderThread::Job &render_job();
    void render_start();
    /* A job on the render thread (render_start's loop); run_draw_job: a draw's, with the sets kept for its engine. */
    void run_job(RenderThread &r, RenderThread::Job *job, std::vector<std::vector<uint8_t>> &states);
    void run_draw_job(RenderThread &r, RenderThread::Job *job, std::vector<std::vector<uint8_t>> &states);
    std::mutex render_states_mutex_;
    std::vector<std::pair<uint64_t, std::vector<std::vector<uint8_t>>>> render_states_; /* (pdb, take_states) */
    std::atomic<bool> render_states_any_{ false }; /* render_states_ not empty: draws take the lock only then */
    TegraGpuPresenter presenter_ = nullptr;
    void *presenter_ctx_ = nullptr;
};

} // namespace tegra_gpu
