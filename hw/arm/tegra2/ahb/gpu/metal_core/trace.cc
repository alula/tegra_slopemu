/*
 * Tegra X1 GM20B GPU core: traces.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 *
 * Recording a trace (gpu_trace.h): the channels' state, then everything
 * the core asks of its host. The recorder takes the host's place in
 * Core's TegraGpuHost (which every GpuMemory refers to), passes each call
 * on, and writes down what it returned: the pages read (when they differ
 * from what was last written down for them), the translations, and the
 * submissions and presents it is told of.
 */

#include "channel.h"
#include "core.h"
#include "gpu_trace.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace tegra_gpu {

namespace {

template <typename T> void put(std::vector<uint8_t> &out, const T &v)
{
    const auto *b = reinterpret_cast<const uint8_t *>(&v);
    out.insert(out.end(), b, b + sizeof(T));
}

void put_bytes(std::vector<uint8_t> &out, const void *data, size_t len)
{
    const auto *b = static_cast<const uint8_t *>(data);
    out.insert(out.end(), b, b + len);
}

template <typename T> bool get(const uint8_t *&p, const uint8_t *end, T &v)
{
    if (size_t(end - p) < sizeof(T)) {
        return false;
    }
    memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return true;
}

bool get_bytes(const uint8_t *&p, const uint8_t *end, void *data, size_t len)
{
    if (size_t(end - p) < len) {
        return false;
    }
    memcpy(data, p, len);
    p += len;
    return true;
}

uint64_t hash_page(const uint8_t *page)
{
    uint64_t h = 0xcbf29ce484222325ull, w;
    for (unsigned i = 0; i < TEGRA_GPU_TRACE_PAGE; i += 8) {
        memcpy(&w, page + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    return h;
}

} // namespace

void Engine::save(std::vector<uint8_t> &out) const
{
    put(out, regs_);
    put(out, shadow_);
    save_extra(out);
}

bool Engine::load(const uint8_t *&p, const uint8_t *end)
{
    dirty_groups_ = ~0ull;
    return get(p, end, regs_) && get(p, end, shadow_) && load_extra(p, end);
}

void Mme::save(std::vector<uint8_t> &out) const
{
    put_bytes(out, code_.data(), code_.size() * sizeof(uint32_t));
    put(out, code_ptr_);
    put(out, start_ptr_);
    put(out, starts_);
}

bool Mme::load(const uint8_t *&p, const uint8_t *end)
{
    known_valid_ = 0;
    return get_bytes(p, end, code_.data(), code_.size() * sizeof(uint32_t)) && get(p, end, code_ptr_) &&
           get(p, end, start_ptr_) && get(p, end, starts_);
}

void Channel::save(std::vector<uint8_t> &out) const
{
    put(out, host_regs_);
    for (const Engine *e : subchannels_) {
        put(out, uint32_t(e ? e->class_id() : 0));
    }
    put(out, uint32_t(engines_.size()));
    for (const auto &[class_id, engine] : engines_) {
        put(out, class_id);
        put(out, uint8_t(engine != nullptr));
        if (engine) {
            engine->learn(Engine::kAnyMethod);
            engine->save(out);
        }
    }
    mme_.save(out);
}

bool Channel::load(const uint8_t *&p, const uint8_t *end)
{
    uint32_t sub[8], count;
    if (!get(p, end, host_regs_) || !get(p, end, sub) || !get(p, end, count)) {
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        uint32_t class_id;
        uint8_t present;
        if (!get(p, end, class_id) || !get(p, end, present)) {
            return false;
        }
        auto &slot = engines_[class_id];
        if (present) {
            slot = make_engine(*this, class_id);
            if (!slot || !slot->load(p, end)) {
                return false;
            }
        }
    }
    for (size_t i = 0; i < subchannels_.size(); i++) {
        auto it = sub[i] ? engines_.find(sub[i]) : engines_.end();
        subchannels_[i] = it != engines_.end() ? it->second.get() : nullptr;
    }
    return mme_.load(p, end);
}

void Core::save_state(std::vector<uint8_t> &out)
{
    put(out, uint32_t(channels_.size()));
    for (const auto &[id, channel] : channels_) {
        put(out, id);
        put(out, channel->memory().pdb());
        put(out, uint8_t(channel->memory().big_page_64k()));
        channel->save(out);
    }
}

bool Core::load_state(const uint8_t *p, const uint8_t *end)
{
    uint32_t count;
    if (!get(p, end, count)) {
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        uint32_t id;
        uint64_t pdb;
        uint8_t big;
        if (!get(p, end, id) || !get(p, end, pdb) || !get(p, end, big)) {
            return false;
        }
        const TegraGpuChannelDesc desc = { id, pdb, big != 0 };
        if (!bind_channel(desc).load(p, end)) {
            return false;
        }
    }
    return p == end;
}

class TraceRecorder {
public:
    TraceRecorder(Core &core, FILE *file) : core_(core), file_(file), host_(core.host_), wrapped_(core.host_)
    {
        TegraGpuHost &h = core.host_;
        h.opaque = this;
        h.phys_read = phys_read;
        /*
         * None: the TLB keeps a page's host pointer and reads through it from then on, so the page as rewritten
         * later (a pushbuffer ring, constants) was never recorded and replays read it stale.
         */
        h.phys_ram_ptr = nullptr;
        h.translate = wrapped_.translate ? translate : nullptr;
        h.translate_run = nullptr; /* the trace has each page's translation */
        h.page_kind = wrapped_.page_kind ? page_kind : nullptr;
        h.phys_read_submitted = nullptr; /* (read as it is) */
        h.submitted_state = nullptr;
        h.phys_kept = nullptr;
        h.acquired_late = nullptr;
        h.held_goes_on = nullptr;
        h.phys_write = [](void *o, uint64_t pa, const void *buf, uint64_t len) {
            return static_cast<TraceRecorder *>(o)->gpu_write(pa, buf, len);
        };
        /* Passed on as they are. */
        h.write_seq = [](void *o, uint64_t pa, uint64_t len) {
            auto *t = static_cast<TraceRecorder *>(o);
            return t->wrapped_.write_seq(t->wrapped_.opaque, pa, len);
        };
        h.syncpt_incr = [](void *o, uint32_t id) {
            auto *t = static_cast<TraceRecorder *>(o);
            t->wrapped_.syncpt_incr(t->wrapped_.opaque, id);
        };
        h.log = [](void *o, const char *msg) {
            auto *t = static_cast<TraceRecorder *>(o);
            t->wrapped_.log(t->wrapped_.opaque, msg);
        };
        if (wrapped_.guard) {
            h.guard = [](void *o, uint64_t addr, uint64_t len, bool on) {
                auto *t = static_cast<TraceRecorder *>(o);
                t->wrapped_.guard(t->wrapped_.opaque, addr, len, on);
            };
        }
    }

    ~TraceRecorder()
    {
        host_ = wrapped_;
        fclose(file_);
    }

    void record(uint32_t type, const void *a, size_t a_len, const void *b = nullptr, size_t b_len = 0)
    {
        const TegraGpuTraceRecord r = { type, uint32_t(a_len + b_len) };
        fwrite(&r, sizeof(r), 1, file_);
        fwrite(a, 1, a_len, file_);
        if (b_len) {
            fwrite(b, 1, b_len, file_);
        }
        bytes_ += sizeof(r) + a_len + b_len;
    }

    /* Page @page as memory has it, from @buf if need be; null if it cannot be read. */
    const uint8_t *page_bytes(uint64_t page, uint8_t (&buf)[TEGRA_GPU_TRACE_PAGE])
    {
        const uint8_t *src = wrapped_.phys_ram_ptr
            ? static_cast<const uint8_t *>(wrapped_.phys_ram_ptr(wrapped_.opaque, page, TEGRA_GPU_TRACE_PAGE, false))
            : nullptr;
        if (!src && wrapped_.phys_read(wrapped_.opaque, page, buf, sizeof(buf))) {
            src = buf;
        }
        return src;
    }

    /* The pages of [pa, pa + len), each when it differs from what was last recorded for it. */
    void record_pages(uint64_t pa, uint64_t len)
    {
        std::lock_guard<std::recursive_mutex> lock(lock_);
        uint8_t buf[TEGRA_GPU_TRACE_PAGE];
        for (uint64_t page = pa & ~uint64_t(TEGRA_GPU_TRACE_PAGE - 1); page < pa + len;
             page += TEGRA_GPU_TRACE_PAGE) {
            const uint8_t *src = page_bytes(page, buf);
            if (!src) {
                continue;
            }
            const uint64_t h = hash_page(src);
            auto [it, added] = pages_.try_emplace(page, h);
            if (!added && it->second == h) {
                continue;
            }
            it->second = h;
            record(TEGRA_GPU_TRACE_MEMORY, &page, sizeof(page), src, TEGRA_GPU_TRACE_PAGE);
            pages_recorded_++;
        }
    }

    /*
     * The GPU's write: a page as last recorded before it (the CPU wrote nothing there since), or one not
     * recorded that it fills, counts as recorded as it is after it. A replay makes those bytes itself, and takes a
     * recorded page for the CPU's write (which waits for what the GPU drew there to land first, as a guard would):
     * read later, such a page was recorded although only the GPU had changed it. Other pages as before: recorded
     * with what both wrote when next read.
     */
    bool gpu_write(uint64_t pa, const void *buf, uint64_t len)
    {
        std::lock_guard<std::recursive_mutex> lock(lock_);
        std::vector<uint64_t> same;
        uint8_t bytes[TEGRA_GPU_TRACE_PAGE];
        for (uint64_t page = pa & ~uint64_t(TEGRA_GPU_TRACE_PAGE - 1); buf && page < pa + len;
             page += TEGRA_GPU_TRACE_PAGE) {
            auto it = pages_.find(page);
            const uint8_t *src = nullptr;
            if (it == pages_.end() ? page >= pa && page + TEGRA_GPU_TRACE_PAGE <= pa + len
                                   : (src = page_bytes(page, bytes)) && hash_page(src) == it->second) {
                same.push_back(page);
            }
        }
        const bool ok = wrapped_.phys_write(wrapped_.opaque, pa, buf, len);
        for (uint64_t page : same) {
            if (const uint8_t *src = ok ? page_bytes(page, bytes) : nullptr) {
                pages_[page] = hash_page(src);
            }
        }
        return ok;
    }

    void submit(const TegraGpuChannelDesc &desc, const uint64_t *entries, uint32_t count)
    {
        std::lock_guard<std::recursive_mutex> lock(lock_);
        const TegraGpuTraceSubmit s = { desc.id, desc.big_page_64k, desc.pdb, count, 0 };
        record(TEGRA_GPU_TRACE_SUBMIT, &s, sizeof(s), entries, count * sizeof(uint64_t));
        submits_++;
    }

    void close(uint32_t id)
    {
        std::lock_guard<std::recursive_mutex> lock(lock_);
        const TegraGpuTraceClose c = { id, 0 };
        record(TEGRA_GPU_TRACE_CLOSE, &c, sizeof(c));
    }

    void present(const TegraGpuTracePresent &p, const uint64_t *pages)
    {
        std::lock_guard<std::recursive_mutex> lock(lock_);
        record(TEGRA_GPU_TRACE_PRESENT, &p, sizeof(p), pages, p.pages * sizeof(uint64_t));
        presents_++;
    }

    void state(const std::vector<uint8_t> &data, const uint64_t *regions, uint32_t count)
    {
        std::lock_guard<std::recursive_mutex> lock(lock_);
        record(TEGRA_GPU_TRACE_REGIONS, regions, count * 2 * sizeof(uint64_t));
        record(TEGRA_GPU_TRACE_STATE, data.data(), data.size());
    }

    void report()
    {
        core_.log("gpu: trace: %llu submissions, %llu presents, %llu pages, %llu MiB",
                  (unsigned long long)submits_, (unsigned long long)presents_,
                  (unsigned long long)pages_recorded_, (unsigned long long)(bytes_ >> 20));
    }

private:
    static bool phys_read(void *o, uint64_t pa, void *buf, uint64_t len)
    {
        auto *t = static_cast<TraceRecorder *>(o);
        if (!t->wrapped_.phys_read(t->wrapped_.opaque, pa, buf, len)) {
            return false;
        }
        t->record_pages(pa, len);
        return true;
    }

    static bool translate(void *o, uint64_t pdb, uint64_t va, uint64_t *pa, bool *writable)
    {
        auto *t = static_cast<TraceRecorder *>(o);
        bool w = false;
        uint64_t p = 0;
        const bool ok = t->wrapped_.translate(t->wrapped_.opaque, pdb, va, &p, &w);
        std::lock_guard<std::recursive_mutex> lock(t->lock_);
        const TegraGpuTraceTranslate r = { pdb, va, ok ? p : 0, ok, ok && w };
        auto key = std::make_pair(pdb, va);
        auto it = t->translations_.find(key);
        if (it == t->translations_.end() || memcmp(&it->second, &r, sizeof(r)) != 0) {
            t->translations_[key] = r;
            t->record(TEGRA_GPU_TRACE_TRANSLATE, &r, sizeof(r));
        }
        if (ok) {
            *pa = p;
            *writable = w;
        }
        return ok;
    }

    static uint32_t page_kind(void *o, uint64_t pdb, uint64_t va)
    {
        auto *t = static_cast<TraceRecorder *>(o);
        const uint32_t kind = t->wrapped_.page_kind(t->wrapped_.opaque, pdb, va);
        std::lock_guard<std::recursive_mutex> lock(t->lock_);
        auto key = std::make_pair(pdb, va);
        auto it = t->kinds_.find(key);
        if (it == t->kinds_.end() || it->second != kind) {
            t->kinds_[key] = kind;
            const TegraGpuTraceKind r = { pdb, va, kind, 0 };
            t->record(TEGRA_GPU_TRACE_KIND, &r, sizeof(r));
        }
        return kind;
    }

    struct PairHash {
        size_t operator()(const std::pair<uint64_t, uint64_t> &k) const
        {
            return std::hash<uint64_t>()(k.first * 0x9e3779b97f4a7c15ull ^ k.second);
        }
    };

    Core &core_;
    FILE *file_;
    TegraGpuHost &host_;        /* the core's, which this replaces while recording */
    const TegraGpuHost wrapped_; /* the host's own */
    std::recursive_mutex lock_;
    std::unordered_map<uint64_t, uint64_t> pages_; /* page -> hash of what was recorded */
    std::unordered_map<std::pair<uint64_t, uint64_t>, TegraGpuTraceTranslate, PairHash> translations_;
    std::unordered_map<std::pair<uint64_t, uint64_t>, uint32_t, PairHash> kinds_;
    uint64_t bytes_ = 0, submits_ = 0, presents_ = 0, pages_recorded_ = 0;
};

void TraceRecorderDeleter::operator()(TraceRecorder *recorder) const
{
    delete recorder;
}

bool Core::trace_start(const char *path, const uint64_t *regions, uint32_t count)
{
    if (recorder_) {
        return false;
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        log("gpu: trace: cannot create %s", path);
        return false;
    }
    fwrite(TEGRA_GPU_TRACE_MAGIC, 1, 8, f);
    /* What the renderer drew goes to memory first, where the trace takes it from. */
    targets_.flush();
    std::vector<uint8_t> state;
    save_state(state);
    recorder_.reset(new TraceRecorder(*this, f));
    recorder_->state(state, regions, count);
    for (auto &[id, channel] : channels_) {
        channel->memory().flush_tlb();
    }
    /* The targets, which the renderer has and so need not be read again: their memory. */
    targets_.for_each([](GpuMemory &memory, uint64_t va, uint64_t len) {
        std::vector<uint8_t> buf(len);
        memory.read_partial(va, buf.data(), len);
    });
    log("gpu: trace: recording to %s (depth buffers start out empty in a replay)", path);
    return true;
}

void Core::trace_stop()
{
    if (recorder_) {
        trace_held(true);
        recorder_->report();
        recorder_.reset();
        /* Host pointers again (none while recording). */
        for (auto &[id, channel] : channels_) {
            channel->memory().flush_tlb();
        }
    }
}

void Core::trace_submit(const TegraGpuChannelDesc &desc, const uint64_t *entries, uint32_t count)
{
    if (!recorder_) {
        return;
    }
    auto it = channels_.find(desc.id);
    if (it != channels_.end() && it->second && it->second->waits_syncpt()) {
        held_traces_.push_back({ desc, { entries, entries + count } });
        return;
    }
    recorder_->submit(desc, entries, count);
}

void Core::trace_held(bool all)
{
    if (held_traces_.empty()) {
        return;
    }
    /* The last of a channel's are those with fences still held. */
    std::unordered_map<uint32_t, size_t> left;
    for (const HeldTrace &t : held_traces_) {
        left[t.desc.id]++;
    }
    std::erase_if(held_traces_, [&](const HeldTrace &t) {
        auto it = channels_.find(t.desc.id);
        const size_t held = it != channels_.end() && it->second ? it->second->held_fences() : 0;
        if (left[t.desc.id]-- <= held && !all) {
            return false;
        }
        if (recorder_) {
            recorder_->submit(t.desc, t.entries.data(), uint32_t(t.entries.size()));
        }
        return true;
    });
}

void Core::trace_close(uint32_t id)
{
    std::erase_if(held_traces_, [&](const HeldTrace &t) { return t.desc.id == id; });
    if (recorder_) {
        recorder_->close(id);
    }
}

void Core::trace_present(const TegraGpuTracePresent &present, const uint64_t *pages)
{
    if (recorder_) {
        recorder_->present(present, pages);
    }
}

} // namespace tegra_gpu
