/*
 * SWVM_STALL_LOG=<file>: the time the GPU's threads wait for shaders, written there. Each wait is timed where it
 * is (translating a program, compiling its Metal programs, making a pipeline state, the encoder waiting for a compile
 * thread's), with what made it new:
 *   program   a program not seen before (its code)
 *   state     programs seen before, translated again for draw state that changes their translation (vertex attribute
 *             types, output types, alpha test, ...)
 *   deps      the same programs and state, translated again for what they read differing (texture kinds, constants)
 *   pso       programs compiled before, a new Metal pipeline state for them (targets' formats, blending, vertex layout)
 * Draws left out while their shaders compile (SWVM_SKIP_UNCOMPILED) count as "skipped" waits of no time.
 * Lines: "wait" for each wait of 1 ms or more, "frame" for each frame that waited 2 ms or more (with its time since
 * the last), "total" every 10 s (all waits, and the compile threads' own time, by kind).
 */
#ifndef TEGRA_GPU_STALL_LOG_H
#define TEGRA_GPU_STALL_LOG_H

#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "settings.h"

namespace tegra_gpu::stall {

enum Where : uint8_t { kTranslate, kModule, kPipeline, kEncoder, kCompute, kSkipped, kWheres };
enum Why : uint8_t { kUnknown, kProgram, kState, kDeps, kPso, kWhys };

inline const char *const kWhereNames[kWheres] = { "translate", "module", "pipeline", "encoder", "compute", "skipped" };
inline const char *const kWhyNames[kWhys] = { "?", "program", "state", "deps", "pso" };

struct Log {
    std::mutex mutex;
    FILE *file = nullptr;
    uint64_t start = 0, frame_start = 0, last_total = 0, frames = 0, slow_frames = 0;
    uint64_t frame_ns[kWheres] = {};
    uint64_t ns[kWheres][kWhys] = {}, count[kWheres][kWhys] = {};
    uint64_t work_ns[kWheres] = {}, work_count[kWheres] = {};
};

inline void totals(Log *l, uint64_t t);

inline uint64_t now()
{
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());
}

/* The log, or nullptr if SWVM_STALL_LOG is not given. */
inline Log *log()
{
    static Log *l = [] () -> Log * {
        const char *path = setting_text(SET_STALL_LOG);
        FILE *f = path ? std::fopen(path, "w") : nullptr;
        if (!f) {
            return nullptr;
        }
        Log *l = new Log;
        l->file = f;
        l->start = l->frame_start = l->last_total = now();
        std::atexit([] {
            Log *l = log();
            std::lock_guard lock(l->mutex);
            totals(l, now());
            std::fflush(l->file);
        });
        std::fprintf(f, "# swvm shader waits (stall_log.h); ms, seconds since the start\n");
        std::fflush(f);
        return l;
    }();
    return l;
}

inline double ms(uint64_t ns) { return double(ns) / 1e6; }

/* A wait of the thread drawing (or encoding) of @ns, at @where, for a shader new for @why; @id: what was made. */
inline void wait(Where where, Why why, uint64_t id, uint64_t ns)
{
    Log *l = log();
    if (!l) {
        return;
    }
    std::lock_guard lock(l->mutex);
    l->ns[where][why] += ns;
    l->count[where][why]++;
    l->frame_ns[where] += ns;
    if (ns >= 1000000) {
        std::fprintf(l->file, "wait %.3f %s %s %016" PRIx64 " %.2f\n", double(now() - l->start) / 1e9,
                     kWhereNames[where], kWhyNames[why], id, ms(ns));
        std::fflush(l->file);
    }
}

/* A compile thread's (or any) making of something at @where, of @ns: its cost, waited for or not. */
inline void work(Where where, uint64_t ns)
{
    if (Log *l = log()) {
        std::lock_guard lock(l->mutex);
        l->work_ns[where] += ns;
        l->work_count[where]++;
    }
}

/* Times its scope as a wait (unless dismissed). */
struct Timer {
    Where where;
    Why why;
    uint64_t id;
    uint64_t t0 = log() ? now() : 0;
    ~Timer()
    {
        if (t0) {
            wait(where, why, id, now() - t0);
        }
    }
};

/* Times its scope as work. */
struct WorkTimer {
    Where where;
    uint64_t t0 = log() ? now() : 0;
    ~WorkTimer()
    {
        if (t0) {
            work(where, now() - t0);
        }
    }
};

/* The totals so far (with the log's lock held). */
inline void totals(Log *l, uint64_t t)
{
    std::fprintf(l->file, "total %.3f frames %" PRIu64 " waited-frames %" PRIu64, double(t - l->start) / 1e9,
                 l->frames, l->slow_frames);
    for (int w = 0; w < kWheres; w++) {
        for (int y = 0; y < kWhys; y++) {
            if (l->count[w][y]) {
                std::fprintf(l->file, " %s/%s %" PRIu64 " %.1f", kWhereNames[w], kWhyNames[y], l->count[w][y],
                             ms(l->ns[w][y]));
            }
        }
    }
    std::fprintf(l->file, " | work");
    for (int w = 0; w < kWheres; w++) {
        if (l->work_count[w]) {
            std::fprintf(l->file, " %s %" PRIu64 " %.1f", kWhereNames[w], l->work_count[w], ms(l->work_ns[w]));
        }
    }
    std::fputc('\n', l->file);
}

/* A frame presented. */
inline void frame()
{
    Log *l = log();
    if (!l) {
        return;
    }
    std::lock_guard lock(l->mutex);
    const uint64_t t = now();
    uint64_t sum = 0;
    for (uint64_t n : l->frame_ns) {
        sum += n;
    }
    l->frames++;
    if (sum >= 2000000) {
        l->slow_frames++;
        std::fprintf(l->file, "frame %.3f %" PRIu64 " took %.2f waited %.2f:", double(t - l->start) / 1e9, l->frames,
                     ms(t - l->frame_start), ms(sum));
        for (int w = 0; w < kWheres; w++) {
            if (l->frame_ns[w]) {
                std::fprintf(l->file, " %s %.2f", kWhereNames[w], ms(l->frame_ns[w]));
            }
        }
        std::fputc('\n', l->file);
    }
    for (uint64_t &n : l->frame_ns) {
        n = 0;
    }
    l->frame_start = t;
    if (t - l->last_total >= 10000000000ull) {
        l->last_total = t;
        totals(l, t);
    }
    std::fflush(l->file);
}

} // namespace tegra_gpu::stall

#endif
