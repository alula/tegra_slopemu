/*
 * Tegra X1 GM20B GPU core: the Metal renderer's queries (Queries): the counters, the sample counts reported, and
 * the predicates made of those counts for conditional rendering.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../core.h"
#include "../renderer.h"
#include "uma_buffer.h"

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

class MetalRenderer;

/*
 * What the GPU counts is read once the renderer's batch (command buffer) that counted it is done; a predicate's
 * kernel is recorded in its batches. Hence the reference to the renderer (renderer_), whose friend this is.
 */
class Queries {
public:
    Queries(MetalRenderer &renderer, Core &core, id<MTLDevice> device, UmaBufferPool &pool);

    ~Queries();

    Queries(const Queries &) = delete;
    Queries &operator=(const Queries &) = delete;

    bool counting(Counter c) const { return counting_[size_t(c)]; }
    /* Whether the primitives put out are counted, for either counter. */
    bool counting_primitives() const { return counting(Counter::kPrimitivesOut) || counting(Counter::kClipperPrimitives); }

    void count(Counter c, uint64_t n);

    /*
     * Whether what is drawn now was counted before, as another draw of the same (its other face, triangles before their
     * corners as points, an earlier layer): its primitives and tessellation (kOnce) then add nothing.
     */
    bool counted_before() const { return counted_before_; }
    void counted_before(bool before) { counted_before_ = before; }

    /*
     * Whether the draw is rasterized (RASTER_ENABLE as the guest has it): then the primitives counted as put out
     * (kPrimitivesOut) are the clipper's too (kClipperPrimitives).
     */
    void rasterized(bool on) { rasterized_ = on; }

    /* @counter (a uint32_t) of the primitives a geometry program put out. */
    void keep_primitive_counter(id<MTLBuffer> counter);

    /* Of @patches patches, @levels' (a patch's values each) tessellated by @params: their points and primitives. */
    void keep_tessellation_count(id<MTLBuffer> levels, uint32_t params, uint32_t patches);

    /* A patch tessellated by @params of @levels: its points and primitives. */
    static std::pair<uint64_t, uint64_t> tessellation_size(uint32_t params, const float *levels);

    /* PS_INVOCATIONS' buffer (fragment_counter_): nil before its first reset or report. */
    id<MTLBuffer> fragment_counter() const { return fragment_counter_; }
    /* ZCULL_STATS0's, the same way (zcull_counter_). */
    id<MTLBuffer> zcull_counter() const { return zcull_counter_; }

    /*
     * Between draws: the counts still to be read from the GPU's buffers added up if they are many, as those of a
     * counter asked for once and never again would all be kept.
     */
    void limit_pending_counts()
    {
        if (counts_pending_.size() >= kMaxCountsPending) {
            add_pending_counts();
        }
    }

    void reset_counter(Counter c);

    bool counter(Counter c, uint64_t &count);

    /*
     * Neither this nor a report ends the render pass (no draws before and after one share a slot): the counts are the
     * GPU's once the pass ends, by the end of its batch, which finish_samples waits for; make_predicate ends it if
     * a predicate reads its slots. The open pass's visibility buffer stays with the counts to come. One that was
     * open at a report not yet read (its pass ended since) goes with the last report that has slots in it: dropped
     * now, it could be counted into again from the start by another pass before that report reads it.
     */
    void reset_samples();

    /* Visibility buffer @b, a pass's: counted into from now on, kept with the counts to the next report. */
    void keep_visibility(id<MTLBuffer> b) { visibility_owned_.push_back(b); }

    /*
     * A counted draw's slot: at @offset in visibility buffer @b, added up @times times, on the CPU and in predicates
     * (PassTargets::counted_samples).
     */
    void count_slot(id<MTLBuffer> b, uint32_t offset, uint32_t times)
    {
        visibility_.insert(visibility_.end(), times, { b, offset });
    }

    /* Whether the last draw counted since the last report or reset was counted at @offset in @b. */
    bool last_slot(id<MTLBuffer> b, uint32_t offset) const
    {
        return !visibility_.empty() && visibility_.back() == std::pair{ b, offset };
    }

    bool samples_passed(uint64_t &count);

    /* The draws counted since the last report, and the command buffer that has the last of them. */
    uint64_t samples_passed_async();

    void samples_passed_async_as(uint64_t ticket);

    bool samples_done(uint64_t ticket);

    /* The count since the last reset: those before it, in order, then its own. */
    uint64_t finish_samples(uint64_t ticket);

    /* What finish_samples @ticket would wait for, committed: its batch, or 0 if it would not wait. */
    uint64_t samples_started(uint64_t ticket);

    /* Each count reported waited for (the renderer's destructor). */
    void finish_all_samples();

    /*
     * Counted draws that nothing reports or resets (a game's menus count samples it never asks for) would
     * keep their buffers: past kMaxVisibilityBuffers, their counts are taken as for a report that nobody waits
     * for, and added up once the GPU has them (finish_spare_samples).
     */
    void spare_samples();

    void finish_spare_samples();

    /*
     * Conditional rendering on the GPU, from the visibility counts as they will be reported. Of few of them, a
     * vertex predicate: a block (kPredicateHeader bytes, its operands' bases, then the counts' addresses) that the
     * draws' vertex programs evaluate (swvm_predicate), each vertex out of clip space if it does not hold
     * (BuildPredicateCull): nothing to encode, the render pass not ended. Else a kernel (kPredicateMslSource) zeroes
     * the instance counts of the draws made with it, drawn indirectly from their arguments in its buffer
     * (predicated): it ends the pass open, and is made again (from its value) in each batch it is drawn in.
     */
    uint64_t make_predicate(uint32_t condition, const uint64_t tickets[2], const std::optional<uint32_t> payloads[2],
                            const uint64_t values[2]);

    bool make_predicate_as(uint64_t as, uint32_t condition, const uint64_t tickets[2],
                           const std::optional<uint32_t> payloads[2], const uint64_t values[2]);

    bool predicate_value(uint64_t pred);

    id<MTLComputePipelineState> predicate_pipeline();

private:
    friend class MetalRenderer; /* predicated(): a draw made with a predicate, from the predicate's buffer */

    MetalRenderer &renderer_;
    Core &core_;
    id<MTLDevice> device_;
    UmaBufferPool &pool_;

    /*
     * The counters (Counter). Those the GPU's work tells are counted from the first reset or report of them
     * on, not to cost the draws of games that never ask (the console counts from the start: only a report with no reset
     * or report of its counter before it reads less): geometry programs' primitives by their kernels' counters,
     * Metal-tessellated patches by the levels their control programs wrote; those wait in counts_pending_, each
     * with the counters it still adds to (a reset takes its counter off them, not to wait for the GPU).
     */
    std::array<bool, kNumCounters> counting_{};
    std::array<uint64_t, kNumCounters> counts_{};
    struct PendingCount {
        id<MTLBuffer> buffer;
        uint32_t counters;          /* 1 << Counter */
        uint32_t tess_params = 0;   /* levels: tessellated by these, of so many patches (kTessPatchWords apart) */
        uint32_t tess_patches = 0;
    };
    std::vector<PendingCount> counts_pending_;
    static constexpr size_t kMaxCountsPending = 1024;
    void add_pending_counts(); /* waits for the GPU */

    /*
     * PS_INVOCATIONS: counted by the fragment functions' variants (fragment_variant()) in a buffer of 64 bits,
     * made anew by each reset (the old one recycled with the command buffers that may still count in it).
     */
    id<MTLBuffer> fragment_counter_ = nil;
    /* ZCULL_STATS0: the tiles draws touch counted so by the renderer's prepass (DrawPlan::tile_prepass). */
    id<MTLBuffer> zcull_counter_ = nil;

    /* Counter @c's buffer (fragment_counter_, zcull_counter_). */
    id<MTLBuffer> &gpu_counter(Counter c) { return c == Counter::kZcullTiles ? zcull_counter_ : fragment_counter_; }

    static constexpr uint32_t bit(Counter c) { return 1u << uint32_t(c); }

    static constexpr uint32_t kOut = 1u << uint32_t(Counter::kPrimitivesOut) |
                                     1u << uint32_t(Counter::kClipperPrimitives);
    static constexpr uint32_t kOnce = kOut | 1u << uint32_t(Counter::kTessInvocations) |
                                      1u << uint32_t(Counter::kTessPrimitives) |
                                      1u << uint32_t(Counter::kGeometryPrimitives);
    bool counted_before_ = false;
    bool rasterized_ = true;

    void keep_count(PendingCount p);

    void new_gpu_counter(Counter c);

    /* The counted draws' visibility buffer slots since the last report, and the buffers they are in. */
    std::vector<std::pair<id<MTLBuffer>, uint32_t>> visibility_;
    std::vector<id<MTLBuffer>> visibility_owned_;
    static constexpr size_t kMaxVisibilityBuffers = 256;

    uint64_t samples_done_ = 0; /* the count up to the last report finished, since a reset (of its epoch) */
    uint64_t samples_epoch_ = 0, samples_epoch_done_ = 0;
    /* Sample counts reported, not yet waited for (samples_passed_async). */
    struct AsyncSamples {
        uint64_t ticket = 0, epoch = 0;
        uint64_t batch = 0; /* that has the last of them; 0 if none */
        std::vector<std::pair<id<MTLBuffer>, uint32_t>> slots; /* the visibility buffer slots counted */
        std::vector<id<MTLBuffer>> owned;                      /* their buffers */
        bool spare = false;                                    /* not reported (spare_samples) */
    };
    /*
     * make_predicate's, by id: its inputs; its arguments buffer (kPredicateBytes: the draws, its value, their
     * arguments), the last of those it had (a batch each, predicated).
     */
    struct Predicate {
        uint32_t condition = 0;
        uint64_t tickets[2] = {}, values[2] = {};
        std::optional<uint32_t> payloads[2];
        id<MTLBuffer> args = nil;
        uint64_t batch = 0;      /* the last that uses it (keep_predicate) */
        uint64_t args_batch = 0; /* the one whose kernel sees @args: draws are added until it is sent */
        uint32_t used = 0;
        /* Or a vertex predicate: its block, the visibility buffers it reads (held_ while it lives). */
        id<MTLBuffer> block = nil;
        std::vector<id<MTLBuffer>> read;
        uint64_t after = 0; /* the last batch with counts it reads (counts_ready) */
    };
    /*
     * Before the GPU reads counts (visibility results) batch @last wrote: that batch done, if it is an earlier
     * one. Metal has them in the buffer only once the command buffer that counts them has completed: read by a later
     * one meanwhile (even after an event it signals), they may be partial, and predicated draws then drew or not by
     * how far the GPU had got. In the batch that counts them, after the render pass, they are there.
     */
    void counts_ready(uint64_t last);
    static constexpr size_t kVertexPredicateSlots = 16;
    static constexpr size_t kPredicateHeader = 32;
    std::unordered_map<id<MTLBuffer>, uint32_t> held_; /* by vertex predicates: how many */
    std::set<id<MTLBuffer>> orphans_;                   /* finished, to recycle once none holds them */
    std::set<id<MTLBuffer>> gpu_read_;                  /* visibility buffers predicates read */
    /* The counts of the samples reports finished, the oldest dropped past kTicketCounts. */
    std::unordered_map<uint64_t, uint64_t> ticket_counts_;
    std::deque<uint64_t> ticket_order_;
    static constexpr size_t kTicketCounts = 65536;
    static constexpr size_t kPredicateBytes = 8 + 20 * 256;
    std::map<uint64_t, Predicate> predicates_;
    uint64_t next_predicate_ = 1;
    /* Values of those retired, the oldest dropped past kPredicateResults. */
    std::unordered_map<uint64_t, bool> predicate_results_;
    /* Predicates made as the last one again (make_predicate_at): that one's id; the last kPredicateResults. */
    std::unordered_map<uint64_t, uint64_t> predicate_alias_;
    std::deque<uint64_t> predicate_alias_order_;
    std::deque<uint64_t> predicate_order_;
    static constexpr size_t kPredicateResults = 16384;
    id<MTLLibrary> predicate_lib_ = nil;
    id<MTLComputePipelineState> predicate_pso_ = nil;
    std::deque<AsyncSamples> async_samples_;
    bool finishing_samples_ = false;

    /*
     * Visibility buffer @b, no longer counted to: recycled with the command buffer that may still write or
     * read it (a predicate's kernel), or once the vertex predicates that read it are retired.
     */
    void drop_visibility(id<MTLBuffer> b);

    /* Adds the first counts reported to those before them since the reset. */
    void finish_first_samples();

    /* Predicate @as (an alias of the last one, if that is the same), or one numbered here if 0. */
    uint64_t make_predicate_at(uint64_t as, uint32_t condition, const uint64_t tickets_in[2],
                               const std::optional<uint32_t> payloads_in[2], const uint64_t values_in[2]);

    /* Predicate @pred, or what it is an alias of (make_predicate_at). */
    uint64_t predicate_of(uint64_t pred) const;

    /* The batch being recorded uses predicate @pred, if it is still one: its buffers are kept until that is done. */
    void keep_predicate(uint64_t pred);

    /* Those whose last batch the GPU has run: their values kept, their buffers recycled. */
    void retire_predicates();

    /* Predicate @p's value from its counts (finish_samples, or ticket_counts_ once finished): waited for. */
    bool predicate_on_cpu(const Predicate &p);
};

} // namespace tegra_gpu::metal::impl
