/*
 * Tegra X1 GM20B GPU core: the Metal renderer's queries (Queries): counters, sample counts, predicates.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

/*
 * make_predicate's kernel: whether the predicate holds into args[1] (from that of the buffer
 * before it, @from, with p.copy); if not, the instance counts of the args[0] draws' indirect arguments (5 words each,
 * from args[2]) made 0. Each operand: p.base[k] plus the visibility counts at its p.slots[k] addresses.
 */
static NSString *const kPredicateMslSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct PredicateParams { uint condition; uint copy; uint slots[2]; uint has_payload[2]; uint payload[2]; ulong base[2]; };
kernel void predicate(device uint *args [[buffer(0)]], constant PredicateParams &p [[buffer(1)]],
                      device const ulong *slots [[buffer(2)]], device const uint *from [[buffer(3)]])
{
    bool on;
    if (p.copy != 0u) {
        on = from[1] != 0u;
    } else {
        ulong v[2];
        uint at = 0u;
        for (uint k = 0u; k < 2u; k++) {
            ulong c = p.base[k];
            for (uint i = 0u; i < p.slots[k]; i++) {
                c += *reinterpret_cast<device const ulong *>(slots[at + i]);
            }
            at += p.slots[k];
            v[k] = p.has_payload[k] != 0u ? (ulong(uint(c)) << 32 | ulong(p.payload[k])) : c;
        }
        on = p.condition == 2u ? v[0] != 0ul : p.condition == 3u ? v[0] == v[1] : v[0] != v[1];
    }
    args[1] = on ? 1u : 0u;
    if (!on) {
        const uint n = args[0];
        for (uint i = 0u; i < n; i++) {
            args[2u + 5u * i + 1u] = 0u;
        }
    }
}
)";

Queries::Queries(MetalRenderer &renderer, Core &core, id<MTLDevice> device, UmaBufferPool &pool)
    : renderer_(renderer), core_(core), device_(device), pool_(pool)
{
}

Queries::~Queries()
{
    [predicate_pso_ release];
    [predicate_lib_ release];
}

void Queries::count(Counter c, uint64_t n)
{
    if (!counted_before_ || !(kOnce & bit(c))) {
        counts_[size_t(c)] += n;
        if (c == Counter::kPrimitivesOut && rasterized_) {
            counts_[size_t(Counter::kClipperPrimitives)] += n;
        }
    }
}

void Queries::keep_primitive_counter(id<MTLBuffer> counter)
{
    keep_count({ counter, kOut | bit(Counter::kGeometryPrimitives) });
}

void Queries::keep_tessellation_count(id<MTLBuffer> levels, uint32_t params, uint32_t patches)
{
    keep_count({ levels, kOut | bit(Counter::kTessInvocations) | bit(Counter::kTessPrimitives), params, patches });
}

void Queries::keep_count(PendingCount p)
{
    p.counters &= counted_before_ ? ~kOnce : ~0u;
    if (!rasterized_) {
        p.counters &= ~bit(Counter::kClipperPrimitives);
    }
    for (size_t c = 0; c < kNumCounters; c++) {
        if (!counting_[c]) {
            p.counters &= ~(1u << c);
        }
    }
    if (p.counters) {
        counts_pending_.push_back(p);
    } else {
        renderer_.pending_bufs_.push_back(p.buffer);
    }
}

std::pair<uint64_t, uint64_t> Queries::tessellation_size(uint32_t params, const float *levels)
{
    std::vector<float> uv;
    std::vector<uint32_t> list;
    tessellate(params, levels, 0, uv, list);
    return { uv.size() / 2, list.size() / tessellation_primitive_vertices(params) };
}

void Queries::new_gpu_counter(Counter c)
{
    id<MTLBuffer> &b = gpu_counter(c);
    if (b) {
        renderer_.pending_bufs_.push_back(b);
    }
    b = pool_.acquire_shared(8);
    std::memset([b contents], 0, 8);
}

void Queries::reset_counter(Counter c)
{
    counting_[size_t(c)] = true;
    counts_[size_t(c)] = 0;
    if (c == Counter::kFragmentInvocations || c == Counter::kZcullTiles) {
        new_gpu_counter(c);
    }
    std::erase_if(counts_pending_, [&](PendingCount &p) {
        p.counters &= ~bit(c);
        if (p.counters) {
            return false;
        }
        renderer_.pending_bufs_.push_back(p.buffer); /* recycled with the command buffer that may still write it */
        return true;
    });
}

void Queries::add_pending_counts()
{
    renderer_.flush_cmd(true);
    for (const PendingCount &p : counts_pending_) {
        const auto add = [&](Counter k, uint64_t n) {
            if (p.counters & bit(k)) {
                counts_[size_t(k)] += n;
            }
        };
        if (p.tess_patches) {
            const auto *levels = static_cast<const float *>([p.buffer contents]);
            for (uint32_t r = 0; r < p.tess_patches; r++) {
                const auto [points, prims] =
                    tessellation_size(p.tess_params, levels + size_t(r) * Shader::Backend::MSL::kTessPatchWords);
                add(Counter::kTessInvocations, points);
                add(Counter::kTessPrimitives, prims);
                add(Counter::kPrimitivesOut, prims);
                add(Counter::kClipperPrimitives, prims);
            }
        } else {
            const uint32_t n = *static_cast<const uint32_t *>([p.buffer contents]);
            add(Counter::kPrimitivesOut, n);
            add(Counter::kClipperPrimitives, n);
            add(Counter::kGeometryPrimitives, n);
        }
        pool_.recycle(p.buffer);
    }
    counts_pending_.clear();
}

bool Queries::counter(Counter c, uint64_t &count)
{
    counting_[size_t(c)] = true;
    if (std::any_of(counts_pending_.begin(), counts_pending_.end(),
                    [&](const PendingCount &p) { return p.counters & bit(c); })) {
        add_pending_counts();
    }
    if (c == Counter::kFragmentInvocations || c == Counter::kZcullTiles) {
        if (id<MTLBuffer> b = gpu_counter(c); !b) {
            new_gpu_counter(c);
        } else {
            renderer_.flush_cmd(true);
            const auto *n = static_cast<const uint32_t *>([b contents]);
            counts_[size_t(c)] += uint64_t(n[1]) << 32 | n[0];
            std::memset([b contents], 0, 8);
        }
    }
    count = counts_[size_t(c)];
    return true;
}

void Queries::reset_samples()
{
    samples_epoch_++;
    for (id<MTLBuffer> b : visibility_owned_) {
        if (b == renderer_.pass_visibility_) {
            continue;
        }
        AsyncSamples *last = nullptr;
        for (AsyncSamples &r : async_samples_) {
            for (const auto &slot : r.slots) {
                if (slot.first == b) {
                    last = &r;
                    break;
                }
            }
        }
        if (last) {
            last->owned.push_back(b);
        } else {
            drop_visibility(b);
        }
    }
    visibility_owned_.clear();
    if (renderer_.pass_visibility_) {
        visibility_owned_.push_back(renderer_.pass_visibility_);
    }
    visibility_.clear();
}

void Queries::drop_visibility(id<MTLBuffer> b)
{
    gpu_read_.erase(b);
    if (held_.count(b)) {
        orphans_.insert(b);
    } else {
        renderer_.pending_bufs_.push_back(b);
    }
}

bool Queries::samples_passed(uint64_t &count)
{
    count = finish_samples(samples_passed_async());
    return true;
}

uint64_t Queries::samples_passed_async()
{
    samples_passed_async_as(renderer_.readbacks_.next_ticket_++);
    return async_samples_.back().ticket;
}

void Queries::samples_passed_async_as(uint64_t ticket)
{
    AsyncSamples r;
    r.ticket = ticket;
    r.epoch = samples_epoch_;
    r.slots = std::move(visibility_);
    visibility_.clear();
    r.owned = std::move(visibility_owned_);
    visibility_owned_.clear();
    if (renderer_.pass_visibility_) {
        /* The open pass's, which counts on: of the counts to come (in order, so it outlives these). */
        r.owned.erase(std::remove(r.owned.begin(), r.owned.end(), renderer_.pass_visibility_), r.owned.end());
        visibility_owned_.push_back(renderer_.pass_visibility_);
    }
    /* (The last batch sent, done or not: with SWVM_GPU_LAG the count decides, not what has been retired.) */
    r.batch = renderer_.last_batch();
    async_samples_.push_back(std::move(r));
}

bool Queries::samples_done(uint64_t ticket)
{
    for (const AsyncSamples &r : async_samples_) {
        if (r.ticket == ticket) {
            return renderer_.batch_done(r.batch, MetalRenderer::kLagSamples);
        }
    }
    return true;
}

uint64_t Queries::samples_started(uint64_t ticket)
{
    for (const AsyncSamples &r : async_samples_) {
        if (r.ticket == ticket) {
            if (renderer_.open_ && r.batch == renderer_.batch_) {
                renderer_.flush_cmd(false);
            }
            return renderer_.batch_done(r.batch, MetalRenderer::kLagFaults) ? 0 : r.batch;
        }
    }
    return 0;
}

uint64_t Queries::finish_samples(uint64_t ticket)
{
    /* One finished already (as those before another, or a predicate's on the CPU): its count. */
    if (std::none_of(async_samples_.begin(), async_samples_.end(),
                     [&](const AsyncSamples &r) { return r.ticket == ticket; })) {
        const auto known = ticket_counts_.find(ticket);
        if (known != ticket_counts_.end()) {
            return known->second;
        }
    }
    while (!async_samples_.empty()) {
        const bool last = async_samples_.front().ticket == ticket;
        finish_first_samples();
        if (last) {
            break;
        }
    }
    return samples_done_;
}

void Queries::finish_all_samples()
{
    if (!async_samples_.empty()) {
        finish_samples(async_samples_.back().ticket);
    }
}

void Queries::finish_first_samples()
{
    AsyncSamples &r = async_samples_.front();
    if (renderer_.open_ && r.batch == renderer_.batch_) {
        finishing_samples_ = true; /* (not those after it, in flush_cmd) */
        renderer_.flush_cmd(false);
        finishing_samples_ = false;
    }
    renderer_.wait_batch(r.batch);
    if (r.epoch != samples_epoch_done_) {
        samples_epoch_done_ = r.epoch;
        samples_done_ = 0;
    }
    for (const auto &[b, offset] : r.slots) {
        samples_done_ += *reinterpret_cast<const uint64_t *>(static_cast<const uint8_t *>([b contents]) + offset);
    }
    /* Its count, for predicates' values on the CPU (predicate_on_cpu). */
    ticket_counts_[r.ticket] = samples_done_;
    ticket_order_.push_back(r.ticket);
    while (ticket_order_.size() > kTicketCounts) {
        ticket_counts_.erase(ticket_order_.front());
        ticket_order_.pop_front();
    }
    for (id<MTLBuffer> b : r.owned) {
        if (held_.count(b) || gpu_read_.count(b)) {
            drop_visibility(b); /* read by predicates (make_predicate) */
        } else {
            pool_.recycle(b);
        }
    }
    async_samples_.pop_front();
}

void Queries::spare_samples()
{
    if (visibility_owned_.size() >= kMaxVisibilityBuffers) {
        samples_passed_async();
        async_samples_.back().spare = true;
    }
}

void Queries::finish_spare_samples()
{
    while (!finishing_samples_ && !async_samples_.empty() && async_samples_.front().spare &&
           samples_done(async_samples_.front().ticket)) {
        finish_first_samples();
    }
}

uint64_t Queries::make_predicate(uint32_t condition, const uint64_t tickets[2],
                                 const std::optional<uint32_t> payloads[2], const uint64_t values[2])
{
    return make_predicate_at(0, condition, tickets, payloads, values);
}

bool Queries::make_predicate_as(uint64_t as, uint32_t condition, const uint64_t tickets[2],
                                const std::optional<uint32_t> payloads[2], const uint64_t values[2])
{
    return make_predicate_at(as, condition, tickets, payloads, values) != 0;
}

uint64_t Queries::make_predicate_at(uint64_t as, uint32_t condition, const uint64_t tickets_in[2],
                                    const std::optional<uint32_t> payloads_in[2], const uint64_t values_in[2])
{
    if (condition < 2 || condition > 4 || !predicate_pipeline()) {
        return 0;
    }
    retire_predicates();
    const uint32_t operands = condition == 2 ? 1 : 2;
    /*
     * A count finished already (finish_samples, as those before another, or a predicate's on the CPU) is
     * as memory has the report: as predicate_on_cpu takes it. Not one numbered here: the caller then takes memory.
     */
    uint64_t tickets[2] = { tickets_in[0], tickets_in[1] }, values[2] = { values_in[0], values_in[1] };
    std::optional<uint32_t> payloads[2] = { payloads_in[0], payloads_in[1] };
    bool known_all = true;
    for (uint32_t k = 0; k < operands; k++) {
        if (!tickets[k] || std::any_of(async_samples_.begin(), async_samples_.end(),
                                       [&](const AsyncSamples &s) { return s.ticket == tickets[k]; })) {
            known_all = known_all && !tickets[k];
            continue;
        }
        const auto known = ticket_counts_.find(tickets[k]);
        if (!as || known == ticket_counts_.end()) {
            return 0;
        }
        const uint64_t c = known->second;
        values[k] = payloads[k] ? uint64_t(uint32_t(c)) << 32 | *payloads[k] : c;
        tickets[k] = 0;
        payloads[k].reset();
    }
    /* All known: its value, as the caller would take it from memory (drawn as it, not by the GPU). */
    if (known_all) {
        predicate_results_[as] = condition == 2 ? values[0] != 0 : condition == 3 ? values[0] == values[1]
                                                                                  : values[0] != values[1];
        predicate_order_.push_back(as);
        return as;
    }
    /* The last one again, while its inputs are the same. */
    if (!predicates_.empty()) {
        const auto &[last, p] = *predicates_.rbegin();
        bool same = p.condition == condition;
        for (uint32_t k = 0; k < operands && same; k++) {
            same = p.tickets[k] == tickets[k] && p.payloads[k] == payloads[k] &&
            (tickets[k] || p.values[k] == values[k]);
        }
        if (same) {
            if (as) {
                predicate_alias_[as] = last;
                predicate_alias_order_.push_back(as);
                while (predicate_alias_order_.size() > kPredicateResults) {
                    predicate_alias_.erase(predicate_alias_order_.front());
                    predicate_alias_order_.pop_front();
                }
            }
            return as ? as : last;
        }
    }
    struct Params {
        uint32_t condition, copy, slots[2], has_payload[2], payload[2];
        uint64_t base[2];
    } params{};
    params.condition = condition;
    std::vector<uint64_t> addresses;
    std::vector<id<MTLBuffer>> read;
    uint64_t after = 0; /* the last batch with counts it reads (counts_ready) */
    for (uint32_t k = 0; k < operands; k++) {
        if (!tickets[k]) {
            params.base[k] = values[k];
            continue;
        }
        /* The count since the reset: those finished before it (finish_samples), then those not. */
        const auto r = std::find_if(async_samples_.begin(), async_samples_.end(),
                                    [&](const AsyncSamples &s) { return s.ticket == tickets[k]; });
        if (r == async_samples_.end()) {
            return 0;
        }
        params.base[k] = samples_epoch_done_ == r->epoch ? samples_done_ : 0;
        const size_t before = addresses.size();
        for (auto s = async_samples_.begin(); s != std::next(r); ++s) {
            if (s->epoch != r->epoch) {
                continue;
            }
            after = std::max(after, s->batch);
            for (const auto &[b, offset] : s->slots) {
                if (b == renderer_.pass_visibility_) {
                    renderer_.end_pass(); /* its counts written before they are read */
                }
                gpu_read_.insert(b);
                addresses.push_back(b.gpuAddress + offset);
                if (std::find(read.begin(), read.end(), b) == read.end()) {
                    read.push_back(b);
                }
            }
        }
        params.slots[k] = uint32_t(addresses.size() - before);
        params.has_payload[k] = payloads[k].has_value();
        params.payload[k] = payloads[k].value_or(0);
    }
    Predicate p;
    p.condition = condition;
    for (uint32_t k = 0; k < operands; k++) {
        p.tickets[k] = tickets[k];
        p.values[k] = values[k];
        p.payloads[k] = payloads[k];
    }
    core_.log_once("gpu: metal: conditional rendering decided by the GPU");
    p.after = after;
    counts_ready(after);
    const uint64_t made = as ? as : next_predicate_++;
    if (addresses.size() <= kVertexPredicateSlots) {
        p.block = pool_.acquire_shared(kPredicateHeader + 16 + addresses.size() * sizeof(uint64_t));
        auto *b = static_cast<uint8_t *>([p.block contents]);
        const uint32_t header[kPredicateHeader / 4] = { condition,           params.slots[0],      params.slots[1],
                                                       params.has_payload[0], params.has_payload[1],
                                                       params.payload[0],     params.payload[1] };
        std::memcpy(b, header, sizeof(header));
        std::memcpy(b + kPredicateHeader, params.base, 16);
        std::memcpy(b + kPredicateHeader + 16, addresses.data(), addresses.size() * sizeof(uint64_t));
        for (id<MTLBuffer> r : read) {
            held_[r]++;
        }
        p.read = std::move(read);
        p.batch = renderer_.batch_;
        predicates_.emplace(made, p);
        return made;
    }
    p.args = pool_.acquire_shared(kPredicateBytes);
    std::memset([p.args contents], 0, 8);
    const UmaSlice list = pool_.stage_shared(addresses.data(), addresses.size() * sizeof(uint64_t));
    renderer_.ensure_cmd(false);
    p.batch = p.args_batch = renderer_.batch_;
    renderer_.rec([pso = predicate_pso_, args = p.args, list, params, read = std::move(read)](EncCtx &x) {
        id<MTLComputeCommandEncoder> enc = x.compute();
        [enc setComputePipelineState:pso];
        [enc setBuffer:args offset:0 atIndex:0];
        [enc setBytes:&params length:sizeof(params) atIndex:1];
        [enc setBuffer:list.buffer ? list.buffer : args offset:list.buffer ? list.offset : 0 atIndex:2];
        [enc setBuffer:args offset:0 atIndex:3];
        for (id<MTLBuffer> b : read) {
            [enc useResource:b usage:MTLResourceUsageRead];
        }
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    });
    if (list.buffer) {
        renderer_.pending_slices_.push_back(list);
    }
    predicates_.emplace(made, p);
    return made;
}

uint64_t Queries::predicate_of(uint64_t pred) const
{
    const auto it = predicate_alias_.find(pred);
    return it != predicate_alias_.end() ? it->second : pred;
}

void Queries::keep_predicate(uint64_t pred)
{
    if (const auto it = predicates_.find(predicate_of(pred)); it != predicates_.end()) {
        if (it->second.block) {
            counts_ready(it->second.after); /* (they may have been of the batch just sent) */
        }
        it->second.batch = renderer_.batch_;
    }
}

bool Queries::predicate_value(uint64_t pred)
{
    pred = predicate_of(pred);
    if (const auto it = predicate_results_.find(pred); it != predicate_results_.end()) {
        return it->second;
    }
    const auto it = predicates_.find(pred);
    if (it == predicates_.end()) {
        return true;
    }
    if (it->second.block) {
        return predicate_on_cpu(it->second);
    }
    if (renderer_.open_ && it->second.batch == renderer_.batch_) {
        renderer_.flush_cmd(false);
    }
    renderer_.wait_batch(it->second.batch);
    return static_cast<const uint32_t *>([it->second.args contents])[1] != 0;
}

void Queries::retire_predicates()
{
    for (auto it = predicates_.begin(); it != predicates_.end();) {
        if (!renderer_.batch_done(it->second.batch, MetalRenderer::kLagPredicates)) {
            ++it;
            continue;
        }
        Predicate &p = it->second;
        if (p.block) {
            predicate_results_[it->first] = predicate_on_cpu(p);
            pool_.recycle(p.block);
            for (id<MTLBuffer> b : p.read) {
                if (--held_[b] == 0) {
                    held_.erase(b);
                    if (orphans_.erase(b)) {
                        pool_.recycle(b);
                    }
                }
            }
        } else {
            predicate_results_[it->first] = static_cast<const uint32_t *>([p.args contents])[1] != 0;
            pool_.recycle(p.args);
        }
        predicate_order_.push_back(it->first);
        it = predicates_.erase(it);
    }
    while (predicate_order_.size() > kPredicateResults) {
        predicate_results_.erase(predicate_order_.front());
        predicate_order_.pop_front();
    }
}

bool Queries::predicate_on_cpu(const Predicate &p)
{
    uint64_t v[2] = {};
    for (uint32_t k = 0; k < (p.condition == 2 ? 1u : 2u); k++) {
        uint64_t c = p.values[k];
        if (p.tickets[k]) {
            const bool pending = std::any_of(async_samples_.begin(), async_samples_.end(),
                                             [&](const AsyncSamples &s) { return s.ticket == p.tickets[k]; });
            const auto known = ticket_counts_.find(p.tickets[k]);
            if (pending) {
                c = finish_samples(p.tickets[k]);
            } else if (known != ticket_counts_.end()) {
                c = known->second;
            } else {
                return true;
            }
        }
        v[k] = p.payloads[k] ? uint64_t(uint32_t(c)) << 32 | *p.payloads[k] : c;
    }
    return p.condition == 2 ? v[0] != 0 : p.condition == 3 ? v[0] == v[1] : v[0] != v[1];
}

id<MTLComputePipelineState> Queries::predicate_pipeline()
{
    if (!predicate_lib_) {
        NSError *err = nil;
        predicate_lib_ = [device_ newLibraryWithSource:kPredicateMslSource options:nil error:&err];
        id<MTLFunction> fn = [predicate_lib_ newFunctionWithName:@"predicate"];
        predicate_pso_ = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
        [fn release];
        if (!predicate_pso_) {
            core_.log("gpu: metal: predicate library failed: %s",
                      err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }
    return predicate_pso_;
}

void Queries::counts_ready(uint64_t last)
{
    if (last && last < renderer_.batch_) {
        renderer_.wait_batch(last);
    }
}

} // namespace tegra_gpu::metal::impl
