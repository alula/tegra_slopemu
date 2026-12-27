/*
 * Tegra X1 GM20B GPU core: Metal renderer. Constant buffer regions, kept vertex/index/storage buffers, spare buffers.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

void MetalRenderer::UniformRegion::hold_back(uint32_t from, uint32_t to)
{
    for (size_t k = 0; k < stale.size();) {
        if (stale[k].first <= to && from <= stale[k].second) {
            from = std::min(from, stale[k].first);
            to = std::max(to, stale[k].second);
            stale[k] = stale.back();
            stale.pop_back();
        } else {
            k++;
        }
    }
    stale.push_back({ from, to });
}

void MetalRenderer::apply_uniforms(const ShaderResources &r)
{
    /*
     * (A draw's bindings made before a region was dropped, while gathering it, still name it: dropped from the
     * next draw or dispatch on, which a draw's next layer is not. Numbers are never used again.)
     */
    drawing_regions_.clear(); /* (none: a draw's own come after) */
    drawing_mirrors_.clear();
    drawing_reads_.clear();
    if (!layers_drawn_) {
        for (const uint64_t id : region_drops_) {
            auto it = uniform_regions_.find(id);
            if (it != uniform_regions_.end()) {
                release_region(it->second); /* (the draws binding it hold theirs) */
                uniform_regions_.erase(it);
            }
        }
        region_drops_.clear();
    }
    region_drops_.insert(region_drops_.end(), r.uniform_drops.begin(), r.uniform_drops.end());
    for (const ShaderResources::UniformUpdate &u : r.uniform_updates) {
        UniformRegion &g = uniform_regions_[u.region];
        if (!g.buffer) {
            g.buffer = [device_ newBufferWithLength:u.bytes options:MTLResourceStorageModeShared];
            g.bytes = u.bytes;
            g.shadowed = u.shadow;
            if (g.shadowed) {
                g.shadow.assign(u.bytes, 0);
                g.stamps.assign((u.bytes >> kStampShift) + 1, 0);
            }
            /* (Not zeroed: draws read only bytes given (updates), past a bound buffer a mirror's zeros.) */
        }
        if (u.offset + uint64_t(u.size) > g.bytes) {
            core_.log_once("gpu: metal: a buffer region update past its region");
            continue;
        }
        const uint8_t *data = r.uniform_bytes.data() + u.at;
        const bool in_use = g.batch > retired_batch_ && u.offset < g.hi && g.lo < u.offset + u.size;
        if (!g.shadowed) {
            uint8_t *contents = static_cast<uint8_t *>([g.buffer contents]);
            if (!std::memcmp(contents + u.offset, data, u.size)) {
                continue;
            }
            if (in_use) {
                /*
                 * (A copy of it, the old one kept as one of its own (UniformRegion::olders), made again of once
                 * the GPU is done with it: as Ryujinx's in-use buffer updates, without a buffer made each time.)
                 */
                id<MTLBuffer> copy = nil;
                for (size_t k = 0; k < g.olders.size() && !copy; k++) {
                    if (g.olders[k].second <= retired_batch_) {
                        copy = g.olders[k].first;
                        g.olders.erase(g.olders.begin() + k);
                    }
                }
                if (!copy) {
                    copy = [device_ newBufferWithLength:g.bytes options:MTLResourceStorageModeShared];
                }
                std::memcpy([copy contents], contents, g.bytes);
                if (g.olders.size() >= kRegionOlders) {
                    [g.olders.front().first release];
                    g.olders.erase(g.olders.begin());
                }
                g.olders.push_back({ g.buffer, g.batch }); /* (the draws binding it hold theirs) */
                g.buffer = copy;
                g.lo = UINT32_MAX;
                g.hi = 0;
                contents = static_cast<uint8_t *>([copy contents]);
            }
            std::memcpy(contents + u.offset, data, u.size);
            g.version++;
            continue;
        }
        uint8_t *shadow = g.shadow.data() + u.offset;
        if (!std::memcmp(shadow, data, u.size)) {
            continue;
        }
        std::memcpy(shadow, data, u.size);
        stamp_++;
        for (uint32_t p = u.offset >> kStampShift, last = (u.offset + u.size - 1) >> kStampShift; p <= last; p++) {
            g.stamps[p] = stamp_;
        }
        if (in_use) {
            g.hold_back(u.offset, u.offset + u.size);
        } else {
            std::memcpy(static_cast<uint8_t *>([g.buffer contents]) + u.offset, data, u.size);
        }
    }
}

bool MetalRenderer::notice(uint64_t key, uint64_t seq, uint64_t size)
{
    if (!kept_notices_.give(key, seq, size)) {
        for (auto &[k, b] : buffers_) {
            b.published = false;
        }
        return false;
    }
    return true;
}

UmaSlice MetalRenderer::stage_stream(const VertexStreamData &d)
{
    if (!d.fetch && d.zero.empty()) {
        return pool_.stage_shared(d.data.data(), d.data.size());
    }
    std::vector<uint8_t> bytes(d.data.begin(), d.data.end());
    for (const auto &[from, to] : d.zero) {
        std::fill(bytes.begin() + std::min<size_t>(from, bytes.size()),
                  bytes.begin() + std::min<size_t>(to, bytes.size()), 0);
    }
    return pool_.stage_padded(bytes.data(), bytes.size(), std::max<size_t>(d.fetch, bytes.size()));
}

UmaSlice MetalRenderer::stream_slice(const VertexStreamData &d)
{
    if (!d.pieces.empty()) {
        /* Memory with the pieces copied over it before the draw's render pass (after the reads). */
        UmaSlice s = stage_stream(d);
        if (s.buffer && merge_pieces(d.pieces, s.buffer, s.offset, d.zero)) {
            return s;
        }
        ensure_cmd();
        copy_pieces(d.pieces, s.buffer, s.offset);
        if (!d.zero.empty()) {
            /* The attributes the limit cuts: zero after the pieces too. */
            rec([buf = s.buffer, at = s.offset, zero = d.zero](EncCtx &x) {
                id<MTLBlitCommandEncoder> blit = x.blit();
                for (const auto &[from, to] : zero) {
                    [blit fillBuffer:buf range:NSMakeRange(at + from, to - from) value:0];
                }
            });
        }
        return s;
    }
    if (d.fetch || !d.zero.empty()) {
        return stage_stream(d);
    }
    if (d.read_ticket) {
        /* Its buffer stays the read's until this batch is done (finish_reads_to). */
        AsyncRead *r = nullptr;
        const ReadBuf *b = readbacks_.read_buffer(d.read_ticket, d.read_index, r);
        if (!b || !b->storage || d.read_offset + d.size > b->size) {
            return {};
        }
        r->user = batch_;
        readbacks_.publish_read(*r);
        drawing_reads_.push_back(d.read_ticket);
        return UmaSlice{ [b->buf retain], b->base + d.read_offset, d.size, true, SIZE_MAX };
    }
    if (d.region) {
        return region_slice(d.region, d.region_offset, uint32_t(d.size), uint32_t(d.used));
    }
    return d.data.empty() ? UmaSlice{} : pool_.stage_shared(d.data.data(), d.data.size());
}

id<MTLBuffer> MetalRenderer::kept_buffer_for(uint64_t key, uint64_t seq, const void *data, size_t n, uint64_t &size)
{
    id<MTLBuffer> buf = kept_buffer_change(key, seq, data, n, size);
    if (key && n) {
        publish_buffer(key);
    }
    return buf;
}

const ReadBytes &MetalRenderer::cpu_indices(DrawInput &in)
{
    if (in.indices.empty() && in.index_region && in.call.indexed) {
        auto it = uniform_regions_.find(in.index_region);
        if (it != uniform_regions_.end() && uint64_t(in.index_offset) + in.index_size <= it->second.bytes) {
            const auto *p = static_cast<const uint8_t *>([it->second.buffer contents]) + in.index_offset;
            in.indices.assign(p, p + in.index_size);
        }
    }
    return in.indices;
}

MetalRenderer::IndexHeld &MetalRenderer::index_held(uint64_t region, uint32_t offset, uint32_t size, uint64_t version)
{
    if (index_held_.size() > 4096) {
        index_held_.clear();
    }
    IndexHeld &k = index_held_[region * 0x9E3779B97F4A7C15ull ^ (uint64_t(offset) << 32 | size)];
    if (k.region != region || k.offset != offset || k.size != size || k.version != version) {
        k = IndexHeld{ region, version, size, offset };
    }
    return k;
}

UmaSlice MetalRenderer::uniform_slice(const ShaderResources &r, size_t i)
{
    const ShaderResources::UniformRange &u = r.uniform_ranges[i];
    if (u.region == ShaderResources::kUniformInline) {
        return pool_.stage_padded(r.uniform_bytes.data() + u.offset, u.size, u.padded);
    }
    auto it = u.region ? uniform_regions_.find(u.region) : uniform_regions_.end();
    if (it == uniform_regions_.end()) {
        if (u.region) {
            core_.log_once("gpu: metal: a constant buffer of a region not given");
        }
        return pool_.stage_padded(nullptr, 0, u.padded);
    }
    UniformRegion &g = it->second;
    if (g.batch <= retired_batch_) {
        /* (The GPU done with it: what was held back put in, nothing read by draws to come.) */
        for (const auto &[from, to] : g.stale) {
            std::memcpy(static_cast<uint8_t *>([g.buffer contents]) + from, g.shadow.data() + from, to - from);
        }
        g.stale.clear();
        g.lo = UINT32_MAX;
        g.hi = 0;
    }
    bool copy = u.padded > u.size || !g.shadowed;
    for (size_t k = 0; k < g.stale.size() && !copy; k++) {
        copy = g.stale[k].first < u.offset + u.size && u.offset < g.stale[k].second;
    }
    if (copy) {
        if (g.shadowed) {
            return range_mirror(g, u.region, u.offset, u.size, u.padded);
        }
        const uint8_t *bytes = static_cast<const uint8_t *>([g.buffer contents]);
        return pool_.stage_padded(bytes + u.offset, u.size, u.padded);
    }
    return region_use(g, u.offset, u.size);
}

UmaSlice MetalRenderer::region_slice(uint64_t region, uint32_t offset, uint32_t size, uint32_t used)
{
    auto it = uniform_regions_.find(region);
    if (it == uniform_regions_.end() || uint64_t(offset) + size > it->second.bytes) {
        core_.log_once("gpu: metal: a buffer of a region not given");
        return {};
    }
    return region_use(it->second, offset, size, used);
}

id<MTLBuffer> MetalRenderer::kept_buffer_change(uint64_t key, uint64_t seq, const void *data, size_t n, uint64_t &size)
{
    auto it = key ? buffers_.find(key) : buffers_.end();
    if (n) {
        if (!key) {
            return nil;
        }
        if (it != buffers_.end() && it->second.volatile_) {
            /*
             * Volatile, staged with each draw; but drawn from by kReviveUses draws in a row with its memory
             * unwritten (the same write_seq), kept again: made once per change rather than copied with each draw
             * (a buffer that changed once, then is drawn from hundreds of times a frame, as Ryujinx's tracking
             * lets a volatile region become tracked again).
             */
            KeptBuffer &k = it->second;
            if (k.volatile_seq != seq) {
                k.volatile_seq = seq;
                k.volatile_uses = 0;
            }
            if (++k.volatile_uses < kReviveUses) {
                return nil;
            }
            if (k.buffer) {
                buffer_bytes_ -= k.size;
                let_go(k);
            }
            k = KeptBuffer{};
        }
        if (it == buffers_.end()) {
            /*
             * Kept from the second draw that finds its memory as it was (the same write_seq): memory
             * drawn from once, as a buffer read at a new place each time, is staged instead, as making a buffer
             * and dropping it costs Metal far more than the copy.
             */
            if (seen_once_.size() >= kSeenOnce) {
                seen_once_.clear();
            }
            auto [s, fresh] = seen_once_.try_emplace(key, seq);
            if (fresh) {
                return nil;
            }
            if (s->second != seq) {
                s->second = seq;
                return nil;
            }
            seen_once_.erase(s);
            it = buffers_.emplace(key, KeptBuffer{}).first;
        } else if (it->second.buffer && it->second.size == n && it->second.seq >= seq) {
            /*
             * The same bytes again (memory unwritten since it was kept): a draw queued (Core's render thread)
             * before the one that kept it was told it is not. Kept: draws after may have been told it is.
             */
            it->second.used = draw_serial_;
            it->second.batch = batch_;
            drawn_keys_.push_back(key);
            it->second.seq = std::max(it->second.seq, seq);
            size = it->second.size;
            return [it->second.buffer retain];
        } else if (it->second.buffer) {
            /* Written before it was drawn from again: one that changes, staged with each draw from now on. */
            const bool changes = !it->second.reused;
            if (changes) {
                /*
                 * Its copy left as it was (and its seq), not drawn from: what draws queued before this
                 * one were told it has (kept_buffer) is there.
                 */
                KeptBuffer &k = it->second;
                k.volatile_ = true;
                k.volatile_seq = 0;
                k.volatile_uses = 0;
                k.reused = false;
                return nil;
            }
            buffer_bytes_ -= it->second.size;
            let_go(it->second);
            it->second = KeptBuffer{};
            if (changes) {
                it->second.volatile_ = true;
                return nil;
            }
        }
        id<MTLBuffer> buf = spare_buffers_.reuse(n);
        if (buf) {
            std::memcpy([buf contents], data, n);
        } else {
            buf = [device_ newBufferWithBytes:data length:n options:MTLResourceStorageModeShared];
            if (!buf) {
                return nil;
            }
        }
        it->second.buffer = buf;
        it->second.seq = seq;
        it->second.size = n;
        buffer_bytes_ += n;
    } else if (it == buffers_.end() || !it->second.buffer) {
        return nil;
    } else {
        it->second.reused = true;
    }
    it->second.used = draw_serial_;
    it->second.batch = batch_;
    drawn_keys_.push_back(key);
    size = it->second.size;
    return [it->second.buffer retain];
}

id<MTLBuffer> MetalRenderer::storage_buffer(const StorageBufferData &b, bool &kept)
{
    /*
     * A pending write's buffer (claim_read): read only, a reference released once the GPU is done (@kept);
     * written, one for the caller (shared: released, never given back to the pool).
     */
    if (b.from_ticket) {
        id<MTLBuffer> buf = readbacks_.claimed(b.from_ticket, b.from_index);
        if (!buf) {
            core_.log_once("gpu: metal: claimed storage buffer gone");
            buf = pool_.acquire_shared(b.size);
            std::memset([buf contents], 0, b.size);
        } else {
            [buf retain];
        }
        if (!b.written) {
            pending_slices_.push_back(UmaSlice{ buf, 0, b.size, true, SIZE_MAX });
        }
        kept = !b.written;
        return buf;
    }
    uint64_t size = 0;
    /*
     * Written, its kept copy as memory has it (a write-back landed into it, ReadAdopt): written in place, as
     * Ryujinx's buffer cache does, a reference for the caller (shared: released, not given back to the pool).
     */
    if (b.written && b.key && b.data.empty()) {
        auto it = buffers_.find(b.key);
        if (it != buffers_.end() && it->second.buffer && it->second.size == b.size) {
            KeptBuffer &k = it->second;
            k.used = draw_serial_;
            k.batch = batch_;
            k.reused = true;
            kept = false;
            return [k.buffer retain];
        }
        core_.log_once("gpu: metal: kept storage buffer written gone");
    }
    if (!b.written && b.key) {
        if (id<MTLBuffer> buf = kept_buffer_for(b.key, b.seq, b.data.data(), b.data.size(), size)) {
            pending_slices_.push_back(UmaSlice{ buf, 0, size, true, SIZE_MAX });
            kept = true;
            return buf;
        }
    }
    kept = false;
    /*
     * Written: a spare one first. Its write-back becomes the memory's kept copy (adopt_read), the copy it
     * replaces a spare: taken from the pool instead, each dispatch made a buffer and the spares, full, freed one.
     */
    const size_t n = std::max<size_t>(b.data.size(), b.size);
    id<MTLBuffer> buf = b.written ? spare_buffers_.reuse(n) : nil;
    if (!buf) {
        buf = pool_.acquire_shared(n);
    }
    std::memcpy([buf contents], b.data.data(), b.data.size());
    if (!b.pieces.empty() && !merge_pieces(b.pieces, buf, 0)) {
        /* Memory with the pieces copied over it before the draw's render pass (after the reads). */
        ensure_cmd();
        copy_pieces(b.pieces, buf, 0);
    }
    return buf;
}

void MetalRenderer::let_go(KeptBuffer &k)
{
    /* (As of this batch, not its last draw's: copy_pieces may use it later than draws.) */
    if (readbacks_.holds(k.buffer)) {
        pending_slices_.push_back(UmaSlice{ k.buffer, 0, 0, true, SIZE_MAX }); /* (the reference alone) */
    } else {
        spare_buffers_.add(k.buffer, k.size, batch_);
    }
    k.buffer = nil;
}

void MetalRenderer::trim_buffers()
{
    if (!evicting_.empty()) {
        size_t n = 0;
        for (const Evicting &e : evicting_) {
            if (run_marker_ <= e.at) {
                evicting_[n++] = e;
                continue;
            }
            evicting_bytes_ -= e.size;
            auto it = buffers_.find(e.key);
            if (it == buffers_.end()) {
                continue;
            }
            KeptBuffer &b = it->second;
            b.evicting = false;
            if (b.notice > e.made || b.used == draw_serial_) {
                b.published = false; /* (told again when published next: the engine may have dropped it) */
                continue;
            }
            buffer_bytes_ -= b.size;
            let_go(b);
            buffers_.erase(it);
        }
        evicting_.resize(n);
    }
    if (buffer_bytes_ - evicting_bytes_ <= kBufferBudget) {
        return;
    }
    std::vector<std::pair<uint64_t, uint64_t>> by_use;
    for (const auto &[key, b] : buffers_) {
        if (b.buffer && b.used != draw_serial_ && !b.evicting) {
            by_use.push_back({ b.used, key });
        }
    }
    std::sort(by_use.begin(), by_use.end());
    for (const auto &[used, key] : by_use) {
        if (buffer_bytes_ - evicting_bytes_ <= kBufferBudget * 3 / 4) {
            break;
        }
        /* (Room for the notice, not taken from the others: else next time.) */
        const uint64_t at = kept_notices_.head();
        if (kept_notices_.full(at)) {
            break;
        }
        notice(key, 0, 0);
        KeptBuffer &b = buffers_[key];
        b.evicting = true;
        evicting_.push_back({ key, at, kept_notices_.made(), b.size });
        evicting_bytes_ += b.size;
    }
}

void MetalRenderer::release_region(UniformRegion &g)
{
    [g.buffer release];
    for (const auto &[b, batch] : g.olders) {
        [b release];
    }
    g.olders.clear();
}

void MetalRenderer::publish_buffer(uint64_t key)
{
    /* (None made: the engine was never told of it, or dropped it before it was let go of, trim_buffers.) */
    auto it = buffers_.find(key);
    if (it == buffers_.end()) {
        return;
    }
    /* As published already (only this thread changes it, and drops both at once): not locked again. */
    KeptBuffer &b = it->second;
    const bool kept = b.buffer != nil && !b.volatile_;
    if (b.published && b.pub_seq == b.seq && b.pub_size == b.size && b.pub_kept == kept &&
        b.pub_volatile == b.volatile_) {
        return;
    }
    b.notice = kept_notices_.made() + 1;
    if (!notice(key, kept ? b.seq : 0, kept ? b.size : 0)) {
        return;
    }
    b.published = true;
    b.pub_seq = b.seq;
    b.pub_size = b.size;
    b.pub_kept = kept;
    b.pub_volatile = b.volatile_;
}

} // namespace tegra_gpu::metal::impl
