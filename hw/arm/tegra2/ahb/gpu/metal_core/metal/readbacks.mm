/*
 * Tegra X1 GM20B GPU core: the Metal renderer's reads back to memory (Readbacks): reads of targets and
 * buffers by ticket, when their bytes are there, the draws claiming them, finishing and adopting them.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

uint64_t Readbacks::read_targets_async(size_t n, const uint64_t *ids, const Surface *surfaces,
                                       std::vector<uint8_t> *const *raws, bool *ok,
                                       const std::vector<ReadPiece> *pieces, const ReadFill *fill,
                                       const ReadInPlace *in_place, uint64_t ticket)
{
    @autoreleasepool {
        AsyncRead r;
        r.ticket = ticket ? ticket : next_ticket_++;
        for (size_t i = 0; i < n; i++) {
            id<MTLTexture> tex = nil, words = nil, samples = nil, *kept = nullptr;
            uint32_t bpr = 0;
            Surface s = surfaces[i];
            auto it = renderer_.target_cache_.targets_.find(ids[i]);
            if (it != renderer_.target_cache_.targets_.end() && it->second.texture) {
                renderer_.target_cache_.settle(it->second);
                tex = it->second.texture;
                kept = &it->second.words;
                bpr = it->second.width * rt_format_bytes(it->second.format);
                /*
                 * Multisampled: each sample as it is, as the console keeps them (raster_probe sample_locations), where
                 * the multisample copy is the target; else the resolved pixel in all its samples.
                 */
                if ((s.ms_x || s.ms_y) && (samples = renderer_.ms_samples(it->second, s.ms_x, s.ms_y))) {
                    tex = samples;
                    kept = nullptr;
                    bpr = static_cast<uint32_t>(samples.width) * rt_format_bytes(it->second.format);
                    s.ms_x = s.ms_y = 0;
                }
            } else if (auto d = renderer_.target_cache_.depth_targets_.find(ids[i]);
                       d != renderer_.target_cache_.depth_targets_.end() && d->second.texture) {
                /* A depth target: its texels as memory has them. */
                DepthTarget &dt = d->second;
                bpr = dt.width * TargetCache::zeta_bytes(dt.format);
                if ((s.ms_x || s.ms_y) &&
                    (words = renderer_.target_cache_.depth_sample_words(dt, s.ms_x, s.ms_y))) {
                    /* (each sample as it is, as colour's) */
                    tex = words;
                    bpr <<= s.ms_x;
                    s.ms_x = s.ms_y = 0;
                } else if (TargetCache::depth_is_words(dt.format)) {
                    renderer_.ensure_cmd(); /* (counted as a conversion is: batches end where they would with one) */
                    tex = dt.texture;
                } else {
                    /* (Of a part of it, its rows alone.) */
                    const uint32_t rows = dt.height - s.beside.above - s.beside.below;
                    tex = words = renderer_.target_cache_.depth_words(dt.format, dt.width, rows);
                    renderer_.target_cache_.depth_convert(dt, words, true, s.beside.above);
                    s.beside = {};
                }
            }
            ok[i] = tex != nil;
            if (!ok[i]) {
                continue;
            }
            /* The words or samples, once the read below is recorded. */
            struct Release {
                MetalRenderer *r;
                id<MTLTexture> words, samples;
                ~Release()
                {
                    r->target_cache_.retire_words(words);
                    r->retire(samples);
                }
            } release{ &renderer_, words, samples };
            if (in_place && !in_place[i].pieces.empty() && !renderer_.gpu_ram_.empty()) {
                /* Into memory itself: what the pixels leave is memory's own. */
                const auto ram_at = [&](const ReadInPlace::Piece &piece) {
                    const uint64_t at = static_cast<const uint8_t *>(piece.at) - renderer_.gpu_ram_base_;
                    return std::make_pair(renderer_.gpu_ram_[at / MetalRenderer::kGpuRamStride],
                                          at % MetalRenderer::kGpuRamStride);
                };
                const std::vector<ReadInPlace::Piece> &parts = in_place[i].pieces;
                renderer_.ensure_cmd();
                if (parts.size() == 1) {
                    const auto [ram, base] = ram_at(parts[0]);
                    renderer_.read_surface(tex, s, ram, base, parts[0].size, bpr, kept);
                    r.bufs.push_back({ i, ram, base, parts[0].size, nullptr });
                    continue;
                }
                /*
                 * In pieces: put together in a buffer of its own (memory's bytes, where the pixels may
                 * leave some), read into, and put back; all in order, on the GPU.
                 */
                const uint64_t size = parts.back().offset + parts.back().size;
                id<MTLBuffer> whole = renderer_.pool_.acquire_shared(size);
                std::vector<std::tuple<id<MTLBuffer>, uint64_t, uint64_t, uint64_t>> at; /* ram, base, offset, size */
                for (const ReadInPlace::Piece &piece : parts) {
                    const auto [ram, base] = ram_at(piece);
                    at.emplace_back(ram, base, piece.offset, piece.size);
                }
                const bool gather = !s.covers_all_bytes();
                if (gather) {
                    renderer_.rec([at, whole](EncCtx &x) {
                        id<MTLBlitCommandEncoder> blit = x.blit();
                        for (const auto &[ram, base, offset, n] : at) {
                            [blit copyFromBuffer:ram sourceOffset:base toBuffer:whole destinationOffset:offset size:n];
                        }
                    });
                }
                renderer_.read_surface(tex, s, whole, 0, size, bpr, kept);
                renderer_.rec([at, whole](EncCtx &x) {
                    id<MTLBlitCommandEncoder> blit = x.blit();
                    for (const auto &[ram, base, offset, n] : at) {
                        [blit copyFromBuffer:whole sourceOffset:offset toBuffer:ram destinationOffset:base size:n];
                    }
                });
                ReadBuf b{ i, whole, 0, size, nullptr };
                b.owned = true;
                r.bufs.push_back(b);
                continue;
            }
            std::vector<uint8_t> &raw = *raws[i];
            id<MTLBuffer> buf = renderer_.pool_.acquire_shared(raw.size());
            if (!surfaces[i].covers_all_bytes()) {
                uint8_t *dst = static_cast<uint8_t *>([buf contents]);
                if (!fill) {
                    std::memcpy(dst, raw.data(), raw.size());
                } else if (!(*fill)(i, dst)) {
                    ok[i] = false;
                    renderer_.pool_.recycle(buf);
                    continue;
                }
            }
            renderer_.ensure_cmd();
            if (pieces) {
                renderer_.copy_pieces(pieces[i], buf, 0);
            }
            renderer_.read_surface(tex, s, buf, 0, raw.size(), bpr, kept);
            r.bufs.push_back({ i, buf, 0, raw.size(), raws[i] });
        }
        if (r.bufs.empty() && !ticket) {
            return 0;
        }
        /* With the draws batched so far, sent with them. */
        r.batch = renderer_.last_batch();
        async_reads_.push_back(std::move(r));
        publish_read(async_reads_.back());
        return async_reads_.back().ticket;
    }
}

void Readbacks::name_written(const std::vector<StorageBufferData> &storage_buffers, uint64_t written_ticket)
{
    uint64_t ticket = 0;
    for (const StorageBufferData &b : storage_buffers) {
        if (b.written && b.ticket) {
            ticket = b.ticket;
        }
    }
    if (ticket) {
        for (AsyncRead &r : async_reads_) {
            if (r.ticket == ticket) {
                {
                    std::lock_guard lock(renderer_.res_mutex_);
                    read_res_.erase(ticket);
                }
                r.ticket = written_ticket;
                publish_read(r);
                return;
            }
        }
        renderer_.core_.log_once("gpu: metal: write-back %llu to name is gone", (unsigned long long)ticket);
    }
    AsyncRead r;
    r.ticket = written_ticket;
    size_t next = 0;
    for (const StorageBufferData &b : storage_buffers) {
        if (!b.written || !b.bytes()) {
            continue;
        }
        const size_t index = next++; /* (Core's, DrawInput::written_ranges: also past one that is gone) */
        /* (Reads land from their buffers' starts: finish_reads_to.) */
        if (b.from_ticket && !b.from_offset) {
            if (id<MTLBuffer> buf = claimed(b.from_ticket, b.from_index)) {
                r.bufs.push_back({ index, [buf retain], 0, b.bytes(), nullptr, true, true });
                continue;
            }
        }
        /* A kept copy, which a draw writes in place (storage_buffer). */
        if (!b.from_ticket && b.key && b.data.empty()) {
            const auto it = renderer_.buffers_.find(b.key);
            if (it != renderer_.buffers_.end() && it->second.buffer && it->second.size == b.size) {
                r.bufs.push_back({ index, [it->second.buffer retain], 0, b.size, nullptr, true, true });
                continue;
            }
        }
        id<MTLBuffer> buf = renderer_.pool_.acquire_shared(b.bytes());
        if (b.data.size() == b.bytes()) {
            std::memcpy([buf contents], b.data.data(), b.data.size());
            /* (With the pending writes that lay over it, as the draw would have had it.) */
            if (!b.pieces.empty() && !renderer_.merge_pieces(b.pieces, buf, 0)) {
                renderer_.ensure_cmd();
                renderer_.copy_pieces(b.pieces, buf, 0);
            }
            r.bufs.push_back({ index, buf, 0, b.bytes(), nullptr, true });
        } else {
            renderer_.core_.log_once("gpu: metal: a storage buffer written by a draw not drawn is gone");
            renderer_.pool_.recycle(buf);
        }
    }
    r.batch = renderer_.last_batch(); /* (after the pending writes it claimed, or copied) */
    async_reads_.push_back(std::move(r));
    publish_read(async_reads_.back());
}

bool Readbacks::reads_done(uint64_t ticket)
{
    std::lock_guard lock(renderer_.res_mutex_);
    auto it = read_res_.find(ticket);
    return it == read_res_.end() || read_res_done(it->second);
}

bool Readbacks::read_res_done(const ReadRes &res) const
{
    if (renderer_.gpu_lag() >= 0 && !renderer_.lag_real(MetalRenderer::kLagReads)) {
        const uint64_t batch = renderer_.lag_pub_.load(std::memory_order_acquire);
        const auto ran = [&](uint64_t b) { return !b || b + renderer_.gpu_lag() < batch; };
        return ran(res.batch) && ran(res.user);
    }
    const uint64_t batch = renderer_.batch_pub_.load(std::memory_order_acquire);
    const uint64_t done = renderer_.done_.load(std::memory_order_acquire);
    const auto ran = [&](uint64_t b) { return !b || (b < batch && done >= b); };
    return ran(res.batch) && ran(res.user);
}

bool Readbacks::take_reads(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use)
{
    std::vector<std::pair<size_t, const uint8_t *>> stores;
    {
        std::lock_guard lock(renderer_.res_mutex_);
        auto it = read_res_.find(ticket);
        if (it == read_res_.end() || it->second.taken || !read_res_done(it->second)) {
            return false;
        }
        it->second.taken = true;
        stores = it->second.stores;
    }
    for (const auto &[index, data] : stores) {
        use(index, data);
    }
    return true;
}

void Readbacks::release_reads(uint64_t ticket)
{
    finish_reads_at(ticket, nullptr, true);
}

void Readbacks::release_reads(uint64_t ticket, const std::vector<ReadAdopt> &adopts)
{
    finish_reads_at(ticket, nullptr, true, &adopts);
}

bool Readbacks::adopt_read(const ReadBuf &b, const ReadAdopt &a)
{
    if (!b.storage || b.superseded || b.base != 0 || b.size != a.size) {
        return false;
    }
    auto it = renderer_.buffers_.find(a.key);
    if (it != renderer_.buffers_.end() && it->second.buffer == b.buf) {
        it->second.seq = a.seq;
        renderer_.publish_buffer(a.key);
        return false;
    }
    /*
     * (@b.shared, by draws and dispatches since: those that read it, before any that writes it as the copy. One that
     * wrote it has a write-back of its own pending, which is asked for before the copy, and lands into it in turn.)
     */
    if (it != renderer_.buffers_.end()) {
        MetalRenderer::KeptBuffer &old = it->second;
        if (old.evicting || old.used == renderer_.draw_serial_) {
            return false;
        }
        renderer_.buffer_bytes_ -= old.size;
        renderer_.let_go(old);
    }
    MetalRenderer::KeptBuffer &k = renderer_.buffers_[a.key];
    k.buffer = b.buf;
    k.seq = a.seq;
    k.size = a.size;
    k.used = renderer_.draw_serial_;
    k.batch = renderer_.batch_;
    k.volatile_ = false;
    k.held[0] = k.held[1] = -1;
    renderer_.buffer_bytes_ += a.size;
    renderer_.publish_buffer(a.key);
    return true;
}

bool Readbacks::draws_from_read(uint64_t ticket, size_t index)
{
    AsyncRead *r = nullptr;
    const ReadBuf *b = read_buffer(ticket, index, r);
    return b && b->storage;
}

bool Readbacks::claim_read(uint64_t ticket, size_t index, uint64_t offset, uint64_t size, bool whole,
                           uint64_t serial)
{
    AsyncRead *r = nullptr;
    ReadBuf *b = const_cast<ReadBuf *>(read_buffer(ticket, index, r));
    if (!b || !b->storage || b->base != 0 || (whole ? offset != 0 || b->size != size : b->size < offset + size)) {
        return false;
    }
    b->shared = true;
    claims_.push_back({ ticket, index, [b->buf retain], serial });
    return true;
}

bool Readbacks::holds(id<MTLBuffer> buf) const
{
    for (const AsyncRead &r : async_reads_) {
        for (const ReadBuf &b : r.bufs) {
            if (b.buf == buf) {
                return true;
            }
        }
    }
    return std::any_of(claims_.begin(), claims_.end(), [&](const Claim &c) { return c.buf == buf; });
}

id<MTLBuffer> Readbacks::claimed(uint64_t ticket, size_t index) const
{
    for (const Claim &c : claims_) {
        if (c.ticket == ticket && c.index == index) {
            return c.buf;
        }
    }
    return nil;
}

void Readbacks::drop_claims(uint64_t serial)
{
    size_t n = 0;
    for (const Claim &c : claims_) {
        if (!serial || c.serial <= serial) {
            [c.buf release];
        } else {
            claims_[n++] = c;
        }
    }
    claims_.resize(n);
}

void Readbacks::forget_read(uint64_t ticket)
{
    for (AsyncRead &r : async_reads_) {
        if (r.ticket == ticket) {
            r.user = renderer_.batch_; /* (what wrote its buffers may still be recorded: kept until it is done) */
            finish_reads_at(ticket, nullptr, true);
            return;
        }
    }
}

void Readbacks::supersede(uint64_t ticket, size_t index, bool superseded)
{
    AsyncRead *r = nullptr;
    if (ReadBuf *b = const_cast<ReadBuf *>(read_buffer(ticket, index, r))) {
        b->superseded = superseded;
        publish_read(*r);
    }
}

uint64_t Readbacks::reads_started(uint64_t ticket)
{
    for (const AsyncRead &r : async_reads_) {
        if (r.ticket == ticket) {
            const uint64_t b = std::min(std::max(r.batch, r.user), renderer_.last_batch());
            if (renderer_.open_ && b == renderer_.batch_) {
                renderer_.flush_cmd(false);
            }
            return renderer_.batch_done(b, MetalRenderer::kLagFaults) ? 0 : b;
        }
    }
    return 0;
}

void Readbacks::finish_reads(uint64_t ticket)
{
    finish_reads_to(ticket, nullptr);
}

bool Readbacks::finish_reads_to(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use)
{
    return finish_reads_at(ticket, use, false);
}

bool Readbacks::finish_reads_at(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use,
                                bool taken, const std::vector<ReadAdopt> *adopts)
{
    for (auto it = async_reads_.begin(); it != async_reads_.end(); ++it) {
        if (it->ticket != ticket) {
            continue;
        }
        if (!taken && renderer_.open_ && (it->batch == renderer_.batch_ || it->user == renderer_.batch_)) {
            renderer_.flush_cmd(false);
        }
        if (!taken) {
            /* Read into guest memory itself, which may be written from now on: the copies from there are done too. */
            const bool in_memory = std::any_of(it->bufs.begin(), it->bufs.end(),
                                               [](const ReadBuf &b) { return !b.raw && !b.storage && !b.owned; });
            renderer_.wait_batch(in_memory ? std::max(it->batch, it->user) : it->batch);
        }
        for (const ReadBuf &b : it->bufs) {
            if (taken || (!b.raw && !b.storage) || b.superseded) {
                continue;
            } else if (use) {
                use(b.index, static_cast<const uint8_t *>([b.buf contents]));
            } else if (b.raw) {
                std::memcpy(b.raw->data(), [b.buf contents], b.raw->size());
            }
        }
        /* Its buffers are free once the uploads and draws from them are done too: with the batch then. */
        const bool used = !renderer_.batch_done(std::max(it->user, it->copied), MetalRenderer::kLagTickets);
        for (const ReadBuf &b : it->bufs) {
            bool adopted = false;
            for (size_t a = 0; adopts && a < adopts->size() && !adopted; a++) {
                adopted = (*adopts)[a].index == b.index && adopt_read(b, (*adopts)[a]);
            }
            if (adopted || (!b.raw && !b.storage && !b.owned)) {
                continue;
            } else if (b.shared) {
                /* Its reference, dropped once the draws from it are done. */
                renderer_.pending_slices_.push_back(UmaSlice{ b.buf, 0, 0, true, SIZE_MAX });
            } else if (used) {
                renderer_.pending_bufs_.push_back(b.buf);
            } else {
                renderer_.pool_.recycle(b.buf);
            }
        }
        {
            std::lock_guard lock(renderer_.res_mutex_);
            read_res_.erase(it->ticket);
        }
        async_reads_.erase(it);
        return use != nullptr;
    }
    return false;
}

void Readbacks::publish_read(const AsyncRead &r)
{
    std::lock_guard lock(renderer_.res_mutex_);
    ReadRes &res = read_res_[r.ticket];
    res.batch = r.batch;
    res.user = r.user;
    res.stores.clear();
    for (const ReadBuf &b : r.bufs) {
        if ((b.raw || b.storage) && !b.superseded) {
            res.stores.emplace_back(b.index, static_cast<const uint8_t *>([b.buf contents]));
        }
    }
}

const ReadBuf *Readbacks::read_buffer(uint64_t ticket, size_t index, AsyncRead *&read)
{
    for (AsyncRead &r : async_reads_) {
        if (r.ticket != ticket) {
            continue;
        }
        for (const ReadBuf &b : r.bufs) {
            if (b.index == index) {
                read = &r;
                return &b;
            }
        }
    }
    return nullptr;
}

} // namespace tegra_gpu::metal::impl
