/*
 * Tegra X1 GM20B GPU core: Metal renderer. Surface transfers: detiled reads and uploads of textures, recorded in
 * order with the batch; read pieces copied.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

void MetalRenderer::copy_pieces(const std::vector<ReadPiece> &pieces, id<MTLBuffer> dst, uint64_t dst_offset)
{
    std::vector<Detiler::Copy> copies;
    for (const ReadPiece &piece : pieces) {
        AsyncRead *r = nullptr;
        const ReadBuf *src = readbacks_.read_buffer(piece.ticket, piece.index, r);
        if (!src) {
            core_.log("gpu: metal: read %llu is gone", (unsigned long long)piece.ticket);
            continue;
        }
        copies.push_back({ src->buf, src->base + piece.from, dst_offset + piece.to, piece.size });
        r->user = batch_;
        readbacks_.publish_read(*r);
    }
    if (copies.empty()) {
        return;
    }
    rec([this, copies = std::move(copies), dst](EncCtx &x) {
        detiler_.copy(x, copies.data(), copies.size(), dst);
    });
}

bool MetalRenderer::merge_pieces(const std::vector<ReadPiece> &pieces, id<MTLBuffer> dst, uint64_t dst_offset,
                                 const std::vector<std::pair<uint32_t, uint32_t>> &zero)
{
    /*
     * Whether a pending write has landed in memory by a draw depends on how fast the GPU went (complete_done):
     * landed, the draw takes memory as it is, its pass going on; pending, memory with the pieces over it. That
     * must not end the pass when the other does not (where passes end changes a few pixels: flush_at_pass_change),
     * so the pieces of reads in batches already sent are copied here if those are done, else by the GPU before this
     * batch (EncCtx::before): waited for, with the GPU behind, they held up a frame by milliseconds. A read of the
     * batch being recorded cannot have landed: copied by the GPU in turn (copy_pieces) as always.
     */
    uint64_t newest = 0;
    /*
     * By the GPU only from Metal buffers of the reads: guest memory may change once they have landed. (A storage
     * buffer that is the kept copy may too, but by the GPU alone, in this batch or later: after the copy.)
     */
    bool own = true;
    std::vector<Detiler::Copy> copies;
    for (const ReadPiece &piece : pieces) {
        AsyncRead *r = nullptr;
        const ReadBuf *src = readbacks_.read_buffer(piece.ticket, piece.index, r);
        if (!src || r->batch >= batch_ || [src->buf storageMode] == MTLStorageModePrivate) {
            return false;
        }
        newest = std::max(newest, r->batch);
        own = own && (src->raw || src->storage);
        copies.push_back({ src->buf, src->base + piece.from, dst_offset + piece.to, piece.size });
    }
    for (const auto &[from, end] : zero) {
        own = own && !((dst_offset + from) & 3) && !((end - from) & 3); /* (fillBuffer's) */
    }
    if (!own || batch_done(newest, kLagReads)) {
        wait_batch(newest);
        uint8_t *to = static_cast<uint8_t *>([dst contents]);
        for (const Detiler::Copy &c : copies) {
            std::memcpy(to + c.to, static_cast<const uint8_t *>([c.src contents]) + c.from, c.size);
        }
        for (const auto &[from, end] : zero) {
            std::memset(to + dst_offset + from, 0, end - from);
        }
        return true;
    }
    for (const ReadPiece &piece : pieces) {
        AsyncRead *r = nullptr;
        readbacks_.read_buffer(piece.ticket, piece.index, r);
        r->copied = batch_;
    }
    for (const Detiler::Copy &c : copies) {
        [c.src retain]; /* (until encoded: its read may land and let go of it before) */
    }
    open_ = true; /* (@dst is written once this batch is done, whatever else is in it) */
    rec([this, copies = std::move(copies), dst, dst_offset, zero](EncCtx &x) {
        detiler_.copy(x.before, copies.data(), copies.size(), dst);
        for (const auto &[from, end] : zero) {
            [x.before.blit() fillBuffer:dst range:NSMakeRange(dst_offset + from, end - from) value:0];
        }
        for (const Detiler::Copy &c : copies) {
            [c.src release];
        }
    });
    return true;
}

void MetalRenderer::read_surface(id<MTLTexture> tex, const Surface &s, id<MTLBuffer> dst, uint64_t dst_offset,
                                 uint64_t size, uint32_t bpr, id<MTLTexture> *kept)
{
    /* None if the detiler reads the texture itself. */
    id<MTLBuffer> lin = nil;
    id<MTLTexture> view = nil;
    const MTLPixelFormat words = detiler_.word_format(tex, s, bpr, 1, 0, false);
    if (words == MTLPixelFormatInvalid) {
        lin = pool_.acquire_shared(Detiler::read_bytes(tex, s, bpr));
        pending_bufs_.push_back(lin);
    } else if (kept) {
        view = Detiler::kept_view(tex, words, *kept);
    }
    if (holds_uploads()) {
        rec_surfaces();
    }
    surface_reads_.push_back({ tex, s, dst, size_t(dst_offset), size_t(size), bpr, lin, view });
}

void MetalRenderer::upload_surface(const Surface &s, uint32_t layers, id<MTLBuffer> raw, uint64_t offset, uint64_t size,
                                   uint64_t layer_bytes, id<MTLTexture> tex, uint32_t bpr, uint32_t bpi, uint32_t level,
                                   uint8_t bc, id<MTLTexture> *kept)
{
    /* None if the detiler writes the texture itself (BC1-BC3: decoded from it, always). */
    id<MTLBuffer> lin = nil;
    id<MTLTexture> view = nil;
    const MTLPixelFormat words = bc ? MTLPixelFormatInvalid : detiler_.word_format(tex, s, bpr, layers, level, true);
    if (words == MTLPixelFormatInvalid) {
        lin = pool_.acquire_shared(Detiler::upload_bytes(layers, bpi));
        pending_bufs_.push_back(lin);
    } else if (kept) {
        view = Detiler::kept_view(tex, words, *kept);
    }
    if (holds_reads()) {
        rec_surfaces();
    }
    surface_uploads_.push_back(
        { s, layers, raw, size_t(offset), size_t(size), size_t(layer_bytes), tex, bpr, bpi, lin, level, bc, view });
}

void MetalRenderer::hold_depth(const DepthConvert &d, bool pack)
{
    if (pack ? holds_uploads() : holds_reads()) {
        rec_surfaces();
    }
    (pack ? depth_packs_ : depth_unpacks_).push_back(d);
}

void MetalRenderer::rec_surfaces()
{
    /*
     * Reads write memory and buffers only, uploads their own textures: a pack may go before the reads held before it,
     * an unpack after the uploads held after it.
     */
    if (!depth_packs_.empty()) {
        push_op([packs = std::move(depth_packs_)](EncCtx &x) { TargetCache::encode_depth_packs(x, packs); });
        depth_packs_.clear();
    }
    if (!surface_reads_.empty()) {
        push_op([this, reads = std::move(surface_reads_)](EncCtx &x) {
            detiler_.read_from_textures(x, reads.data(), reads.size());
        });
        surface_reads_.clear();
    }
    if (!surface_uploads_.empty()) {
        push_op([this, ups = std::move(surface_uploads_)](EncCtx &x) {
            detiler_.upload_to_textures(x, ups.data(), ups.size());
        });
        surface_uploads_.clear();
    }
    if (!depth_unpacks_.empty()) {
        push_op([unpacks = std::move(depth_unpacks_)](EncCtx &x) { TargetCache::encode_depth_unpacks(x, unpacks); });
        depth_unpacks_.clear();
    }
}

} // namespace tegra_gpu::metal::impl
