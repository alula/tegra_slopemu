/*
 * Tegra X1 GM20B GPU core: the Metal renderer's reads back to memory (Readbacks): reads of targets and
 * buffers by ticket, when their bytes are there, the draws claiming them, finishing and adopting them.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include "../renderer.h"
#include "renderer_types.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <unordered_map>
#include <vector>

#import <Metal/Metal.h>

namespace tegra_gpu::metal::impl {

class MetalRenderer;

/*
 * The reads of targets and buffers to memory, by ticket. The batches that do them and when those are done
 * are the renderer's: a reference to it (renderer_), whose friend this is.
 */
class Readbacks {
public:
    using ReadAdopt = Renderer::ReadAdopt;
    using ReadFill = Renderer::ReadFill;
    using ReadInPlace = Renderer::ReadInPlace;

    explicit Readbacks(MetalRenderer &renderer)
        : renderer_(renderer)
    {
    }

    Readbacks(const Readbacks &) = delete;
    Readbacks &operator=(const Readbacks &) = delete;

    /* The buffer read @index of read_targets_async @ticket brings, and that read; nil if gone. */
    const ReadBuf *read_buffer(uint64_t ticket, size_t index, AsyncRead *&read);

    uint64_t read_targets_async(size_t n, const uint64_t *ids, const Surface *surfaces,
                                std::vector<uint8_t> *const *raws, bool *ok,
                                const std::vector<ReadPiece> *pieces, const ReadFill *fill,
                                const ReadInPlace *in_place, uint64_t ticket);

    /*
     * A draw's or dispatch's write-back of @storage_buffers as @written_ticket (DrawInput's, ComputeInput's):
     * the renderer's, or if it made none (not run), one of its storage buffers written as they were (memory's then,
     * or the pending write's it claimed, or the kept copy's).
     */
    void name_written(const std::vector<StorageBufferData> &storage_buffers, uint64_t written_ticket);

    bool reads_done(uint64_t ticket);

    bool take_reads(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use);

    void release_reads(uint64_t ticket);

    void release_reads(uint64_t ticket, const std::vector<ReadAdopt> &adopts);

    bool draws_from_read(uint64_t ticket, size_t index);

    bool claim_read(uint64_t ticket, size_t index, uint64_t offset, uint64_t size, bool whole,
                    uint64_t serial);

    /* Whether a read not landed yet brings @buf's bytes, or a draw or dispatch to come has it claimed. */
    bool holds(id<MTLBuffer> buf) const;

    /* The buffer of claim (@ticket, @index), or nil. */
    id<MTLBuffer> claimed(uint64_t ticket, size_t index) const;

    /*
     * The claims of draw or dispatch @serial and those before, done: their references dropped. Not those of
     * later ones (with the core's render thread, made before this one ran); all if @serial is 0.
     */
    void drop_claims(uint64_t serial);

    /* Read @ticket will not be asked for (another has its buffers, or what they hold is not wanted): given up. */
    void forget_read(uint64_t ticket);

    /* Read @index of @ticket's write-back left out: a later one's, of the same buffer, lands it all. */
    void supersede(uint64_t ticket, size_t index, bool superseded = true);

    uint64_t reads_started(uint64_t ticket);

    void finish_reads(uint64_t ticket);

    bool finish_reads_to(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use);

    void publish_read(const AsyncRead &r);

    std::deque<AsyncRead> async_reads_;

    uint64_t next_ticket_ = 1;

private:
    MetalRenderer &renderer_;

    /* (Under res_mutex_.) */
    bool read_res_done(const ReadRes &res) const;

    /*
     * Read buffer @b (a storage buffer's write-back, landed) as kept copy @a (ReadAdopt): the copy it was written
     * in place of told memory's seq now; else it becomes the copy (the one before let go of). True if taken (not to
     * be given back).
     */
    bool adopt_read(const ReadBuf &b, const ReadAdopt &a);

    /* finish_reads_to, or (@taken: take_reads used its bytes) its buffers given back alone. */
    bool finish_reads_at(uint64_t ticket, const std::function<void(size_t index, const uint8_t *data)> &use,
                         bool taken, const std::vector<ReadAdopt> *adopts = nullptr);

    std::vector<Claim> claims_;

    std::unordered_map<uint64_t, ReadRes> read_res_;
};

} // namespace tegra_gpu::metal::impl
