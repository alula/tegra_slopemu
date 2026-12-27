/*
 * Tegra X1 GM20B GPU core: Maxwell compute engine (MAXWELL_COMPUTE_B).
 *
 * Dispatches as Ryujinx's Engine/Compute/ComputeClass.cs and ComputeQmd.cs
 * (Copyright Ryujinx Team and Contributors, MIT); the QMD layout as NVIDIA's
 * clb1c0qmd.h (QMDV00_06).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "channel.h"
#include "core.h"
#include "engine.h"
#include "i2m.h"
#include "renderer.h"
#include "resources.h"
#include "settings.h"

namespace tegra_gpu {

namespace {

/* Word offsets. The texture pools, program region and bindless slot are where the 3D engine has them. */
enum : uint32_t {
    kSendPcasA = 0x2b4 / 4, /* the QMD's address >> 8 */
    kSendSignalingPcasB = 0x2bc / 4,
    kTexSamplerAddress = 0x155c / 4,
    kTexSamplerLimit = 0x1564 / 4,
    kTexHeaderAddress = 0x1574 / 4,
    kTexHeaderLimit = 0x157c / 4,
    kProgramRegion = 0x1608 / 4,
    kBindlessTextureSlot = 0x2608 / 4,
};

/* The QMD's constant buffers. */
constexpr uint32_t kNumQmdConstBuffers = 8;

/*
 * Shared memory, at most: Metal's threadgroup memory on Apple GPUs (the GPU's is 48 KiB), as Ryujinx clamps it
 * to the host's.
 */
constexpr uint32_t kMaxSharedMemory = 48u << 10; /* the console's most a block (past Metal's: in device memory) */

/* Bits [lo, hi] of the QMD (at most 32 of them, in one or two words). */
uint32_t qmd_bits(const uint32_t *qmd, uint32_t hi, uint32_t lo)
{
    const uint64_t pair = qmd[lo / 32] | (hi / 32 != lo / 32 ? uint64_t(qmd[hi / 32]) << 32 : 0);
    const uint32_t n = hi - lo + 1;
    return uint32_t((pair >> (lo % 32)) & (n == 32 ? 0xffffffffull : (1ull << n) - 1));
}

class ComputeEngine : public Engine {
public:
    explicit ComputeEngine(Channel &channel)
        : Engine(channel, kClassCompute), i2m_(channel), resources_(channel, "compute")
    {
    }

protected:
    void on_write(uint32_t method, uint32_t value) override
    {
        if (i2m_.write(*this, method, value)) {
            return;
        }
        if (method == kSendSignalingPcasB) {
            dispatch();
        }
    }

private:
    /* SWVM_DRAW_LOG=1: each dispatch on stderr too, for debugging. */
    static bool draw_log() { return setting_on(SET_DRAW_LOG); }

    void dispatch()
    {
        /* Draws held back go first: the dispatch may read what they draw (and later draws what it writes). */
        channel_.flush_pending();

        GpuMemory &memory = channel_.memory();
        uint32_t qmd[64];
        const uint64_t qmd_address = uint64_t(reg(kSendPcasA)) << 8;
        if (!memory.read(qmd_address, qmd, sizeof(qmd))) {
            channel_.log_unimp("compute: cannot read QMD at 0x%llx", (unsigned long long)qmd_address);
            return;
        }
        ComputeProgramState state;
        state.program_region = reg64(kProgramRegion);
        state.program_offset = qmd_bits(qmd, 287, 256);
        state.workgroup_size = { qmd_bits(qmd, 607, 592), qmd_bits(qmd, 623, 608), qmd_bits(qmd, 639, 624) };
        const uint32_t shared = qmd_bits(qmd, 561, 544);
        state.shared_memory_size = std::min(shared, kMaxSharedMemory);
        if (shared > kMaxSharedMemory) {
            channel_.log_unimp("compute: %u bytes of shared memory", shared);
        }
        state.local_memory_size = qmd_bits(qmd, 1463, 1440) + qmd_bits(qmd, 1495, 1472);
        state.textures = { reg64(kTexHeaderAddress), reg(kTexHeaderLimit), qmd_bits(qmd, 382, 382) != 0,
                           reg64(kTexSamplerAddress), reg(kTexSamplerLimit) };
        state.bindless_slot = reg(kBindlessTextureSlot);
        ConstBufferBindings cbufs{};
        for (uint32_t i = 0; i < kNumQmdConstBuffers; i++) {
            if (qmd_bits(qmd, 640 + i, 640 + i)) {
                cbufs[0][i].address = qmd_bits(qmd, 959 + 64 * i, 928 + 64 * i) |
                                      uint64_t(qmd_bits(qmd, 967 + 64 * i, 960 + 64 * i)) << 32;
                cbufs[0][i].size = qmd_bits(qmd, 991 + 64 * i, 975 + 64 * i);
            }
        }
        ComputeInput &in = input_;
        reset_input(in);
        in.grid = { qmd_bits(qmd, 415, 384), qmd_bits(qmd, 431, 416), qmd_bits(qmd, 447, 432) };
        const auto &wg = state.workgroup_size;
        if (!in.grid[0] || !in.grid[1] || !in.grid[2] || !wg[0] || !wg[1] || !wg[2]) {
            qmd_releases(qmd);
            return;
        }

        if (draw_log()) {
            log_dispatch(state, in.grid, cbufs);
        }
        Core &core = channel_.core();
        in.pipeline = core.shaders().get_compute(memory, state, cbufs);
        if (!in.pipeline || !core.has_renderer()) {
            qmd_releases(qmd);
            return;
        }
        ResourceBindings b;
        b.cbufs = cbufs[0];
        b.tic_address = state.textures.address;
        b.tic_limit = state.textures.limit;
        b.tsc_address = reg64(kTexSamplerAddress);
        b.tsc_limit = reg(kTexSamplerLimit);
        b.via_header_index = state.textures.via_header_index;
        for (;;) {
            uint32_t unit = 0;
            core.targets().begin_draw();
            resources_.gather(in, in.pipeline->info, b, unit);
            resources_.gather_image_buffers(in);
            if (!resources_.gather_again(in, {})) {
                break;
            }
            ResourceGatherer::unbind(in);
        }
        resources_.take_landed(in);
        if (draw_log()) {
            log_resources(in);
        }
        if (setting_on(SET_TARGET_LOG)) {
            std::fputs("target dispatch", stderr);
            RenderTargetCache::log_sampled(in.textures);
            std::fputc('\n', stderr);
        }
        channel_.trace("compute: dispatch %ux%ux%u of %ux%ux%u", in.grid[0], in.grid[1], in.grid[2], wg[0], wg[1],
                       wg[2]);
        std::vector<BytesBefore> partly = ResourceGatherer::partly_written(in);
        stored_ranges(in);
        if (core.dispatch(in)) {
            /* Written back as draws' are: the render targets there see it (RenderTargetCache::on_access). */
            /* Queued (Core's render thread): the ticket and ranges Core gave them. */
            std::vector<std::pair<uint64_t, uint64_t>> deferred = std::move(in.written_ranges);
            uint64_t ticket = in.written_ticket;
            for (const StorageBufferData &sb : in.storage_buffers) {
                if (sb.written && sb.ticket) {
                    /* Brought later: in the renderer's order (StorageBufferData::index). */
                    ticket = sb.ticket;
                    deferred.resize(std::max(deferred.size(), sb.index + 1));
                    deferred[sb.index] = { sb.address, sb.bytes() };
                } else if (sb.written) {
                    core.targets().write_storage(memory, sb.address, sb.data, partly);
                }
            }
            if (ticket) {
                core.targets().defer_writes(memory, deferred, ticket, std::move(partly), stored_);
            }
            resources_.images_written(in.images);
        }
        qmd_releases(qmd);
    }

    /*
     * All that dispatch @in may change in its storage buffers into stored_, as [begin, end); none: not known. With what
     * a pending write may have changed that it goes on in the buffer of: that one brings nothing any more, this one
     * all of it (Readbacks::supersede).
     */
    void stored_ranges(const ComputeInput &in)
    {
        constexpr size_t kMost = 64; /* (each looked at by each draw that asks) */
        stored_.clear();
        for (const ComputePipeline::Store &s : in.pipeline->stores) {
            const StorageBufferData &b = in.storage_buffers[s.buffer];
            stored_.push_back({ b.start + b.into + s.begin, b.start + b.into + s.end });
        }
        if (stored_.empty()) {
            return;
        }
        for (const ImageData &img : in.images) {
            if (img.written && img.buffer) {
                stored_.push_back({ img.address, img.address + img.size });
            }
        }
        for (const StorageBufferData &b : in.storage_buffers) {
            if (!b.written || !b.from_ticket) {
                continue;
            }
            const auto *before = channel_.core().targets().stored(b.from_ticket);
            for (size_t i = 0; before && i < before->size(); i++) {
                if (std::find(stored_.begin(), stored_.end(), (*before)[i]) == stored_.end()) {
                    stored_.push_back((*before)[i]);
                }
            }
            if (!before || before->empty() || stored_.size() > kMost) {
                stored_.clear();
                return;
            }
        }
    }

    /*
     * The QMD's semaphore releases once the grid is done (SEMAPHORE_RELEASE_ENABLE0/1), as Ryujinx's
     * ComputeQmd lays them out: the payload (with a timestamp, four words), or a reduction of it.
     */
    void qmd_releases(const uint32_t *qmd)
    {
        for (uint32_t r = 0; r < 2; r++) {
            if (!qmd_bits(qmd, 202 + r, 202 + r)) {
                continue;
            }
            const uint32_t base = 736 + 96 * r;
            const uint64_t va = qmd_bits(qmd, base + 31, base) | uint64_t(qmd_bits(qmd, base + 39, base + 32)) << 32;
            const uint32_t payload = qmd_bits(qmd, base + 95, base + 64);
            if (qmd_bits(qmd, base + 58, base + 58)) {
                channel_.release_reduce(va, qmd_bits(qmd, base + 54, base + 52),
                                        qmd_bits(qmd, base + 57, base + 56) == 1, payload);
            } else if (qmd_bits(qmd, base + 63, base + 63)) {
                channel_.release_write(va, &payload, sizeof(payload));
            } else {
                const uint64_t report[2] = { payload, channel_.timestamp() };
                channel_.release_write(va, report, sizeof(report));
            }
        }
    }

    void log_dispatch(const ComputeProgramState &state, const std::array<uint32_t, 3> &grid,
                      const ConstBufferBindings &cbufs)
    {
        static uint64_t dispatches;
        const auto &wg = state.workgroup_size;
        std::fprintf(stderr,
                     "dispatch %llu: program at 0x%llx+0x%x, %ux%ux%u groups of %ux%ux%u, shared %u, local %u\n",
                     (unsigned long long)dispatches++, (unsigned long long)state.program_region, state.program_offset,
                     grid[0], grid[1], grid[2], wg[0], wg[1], wg[2], state.shared_memory_size,
                     state.local_memory_size);
        for (uint32_t i = 0; i < kNumQmdConstBuffers; i++) {
            if (cbufs[0][i].address) {
                std::fprintf(stderr, "  cbuf %u at 0x%llx, %u bytes\n", i, (unsigned long long)cbufs[0][i].address,
                             cbufs[0][i].size);
            }
        }
    }

    void log_resources(const ComputeInput &in)
    {
        std::fprintf(stderr, "  program %016llx\n", (unsigned long long)in.pipeline->id);
        for (const StorageBufferData &sb : in.storage_buffers) {
            std::fprintf(stderr, "  storage buffer at 0x%llx, %zu bytes%s\n", (unsigned long long)sb.address,
                         sb.data.size(), sb.written ? ", written" : "");
        }
        for (const TextureData &t : in.textures) {
            std::fprintf(stderr, "  unit %u: fmt 0x%x %ux%u type %u at 0x%llx%s%s\n", t.unit, t.tic.format(),
                         t.tic.width(), t.tic.height(), t.tic.type(), (unsigned long long)t.tic.address(),
                         t.target ? " (render target)" : t.parts.empty() ? "" : " (render targets)",
                         t.key ? "" : " (unbound)");
        }
    }

    InlineToMemory i2m_;
    ResourceGatherer resources_;
    std::vector<std::pair<uint64_t, uint64_t>> stored_; /* stored_ranges */
    /* Each dispatch's, made again (reset_input): what its vectors allocated kept. */
    ComputeInput input_;
};

} // namespace

std::unique_ptr<Engine> make_compute_engine(Channel &channel)
{
    return std::make_unique<ComputeEngine>(channel);
}

} // namespace tegra_gpu
