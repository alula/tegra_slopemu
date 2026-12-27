/*
 * Tegra X1 GM20B GPU core: what shaders read, gathered for the renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "core.h"
#include "draw.h"
#include "memory.h"
#include "renderer.h"
#include "shader_recompiler/shader_info.h"

namespace tegra_gpu {

class Channel;

/*
 * Where a program's resources are found: its constant buffers (kNumConstBuffers of them) and the texture
 * header and sampler pools, indexed as SAMPLER_BINDING (3D) or the QMD's SAMPLER_INDEX (compute) says.
 */
struct ResourceBindings {
    const ConstBufferBinding *cbufs = nullptr;
    uint64_t tic_address = 0;
    uint32_t tic_limit = 0;
    uint64_t tsc_address = 0;
    uint32_t tsc_limit = 0;
    bool via_header_index = false;
    uint32_t stage = 0; /* the host stage's number (0 compute): its uniform slots' */
};

/*
 * A buffer cache, as Ryujinx's: the renderer keeps a buffer for each region of memory (from a kAlign-aligned
 * address; one at an address replaced by a bigger one as bindings need), a binding is a range of one, and only the
 * bytes of it the renderer does not have yet are read and sent (ShaderResources::UniformUpdate). Of each page of a
 * region: its write_seq when last read (0: none; kUnmapped: not mapped, so read as zeros) and the bytes read then
 * ([lo, hi) in the page); a binding over the page reads again those it covers if the page was written since, else
 * only those it covers not read then. Constant
 * buffers' (each engine's, @shadow: the renderer keeps a copy of their bytes, as they are rewritten between draws)
 * and vertex, index and texel buffers' (a channel's: Channel::buffer_regions).
 */
class BufferRegions {
public:
    static constexpr uint64_t kAlign = 0x10000, kPage = 0x1000, kUnmapped = ~0ull;
    struct Region {
        uint64_t id = 0, base = 0, bytes = 0, flushes = ~0ull, used = 0;
        std::vector<uint64_t> seq;
        std::vector<std::pair<uint16_t, uint16_t>> read;
    };
    /* Regions of at least @min_bytes, the least used dropped past @max_regions of them or @max_total bytes. */
    BufferRegions(Channel &channel, uint64_t min_bytes, size_t max_regions, uint64_t max_total, bool shadow)
        : channel_(channel), min_bytes_(min_bytes), max_regions_(max_regions), max_total_(max_total), shadow_(shadow)
    {
    }
    ~BufferRegions(); /* (its regions dropped: Core::drop_uniform_region) */
    /* The region [@address, @address + @size) is a range of, made if none (Region pointers may then dangle). */
    Region &region(uint64_t address, uint64_t size);
    /*
     * The most index of a range bound as indices, as of its memory's write_seq @seq and the restart state (the 3D
     * engine's last_vertex).
     */
    struct IndexMost {
        uint64_t seq = 0;
        uint32_t restart_index = 0, most = 0;
        bool restart = false, any = false, known = false;
    };
    /* One with the range it is of. */
    struct IndexBoundMost : IndexMost {
        uint64_t address = 0;
        uint32_t size = 0, format = 0;
    };
    /*
     * A binding point's last range (a vertex stream's, the indices', a buffer texture's), as Ryujinx keeps a binding
     * per slot: bound again with no page looked at while it covers the range, and its mapping, the targets' changes
     * over it and its memory's versions (the gen table's slots, GpuMemory::gen_slots) stay. @seq: its memory's newest
     * write_seq as then.
     */
    struct Bound {
        Region *region = nullptr;
        uint64_t address = 0, size = 0, drops = 0, flushes = 0, changes = 0, watched = 0, gen = 0, seq = 0;
        static constexpr size_t kMaxGens = 32;
        uint32_t n_gens = 0, n_runs = 0;
        const uint64_t *gens[kMaxGens] = {};
        std::pair<uint64_t, uint64_t> runs[8];
        IndexBoundMost most; /* last: no other binding's check reads it */
        /* Into @to: the slots and runs it has only, not all room for them. */
        void copy_to(Bound &to) const;
    };
    /*
     * Whether [@address, @address + @size) is bound through @b as before, or else as the range was last bound at any
     * binding point (then into @b: as Ryujinx's buffer cache tracks a range whatever binds it, draws drawing other
     * meshes in turn through one stream), unchanged since: then its region and the offset in it, and its memory's
     * newest write_seq (0 if not told).
     */
    bool bound(Bound &b, uint64_t address, uint64_t size, uint64_t &region, uint32_t &offset, uint64_t &seq);
    /*
     * [@address, @address + @size) bound through @b anew, as bound gives it; the bytes of it the renderer lacks read
     * into @out's updates.
     */
    void bind(ShaderResources &out, Bound &b, uint64_t address, uint64_t size, uint64_t &region, uint32_t &offset,
              uint64_t &seq);
    /* That range as last bound at any binding point; null if not known (any more). */
    Bound *last_bound(uint64_t address, uint64_t size);
    /*
     * The bytes of [@address, @address + @size) region @r lacks, read into @out's updates; the newest
     * write_seq of its pages (0 if one cannot be told).
     */
    uint64_t sync(ShaderResources &out, Region &r, uint64_t address, uint64_t size);
    /*
     * Region @r, bound, has the @bytes at @from at [@va, @va + @bytes) for the draw of @out, whatever was read there:
     * what memory had a moment ago, no older than what sync read (a write not in it shows at the next). The renderer
     * leaves bytes alone that are the same.
     */
    void put(ShaderResources &out, const Region &r, uint64_t va, const void *from, uint32_t bytes);
    uint64_t use() { return ++uses_; }
    /* Regions dropped so far: a Region pointer taken as of another count may dangle. */
    uint64_t drops() const { return drops_; }

private:
    /* Room in @out for @size bytes going to @offset of region @r. */
    uint8_t *update(ShaderResources &out, const Region &r, uint64_t offset, uint64_t size);
    void drop(std::unordered_map<uint64_t, Region>::iterator it);
    Channel &channel_;
    const uint64_t min_bytes_;
    const size_t max_regions_;
    const uint64_t max_total_;
    const bool shadow_;
    std::unordered_map<uint64_t, Region> regions_; /* (by their address) */
    /* The last found of those of an address (recent): most are found there, without the map. */
    std::array<Region *, 1024> recent_{};
    Region *&recent(uint64_t base) { return recent_[base / kAlign % 1024]; }
    uint64_t uses_ = 0, drops_ = 0, total_ = 0;

    bool bound_still(Bound &b, uint64_t address, uint64_t size, uint64_t &region, uint32_t &offset, uint64_t &seq);
    /*
     * The ranges bound, by range_key: open addressing by the key's high bits (range_key mixes upwards), a few slots
     * probed, as a hash map would without its division and node.
     */
    static uint64_t range_key(uint64_t address, uint64_t size) { return address * 0x9e3779b97f4a7c15ull ^ size; }
    Bound *range_bound_find(uint64_t key);
    void range_bound_put(uint64_t key, const Bound &b);
    std::vector<Bound> range_bound_;
    static constexpr size_t kMaxRangeBound = 4096, kRangeSlotsLog2 = 13, kRangeSlots = 1 << kRangeSlotsLog2,
                            kRangeProbes = 8;
    struct RangeSlot {
        uint64_t key = 0;
        uint32_t index = 0; /* (into range_bound_, plus one; 0: empty) */
    };
    std::vector<RangeSlot> range_slots_; /* (made with the first range) */
    std::vector<std::pair<uint64_t, uint64_t>> bound_runs_;
};

/*
 * Gathers the uniform buffers, storage buffers and textures a program reads, as the 3D and compute engines
 * bind them; each engine has its own (it keeps what it learnt of textures between draws or dispatches).
 */
class ResourceGatherer {
public:
    /* The bytes of the storage buffers of @in written back in part (StorageBufferData::partial), as they are read. */
    static std::vector<BytesBefore> partly_written(const ShaderResources &in);
    /* @name: the engine's, for log messages. */
    ResourceGatherer(Channel &channel, const char *name);

    /* Those of a program translated as @info, into @out; its texture units are numbered from @unit on. */
    void gather(ShaderResources &out, const Shader::Info &info, const ResourceBindings &b, uint32_t &unit);
    /*
     * The region that has constant buffer @slot of stage @stage, gathered as bound at @address; null if the program was
     * not given the @bytes at @va of it.
     */
    const BufferRegions::Region *uniform_region(uint32_t stage, uint32_t slot, uint64_t address, uint64_t va,
                                                uint32_t bytes) const
    {
        const uint32_t si = stage * kSlotsPerStage + slot;
        if (slot >= kSlotsPerStage || si >= uniform_bound_.size()) {
            return nullptr;
        }
        const UniformBound &ub = uniform_bound_[si];
        return ub.region && ub.address == address && ub.drops == uniform_regions_.drops() && va >= address &&
                       va + bytes <= address + ub.size
                   ? ub.region
                   : nullptr;
    }
    /* @r, such a one, has the @bytes at @from at @va (BufferRegions::put). */
    void put_uniform(ShaderResources &out, const BufferRegions::Region &r, uint64_t va, const void *from,
                     uint32_t bytes)
    {
        uniform_regions_.put(out, r, va, from, bytes);
    }
    /*
     * @out's bindings gone, to be gathered again (RenderTargetCache::widen_outgrown). What was read into buffer regions
     * stays: it counts as handed over once read (BufferRegions::sync).
     */
    static void unbind(ShaderResources &out)
    {
        out.uniform_ranges.clear();
        out.textures.clear();
        out.storage_buffers.clear();
        out.images.clear();
    }
    /*
     * All gathered: whether to do so again (after unbind, from RenderTargetCache::begin_draw on). Once with targets as
     * wide as what else it uses needs (widen_outgrown); then, if its targets (@drawn: what it draws to) and images
     * cannot all be there, or an image has some of the layers of another written, with the images through memory
     * (ImageData::layers).
     */
    bool gather_again(const ShaderResources &out, std::span<const RenderTargetData> drawn);
    /* All programs' gathered (gather): the image buffers among @out's images, as storage buffers after theirs. */
    void gather_image_buffers(ShaderResources &out);
    /* Then: the @len bytes at @address, which the renderer writes for the draw, as a storage buffer too. Its number. */
    int gather_written(ShaderResources &out, uint64_t address, uint64_t len);
    /*
     * All gathered: of @out's storage buffers and textures, the pieces of pending writes that landed since (as what was
     * gathered after them looked at that memory) taken from memory, their reads gone. False if there were none.
     */
    bool take_landed(ShaderResources &out);
    /*
     * What of a texture's levels a shader reads past its sampler (sampled_view's); or that its sampler has the say, but
     * the shader goes by level 0's size whatever level that is (one that gathers, DRAW_TEXTURE's).
     */
    enum : uint32_t { kPastSampler = 1u << 17, kBySize = 1u << 18 };
    /* How a shader samples a texture, for the memos: its type, whether it is compared, and those. */
    static uint32_t sampled_view(const Shader::TextureDescriptor &desc)
    {
        return uint32_t(desc.type) | (desc.is_depth ? 1u << 16 : 0) | (desc.past_sampler ? kPastSampler : 0) |
               (desc.gathered ? kBySize : 0);
    }
    /* The texture of header @tic_index and sampler @tsc_index, sampled as @view (sampled_view). */
    void gather_texture(const ResourceBindings &b, uint32_t view, uint32_t tic_index, uint32_t tsc_index, TextureData &t);
    /* After a draw or dispatch: what it wrote of @images, but for those that are storage buffers of its own. */
    void images_written(const std::vector<ImageData> &images);

private:
    void alias_storage_buffer(ShaderResources &out);
    void gather_storage_buffer(ShaderResources &out, const ResourceBindings &b, uint32_t cbuf_index,
                               uint32_t cbuf_offset, bool written, bool read);
    /* The storage buffer of @len bytes at @address (@partial: StorageBufferData::partial), after @out's. */
    void gather_storage(ShaderResources &out, uint64_t address, uint64_t len, bool written, bool read, bool partial);
    uint32_t read_cbuf_word(const ResourceBindings &b, uint32_t index, uint32_t offset);
    /*
     * Pages read_cbuf_word read from this gather (GpuMemory::page_window), each looked up once: textures'
     * handles and storage buffers' addresses, most in one or two constant buffers. (Nothing observes what they had,
     * as a gather finds it: what it does on the way, loading targets from memory, makes none newer there.)
     */
    GpuMemory::Windows cbuf_windows_;
    template <typename Desc>
    uint32_t texture_handle(const ResourceBindings &b, const Desc &desc, uint32_t k);
    void gather_texture(const ResourceBindings &b, const Shader::TextureDescriptor &desc, uint32_t k,
                        TextureData &t);
    bool gather_over_reads(TextureData &t, const Surface &s, uint64_t span, const std::vector<Surface> &level_surfaces,
                           uint32_t levels, uint64_t layer_stride);
    uint64_t depth_target_at(const Tic &tic, const TextureFormat &format, uint64_t address);
    /* Image @img, of handle word @cbuf_offset of constant buffer @cbuf_index, accessed as @format. */
    void gather_image(const ResourceBindings &b, Shader::TextureType type, Shader::ImageFormat format,
                      uint32_t cbuf_index, uint32_t cbuf_offset, ImageData &img);
    void gather_image_targets(const Tic &tic, const TextureFormat &tf, uint32_t own, ImageData &img);
    void write_back_image(const ImageData &img);
    void gather_texture_buffer(ShaderResources &out, const ResourceBindings &b,
                               const Shader::TextureBufferDescriptor &desc, uint32_t k, TextureData &t);
    bool checked_texture(TextureData &t);
    struct TextureCheck;
    bool checked_texture(TextureCheck &c, TextureData &t);
    uint64_t hash_memory(uint64_t va, uint64_t len);
    struct ChunkHashes;
    uint64_t hash_chunks(uint64_t va, uint64_t len);
    bool rehash_chunks(ChunkHashes &c, uint64_t va, uint64_t len, size_t i, size_t j);

    Channel &channel_;
    const char *name_;
    bool widened_ = false, images_from_memory_ = false; /* (gather_again's, till all is gathered) */

    /*
     * The constant buffer cache (BufferRegions): regions of 128 KiB, any constant buffer from a region's
     * address on fits in one.
     */
    BufferRegions &uniform_regions_;
    /* Buffer textures', the channel's other buffers' too; and each unit's as last bound (by stage and unit). */
    BufferRegions &regions_;
    std::vector<BufferRegions::Bound> texel_bound_ = std::vector<BufferRegions::Bound>(96);
    /*
     * Each stage's constant buffer slots as last bound: while the physical runs' version (GpuMemory::runs_gen)
     * stays, nothing was written there since it was read (Ryujinx's buffer tracking), so the range is bound again with
     * no page looked at.
     */
    struct UniformBound {
        BufferRegions::Region *region = nullptr;
        uint64_t address = 0, flushes = ~0ull, gen = 0, drops = 0, changes = 0, watched = 0;
        uint32_t size = 0, n_runs = 0;
        std::pair<uint64_t, uint64_t> runs[2];
    };
    static constexpr uint32_t kSlotsPerStage = 18, kSlotStages = 6;
    std::array<UniformBound, kSlotsPerStage * kSlotStages> uniform_bound_{};
    std::vector<std::pair<uint64_t, uint64_t>> uniform_runs_;

    /*
     * Textures last taken from memory alone, none of the render targets newer there (gather_texture's
     * last steps), as of the targets' changes() and memory's flushes(). While neither has changed (or the targets'
     * changes were elsewhere: changed_over), the targets would answer as they did, so only memory can tell: while its write_seq stays and the renderer has that
     * copy, it stands, without the targets' lookups. (And while memory's write_generation, gen, stays as it was,
     * so does write_seq: no walk. And its physical runs, if few, spare the translations.)
     */
    struct TextureCheck {
        uint64_t changes, flushes, address, span, seq, gen;
        std::vector<std::pair<uint64_t, uint64_t>> runs; /* GpuMemory::physical_runs, or none */
    };
    static constexpr size_t kMaxCheckRuns = 8;
    static constexpr size_t kMaxTextureChecks = 16384;
    std::unordered_map<uint64_t, TextureCheck> texture_checks_;
    uint64_t texture_checks_cleared_ = 0; /* times cleared: BindMemo's check pointers as of a count */
    /* gather_texture's last key and base level by header words and view (2D, arrays, cubes), and flushes(). */
    struct KeyMemo {
        uint32_t tic[8] = {};
        uint32_t view = ~0u;
        uint64_t flushes = ~0ull, key = 0;
        uint32_t base_level = 0;
    };
    static constexpr size_t kKeyMemos = 4096; /* (a constant: indexed by a mask, not a division) */
    std::vector<KeyMemo> key_memo_ = std::vector<KeyMemo>(kKeyMemos);
    /*
     * gather_texture's answers that were render targets (a target, its parts, depth targets), by header and
     * sampler words and how the shader samples it, as of flushes() and the targets' changes(): given again while
     * those stay and each of the targets is still newer than memory, as Ryujinx's texture bindings stay until the
     * pool or the texture changes. (Another answer would need one of those to change: a target made, dropped, written
     * back or drawn into; a translation.)
     */
    struct TargetMemo {
        uint32_t tic[8] = {}, tsc[8] = {};
        uint32_t view = ~0u;
        uint64_t flushes = ~0ull, changes = ~0ull;
        bool written_back = false; /* its target found also once that has landed (find_texture) */
        TextureData t;
    };
    static constexpr size_t kTargetMemos = 1024;
    std::vector<TargetMemo> target_memo_ = std::vector<TargetMemo>(kTargetMemos);
    bool target_memo_hit(TargetMemo &m, uint32_t view, TextureData &t);
    struct BindMemo;
    void target_memo_keep(TargetMemo &m, uint32_t view, const TextureData &t, BindMemo &bind);

    /*
     * gather_texture's header and sampler words by the entries' addresses and how the shader samples them,
     * with the slots of target_memo_ and key_memo_ they hash to: while the entries' memory stays (its runs' version,
     * the translations, no target changed over it), as Ryujinx's bindings stay while the pools are not written.
     */
    struct BindMemo {
        uint64_t tic_va = 0, tsc_va = 0, flushes = 0, gen = 0, changes = 0;
        uint32_t view = ~0u, target_slot = 0, key_slot = 0, n_runs = 0;
        uint32_t tic[8] = {}, tsc[8] = {};
        std::pair<uint64_t, uint64_t> runs[4]; /* (physical: the header's, then the sampler's) */
        /*
         * Resolved last as a texture in memory whose renderer copy stood (checked_texture), not depth: what
         * it set and its check (texture_checks_, as of @cleared clearings), so that binding it again asks that
         * check only (no target memo, format, key memo or check lookup).
         */
        bool done = false;
        bool stencil = false;
        uint32_t base_level = 0, layers = 1;
        uint64_t key = 0, cleared = 0;
        TextureFormat format{};
        TextureCheck *check = nullptr;
    };
    static constexpr size_t kBindMemos = 2048;
    std::vector<BindMemo> bind_memo_ = std::vector<BindMemo>(kBindMemos);
    void bind_done(BindMemo &bind, uint32_t memo_view, const TextureData &t);
    /*
     * gather_texture's steps. texture_words: the header and sampler words into @t, as the bind memo has them while
     * their memory stays, else read (null: nothing more to do, as resolved before or not readable).
     * depth_target_texture: a depth texture as the depth target (or its layers) there (true: @t is that).
     * texture_levels: the levels' surfaces, from the base level's (@layer_stride: of its layers).
     * target_parts: its levels and layers (@surfaces, as TextureData::parts) as render targets the renderer copies
     * (true: @t is those).
     * read_texture_levels: its texels from memory into @t, level after level, each with all its layers.
     * gather_volume: all of these for a 3D one (kept in @memo, as @view of what @bind has, if it is targets).
     */
    void gather_volume(TextureData &t, TargetMemo &memo, uint32_t view, BindMemo &bind);
    BindMemo *texture_words(const ResourceBindings &b, uint32_t tic_index, uint32_t tsc_index, uint32_t memo_view,
                            bool is_depth, TextureData &t);
    bool depth_target_texture(TextureData &t, const TextureFormat &format, bool array, bool cube,
                              TargetMemo &target_memo, uint32_t memo_view, BindMemo &bind);
    std::vector<Surface> texture_levels(TextureData &t, const TextureFormat &format, uint64_t &layer_stride);
    bool target_parts(TextureData &t, const TextureFormat &format, const std::vector<Surface> &surfaces);
    std::vector<Surface> part_surfaces_; /* (what it is given: its room kept) */
    void read_texture_levels(TextureData &t, const TextureFormat &format, const std::vector<Surface> &level_surfaces,
                             uint64_t layer_stride);
    /*
     * Each texture unit's last binding (by stage and unit), as Ryujinx keeps a binding per slot: its entries
     * and view, and what gather_texture gave for them by a memo whose checks it repeats (the versions of the
     * entries' memory and, for a texture in memory, of its texels, as one list): given again with no lookups.
     */
    struct TextureSlot {
        enum Kind : uint8_t { kNone, kMemory, kTarget } kind = kNone;
        bool stencil = false;
        uint32_t view = ~0u, base_level = 0, layers = 1, n_gens = 0;
        uint64_t tic_va = 0, tsc_va = 0, flushes = 0, changes = 0, cleared = 0, gen = 0, key = 0, seq = 0;
        uint32_t tic[8] = {}, tsc[8] = {};
        TextureFormat format{};
        TargetMemo *target = nullptr;
        static constexpr size_t kMaxGens = 8;
        const uint64_t *gens[kMaxGens] = {};
    };
    static constexpr size_t kTextureSlots = 256;
    std::vector<TextureSlot> texture_slots_ = std::vector<TextureSlot>(kTextureSlots);
    /* The memo the last gather_texture's answer came from, for its slot (TextureSlot). */
    TextureSlot::Kind slot_kind_ = TextureSlot::kNone;
    BindMemo *slot_bind_ = nullptr;
    TargetMemo *slot_target_ = nullptr;
    bool texture_slot_hit(TextureSlot &s, uint64_t tic_va, uint64_t tsc_va, uint32_t view, bool is_depth,
                          TextureData &t);
    void texture_slot_keep(TextureSlot &s, const TextureData &t);
    std::vector<std::pair<uint64_t, uint64_t>> bind_runs_, bind_more_; /* (gather_texture's) */

    /* gather's constant buffers, into @out. */
    void gather_uniforms(ShaderResources &out, const Shader::Info &info, const ResourceBindings &b);
    /* gather's other bindings, into @out. */
    void gather_bindings(ShaderResources &out, const Shader::Info &info, const ResourceBindings &b, uint32_t &unit);
    std::vector<uint8_t> hash_scratch_; /* hash_memory's */
    /* hash_chunks': for spans of kChunkedHash and more, each chunk's hash and write_seq when hashed. */
    static constexpr uint64_t kChunkedHash = 1u << 20, kHashChunk = 64u << 10;
    static constexpr size_t kMaxChunkHashes = 256;
    struct ChunkHashes {
        std::vector<uint64_t> seqs, hashes;
    };
    std::unordered_map<uint64_t, ChunkHashes> chunk_hashes_;
};

} // namespace tegra_gpu
