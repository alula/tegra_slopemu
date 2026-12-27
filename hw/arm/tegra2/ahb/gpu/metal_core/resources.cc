/*
 * Tegra X1 GM20B GPU core: what shaders read, gathered for the renderer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "resources.h"
#include "bc_decode.h"

#include <algorithm>
#include <bit>
#include <atomic>
#include <cstdlib>
#include <cstring>

#include "channel.h"
#include "core.h"
#include "shader_recompiler/backend/msl/emit_msl.h"
#include "surface.h"
#include "texture.h"
#include "video_core/textures/astc.h"

namespace tegra_gpu {

BufferRegions::~BufferRegions()
{
    for (const auto &[base, r] : regions_) {
        channel_.core().drop_uniform_region(r.id);
    }
}

void BufferRegions::drop(std::unordered_map<uint64_t, Region>::iterator it)
{
    channel_.core().drop_uniform_region(it->second.id);
    total_ -= it->second.bytes;
    if (Region *&found = recent(it->first); found == &it->second) {
        found = nullptr;
    }
    regions_.erase(it);
    drops_++;
}

BufferRegions::Region &BufferRegions::region(uint64_t address, uint64_t size)
{
    GpuMemory &memory = channel_.memory();
    const uint64_t base = address & ~(kAlign - 1), need = address + size - base;
    Region *&found = recent(base);
    if (found && found->base == base && found->bytes >= need && found->flushes == memory.flushes()) {
        return *found;
    }
    auto it = regions_.find(base);
    if (it == regions_.end() || it->second.bytes < need) {
        /* (A bigger one: by powers of two to 4 MiB, then by 1 MiB, so that one growing is made again rarely.) */
        uint64_t bytes = std::max(min_bytes_, need);
        bytes = bytes <= (4u << 20) ? std::bit_ceil(bytes) : (bytes + (1u << 20) - 1) & ~uint64_t((1u << 20) - 1);
        if (it != regions_.end()) {
            drop(it);
        }
        while (!regions_.empty() && (regions_.size() >= max_regions_ || total_ + bytes > max_total_)) {
            auto least = regions_.begin();
            for (auto j = regions_.begin(); j != regions_.end(); ++j) {
                if (j->second.used < least->second.used) {
                    least = j;
                }
            }
            drop(least);
        }
        it = regions_.try_emplace(base).first;
        Region &r = it->second;
        r.id = channel_.core().next_uniform_region();
        r.base = base;
        r.bytes = bytes;
        r.seq.assign(bytes / kPage, 0);
        r.read.assign(bytes / kPage, { 0, 0 });
        r.flushes = memory.flushes();
        total_ += bytes;
    }
    Region &r = it->second;
    /* (Memory mapped there another way since: nothing of it known read.) */
    if (r.flushes != memory.flushes()) {
        r.flushes = memory.flushes();
        std::fill(r.seq.begin(), r.seq.end(), 0);
        std::fill(r.read.begin(), r.read.end(), std::pair<uint16_t, uint16_t>{ 0, 0 });
    }
    found = &r;
    return r;
}

uint8_t *BufferRegions::update(ShaderResources &out, const Region &r, uint64_t offset, uint64_t size)
{
    const uint32_t at = uint32_t(out.uniform_bytes.size());
    out.uniform_bytes.resize(at + size);
    ShaderResources::UniformUpdate *last = out.uniform_updates.empty() ? nullptr : &out.uniform_updates.back();
    if (last && last->region == r.id && last->offset + last->size == offset && last->at + last->size == at) {
        last->size += uint32_t(size);
    } else {
        out.uniform_updates.push_back({ r.id, uint32_t(offset), uint32_t(size), at, uint32_t(r.bytes), shadow_ });
    }
    return out.uniform_bytes.data() + at;
}

void BufferRegions::put(ShaderResources &out, const Region &r, uint64_t va, const void *from, uint32_t bytes)
{
    std::memcpy(update(out, r, va - r.base, bytes), from, bytes);
}

uint64_t BufferRegions::sync(ShaderResources &out, Region &r, uint64_t address, uint64_t size)
{
    GpuMemory &memory = channel_.memory();
    const uint64_t base = r.base, first = address - base, end = first + size;
    uint64_t newest = 0;
    bool all_known = true;
    const auto read = [&](uint64_t from, uint64_t to) {
        memory.read_partial(base + from, update(out, r, from, to - from), to - from);
    };
    for (uint64_t p = first / kPage; p * kPage < end; p++) {
        const uint64_t page = p * kPage;
        const uint16_t lo = uint16_t(std::max(first, page) - page),
                       hi = uint16_t(std::min(end, page + kPage) - page);
        /*
         * (Of the binding's bytes only, as Ryujinx syncs a binding's range: asking of or reading others lands the
         * pending writes and writes back the render targets there, RenderTargetCache::on_access, ahead of time.)
         */
        uint64_t seq = 0;
        const bool mapped = memory.write_seq(base + page + lo, hi - lo, seq), known = mapped && seq;
        all_known &= known;
        newest = std::max(newest, seq);
        /* (Not mapped: zeros, as long as the mappings stay, region.) */
        const uint64_t is = mapped ? seq : kUnmapped;
        auto &[rlo, rhi] = r.read[p];
        if (is && r.seq[p] == is && rlo < rhi && lo <= rhi && rlo <= hi) {
            /* (Unwritten since, the bytes read then next to or over these: those not read then, one run.) */
            if (lo < rlo) {
                read(page + lo, page + rlo);
                rlo = lo;
            }
            if (rhi < hi) {
                read(page + rhi, page + hi);
                rhi = hi;
            }
            continue;
        }
        /* (Written since, never read, or apart from what was: these, as of the write_seq taken before.) */
        read(page + lo, page + hi);
        r.seq[p] = is;
        rlo = lo;
        rhi = hi;
    }
    return all_known ? newest : 0;
}

void BufferRegions::Bound::copy_to(Bound &to) const
{
    to.region = region;
    to.address = address;
    to.size = size;
    to.drops = drops;
    to.flushes = flushes;
    to.changes = changes;
    to.watched = watched;
    to.gen = gen;
    to.seq = seq;
    to.n_gens = n_gens;
    to.n_runs = n_runs;
    to.most = most;
    std::copy_n(gens, n_gens, to.gens);
    std::copy_n(runs, n_runs, to.runs);
}

bool BufferRegions::bound_still(Bound &b, uint64_t address, uint64_t size, uint64_t &region, uint32_t &offset,
                                uint64_t &seq)
{
    GpuMemory &memory = channel_.memory();
    RenderTargetCache &targets = channel_.core().targets();
    if (!b.region || !b.n_gens || address < b.address || address + size > b.address + b.size ||
        b.drops != drops() || b.flushes != memory.flushes() ||
        GpuMemory::slots_gen(b.gens, b.n_gens) != b.gen) {
        return false;
    }
    /* (No change over watched memory since, one compare; else whether one was over this.) */
    if (b.watched != targets.watched_changes()) {
        const uint64_t changes = targets.changes();
        if (b.changes != changes && targets.changed_over({ b.runs, b.runs + b.n_runs }, b.changes)) {
            return false;
        }
        b.changes = changes;
        b.watched = targets.watched_changes();
    }
    b.region->used = use();
    region = b.region->id;
    offset = uint32_t(address - b.region->base);
    seq = b.seq;
    return true;
}

bool BufferRegions::bound(Bound &b, uint64_t address, uint64_t size, uint64_t &region, uint32_t &offset, uint64_t &seq)
{
    if (bound_still(b, address, size, region, offset, seq)) {
        return true;
    }
    Bound *any = last_bound(address, size);
    if (!any || !bound_still(*any, address, size, region, offset, seq)) {
        return false;
    }
    any->copy_to(b);
    return true;
}

BufferRegions::Bound *BufferRegions::last_bound(uint64_t address, uint64_t size)
{
    Bound *any = range_bound_find(range_key(address, size));
    return any && any->address == address && any->size == size ? any : nullptr;
}

BufferRegions::Bound *BufferRegions::range_bound_find(uint64_t key)
{
    if (range_slots_.empty()) {
        return nullptr;
    }
    for (size_t i = 0, at = key >> (64 - kRangeSlotsLog2); i < kRangeProbes; i++) {
        const RangeSlot &s = range_slots_[(at + i) & (kRangeSlots - 1)];
        if (!s.index) {
            return nullptr;
        }
        if (s.key == key) {
            return &range_bound_[s.index - 1];
        }
    }
    return nullptr;
}

void BufferRegions::range_bound_put(uint64_t key, const Bound &b)
{
    if (Bound *found = range_bound_find(key)) {
        *found = b;
        return;
    }
    if (range_slots_.empty()) {
        range_slots_.resize(kRangeSlots);
    }
    const size_t at = key >> (64 - kRangeSlotsLog2);
    if (range_bound_.size() < kMaxRangeBound) {
        for (size_t i = 0; i < kRangeProbes; i++) {
            RangeSlot &s = range_slots_[(at + i) & (kRangeSlots - 1)];
            if (!s.index) {
                range_bound_.push_back(b);
                s = { key, uint32_t(range_bound_.size()) };
                return;
            }
        }
        /* (Its slots all taken: the range in one of them forgotten for this one, its entry reused.) */
        RangeSlot &s = range_slots_[(at + (key & (kRangeProbes - 1))) & (kRangeSlots - 1)];
        range_bound_[s.index - 1] = b;
        s.key = key;
        return;
    }
    /* (Full: all forgotten, as the map was cleared when full; then this one.) */
    range_bound_.clear();
    std::fill(range_slots_.begin(), range_slots_.end(), RangeSlot{});
    range_bound_.push_back(b);
    range_slots_[at & (kRangeSlots - 1)] = { key, 1 };
}

void BufferRegions::bind(ShaderResources &out, Bound &b, uint64_t address, uint64_t size, uint64_t &region,
                         uint32_t &offset, uint64_t &seq)
{
    GpuMemory &memory = channel_.memory();
    RenderTargetCache &targets = channel_.core().targets();
    const uint64_t changes = targets.changes();
    Region &r = this->region(address, size);
    r.used = use();
    b = {};
    /* (Its versions before the reads: a write meanwhile shows next time.) */
    if (memory.physical_runs(address, size, bound_runs_, 8)) {
        const size_t n = memory.gen_slots(bound_runs_.data(), bound_runs_.size(), b.gens, Bound::kMaxGens);
        if (n) {
            b.n_gens = uint32_t(n);
            b.gen = GpuMemory::slots_gen(b.gens, n);
            b.n_runs = uint32_t(bound_runs_.size());
            std::copy(bound_runs_.begin(), bound_runs_.end(), b.runs);
            /* (Watched before the changes are taken: one after shows.) */
            targets.watch({ b.runs, b.runs + b.n_runs });
        }
    }
    b.region = &r;
    b.address = address;
    b.size = size;
    b.drops = drops();
    b.flushes = memory.flushes();
    b.changes = changes;
    b.watched = targets.watched_changes();
    seq = b.seq = sync(out, r, address, size);
    region = r.id;
    offset = uint32_t(address - r.base);
    if (b.n_gens) {
        range_bound_put(range_key(address, size), b);
    }
}

void ResourceGatherer::gather(ShaderResources &out, const Shader::Info &info, const ResourceBindings &b,
                              uint32_t &unit)
{
    gather_uniforms(out, info, b);
    gather_bindings(out, info, b, unit);
}

ResourceGatherer::ResourceGatherer(Channel &channel, const char *name)
    : channel_(channel), name_(name), uniform_regions_(channel.uniform_regions()),
      regions_(channel.buffer_regions())
{
}

bool ResourceGatherer::take_landed(ShaderResources &out)
{
    const RenderTargetCache &targets = channel_.core().targets();
    bool any = false, more; /* (reading one's bytes may land others) */
    const auto take = [&](auto &data, std::vector<ReadPiece> &pieces) {
        std::erase_if(pieces, [&](const ReadPiece &p) {
            if (targets.read_pending(p.ticket)) {
                return false;
            }
            if (p.to + p.size <= data.size() && !channel_.memory().read(p.address, data.data() + p.to, p.size)) {
                channel_.log_unimp("%s: cannot read what landed at 0x%llx", name_, (unsigned long long)p.address);
            }
            any = more = true;
            return true;
        });
    };
    do {
        more = false;
        for (StorageBufferData &sb : out.storage_buffers) {
            take(sb.data, sb.pieces);
        }
        for (TextureData &t : out.textures) {
            take(t.data, t.pieces);
        }
    } while (more);
    return any;
}

void ResourceGatherer::gather_uniforms(ShaderResources &out, const Shader::Info &info, const ResourceBindings &b)
{
    GpuMemory &memory = channel_.memory();
    RenderTargetCache &targets = channel_.core().targets();
    const uint64_t use = uniform_regions_.use();
    /* Whether the GPU wrote nothing there since that memory does not have yet: one compare, but if it did near. */
    const auto unchanged = [&](UniformBound &ub) {
        if (ub.watched != targets.watched_changes()) {
            const uint64_t changes = targets.changes();
            if (targets.changed_over({ ub.runs, ub.runs + ub.n_runs }, ub.changes)) {
                return false;
            }
            ub.changes = changes;
            ub.watched = targets.watched_changes();
        }
        return true;
    };
    for (const auto &desc : info.constant_buffer_descriptors) {
        for (uint32_t k = 0; k < desc.count; k++) {
            /*
             * As much as the shader reads (all of it if it indexes the buffer): the rest is never read. What
             * is past the bound buffer stays zero.
             */
            const uint32_t used = std::min(info.constant_buffer_used_sizes[desc.index + k], kUniformBufferSize);
            const ConstBufferBinding &cb = b.cbufs[desc.index + k];
            const uint32_t size = cb.address ? std::min({ cb.size, kUniformBufferSize, used }) : 0;
            const uint32_t padded = std::max(used, 16u);
            if (!size) {
                out.uniform_ranges.push_back({ 0, 0, 0, padded });
                continue;
            }
            const uint32_t si = b.stage * kSlotsPerStage + desc.index + k;
            UniformBound *ub = si < uniform_bound_.size() ? &uniform_bound_[si] : nullptr;
            /* Bound there before and unwritten since (by its runs' version): as it was. */
            if (ub && ub->region && ub->address == cb.address && ub->size == size && ub->n_runs &&
                ub->drops == uniform_regions_.drops() && ub->flushes == memory.flushes() &&
                memory.runs_gen(ub->runs, ub->n_runs) == ub->gen && unchanged(*ub)) {
                ub->region->used = use;
                out.uniform_ranges.push_back({ ub->region->id, uint32_t(cb.address - ub->region->base), size, padded });
                continue;
            }
            BufferRegions::Region &r = uniform_regions_.region(cb.address, size);
            r.used = use;
            /* (Its runs' version before the reads: a write meanwhile shows next time.) */
            if (ub) {
                *ub = { .region = &r, .address = cb.address, .flushes = memory.flushes(),
                        .drops = uniform_regions_.drops(), .size = size };
                if (memory.physical_runs(cb.address, size, uniform_runs_, 2)) {
                    std::copy(uniform_runs_.begin(), uniform_runs_.end(), ub->runs);
                    ub->n_runs = uint32_t(uniform_runs_.size());
                    ub->gen = memory.runs_gen(ub->runs, ub->n_runs);
                    /* (Watched before the changes are taken: one after shows, as what the reads below land.) */
                    targets.watch({ ub->runs, ub->runs + ub->n_runs });
                    ub->changes = targets.changes();
                    ub->watched = targets.watched_changes();
                }
                if (!ub->gen) {
                    ub->n_runs = 0;
                }
            }
            uniform_regions_.sync(out, r, cb.address, size);
            out.uniform_ranges.push_back({ r.id, uint32_t(cb.address - r.base), size, padded });
        }
    }
}

void ResourceGatherer::gather_bindings(ShaderResources &out, const Shader::Info &info, const ResourceBindings &b,
                                       uint32_t &unit)
{
    cbuf_windows_.n = 0;
    for (const auto &desc : info.storage_buffers_descriptors) {
        for (uint32_t k = 0; k < desc.count; k++) {
            gather_storage_buffer(out, b, desc.cbuf_index, desc.cbuf_offset + 16 * k, desc.is_written, desc.is_read);
            StorageBufferData &sb = out.storage_buffers.back();
            sb.store_constant = desc.store_constant;
            sb.store_value = desc.store_value;
            alias_storage_buffer(out);
        }
    }
    for (const auto &desc : info.texture_buffer_descriptors) {
        for (uint32_t k = 0; k < desc.count; k++) {
            TextureData &t = out.textures.emplace_back();
            t.unit = unit++;
            t.component = Shader::ComponentOf(desc.components, k);
            gather_texture_buffer(out, b, desc, k, t);
        }
    }
    int coverage = 0;
    for (const auto &desc : info.texture_descriptors) {
        for (uint32_t k = 0; k < desc.count; k++) {
            TextureData &t = out.textures.emplace_back();
            t.unit = unit++;
            gather_texture(b, desc, k, t);
            t.component = Shader::ComponentOf(desc.components, k);
            t.past_sampler = desc.past_sampler;
            /* Its border added by the shader: its coverage texture's number, as the shader's go
             * (kCoverageTextureBase, or CoverageTable). */
            if (desc.custom_border) {
                t.coverage = coverage++;
            }
        }
    }
    /* Images after the textures, image buffers first, as the shader's slots go. */
    const auto image = [&](const auto &desc, Shader::TextureType type, uint32_t k) {
        ImageData &img = out.images.emplace_back();
        img.unit = unit++;
        img.written = desc.is_written;
        img.read = desc.is_read;
        img.atomic = desc.is_atomic;
        img.component = desc.format != Shader::ImageFormat::Typeless
                            ? (desc.format == Shader::ImageFormat::R8_SINT ||
                               desc.format == Shader::ImageFormat::R16_SINT
                           ? ImageData::kInt
                           : ImageData::kUint)
                        : !desc.is_integer ? ImageData::kFloat
                        : desc.is_signed   ? ImageData::kInt
                                           : ImageData::kUint;
        gather_image(b, type, desc.format, desc.cbuf_index, desc.cbuf_offset + (k << desc.size_shift), img);
    };
    for (const auto &desc : info.image_buffer_descriptors) {
        for (uint32_t k = 0; k < desc.count; k++) {
            image(desc, Shader::TextureType::Buffer, k);
        }
    }
    for (const auto &desc : info.image_descriptors) {
        for (uint32_t k = 0; k < desc.count; k++) {
            image(desc, desc.type, k);
        }
    }}

/*
 * The storage buffer gathered last, if of the memory of others before it (the same, or parts of it with one of them
 * written): it and those one buffer, the first of them, over all of their memory, the others its aliases
 * (StorageBufferData::alias), what they do merged into it. Copies of their own would land one over the other, the
 * writes through all but the last lost, and none would see the others'.
 */
void ResourceGatherer::alias_storage_buffer(ShaderResources &out)
{
    std::vector<StorageBufferData> &all = out.storage_buffers;
    const size_t last = all.size() - 1;
    if (!last || !all[last].address) {
        return;
    }
    const auto span = [](const StorageBufferData &s) -> uint64_t {
        return s.from_ticket || s.data.empty() ? s.size : s.data.size();
    };
    uint64_t begin = all[last].address, end = begin + span(all[last]);
    bool written = all[last].written;
    size_t of[32], n = 0; /* (those merged with it) */
    for (bool more = true; more;) {
        more = false;
        for (size_t j = 0; j < last && n < std::size(of); j++) {
            const StorageBufferData &o = all[j];
            const uint64_t to = o.address + span(o);
            if (o.alias >= 0 || !o.address || std::find(of, of + n, j) != of + n ||
                !((o.address == begin && to == end) || ((written || o.written) && o.address < end && begin < to))) {
                continue;
            }
            of[n++] = j;
            begin = std::min(begin, o.address);
            end = std::max(end, to);
            written = written || o.written;
            more = true;
        }
    }
    if (!n) {
        return;
    }
    const size_t first = *std::min_element(of, of + n);
    StorageBufferData &r = all[first];
    const bool grows = begin != r.address || end != r.address + span(r);
    const bool partial = all[last].partial || r.partial ||
                         std::any_of(of, of + n, [&](size_t j) { return all[j].partial; });
    if (grows || (written && !r.written) || (partial && !r.partial)) {
        /* Written now, or longer: all its own (a claim of all of a pending write's buffer, else a copy of memory). */
        const bool claimed = !grows && !partial && r.from_ticket && !r.from_offset &&
                             channel_.core().claim_read(r.from_ticket, r.from_index, 0, end - begin, true);
        if (grows || (!claimed && (r.from_ticket || r.data.empty())) || (partial && !r.pieces.empty())) {
            /*
             * As gather_storage_buffer: what is pending there put over it on the renderer, but for a partial one.
             * (Landing it instead waits.)
             */
            ReadBytes data;
            uint64_t seq;
            std::vector<ReadPiece> pieces;
            if (partial ||
                !channel_.core().targets().over_reads(channel_.memory(), begin, end - begin, data, pieces, seq)) {
                data.resize(end - begin);
                if (!channel_.memory().read(begin, data.data(), data.size())) {
                    channel_.log_unimp("%s: cannot read storage buffer at 0x%llx", name_, (unsigned long long)begin);
                    return;
                }
            }
            r.data = std::move(data);
            r.pieces = std::move(pieces);
            r.key = 0;
        }
        if (!claimed) {
            r.from_ticket = r.from_offset = 0;
        }
        if (!r.data.empty()) {
            r.key = 0; /* (not the renderer's kept copy, which others read) */
        }
    }
    /* Stores of one constant, if all those written are of the same. */
    bool any = r.written, constant = r.store_constant;
    uint32_t value = r.store_value;
    const auto merge = [&](size_t j) {
        StorageBufferData &m = all[j];
        if (m.written) {
            constant = any ? constant && m.store_constant && m.store_value == value : m.store_constant;
            value = m.store_value;
            any = true;
        }
        r.read = r.read || m.read;
        for (size_t k = 0; k < last; k++) {
            if (all[k].alias == int(j)) {
                all[k].alias = int(first);
            }
        }
        m.alias = int(first);
        m.written = m.read = m.partial = false;
        m.data.clear();
        m.data.shrink_to_fit();
        m.pieces.clear();
        m.key = 0;
        m.from_ticket = 0;
    };
    r.address = begin;
    for (size_t i = 0; i < n; i++) {
        if (of[i] != first) {
            merge(of[i]);
        }
    }
    merge(last);
    r.written = written;
    r.partial = partial;
    r.store_constant = constant;
    r.store_value = value;
}

std::vector<BytesBefore> ResourceGatherer::partly_written(const ShaderResources &in)
{
    std::vector<BytesBefore> out;
    for (const StorageBufferData &b : in.storage_buffers) {
        if (b.written && b.partial) {
            out.push_back({ b.address, b.data });
        }
    }
    return out;
}

/*
 * As yuzu's BufferCache::StorageBufferBinding: the constant buffer holds
 * the address, and in NVN's driver buffer (0) the size after it. The
 * shader addresses the buffer from the address aligned down as the
 * recompiler's SSBO_ALIGNMENT.
 */
void ResourceGatherer::gather_storage_buffer(ShaderResources &out, const ResourceBindings &b, uint32_t cbuf_index,
                                             uint32_t cbuf_offset, bool written, bool read)
{
    /* (As Ryujinx; the console's reach all that is mapped. With nothing there, zeros, uploaded each draw: fewer.) */
    constexpr uint32_t kMostUnknown = 1u << 20, kNothingThere = 1u << 16;
    const uint64_t address = read_cbuf_word(b, cbuf_index, cbuf_offset) |
                             uint64_t(read_cbuf_word(b, cbuf_index, cbuf_offset + 4)) << 32;
    uint32_t size = cbuf_index == 0 ? read_cbuf_word(b, cbuf_index, cbuf_offset + 8) : 0;
    /* (Not known: all that is mapped there, up to that.) */
    const bool guessed = !size;
    if (guessed) {
        size = kMostUnknown;
    }
    const uint64_t start = address & ~uint64_t(Shader::SSBO_ALIGNMENT - 1);
    uint64_t len = address - start + size;
    if (guessed) {
        const uint64_t there = address ? channel_.memory().mapped_prefix(start, len) : 0;
        len = there ? there : kNothingThere;
    }
    gather_storage(out, start, len, written, read, guessed && written);
    out.storage_buffers.back().into = uint32_t(address - start);
}

void ResourceGatherer::gather_storage(ShaderResources &out, uint64_t address, uint64_t len, bool written, bool read,
                                      bool partial)
{
    StorageBufferData &sb = out.storage_buffers.emplace_back();
    sb.start = sb.address = address;
    sb.written = written;
    sb.read = read;
    sb.partial = partial;
    /*
     * All of it pending from a dispatch's or draw's storage buffer (the same bytes if written): bound from that
     * buffer, not waited for.
     */
    RenderTargetCache &targets = channel_.core().targets();
    /* (Asked once: read_over and claim_read leave pending writes as they are; over_reads may land some.) */
    const bool pending = address && targets.writes_pending(channel_.memory(), sb.address, len);
    uint64_t from, offset;
    size_t index;
    if (pending && !sb.partial && targets.read_over(channel_.memory(), sb.address, len, from, index, offset) &&
        channel_.core().claim_read(from, index, offset, len, written)) {
        sb.from_ticket = from;
        sb.from_index = index;
        sb.from_offset = offset;
        sb.size = len;
        return;
    }
    /*
     * Else with pending writes there (one over part of it, or several): memory as it is, with their bytes put
     * over it on the renderer, not waited for. (Not of a partial one: what the shaders changed is told from @data.)
     */
    ReadBytes raw;
    uint64_t raw_seq;
    if (pending && !sb.partial &&
        targets.over_reads(channel_.memory(), sb.address, len, raw, sb.pieces, raw_seq)) {
        sb.data = std::move(raw);
        return;
    }
    /*
     * Unwritten since the renderer kept it: bound from its copy, not read again (as vertex streams); written,
     * that copy written in place (a write-back it took, Renderer::ReadAdopt), as Ryujinx's buffer cache.
     */
    uint64_t seq, kept_seq, kept_size;
    if (address && !sb.partial && !(pending && targets.writes_pending(channel_.memory(), sb.address, len))) {
        const uint64_t key = hash_bytes(&len, sizeof(len), channel_.memory().place_key(sb.address, len, 0)) | 1;
        if (channel_.core().kept_buffer(key, kept_seq, kept_size) &&
            channel_.memory().write_seq(sb.address, len, seq) && (!written || (kept_size == len && kept_seq >= seq))) {
            sb.key = key;
            sb.seq = seq;
            sb.size = len;
            if (kept_size == len && kept_seq >= seq) {
                return;
            }
        }
    }
    sb.data.resize(len);
    if (!address || !channel_.memory().read(sb.address, sb.data.data(), sb.data.size())) {
        channel_.log_unimp("%s: cannot read storage buffer at 0x%llx", name_, (unsigned long long)address);
        sb.written = false;
        /* What is mapped, and zeros elsewhere (@data starts unset). */
        if (address) {
            channel_.memory().read_partial(sb.address, sb.data.data(), sb.data.size());
        } else {
            std::fill(sb.data.begin(), sb.data.end(), 0);
        }
    }
}

void ResourceGatherer::gather_image_buffers(ShaderResources &out)
{
    for (ImageData &img : out.images) {
        if (!img.buffer) {
            continue;
        }
        if (img.address % Shader::SSBO_ALIGNMENT == 0 &&
            channel_.memory().readable_runs_kept(img.address, img.size)) {
            img.storage = int(out.storage_buffers.size());
            gather_storage(out, img.address, img.size, img.written, img.read, false);
            alias_storage_buffer(out);
            continue;
        }
        img.data.resize(img.size);
        if (channel_.memory().read_partial(img.address, img.data.data(), img.size) == 0) {
            channel_.log_unimp("%s: cannot read image buffer at 0x%llx", name_, (unsigned long long)img.address);
            img.data.clear();
            img.buffer = false;
        }
    }
}

int ResourceGatherer::gather_written(ShaderResources &out, uint64_t address, uint64_t len)
{
    gather_storage(out, address, len, true, false, false);
    alias_storage_buffer(out);
    return int(out.storage_buffers.size()) - 1;
}

uint32_t ResourceGatherer::read_cbuf_word(const ResourceBindings &b, uint32_t index, uint32_t offset)
{
    uint32_t value = 0;
    if (index >= kNumConstBuffers) {
        return 0;
    }
    const ConstBufferBinding &cb = b.cbufs[index];
    if (offset + 4 > cb.size) {
        return value;
    }
    /* Through the pages read from already this gather (cbuf_windows_). */
    channel_.memory().read_windowed(cbuf_windows_, cb.address + offset, &value, 4);
    return value;
}

bool ResourceGatherer::checked_texture(TextureData &t)
{
    auto it = texture_checks_.find(t.key);
    return it != texture_checks_.end() && checked_texture(it->second, t);
}

bool ResourceGatherer::checked_texture(TextureCheck &c, TextureData &t)
{
    GpuMemory &memory = channel_.memory();
    RenderTargetCache &targets = channel_.core().targets();
    if (c.flushes != memory.flushes() ||
        (c.changes != targets.changes() &&
         (c.runs.empty() ? targets.changed_over(memory, c.address, c.address + c.span, c.changes)
                         : targets.changed_over(c.runs, c.changes)))) {
        return false;
    }
    /* Its runs' version (before the walk: a change meanwhile shows next time); all memory's without runs. */
    const uint64_t gen = c.runs.empty() ? memory.write_generation() : memory.runs_gen(c.runs);
    uint64_t seq = c.seq;
    if (!gen || gen != c.gen) {
        if (!c.runs.empty()) {
            seq = memory.write_seq_runs(c.runs);
        } else if (!memory.write_seq_unobserved(c.address, c.span, seq)) {
            return false;
        }
        if (seq != c.seq) {
            return false;
        }
    }
    if (!channel_.core().has_texture(t.key, seq)) {
        return false;
    }
    c.gen = gen;
    c.changes = targets.changes();
    t.seq = seq;
    return true;
}

/*
 * Of TIC @tic: its words but its address, mixed into @seed, which has where it is (GpuMemory::place_key).
 */
static uint64_t tic_key(const Tic &tic, uint64_t seed)
{
    uint32_t raw[8];
    std::memcpy(raw, tic.raw, sizeof(raw));
    raw[1] = 0;
    raw[2] &= ~0xffffu;
    return hash_bytes(raw, sizeof(raw), seed);
}

/*
 * The renderer's key of @t's texture: its TIC, how the shader samples it (an array, a cube, 3D), and the
 * physical memory of its @span bytes, as Ryujinx's texture cache finds textures by physical address: the same
 * through any address mapping it, another once the address maps other memory. Sampled otherwise, the same memory is
 * another texture (an array sampled as a 2D texture is its first layer alone), as Ryujinx keeps a texture per target:
 * one key for both, whichever was made first stood for the other.
 */
static uint64_t texture_key(const TextureData &t, GpuMemory &memory, uint64_t span)
{
    const uint32_t view = (t.array ? 1u : 0u) | (t.cube ? 2u : 0u) | (t.volume ? 4u : 0u);
    return tic_key(t.tic, hash_bytes(&view, sizeof(view), memory.place_key(t.tic.address(), span, 0))) | 1;
}

/* @n texels of @format (TextureFormat::expand) as its host format's, from @in to @out. */
static void expand_texels(const TextureFormat &format, uint32_t r_type, std::span<const uint8_t> in, uint8_t *out,
                          size_t n)
{
    if (format.expand == kExpandRgb32) {
        /* float 1; integers read 0 for the alpha they lack (measured, int_border_probe rgb32ui_rgba) */
        const uint32_t one = r_type == 7 ? 0x3f800000u : 0u;
        for (size_t i = 0; i < n && (i + 1) * 12 <= in.size(); i++) {
            std::memcpy(out + i * 16, in.data() + i * 12, 12);
            std::memcpy(out + i * 16 + 12, &one, 4);
        }
    } else {
        for (size_t i = 0; i < n && i < in.size(); i++) {
            const uint8_t b = in[i];
            out[i * 4 + 0] = uint8_t((b & 0xf) * 17);
            out[i * 4 + 1] = uint8_t((b >> 4) * 17);
            out[i * 4 + 2] = 0;
            out[i * 4 + 3] = 0;
        }
    }
}

/* The zeta format with the bits of depth texture format @format (as Ryujinx pairs them), 0 if there is none. */
static uint32_t zeta_format(uint32_t format)
{
    switch (format) {
    case 0x2f: return 0x0a; /* ZF32 */
    case 0x3a: return 0x13; /* Z16 */
    /* R32 float and R16 unorm compared against (gather_texture): as ZF32 and Z16 */
    case 0x0f: return 0x0a;
    case 0x1b: return 0x13;
    case 0x0e: case 0x29: return 0x14; /* G24R8, Z24S8 */
    case 0x2a: return 0x15; /* X8Z24 */
    case 0x2b: return 0x16; /* S8Z24 */
    case 0x05: case 0x30: return 0x19; /* R32B24G8, ZF32_X24S8 */
    default: return 0;
    }
}

/*
 * The render target cache's depth target of depth texture @tic's layer at @address: the one there while it has what
 * the texture is to have (find_depth), else as memory has it. 0 if there is none.
 */
uint64_t ResourceGatherer::depth_target_at(const Tic &tic, const TextureFormat &format, uint64_t address)
{
    Surface s;
    s.address = address;
    s.bytes_per_pixel = format.block_bytes;
    s.width = tic.width();
    s.height = tic.height();
    set_msaa(s, tic.msaa_mode());
    s.width <<= s.ms_x;
    s.height <<= s.ms_y;
    if (tic.pitch_linear()) {
        s.pitch_linear = true;
        s.pitch = tic.pitch();
    } else {
        s.block_height_log2 = texture_level_block_height(tic, format, 0);
        s.tile_width_log2 = texture_level_tile_width(tic, format, 0);
    }
    RenderTargetCache &targets = channel_.core().targets();
    const uint32_t zeta = zeta_format(tic.format());
    if (const uint64_t id = targets.find_depth(channel_.memory(), s, zeta)) {
        return id;
    }
    if (!zeta) {
        return 0;
    }
    s.width = targets.noted_width(channel_.memory(), s); /* (or this draw's textures of it would make it in turns) */
    return targets.acquire(channel_.memory(), s, zeta);
}

/*
 * A texture over targets drawn there or writes pending there, of @span bytes from @s's address, its levels
 * (@level_surfaces, each with @layers @layer_stride apart): memory with what they bring put over it on the renderer
 * (TextureData::pieces), not waited for, as a 3D texture's (gather_volume). False if none are there, or what they
 * bring is not in whole words (then from memory, once they are there).
 */
bool ResourceGatherer::gather_over_reads(TextureData &t, const Surface &s, uint64_t span,
                                         const std::vector<Surface> &level_surfaces, uint32_t levels,
                                         uint64_t layer_stride)
{
    std::vector<ReadPiece> pieces;
    uint64_t seq = 0;
    if (!channel_.core().targets().over_reads_pieces(channel_.memory(), s.address, span, pieces, seq)) {
        return false;
    }
    /* Each level's layers, as gather_texture reads them from memory; the pieces in each where they land. */
    struct Slice {
        uint64_t from, bytes;
    };
    std::vector<Slice> slices;
    for (uint32_t level = 0; level < levels; level++) {
        for (uint32_t layer = 0; layer < t.layers; layer++) {
            uint64_t begin, end;
            const Surface &ls = level_surfaces[level];
            ls.row_span(ls.width * ls.bytes_per_pixel, 0, ls.height, begin, end);
            const uint64_t from = ls.address + layer * layer_stride + begin - s.address;
            if (from + (end - begin) > span) {
                return false;
            }
            slices.push_back({ from, end - begin });
        }
    }
    std::vector<ReadPiece> placed;
    uint64_t at = 0;
    for (const Slice &sl : slices) {
        for (const ReadPiece &p : pieces) {
            const uint64_t a = std::max(p.to, sl.from), b = std::min(p.to + p.size, sl.from + sl.bytes);
            if (a < b) {
                placed.push_back({ p.ticket, p.index, p.from + (a - p.to), at + (a - sl.from), b - a,
                                   p.address + (a - p.to) });
                if ((placed.back().from | placed.back().to | placed.back().size) & 3) {
                    return false;
                }
            }
        }
        at += sl.bytes;
    }
    t.seq = seq;
    t.linear = false;
    if (channel_.core().has_texture(t.key, t.seq)) {
        return true;
    }
    /* Memory where no piece goes (the renderer puts those over it; often they are nearly all of it). */
    t.data.resize(at);
    at = 0;
    std::vector<std::pair<uint64_t, uint64_t>> covered;
    for (const Slice &sl : slices) {
        covered.clear();
        for (const ReadPiece &p : placed) {
            if (p.to >= at && p.to < at + sl.bytes) {
                covered.push_back({ p.to - at, p.to - at + p.size });
            }
        }
        if (!channel_.core().targets().read_between(channel_.memory(), s.address + sl.from, t.data.data() + at,
                                                    sl.bytes, covered)) {
            t.data.clear();
            return false;
        }
        at += sl.bytes;
    }
    at = 0;
    for (uint32_t level = 0, i = 0; level < levels; level++) {
        const size_t offset = at;
        size_t layer_bytes = 0;
        for (uint32_t layer = 0; layer < t.layers; layer++, i++) {
            layer_bytes = slices[i].bytes;
            at += layer_bytes;
        }
        if (level == 0) {
            t.layout = level_surfaces[0];
            t.layer_bytes = layer_bytes;
        } else {
            t.mips.push_back({ level_surfaces[level], offset, layer_bytes });
        }
    }
    t.pieces = std::move(placed);
    return true;
}

/* A 3D texture. From memory: small (lookup tables), so detiled here, whole. */
void ResourceGatherer::gather_volume(TextureData &t, TargetMemo &memo, uint32_t view, BindMemo &bind)
{
    if (t.tic.pitch_linear() || is_depth_format(t.format.host)) {
        channel_.log_unimp("%s: 3D texture of format 0x%x%s", name_, t.tic.format(),
                           t.tic.pitch_linear() ? " (pitch linear)" : "");
        return;
    }
    /* Its levels, as a 2D texture's (gather_texture): up to the max level, no more than the size has. */
    uint32_t size_levels = 1;
    for (uint32_t size = std::max({ t.tic.width(), t.tic.height(), t.tic.depth() }); size >>= 1;) {
        size_levels++;
    }
    const uint32_t levels = std::min({ t.tic.levels(), 16u, t.tic.max_level() + 1, size_levels });
    t.base_level = std::min(t.tic.base_level(), levels - 1);
    const uint64_t size = texture_volume_size(t.tic, t.format, levels);
    t.key = texture_key(t, channel_.memory(), size);
    /*
     * Targets drawn there or writes pending there: put over memory and detiled on the renderer, not waited
     * for (as a target over reads, RenderTargetCache::sync_over_reads).
     */
    if (!t.format.astc && !t.format.expand && !t.format.bc && size <= kMaxSurfaceSize &&
        channel_.memory().observed(t.tic.address(), size)) {
        const std::vector<TextureVolumeLevel> layout = texture_volume_levels(t.tic, t.format, levels);
        t.layers = t.tic.depth();
        /*
         * Its slices targets (drawn, or stored to as an image's), as an array's layers: the renderer copies them. (Not
         * of a compressed one, whose blocks a shader may have stored: no target is a view of those.)
         */
        if (t.format.block_width == 1 && t.format.block_height == 1) {
            part_surfaces_.clear();
            for (const TextureVolumeLevel &l : std::span(layout).subspan(t.base_level)) {
                for (uint32_t z = 0; z < l.depth; z++) {
                    Surface s = l.surface;
                    s.address = t.tic.address() + l.raw_offset;
                    s.z = z;
                    part_surfaces_.push_back(s.slice());
                }
            }
            if (target_parts(t, t.format, part_surfaces_)) {
                target_memo_keep(memo, view, t, bind);
                return;
            }
        }
        ReadBytes raw;
        std::vector<ReadPiece> pieces;
        if (channel_.core().targets().over_reads(channel_.memory(), t.tic.address(), size, raw, pieces, t.seq)) {
            t.linear = true;
            if (channel_.core().has_texture(t.key, t.seq)) {
                return;
            }
            for (uint32_t level = 1; level < levels; level++) {
                t.mips.push_back({ Surface{}, layout[level].linear_offset, 0 });
            }
            if (channel_.core().upload_volume_over_reads(t, raw, pieces, layout)) {
                return;
            }
            t.mips.clear();
        }
    }
    if (size > kMaxSurfaceSize || !channel_.memory().write_seq(t.tic.address(), size, t.seq)) {
        channel_.log_unimp("%s: cannot read texture at 0x%llx", name_, (unsigned long long)t.tic.address());
        t.key = 0;
        return;
    }
    t.layers = t.tic.depth();
    t.linear = true;
    if (channel_.core().has_texture(t.key, t.seq)) {
        return;
    }
    ReadBytes raw(size);
    if (!channel_.memory().read(t.tic.address(), raw.data(), size)) {
        channel_.log_unimp("%s: cannot read texture at 0x%llx", name_, (unsigned long long)t.tic.address());
        t.key = 0;
        return;
    }
    std::vector<uint8_t> texels;
    std::vector<size_t> offsets;
    texture_volume_detile(t.tic, t.format, levels, raw.data(), texels, offsets);
    if (!t.format.astc && !t.format.expand && (!t.format.bc || bc_fixed(t.format.bc))) {
        if (t.format.bc) {
            bc_fix_blocks(t.format.bc, texels.data(), texels.size() / 16);
        }
        t.data.assign(texels.begin(), texels.end());
        for (uint32_t level = 1; level < levels; level++) {
            t.mips.push_back({ Surface{}, offsets[level], 0 });
        }
        return;
    }
    /*
     * Decoded (ASTC: each slice's blocks, linear ones to RGBA16, sRGB ones to RGBA8; BC1-BC3 to RGBA8) or expanded,
     * level by level; then texels of the host format, as blocks of one texel for the upload.
     */
    const bool astc_srgb = t.format.astc && is_astc_srgb(t.format.host);
    const uint32_t bpp = t.format.astc ? (astc_srgb ? 4 : 8)
                         : t.format.bc  ? bc_texel_bytes(t.format.bc)
                         : t.format.expand == kExpandRgb32 ? 16 : 4;
    std::vector<uint8_t> level_data;
    for (uint32_t level = 0; level < levels; level++) {
        const uint32_t w = std::max(t.tic.width() >> level, 1u), h = std::max(t.tic.height() >> level, 1u);
        const uint32_t d = std::max(t.tic.depth() >> level, 1u);
        const size_t end = level + 1 < levels ? offsets[level + 1] : texels.size();
        level_data.assign(texels.begin() + offsets[level], texels.begin() + end);
        const size_t at = t.data.size();
        t.data.resize(at + size_t(w) * h * d * bpp);
        if (t.format.astc) {
            Tegra::Texture::ASTC::Decompress(level_data, w, h, d, t.format.block_width, t.format.block_height,
                                             astc_srgb, std::span(t.data).subspan(at));
        } else if (t.format.bc) {
            const size_t need = size_t((w + 3) / 4) * ((h + 3) / 4) * d * t.format.block_bytes;
            if (level_data.size() < need) {
                level_data.resize(need);
            }
            bc_decode_image(t.format.bc, level_data.data(), w, h, d, t.data.data() + at);
        } else {
            expand_texels(t.format, t.tic.r_type(), level_data, t.data.data() + at, size_t(w) * h * d);
        }
        if (level) {
            t.mips.push_back({ Surface{}, at, 0 });
        }
    }
    if (t.format.astc) {
        t.format.host = astc_srgb ? HostFormat::RGBA8_SRGB : HostFormat::RGBA16;
    }
    t.format.block_width = t.format.block_height = 1;
    t.format.block_bytes = bpp;
    t.format.compressed = false;
}

/* A hash of [va, va + len) as memory has it (never 0); 0 if it cannot be read. */
uint64_t ResourceGatherer::hash_memory(uint64_t va, uint64_t len)
{
    /* Four lanes, so that the multiplies overlap. */
    uint64_t lanes[4] = { 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull, 0x27d4eb2f165667c5ull };
    const auto mix = [&](const uint8_t *p, size_t n) {
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            for (int l = 0; l < 4; l++) {
                uint64_t w;
                std::memcpy(&w, p + i + 8 * l, 8);
                lanes[l] = (lanes[l] ^ w) * 0xff51afd7ed558ccdull;
                lanes[l] ^= lanes[l] >> 32;
            }
        }
        lanes[0] = hash_bytes(p + i, n - i, lanes[0]);
    };
    if (const void *p = channel_.memory().host_ptr(va, len, false)) {
        mix(static_cast<const uint8_t *>(p), len);
    } else {
        /* Not contiguous on the host: a piece at a time (pieces of 32 bytes, so the lanes see the same). */
        std::vector<uint8_t> &piece = hash_scratch_;
        piece.resize(std::min<uint64_t>(len, 1 << 16));
        for (uint64_t at = 0; at < len; at += piece.size()) {
            const size_t n = size_t(std::min<uint64_t>(len - at, piece.size()));
            if (!channel_.memory().read(va + at, piece.data(), n)) {
                return 0;
            }
            mix(piece.data(), n);
        }
    }
    return hash_bytes(lanes, sizeof(lanes), len) | 1;
}

/*
 * hash_memory's of a large span, by chunks of kHashChunk kept from earlier: only those written since
 * (write_seq) hashed again. (A race writes one chunk of a 32 MiB texture every frame, with the same bytes.)
 */
uint64_t ResourceGatherer::hash_chunks(uint64_t va, uint64_t len)
{
    const uint64_t key = hash_bytes(&len, sizeof(len), channel_.memory().place_key(va, len, 0));
    if (chunk_hashes_.size() >= kMaxChunkHashes && !chunk_hashes_.count(key)) {
        chunk_hashes_.clear();
    }
    ChunkHashes &c = chunk_hashes_[key];
    const size_t n = size_t((len + kHashChunk - 1) / kHashChunk);
    c.seqs.resize(n);
    c.hashes.resize(n);
    if (!rehash_chunks(c, va, len, 0, n)) {
        chunk_hashes_.erase(key);
        return 0;
    }
    return hash_bytes(c.hashes.data(), n * sizeof(uint64_t), len) | 1;
}

/*
 * hash_chunks' chunks [i, j): those written since hashed hashed again. A span none of whose chunks was
 * (its write_seq not past the oldest of theirs) at once, else its halves: a few write_seqs, not one a chunk.
 */
bool ResourceGatherer::rehash_chunks(ChunkHashes &c, uint64_t va, uint64_t len, size_t i, size_t j)
{
    const uint64_t at = i * kHashChunk, size = std::min<uint64_t>(j * kHashChunk, len) - at;
    uint64_t seq;
    if (!channel_.memory().write_seq(va + at, size, seq)) {
        return false;
    }
    bool hashed = true;
    uint64_t oldest = UINT64_MAX;
    for (size_t k = i; k < j; k++) {
        hashed = hashed && c.hashes[k];
        oldest = std::min(oldest, c.seqs[k]);
    }
    if (hashed && seq <= oldest) {
        return true;
    }
    if (j - i == 1) {
        c.seqs[i] = seq;
        c.hashes[i] = hash_memory(va + at, size);
        return c.hashes[i] != 0;
    }
    const size_t mid = i + (j - i) / 2;
    return rehash_chunks(c, va, len, i, mid) && rehash_chunks(c, va, len, mid, j);
}

bool ResourceGatherer::target_memo_hit(TargetMemo &m, uint32_t view, TextureData &t)
{
    RenderTargetCache &targets = channel_.core().targets();
    if (m.view != view || m.flushes != channel_.memory().flushes() || m.changes != targets.changes() ||
        std::memcmp(m.tic, t.tic.raw, sizeof(m.tic)) != 0 || std::memcmp(m.tsc, t.tsc, sizeof(m.tsc)) != 0) {
        return false;
    }
    /*
     * (Each used now, as the lookups would.) A target and parts as find_texture and find_part would find them
     * again (parts kept only while one of them is newer than memory, as gather_texture keeps them): a part written
     * back while memory still has it stays one.
     */
    bool dirty = false, any_dirty = false;
    bool all = (!m.t.target || targets.touch_found(m.t.target, m.written_back, dirty)) &&
               (!m.t.depth_target || targets.touch_dirty(m.t.depth_target));
    for (size_t i = 0; all && i < m.t.parts.size(); i++) {
        all = targets.touch_found(m.t.parts[i], true, dirty);
        any_dirty |= dirty;
    }
    all = all && (m.t.parts.empty() || any_dirty);
    for (size_t i = 0; all && i < m.t.depth_layers.size(); i++) {
        all = targets.touch_dirty(m.t.depth_layers[i]);
    }
    if (!all) {
        m.view = ~0u;
        return false;
    }
    const uint32_t unit = t.unit;
    t = m.t;
    t.unit = unit;
    return true;
}

void ResourceGatherer::target_memo_keep(TargetMemo &m, uint32_t view, const TextureData &t, BindMemo &bind)
{
    /* What it came from, for its slot (slot_kind_), if the entries' memo is this view's. */
    if (bind.view == view) {
        slot_kind_ = TextureSlot::kTarget;
        slot_bind_ = &bind;
        slot_target_ = &m;
    }
    std::memcpy(m.tic, t.tic.raw, sizeof(m.tic));
    std::memcpy(m.tsc, t.tsc, sizeof(m.tsc));
    m.view = view;
    m.flushes = channel_.memory().flushes();
    m.changes = channel_.core().targets().changes();
    m.written_back = t.target && channel_.core().targets().opens(t.target, t.format);
    m.t = t;
}

/* The handle of a texture (or texture buffer) descriptor's @k-th, as yuzu's GraphicsPipeline::ConfigureImpl reads it. */
template <typename Desc>
uint32_t ResourceGatherer::texture_handle(const ResourceBindings &b, const Desc &desc, uint32_t k)
{
    const uint32_t index_offset = k << desc.size_shift;
    uint32_t raw = read_cbuf_word(b, desc.cbuf_index, desc.cbuf_offset + index_offset);
    raw = Shader::TakePart(raw, desc.part);
    if (desc.has_secondary) {
        raw |= Shader::TakePart(
            read_cbuf_word(b, desc.secondary_cbuf_index, desc.secondary_cbuf_offset + index_offset),
            desc.secondary_part);
    }
    return raw;
}

/*
 * A buffer texture: as Ryujinx's, the TIC's address and its width in texels (32 bits: the low half in word 4,
 * the high in word 3), of its format; its bytes as a vertex stream's (shaders write what they read through these, as
 * vertices): the buffer cache's, or a pending write's, or memory with those over it.
 */
void ResourceGatherer::gather_texture_buffer(ShaderResources &out, const ResourceBindings &b,
                                             const Shader::TextureBufferDescriptor &desc, uint32_t k, TextureData &t)
{
    constexpr uint64_t kMaxBytes = 64ull << 20;
    t.buffer = true;
    const uint32_t raw = texture_handle(b, desc, k);
    const uint32_t tic_index = b.via_header_index ? raw : raw & 0xfffff;
    if (tic_index > b.tic_limit || !channel_.memory().read(b.tic_address + tic_index * 32ull, t.tic.raw, 32)) {
        channel_.log_unimp("%s: cannot read texture buffer descriptor 0x%x", name_, raw);
        return;
    }
    const auto format = texture_format(t.tic);
    if (!format || format->block_width != 1 || format->block_height != 1) {
        channel_.log_unimp("%s: texture buffer format 0x%x", name_, t.tic.format());
        return;
    }
    t.format = *format;
    t.texels = ((t.tic.raw[4] & 0xffff) | (t.tic.raw[3] << 16)) + 1;
    const uint64_t bytes = std::min<uint64_t>(uint64_t(t.texels) * format->block_bytes, kMaxBytes);
    t.texels = uint32_t(bytes / format->block_bytes);
    if (!t.texels) {
        return;
    }
    GpuMemory &memory = channel_.memory();
    const uint64_t address = t.tic.address();
    t.key = tic_key(t.tic, memory.place_key(address, bytes, 0)) | 1;
    if (address % TextureData::kTexelAlign == 0 && !format->expand) {
        RenderTargetCache &targets = channel_.core().targets();
        BufferRegions::Bound &bound = texel_bound_[(b.stage * 16 + t.unit) % texel_bound_.size()];
        uint64_t seq;
        if (regions_.bound(bound, address, bytes, t.region, t.region_offset, seq)) {
            return;
        }
        /* All of it pending from a dispatch's or draw's storage buffer: bound from that, not waited for. */
        const bool pending = targets.writes_pending(memory, address, bytes);
        uint64_t from, offset;
        size_t index;
        if (pending && targets.read_over(memory, address, bytes, from, index, offset) &&
            offset % TextureData::kTexelAlign == 0 && channel_.core().claim_read(from, index, offset, bytes, false)) {
            t.from_ticket = from;
            t.from_index = index;
            t.from_offset = offset;
            return;
        }
        /* Partly: memory with what is pending put over it on the renderer, without waiting. */
        uint64_t over_seq;
        if (pending && targets.over_reads(memory, address, bytes, t.data, t.pieces, over_seq)) {
            return;
        }
        t.data.clear();
        t.pieces.clear();
        if (memory.mapped_prefix(address, bytes)) {
            regions_.bind(out, bound, address, bytes, t.region, t.region_offset, seq);
            return;
        }
    }
    t.data.resize(bytes);
    if (!memory.read_partial(address, t.data.data(), t.data.size())) {
        channel_.log_unimp("%s: cannot read texture buffer at 0x%llx", name_, (unsigned long long)address);
        t.data.clear();
        t.key = 0;
    } else if (format->expand) {
        /* (A texel of its host format each, as Metal reads them.) */
        ReadBytes texels(size_t(t.texels) * (format->expand == kExpandRgb32 ? 16 : 4));
        expand_texels(*format, t.tic.r_type(), t.data, texels.data(), t.texels);
        t.format.block_bytes = uint32_t(texels.size() / t.texels);
        t.data = std::move(texels);
    }
}

void ResourceGatherer::gather_texture(const ResourceBindings &b, const Shader::TextureDescriptor &desc, uint32_t k,
                                      TextureData &t)
{
    const uint32_t raw = texture_handle(b, desc, k);
    const uint32_t tic_index = b.via_header_index ? raw : raw & 0xfffff;
    const uint32_t tsc_index = b.via_header_index ? raw : raw >> 20;
    TextureSlot &s = texture_slots_[(b.stage * 64 + t.unit) % kTextureSlots];
    const uint32_t view = sampled_view(desc);
    if (s.kind != TextureSlot::kNone && tic_index <= b.tic_limit && tsc_index <= b.tsc_limit &&
        texture_slot_hit(s, b.tic_address + tic_index * 32ull, b.tsc_address + tsc_index * 32ull, view,
                         desc.is_depth, t)) {
        return;
    }
    slot_kind_ = TextureSlot::kNone;
    gather_texture(b, view, tic_index, tsc_index, t);
    s.kind = TextureSlot::kNone;
    if (slot_kind_ != TextureSlot::kNone && slot_bind_->view == view) {
        texture_slot_keep(s, t);
    }
}

bool ResourceGatherer::texture_slot_hit(TextureSlot &s, uint64_t tic_va, uint64_t tsc_va, uint32_t view,
                                        bool is_depth, TextureData &t)
{
    GpuMemory &memory = channel_.memory();
    if (s.tic_va != tic_va || s.tsc_va != tsc_va || s.view != view || s.flushes != memory.flushes() ||
        GpuMemory::slots_gen(s.gens, s.n_gens) != s.gen) {
        return false;
    }
    const auto type = Shader::TextureType(view & 0xffff);
    t.array = type == Shader::TextureType::ColorArray2D || type == Shader::TextureType::ColorArrayCube ||
              type == Shader::TextureType::ColorArray1D;
    t.cube = type == Shader::TextureType::ColorCube || type == Shader::TextureType::ColorArrayCube;
    t.volume = type == Shader::TextureType::Color3D;
    std::memcpy(t.tic.raw, s.tic, sizeof(s.tic));
    std::memcpy(t.tsc, s.tsc, sizeof(s.tsc));
    t.compare = is_depth;
    if (s.kind == TextureSlot::kTarget) {
        return target_memo_hit(*s.target, view, t);
    }
    if (s.changes != channel_.core().targets().changes() || s.cleared != texture_checks_cleared_ ||
        !channel_.core().has_texture(s.key, s.seq)) {
        return false;
    }
    t.format = s.format;
    t.layers = s.layers;
    t.base_level = s.base_level;
    t.stencil = s.stencil;
    t.key = s.key;
    t.seq = s.seq;
    return true;
}

/*
 * @s for what gather_texture just gave from its memos (slot_kind_): their versions as of their checks (taken
 * before the reads), which the slot's own list must show now, else a write since could go unseen.
 */
void ResourceGatherer::texture_slot_keep(TextureSlot &s, const TextureData &t)
{
    GpuMemory &memory = channel_.memory();
    const BindMemo &bind = *slot_bind_;
    size_t n = memory.gen_slots(bind.runs, bind.n_runs, s.gens, TextureSlot::kMaxGens);
    uint64_t want = bind.gen;
    if (n && slot_kind_ == TextureSlot::kMemory) {
        const TextureCheck &c = *bind.check;
        const size_t more = c.runs.empty() ? 0
                                           : memory.gen_slots(c.runs.data(), c.runs.size(), s.gens + n,
                                                              TextureSlot::kMaxGens - n);
        n = more ? n + more : 0;
        want = std::max(want, c.gen);
    }
    if (!n || !want || GpuMemory::slots_gen(s.gens, n) != want) {
        return;
    }
    s.n_gens = uint32_t(n);
    s.gen = want;
    s.tic_va = bind.tic_va;
    s.tsc_va = bind.tsc_va;
    s.view = bind.view;
    s.flushes = memory.flushes();
    std::memcpy(s.tic, bind.tic, sizeof(s.tic));
    std::memcpy(s.tsc, bind.tsc, sizeof(s.tsc));
    if (slot_kind_ == TextureSlot::kTarget) {
        s.target = slot_target_;
    } else {
        s.changes = channel_.core().targets().changes();
        s.cleared = texture_checks_cleared_;
        s.key = t.key;
        s.seq = t.seq;
        s.format = t.format;
        s.layers = t.layers;
        s.base_level = t.base_level;
        s.stencil = t.stencil;
    }
    s.kind = slot_kind_;
}

void ResourceGatherer::bind_done(BindMemo &bind, uint32_t memo_view, const TextureData &t)
{
    auto it = texture_checks_.find(t.key);
    if (bind.view != memo_view || is_depth_format(t.format.host) || it == texture_checks_.end()) {
        return;
    }
    bind.done = true;
    slot_kind_ = TextureSlot::kMemory;
    slot_bind_ = &bind;
    bind.stencil = t.stencil;
    bind.base_level = t.base_level;
    bind.layers = t.layers;
    bind.key = t.key;
    bind.format = t.format;
    bind.check = &it->second;
    bind.cleared = texture_checks_cleared_;
}

/*
 * The only level of @t's @levels that sampling it as @view reads, or -1: its sampler has no filter between levels (level
 * 0 is read then), or clamps to one whole level (4.8 fixed point). Read as a texture of its own that level is sampled the
 * same: but level 0, only where nothing else goes by the texture's size or by how far the level is from level 0.
 */
static int only_level(const TextureData &t, uint32_t view, uint32_t levels)
{
    if (levels == 1) {
        return 0;
    }
    if (t.base_level || (view & ResourceGatherer::kPastSampler)) {
        return -1;
    }
    const uint32_t lowest = t.tsc[2] & 0xfff, highest = (t.tsc[2] >> 12) & 0xfff;
    if (((t.tsc[1] >> 6) & 3) == 1 || !(lowest | highest)) {
        return 0;
    }
    const bool one_filter = (t.tsc[1] & 3) == ((t.tsc[1] >> 4) & 3); /* (magnified and minified alike) */
    const bool anisotropic = (t.tsc[0] >> 20) & 7, in_texels = !(t.tic.raw[5] >> 31);
    const bool integer = t.tic.r_type() == 3 || t.tic.r_type() == 4; /* (the shader filters some by the levels' sizes) */
    if (lowest != highest || (lowest & 0xff) || (lowest >> 8) >= levels || !one_filter || anisotropic || in_texels ||
        integer || (view & ResourceGatherer::kBySize) || t.tic.texel_border() || clamps_to_border(t.tsc)) {
        return -1;
    }
    return int(lowest >> 8);
}

void ResourceGatherer::gather_texture(const ResourceBindings &b, uint32_t view_as, uint32_t tic_index,
                                      uint32_t tsc_index, TextureData &t)
{
    const auto type = Shader::TextureType(view_as & 0xffff);
    const bool is_depth = view_as & (1u << 16);
    /* 1D textures are bound as 2D ones of height 1, as the shaders take them (and arrays of them). */
    const bool array = type == Shader::TextureType::ColorArray2D ||
                       type == Shader::TextureType::ColorArrayCube ||
                       type == Shader::TextureType::ColorArray1D;
    const bool cube = type == Shader::TextureType::ColorCube ||
                      type == Shader::TextureType::ColorArrayCube;
    t.array = array;
    t.cube = cube;
    t.volume = type == Shader::TextureType::Color3D;
    t.compare = is_depth; /* (the stand-in's kind too, where nothing can be bound) */
    const uint32_t memo_view = view_as;
    if (tic_index > b.tic_limit || tsc_index > b.tsc_limit) {
        channel_.log_unimp("%s: cannot read texture descriptor 0x%x, sampler 0x%x", name_, tic_index, tsc_index);
        return;
    }
    BindMemo *bound_memo = texture_words(b, tic_index, tsc_index, memo_view, is_depth, t);
    if (!bound_memo) {
        return;
    }
    BindMemo &bind = *bound_memo;
    GpuMemory &memory = channel_.memory();
    TargetMemo &target_memo =
        target_memo_[bind.view == memo_view
                         ? bind.target_slot
                         : (hash_bytes(t.tsc, sizeof(t.tsc),
                                       hash_bytes(t.tic.raw, sizeof(t.tic.raw), memo_view)) >> 8) %
                     kTargetMemos];
    if (target_memo_hit(target_memo, memo_view, t)) {
        if (bind.view == memo_view) {
            slot_kind_ = TextureSlot::kTarget;
            slot_bind_ = &bind;
            slot_target_ = &target_memo;
        }
        return;
    }
    /* A cube's faces are square (Metal's and Vulkan's cube views require it): one bound that is not, a texture
       of another kind, cannot be sampled as a cube. */
    if (cube && t.tic.width() != t.tic.height()) {
        channel_.log_unimp("%s: cube sampler with a %ux%u texture (TIC type %u)", name_, t.tic.width(),
                           t.tic.height(), t.tic.type());
        return;
    }
    if (type != Shader::TextureType::Color2D && type != Shader::TextureType::Color2DRect &&
        type != Shader::TextureType::Color1D && !array && !cube && !t.volume) {
        channel_.log_unimp("%s: texture type %u%s", name_, uint32_t(type), is_depth ? " (depth)" : "");
        return;
    }
    auto format = texture_format(t.tic);
    if (!format) {
        channel_.log_unimp("%s: texture format 0x%x, type %u (header %08x %08x %08x %08x, descriptor %#x)", name_,
                           t.tic.format(), t.tic.r_type(), t.tic.raw[0], t.tic.raw[1], t.tic.raw[2], t.tic.raw[3],
                           tic_index);
        return;
    }
    /*
     * Compared against through a color format with a depth format's bits (R16 unorm, R32 float): as that
     * depth format, sampled from the depth target there, as Ryujinx's TextureCompatibility takes R16Unorm for
     * D16Unorm and R32Float for D32Float (a depth target sampled through a color header).
     */
    const bool as_depth =
        t.compare && !format->bc && (format->host == HostFormat::R16 || format->host == HostFormat::R32F);
    if (as_depth) {
        format->host = format->host == HostFormat::R16 ? HostFormat::D16 : HostFormat::D32F;
    }
    if (t.compare && !is_depth_format(format->host)) {
        channel_.log_unimp("%s: depth comparison with texture format 0x%x", name_, t.tic.format());
        return;
    }
    t.format = *format;
    t.layers = (array ? t.tic.depth() : 1) * (cube || (array && t.tic.cubes()) ? 6 : 1);
    if (const uint32_t most = t.volume ? kMaxVolumeSize : kMaxTextureSize, depth = t.volume ? t.tic.depth() : t.layers;
        std::max(t.tic.width(), t.tic.height()) > most || depth > kMaxTextureLayers) {
        channel_.log_unimp("%s: texture of %ux%u, %u layers", name_, t.tic.width(), t.tic.height(), depth);
        return;
    }
    if (t.volume) {
        gather_volume(t, target_memo, memo_view, bind);
        return;
    }
    t.stencil = samples_stencil(t.tic, format->host);
    if (t.stencil && t.compare) {
        channel_.log_unimp("%s: depth comparison with the stencil of format 0x%x", name_, t.tic.format());
        return;
    }
    /*
     * Depth is sampled from depth targets, on the renderer. The render target cache's, which hold their
     * memory (drawn, or as memory has it: made from it if none is there yet); or a target the renderer has by
     * address, which the cache could not have.
     */
    if (is_depth_format(format->host) &&
        depth_target_texture(t, *format, array, cube, target_memo, memo_view, bind)) {
        return;
    }
    /* Depth with stencil of no zeta format (zeta_format): not uploaded. Nor a color header's
       taken as depth that no depth target answers: the texture of its key is the color one. */
    if (as_depth) {
        channel_.log_unimp("%s: depth comparison with texture format 0x%x and no depth target", name_, t.tic.format());
        return;
    }
    if (is_depth_stencil_format(format->host)) {
        channel_.log_unimp("%s: texture format 0x%x not drawn by the GPU", name_, t.tic.format());
        return;
    }

    /*
     * Its key and base level as last worked out for these header words and view, while the translations
     * stay (the key has where it is: place_key): the renderer's copy, if it stands, without the levels' layout.
     */
    const uint32_t view = (t.array ? 1u : 0u) | (t.cube ? 2u : 0u);
    KeyMemo &memo = key_memo_[bind.view == memo_view ? bind.key_slot
                                                     : (hash_bytes(t.tic.raw, sizeof(t.tic.raw), view) >> 8) %
                              kKeyMemos];
    const bool memo_hit = memo.flushes == channel_.memory().flushes() && memo.view == view &&
                          std::memcmp(memo.tic, t.tic.raw, sizeof(memo.tic)) == 0;
    if (memo_hit) {
        if (t.tic.pitch_linear()) {
            t.layers = 1; /* (as below) */
        }
        t.key = memo.key;
        t.base_level = memo.base_level;
        if (checked_texture(t)) {
            bind_done(bind, memo_view, t);
            return;
        }
        t.base_level = 0;
    }

    uint64_t layer_stride = 0;
    const std::vector<Surface> level_surfaces = texture_levels(t, *format, layer_stride);
    const Surface &s = level_surfaces[0];
    const uint32_t levels = uint32_t(level_surfaces.size());
    uint64_t span_begin, span_end;
    const Surface &last = level_surfaces.back();
    last.row_span(last.width * last.bytes_per_pixel, 0, last.height, span_begin, span_end);
    const uint64_t span = (t.layers - 1) * layer_stride + (last.address - s.address) + span_end;
    t.key = texture_key(t, channel_.memory(), std::min<uint64_t>(span, kMaxSurfaceSize)); /* (more: not read) */
    std::memcpy(memo.tic, t.tic.raw, sizeof(memo.tic));
    memo.view = view;
    memo.flushes = channel_.memory().flushes();
    memo.key = t.key;
    memo.base_level = t.base_level;
    if (!memo_hit && checked_texture(t)) {
        bind_done(bind, memo_view, t);
        return;
    }
    /*
     * A render target drawn and not yet written to memory: sampled where it is, if it is all of the texture that can
     * be read (a target has one level, and a texture's other levels, often targets of their own, are not in it).
     */
    const int only = array || cube ? -1 : only_level(t, memo_view, levels);
    if (only >= 0 && format->block_width == 1 && format->block_height == 1 &&
        (t.target = channel_.core().targets().find_texture(channel_.memory(), level_surfaces[only], *format))) {
        target_memo_keep(target_memo, memo_view, t, bind);
        return;
    }

    /* Render targets not yet written to memory, each a level of a layer (faces of a cube, the layers of an
     * array, a smaller texture in a target): the renderer copies them. */
    if (format->block_width == 1 && format->block_height == 1) {
        part_surfaces_.clear();
        for (uint32_t level = t.base_level; level < levels; level++) {
            for (uint32_t layer = 0; layer < t.layers; layer++) {
                Surface &part = part_surfaces_.emplace_back(level_surfaces[level]);
                part.address += layer * layer_stride;
                part.layer_step.bytes = t.layers > 1 ? layer_stride : 0; /* (as when drawn: TargetCache::run_layer) */
            }
        }
        if (target_parts(t, *format, part_surfaces_)) {
            target_memo_keep(target_memo, memo_view, t, bind);
            return;
        }
    }

    /* Asked once: most are not, and then memory is as it is. */
    const bool observed = span <= kMaxSurfaceSize && memory.observed(s.address, span);
    if (observed && !t.format.astc && !t.format.expand &&
        gather_over_reads(t, s, span, level_surfaces, levels, layer_stride)) {
        return;
    }
    const uint64_t gen = memory.write_generation(); /* (before the walk) */
    if (span > kMaxSurfaceSize ||
        !(observed ? memory.write_seq(s.address, span, t.seq) : memory.write_seq_unobserved(s.address, span, t.seq))) {
        channel_.log_unimp("%s: cannot read texture at 0x%llx", name_, (unsigned long long)s.address);
        t.key = 0;
        return;
    }
    if (texture_checks_.size() >= kMaxTextureChecks) {
        texture_checks_.clear();
        texture_checks_cleared_++;
    }
    TextureCheck &check = texture_checks_[t.key];
    check = { channel_.core().targets().changes(), channel_.memory().flushes(), s.address, span, t.seq, gen,
              std::move(check.runs) };
    channel_.memory().physical_runs(s.address, span, check.runs, kMaxCheckRuns);
    if (channel_.core().has_texture(t.key, t.seq)) {
        return;
    }
    /*
     * Memory may have changed since the renderer's copy (as far as write_seq knows, it did with each
     * submission: the CPU's writes are not tracked), but often these bytes did not: then the copy stands.
     */
    t.hash = span >= kChunkedHash ? hash_chunks(s.address, span) : hash_memory(s.address, span);
    if (t.hash && channel_.core().revalidate_texture(t.key, t.seq, t.hash)) {
        return;
    }
    read_texture_levels(t, *format, level_surfaces, layer_stride);
}

ResourceGatherer::BindMemo *ResourceGatherer::texture_words(const ResourceBindings &b, uint32_t tic_index,
                                                            uint32_t tsc_index, uint32_t memo_view, bool is_depth,
                                                            TextureData &t)
{
    /* The words as last read from these entries, while their memory stays (BindMemo); else read now. */
    GpuMemory &memory = channel_.memory();
    const uint64_t tic_va = b.tic_address + tic_index * 32ull, tsc_va = b.tsc_address + tsc_index * 32ull;
    BindMemo &bind = bind_memo_[(((tic_va * 0x9E3779B97F4A7C15ull) ^ (tsc_va * 0xC2B2AE3D27D4EB4Full) ^ memo_view) >> 40) %
                                kBindMemos];
    bool bound = bind.tic_va == tic_va && bind.tsc_va == tsc_va && bind.view == memo_view &&
                 bind.flushes == memory.flushes();
    if (bound) {
        RenderTargetCache &targets = channel_.core().targets();
        const uint64_t gen = memory.runs_gen(bind.runs, bind.n_runs), changes = targets.changes();
        bound = gen && gen == bind.gen &&
                (bind.changes == changes || !targets.changed_over({ bind.runs, bind.runs + bind.n_runs },
                                                                  bind.changes));
        /*
         * Else the words read again, if their place stands: most such changes are elsewhere (another entry of
         * the pool, its block's neighbours, or each submit's for all memory), the words as they were. Their runs'
         * version and the targets' changes as of before the reads (a write meanwhile shows next time).
         */
        if (!bound && gen) {
            uint32_t tic[8], tsc[8];
            if (memory.read(tic_va, tic, sizeof(tic)) && memory.read(tsc_va, tsc, sizeof(tsc))) {
                if (!(tsc[0] & 1u << 13)) {
                    tic[4] &= ~(1u << 22); /* (as below) */
                }
                if (!std::memcmp(tic, bind.tic, sizeof(tic)) && !std::memcmp(tsc, bind.tsc, sizeof(tsc))) {
                    bind.gen = gen;
                    bound = true;
                }
            }
        }
        if (bound) {
            bind.changes = changes;
        }
    }
    if (bound) {
        std::memcpy(t.tic.raw, bind.tic, sizeof(bind.tic));
        std::memcpy(t.tsc, bind.tsc, sizeof(bind.tsc));
        /* As resolved last (BindMemo::done), if its check stands. */
        if (bind.done && bind.cleared == texture_checks_cleared_) {
            t.compare = is_depth;
            t.format = bind.format;
            t.layers = bind.layers;
            t.base_level = bind.base_level;
            t.stencil = bind.stencil;
            t.key = bind.key;
            if (checked_texture(*bind.check, t)) {
                slot_kind_ = TextureSlot::kMemory;
                slot_bind_ = &bind;
                return nullptr;
            }
            bind.done = false;
        }
    } else {
        /* (Their runs' version before the reads: a write meanwhile shows next time.) */
        bind.view = ~0u;
        bind.done = false;
        std::vector<std::pair<uint64_t, uint64_t>> &runs = bind_runs_, &more = bind_more_;
        runs.clear();
        bind.gen = 0;
        if (memory.physical_runs(tic_va, 32, runs, 2) && memory.physical_runs(tsc_va, 32, more, 2)) {
            runs.insert(runs.end(), more.begin(), more.end());
            bind.gen = memory.runs_gen(runs);
        }
        if (!memory.read(tic_va, t.tic.raw, 32) || !memory.read(tsc_va, t.tsc, 32)) {
            channel_.log_unimp("%s: cannot read texture descriptor 0x%x, sampler 0x%x", name_, tic_index, tsc_index);
            return nullptr;
        }
        /*
         * sRGB texels converted only if the sampler converts too (its bit 13, as Ryujinx's
         * TexturePool.GetForBinding): the console's texture unit, with the header's sRGB bit and not the sampler's,
         * returns them as they are.
         */
        if (!(t.tsc[0] & 1u << 13)) {
            t.tic.raw[4] &= ~(1u << 22);
        }
        if (bind.gen && !runs.empty() && runs.size() <= 4) {
            std::copy(runs.begin(), runs.end(), bind.runs);
            bind.n_runs = uint32_t(runs.size());
            bind.tic_va = tic_va;
            bind.tsc_va = tsc_va;
            bind.view = memo_view;
            bind.flushes = memory.flushes();
            bind.changes = channel_.core().targets().changes();
            std::memcpy(bind.tic, t.tic.raw, sizeof(bind.tic));
            std::memcpy(bind.tsc, t.tsc, sizeof(bind.tsc));
            bind.target_slot =
                (hash_bytes(t.tsc, sizeof(t.tsc), hash_bytes(t.tic.raw, sizeof(t.tic.raw), memo_view)) >> 8) %
                kTargetMemos;
            const uint32_t key_view = (t.array ? 1u : 0u) | (t.cube ? 2u : 0u);
            bind.key_slot = (hash_bytes(t.tic.raw, sizeof(t.tic.raw), key_view) >> 8) % kKeyMemos;
        }
    }
    return &bind;
}

bool ResourceGatherer::depth_target_texture(TextureData &t, const TextureFormat &format, bool array, bool cube,
                                            TargetMemo &target_memo, uint32_t memo_view, BindMemo &bind)
{
    const uint64_t address = t.tic.address();
    const bool layered = (array || cube) && !t.tic.pitch_linear();
    const uint64_t stride = layered ? texture_layer_stride(t.tic, format) : 0;
    auto target_at = [&](uint64_t a) {
        uint64_t id = depth_target_at(t.tic, format, a);
        if (!id) {
            id = channel_.memory().place_key(a, 1, 0) | 1; /* (by its memory: as 3D's own depth target) */
        }
        return id;
    };
    const uint64_t key = target_at(address);
    if (channel_.core().has_depth_target(key, t.tic.width(), t.tic.height())) {
        t.key = key;
        t.depth_target = key;
        /* An array or a cube: its layers (faces), each a depth target of its own. */
        for (uint32_t layer = 0; layered && layer < t.layers; layer++) {
            t.depth_layers.push_back(layer ? target_at(address + layer * stride) : key);
        }
        target_memo_keep(target_memo, memo_view, t, bind);
        return true;
    }
    return false;
}

std::vector<Surface> ResourceGatherer::texture_levels(TextureData &t, const TextureFormat &format,
                                                      uint64_t &layer_stride)
{
    Surface s;
    s.address = t.tic.address();
    s.bytes_per_pixel = format.block_bytes;
    s.width = (t.tic.width() + format.block_width - 1) / format.block_width;
    s.height = (t.tic.height() + format.block_height - 1) / format.block_height;
    /* Multisampled: memory has its samples, the renderer a value per pixel (sample 0's from memory). */
    set_msaa(s, t.tic.msaa_mode());
    s.width <<= s.ms_x;
    s.height <<= s.ms_y;
    layer_stride = 0;
    if (t.tic.pitch_linear()) {
        s.pitch_linear = true;
        s.pitch = t.tic.pitch();
        t.layers = 1;
    } else {
        s.block_height_log2 = texture_level_block_height(t.tic, format, 0);
        /* (A 3D one's slice, as a 2D one.) */
        s.block_depth_log2 = t.layers == 1 && t.tic.levels() == 1 ? t.tic.block_depth_log2() : 0;
        s.tile_width_log2 = texture_level_tile_width(t.tic, format, 0);
        layer_stride = texture_layer_stride(t.tic, format);
    }

    /* Each level of a layer (mipmaps after level 0), as yuzu lays them out. */
    /*
     * Up to the max level only, and no more than the size has (as Ryujinx's ClampLevels); sampled from the
     * base level (a view of the levels from it).
     */
    uint32_t levels = t.tic.pitch_linear() ? 1 : std::min(t.tic.levels(), 16u);
    if (!t.tic.pitch_linear()) {
        uint32_t size = std::max(t.tic.width(), t.tic.height());
        if (t.volume) {
            size = std::max(size, t.tic.depth());
        }
        uint32_t size_levels = 1;
        while (size >>= 1) {
            size_levels++;
        }
        levels = std::min({ levels, t.tic.max_level() + 1, size_levels });
        t.base_level = std::min(t.tic.base_level(), levels - 1);
    }
    std::vector<Surface> level_surfaces(levels, s);
    for (uint32_t level = 1; level < levels; level++) {
        Surface &ls = level_surfaces[level];
        ls.width = (std::max(t.tic.width() >> level, 1u) + format.block_width - 1) / format.block_width;
        ls.height = (std::max(t.tic.height() >> level, 1u) + format.block_height - 1) / format.block_height;
        ls.block_height_log2 = texture_level_block_height(t.tic, format, level);
        ls.tile_width_log2 = texture_level_tile_width(t.tic, format, level);
        ls.address += texture_level_offset(t.tic, format, level);
    }
    return level_surfaces;
}

bool ResourceGatherer::target_parts(TextureData &t, const TextureFormat &format, const std::vector<Surface> &surfaces)
{
    RenderTargetCache &targets = channel_.core().targets();
    bool any_dirty = false; /* else memory has it all, and the renderer's copy of that may stand */
    uint64_t like = 0;
    std::vector<const Surface *> missing;
    for (const Surface &s : surfaces) {
        bool dirty = false;
        const uint64_t id = targets.find_part(channel_.memory(), s, format, dirty);
        if (!id) {
            missing.push_back(&s);
        }
        any_dirty |= dirty;
        like = id ? id : like;
        t.parts.push_back(id);
    }
    /*
     * Some not drawn (or not lately): those, apart from the others in memory, loaded as targets
     * like them, so that none has to be written back first. Then all again.
     */
    if (any_dirty && !missing.empty() && missing.size() <= 16) {
        for (const Surface *s : missing) {
            targets.load_part(channel_.memory(), *s, like);
        }
        for (size_t i = 0; i < surfaces.size() && !t.parts.empty(); i++) {
            bool dirty = false;
            t.parts[i] = targets.find_part(channel_.memory(), surfaces[i], format, dirty);
            if (!t.parts[i]) {
                t.parts.clear();
            }
        }
    } else if (!any_dirty || !missing.empty()) {
        t.parts.clear();
    }
    /* One texture: of targets of one format (a copy of raw texels, or another picture before, may have left others). */
    uint32_t width, height, format_of_first = 0;
    for (const uint64_t id : t.parts) {
        uint32_t own = 0;
        targets.target_size(id, width, height, own);
        format_of_first = format_of_first ? format_of_first : own;
        if (own != format_of_first) {
            t.parts.clear();
            break;
        }
    }
    return !t.parts.empty();
}

void ResourceGatherer::read_texture_levels(TextureData &t, const TextureFormat &format,
                                           const std::vector<Surface> &level_surfaces, uint64_t layer_stride)
{
    const uint32_t levels = uint32_t(level_surfaces.size());
    /* In @data level after level, each with all its layers. */
    const bool convert = format.expand != kExpandNone;
    t.linear = convert;
    t.linear_bpp = format.expand == kExpandRgb32 ? 16 : 4;
    std::vector<uint8_t> layer_data;
    for (uint32_t level = 0; level < levels; level++) {
        const Surface &lsurf = level_surfaces[level];
        const size_t offset = t.data.size();
        size_t layer_bytes = 0;
        for (uint32_t layer = 0; layer < t.layers; layer++) {
            Surface ls = lsurf;
            ls.address += layer * layer_stride;
            SurfaceWindow window;
            const size_t at = t.data.size();
            bool read;
            if (convert) {
                read = window.load(channel_.memory(), ls, ls.width * ls.bytes_per_pixel, 0, ls.height);
            } else {
                /* Into @data as it is, not zeroed first: the renderer converts the layout. */
                uint64_t begin, end;
                ls.row_span(ls.width * ls.bytes_per_pixel, 0, ls.height, begin, end);
                layer_bytes = end - begin;
                read = layer_bytes <= kMaxSurfaceSize;
                if (read) {
                    t.data.resize(at + layer_bytes);
                    read = channel_.memory().read(ls.address + begin, t.data.data() + at, layer_bytes);
                }
            }
            if (!read) {
                channel_.log_unimp("%s: cannot read texture at 0x%llx", name_, (unsigned long long)ls.address);
                t.key = 0;
                t.data.clear();
                t.mips.clear();
                return;
            }
            if (!convert) {
                continue;
            }
            window_to_linear(window, layer_data);
            layer_bytes = size_t(ls.width) * ls.height * t.linear_bpp;
            t.data.resize(at + layer_bytes);
            expand_texels(format, t.tic.r_type(), layer_data, t.data.data() + at, size_t(ls.width) * ls.height);
        }
        if (level == 0) {
            t.layout = lsurf;
            t.layer_bytes = layer_bytes;
        } else {
            t.mips.push_back({ lsurf, offset, layer_bytes });
        }
    }
}

namespace {

/*
 * The render target format of texels of host format @f, as images are accessed (Ryujinx's FormatTable);
 * 0 if none: compressed, depth and packed 16-bit formats are not.
 */
uint32_t image_target_format(HostFormat f)
{
    using H = HostFormat;
    switch (f) {
    case H::RGBA8: return 0xd5;
    case H::RGBA8_SRGB: return 0xd6;
    case H::RGBA8_SNORM: return 0xd7;
    case H::RGBA8I: return 0xd8;
    case H::RGBA8UI: return 0xd9;
    case H::RGB10A2: return 0xd1;
    case H::RGB10A2UI: return 0xd2;
    case H::R8: return 0xf3;
    case H::R8_SNORM: return 0xf4;
    case H::R8I: return 0xf5;
    case H::R8UI: return 0xf6;
    case H::RG8: return 0xea;
    case H::RG8_SNORM: return 0xeb;
    case H::RG8I: return 0xec;
    case H::RG8UI: return 0xed;
    case H::RGBA16F: return 0xca;
    case H::RGBA16: return 0xc6;
    case H::RGBA16_SNORM: return 0xc7;
    case H::RGBA16I: return 0xc8;
    case H::RGBA16UI: return 0xc9;
    case H::R16F: return 0xf2;
    case H::R16: return 0xee;
    case H::R16_SNORM: return 0xef;
    case H::R16I: return 0xf0;
    case H::R16UI: return 0xf1;
    case H::RG16F: return 0xde;
    case H::RG16: return 0xda;
    case H::RG16_SNORM: return 0xdb;
    case H::RG16I: return 0xdc;
    case H::RG16UI: return 0xdd;
    case H::R11G11B10F: return 0xe0;
    case H::RGBA32F: return 0xc0;
    case H::RGBA32I: return 0xc1;
    case H::RGBA32UI: return 0xc2;
    case H::RG32F: return 0xcb;
    case H::RG32I: return 0xcc;
    case H::RG32UI: return 0xcd;
    case H::R32F: return 0xe5;
    case H::R32I: return 0xe3;
    case H::R32UI: return 0xe4;
    /*
     * Depth, through memory (where the render target cache keeps depth targets): as a colour format of the
     * same bits (depth with stencil as integers).
     */
    case H::D32F: return 0xe5;
    case H::D16: return 0xee;
    case H::D24S8: return 0xe4;
    case H::D32FS8: return 0xcd;
    default: return 0;
    }
}

/* The render target format of typed accesses (SULD.D, SUST.D, atomics) of @format: integers of its size. */
uint32_t typed_target_format(Shader::ImageFormat format)
{
    using F = Shader::ImageFormat;
    switch (format) {
    case F::R8_UINT: return 0xf6;
    case F::R8_SINT: return 0xf5;
    case F::R16_UINT: return 0xf1;
    case F::R16_SINT: return 0xf0;
    case F::R32_UINT: return 0xe4;
    case F::R32G32_UINT: return 0xcd;
    case F::R32G32B32A32_UINT: return 0xc2;
    default: return 0;
    }
}

} // namespace

/*
 * As Ryujinx's images: the texture the header names, accessed as the shader's format (typed accesses) or
 * its own (formatted ones). A 2D one (1D: of height 1) is a render target, each layer or slice of another one, so that
 * what is written there is where the targets are: sampled from there, drawn over, written to memory when looked at. An
 * image buffer's texels are read from memory, and written back as storage buffers are.
 */
void ResourceGatherer::gather_image(const ResourceBindings &b, Shader::TextureType type, Shader::ImageFormat format,
                                    uint32_t cbuf_index, uint32_t cbuf_offset, ImageData &img)
{
    using T = Shader::TextureType;
    img.kind = type == T::Buffer                                   ? ImageData::kBuffer
               : type == T::Color3D                                ? ImageData::k3D
               : type == T::ColorArray1D || type == T::ColorArray2D ? ImageData::k2DArray
                                                                   : ImageData::k2D;
    const uint32_t raw = read_cbuf_word(b, cbuf_index, cbuf_offset);
    const uint32_t tic_index = b.via_header_index ? raw : raw & 0xfffff;
    Tic tic{};
    if (tic_index > b.tic_limit || !channel_.memory().read(b.tic_address + tic_index * 32ull, tic.raw, 32)) {
        channel_.log_unimp("%s: cannot read image descriptor 0x%x", name_, raw);
        return;
    }
    const auto tf = texture_format(tic);
    /* (Two components in a byte: as bytes only.) */
    const bool halves = tf && tf->expand == kExpandG4R4 && format != Shader::ImageFormat::Typeless;
    const uint32_t own = halves ? typed_target_format(Shader::ImageFormat::R8_UINT)
                         : tf && !tf->expand ? image_target_format(tf->host) : 0;
    if (!tf || !own || tf->block_width != 1 || tf->block_height != 1) {
        channel_.log_unimp("%s: image format 0x%x, type %u", name_, tic.format(), tic.r_type());
        return;
    }
    img.format = format == Shader::ImageFormat::Typeless ? own : typed_target_format(format);
    if (img.atomic && format == Shader::ImageFormat::R32_UINT && tf->block_bytes > 4 && tf->block_bytes % 4 == 0) {
        /* Atomics on wider texels: on their 32-bit words (x counts words, as the console's), its R32 view. */
        img.format = own;
    }
    if (!img.format || rt_format_bytes(img.format) != tf->block_bytes) {
        channel_.log_unimp("%s: image of format 0x%x accessed as %u bytes", name_, tic.format(),
                           img.format ? rt_format_bytes(img.format) : 0);
        img.format = 0;
        return;
    }
    if (img.kind == ImageData::kBuffer) {
        /* Its width as Ryujinx's UnpackBufferTextureWidth. */
        const uint64_t texels = uint64_t((tic.raw[4] & 0xffff) | (tic.raw[3] << 16)) + 1;
        const uint64_t bytes = texels * tf->block_bytes;
        if (bytes > kMaxSurfaceSize) {
            channel_.log_unimp("%s: image buffer of %llu bytes", name_, (unsigned long long)bytes);
            return;
        }
        img.address = tic.address();
        img.size = bytes;
        img.buffer = true; /* (gather_image_buffers) */
        return;
    }
    gather_image_targets(tic, *tf, own, img);
}

/*
 * Image @img's target, or an array's layers' (a cube's faces'), a 3D one's slices': of the header's base level, as
 * Ryujinx's TexturePool takes it. Each a target drawn there that it can be seen as, else one from memory, of format
 * @own. Or none, their texels read (gather_again).
 */
void ResourceGatherer::gather_image_targets(const Tic &tic, const TextureFormat &tf, uint32_t own, ImageData &img)
{
    const bool volume = img.kind == ImageData::k3D;
    const uint32_t level = tic.pitch_linear() ? 0 : std::min(tic.base_level(), tic.levels() - 1);
    const uint32_t depth = volume ? std::max(tic.depth() >> level, 1u) : tic.depth() * (tic.cubes() ? 6 : 1);
    const uint32_t n = img.kind == ImageData::k2D ? 1 : depth;
    Surface s;
    uint64_t stride = 0;
    if (volume && !tic.pitch_linear()) {
        const TextureVolumeLevel at = texture_volume_levels(tic, tf, level + 1).back();
        s = at.surface;
        s.address = tic.address() + at.raw_offset;
    } else {
        s.address = tic.address();
        s.bytes_per_pixel = tf.block_bytes;
        s.width = std::max(tic.width() >> level, 1u);
        s.height = std::max(tic.height() >> level, 1u);
        if (tic.pitch_linear()) {
            s.pitch_linear = true;
            s.pitch = tic.pitch();
        } else {
            s.address += texture_level_offset(tic, tf, level);
            s.block_height_log2 = texture_level_block_height(tic, tf, level);
            /* (A 3D one's slice, as a 2D one.) */
            s.block_depth_log2 = n == 1 && tic.levels() == 1 ? tic.block_depth_log2() : 0;
            s.tile_width_log2 = texture_level_tile_width(tic, tf, level);
            stride = n > 1 ? texture_layer_stride(tic, tf) : 0;
        }
    }
    bool all = (n == 1 || !s.pitch_linear) && n <= kMaxTextureLayers &&
               std::max(s.width, s.height) <= (volume ? kMaxVolumeSize : kMaxTextureSize) &&
               uint64_t(s.width) * s.height * s.bytes_per_pixel * n <= kMaxSurfaceSize;
    RenderTargetCache &targets = channel_.core().targets();
    std::vector<uint64_t> ids;
    std::vector<uint8_t> layer;
    for (uint32_t i = 0; i < n && all; i++) {
        Surface part = s;
        part.address += i * stride;
        part.z = volume ? i : 0;
        part = part.slice();
        if (images_from_memory_) {
            SurfaceWindow window;
            all = window.load(channel_.memory(), part, part.width * part.bytes_per_pixel, 0, part.height);
            if (all) {
                window_to_linear(window, layer);
                img.data.insert(img.data.end(), layer.begin(), layer.end());
                img.layers.push_back(part);
            }
            continue;
        }
        uint64_t id = targets.find_texture(channel_.memory(), part, tf, true);
        id = id ? id : targets.acquire(channel_.memory(), part, own);
        all = id != 0;
        ids.push_back(id);
    }
    if (!all) {
        img.layers.clear();
        img.data.clear();
        channel_.log_unimp("%s: image at 0x%llx, %ux%ux%u of format 0x%x%s", name_, (unsigned long long)s.address,
                           s.width, s.height, n, tic.format(), s.pitch_linear ? ", pitch linear" : "");
    } else if (images_from_memory_) {
        img.before = img.written ? img.data : ReadBytes();
    } else if (img.kind == ImageData::k2D) {
        img.target = ids[0];
    } else {
        img.parts = std::move(ids);
    }
}

/* Whether a written image of layers has some of another written one's, not all alike, or a target drawn to. */
static bool layers_shared(const std::vector<ImageData> &images, std::span<const RenderTargetData> drawn)
{
    if (std::ranges::none_of(images, [](const ImageData &img) { return img.written && !img.parts.empty(); })) {
        return false;
    }
    std::vector<std::pair<uint64_t, const ImageData *>> used;
    for (const ImageData &img : images) {
        if (img.written && img.target) {
            used.push_back({ img.target, &img });
        }
        for (size_t i = 0; img.written && i < img.parts.size(); i++) {
            used.push_back({ img.parts[i], &img });
        }
    }
    const size_t stored = used.size();
    for (const RenderTargetData &t : drawn) {
        if (t.id && std::any_of(used.begin(), used.begin() + stored,
                                [&](const auto &u) { return u.first == t.id && !u.second->target; })) {
            return true;
        }
    }
    std::ranges::sort(used);
    return std::ranges::adjacent_find(used, [](const auto &a, const auto &b) {
               const ImageData &x = *a.second, &y = *b.second;
               return a.first == b.first && (x.target != y.target || x.parts != y.parts ||
                                             (x.kind == ImageData::k3D) != (y.kind == ImageData::k3D));
           }) != used.end();
}

bool ResourceGatherer::gather_again(const ShaderResources &out, std::span<const RenderTargetData> drawn)
{
    RenderTargetCache &targets = channel_.core().targets();
    if (!widened_ && !images_from_memory_ && targets.widen_outgrown()) {
        widened_ = true;
        return true;
    }
    const auto is_target = [](const ImageData &img) { return img.any_target() != 0; };
    const bool apart = !images_from_memory_ && ((targets.displaced() && std::ranges::any_of(out.images, is_target)) ||
                                                layers_shared(out.images, drawn));
    widened_ = false;
    images_from_memory_ = apart;
    return apart;
}

/* The texels of @img that were changed (ImageData::before) to memory, the others as it has them by now. */
void ResourceGatherer::write_back_image(const ImageData &img)
{
    const uint8_t *data = img.data.data(), *before = img.before.data();
    for (const Surface &s : img.layers) {
        const uint32_t bpp = s.bytes_per_pixel;
        const size_t bytes = size_t(s.width) * s.height * bpp;
        SurfaceWindow window;
        if (std::memcmp(data, before, bytes) != 0) {
            if (!window.load(channel_.memory(), s, s.width * bpp, 0, s.height)) {
                channel_.log_unimp("%s: cannot write image at 0x%llx", name_, (unsigned long long)s.address);
                return;
            }
            for (size_t i = 0; i < bytes; i += bpp) {
                const size_t texel = i / bpp;
                uint8_t *to = window.at(uint32_t(texel % s.width) * bpp, uint32_t(texel / s.width));
                if (to && std::memcmp(data + i, before + i, bpp) != 0) {
                    std::memcpy(to, data + i, bpp);
                }
            }
            window.store(channel_.memory());
        }
        data += bytes;
        before += bytes;
    }
}

void ResourceGatherer::images_written(const std::vector<ImageData> &images)
{
    RenderTargetCache &targets = channel_.core().targets();
    for (const ImageData &img : images) {
        if (!img.written) {
            continue;
        }
        if (img.buffer && img.storage < 0) {
            targets.write_storage(channel_.memory(), img.address, img.data);
        } else if (img.target) {
            targets.mark_dirty(img.target);
        } else if (!img.layers.empty()) {
            write_back_image(img);
        }
        for (const uint64_t id : img.parts) {
            targets.mark_dirty(id);
        }
    }
}

} // namespace tegra_gpu
