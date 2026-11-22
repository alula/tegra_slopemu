/*
 * Tegra X1 GM20B GPU core: GPU virtual memory (GMMU).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "memory.h"

#include <algorithm>

namespace tegra_gpu {

namespace {

constexpr unsigned kVaBits = 38;
constexpr uint64_t kBigPageRegionStart = 16ULL << 30;

} // namespace

std::optional<uint64_t> GpuMemory::translate(uint64_t va, bool is_write, uint64_t &page_left)
{
    const unsigned pde_shift = big_page_64k_ ? 26 : 27;
    /* TODO: pick the page table by PDE validity rather than by VA range. */
    const unsigned pte_shift = va >= kBigPageRegionStart ? (big_page_64k_ ? 16 : 17) : 12;

    const uint64_t pde_index = (va & ((1ULL << kVaBits) - 1)) >> pde_shift;
    const uint64_t pte_index = (va & ((1ULL << pde_shift) - 1)) >> pte_shift;

    uint32_t pde[2];
    if (!host_.phys_read(host_.opaque, pdb_ + pde_index * 8, pde, sizeof(pde))) {
        return std::nullopt;
    }

    uint64_t pt_base;
    if ((pde[0] & 0x1) && (pde[1] & 0x8)) {
        /* Big page table, video memory aperture, volatile. */
        pt_base = uint64_t(pde[0] >> 4) << 12;
    } else if ((pde[1] & 0x1) && (pde[1] & 0x4)) {
        /* Small page table, video memory aperture, volatile. */
        pt_base = uint64_t(pde[1] >> 4) << 12;
    } else {
        return std::nullopt;
    }

    uint32_t pte[2];
    if (!host_.phys_read(host_.opaque, pt_base + pte_index * 8, pte, sizeof(pte))) {
        return std::nullopt;
    }
    if (!(pte[0] & 0x1)) {
        return std::nullopt;
    }
    if (is_write ? (pte[0] & 0x4) : (pte[1] & 0x40000000)) {
        /* Read-only, or read disabled. */
        return std::nullopt;
    }

    const uint64_t page_mask = (1ULL << pte_shift) - 1;
    page_left = (page_mask + 1) - (va & page_mask);
    return (uint64_t(pte[0] >> 4) << 12) | (va & page_mask);
}

template <typename F>
bool GpuMemory::access(uint64_t va, size_t len, bool is_write, F &&fn)
{
    size_t done = 0;
    while (done < len) {
        uint64_t page_left;
        auto pa = translate(va + done, is_write, page_left);
        if (!pa) {
            return false;
        }
        size_t chunk = std::min<uint64_t>(len - done, page_left);
        if (!fn(*pa, done, chunk)) {
            return false;
        }
        done += chunk;
    }
    return true;
}

bool GpuMemory::read(uint64_t va, void *buf, size_t len)
{
    auto *out = static_cast<uint8_t *>(buf);
    return access(va, len, false, [&](uint64_t pa, size_t off, size_t chunk) {
        return host_.phys_read(host_.opaque, pa, out + off, chunk);
    });
}

bool GpuMemory::write(uint64_t va, const void *buf, size_t len)
{
    auto *in = static_cast<const uint8_t *>(buf);
    return access(va, len, true, [&](uint64_t pa, size_t off, size_t chunk) {
        return host_.phys_write(host_.opaque, pa, in + off, chunk);
    });
}

} // namespace tegra_gpu
