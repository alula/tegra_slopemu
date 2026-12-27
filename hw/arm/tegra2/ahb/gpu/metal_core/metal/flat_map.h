/*
 * Tegra X1 GM20B GPU core: a hash map for lookups that must be cheap (FlatMap).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tegra_gpu::metal::impl {

/*
 * For what the other thread looks up many times a draw (has_texture, kept_buffer): keys and values in
 * one array, linear probing (half full at most), so a lookup is about one cache miss, not a bucket's and a
 * node's. find, end, erase, operator[] as std::unordered_map's; what they return lasts until the next insert.
 */
template <class V> class FlatMap {
public:
    struct Slot {
        uint64_t first = 0;
        V second{};
        bool used = false;
    };
    Slot *find(uint64_t key) { return size_ ? at(key) : nullptr; }
    Slot *end() const { return nullptr; }
    void clear()
    {
        slots_.clear();
        mask_ = size_ = 0;
    }
    V &operator[](uint64_t key)
    {
        if ((size_ + 1) * 2 > slots_.size()) {
            grow();
        }
        size_t i = home(key);
        for (; slots_[i].used; i = (i + 1) & mask_) {
            if (slots_[i].first == key) {
                return slots_[i].second;
            }
        }
        slots_[i] = Slot{ key, V{}, true };
        size_++;
        return slots_[i].second;
    }
    size_t erase(uint64_t key)
    {
        Slot *s = find(key);
        if (!s) {
            return 0;
        }
        /* Those after it that probed past it move back (no tombstones). */
        size_t i = size_t(s - slots_.data());
        for (size_t j = (i + 1) & mask_; slots_[j].used; j = (j + 1) & mask_) {
            const size_t h = home(slots_[j].first);
            if (((j - h) & mask_) >= ((j - i) & mask_)) {
                slots_[i] = slots_[j];
                i = j;
            }
        }
        slots_[i] = Slot{};
        size_--;
        return 1;
    }

private:
    size_t home(uint64_t key) const { return size_t((key * 0x9E3779B97F4A7C15ull) >> 32) & mask_; }
    Slot *at(uint64_t key)
    {
        for (size_t i = home(key); slots_[i].used; i = (i + 1) & mask_) {
            if (slots_[i].first == key) {
                return &slots_[i];
            }
        }
        return nullptr;
    }
    void grow()
    {
        std::vector<Slot> old(std::max<size_t>(slots_.size() * 2, 1024));
        old.swap(slots_);
        mask_ = slots_.size() - 1;
        size_ = 0;
        for (const Slot &s : old) {
            if (s.used) {
                (*this)[s.first] = s.second;
            }
        }
    }
    std::vector<Slot> slots_;
    size_t mask_ = 0, size_ = 0;
};

} // namespace tegra_gpu::metal::impl
