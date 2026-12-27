// SPDX-License-Identifier: GPL-2.0-or-later

// Replaces boost::container::flat_set for the vendored shader recompiler.
// A set stored as a sorted std::vector with unique keys, providing the subset of the boost
// interface the recompiler uses (including index_of). As with boost, inserting invalidates
// iterators.

#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <utility>
#include <vector>

namespace Common {

template <typename Key, typename Compare = std::less<Key>>
class FlatSet {
    using Storage = std::vector<Key>;

public:
    using value_type = Key;
    using size_type = std::size_t;
    using iterator = typename Storage::const_iterator;
    using const_iterator = typename Storage::const_iterator;

    const_iterator begin() const noexcept {
        return data.begin();
    }
    const_iterator end() const noexcept {
        return data.end();
    }

    [[nodiscard]] bool empty() const noexcept {
        return data.empty();
    }
    [[nodiscard]] size_type size() const noexcept {
        return data.size();
    }

    std::pair<iterator, bool> insert(const Key& key) {
        const auto it{std::lower_bound(data.begin(), data.end(), key, comp)};
        if (it != data.end() && !comp(key, *it)) {
            return {it, false};
        }
        return {data.insert(it, key), true};
    }

    const_iterator find(const Key& key) const {
        const auto it{std::lower_bound(data.begin(), data.end(), key, comp)};
        if (it != data.end() && !comp(key, *it)) {
            return it;
        }
        return data.end();
    }

    [[nodiscard]] bool contains(const Key& key) const {
        return find(key) != data.end();
    }

    size_type index_of(const_iterator it) const noexcept {
        return static_cast<size_type>(std::distance(data.begin(), it));
    }

private:
    Storage data;
    [[no_unique_address]] Compare comp;
};

} // namespace Common
