// SPDX-License-Identifier: GPL-2.0-or-later

// Replaces boost::intrusive::set for the vendored shader recompiler.
// Holds references to externally owned objects, ordered by T::operator<, with unique keys.
// Iterators dereference to the objects themselves and stay valid until the element is erased,
// as with the boost container. Lookups with a key and a comparator (boost's
// find(key, comp) / upper_bound(key, comp) overloads) are O(log n).

#pragma once

#include <cstddef>
#include <iterator>
#include <set>
#include <type_traits>
#include <utility>

namespace Common {

template <typename T>
class PointerSet {
    template <typename Key, typename Compare>
    struct KeyRef {
        const Key& key;
        const Compare& comp;
    };

    struct Less {
        using is_transparent = void;

        bool operator()(const T* lhs, const T* rhs) const noexcept {
            return *lhs < *rhs;
        }
        template <typename Key, typename Compare>
        bool operator()(const KeyRef<Key, Compare>& lhs, const T* rhs) const {
            return lhs.comp(lhs.key, *rhs);
        }
        template <typename Key, typename Compare>
        bool operator()(const T* lhs, const KeyRef<Key, Compare>& rhs) const {
            return rhs.comp(*lhs, rhs.key);
        }
    };

    using Storage = std::set<T*, Less>;

    template <bool IsConst>
    class Iterator {
    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using iterator_concept = std::bidirectional_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = std::conditional_t<IsConst, const T*, T*>;
        using reference = std::conditional_t<IsConst, const T&, T&>;

        Iterator() = default;
        explicit Iterator(typename Storage::const_iterator it_) : it{it_} {}

        template <bool OtherConst>
            requires(IsConst && !OtherConst)
        Iterator(const Iterator<OtherConst>& other) : it{other.it} {}

        reference operator*() const {
            return **it;
        }
        pointer operator->() const {
            return *it;
        }

        Iterator& operator++() {
            ++it;
            return *this;
        }
        Iterator operator++(int) {
            Iterator old{*this};
            ++it;
            return old;
        }
        Iterator& operator--() {
            --it;
            return *this;
        }
        Iterator operator--(int) {
            Iterator old{*this};
            --it;
            return old;
        }

        friend bool operator==(const Iterator& lhs, const Iterator& rhs) {
            return lhs.it == rhs.it;
        }

    private:
        friend class PointerSet;
        template <bool>
        friend class Iterator;

        typename Storage::const_iterator it{};
    };

public:
    using value_type = T;
    using size_type = std::size_t;
    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;
    using reverse_iterator = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;

    iterator begin() noexcept {
        return iterator{set.begin()};
    }
    const_iterator begin() const noexcept {
        return const_iterator{set.begin()};
    }
    iterator end() noexcept {
        return iterator{set.end()};
    }
    const_iterator end() const noexcept {
        return const_iterator{set.end()};
    }
    reverse_iterator rbegin() noexcept {
        return reverse_iterator{end()};
    }
    const_reverse_iterator rbegin() const noexcept {
        return const_reverse_iterator{end()};
    }
    reverse_iterator rend() noexcept {
        return reverse_iterator{begin()};
    }
    const_reverse_iterator rend() const noexcept {
        return const_reverse_iterator{begin()};
    }

    [[nodiscard]] bool empty() const noexcept {
        return set.empty();
    }
    [[nodiscard]] size_type size() const noexcept {
        return set.size();
    }

    std::pair<iterator, bool> insert(T& value) {
        const auto [it, inserted]{set.insert(&value)};
        return {iterator{it}, inserted};
    }
    iterator insert(const_iterator hint, T& value) {
        return iterator{set.insert(hint.it, &value)};
    }

    iterator erase(const_iterator pos) {
        return iterator{set.erase(pos.it)};
    }

    template <typename Key, typename Compare>
    iterator find(const Key& key, const Compare& comp) {
        return iterator{set.find(KeyRef<Key, Compare>{key, comp})};
    }
    template <typename Key, typename Compare>
    const_iterator find(const Key& key, const Compare& comp) const {
        return const_iterator{set.find(KeyRef<Key, Compare>{key, comp})};
    }
    template <typename Key, typename Compare>
    iterator lower_bound(const Key& key, const Compare& comp) {
        return iterator{set.lower_bound(KeyRef<Key, Compare>{key, comp})};
    }
    template <typename Key, typename Compare>
    iterator upper_bound(const Key& key, const Compare& comp) {
        return iterator{set.upper_bound(KeyRef<Key, Compare>{key, comp})};
    }

private:
    Storage set;
};

} // namespace Common
