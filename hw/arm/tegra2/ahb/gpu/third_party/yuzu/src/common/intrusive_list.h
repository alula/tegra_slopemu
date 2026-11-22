// SPDX-License-Identifier: GPL-2.0-or-later

// Replaces boost::intrusive::list (and list_base_hook) for the vendored shader recompiler.
// Only the subset of the interface the recompiler uses is provided. Elements are linked through
// a hook base class and never owned by the list: destroying or clearing a list does not touch
// the elements, matching boost's normal_link mode.

#pragma once

#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

namespace Common {

template <typename T, typename Hook>
class IntrusiveList;

class IntrusiveListHook {
public:
    IntrusiveListHook() noexcept = default;

    // Like boost hooks, copying an element does not copy its list membership.
    IntrusiveListHook(const IntrusiveListHook&) noexcept {}
    IntrusiveListHook& operator=(const IntrusiveListHook&) noexcept {
        return *this;
    }

private:
    template <typename, typename>
    friend class IntrusiveList;

    IntrusiveListHook* prev{};
    IntrusiveListHook* next{};
};

template <typename T, typename Hook = IntrusiveListHook>
class IntrusiveList {
    template <bool IsConst>
    class Iterator {
        using NodePtr = std::conditional_t<IsConst, const IntrusiveListHook*, IntrusiveListHook*>;

    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using iterator_concept = std::bidirectional_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = std::conditional_t<IsConst, const T*, T*>;
        using reference = std::conditional_t<IsConst, const T&, T&>;

        Iterator() noexcept = default;
        explicit Iterator(NodePtr node_) noexcept : node{node_} {}

        template <bool OtherConst>
            requires(IsConst && !OtherConst)
        Iterator(const Iterator<OtherConst>& other) noexcept : node{other.node} {}

        // boost list iterators can be assigned a node (hook) pointer; the recompiler relies on
        // this to step from an element to its parent element.
        Iterator& operator=(NodePtr node_) noexcept {
            node = node_;
            return *this;
        }

        reference operator*() const noexcept {
            using HookRef = std::conditional_t<IsConst, const Hook&, Hook&>;
            return static_cast<reference>(static_cast<HookRef>(*node));
        }
        pointer operator->() const noexcept {
            return &**this;
        }

        Iterator& operator++() noexcept {
            node = node->next;
            return *this;
        }
        Iterator operator++(int) noexcept {
            Iterator old{*this};
            node = node->next;
            return old;
        }
        Iterator& operator--() noexcept {
            node = node->prev;
            return *this;
        }
        Iterator operator--(int) noexcept {
            Iterator old{*this};
            node = node->prev;
            return old;
        }

        friend bool operator==(const Iterator& lhs, const Iterator& rhs) noexcept {
            return lhs.node == rhs.node;
        }

    private:
        friend class IntrusiveList;
        template <bool>
        friend class Iterator;

        NodePtr node{};
    };

public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;
    using reverse_iterator = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;

    IntrusiveList() noexcept {
        Reset();
    }

    IntrusiveList(const IntrusiveList&) = delete;
    IntrusiveList& operator=(const IntrusiveList&) = delete;

    IntrusiveList(IntrusiveList&& other) noexcept {
        Reset();
        TakeFrom(other);
    }

    IntrusiveList& operator=(IntrusiveList&& other) noexcept {
        if (this != &other) {
            Reset();
            TakeFrom(other);
        }
        return *this;
    }

    ~IntrusiveList() = default;

    iterator begin() noexcept {
        return iterator{root.next};
    }
    const_iterator begin() const noexcept {
        return const_iterator{root.next};
    }
    const_iterator cbegin() const noexcept {
        return begin();
    }
    iterator end() noexcept {
        return iterator{&root};
    }
    const_iterator end() const noexcept {
        return const_iterator{&root};
    }
    const_iterator cend() const noexcept {
        return end();
    }
    reverse_iterator rbegin() noexcept {
        return reverse_iterator{end()};
    }
    const_reverse_iterator rbegin() const noexcept {
        return const_reverse_iterator{end()};
    }
    const_reverse_iterator crbegin() const noexcept {
        return rbegin();
    }
    reverse_iterator rend() noexcept {
        return reverse_iterator{begin()};
    }
    const_reverse_iterator rend() const noexcept {
        return const_reverse_iterator{begin()};
    }
    const_reverse_iterator crend() const noexcept {
        return rend();
    }

    [[nodiscard]] bool empty() const noexcept {
        return root.next == &root;
    }
    [[nodiscard]] size_type size() const noexcept {
        return count;
    }

    T& front() noexcept {
        return *begin();
    }
    const T& front() const noexcept {
        return *begin();
    }
    T& back() noexcept {
        return *std::prev(end());
    }
    const T& back() const noexcept {
        return *std::prev(end());
    }

    void push_back(T& value) noexcept {
        insert(end(), value);
    }
    void push_front(T& value) noexcept {
        insert(begin(), value);
    }
    void pop_back() noexcept {
        erase(std::prev(end()));
    }
    void pop_front() noexcept {
        erase(begin());
    }

    /// Links value before pos and returns an iterator to it.
    iterator insert(const_iterator pos, T& value) noexcept {
        IntrusiveListHook* const next{Mutable(pos.node)};
        IntrusiveListHook* const node{ToNode(value)};
        node->prev = next->prev;
        node->next = next;
        next->prev->next = node;
        next->prev = node;
        ++count;
        return iterator{node};
    }

    /// Unlinks the element at pos and returns an iterator to the following element.
    iterator erase(const_iterator pos) noexcept {
        IntrusiveListHook* const node{Mutable(pos.node)};
        IntrusiveListHook* const next{node->next};
        node->prev->next = next;
        next->prev = node->prev;
        --count;
        return iterator{next};
    }

    iterator erase(const_iterator first, const_iterator last) noexcept {
        while (first != last) {
            first = erase(first);
        }
        return iterator{Mutable(last.node)};
    }

    void clear() noexcept {
        Reset();
    }

    /// Moves the elements in [first, last) of other before pos.
    void splice(const_iterator pos, IntrusiveList& other, const_iterator first,
                const_iterator last) noexcept {
        if (first == last) {
            return;
        }
        const auto moved{static_cast<size_type>(std::distance(first, last))};
        IntrusiveListHook* const first_node{Mutable(first.node)};
        IntrusiveListHook* const last_node{Mutable(last.node)->prev};
        IntrusiveListHook* const next{Mutable(pos.node)};

        first_node->prev->next = Mutable(last.node);
        Mutable(last.node)->prev = first_node->prev;
        other.count -= moved;

        first_node->prev = next->prev;
        last_node->next = next;
        next->prev->next = first_node;
        next->prev = last_node;
        count += moved;
    }

    void splice(const_iterator pos, IntrusiveList& other) noexcept {
        splice(pos, other, other.begin(), other.end());
    }

    static iterator s_iterator_to(T& value) noexcept {
        return iterator{ToNode(value)};
    }
    static const_iterator s_iterator_to(const T& value) noexcept {
        return const_iterator{ToNode(value)};
    }
    iterator iterator_to(T& value) noexcept {
        return s_iterator_to(value);
    }
    const_iterator iterator_to(const T& value) const noexcept {
        return s_iterator_to(value);
    }

private:
    static IntrusiveListHook* ToNode(T& value) noexcept {
        return static_cast<IntrusiveListHook*>(static_cast<Hook*>(&value));
    }
    static const IntrusiveListHook* ToNode(const T& value) noexcept {
        return static_cast<const IntrusiveListHook*>(static_cast<const Hook*>(&value));
    }
    static IntrusiveListHook* Mutable(const IntrusiveListHook* node) noexcept {
        return const_cast<IntrusiveListHook*>(node);
    }

    void Reset() noexcept {
        root.prev = &root;
        root.next = &root;
        count = 0;
    }

    void TakeFrom(IntrusiveList& other) noexcept {
        if (other.empty()) {
            return;
        }
        root.next = other.root.next;
        root.prev = other.root.prev;
        root.next->prev = &root;
        root.prev->next = &root;
        count = other.count;
        other.Reset();
    }

    IntrusiveListHook root;
    size_type count{};
};

} // namespace Common
