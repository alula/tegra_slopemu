// SPDX-License-Identifier: GPL-2.0-or-later

// Replaces boost::container::static_vector for the vendored ASTC decoder: a vector with
// in-place storage for N elements. As with boost's throw_on_overflow<false>, elements past
// the capacity are not stored; here they are dropped instead of asserting.

#pragma once

#include <array>
#include <cstddef>
#include <utility>

namespace Common {

template <typename T, std::size_t N>
class StaticVector {
public:
    template <typename... Args>
    T& emplace_back(Args&&... args) {
        if (count == N) {
            overflow = T(std::forward<Args>(args)...);
            return overflow;
        }
        data_[count] = T(std::forward<Args>(args)...);
        return data_[count++];
    }

    void push_back(const T& value) {
        emplace_back(value);
    }

    std::size_t size() const {
        return count;
    }

    T& operator[](std::size_t i) {
        return data_[i];
    }
    const T& operator[](std::size_t i) const {
        return data_[i];
    }

    T* begin() {
        return data_.data();
    }
    T* end() {
        return data_.data() + count;
    }
    const T* begin() const {
        return data_.data();
    }
    const T* end() const {
        return data_.data() + count;
    }

private:
    std::array<T, N> data_{};
    std::size_t count{};
    T overflow{};
};

} // namespace Common
