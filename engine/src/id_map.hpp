#pragma once

#include "types.hpp"
#include <cstddef>
#include <vector>

namespace exsim {

// Order id -> T*, in one flat array (open addressing, linear probing). A lookup
// usually reads a single cache line, where std::unordered_map follows a pointer
// to a bucket and then another to a node. Erasing shifts later entries back
// instead of leaving a marker, so lookups do not slow down as orders come and go.
template <typename T>
class IdMap {
public:
    [[nodiscard]] T* find(OrderId id) const noexcept {
        if (size_ == 0) return nullptr;
        for (size_t i = home(id);; i = (i + 1) & mask_) {
            if (!slots_[i].value) return nullptr;
            if (slots_[i].id == id) return slots_[i].value;
        }
    }

    // Adds the id, or points it at a new value if it is already here.
    void put(OrderId id, T* value) {
        if ((size_ + 1) * 2 > slots_.size()) resize(slots_.empty() ? 16 : slots_.size() * 2);
        size_t i = home(id);
        while (slots_[i].value && slots_[i].id != id) i = (i + 1) & mask_;
        size_ += slots_[i].value == nullptr;
        slots_[i] = {id, value};
    }

    // Removes the id and returns what it pointed at, or nullptr.
    T* take(OrderId id) noexcept {
        if (size_ == 0) return nullptr;
        size_t hole = home(id);
        while (slots_[hole].id != id || !slots_[hole].value) {
            if (!slots_[hole].value) return nullptr;
            hole = (hole + 1) & mask_;
        }
        T* value = slots_[hole].value;
        for (size_t i = (hole + 1) & mask_; slots_[i].value; i = (i + 1) & mask_) {
            // Move an entry into the hole unless that would put it before its home.
            if (((i - home(slots_[i].id)) & mask_) >= ((i - hole) & mask_)) {
                slots_[hole] = slots_[i];
                hole = i;
            }
        }
        slots_[hole].value = nullptr;
        --size_;
        return value;
    }

    void reserve(size_t ids) {
        size_t want = 16;
        while (want < ids * 2) want *= 2;
        if (want > slots_.size()) resize(want);
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }

private:
    struct Slot {
        OrderId id = 0;
        T* value = nullptr;  // nullptr: empty
    };

    // The top bits of a multiplicative hash: exchange ids are nearly sequential,
    // and this spreads them out.
    [[nodiscard]] size_t home(OrderId id) const noexcept { return size_t((id * 0x9E3779B97F4A7C15ull) >> shift_); }

    void resize(size_t capacity) {
        std::vector<Slot> old(capacity);
        old.swap(slots_);
        mask_ = capacity - 1;
        shift_ = 64;
        for (size_t c = capacity; c > 1; c /= 2) --shift_;
        for (const Slot& s : old) {
            if (!s.value) continue;
            size_t i = home(s.id);
            while (slots_[i].value) i = (i + 1) & mask_;
            slots_[i] = s;
        }
    }

    std::vector<Slot> slots_;
    size_t mask_ = 0;
    size_t size_ = 0;
    int shift_ = 64;
};

} // namespace exsim
