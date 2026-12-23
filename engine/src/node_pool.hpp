#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace exsim {

// Hands out fixed-address slots and takes them back. Slots are carved from
// blocks that are never moved or returned until the pool dies, so a pointer
// stays good for as long as its slot is in use, and once the pool has grown to
// its working size it never touches the heap again.
//
// T needs a `T* next` member, which links the free slots.
template <typename T, size_t BlockSize = 64>
class NodePool {
public:
    NodePool() = default;
    NodePool(const NodePool&) = delete;
    NodePool& operator=(const NodePool&) = delete;
    NodePool(NodePool&& o) noexcept
        : blocks_(std::move(o.blocks_)), free_(std::exchange(o.free_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    NodePool& operator=(NodePool&& o) noexcept {
        blocks_ = std::move(o.blocks_);
        free_ = std::exchange(o.free_, nullptr);
        size_ = std::exchange(o.size_, 0);
        return *this;
    }

    [[nodiscard]] T* allocate() {
        if (!free_) grow();
        T* slot = free_;
        free_ = slot->next;
        ++size_;
        return slot;
    }

    void release(T* slot) noexcept {
        slot->next = free_;
        free_ = slot;
        --size_;
    }

    void reserve(size_t slots) {
        while (capacity() < slots) grow();
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return blocks_.size() * BlockSize; }

private:
    void grow() {
        blocks_.push_back(std::make_unique<T[]>(BlockSize));
        T* block = blocks_.back().get();
        for (size_t i = BlockSize; i-- > 0;) {  // so slots go out in address order
            block[i].next = free_;
            free_ = &block[i];
        }
    }

    std::vector<std::unique_ptr<T[]>> blocks_;
    T* free_ = nullptr;
    size_t size_ = 0;
};

} // namespace exsim
