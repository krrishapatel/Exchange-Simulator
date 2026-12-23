// engine/src/order_book.hpp
#pragma once

#include "id_map.hpp"
#include "node_pool.hpp"
#include "types.hpp"
#include <cstddef>
#include <utility>
#include <vector>

namespace exsim {

// A resting order and its neighbours in the queue at its price.
struct OrderNode {
    Order order;
    OrderNode* prev = nullptr;
    OrderNode* next = nullptr;
};

// The queue at one price, oldest first. The links live in the nodes, so joining
// or leaving the queue never allocates.
class OrderQueue {
public:
    [[nodiscard]] bool empty() const noexcept { return head_ == nullptr; }
    [[nodiscard]] OrderNode& front() noexcept { return *head_; }
    [[nodiscard]] const OrderNode& front() const noexcept { return *head_; }

    void push_back(OrderNode* n) noexcept {
        n->prev = tail_;
        n->next = nullptr;
        (tail_ ? tail_->next : head_) = n;
        tail_ = n;
    }

    void erase(OrderNode* n) noexcept {
        (n->prev ? n->prev->next : head_) = n->next;
        (n->next ? n->next->prev : tail_) = n->prev;
    }

private:
    OrderNode* head_ = nullptr;
    OrderNode* tail_ = nullptr;
};

struct PriceLevel {
    Price price = 0;
    Quantity total_quantity = 0;
    size_t order_count = 0;
    OrderQueue orders;
};

// One price level, flattened for reading. l2_bids/l2_asks hand these out so a
// caller can see the quantity resting at each price without touching the level's
// order list or the maps.
struct LevelView {
    Price price;
    Quantity total_quantity;
    size_t order_count;
};

class OrderBook {
public:
    OrderBook() = default;

    bool add(const Order& order);
    CancelResult cancel(OrderId id);

    // Take `quantity` shares off a resting order. It keeps its place in the
    // queue, and leaves the book if nothing remains.
    CancelResult reduce(OrderId id, Quantity quantity);

    // The resting order with this id, or nullptr.
    [[nodiscard]] const Order* find(OrderId id) const noexcept;

    [[nodiscard]] const PriceLevel* best_bid() const noexcept;
    [[nodiscard]] const PriceLevel* best_ask() const noexcept;
    [[nodiscard]] PriceLevel* best_bid() noexcept;
    [[nodiscard]] PriceLevel* best_ask() noexcept;
    [[nodiscard]] Price spread() const noexcept;

    // Number of distinct price levels on each side. Not a quantity and not an
    // order count. A single level holding 10000 shares reports 1.
    [[nodiscard]] size_t bid_depth() const noexcept;
    [[nodiscard]] size_t ask_depth() const noexcept;

    // L2 snapshot: up to max_levels levels from the touch outwards, best first.
    // Shorter than max_levels when the book is thinner than that.
    [[nodiscard]] std::vector<LevelView> l2_bids(size_t max_levels) const;
    [[nodiscard]] std::vector<LevelView> l2_asks(size_t max_levels) const;

    // Make room up front, so that a book of up to this many resting orders
    // never allocates after this call.
    void reserve(size_t orders, size_t levels_per_side);

    // Levels are kept in one sorted array per side with the best price last.
    // Nearly all activity is close to the best price, so adding or removing a
    // level moves few others. Iterating goes from the best price outwards.
    using Levels = std::vector<std::pair<Price, PriceLevel>>;
    using LevelIterator = Levels::const_reverse_iterator;

    [[nodiscard]] LevelIterator bids_begin() const noexcept { return bids_.crbegin(); }
    [[nodiscard]] LevelIterator bids_end() const noexcept { return bids_.crend(); }
    [[nodiscard]] LevelIterator asks_begin() const noexcept { return asks_.crbegin(); }
    [[nodiscard]] LevelIterator asks_end() const noexcept { return asks_.crend(); }

private:
    Levels bids_;  // lowest price first, so the best bid is last
    Levels asks_;  // highest price first, so the best ask is last
    NodePool<OrderNode> pool_;
    IdMap<OrderNode> by_id_;
};

} // namespace exsim
