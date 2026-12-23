// engine/src/order_book.cpp
#include "order_book.hpp"

#include <algorithm>

namespace exsim {

namespace {

// Position of `price` in a side, or where it would go. Searches from the best
// price outwards, because that is where most orders are.
size_t locate(const OrderBook::Levels& levels, Side side, Price price) noexcept {
    size_t i = levels.size();
    if (side == Side::Buy) {
        while (i > 0 && levels[i - 1].first > price) --i;
    } else {
        while (i > 0 && levels[i - 1].first < price) --i;
    }
    return i;  // levels[i - 1] holds `price` if any level does
}

} // namespace

bool OrderBook::add(const Order& order) {
    if (order.type != OrderType::Limit) return false;

    Levels& levels = order.side == Side::Buy ? bids_ : asks_;
    size_t i = locate(levels, order.side, order.price);
    if (i == 0 || levels[i - 1].first != order.price) {
        PriceLevel fresh;
        fresh.price = order.price;
        levels.insert(levels.begin() + std::ptrdiff_t(i), {order.price, fresh});
        ++i;
    }
    PriceLevel& level = levels[i - 1].second;

    OrderNode* node = pool_.allocate();
    node->order = order;
    level.orders.push_back(node);
    level.total_quantity += order.remaining();
    level.order_count++;
    by_id_.put(order.id, node);
    return true;
}

CancelResult OrderBook::cancel(OrderId id) {
    OrderNode* node = by_id_.take(id);
    if (!node) return CancelResult::OrderNotFound;

    Levels& levels = node->order.side == Side::Buy ? bids_ : asks_;
    size_t i = locate(levels, node->order.side, node->order.price) - 1;
    PriceLevel& level = levels[i].second;
    level.total_quantity -= node->order.remaining();
    level.order_count--;
    level.orders.erase(node);
    if (level.order_count == 0) levels.erase(levels.begin() + std::ptrdiff_t(i));
    pool_.release(node);
    return CancelResult::Success;
}

CancelResult OrderBook::reduce(OrderId id, Quantity quantity) {
    OrderNode* node = by_id_.find(id);
    if (!node) return CancelResult::OrderNotFound;
    if (quantity >= node->order.remaining()) return cancel(id);

    Levels& levels = node->order.side == Side::Buy ? bids_ : asks_;
    node->order.quantity -= quantity;
    levels[locate(levels, node->order.side, node->order.price) - 1].second.total_quantity -= quantity;
    return CancelResult::Success;
}

const Order* OrderBook::find(OrderId id) const noexcept {
    const OrderNode* node = by_id_.find(id);
    return node ? &node->order : nullptr;
}

void OrderBook::reserve(size_t orders, size_t levels_per_side) {
    pool_.reserve(orders);
    by_id_.reserve(orders);
    bids_.reserve(levels_per_side);
    asks_.reserve(levels_per_side);
}

const PriceLevel* OrderBook::best_bid() const noexcept {
    if (bids_.empty()) return nullptr;
    return &bids_.back().second;
}

const PriceLevel* OrderBook::best_ask() const noexcept {
    if (asks_.empty()) return nullptr;
    return &asks_.back().second;
}

PriceLevel* OrderBook::best_bid() noexcept {
    if (bids_.empty()) return nullptr;
    return &bids_.back().second;
}

PriceLevel* OrderBook::best_ask() noexcept {
    if (asks_.empty()) return nullptr;
    return &asks_.back().second;
}

Price OrderBook::spread() const noexcept {
    auto* bid = best_bid();
    auto* ask = best_ask();
    if (!bid || !ask) return 0;
    return ask->price - bid->price;
}

size_t OrderBook::bid_depth() const noexcept { return bids_.size(); }
size_t OrderBook::ask_depth() const noexcept { return asks_.size(); }

namespace {

std::vector<LevelView> snapshot(const OrderBook::Levels& levels, size_t max_levels) {
    std::vector<LevelView> out;
    out.reserve(std::min(max_levels, levels.size()));
    for (auto it = levels.crbegin(); it != levels.crend() && out.size() < max_levels; ++it)
        out.push_back({it->first, it->second.total_quantity, it->second.order_count});
    return out;
}

} // namespace

std::vector<LevelView> OrderBook::l2_bids(size_t max_levels) const {
    return snapshot(bids_, max_levels);
}

std::vector<LevelView> OrderBook::l2_asks(size_t max_levels) const {
    return snapshot(asks_, max_levels);
}

} // namespace exsim
