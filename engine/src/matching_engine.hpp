// engine/src/matching_engine.hpp
#pragma once

#include "order_book.hpp"
#include "types.hpp"
#include <vector>

namespace exsim {

class MatchingEngine {
public:
    MatchingEngine() = default;

    std::vector<Fill> submit(Order& order);

    // The same, writing the fills into a buffer the caller keeps between calls
    // (it is cleared first). With the book reserved and the buffer grown, limit,
    // market and iceberg orders then run without allocating.
    void submit(Order& order, std::vector<Fill>& fills);

    void reserve(size_t orders, size_t levels_per_side) { book_.reserve(orders, levels_per_side); }
    CancelResult cancel(OrderId id);
    CancelResult reduce(OrderId id, Quantity quantity);  // partial cancel, keeps queue priority

    // Auction phase control
    void set_phase(Phase phase) noexcept { phase_ = phase; }
    [[nodiscard]] Phase phase() const noexcept { return phase_; }

    // Uncross: find equilibrium price and execute at single price, then switch to Continuous
    std::vector<Fill> uncross();

    [[nodiscard]] const OrderBook& book() const noexcept { return book_; }
    [[nodiscard]] size_t stop_order_count() const noexcept { return stop_orders_.size(); }
    [[nodiscard]] size_t pegged_order_count() const noexcept { return pegged_orders_.size(); }

private:
    // These append to `fills`.
    void match_limit(Order& order, std::vector<Fill>& fills);
    void match_against_book(Order& order, std::vector<Fill>& fills);

    // Iceberg support
    void add_iceberg_to_book(Order& order);
    Order make_iceberg_refill(const Order& filled_maker);

    // Stop order support
    void check_stop_triggers(Price last_trade_price, std::vector<Fill>& fills);

    // Pegged order support
    void reprice_pegged_orders(std::vector<Fill>& fills);

    // FOK pre-check: how much liquidity is available at order's price or better
    [[nodiscard]] Quantity available_quantity(const Order& order) const noexcept;

    // PreOpen: just add to book without matching
    void add_to_book_no_match(Order& order);

    OrderBook book_;
    std::vector<Order> stop_orders_;   // Dormant stop orders awaiting trigger
    std::vector<Order> pegged_orders_; // Pegged orders tracking best bid/ask
    Phase phase_ = Phase::Continuous;  // Default to continuous trading
    Timestamp current_ts_ = 0;
    Price last_trade_price_ = 0;       // Most recent trade price
};

} // namespace exsim
