// engine/src/matching_engine.cpp
#include "matching_engine.hpp"
#include <algorithm>
#include <set>
#include <cmath>

namespace exsim {

std::vector<Fill> MatchingEngine::submit(Order& order) {
    std::vector<Fill> fills;
    submit(order, fills);
    return fills;
}

void MatchingEngine::submit(Order& order, std::vector<Fill>& fills) {
    fills.clear();
    current_ts_ = order.timestamp;

    // In PreOpen phase, accept orders without matching
    if (phase_ == Phase::PreOpen) {
        add_to_book_no_match(order);
        return;
    }

    switch (order.type) {
        case OrderType::Limit: {
            match_limit(order, fills);
            if (!fills.empty()) {
                last_trade_price_ = fills.back().price;
                check_stop_triggers(last_trade_price_, fills);
                reprice_pegged_orders(fills);
            }
            return;
        }
        case OrderType::Market: {
            match_against_book(order, fills);  // never rests on the book
            if (!fills.empty()) {
                last_trade_price_ = fills.back().price;
                check_stop_triggers(last_trade_price_, fills);
                reprice_pegged_orders(fills);
            }
            return;
        }
        case OrderType::Stop:
        case OrderType::StopLimit:
            // Stop orders don't match immediately; store them dormant
            stop_orders_.push_back(order);
            return;
        case OrderType::Pegged: {
            // Calculate initial price based on current best bid/ask + offset
            Price ref_price = 0;
            if (order.side == Side::Buy) {
                const auto* best = book_.best_bid();
                if (!best) {
                    // No reference price available; reject the order
                    return;
                }
                ref_price = best->price - order.peg_offset;
                // Cap: pegged buy cannot cross the spread
                const auto* ask = book_.best_ask();
                if (ask && ref_price >= ask->price) {
                    ref_price = ask->price - 1;
                }
            } else {
                const auto* best = book_.best_ask();
                if (!best) {
                    // No reference price available; reject the order
                    return;
                }
                ref_price = best->price + order.peg_offset;
                // Cap: pegged sell cannot cross the spread
                const auto* bid = book_.best_bid();
                if (bid && ref_price <= bid->price) {
                    ref_price = bid->price + 1;
                }
            }
            // Store the pegged order metadata for repricing
            pegged_orders_.push_back(order);
            // Place as a limit order on the book
            Order limit_order = order;
            limit_order.price = ref_price;
            limit_order.type = OrderType::Limit;
            limit_order.tif = TimeInForce::GTC;
            book_.add(limit_order);
            return;
        }
    }
}

CancelResult MatchingEngine::cancel(OrderId id) {
    return book_.cancel(id);
}

CancelResult MatchingEngine::reduce(OrderId id, Quantity quantity) {
    return book_.reduce(id, quantity);
}

void MatchingEngine::match_limit(Order& order, std::vector<Fill>& fills) {
    // FOK: reject entirely if full quantity is not available
    if (order.tif == TimeInForce::FOK) {
        Quantity available = available_quantity(order);
        if (available < order.quantity) {
            return;
        }
    }

    match_against_book(order, fills);

    // Rest remaining quantity on the book (GTC orders only)
    if (order.remaining() > 0 && order.tif == TimeInForce::GTC) {
        if (order.is_iceberg()) {
            // For iceberg orders resting on the book, split into visible slice + hidden
            add_iceberg_to_book(order);
        } else {
            book_.add(order);
        }
    }
    // IOC/FOK: remaining quantity is discarded (no rest on book)
}

void MatchingEngine::match_against_book(Order& order, std::vector<Fill>& fills) {
    const bool buying = order.side == Side::Buy;
    while (order.remaining() > 0) {
        // Look the best level up again for every fill: the last one may have
        // emptied it, and the next level can be worse than the limit price.
        PriceLevel* best = buying ? book_.best_ask() : book_.best_bid();
        if (!best) break;
        if (order.type == OrderType::Limit && (buying ? best->price > order.price : best->price < order.price)) break;

        Order& maker = best->orders.front().order;
        const Quantity quantity = std::min(order.remaining(), maker.remaining());

        Fill fill{};
        fill.maker_order_id = maker.id;
        fill.taker_order_id = order.id;
        fill.price = maker.price;
        fill.quantity = quantity;
        fill.aggressor_side = order.side;
        fill.timestamp = current_ts_;
        fills.push_back(fill);

        order.filled_quantity += quantity;
        maker.filled_quantity += quantity;
        best->total_quantity -= quantity;

        if (maker.is_filled()) {
            // An iceberg's next slice goes to the back of the queue.
            const bool more_hidden = maker.hidden_quantity > 0;
            Order refill{};
            if (more_hidden) refill = make_iceberg_refill(maker);
            book_.cancel(maker.id);
            if (more_hidden) add_iceberg_to_book(refill);
        }
    }
}

void MatchingEngine::add_iceberg_to_book(Order& order) {
    // Only show the visible slice on the book
    Quantity total_remaining = order.remaining();
    Quantity visible_slice = std::min(order.visible_quantity, total_remaining);
    Quantity hidden = total_remaining - visible_slice;

    Order book_order = order;
    book_order.quantity = visible_slice;
    book_order.filled_quantity = 0;
    book_order.hidden_quantity = hidden;
    book_order.timestamp = current_ts_++;  // New timestamp for queue priority

    book_.add(book_order);
}

Order MatchingEngine::make_iceberg_refill(const Order& filled_maker) {
    // Create a new order representing the next visible slice of the iceberg
    Order refill{};
    refill.id = filled_maker.id;  // Same order ID
    refill.side = filled_maker.side;
    refill.price = filled_maker.price;
    refill.type = filled_maker.type;
    refill.tif = filled_maker.tif;
    refill.visible_quantity = filled_maker.visible_quantity;
    // The total remaining is the hidden_quantity
    refill.quantity = filled_maker.hidden_quantity;
    refill.filled_quantity = 0;
    refill.hidden_quantity = 0;  // Will be recalculated in add_iceberg_to_book
    refill.timestamp = current_ts_;
    return refill;
}

Quantity MatchingEngine::available_quantity(const Order& order) const noexcept {
    Quantity available = 0;
    if (order.side == Side::Buy) {
        for (auto it = book_.asks_begin(); it != book_.asks_end(); ++it) {
            if (order.type == OrderType::Limit && it->first > order.price) break;
            available += it->second.total_quantity;
            if (available >= order.quantity) return available;
        }
    } else {
        for (auto it = book_.bids_begin(); it != book_.bids_end(); ++it) {
            if (order.type == OrderType::Limit && it->first < order.price) break;
            available += it->second.total_quantity;
            if (available >= order.quantity) return available;
        }
    }
    return available;
}

void MatchingEngine::reprice_pegged_orders(std::vector<Fill>& fills) {
    if (pegged_orders_.empty()) return;

    for (auto it = pegged_orders_.begin(); it != pegged_orders_.end(); ) {
        // Cancel the existing limit order from the book
        book_.cancel(it->id);

        // Calculate new price
        Price new_price = 0;
        bool has_reference = false;

        if (it->side == Side::Buy) {
            const auto* best = book_.best_bid();
            if (best) {
                has_reference = true;
                new_price = best->price - it->peg_offset;
                // Cap: cannot cross spread
                const auto* ask = book_.best_ask();
                if (ask && new_price >= ask->price) {
                    new_price = ask->price - 1;
                }
            }
        } else {
            const auto* best = book_.best_ask();
            if (best) {
                has_reference = true;
                new_price = best->price + it->peg_offset;
                // Cap: cannot cross spread
                const auto* bid = book_.best_bid();
                if (bid && new_price <= bid->price) {
                    new_price = bid->price + 1;
                }
            }
        }

        if (!has_reference) {
            // No reference price; keep pegged order dormant (don't place on book)
            ++it;
            continue;
        }

        // Re-add to book at new price
        Order limit_order = *it;
        limit_order.price = new_price;
        limit_order.type = OrderType::Limit;
        limit_order.tif = TimeInForce::GTC;
        limit_order.timestamp = current_ts_;
        book_.add(limit_order);
        ++it;
    }
}

void MatchingEngine::check_stop_triggers(Price last_trade_price, std::vector<Fill>& fills) {
    // Iterate and trigger stops. Handle cascading: a triggered stop may produce
    // fills that trigger additional stops, so we loop until no more triggers fire.
    bool triggered_any = true;
    while (triggered_any) {
        triggered_any = false;
        for (auto it = stop_orders_.begin(); it != stop_orders_.end(); ) {
            bool should_trigger = false;

            if (it->side == Side::Buy) {
                // Stop buy triggers when last trade price >= stop_price (market rising)
                should_trigger = (last_trade_price >= it->stop_price);
            } else {
                // Stop sell triggers when last trade price <= stop_price (market falling)
                should_trigger = (last_trade_price <= it->stop_price);
            }

            if (should_trigger) {
                // Convert to market order and submit
                Order triggered = *it;
                triggered.type = OrderType::Market;
                triggered.price = 0;
                triggered.stop_price = 0;
                it = stop_orders_.erase(it);

                const size_t before = fills.size();
                match_against_book(triggered, fills);
                if (fills.size() > before) {
                    last_trade_price = fills.back().price;
                    last_trade_price_ = last_trade_price;
                    triggered_any = true;  // Restart scan for cascading triggers
                    break;  // Restart the for-loop since vector was modified
                }
            } else {
                ++it;
            }
        }
    }
}

void MatchingEngine::add_to_book_no_match(Order& order) {
    // In PreOpen, just add to book directly — no matching even if crossing
    // Stop orders are still stored separately (they need trigger logic)
    if (order.type == OrderType::Stop || order.type == OrderType::StopLimit) {
        stop_orders_.push_back(order);
        return;
    }
    // Market orders in PreOpen are rejected (no price reference)
    if (order.type == OrderType::Market) {
        return;
    }
    // Limit (and iceberg/pegged treated as limit) orders go directly on the book
    if (order.is_iceberg()) {
        add_iceberg_to_book(order);
    } else {
        book_.add(order);
    }
}

std::vector<Fill> MatchingEngine::uncross() {
    std::vector<Fill> fills;

    // Collect all candidate prices from both sides of the book
    std::set<Price> candidate_prices;
    for (auto it = book_.bids_begin(); it != book_.bids_end(); ++it) {
        candidate_prices.insert(it->first);
    }
    for (auto it = book_.asks_begin(); it != book_.asks_end(); ++it) {
        candidate_prices.insert(it->first);
    }

    if (candidate_prices.empty()) {
        phase_ = Phase::Continuous;
        return fills;
    }

    // For each candidate price, calculate executable volume
    Price best_price = 0;
    Quantity max_volume = 0;
    Quantity min_imbalance = UINT32_MAX;

    for (Price p : candidate_prices) {
        // Buy volume at P = sum of all buy orders with price >= P
        Quantity buy_vol = 0;
        for (auto it = book_.bids_begin(); it != book_.bids_end(); ++it) {
            if (it->first >= p) {
                buy_vol += it->second.total_quantity;
            } else {
                break; // bids are sorted high to low
            }
        }

        // Sell volume at P = sum of all sell orders with price <= P
        Quantity sell_vol = 0;
        for (auto it = book_.asks_begin(); it != book_.asks_end(); ++it) {
            if (it->first <= p) {
                sell_vol += it->second.total_quantity;
            } else {
                break; // asks are sorted low to high
            }
        }

        Quantity exec_vol = std::min(buy_vol, sell_vol);
        Quantity imbalance = (buy_vol > sell_vol) ? (buy_vol - sell_vol) : (sell_vol - buy_vol);

        if (exec_vol > max_volume ||
            (exec_vol == max_volume && imbalance < min_imbalance)) {
            max_volume = exec_vol;
            min_imbalance = imbalance;
            best_price = p;
        }
    }

    if (max_volume == 0) {
        phase_ = Phase::Continuous;
        return fills;
    }

    // Execute all crossing orders at the equilibrium price
    // Match buy orders (highest first) against sell orders (lowest first) at best_price
    Quantity remaining_volume = max_volume;

    while (remaining_volume > 0) {
        auto* best_bid = book_.best_bid();
        auto* best_ask = book_.best_ask();
        if (!best_bid || !best_ask) break;
        if (best_bid->price < best_price || best_ask->price > best_price) break;

        // Get orders at these levels
        if (best_bid->orders.empty() || best_ask->orders.empty()) break;

        auto& buy_node = best_bid->orders.front();
        auto& sell_node = best_ask->orders.front();
        Order& buyer = buy_node.order;
        Order& seller = sell_node.order;

        Quantity fill_qty = std::min({buyer.remaining(), seller.remaining(), remaining_volume});

        Fill fill{};
        fill.maker_order_id = buyer.id;   // In auction, both are "makers"
        fill.taker_order_id = seller.id;
        fill.price = best_price;
        fill.quantity = fill_qty;
        fill.aggressor_side = Side::Buy;  // Convention for auction
        fill.timestamp = current_ts_;
        fills.push_back(fill);

        remaining_volume -= fill_qty;
        buyer.filled_quantity += fill_qty;
        seller.filled_quantity += fill_qty;
        best_bid->total_quantity -= fill_qty;
        best_ask->total_quantity -= fill_qty;

        if (buyer.is_filled()) {
            book_.cancel(buyer.id);
        }
        if (seller.is_filled()) {
            book_.cancel(seller.id);
        }
    }

    if (!fills.empty()) {
        last_trade_price_ = best_price;
    }

    phase_ = Phase::Continuous;
    return fills;
}

} // namespace exsim
