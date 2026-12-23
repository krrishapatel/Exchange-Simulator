// Random order flow through the engine and through the plainest model of a
// price-time book there is: one list of orders, searched from the start every
// time. They must trade the same orders and hold the same book after each step.
#include "matching_engine.hpp"
#include <algorithm>
#include <gtest/gtest.h>
#include <map>
#include <random>

using namespace exsim;

namespace {

struct Plain {
    struct Resting { OrderId id; Side side; Price price; Quantity left; };
    std::vector<Resting> orders;  // oldest first

    // The best-priced, then oldest, order that `side` at `price` could trade with.
    auto best(Side side, Price price, bool any_price) {
        auto pick = orders.end();
        for (auto it = orders.begin(); it != orders.end(); ++it) {
            if (it->side == side) continue;
            bool ok = any_price || (side == Side::Buy ? it->price <= price : it->price >= price);
            bool better = pick == orders.end() || (side == Side::Buy ? it->price < pick->price : it->price > pick->price);
            if (ok && better) pick = it;
        }
        return pick;
    }

    std::vector<Fill> submit(const Order& o) {
        std::vector<Fill> fills;
        const bool market = o.type == OrderType::Market;
        Quantity left = o.quantity;
        if (o.tif == TimeInForce::FOK && !market) {
            uint64_t available = 0;
            for (auto& r : orders)
                if (r.side != o.side && (o.side == Side::Buy ? r.price <= o.price : r.price >= o.price)) available += r.left;
            if (available < left) return fills;
        }
        while (left > 0) {
            auto it = best(o.side, o.price, market);
            if (it == orders.end()) break;
            Fill f{};
            f.maker_order_id = it->id;
            f.price = it->price;
            f.quantity = std::min(left, it->left);
            fills.push_back(f);
            left -= f.quantity;
            it->left -= f.quantity;
            if (it->left == 0) orders.erase(it);
        }
        if (left > 0 && !market && o.tif == TimeInForce::GTC) orders.push_back({o.id, o.side, o.price, left});
        return fills;
    }

    auto find(OrderId id) {
        return std::find_if(orders.begin(), orders.end(), [&](auto& r) { return r.id == id; });
    }
};

void expect_same_book(const Plain& plain, const OrderBook& book) {
    std::map<Price, LevelView> bids, asks;
    for (auto& r : plain.orders) {
        auto& l = (r.side == Side::Buy ? bids : asks)[r.price];
        l.price = r.price;
        l.total_quantity += r.left;
        l.order_count++;
    }
    auto same = [](const std::vector<LevelView>& got, auto from, auto to) {
        for (const LevelView& g : got) {
            ASSERT_NE(from, to);
            ASSERT_EQ(g.price, from->second.price);
            ASSERT_EQ(g.total_quantity, from->second.total_quantity);
            ASSERT_EQ(g.order_count, from->second.order_count);
            ++from;
        }
        ASSERT_EQ(from, to);
    };
    same(book.l2_bids(1000), bids.rbegin(), bids.rend());
    same(book.l2_asks(1000), asks.begin(), asks.end());
}

} // namespace

TEST(BookFuzzTest, AgreesWithThePlainestPossibleBook) {
    for (uint32_t seed = 0; seed < 40; ++seed) {
        std::mt19937 rng(seed);
        const int spread = seed % 2 ? 6 : 60;  // few crowded levels, or many thin ones
        MatchingEngine engine;
        Plain plain;
        std::vector<Fill> fills;
        OrderId next = 1;
        for (int step = 0; step < 3000; ++step) {
            OrderId old = next > 1 ? 1 + rng() % (next - 1) : 0;
            auto it = plain.find(old);
            switch (rng() % 10) {
                case 0: case 1: case 2: {
                    ASSERT_EQ(engine.cancel(old) == CancelResult::Success, it != plain.orders.end());
                    if (it != plain.orders.end()) plain.orders.erase(it);
                    break;
                }
                case 3: {
                    Quantity q = 1 + rng() % 80;
                    ASSERT_EQ(engine.reduce(old, q) == CancelResult::Success, it != plain.orders.end());
                    if (it != plain.orders.end()) {
                        if (q >= it->left) plain.orders.erase(it);
                        else it->left -= q;
                    }
                    break;
                }
                default: {
                    Order o{};
                    o.id = next++;
                    o.side = rng() % 2 ? Side::Buy : Side::Sell;
                    o.price = 1000 + int(rng() % unsigned(spread)) - (o.side == Side::Buy ? spread * 3 / 4 : spread / 4);
                    o.quantity = 1 + rng() % 100;
                    o.type = rng() % 12 == 0 ? OrderType::Market : OrderType::Limit;
                    o.tif = rng() % 8 == 0 ? TimeInForce::IOC : rng() % 8 == 0 ? TimeInForce::FOK : TimeInForce::GTC;
                    o.timestamp = Timestamp(step);
                    auto want = plain.submit(o);
                    engine.submit(o, fills);
                    ASSERT_EQ(fills.size(), want.size()) << "seed " << seed << " step " << step;
                    for (size_t i = 0; i < want.size(); ++i) {
                        ASSERT_EQ(fills[i].maker_order_id, want[i].maker_order_id);
                        ASSERT_EQ(fills[i].price, want[i].price);
                        ASSERT_EQ(fills[i].quantity, want[i].quantity);
                    }
                }
            }
            ASSERT_NO_FATAL_FAILURE(expect_same_book(plain, engine.book())) << "seed " << seed << " step " << step;
        }
    }
}
