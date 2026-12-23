// Counts every heap allocation in the process, to hold the engine to its claim
// that a reserved book does not allocate.
#include "matching_engine.hpp"
#include <cstdlib>
#include <gtest/gtest.h>
#include <new>
#include <random>

static size_t g_allocations = 0;
void* operator new(size_t n) {
    ++g_allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

using namespace exsim;

TEST(NoAllocTest, AReservedEngineDoesNotAllocate) {
    MatchingEngine engine;
    engine.reserve(20000, 256);
    std::vector<Fill> fills;
    fills.reserve(4096);
    std::mt19937 rng(1);
    OrderId next = 1;
    size_t trades = 0, before = g_allocations;
    for (int i = 0; i < 20000; ++i) {
        Order o{};
        o.id = next++;
        o.side = rng() % 2 ? Side::Buy : Side::Sell;
        o.price = 1000 + int(rng() % 50) - (o.side == Side::Buy ? 35 : 15);
        o.quantity = 1 + rng() % 100;
        o.visible_quantity = rng() % 10 == 0 ? 5 : 0;  // some icebergs
        o.type = rng() % 20 == 0 ? OrderType::Market : OrderType::Limit;
        o.tif = rng() % 5 == 0 ? TimeInForce::IOC : TimeInForce::GTC;
        engine.submit(o, fills);
        trades += fills.size();
        engine.cancel(1 + rng() % next);
        engine.reduce(1 + rng() % next, 3);
    }
    EXPECT_EQ(g_allocations - before, 0u);
    EXPECT_GT(trades, 1000u);
}
