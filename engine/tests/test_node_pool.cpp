#include "id_map.hpp"
#include "node_pool.hpp"
#include <gtest/gtest.h>
#include <random>
#include <set>
#include <unordered_map>

using namespace exsim;

namespace {
struct Item {
    int value = 0;
    Item* next = nullptr;
};
} // namespace

TEST(NodePoolTest, ReusesTheLastReleasedSlot) {
    NodePool<Item, 4> pool;
    Item* a = pool.allocate();
    pool.release(a);
    EXPECT_EQ(pool.allocate(), a);
    EXPECT_EQ(pool.size(), 1u);
}

TEST(NodePoolTest, SlotsKeepTheirAddressAndValueAsItGrows) {
    NodePool<Item, 4> pool;
    std::vector<Item*> items;
    for (int i = 0; i < 100; ++i) {
        items.push_back(pool.allocate());
        items.back()->value = i;
    }
    EXPECT_EQ(std::set<Item*>(items.begin(), items.end()).size(), 100u);
    for (int i = 0; i < 100; ++i) EXPECT_EQ(items[size_t(i)]->value, i);
}

TEST(NodePoolTest, ReserveMeansNoGrowthLater) {
    NodePool<Item, 4> pool;
    pool.reserve(10);
    size_t capacity = pool.capacity();
    EXPECT_GE(capacity, 10u);
    for (int i = 0; i < 10; ++i) (void)pool.allocate();
    EXPECT_EQ(pool.capacity(), capacity);
}

// Random puts and takes, against std::unordered_map. A small id range forces
// long probe runs, which is where shifting entries back can go wrong.
TEST(IdMapTest, AgreesWithUnorderedMap) {
    std::mt19937_64 rng(7);
    for (uint64_t range : {40ull, 1000ull, ~0ull}) {
        IdMap<Item> map;
        std::unordered_map<OrderId, Item*> truth;
        std::vector<Item> items(64);
        for (int step = 0; step < 100000; ++step) {
            OrderId id = range == ~0ull ? rng() % 500 * 0x10000000000ull : rng() % range;
            if (rng() % 2) {
                Item* v = &items[rng() % items.size()];
                map.put(id, v);
                truth[id] = v;
            } else {
                auto it = truth.find(id);
                ASSERT_EQ(map.take(id), it == truth.end() ? nullptr : it->second);
                if (it != truth.end()) truth.erase(it);
            }
            ASSERT_EQ(map.size(), truth.size());
            OrderId probe = range == ~0ull ? rng() % 500 * 0x10000000000ull : rng() % range;
            auto it = truth.find(probe);
            ASSERT_EQ(map.find(probe), it == truth.end() ? nullptr : it->second);
        }
        for (auto& [id, v] : truth) ASSERT_EQ(map.find(id), v);
    }
}
