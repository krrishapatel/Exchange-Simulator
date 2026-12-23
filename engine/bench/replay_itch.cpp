// Replay a full day of Nasdaq TotalView-ITCH 5.0 through the matching engine.
//
//   gzip -dc 20190730.BX_ITCH_50.gz | ./replay_itch latency
//   gzip -dc 20190730.BX_ITCH_50.gz | ./replay_itch throughput
//
// ITCH is the exchange's own feed: every displayed order added, cancelled,
// replaced or executed, for every symbol, in order. Each symbol gets its own
// engine.
//
// Correctness. When ITCH says a resting order was executed, the replay sends
// the engine a marketable order for that many shares and lets the engine pick
// who trades. Price-time priority should pick the order the exchange picked.
// An untimed copy of the market checks this first. Where the exchange did
// something the displayed book cannot explain, the event is counted and applied
// directly, so one difference cannot spread to later events.
//
// Latency. The day is cut into chunks. Each chunk is parsed and checked first,
// then replayed with a timer around every engine call, so parsing is never timed.

#include "matching_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace exsim;

namespace {

enum class Kind : uint8_t { Add, Execute, Reduce, Cancel, Replace, Count };
constexpr const char* kNames[] = {"add", "execute", "partial cancel", "cancel", "replace"};

struct Event {
    OrderId id;       // the order the message is about
    OrderId new_id;   // Replace: the new order. Execute: id for the aggressor
    Timestamp ts;
    int32_t price;    // Add/Replace: limit price. Execute: the resting order's price
    Quantity quantity;
    uint16_t symbol;
    Kind kind;
    Side side;        // side of the resting order
    bool direct;      // apply without matching (see the note at the top)
};

uint16_t be16(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }
uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
uint64_t be48(const uint8_t* p) { return uint64_t(be16(p)) << 32 | be32(p + 2); }
uint64_t be64(const uint8_t* p) { return uint64_t(be32(p)) << 32 | be32(p + 4); }

inline uint64_t now_ticks() {
#if defined(__aarch64__)
    uint64_t v;
    asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));  // isb: do not start early
    return v;
#else
    return uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

double ns_per_tick() {
#if defined(__aarch64__)
    uint64_t f;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return 1e9 / double(f);
#else
    return 1.0;
#endif
}

// What is resting, kept by the parser so every event carries its side and price.
struct Resting {
    int32_t price;
    Quantity quantity;
    uint16_t symbol;
    Side side;
};

using Market = std::vector<std::unique_ptr<MatchingEngine>>;

MatchingEngine& engine_for(Market& m, uint16_t symbol) {
    if (!m[symbol]) m[symbol] = std::make_unique<MatchingEngine>();
    return *m[symbol];
}

Order limit(OrderId id, Side side, int32_t price, Quantity quantity, TimeInForce tif, Timestamp ts) {
    Order o{};
    o.id = id;
    o.side = side;
    o.price = price;
    o.quantity = quantity;
    o.type = OrderType::Limit;
    o.tif = tif;
    o.timestamp = ts;
    return o;
}

Side opposite(Side s) { return s == Side::Buy ? Side::Sell : Side::Buy; }

// Every engine call the replay makes. Trades go into `fills`, which is reused.
void apply(MatchingEngine& e, const Event& ev, std::vector<Fill>& fills) {
    switch (ev.kind) {
        case Kind::Replace:
            e.cancel(ev.id);
            [[fallthrough]];
        case Kind::Add: {
            Order o = limit(ev.kind == Kind::Add ? ev.id : ev.new_id, ev.side, ev.price, ev.quantity,
                            TimeInForce::GTC, ev.ts);
            if (!ev.direct) return e.submit(o, fills);
            e.set_phase(Phase::PreOpen);
            e.submit(o, fills);
            e.set_phase(Phase::Continuous);
            return;
        }
        case Kind::Execute: {
            if (ev.direct) {
                e.reduce(ev.id, ev.quantity);
                return;
            }
            Order o = limit(ev.new_id, opposite(ev.side), ev.price, ev.quantity, TimeInForce::IOC, ev.ts);
            return e.submit(o, fills);
        }
        case Kind::Reduce: e.reduce(ev.id, ev.quantity); return;
        case Kind::Cancel: e.cancel(ev.id); return;
        case Kind::Count: return;
    }
}

bool crosses(const OrderBook& b, Side side, Price price) {
    if (side == Side::Buy) return b.best_ask() && b.best_ask()->price <= price;
    return b.best_bid() && b.best_bid()->price >= price;
}

struct Histogram {
    static constexpr size_t kMax = 1 << 20;
    std::vector<uint32_t> bins = std::vector<uint32_t>(kMax);
    uint64_t count = 0, max = 0;
    void add(uint64_t v) {
        bins[std::min<uint64_t>(v, kMax - 1)]++;
        count++;
        max = std::max(max, v);
    }
    void merge(const Histogram& o) {
        for (size_t i = 0; i < kMax; i++) bins[i] += o.bins[i];
        count += o.count;
        max = std::max(max, o.max);
    }
    double at(double q) const {
        uint64_t want = std::max<uint64_t>(1, uint64_t(q * double(count) + 0.5)), seen = 0;
        for (size_t i = 0; i < kMax; i++)
            if ((seen += bins[i]) >= want) return double(i);
        return double(max);
    }
};

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode != "latency" && mode != "throughput") {
        std::fprintf(stderr, "usage: gzip -dc FILE.gz | replay_itch latency|throughput [max_events]\n");
        return 2;
    }
    const bool latency = mode == "latency";
    const uint64_t max_events = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : ~0ull;
    constexpr size_t kChunk = 1 << 20;

    std::unordered_map<OrderId, Resting> resting;
    resting.reserve(1 << 22);
    Market checked(65536), timed(65536);
    std::vector<Event> events;
    events.reserve(kChunk);
    std::vector<Fill> fills;
    fills.reserve(64);
    std::vector<Histogram> hist{size_t(Kind::Count)};

    uint64_t total = 0, messages = 0, executions = 0, same_order = 0, direct_exec = 0, other_price = 0, crossed = 0;
    uint64_t shares = 0, peak_resting = 0, ticks = 0;
    OrderId aggressor = 1ull << 63;  // ids ITCH never uses

    auto run_chunk = [&] {
        for (Event& ev : events) {  // check, untimed
            MatchingEngine& e = engine_for(checked, ev.symbol);
            if (ev.kind == Kind::Execute && !ev.direct) {
                executions++;
                const PriceLevel* best = ev.side == Side::Buy ? e.book().best_bid() : e.book().best_ask();
                const Order* first = best && !best->orders.empty() ? &best->orders.front().order : nullptr;
                ev.direct = !(first && first->id == ev.id && first->remaining() >= ev.quantity);
                if (ev.direct) direct_exec++;
                apply(e, ev, fills);
                if (!ev.direct && fills.size() == 1 && fills[0].maker_order_id == ev.id &&
                    fills[0].quantity == ev.quantity && fills[0].price == ev.price)
                    same_order++;
                continue;
            }
            if (ev.kind == Kind::Add || ev.kind == Kind::Replace) {
                ev.direct = crosses(e.book(), ev.side, ev.price);
                crossed += ev.direct;
            }
            apply(e, ev, fills);
        }
        for (const Event& ev : events) engine_for(timed, ev.symbol);  // set-up is not timed
        if (latency) {
            for (const Event& ev : events) {
                MatchingEngine& e = *timed[ev.symbol];
                uint64_t t0 = now_ticks();
                apply(e, ev, fills);
                uint64_t t1 = now_ticks();
                hist[size_t(ev.kind)].add(t1 - t0);
            }
        } else {
            uint64_t t0 = now_ticks();
            for (const Event& ev : events) apply(*timed[ev.symbol], ev, fills);
            ticks += now_ticks() - t0;
        }
        events.clear();
    };

    uint8_t len[2], m[256];
    static char buffer[1 << 20];
    std::setvbuf(stdin, buffer, _IOFBF, sizeof buffer);
    while (total < max_events && std::fread(len, 1, 2, stdin) == 2) {
        size_t n = be16(len);
        if (n == 0) break;  // end of session
        if (n > sizeof m || std::fread(m, 1, n, stdin) != n) {
            std::fprintf(stderr, "bad or truncated message\n");
            return 1;
        }
        messages++;
        Event ev{};
        ev.symbol = be16(m + 1);
        ev.ts = be48(m + 5);
        const char type = char(m[0]);
        if (!std::strchr("AFECXDU", type)) continue;
        ev.id = be64(m + 11);
        if (type == 'A' || type == 'F') {
            ev.kind = Kind::Add;
            ev.side = m[19] == 'B' ? Side::Buy : Side::Sell;
            ev.quantity = be32(m + 20);
            ev.price = int32_t(be32(m + 32));
            resting[ev.id] = {ev.price, ev.quantity, ev.symbol, ev.side};
        } else {
            auto it = resting.find(ev.id);
            if (it == resting.end()) {
                std::fprintf(stderr, "message for an unknown order\n");
                return 1;
            }
            Resting& r = it->second;
            ev.side = r.side;
            ev.price = r.price;
            if (type == 'D') {
                ev.kind = Kind::Cancel;
                resting.erase(it);
            } else if (type == 'U') {
                ev.kind = Kind::Replace;
                ev.new_id = be64(m + 19);
                ev.quantity = be32(m + 27);
                ev.price = int32_t(be32(m + 31));
                Resting next{ev.price, ev.quantity, ev.symbol, r.side};
                resting.erase(it);
                resting[ev.new_id] = next;
            } else {
                ev.quantity = be32(m + 19);
                ev.kind = type == 'X' ? Kind::Reduce : Kind::Execute;
                if (type != 'X') {
                    shares += ev.quantity;
                    ev.new_id = aggressor++;
                }
                if (type == 'C') {  // executed away from its displayed price
                    ev.direct = true;
                    other_price++;
                }
                r.quantity -= ev.quantity;
                if (r.quantity == 0) resting.erase(it);
            }
        }
        peak_resting = std::max<uint64_t>(peak_resting, resting.size());
        events.push_back(ev);
        total++;
        if (events.size() == kChunk) run_chunk();
    }
    run_chunk();

    // Both markets must end with exactly the orders the feed says are resting.
    uint64_t wrong = 0;
    for (const Market* mk : {&checked, &timed})
        for (const auto& [id, r] : resting) {
            const auto& e = (*mk)[r.symbol];
            const Order* o = e ? e->book().find(id) : nullptr;
            if (!o || o->remaining() != r.quantity || o->price != r.price || o->side != r.side) wrong++;
        }

    uint64_t symbols = 0;
    for (const auto& e : timed) symbols += e != nullptr;
    std::printf("messages read              %llu\n", (unsigned long long)messages);
    std::printf("order events replayed      %llu across %llu symbols\n", (unsigned long long)total, (unsigned long long)symbols);
    std::printf("peak resting orders        %llu\n", (unsigned long long)peak_resting);
    std::printf("executions                 %llu (%llu shares)\n", (unsigned long long)(executions + other_price), (unsigned long long)shares);
    std::printf("  matched the same order   %llu of %llu\n", (unsigned long long)same_order, (unsigned long long)executions);
    std::printf("  applied directly         %llu\n", (unsigned long long)direct_exec);
    std::printf("  away from display price  %llu (applied directly)\n", (unsigned long long)other_price);
    std::printf("adds that crossed the book %llu (rested without matching)\n", (unsigned long long)crossed);
    std::printf("resting at the end         %zu, wrong in either market: %llu\n", resting.size(), (unsigned long long)wrong);

    const double ns = ns_per_tick();
    if (latency) {
        uint64_t step = ~0ull; // the smallest difference the clock can show
        for (int i = 0; i < 100000; i++) {
            uint64_t a = now_ticks(), b = now_ticks();
            if (b > a) step = std::min(step, b - a);
        }
        std::printf("\nnanoseconds per event (the clock moves in steps of about %.0f ns)\n", double(step) * ns);
        std::printf("%-15s %11s %7s %7s %7s %7s %10s\n", "event", "count", "p50", "p90", "p99", "p99.9", "max");
        Histogram all;
        auto row = [&](const char* name, const Histogram& h) {
            if (h.count)
                std::printf("%-15s %11llu %7.0f %7.0f %7.0f %7.0f %10.0f\n", name, (unsigned long long)h.count,
                            h.at(.5) * ns, h.at(.9) * ns, h.at(.99) * ns, h.at(.999) * ns, double(h.max) * ns);
        };
        for (size_t k = 0; k < hist.size(); k++) {
            row(kNames[k], hist[k]);
            all.merge(hist[k]);
        }
        row("all", all);
    } else {
        double sec = double(ticks) * ns / 1e9;
        std::printf("\n%.2f s of engine time, %.1f million events per second, %.0f ns per event\n", sec,
                    double(total) / sec / 1e6, sec * 1e9 / double(total));
    }
    return wrong ? 1 : 0;
}
