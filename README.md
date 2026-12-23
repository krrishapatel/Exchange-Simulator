# Exchange Simulator

[![CI](https://github.com/krrishapatel/Exchange-Simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/krrishapatel/Exchange-Simulator/actions/workflows/ci.yml)

A simulated exchange with a C++ matching engine, tested by replaying a full day of real Nasdaq orders, plus Python trading agents (heuristic and RL) and a live dashboard.

## Performance on a real trading day

`replay_itch` feeds the engine every order event from Nasdaq BX on July 30, 2019: 23.8 million adds, executions, cancels and replaces across 7,497 stocks, from Nasdaq's own ITCH 5.0 feed.

![Time per order event, median to slowest 0.1%](docs/latency.png)

| Event | Count | Median | Slowest 1% | Slowest 0.1% |
|---|---|---|---|---|
| Add | 10,629,593 | 83 ns | 334 ns | 1.3 µs |
| Execute | 681,693 | 84 ns | 500 ns | 1.1 µs |
| Partial cancel | 299,199 | 83 ns | 333 ns | 0.8 µs |
| Cancel | 10,164,658 | 83 ns | 458 ns | 1.1 µs |
| Replace | 2,046,443 | 125 ns | 375 ns | 1.0 µs |
| **All** | **23,821,586** | **83 ns** | **375 ns** | **1.1 µs** |

The slowest single event took 92 µs. Without a timer around each call, the whole day takes 1.7 seconds of engine time, or 14 million events per second. Measured on an Apple M4, Release build, one thread, the middle of three runs. Each time covers one engine call; reading the file is not counted.

**It also has to match correctly.** The feed says exactly which resting order each trade hit. For each one the replay sends the engine an incoming order and checks who it picks. It chose the same order as Nasdaq in all 679,389 of those trades. (Another 2,304 traded away from their displayed price, so they are applied to the book directly.) At the end of the day the book is empty, as it should be.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Dashboard (React)          │  RL Training (Gymnasium + PPO)    │
├─────────────────────────────┼───────────────────────────────────┤
│  Python Bindings (pybind11)                                     │
├─────────────────────────────────────────────────────────────────┤
│  Agent Framework            │  Data Generation (Hawkes/Replay)  │
├─────────────────────────────┴───────────────────────────────────┤
│  C++ Matching Engine (price-time priority, zero-alloc hot path) │
└─────────────────────────────────────────────────────────────────┘
```

- C++ matching engine: price-time priority order book with IOC/FOK/iceberg/stop/pegged orders, opening/closing auctions, and no memory allocation while matching once space is reserved
- Python bindings: pybind11 wrapper exposing the full engine API to Python
- Agent framework: BaseAgent interface, RandomAgent, Avellaneda-Stoikov MarketMaker
- RL environment: Gymnasium-compliant env for training trading agents with PPO/SAC
- Synthetic data: Hawkes process order flow with pre-built scenarios (calm, volatile, flash crash)
- Live dashboard: WebSocket server + React frontend with price chart, order book, trade feed, agent PnL

## Quick Start

```bash
# Build C++ engine + Python bindings
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run all C++ tests (83 tests)
ctest --test-dir build --output-on-failure

# Run Python tests
PYTHONPATH=build/bindings:. python3 -m pytest tests/ -v

# Run the dashboard
pip install websockets
PYTHONPATH=build/bindings:. python3 dashboard/server/app.py &
cd dashboard/frontend && npm install && npm run dev
```

## Project Structure

```
exchange-simulator/
├── engine/
│   ├── src/
│   │   ├── types.hpp              # Order, Fill, Side, Price, TimeInForce
│   │   ├── node_pool.hpp          # Reuses order storage
│   │   ├── id_map.hpp             # Order id lookup in one flat array
│   │   ├── order_book.hpp/cpp     # L2/L3 book, price-time priority
│   │   ├── matching_engine.hpp/cpp # Execution engine + auction phases
│   │   └── auction.hpp/cpp        # Opening/closing uncross
│   ├── tests/                     # Google Test suite (83 tests)
│   └── bench/                     # Google Benchmark suite, Nasdaq replay
├── bindings/                      # pybind11 Python wrapper
├── agents/
│   ├── base.py                    # BaseAgent interface
│   ├── random_agent.py            # Noise trader
│   └── market_maker.py            # Avellaneda-Stoikov market maker
├── rl/
│   ├── trading_env.py             # Gymnasium environment
│   └── train_ppo.py               # PPO training script
├── data/
│   ├── hawkes.py                  # Hawkes process generator
│   ├── replay.py                  # Lobster L3 replay
│   └── scenarios.py               # Pre-built market scenarios
├── simulation/
│   └── loop.py                    # Multi-agent simulation driver
├── dashboard/
│   ├── server/app.py              # WebSocket server (100 steps/sec)
│   └── frontend/                  # React + Canvas visualization
└── tests/                         # Python test suite
```

## Order Types

| Type | Description |
|------|-------------|
| Limit (GTC) | Rests on book until filled or cancelled |
| Limit (IOC) | Fill immediately, cancel remainder |
| Limit (FOK) | Fill entire quantity or reject |
| Market | Execute at best available price |
| Iceberg | Shows only visible_quantity, auto-refills |
| Stop | Activates as market order when price crosses trigger |
| StopLimit | Activates as limit order at trigger price |
| Pegged | Tracks best bid/ask with configurable offset |

## Agents

| Agent | Strategy |
|-------|----------|
| RandomAgent | Uniform random orders around mid, 8% of them crossing, orders expire after 25 steps |
| MarketMakerAgent | Avellaneda-Stoikov quoting, inventory skew, aggressive unwind |
| RL Agent | PPO via Gymnasium env. Learns from the reward alone to go from heavy losses to break-even |
| `rl/baselines.py` | Reference policies the trained agent is measured against |

## Benchmarks

```bash
./build/engine/bench/bench_order_book
./build/engine/bench/bench_matching

# A full day of real orders (391 MB, from Nasdaq's public samples)
curl -O https://emi.nasdaq.com/ITCH/Nasdaq%20BX%20ITCH/20190730.BX_ITCH_50.gz
gzip -dc 20190730.BX_ITCH_50.gz | ./build/engine/bench/replay_itch latency
gzip -dc 20190730.BX_ITCH_50.gz | ./build/engine/bench/replay_itch throughput
```

## RL Training

```bash
pip install ".[rl]"

# Basic PPO training
PYTHONPATH=build/bindings:. python3 -m rl.train_ppo --total-timesteps 1000000

# Self-play training (league-style opponent pool)
PYTHONPATH=build/bindings:. python3 rl/self_play.py --timesteps 500000 --pool-size 10

# Ask whether later self-play checkpoints beat earlier ones (see Features)
PYTHONPATH=build/bindings:. python3 -m rl.analysis.league \
    --pool-dir models/opponent_pool --snapshot-interval 50000

# Evaluate a trained model
PYTHONPATH=build/bindings:. python3 rl/evaluate.py --model models/ppo_trader.zip --episodes 100
```

Models save to `models/`, one row per episode to `logs/ppo_trading/monitor.csv`.
That file is the learning curve; TensorBoard is optional and skipped if it is not
installed. Training ends with a comparison against the heuristics in
`rl/baselines.py` on seeds the agent never trained on, because a reward curve
going up says nothing about whether the policy is any good.

Over 400 held-out seeds of 1000 steps, in ticks of equity:

| Policy | Equity |
|---|---|
| random | -247.9 ± 5.7 |
| trained agent, 1M steps | +10.2 ± 8.1 |
| do nothing | 0 |
| two-sided quoting | -11.3 ± 2.0 |
| flatten inventory at once | -11.1 ± 0.3 |

The agent starts out trading like `random` and learns to stop paying the spread,
ending ahead of the rules that quote both sides. Compare on `equity`, which marks
inventory to the mid; `pnl` is cash flow.

## Data Replay & Backtesting

```bash
# Replay Lobster L3 data through the engine
PYTHONPATH=build/bindings:. python3 -c "
from data import LobsterReplay, run_backtest
from agents import MarketMakerAgent
replay = LobsterReplay('path/to/lobster.csv')
result = run_backtest(replay, [MarketMakerAgent(0)], max_events=10000)
print(result.summary())
"
```

Supports Lobster L3 and Databento MBO formats.

## Multi-Asset

```python
import exchange_simulator as ex
engine = ex.MultiAssetEngine()
engine.submit(1, buy_order)   # Symbol 1
engine.submit(2, sell_order)  # Symbol 2 (isolated book)
```

## Features

- Core types and a price-time priority order book with constant-time cancels
- Matching engine: limit, market, IOC, FOK, iceberg, stop and pegged orders
- Opening and closing auctions, and multi-asset matching with isolated books
- Python bindings (pybind11) and an agent framework
- Two-sided noise traders with order expiry. The simulated market has stationary
  depth, moves on 14% of steps, and has per-step volatility (0.42 ticks) below its
  spread (1.34), as a real book does.
- Avellaneda-Stoikov market maker. Over 40 seeds of 3000 steps it returns
  +163 ± 118 ticks marked to market, against -102 ± 22 for a plain touch-quoting
  heuristic, with 2.5x less inventory (mean absolute position 2.5 against 6.3).
- Order book features for ML: price, quantity and order count at each of the top
  three levels per side, plus touch imbalance
- Gymnasium environment with reward on marked equity
- PPO training with a learning curve and held-out evaluation. Reproduce with
  `python -m rl.train_ppo`.
- Self-play training and an Elo round-robin tournament. Every trained checkpoint
  beats the random agent, which scores 0.16; checkpoints from 50k to 300k steps
  score between 0.45 and 0.73. Reproduce with
  `python rl/self_play.py --timesteps 300000`, then
  `python -m rl.analysis.league`.
- Hawkes process data generator, Lobster and Databento replay, and a backtester
- Live dashboard (WebSocket + React) with a latency histogram
- FIX protocol gateway with a TCP transport and 20 tests, including six over a
  real connection. Both sides of every fill are reported.

## License

MIT, see [LICENSE](LICENSE).
