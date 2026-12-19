# Exchange Simulator

[![CI](https://github.com/krrishapatel/Exchange-Simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/krrishapatel/Exchange-Simulator/actions/workflows/ci.yml)

A simulated exchange with a C++ matching engine, Python trading agents (heuristic and RL), and a live dashboard.

## Performance

Benchmarked on Apple Silicon (Release build):

| Operation | Latency | Throughput |
|-----------|---------|------------|
| Order book add | ~61 ns | 16.5M ops/sec |
| Order book cancel | ~34 ns | 29.8M ops/sec |
| Limit order match | ~118 ns | 8.5M matches/sec |
| Market order sweep (5 levels) | ~1029 ns | 972K sweeps/sec |

![Matching engine latency per operation](docs/latency.png)

Everything except the 5-level market sweep is under the 1μs target.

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

- C++ matching engine: price-time priority order book with IOC/FOK/iceberg/stop/pegged orders, opening/closing auctions, zero-allocation memory pool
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

# Run all C++ tests (80 tests)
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
│   │   ├── memory_pool.hpp        # Fixed-size pool allocator
│   │   ├── order_book.hpp/cpp     # L2/L3 book, price-time priority
│   │   ├── matching_engine.hpp/cpp # Execution engine + auction phases
│   │   └── auction.hpp/cpp        # Opening/closing uncross
│   ├── tests/                     # Google Test suite (80 tests)
│   └── bench/                     # Google Benchmark suite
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
| RL Agent | PPO via Gymnasium env. Learns two-sided quoting and inventory skew, matches the heuristic |
| `rl/baselines.py` | Reference policies the trained agent is measured against |

## Benchmarks

```bash
./build/engine/bench/bench_order_book
./build/engine/bench/bench_matching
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
going up says nothing about whether the policy is any good. On the default
settings the curve runs from -678 to about +2 over 1000 episodes and flattens
after roughly episode 500.

`random` loses about 400 ticks an episode, `inventory_aware` makes about 18, and
the trained agent matches it. Compare on `equity`, which marks inventory to the
mid; `pnl` is cash flow.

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

- Core types, memory pool and a price-time priority order book
- Matching engine: limit, market, IOC, FOK, iceberg, stop and pegged orders
- Opening and closing auctions, and multi-asset matching with isolated books
- Python bindings (pybind11) and an agent framework
- Two-sided noise traders with order expiry. The simulated market has stationary
  depth, moves on 21% of steps, and has per-step volatility (0.48 ticks) below its
  spread (2.03), as a real book does.
- Avellaneda-Stoikov market maker. Over 10 seeds of 3000 steps it returns
  394.6 +/- 161 marked to market against 388.7 +/- 152 for a plain touch-quoting
  heuristic, with 2.5x less inventory (mean absolute position 3.3 against 8.2).
- Order book features for ML: price, quantity and order count at each of the top
  three levels per side, plus touch imbalance
- Gymnasium environment with reward on marked equity
- PPO training. After 1M steps the policy matches a hand-written
  inventory-flattening rule over 400 held-out seeds (17.5 +/- 0.4 against
  17.9 +/- 0.5), learning that behavior from the reward alone. Reproduce with
  `python -m rl.train_ppo`.
- Self-play training and an Elo round-robin tournament. Every trained checkpoint
  beats the random anchor, which scores 0.03; checkpoints from 50k to 300k steps
  score about the same as each other. Reproduce with `python rl/self_play.py`,
  then `python -m rl.analysis.league`.
- Hawkes process data generator, Lobster and Databento replay, and a backtester
- Live dashboard (WebSocket + React) with a latency histogram
- FIX protocol gateway with a TCP transport and 20 tests, including six over a
  real connection. Both sides of every fill are reported.

## License

MIT, see [LICENSE](LICENSE).
