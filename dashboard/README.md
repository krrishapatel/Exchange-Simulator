# Exchange Simulator Dashboard

Live view of the simulation: order book, price chart, trade feed, and agent performance.

## Architecture

```
Browser (React + Canvas)  ←—WebSocket—→  Python server  ←→  C++ Engine
```

## Running

### 1. Start the WebSocket server

```bash
cd exchange-simulator
pip install websockets
PYTHONPATH=build/bindings:. python3 dashboard/server/app.py
```

### 2. Start the frontend

```bash
cd dashboard/frontend
npm install
npm run dev
```

Open http://localhost:3000

## Panels

- Order book: best bid/ask with 8 levels of depth
- Price chart: mid price drawn on a canvas
- Trade feed: scrolling list of recent executions
- Agent panel: PnL, inventory, and fill count per agent
- Stats bar: mid price, spread, book depth, total fills
