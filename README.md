# 🎯 Quant-Fleet Execution Engine (src16)

**High-Performance FX Execution System | GPU-Accelerated Backtesting | Real-time Auditing**

This repository showcases **src16**, a production-grade quantitative trading system designed for EURUSD/GBPUSD. It transitions theoretical research into execution reality by prioritizing architectural stability, risk management, and latency awareness.

## 🚀 Key Architectural Highlights
- **Multi-Account Fleet Isolation:** Engineered a folder-segregated execution model allowing multiple MetaTrader 5 terminals to run in isolation, preventing cross-contamination of data and logic.
- **GPU-Accelerated Engineering:** Leverages **Numba (CUDA)** to process millions of rows of M1 data. This system enables massive grid searches and Monte Carlo simulations in seconds rather than hours.
- **Technical Auditing & Integrity:** Resolved the "Repainting Paradox" by implementing a strict candle-close verification logic. Successfully validated in live environments with a **100% execution accuracy (4/4 trades)** during recent market sessions.
- **Anti-Fragile Risk Framework:** Integrated a **Global Circuit Breaker** that halts execution at 25% equity drawdown and a persistent **Heartbeat** monitoring system for 24/7 reliability.

## 📂 Repository Structure
### 📂 Detailed Directory Tree
```text
Quant_Fleet_Execution_Engine_src16/
|-- core/
|   |-- engine_bb_base.py      (CUDA Kernel Logic)
|   |-- indicators_bb_base.py  (GPU Math/Indicators)
|   +-- structure.py           (Market Structure Logic)
|-- scripts/
|   |-- 01_preprocess.py       (Data Pipeline)
|   |-- 02_run_backtest.py     (Grid Search Runner)
|   +-- 20_compounding.py      (Risk Simulation)
|-- live/
|   |-- live_executor.py       (Execution Bridge)
|   |-- live_config.py.example (Config Template)
|   +-- README.md              (MT5 API Docs)
+-- README.md                  (Main Documentation)