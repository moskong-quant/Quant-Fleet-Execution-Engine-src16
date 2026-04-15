# 🎯 src16: Multi-Account Fleet Mean Reversion Engine

**High-Performance FX Execution System | GPU-Accelerated Backtesting | Real-time Auditing**

This repository showcases **src16**, a production-grade quantitative trading system designed for EURUSD/GBPUSD. It transitions theoretical research into execution reality by prioritizing architectural stability, risk management, and latency awareness.

## 🚀 Key Architectural Highlights
- **Multi-Account Fleet Isolation:** Engineered a folder-segregated execution model allowing multiple MetaTrader 5 terminals to run in isolation, preventing cross-contamination of data and logic.
- **GPU-Accelerated Engineering:** Leverages **Numba (CUDA)** to process millions of rows of M1 data. This system enables massive grid searches and Monte Carlo simulations in seconds rather than hours.
- **Technical Auditing & Integrity:** Resolved the "Repainting Paradox" by implementing a strict candle-close verification logic. Successfully validated in live environments with a **100% execution accuracy (4/4 trades)** during recent market sessions.
- **Anti-Fragile Risk Framework:** Integrated a **Global Circuit Breaker** that halts execution at 25% equity drawdown and a persistent **Heartbeat** monitoring system for 24/7 reliability.

## 📂 Repository Structure
- `/core`: High-performance CUDA kernels for indicator calculation and backtest engines.
- `/live`: Production-ready MT5 execution bridge featuring dynamic lot sizing and spread filtering.
- `/scripts`: Data preprocessing pipelines and grid search automation tools.

## 🧠 Philosophy: Built on "Market Scars"
Most systems fail due to "vanity metrics." **src16** is built on the hard-earned lessons of slippage traps and regime shifts. It prioritizes **Capital Preservation (Max Drawdown)** over raw profit, ensuring the engine survives the chaos of live markets.

---
*Note: Sensitive parameters and proprietary alpha configurations have been omitted from this public showcase. All logic demonstrated uses dummy parameters for IP protection.*