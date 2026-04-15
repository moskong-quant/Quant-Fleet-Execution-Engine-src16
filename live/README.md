# 🚀 Live Execution Bridge (MetaTrader 5)

This directory contains the production-ready execution logic for the **src16** engine. It serves as the bridge between Python-based quantitative research and the MetaTrader 5 (MT5) trading terminal.

## 🛠️ Components
- `live_executor.py`: The main execution loop featuring real-time signal polling, position management, and execution auditing.
- `live_config.py.example`: A template for system configuration, including API credentials and risk parameters.

## 🛡️ Safety & Integrity Mechanics
To ensure stability in high-stakes live environments, the following systems are integrated:
1. **Repainting Paradox Prevention:** Uses explicitly closed candle data (`df.iloc[-2]`) for signal calculation to ensure execution matches backtest results.
2. **Global Circuit Breaker:** Monitors real-time equity and automatically halts all trading activities if the specified **Max Drawdown %** is reached.
3. **Hourly Heartbeat:** Log-based system health monitoring to ensure 24/7 connectivity and process integrity.
4. **Execution Filters:** Strict spread and slippage checks before order transmission to avoid adverse selection.

## ⚙️ How to Setup
1. Install **MetaTrader 5** terminal and ensure "Algo Trading" is enabled.
2. Rename `live_config.py.example` to `live_config.py`.
3. Populate `live_config.py` with your MT5 terminal path, account credentials, and strategy parameters.
4. Run the executor:
   ```bash
   python live_executor.py