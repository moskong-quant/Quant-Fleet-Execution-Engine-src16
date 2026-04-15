"""
================================================================================
SHOWCASE VERSION: Live Execution Engine (MT5 Bridge)
================================================================================
- Architecture: Async loop polling with MetaTrader 5 API.
- Safety: Implements Max Drawdown Circuit Breaker & Hourly Heartbeats.
- Execution: Dynamic Risk-based Position Sizing & Spread Filtration.
- Note: Entry logic has been replaced with DUMMY CONDITIONS (Moving Average 
        Crossover) to protect proprietary Alpha.
================================================================================
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
from datetime import datetime
import csv
import os
import sys

import live_config as cfg

LOG_FILE = "trade_history.csv"

def log_trade(data_list):
    """Logs trade execution details for post-trade technical auditing."""
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Time", "Ticket", "Symbol", "Type", "Lot", "Entry_Price", "SL", "TP", "Spread_Pts"])
        writer.writerow(data_list)

def calculate_indicators(df):
    """Calculates necessary indicators. (Placeholder parameters used)"""
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    
    # Placeholder for volatility logic
    df['tr0'] = abs(df['high'] - df['low'])
    df['tr1'] = abs(df['high'] - df['close'].shift(1))
    df['tr2'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['tr0', 'tr1', 'tr2']].max(axis=1)
    df['atr'] = df['tr'].rolling(window=14).mean()
    
    return df

def calculate_lot_size(sl_distance_points, account_info):
    """Calculates position size dynamically based on risk percentage."""
    balance = account_info.balance
    risk_amount = balance * (cfg.RISK_PCT / 100.0)
    
    symbol_info = mt5.symbol_info(cfg.SYMBOL)
    tick_value = symbol_info.trade_tick_value
    tick_size = symbol_info.trade_tick_size
    
    point_value_per_lot = tick_value / (tick_size / symbol_info.point)
    if point_value_per_lot <= 0: return cfg.MIN_LOT

    raw_lot = risk_amount / (sl_distance_points * point_value_per_lot)
    rounded_lot = round(raw_lot / cfg.LOT_STEP) * cfg.LOT_STEP
    final_lot = max(cfg.MIN_LOT, rounded_lot)
    
    return float(round(final_lot, 2))

def main():
    print(f"🚀 Initializing Execution Fleet: {cfg.SYMBOL}")
    if not mt5.initialize(path=cfg.MT5_PATH, login=cfg.ACCOUNT, password=cfg.PASSWORD, server=cfg.SERVER):
        print(f"❌ MT5 Init failed: {mt5.last_error()}")
        return

    account = mt5.account_info()
    peak_equity = account.equity
    last_heartbeat_time = time.time() 
    
    print(f"✅ Connected! Starting Equity: {peak_equity} | Circuit Breaker: -{cfg.MAX_DRAWDOWN_PCT}%")

    while True:
        try:
            account = mt5.account_info()
            if account is None:
                print("⚠️ Connection lost? Trying to reconnect...")
                time.sleep(5)
                continue

            # 🛑 1. GLOBAL CIRCUIT BREAKER (Drawdown Protection)
            if account.equity > peak_equity:
                peak_equity = account.equity
            
            current_dd_pct = ((peak_equity - account.equity) / peak_equity) * 100.0
            
            if current_dd_pct >= cfg.MAX_DRAWDOWN_PCT:
                print(f"\n🚨 [CIRCUIT BREAKER TRIGGERED] 🚨")
                print(f"Drawdown Limit Reached: {cfg.MAX_DRAWDOWN_PCT}% (Current: {current_dd_pct:.2f}%)")
                print("🛑 Halting execution to protect capital.")
                sys.exit()

            # 💓 1.5 HOURLY HEARTBEAT REPORT
            current_time = time.time()
            if current_time - last_heartbeat_time >= 3600:
                print(f"💓 [HEARTBEAT] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Symbol: {cfg.SYMBOL} | Equity: {account.equity:,.2f} | Status: Online")
                last_heartbeat_time = current_time

            # 2. Check Portfolio State
            positions = mt5.positions_get(symbol=cfg.SYMBOL)
            bot_positions = [p for p in positions if p.magic == cfg.MAGIC_NUMBER] if positions else []
            
            if len(bot_positions) == 0:
                rates = mt5.copy_rates_from_pos(cfg.SYMBOL, cfg.TIMEFRAME, 0, 250)
                if rates is None: continue
                
                df = pd.DataFrame(rates)
                df = calculate_indicators(df)
                
                # 📌 REPAINTING PARADOX RESOLVED: Using explicitly closed candles
                last_closed = df.iloc[-2]
                
                if pd.isna(last_closed['atr']) or pd.isna(last_closed['ema200']):
                    time.sleep(1)
                    continue

                tick = mt5.symbol_info_tick(cfg.SYMBOL)
                point = mt5.symbol_info(cfg.SYMBOL).point
                current_spread = (tick.ask - tick.bid) / point
                
                # 🛡️ MAX SPREAD FILTER 
                if current_spread > cfg.MAX_SPREAD_POINTS:
                    time.sleep(1)
                    continue
                
                # 5. Target Calculation
                atr_points = last_closed['atr'] / point
                sl_dist = atr_points * cfg.SL_ATR_MULT
                if sl_dist < 30.0: sl_dist = 30.0 
                tp_dist = sl_dist * cfg.RR_RATIO

                # 🟢 [IP PROTECTION]: DUMMY LOGIC APPLIED HERE
                # This logic is intentionally simplified for showcase purposes
                dummy_long_signal = (last_closed['close'] > last_closed['ema200']) and (tick.bid < last_closed['ema200'])
                dummy_short_signal = (last_closed['close'] < last_closed['ema200']) and (tick.ask > last_closed['ema200'])

                if dummy_long_signal:
                    lot_size = calculate_lot_size(sl_dist, account)
                    sl_px = tick.ask - (sl_dist * point)
                    tp_px = tick.ask + (tp_dist * point)
                    
                    request = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": cfg.SYMBOL,
                        "volume": lot_size,
                        "type": mt5.ORDER_TYPE_BUY,
                        "price": tick.ask,
                        "sl": sl_px,
                        "tp": tp_px,
                        "deviation": 20,
                        "magic": cfg.MAGIC_NUMBER,
                        "comment": "Showcase_Execution_Long",
                        "type_time": mt5.ORDER_TIME_GTC,
                        "type_filling": mt5.ORDER_FILLING_IOC,
                    }
                    result = mt5.order_send(request)
                    if result.retcode == mt5.TRADE_RETCODE_DONE:
                        print(f"🟢 BUY Executed! Lot: {lot_size}")
                        log_trade([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), result.order, cfg.SYMBOL, "BUY", lot_size, tick.ask, sl_px, tp_px, round(current_spread)])

                elif dummy_short_signal:
                    lot_size = calculate_lot_size(sl_dist, account)
                    sl_px = tick.bid + (sl_dist * point)
                    tp_px = tick.bid - (tp_dist * point)
                    
                    request = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": cfg.SYMBOL,
                        "volume": lot_size,
                        "type": mt5.ORDER_TYPE_SELL,
                        "price": tick.bid,
                        "sl": sl_px,
                        "tp": tp_px,
                        "deviation": 20,
                        "magic": cfg.MAGIC_NUMBER,
                        "comment": "Showcase_Execution_Short",
                        "type_time": mt5.ORDER_TIME_GTC,
                        "type_filling": mt5.ORDER_FILLING_IOC,
                    }
                    result = mt5.order_send(request)
                    if result.retcode == mt5.TRADE_RETCODE_DONE:
                        print(f"🔴 SELL Executed! Lot: {lot_size}")
                        log_trade([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), result.order, cfg.SYMBOL, "SELL", lot_size, tick.bid, sl_px, tp_px, round(current_spread)])
                            
        except Exception as e:
            print(f"⚠️ Error in Execution Engine: {e}")
            
        time.sleep(1)

if __name__ == "__main__":
    main()