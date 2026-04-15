"""
================================================================================
SHOWCASE VERSION: Risk & Compounding Simulation (Realistic Spread)
================================================================================
- Feature: GPU-accelerated compounding simulation with dynamic lot sizing.
- Feature: Data visualization for Equity curves and Drawdown (Underwater charts).
- Note: The parameters (SL, RR, Spread, Risk %) in the SCENARIOS dict have 
        been altered to placeholder values for IP protection.
================================================================================
"""
import os
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import cuda

# 🟢 [IP PROTECTION]: ใช้พาธตัวอย่าง
PROJECT_ROOT = './'
sys.path.append(PROJECT_ROOT)

from core.indicators_bb_base import build_multi_tf_indicators
from core.engine_bb_base import bb_base_log_kernel

# --- ⚙️ SETTINGS ---
EUR_PATH = os.path.join(PROJECT_ROOT, 'data/processed/eurusd_sample.parquet')
GBP_PATH = os.path.join(PROJECT_ROOT, 'data/processed/gbpusd_sample.parquet')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output/reports')
os.makedirs(OUTPUT_DIR, exist_ok=True)

INITIAL_BALANCE = 10000.0  

# 🟢 [IP PROTECTION]: ปรับ Spread จำลองให้เป็นค่ากว้างๆ ทั่วไป
SPREAD_EU = 0.00020  # Dummy: 20 pts (2.0 Pips)
SPREAD_GU = 0.00025  # Dummy: 25 pts (2.5 Pips)

# 🟢 [IP PROTECTION]: สับขาหลอกค่า Strategy Parameter ไม่ให้ตรงกับของจริง
SCENARIOS = [
    {
        'symbol': 'EURUSD', 'path': EUR_PATH, 
        'sl': 2.0, 'rr': 1.0, 'spread': SPREAD_EU, 'risk': 1.0, 
        'color': '#2ca02c', 'label': 'Showcase EU (Dummy Params)'
    },
    {
        'symbol': 'GBPUSD', 'path': GBP_PATH, 
        'sl': 1.5, 'rr': 1.5, 'spread': SPREAD_GU, 'risk': 1.0,  
        'color': '#d62728', 'label': 'Showcase GU (Dummy Params)'
    }
]

def run_scenario_with_dates(data_path, symbol, spread, sl, rr, risk):
    print(f"📈 Running Showcase {symbol} | SL:{sl} | RR:{rr} | Risk:{risk}%...")
    
    if not os.path.exists(data_path):
        print(f"⚠️ Warning: Sample data {data_path} not found. Skipping plot generation.")
        return pd.DataFrame()

    df_m1 = pd.read_parquet(data_path)
    df_ready = build_multi_tf_indicators(df_m1, '1H')
    
    m1_data = np.ascontiguousarray(df_ready[['open', 'high', 'low', 'close']].values.astype(np.float32))
    ind_cols = ['bb_mid', 'bb_up1', 'bb_low1', 'bb_up2', 'bb_low2', 'bb_up3', 'bb_low3', 'ema_filter', 'atr']
    indicators = np.ascontiguousarray(df_ready[ind_cols].values.astype(np.float32))
    
    d_m1 = cuda.to_device(m1_data)
    d_ind = cuda.to_device(indicators)
    d_trades = cuda.device_array((150000, 4), dtype=np.float32)
    d_stats = cuda.device_array(2, dtype=np.float32)
    
    bb_base_log_kernel[1, 1](d_m1, d_ind, INITIAL_BALANCE, spread, sl, rr, d_trades, d_stats, risk)
    cuda.synchronize()
    
    total_trades = int(d_stats.copy_to_host()[1])
    if total_trades == 0:
        return pd.DataFrame()
        
    trades = d_trades.copy_to_host()[:total_trades]
    
    df_res = pd.DataFrame(trades, columns=['idx', 'type', 'pnl', 'equity'])
    
    # 🛡️ SHOWCASE: โชว์วิธีการคำนวณ Drawdown (SA skill)
    df_res['peak'] = df_res['equity'].cummax()
    df_res['drawdown_pct'] = (df_res['equity'] - df_res['peak']) / df_res['peak'] * 100
    
    trade_indices = df_res['idx'].astype(int)
    df_res['datetime'] = df_ready.index[trade_indices]
    
    return df_res

def main():
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), gridspec_kw={'height_ratios': [3, 1]})
    
    valid_plots = 0
    for i, config in enumerate(SCENARIOS):
        df_res = run_scenario_with_dates(
            config['path'], config['symbol'], config['spread'], 
            config['sl'], config['rr'], config['risk']
        )
        
        if df_res.empty:
            continue
            
        valid_plots += 1
        final_bal = df_res['equity'].iloc[-1]
        max_dd = df_res['drawdown_pct'].min()
        
        # กราฟบน: Equity
        axes[0, i].plot(df_res['datetime'], df_res['equity'], color=config['color'], linewidth=1.5)
        title = f"{config['label']}\nFinal: {final_bal:,.0f} | Max DD: {max_dd:.2f}%"
        axes[0, i].set_title(title, fontweight='bold')
        axes[0, i].set_yscale('log')
        axes[0, i].set_ylabel('Balance')
        axes[0, i].grid(True, which="both", alpha=0.3)
        
        # กราฟล่าง: Drawdown
        axes[1, i].fill_between(df_res['datetime'], df_res['drawdown_pct'], 0, color=config['color'], alpha=0.6)
        axes[1, i].set_ylabel('Drawdown (%)')
        axes[1, i].grid(True, alpha=0.3)
        axes[1, i].set_ylim(-30, 0) 
        
    if valid_plots > 0:
        plt.tight_layout()
        plot_path = os.path.join(OUTPUT_DIR, 'showcase_compounding_results.png')
        plt.savefig(plot_path, dpi=300)
        print(f"\n📊 Showcase plot saved to: {plot_path}")

if __name__ == "__main__":
    main()