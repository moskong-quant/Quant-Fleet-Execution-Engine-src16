"""
================================================================================
SHOWCASE VERSION: GPU Grid Search Runner
================================================================================
- Feature: Parallel execution of thousands of configurations via CUDA.
- Note: Search parameters (RR_RATIOS, ATR_MULTS) are drastically reduced 
        to sample sizes for intellectual property protection.
================================================================================
"""
import os
import sys
import time
import itertools
import numpy as np
import pandas as pd
from numba import cuda

# 🟢 [IP PROTECTION]: ใช้พาธตัวอย่าง
PROJECT_ROOT = './'
sys.path.append(PROJECT_ROOT)

from core.indicators_bb_base import build_multi_tf_indicators
from core.engine_bb_base import bb_grid_search_kernel

PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, 'data/processed/eurusd_m1.parquet')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
SPREAD_COST = 0.00010  
INITIAL_BALANCE = 10000.0 

os.makedirs(os.path.join(OUTPUT_DIR, 'reports'), exist_ok=True)

# 🟢 [IP PROTECTION]: สับขาหลอกช่วงการค้นหาให้แคบลงและไม่ครอบคลุมค่าจริง
TIMEFRAMES = ['15min', '1H']
RR_RATIOS = [1.0, 2.0, 3.0] # Truncated for showcase
ATR_MULTS = [1.0, 2.0, 3.0] # Truncated for showcase

def run_grid_search():
    start_time = time.time()
    print(f"🚀 [INIT] Loading Base Data...")
    
    if not os.path.exists(PROCESSED_DATA_PATH):
        print(f"⚠️ Sample data not found. Please run preprocess pipeline first.")
        return

    df_m1_base = pd.read_parquet(PROCESSED_DATA_PATH)
    
    combos = list(itertools.product(ATR_MULTS, RR_RATIOS))
    total_configs = len(combos)
    atr_arr_np = np.array([c[0] for c in combos], dtype=np.float32)
    rr_arr_np = np.array([c[1] for c in combos], dtype=np.float32)
    
    d_atr_arr = cuda.to_device(atr_arr_np)
    d_rr_arr = cuda.to_device(rr_arr_np)

    all_results = []

    for tf in TIMEFRAMES:
        tf_start = time.time()
        print(f"\n" + "="*50)
        print(f"⚙️ [PROCESSING] Timeframe: {tf}")
        
        df_ready = build_multi_tf_indicators(df_m1_base.copy(), tf)
        n = len(df_ready)
        
        m1_data_np = np.ascontiguousarray(df_ready[['open', 'high', 'low', 'close']].values.astype(np.float32))
        ind_cols = ['bb_mid', 'bb_up1', 'bb_low1', 'bb_up2', 'bb_low2', 'bb_up3', 'bb_low3', 'ema_filter', 'atr']
        indicators_np = np.ascontiguousarray(df_ready[ind_cols].values.astype(np.float32))
        
        d_m1_data = cuda.to_device(m1_data_np)
        d_indicators = cuda.to_device(indicators_np)
        
        d_out_stats = cuda.device_array((total_configs, 4), dtype=np.float32)
        
        print(f"🔥 [GPU] Firing parallel backtests...")
        threads = 256
        blocks = (total_configs + threads - 1) // threads
        
        bb_grid_search_kernel[blocks, threads](d_m1_data, d_indicators, INITIAL_BALANCE, SPREAD_COST, d_atr_arr, d_rr_arr, d_out_stats)
        cuda.synchronize()
        
        stats = d_out_stats.copy_to_host()
        
        for i in range(total_configs):
            final_bal, t_count, w_count, net_profit = stats[i]
            win_rate = (w_count / t_count * 100) if t_count > 0 else 0.0
            
            all_results.append({
                'Timeframe': tf,
                'SL_ATR': atr_arr_np[i],
                'RR_Ratio': rr_arr_np[i],
                'Total_Trades': int(t_count),
                'Win_Rate_%': round(win_rate, 2),
                'Net_Profit_$': round(net_profit, 2)
            })
            
        print(f"✅ {tf} Completed")

    df_results = pd.DataFrame(all_results)
    print("\n" + "="*50)
    print("🏆 SHOWCASE RESULTS")
    print(df_results.head(5).to_string(index=False))
    print("="*50)

if __name__ == "__main__":
    run_grid_search()