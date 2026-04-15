"""
================================================================================
SHOWCASE VERSION: Market Structure Detection (GPU)
================================================================================
- Logic: Identifies Higher Highs, Lower Lows using parallel window scanning.
- Note: Pivot window parameters are set to showcase defaults.
================================================================================
"""
import numpy as np
from numba import cuda

@cuda.jit
def find_pivots_kernel(high, low, n, window, out_sh, out_sl):
    idx = cuda.grid(1)
    if idx < window or idx >= n - window:
        return

    val_h = high[idx]
    is_sh = True
    for k in range(1, window + 1):
        if val_h <= high[idx - k] or val_h <= high[idx + k]:
            is_sh = False
            break
    if is_sh: out_sh[idx] = val_h

    val_l = low[idx]
    is_sl = True
    for k in range(1, window + 1):
        if val_l >= low[idx - k] or val_l >= low[idx + k]:
            is_sl = False
            break
    if is_sl: out_sl[idx] = val_l

# 🟢 [IP PROTECTION]: เปลี่ยนค่า Default Window จาก 5 เป็น 10
def get_market_structure(df, window=10):
    n = len(df)
    d_high = cuda.to_device(df['high'].values.astype(np.float32))
    d_low = cuda.to_device(df['low'].values.astype(np.float32))
    
    out_sh = cuda.to_device(np.zeros(n, dtype=np.float32))
    out_sl = cuda.to_device(np.zeros(n, dtype=np.float32))
    
    threadsperblock = 256
    blockspergrid = (n + (threadsperblock - 1)) // threadsperblock
    find_pivots_kernel[blockspergrid, threadsperblock](d_high, d_low, n, window, out_sh, out_sl)
    
    df['sh_val'] = out_sh.copy_to_host()
    df['sl_val'] = out_sl.copy_to_host()
    
    df['confirmed_sh'] = df['sh_val'].replace(0, np.nan).shift(window)
    df['confirmed_sl'] = df['sl_val'].replace(0, np.nan).shift(window)
    
    df['last_sh'] = df['confirmed_sh'].ffill()
    df['prev_sh'] = df['last_sh'].shift(1)
    
    df['last_sl'] = df['confirmed_sl'].ffill()
    df['prev_sl'] = df['last_sl'].shift(1)

    # 1: HH, 2: HL, -1: LL, -2: LH
    conditions = [
        df['confirmed_sh'] > df['prev_sh'],  # HH
        df['confirmed_sl'] > df['prev_sl'],  # HL
        df['confirmed_sl'] < df['prev_sl'],  # LL
        df['confirmed_sh'] < df['prev_sh']   # LH
    ]
    choices = [1, 2, -1, -2]
    df['struct_signal'] = np.select(conditions, choices, default=np.nan)
    df['struct_state'] = df['struct_signal'].ffill().fillna(0)

    df['is_hh'] = (df['struct_state'] == 1).astype(int)
    df['is_hl'] = (df['struct_state'] == 2).astype(int)
    df['is_ll'] = (df['struct_state'] == -1).astype(int)
    df['is_lh'] = (df['struct_state'] == -2).astype(int)

    return df