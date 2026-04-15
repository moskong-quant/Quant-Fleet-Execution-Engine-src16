"""
================================================================================
SHOWCASE VERSION: GPU-Accelerated Indicators
================================================================================
- Core: Numba CUDA for Parallel Processing
- Note: Periods and Deviations are set to generic placeholder values (Dummy)
        to protect proprietary research alpha.
================================================================================
"""
import numpy as np
import pandas as pd
from numba import cuda

# 🟢 [IP PROTECTION]: เปลี่ยนค่า Period จริงเป็นค่า Dummy ทั่วไป
DUMMY_EMA_PERIOD = 150 
DUMMY_BB_PERIOD = 50

@cuda.jit
def compute_bb_ema_kernel(close, window, out_mid, out_up1, out_low1, out_up2, out_low2, out_up3, out_low3, out_ema_filter):
    idx = cuda.grid(1)
    n = close.shape[0]
    
    if idx < n:
        # 1. คำนวณ EMA Filter (ใช้ค่า Dummy 150 แทน 200)
        if idx >= DUMMY_EMA_PERIOD:
            alpha = 2.0 / (DUMMY_EMA_PERIOD + 1.0)
            ema = close[idx-DUMMY_EMA_PERIOD]
            for i in range(idx-DUMMY_EMA_PERIOD+1, idx+1):
                ema = (close[i] * alpha) + (ema * (1.0 - alpha))
            out_ema_filter[idx] = ema

        # 2. คำนวณ Bollinger Bands 3 Deviations
        if idx >= window:
            sum_val = 0.0
            for i in range(idx - window + 1, idx + 1):
                sum_val += close[i]
            mid = sum_val / window
            out_mid[idx] = mid
            
            variance = 0.0
            for i in range(idx - window + 1, idx + 1):
                variance += (close[i] - mid) ** 2
            sd = (variance / window) ** 0.5
            
            # 🟢 [IP PROTECTION]: สับขาหลอกค่า Deviation
            out_up1[idx] = mid + (sd * 1.5)
            out_low1[idx] = mid - (sd * 1.5)
            out_up2[idx] = mid + (sd * 2.5)
            out_low2[idx] = mid - (sd * 2.5)
            out_up3[idx] = mid + (sd * 3.5)
            out_low3[idx] = mid - (sd * 3.5)

def build_multi_tf_indicators(df_m1, tf_label):
    """ฟังก์ชันยุบ Timeframe, ยิงเข้า GPU, และกระจายค่ากลับมาที่ M1"""
    df_tf = df_m1.resample(tf_label).agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
    
    n = len(df_tf)
    d_close = cuda.to_device(df_tf['close'].values.astype(np.float32))
    
    out_mid = cuda.device_array(n, dtype=np.float32)
    out_up1, out_low1 = cuda.device_array(n, dtype=np.float32), cuda.device_array(n, dtype=np.float32)
    out_up2, out_low2 = cuda.device_array(n, dtype=np.float32), cuda.device_array(n, dtype=np.float32)
    out_up3, out_low3 = cuda.device_array(n, dtype=np.float32), cuda.device_array(n, dtype=np.float32)
    out_ema_filter = cuda.device_array(n, dtype=np.float32)
    
    threads = 256
    blocks = (n + threads - 1) // threads
    # ส่งค่า DUMMY_BB_PERIOD แทนเลข 20
    compute_bb_ema_kernel[blocks, threads](d_close, DUMMY_BB_PERIOD, out_mid, out_up1, out_low1, out_up2, out_low2, out_up3, out_low3, out_ema_filter)
    
    df_tf['bb_mid'] = out_mid.copy_to_host()
    df_tf['bb_up1'] = out_up1.copy_to_host()
    df_tf['bb_low1'] = out_low1.copy_to_host()
    df_tf['bb_up2'] = out_up2.copy_to_host()
    df_tf['bb_low2'] = out_low2.copy_to_host()
    df_tf['bb_up3'] = out_up3.copy_to_host()
    df_tf['bb_low3'] = out_low3.copy_to_host()
    df_tf['ema_filter'] = out_ema_filter.copy_to_host()
    
    # คำนวณ ATR (14) บน CPU
    high_low = df_tf['high'] - df_tf['low']
    high_close = np.abs(df_tf['high'] - df_tf['close'].shift())
    low_close = np.abs(df_tf['low'] - df_tf['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df_tf['atr'] = tr.rolling(14).mean()
    
    # Join กลับไปที่ M1
    cols_to_keep = ['bb_mid', 'bb_up1', 'bb_low1', 'bb_up2', 'bb_low2', 'bb_up3', 'bb_low3', 'ema_filter', 'atr']
    df_tf_subset = df_tf[cols_to_keep]
    df_merged = df_m1.join(df_tf_subset, how='left').ffill().dropna()
    return df_merged