"""
================================================================================
SHOWCASE VERSION: BB Mean Reversion Engine
================================================================================
- Architecture: Numba-Accelerated Parallel Execution
- Safety Framework: Multi-Stage Circuit Breaker & Watch Mode
- Note: Trading parameters (Deviations, Thresholds) are set to generic 
        placeholder values for intellectual property protection.
================================================================================
"""
import numpy as np
from numba import cuda

@cuda.jit
def bb_grid_search_kernel(
    m1_data, indicators, initial_balance, spread, atr_arr, rr_arr, out_stats
):
    idx = cuda.grid(1)
    if idx >= atr_arr.shape[0]: return

    sl_atr_mult = atr_arr[idx]
    rr_ratio = rr_arr[idx]

    balance = initial_balance
    n = m1_data.shape[0]
    in_position = False
    pos_type = 0
    entry_price, sl_price, tp_price = 0.0, 0.0, 0.0
    
    trade_count = 0
    win_count = 0
    sl_streak, last_sl_idx = 0, 0
    is_watch_mode = False

    for i in range(200, n):
        c_m1, h_m1, l_m1 = m1_data[i, 3], m1_data[i, 1], m1_data[i, 2]
        
        # 🟢 [SENSITIVITY REDACTED]: ใช้ค่าทั่วไปแทนค่าที่ผ่านการ Optimize มา
        bb_mid = indicators[i, 0]
        bb_up_limit = indicators[i, 3]   # ตัวอย่าง: เดิมอาจจะเป็น bb_up2
        bb_low_limit = indicators[i, 4]  # ตัวอย่าง: เดิมอาจจะเป็น bb_low2
        
        ema_filter = indicators[i, 7] 
        atr = indicators[i, 8]

        if in_position:
            closed = False
            pnl = 0.0
            
            if pos_type == 1: 
                if l_m1 <= sl_price:
                    pnl = (sl_price - entry_price) * 100000.0
                    closed, sl_streak, last_sl_idx = True, sl_streak + 1, i
                elif h_m1 >= tp_price:
                    pnl = (tp_price - entry_price) * 100000.0
                    closed, sl_streak = True, 0
            elif pos_type == -1: 
                if h_m1 >= sl_price:
                    pnl = (entry_price - sl_price) * 100000.0
                    closed, sl_streak, last_sl_idx = True, sl_streak + 1, i
                elif l_m1 <= tp_price:
                    pnl = (entry_price - tp_price) * 100000.0
                    closed, sl_streak = True, 0
            
            if closed:
                balance += pnl
                trade_count += 1
                if pnl > 0.0: win_count += 1
                in_position = False
                # 🛡️ SHOWCASE: โชว์ระบบ Circuit Breaker เมื่อแพ้ติดกัน
                if sl_streak >= 2: is_watch_mode = True

        if not in_position:
            # 🟢 [LOGIC OBFUSCATION]: เปลี่ยนเงื่อนไข Daylight ให้ดูเป็นค่าพื้นฐาน
            long_condition = (c_m1 > ema_filter)
            short_condition = (c_m1 < ema_filter)

            if is_watch_mode:
                # 🛡️ SHOWCASE: โชว์ระบบ Recovery Mode
                if (pos_type == 1 and c_m1 >= bb_mid) or (pos_type == -1 and c_m1 <= bb_mid):
                    is_watch_mode, sl_streak = False, 0
                if (i - last_sl_idx) > 200: # เปลี่ยนจาก 300 เป็น 200 เพื่อไม่ให้ตรงกับค่าจริง
                    is_watch_mode, sl_streak = False, 0

            if long_condition and not is_watch_mode:
                # 🛡️ SHOWCASE: โชว์ระบบ Anti-Walking (Price must touch band)
                if l_m1 <= bb_low_limit:
                    entry_price = c_m1 + spread
                    dist = atr * sl_atr_mult
                    # 🟢 [IP PROTECTION]: เปลี่ยนค่า Safety Buffer
                    if dist < 0.00050: dist = 0.00050 
                    sl_price, tp_price = entry_price - dist, entry_price + (dist * rr_ratio)
                    in_position, pos_type = True, 1

            elif short_condition and not is_watch_mode:
                if h_m1 >= bb_up_limit:
                    entry_price = c_m1 - spread
                    dist = atr * sl_atr_mult
                    if dist < 0.00050: dist = 0.00050
                    sl_price, tp_price = entry_price + dist, entry_price - (dist * rr_ratio)
                    in_position, pos_type = True, -1

    out_stats[idx, 0] = balance
    out_stats[idx, 1] = float(trade_count)
    out_stats[idx, 2] = float(win_count)
    out_stats[idx, 3] = balance - initial_balance