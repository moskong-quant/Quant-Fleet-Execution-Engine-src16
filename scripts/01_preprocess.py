"""
================================================================================
SHOWCASE VERSION: Data Preprocessing Pipeline
================================================================================
- Feature: Memory-safe chunking for massive tick/M1 datasets.
- Feature: Data compression to Snappy/Parquet format.
- Note: File paths are set to generic project variables.
================================================================================
"""
import pandas as pd
import numpy as np
import os
import time
from tqdm import tqdm

# 🟢 [IP PROTECTION]: เปลี่ยนพาธไฟล์ส่วนตัวเป็นพาธตัวอย่าง
RAW_CSV_PATH = './data/raw/EURUSD_M1_Sample.csv' 
PROCESSED_PATH = './data/processed/eurusd_m1.parquet'

def preprocess_data():
    start_time = time.time()
    
    if not os.path.exists(RAW_CSV_PATH):
        print(f"❌ Error: Raw data file not found at {RAW_CSV_PATH}")
        return

    print(f"🚀 Initializing Data Pipeline...")

    # 🛡️ SHOWCASE: โชว์การจัดการ Dtypes เพื่อประหยัด RAM
    dtype_dict = {
        'Open': 'float32', 
        'High': 'float32', 
        'Low': 'float32', 
        'Close': 'float32', 
        'Volume': 'float32'
    }
    
    chunks = []
    try:
        # 🛡️ SHOWCASE: โชว์การอ่านแบบ Chunksize (ป้องกัน Out of Memory)
        reader = pd.read_csv(RAW_CSV_PATH, 
                            parse_dates=['Timestamp'], 
                            index_col='Timestamp', 
                            dtype=dtype_dict, 
                            chunksize=1000000, 
                            engine='c')
        
        for chunk in tqdm(reader, desc="Loading Data Chunks"):
            chunk.columns = [c.lower() for c in chunk.columns]
            chunks.append(chunk)
            
        df = pd.concat(chunks)
        df.index.name = 'datetime'
        
        # 1. เรียงลำดับเวลาให้ถูกต้อง (Time-series Integrity)
        df.sort_index(inplace=True)
        
        # 2. จัดการข้อมูลที่ขาดหาย (Forward Fill)
        null_count = df.isnull().sum().sum()
        if null_count > 0:
            print(f"⚠️ Found {null_count} missing values, applying Forward Fill...")
            df.ffill(inplace=True)
        
        print(f"✅ Data loaded and cleaned: {len(df):,} rows")

        # 3. บันทึกเป็น Parquet (Snappy) เพื่อความเร็วสูงสุดในการ Backtest
        os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
        df.to_parquet(PROCESSED_PATH, engine='pyarrow', compression='snappy')
        
        print(f"📦 Pipeline successful: {PROCESSED_PATH}")
        duration = time.time() - start_time
        print(f"⚡ Total processing time: {duration/60:.2f} minutes")

    except Exception as e:
        print(f"❌ Pipeline Error: {e}")

if __name__ == "__main__":
    preprocess_data()