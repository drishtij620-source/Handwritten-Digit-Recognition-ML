import pandas as pd
from pathlib import Path

# 🗂️ Folder path where your CSV files are stored
folder = Path("C:/Users/hp/Desktop/only csv file")  # <-- change to your folder path

# Column names (as used in BETH dataset)
sus_col = "sus"
evil_col = "evil"

# Counters
total_normal = 0
total_suspicious = 0
total_evil = 0

# Loop through all CSV files
for file in folder.glob("*.csv"):
    try:
        df = pd.read_csv(file, low_memory=False)
        if sus_col in df.columns and evil_col in df.columns:
            df = df.dropna(subset=[sus_col, evil_col])
            df[sus_col] = df[sus_col].astype(int)
            df[evil_col] = df[evil_col].astype(int)

            total_normal += ((df[sus_col] == 0) & (df[evil_col] == 0)).sum()
            total_suspicious += ((df[sus_col] == 1) & (df[evil_col] == 0)).sum()
            total_evil += ((df[sus_col] == 1) & (df[evil_col] == 1)).sum()
        else:
            print(f"⚠️ Skipping {file.name} (missing columns)")
    except Exception as e:
        print(f"❌ Error reading {file.name}: {e}")

# 🧾 Print the total counts
print("\n=== TOTAL CLASS COUNTS (ALL FILES) ===")
print(f"✅ Normal (0,0):     {total_normal}")
print(f"⚠️ Suspicious (1,0): {total_suspicious}")
print(f"🔥 Evil (1,1):        {total_evil}")
