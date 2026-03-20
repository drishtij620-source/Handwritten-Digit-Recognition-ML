import pandas as pd

# Load your excel file
df = pd.read_csv("D:/BETH/DROPED_rows_nan/linux_process_cleaned.csv")

# Columns you want to check
cols_to_check = ["TRUN", "TSLPU", "NICE", "Status", "EXC", "State"]

print("---- Column Check Results ----")
for col in cols_to_check:
    unique_vals = df[col].dropna().unique()     # non-null unique values
    null_count = df[col].isna().sum()

    if len(unique_vals) == 1 and null_count == 0:
        print(f"{col} → CONSTANT value ({unique_vals[0]})")
    elif len(unique_vals) == 0 and null_count > 0:
        print(f"{col} → contains ONLY NULL values")
    else:
        print(f"{col} → MULTIPLE values ({len(unique_vals)}) — nulls: {null_count}")

# Duplicate check
dupe_count = df.duplicated().sum()
print("\n---- Duplicate Check ----")
print(f"Total duplicate rows: {dupe_count}")
