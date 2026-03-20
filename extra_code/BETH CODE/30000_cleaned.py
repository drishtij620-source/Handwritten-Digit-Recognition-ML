import os
import pandas as pd

# ---- CONFIG ----
merged_csv_path = "processed_data_60000/merged_cleaned_beth.csv"   # path to your merged cleaned CSV
output_folder = "processed_data_60000"
output_excel = os.path.join(output_folder, "sampled_10000_per_class.xlsx")
n_samples = 20_000
random_state = 42

# ---- SAFETY: check file exists ----
if not os.path.exists(merged_csv_path):
    raise FileNotFoundError(f"Could not find merged CSV at: {merged_csv_path}\n"
                            "Make sure you've created 'merged_cleaned_beth.csv' in processed_data/")

# ---- READ ----
df = pd.read_csv(merged_csv_path)
print(f"Loaded dataset with {len(df):,} rows and columns: {list(df.columns)}")

# ---- CREATE 3-CLASS LABEL ----
# Ensure labels exist and are integers
for lbl in ("sus", "evil"):
    if lbl not in df.columns:
        raise KeyError(f"Required label column '{lbl}' not found in the dataframe.")

# convert to numeric (safe cast)
df["sus"] = pd.to_numeric(df["sus"], errors="coerce").fillna(0).astype(int)
df["evil"] = pd.to_numeric(df["evil"], errors="coerce").fillna(0).astype(int)

def map_class(row):
    if row["evil"] == 1:
        return "evil"
    elif row["sus"] == 1:
        return "sus"
    else:
        return "normal"

df["class_label"] = df.apply(map_class, axis=1)
print("Class distribution (full dataset):")
print(df["class_label"].value_counts())

# ---- SAMPLE 10k FROM EACH CLASS ----
samples = {}
for cls in ["normal", "sus", "evil"]:
    cls_df = df[df["class_label"] == cls]
    count = len(cls_df)
    if count == 0:
        print(f"WARNING: no rows found for class '{cls}'. Creating {n_samples} empty rows (will raise later).")
        # create empty df with same columns (no rows)
        sampled = cls_df.sample(n=0)
    elif count < n_samples:
        print(f"Class '{cls}' has only {count:,} rows; sampling with replacement to reach {n_samples:,}.")
        sampled = cls_df.sample(n=n_samples, replace=True, random_state=random_state).reset_index(drop=True)
    else:
        sampled = cls_df.sample(n=n_samples, replace=False, random_state=random_state).reset_index(drop=True)
    # ensure exactly n_samples rows (if 0 because no rows, this will remain 0)
    if len(sampled) != n_samples:
        # attempt to fill by sampling with replacement if originally empty or short
        if len(sampled) == 0:
            raise ValueError(f"Class '{cls}' has 0 rows in original dataset. Cannot create {n_samples} samples.")
        else:
            sampled = sampled.sample(n=n_samples, replace=True, random_state=random_state).reset_index(drop=True)
    samples[cls] = sampled
    print(f"Prepared sheet '{cls}' with {len(sampled):,} rows.")

# ---- SAVE TO EXCEL WITH 3 SHEETS ----
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
    for sheet_name in ["normal", "sus", "evil"]:
        # write sheet
        samples[sheet_name].to_excel(writer, sheet_name=sheet_name, index=False)
print(f"\n✅ Saved Excel with 3 sheets at: {output_excel}")
print("Sheet row counts:")
for k, v in samples.items():
    print(f" - {k}: {len(v):,}")
