import pandas as pd
import os

# ====== USER SECTION (only edit input_csv_path) ======
input_csv_path = r"D:/BETH/DROPED_rows_nan/linux_process_cleaned.csv"   # <-- only give CSV file path here
output_folder = r"D:/BETH/without duplicate TON"            # already created EMPTY folder
# =====================================================

# Create output file path
output_file = os.path.join(output_folder, "without duplicate TON.csv")

# Load CSV
df = pd.read_csv(input_csv_path)

# Count duplicate rows
duplicate_count = df.duplicated().sum()
print(f"Found duplicate rows: {duplicate_count}")

# Remove duplicates
df_cleaned = df.drop_duplicates()

# Save cleaned CSV
df_cleaned.to_csv(output_file, index=False)

print("\n✔ Duplicate cleaning completed")
print(f"📌 Cleaned file saved to: {output_file}")
print(f"📊 Original rows: {len(df)}")
print(f"📉 Rows after cleaning: {len(df_cleaned)}")
