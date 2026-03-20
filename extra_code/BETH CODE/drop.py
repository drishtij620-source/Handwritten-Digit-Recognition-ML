import os
import pandas as pd

# === CONFIGURATION ===
input_folder = "./MAIN_DATA"        # Folder containing your 4–5 CSV files
output_folder = "processed_data_60000" # Folder where cleaned files will be saved

# Columns to keep (important for deep learning)
important_columns = [
    "timestamp",
    "processId",
    "parentProcessId",
    "userId",
    "processName",
    "eventName",
    "eventId",
    "argsNum",
    "returnValue",
    "args",
    "sus",
    "evil"
]

# === CREATE OUTPUT FOLDER IF NOT EXISTS ===
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# === READ & MERGE ALL CSV FILES ===
all_dataframes = []
for filename in os.listdir(input_folder):
    if filename.endswith(".csv"):
        file_path = os.path.join(input_folder, filename)
        print(f"Processing: {filename}")
        
        # Read CSV file
        df = pd.read_csv(file_path)
        
        # Drop irrelevant columns (keep only important ones)
        df = df[[col for col in df.columns if col in important_columns]]
        
        # Save cleaned version of each file
        cleaned_path = os.path.join(output_folder, f"cleaned_{filename}")
        df.to_csv(cleaned_path, index=False)
        
        all_dataframes.append(df)

# === MERGE ALL CLEANED FILES INTO ONE ===
merged_df = pd.concat(all_dataframes, ignore_index=True)

# === SAVE FINAL MERGED CLEAN DATASET ===
merged_output_path = os.path.join(output_folder, "merged_cleaned_beth.csv")
merged_df.to_csv(merged_output_path, index=False)

print("\n✅ All files processed successfully!")
print(f"Final merged dataset saved at: {merged_output_path}")
print(f"Total records: {len(merged_df)}")
