#!/usr/bin/env python3
"""
clean_linux_process_data.py

Usage:
    python clean_linux_process_data.py --input_dir ./data_folder --output_file ./cleaned/linux_process_cleaned.csv

What it does:
- Reads all .csv files in `input_dir`
- Drops columns 'RTPR' and 'label' if present
- Drops rows with NULLs in the REQUIRED_COLUMNS (these are the fields required for TGN)
- Streams cleaned rows to output_file (appends per chunk)
- Prints and saves a JSON summary containing counts per 'type' and totals

Author: ChatGPT
"""

import os
import glob
import argparse
import pandas as pd
from collections import Counter
import json
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser(description="Clean Linux process CSVs for TGN")
    p.add_argument('--input_dir', required=True, help="Path to folder containing CSV files")
    p.add_argument('--output_file', required=True, help="Path for cleaned output CSV")
    p.add_argument('--summary_file', default=None, help="Optional path for JSON summary (defaults to output_file + .summary.json)")
    p.add_argument('--chunksize', type=int, default=200000, help="Rows per chunk to process (reduce if low memory). Default=200k")
    p.add_argument('--required_only', action='store_true',
                   help="If set, drop rows with nulls only in REQUIRED_COLUMNS; otherwise drop rows with any null")
    return p.parse_args()

# Columns we need for TGN (we will ensure these are NOT null)
REQUIRED_COLUMNS = [
    'ts','PID','TRUN','TSLPI','TSLPU','POLI','NICE','PRI','CPUNR',
    'Status','EXC','State','CPU','CMD','type'
]

# Irrelevant columns to drop if present
TO_DROP_IF_PRESENT = ['RTPR','label']

def process_files(input_dir, output_file, summary_file=None, chunksize=200000, required_only=True):
    csv_paths = sorted(glob.glob(os.path.join(input_dir, '*.csv')))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    # Prepare output
    first_write = True
    total_read = 0
    total_kept = 0
    type_counter = Counter()
    other_const_cols = set()

    for path in csv_paths:
        # Get number of rows quickly (optional): we will still stream
        print(f"\nProcessing file: {path}")
        reader = pd.read_csv(path, chunksize=chunksize, iterator=True, low_memory=False)
        for chunk in tqdm(reader, desc=f"Reading chunks from {os.path.basename(path)}"):
            total_read += len(chunk)

            # Drop irrelevant columns if present
            for c in TO_DROP_IF_PRESENT:
                if c in chunk.columns:
                    chunk = chunk.drop(columns=[c])

            # Normalize column names (strip spaces) to reduce small issues
            chunk.columns = [c.strip() for c in chunk.columns]

            # If required_only: drop rows with NULLs in REQUIRED_COLUMNS intersection
            if required_only:
                needed = [c for c in REQUIRED_COLUMNS if c in chunk.columns]
                if not needed:
                    # If none of the required columns present in this chunk, skip
                    print(f"  WARNING: none of REQUIRED_COLUMNS present in {path} (chunk). Skipping chunk.")
                    continue
                before = len(chunk)
                chunk = chunk.dropna(subset=needed)
                dropped = before - len(chunk)
            else:
                before = len(chunk)
                chunk = chunk.dropna()
                dropped = before - len(chunk)

            # If 'PID' present and you want to keep it for mapping later, keep it for now.
            # Optionally, user can create node_id later; script just ensures no nulls.
            # Ensure 'type' exists after drop; otherwise discard
            if 'type' not in chunk.columns:
                # nothing to count; skip chunk
                print("  WARNING: 'type' column missing in chunk after cleaning. Skipping chunk.")
                continue

            # Update counters
            total_kept += len(chunk)
            # Count types
            type_counts = chunk['type'].value_counts(dropna=False).to_dict()
            type_counter.update(type_counts)

            # Detect any constant columns inside this chunk (optional)
            # (We'll check for constant columns on a sample basis: if a column has a single unique value across chunk, record it.)
            for col in chunk.columns:
                if chunk[col].nunique(dropna=False) <= 1:
                    other_const_cols.add(col)

            # Write cleaned chunk to output_file (append)
            if first_write:
                chunk.to_csv(output_file, index=False, mode='w')
                first_write = False
            else:
                chunk.to_csv(output_file, index=False, header=False, mode='a')

    # Build summary
    summary = {
        "input_files_processed": len(csv_paths),
        "total_rows_read": int(total_read),
        "total_rows_kept": int(total_kept),
        "rows_dropped": int(total_read - total_kept),
        "type_counts": dict(type_counter),
        "possible_constant_columns_detected_in_chunks": sorted(list(other_const_cols)),
    }

    # Print summary
    print("\n=== CLEANING SUMMARY ===")
    print(f"Files processed        : {summary['input_files_processed']}")
    print(f"Rows read (total)      : {summary['total_rows_read']:,}")
    print(f"Rows kept (cleaned)    : {summary['total_rows_kept']:,}")
    print(f"Rows dropped           : {summary['rows_dropped']:,}")
    print("Counts per 'type' (kept rows):")
    for k,v in sorted(summary['type_counts'].items(), key=lambda x: -x[1]):
        print(f"  {k} : {v}")

    print("\nColumns that were constant within some processed chunks (may include trivial fields):")
    print(", ".join(summary['possible_constant_columns_detected_in_chunks'][:50]) or "None detected")

    # Save JSON summary
    if summary_file is None:
        summary_file = output_file + ".summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved cleaned CSV to: {output_file}")
    print(f"Saved summary to: {summary_file}")

    return summary

if __name__ == "__main__":
    args = parse_args()
    summary_file = args.summary_file or (args.output_file + ".summary.json")
    summary = process_files(
        input_dir=args.input_dir,
        output_file=args.output_file,
        summary_file=summary_file,
        chunksize=args.chunksize,
        required_only=args.required_only
    )
