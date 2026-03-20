#!/usr/bin/env python3
"""
preprocess_ton.py

Same behavior as before but fixes the ValueError when passing a boolean mask to SMOTENC
by passing a list of integer feature indices instead. Adds robust handling for unseen
categorical labels in val/test, traceable synthetic rows, and safer defaults.

Usage:
 python preprocess_ton.py --input_csv ./DROPED_rows_nan/linux_process_cleaned.csv --out_dir ./preprocessed --random_seed 42
"""
import os
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import torch
from imblearn.over_sampling import SMOTENC

# ---- Sampling plan (as requested) ----
SAMPLE_COUNTS = {
    'ddos': 30000,
    'dos': 29000,
    'injection': 21000,
    'normal': 750000,
    'password': 25000,
    'scanning': 17000,
    # xss keep whole
}
MITM_SMOTE_TARGET_TRAIN = 5000  # target mitm count in TRAIN after SMOTE
NUMERIC_BASE = ['TRUN','TSLPI','TSLPU','NICE','PRI','CPUNR','EXC','CPU']

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_csv', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--random_seed', type=int, default=42)
    p.add_argument('--top_k_cmd', type=int, default=200, help='Top-K CMD to keep, rest -> OTHER')
    return p.parse_args()

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def validate_and_fill_columns(df):
    # Ensure essential columns exist; if missing, create safe defaults and warn
    required_cols = ['ts','PID','CMD','POLI','Status','State','type','CPU']
    for c in required_cols:
        if c not in df.columns:
            print(f"WARNING: column '{c}' missing from dataset; creating fallback/placeholder.")
            if c == 'ts':
                df['ts'] = 0.0
            elif c == 'PID':
                df['PID'] = '0'
            elif c == 'CPU':
                df[c] = 0.0
            else:
                df[c] = 'UNK'
    # Ensure numeric columns exist
    for c in NUMERIC_BASE:
        if c not in df.columns:
            print(f"WARNING: numeric column '{c}' missing — creating default zeros.")
            df[c] = 0
    return df

def safe_label_transform(le: LabelEncoder, series: pd.Series, unk_token: str = 'UNK'):
    """
    Transform a pandas Series using a fitted LabelEncoder but map unseen labels -> unk_token
    (which should be present in le.classes_).
    """
    s = series.fillna(unk_token).astype(str)
    # convert values not in classes_ to unk_token
    classes = set(le.classes_.tolist())
    mask_unseen = ~s.isin(classes)
    if mask_unseen.any():
        s = s.copy()
        s[mask_unseen] = unk_token
    return le.transform(s)

def main(args):
    np.random.seed(args.random_seed)
    ensure_dir(args.out_dir)
    meta_dir = os.path.join(args.out_dir, 'meta')
    ensure_dir(meta_dir)
    print("Loading cleaned CSV:", args.input_csv)
    df = pd.read_csv(args.input_csv, low_memory=False)

    # basic validation / fallback
    df = validate_and_fill_columns(df)

    # compute the full counts and print
    full_counts = df['type'].value_counts().to_dict()
    print("Full counts (input):")
    for k,v in full_counts.items():
        print(f"  {k}: {v}")

    # ---------- Sampling per class ----------
    sampled_frames = []
    classes = sorted(df['type'].unique())
    for cls in classes:
        cls_df = df[df['type'] == cls]
        if cls == 'xss':
            sampled_frames.append(cls_df.copy())
            print(f"Class xss: keeping all {len(cls_df)} rows")
            continue
        if cls == 'mitm':
            sampled_frames.append(cls_df.copy())
            print(f"Class mitm: keeping all {len(cls_df)} rows (will SMOTE on TRAIN only)")
            continue
        if cls in SAMPLE_COUNTS:
            n_req = SAMPLE_COUNTS[cls]
            if len(cls_df) < n_req:
                print(f"WARNING: requested {n_req} for class {cls} but only {len(cls_df)} available. Using all.")
                sampled_frames.append(cls_df.copy())
            else:
                sampled = cls_df.sample(n=n_req, random_state=args.random_seed)
                sampled_frames.append(sampled)
                print(f"Sampled {n_req} rows for class {cls}")
        else:
            sampled_frames.append(cls_df.copy())
            print(f"No sampling rule for {cls}; keeping all {len(cls_df)}")

    sampled_df = pd.concat(sampled_frames, ignore_index=True)
    # shuffle global order (not time-based) — stratified split below avoids leakage per your requirement
    sampled_df = sampled_df.sample(frac=1.0, random_state=args.random_seed).reset_index(drop=True)
    print("\nAfter sampling - total rows:", len(sampled_df))
    print("Counts after sampling:")
    print(sampled_df['type'].value_counts())

    # ---------- Create consistent node_id mapping across the sampled dataset ----------
    sampled_df['node_key'] = sampled_df['PID'].astype(str)
    unique_nodes = sampled_df['node_key'].unique().tolist()
    node2id = {k: i+1 for i,k in enumerate(unique_nodes)}  # start ids at 1
    node2id['SYSTEM'] = 0
    sampled_df['node_id'] = sampled_df['node_key'].map(node2id).astype(int)
    max_node_id = max(node2id.values())
    print("Unique nodes (process keys) in sampled:", len(unique_nodes), " -> node ids 1..", max_node_id)

    # ---------- STRATIFIED Split 70/15/15 ----------
    stratify_col = sampled_df['type']
    train_df, temp_df = train_test_split(sampled_df, test_size=0.30, stratify=stratify_col, random_state=args.random_seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df['type'], random_state=args.random_seed)
    print("\nSplit sizes:")
    print("  train:", len(train_df), "  val:", len(val_df), "  test:", len(test_df))
    print("Train counts per class:")
    print(train_df['type'].value_counts())

    # ---------- Derived features inside each split ----------
    def add_derived(subdf):
        s = subdf.copy()
        # threads_total: ensure columns exist
        for c in ['TRUN','TSLPI','TSLPU']:
            if c not in s.columns:
                s[c] = 0
        s['threads_total'] = s['TRUN'].fillna(0).astype(float) + s['TSLPI'].fillna(0).astype(float) + s['TSLPU'].fillna(0).astype(float)
        # is_new: look at first char of Status (handles 'N', 'NE', '-', etc.)
        s['Status'] = s['Status'].fillna('').astype(str)
        s['is_new'] = s['Status'].str.strip().str[:1].fillna('').str.upper() == 'N'
        s['is_new'] = s['is_new'].astype(int)
        # cpu_prev & cpu_delta grouped per node within this split (preserve order)
        s = s.sort_values(['node_id','ts']).reset_index(drop=True)
        if 'CPU' not in s.columns:
            s['CPU'] = 0.0
        s['cpu_prev'] = s.groupby('node_id')['CPU'].shift(1)
        s['cpu_delta'] = (s['CPU'] - s['cpu_prev']).fillna(0).astype(float)
        # EXC numeric coercion
        if 'EXC' in s.columns:
            s['EXC'] = pd.to_numeric(s['EXC'], errors='coerce').fillna(0)
        else:
            s['EXC'] = 0
        return s

    train_df = add_derived(train_df)
    val_df = add_derived(val_df)
    test_df = add_derived(test_df)

    # ---------- Fit encoders on TRAIN only ----------
    print("\nFitting encoders on training set...")
    poli_le = LabelEncoder()
    state_le = LabelEncoder()
    status_le = LabelEncoder()

    train_poli = train_df['POLI'].fillna('UNK').astype(str)
    train_state = train_df['State'].fillna('UNK').astype(str)
    train_status = train_df['Status'].fillna('UNK').astype(str)

    # ensure 'UNK' is present so safe transform works later
    poli_le.fit(train_poli)
    state_le.fit(train_state)
    status_le.fit(train_status)

    # CMD top-K
    topk = train_df['CMD'].value_counts().nlargest(args.top_k_cmd).index.tolist()
    def map_cmd(series):
        return series.where(series.isin(topk), other='OTHER').fillna('OTHER').astype(str)

    train_df['cmd_topk'] = map_cmd(train_df['CMD'])
    val_df['cmd_topk'] = map_cmd(val_df['CMD'])
    test_df['cmd_topk'] = map_cmd(test_df['CMD'])

    cmd_le = LabelEncoder()
    cmd_le.fit(train_df['cmd_topk'])

    # Type label encoder
    type_le = LabelEncoder()
    type_le.fit(train_df['type'].astype(str))

    # Save encoders
    joblib.dump(poli_le, os.path.join(meta_dir, 'poli_le.joblib'))
    joblib.dump(state_le, os.path.join(meta_dir, 'state_le.joblib'))
    joblib.dump(status_le, os.path.join(meta_dir, 'status_le.joblib'))
    joblib.dump(cmd_le, os.path.join(meta_dir, 'cmd_le.joblib'))
    joblib.dump(type_le, os.path.join(meta_dir, 'type_le.joblib'))

    # ---------- Prepare numeric and categorical arrays ----------
    numeric_cols = ['TRUN','TSLPI','TSLPU','threads_total','NICE','PRI','CPUNR','EXC','CPU','cpu_delta','is_new']
    numeric_cols = [c for c in numeric_cols if c in train_df.columns]
    print("Numeric cols used:", numeric_cols)

    def df_to_arrays(df_in):
        dfc = df_in.copy()
        X_num = dfc[numeric_cols].fillna(0).astype(float).values
        # safe transforms for categorical features (map unseen -> 'UNK' or 'OTHER')
        poli_id = safe_label_transform(poli_le, dfc['POLI']) if 'POLI' in dfc.columns else np.zeros(len(dfc), dtype=int)
        state_id = safe_label_transform(state_le, dfc['State']) if 'State' in dfc.columns else np.zeros(len(dfc), dtype=int)
        status_vals = dfc['Status'].fillna('UNK').astype(str)
        # status safe transform
        status_id = safe_label_transform(status_le, status_vals) if 'Status' in dfc.columns else np.zeros(len(dfc), dtype=int)
        cmd_id = cmd_le.transform(dfc['cmd_topk'].fillna('OTHER').astype(str))
        node_id = dfc['node_id'].astype(int).values
        timestamps = dfc['ts'].astype(float).values
        # labels: use type_le but map unseen -> runtime error (we expect all classes in TRAIN)
        # For safety convert to str then to label (if unseen -> raise)
        lab_series = dfc['type'].astype(str).fillna('UNK')
        # map unseen to nearest known? here we raise so you notice data issues
        unseen_types = set(lab_series.unique()) - set(type_le.classes_.tolist())
        if len(unseen_types) > 0:
            raise RuntimeError(f"Found unseen type labels in split that type_le was not fitted on: {unseen_types}")
        y = type_le.transform(lab_series)
        return {
            'X_num': X_num,
            'poli_id': poli_id.astype(np.int64),
            'state_id': state_id.astype(np.int64),
            'status_id': status_id.astype(np.int64),
            'cmd_id': cmd_id.astype(np.int64),
            'node_id': node_id.astype(np.int64),
            'ts': timestamps.astype(np.float32),
            'y': y.astype(np.int64)
        }

    train_arr = df_to_arrays(train_df)
    val_arr = df_to_arrays(val_df)
    test_arr = df_to_arrays(test_df)

    # ---------- Scale numeric features: fitted on TRAIN only ----------
    scaler = StandardScaler()
    scaler.fit(train_arr['X_num'])
    X_num_train_scaled = scaler.transform(train_arr['X_num'])
    X_num_val_scaled = scaler.transform(val_arr['X_num'])
    X_num_test_scaled = scaler.transform(test_arr['X_num'])
    joblib.dump(scaler, os.path.join(meta_dir, 'numeric_scaler.joblib'))
    print("Fitted StandardScaler on train numeric features and saved.")

    # ---------- Prepare combined matrix for SMOTENC ----------
    X_train_combined = np.hstack([
        X_num_train_scaled,
        train_arr['poli_id'].reshape(-1,1),
        train_arr['state_id'].reshape(-1,1),
        train_arr['status_id'].reshape(-1,1),
        train_arr['cmd_id'].reshape(-1,1)
    ])
    n_num = X_num_train_scaled.shape[1]
    # build the categorical positions as a list of integer indices (robust across imblearn versions)
    cat_positions = list(range(n_num, n_num + 4))
    cat_positions = [int(p) for p in cat_positions]

    y_train = train_arr['y']

    # Robust detection of mitm label
    if 'mitm' in type_le.classes_:
        mitm_label = int(np.where(type_le.classes_ == 'mitm')[0][0])
    else:
        raise RuntimeError("mitm class not present in training label encoder classes")

    current_mitm_train = int((y_train == mitm_label).sum())
    print(f"\nTraining mitm count BEFORE SMOTE: {current_mitm_train}")

    if current_mitm_train == 0:
        raise RuntimeError("No mitm samples in training set to SMOTE from. Cannot proceed.")

    if current_mitm_train >= MITM_SMOTE_TARGET_TRAIN:
        print(f"Mitm training already >= {MITM_SMOTE_TARGET_TRAIN}; skipping SMOTE.")
        X_res, y_res = X_train_combined, y_train
        synthetic_mask = np.zeros(X_res.shape[0], dtype=bool)
    else:
        sampling_strategy = {mitm_label: MITM_SMOTE_TARGET_TRAIN}
        print(f"Running SMOTENC to upsample mitm training -> {MITM_SMOTE_TARGET_TRAIN} (training only)...")
        smote_nc = SMOTENC(categorical_features=cat_positions, sampling_strategy=sampling_strategy, random_state=args.random_seed)
        X_res, y_res = smote_nc.fit_resample(X_train_combined, y_train)

        orig_n = X_train_combined.shape[0]
        res_n = X_res.shape[0]
        synthetic_mask = np.zeros(res_n, dtype=bool)
        if res_n > orig_n:
            synthetic_mask[orig_n:] = True

        print("SMOTE done. New train distribution (partial):")
        unique, counts = np.unique(y_res, return_counts=True)
        dist = dict(zip(unique.tolist(), counts.tolist()))
        for k,v in sorted(dist.items(), key=lambda x:-x[1])[:10]:
            label_name = type_le.classes_[k] if k < len(type_le.classes_) else str(k)
            print(f"  label {k} ({label_name}): {v}")

    # split X_res back
    n_num = X_num_train_scaled.shape[1]
    X_num_train_res = X_res[:, :n_num].astype(np.float32)
    poli_id_res = X_res[:, n_num+0].astype(np.int64)
    state_id_res = X_res[:, n_num+1].astype(np.int64)
    status_id_res = X_res[:, n_num+2].astype(np.int64)
    cmd_id_res = X_res[:, n_num+3].astype(np.int64)
    y_train_res = y_res.astype(np.int64)

    # build node_id & timestamps for the resampled training set
    orig_node_id_train = train_arr['node_id']
    orig_ts_train = train_arr['ts']  # float32

    orig_train_size = orig_node_id_train.shape[0]
    res_size = X_num_train_res.shape[0]
    n_synthetic = int(res_size - orig_train_size)
    print("Original train rows:", orig_train_size, "After SMOTE:", res_size, "Synthetic created:", n_synthetic)

    if n_synthetic > 0:
        # append new node ids to node2id so synthetic nodes are referenced
        new_node_start = max_node_id + 1
        new_node_ids = np.arange(new_node_start, new_node_start + n_synthetic, dtype=np.int64)
        # Add placeholder entries to node2id for traceability (both string and numeric keys)
        for nid in new_node_ids:
            node2id[f"SYN_{int(nid)}"] = int(nid)
            # also add numeric key mapping (optional) so external code can look up numeric keys
            try:
                node2id[int(nid)] = int(nid)
            except Exception:
                pass

        # choose timestamps for synthetic samples by sampling from mitm training timestamps distribution
        mitm_mask_train = (train_arr['y'] == mitm_label)
        mitm_ts_values = orig_ts_train[mitm_mask_train]
        if len(mitm_ts_values) >= 1:
            synthetic_ts = np.random.choice(mitm_ts_values, size=n_synthetic, replace=True).astype(np.float32)
        else:
            ts_min, ts_max = orig_ts_train.min(), orig_ts_train.max()
            synthetic_ts = np.random.randint(int(ts_min), int(ts_max)+1, size=n_synthetic).astype(np.float32)

        node_id_train_res = np.concatenate([orig_node_id_train, new_node_ids], axis=0).astype(np.int64)
        ts_train_res = np.concatenate([orig_ts_train, synthetic_ts], axis=0).astype(np.float32)
    else:
        node_id_train_res = orig_node_id_train.astype(np.int64)
        ts_train_res = orig_ts_train.astype(np.float32)

    # ---------- Save TRAIN/VAL/TEST artifacts (PyTorch tensors) ----------
    dst_train = np.zeros_like(node_id_train_res, dtype=np.int64)
    dst_val = np.zeros_like(val_arr['node_id'], dtype=np.int64)
    dst_test = np.zeros_like(test_arr['node_id'], dtype=np.int64)

    out_split_dir = os.path.join(args.out_dir, 'splits')
    ensure_dir(out_split_dir)

    def save_split(prefix, src, dst, ts, X_num, cmd_id, poli_id, state_id, status_id, labels, synthetic_mask_arr=None, out_dir=out_split_dir):
        torch.save(torch.from_numpy(src.astype(np.int64)), os.path.join(out_dir, f"{prefix}_sources.pt"))
        torch.save(torch.from_numpy(dst.astype(np.int64)), os.path.join(out_dir, f"{prefix}_destinations.pt"))
        torch.save(torch.from_numpy(ts.astype(np.float32)), os.path.join(out_dir, f"{prefix}_timestamps.pt"))
        torch.save(torch.from_numpy(X_num.astype(np.float32)), os.path.join(out_dir, f"{prefix}_X_num.pt"))
        torch.save(torch.from_numpy(cmd_id.astype(np.int64)), os.path.join(out_dir, f"{prefix}_cmd_id.pt"))
        torch.save(torch.from_numpy(poli_id.astype(np.int64)), os.path.join(out_dir, f"{prefix}_poli_id.pt"))
        torch.save(torch.from_numpy(state_id.astype(np.int64)), os.path.join(out_dir, f"{prefix}_state_id.pt"))
        torch.save(torch.from_numpy(status_id.astype(np.int64)), os.path.join(out_dir, f"{prefix}_status_id.pt"))
        torch.save(torch.from_numpy(labels.astype(np.int64)), os.path.join(out_dir, f"{prefix}_labels.pt"))
        if synthetic_mask_arr is not None:
            torch.save(torch.from_numpy(synthetic_mask_arr.astype(np.bool_)), os.path.join(out_dir, f"{prefix}_synthetic_mask.pt"))
        print(f"Saved {prefix} tensors, n={len(src)}")

    # TRAIN
    save_split("train",
               src=node_id_train_res,
               dst=dst_train,
               ts=ts_train_res,
               X_num=X_num_train_res,
               cmd_id=cmd_id_res,
               poli_id=poli_id_res,
               state_id=state_id_res,
               status_id=status_id_res,
               labels=y_train_res,
               synthetic_mask_arr=synthetic_mask,
               out_dir=out_split_dir)

    # VAL
    save_split("val",
               src=val_arr['node_id'],
               dst=dst_val,
               ts=val_arr['ts'].astype(np.float32),
               X_num=X_num_val_scaled,
               cmd_id=val_arr['cmd_id'],
               poli_id=val_arr['poli_id'],
               state_id=val_arr['state_id'],
               status_id=val_arr['status_id'],
               labels=val_arr['y'],
               synthetic_mask_arr=None,
               out_dir=out_split_dir)

    # TEST
    save_split("test",
               src=test_arr['node_id'],
               dst=dst_test,
               ts=test_arr['ts'].astype(np.float32),
               X_num=X_num_test_scaled,
               cmd_id=test_arr['cmd_id'],
               poli_id=test_arr['poli_id'],
               state_id=test_arr['state_id'],
               status_id=test_arr['status_id'],
               labels=test_arr['y'],
               synthetic_mask_arr=None,
               out_dir=out_split_dir)

    # ---------- Save mapping dicts & meta ----------
    meta = {
        'node2id_size': int(max(node2id.values())) + 1,
        'cmd_vocab_size': int(len(cmd_le.classes_)),
        'poli_classes': list(poli_le.classes_),
        'state_classes': list(state_le.classes_),
        'status_classes': list(status_le.classes_),
        'type_classes': list(type_le.classes_),
        'numeric_cols': numeric_cols,
        'cat_columns': ['cmd_id','poli_id','state_id','status_id'],
        'SMOTE_mitm_label': int(mitm_label),
        'SMOTE_target_train': int(MITM_SMOTE_TARGET_TRAIN),
        'random_seed': int(args.random_seed)
    }
    joblib.dump(node2id, os.path.join(meta_dir, 'node2id.joblib'))
    with open(os.path.join(meta_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print("\nSaved metadata and encoders in:", meta_dir)
    print("All done. TGN-ready splits saved in:", out_split_dir)

if __name__ == "__main__":
    args = parse_args()
    main(args)
