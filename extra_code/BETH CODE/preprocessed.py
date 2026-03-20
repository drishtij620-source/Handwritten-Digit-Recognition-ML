#!/usr/bin/env python3
"""
preprocess_tgn_fixed_v2.py

Same logic as previous fixed script, but replaces LabelEncoder with a SafeLabelEncoder
that maps unseen labels to an explicit 'unknown' index when transforming the full dataset.

Usage:
    python preprocess_tgn_fixed_v2.py --data_dir ./data --out_dir ./processed --train_frac 0.8
"""
import os
import glob
import ast
import json
import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import joblib
from tqdm import tqdm

# ----------------------------
# SafeLabelEncoder wrapper
# ----------------------------
class SafeLabelEncoder:
    """
    Fit on training labels only. When transforming, unseen labels are mapped to unknown_index.
    Stores:
      - classes_: list of known classes (in training)
      - unknown_index: integer index reserved for unseen labels
    Methods:
      - fit(values_list)
      - transform(series_or_list) -> numpy array of ints
      - fit_transform(...)
    """
    def __init__(self):
        self.classes_ = []
        self.mapping = {}
        self.unknown_index = None

    def fit(self, values):
        # values: iterable of training string labels (unique will be considered)
        unique_vals = list(pd.Series(values).dropna().astype(str).unique())
        self.classes_ = unique_vals
        self.mapping = {v: i for i, v in enumerate(self.classes_)}
        self.unknown_index = len(self.classes_)  # unknown maps to this
        return self

    def transform(self, values):
        # values: pd.Series or list-like
        s = pd.Series(values).astype(str)
        # use mapping.get with default unknown_index
        return s.map(lambda x: self.mapping.get(x, self.unknown_index)).astype(int).to_numpy()

    def fit_transform(self, values):
        self.fit(values)
        return self.transform(values)

    def to_dict(self):
        return {'classes_': self.classes_, 'unknown_index': self.unknown_index}

    @classmethod
    def from_dict(cls, d):
        obj = cls()
        obj.classes_ = d.get('classes_', [])
        obj.mapping = {v: i for i, v in enumerate(obj.classes_)}
        obj.unknown_index = d.get('unknown_index', len(obj.classes_))
        return obj

# ----------------------------
# Feature extraction utilities
# ----------------------------
def safe_literal_eval(s):
    if pd.isna(s):
        return []
    try:
        return ast.literal_eval(s)
    except Exception:
        # fallback: try replace single quotes -> double quotes
        try:
            return ast.literal_eval(s.replace("'", '"'))
        except Exception:
            return []

def extract_args_features(args_list):
    """
    args_list: list of dict-like entries (after ast.literal_eval)
    returns: dict of extracted features (fd, dirfd, pathname flags, dev, inode, pid, sig, count, pathname_len, is_proc, is_usr, is_lib, is_etc, is_home)
    """
    out = {
        'fd': np.nan,
        'dirfd': np.nan,
        'dev': np.nan,
        'inode': np.nan,
        'pid': np.nan,
        'sig': np.nan,
        'count': np.nan,
        'pathname_len': 0,
        'pathname_is_proc': 0,
        'pathname_is_usr': 0,
        'pathname_is_lib': 0,
        'pathname_is_etc': 0,
        'pathname_is_home': 0,
        'flags_len': 0,
    }
    if not args_list:
        return out
    # if args_list is not list, bail
    if not isinstance(args_list, (list, tuple)):
        return out

    # iterate
    for entry in args_list:
        try:
            if isinstance(entry, dict):
                name = entry.get('name', '').lower()
                val = entry.get('value', None)
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                name = str(entry[0]).lower()
                val = entry[1]
            else:
                continue

            if name in ('fd',):
                try:
                    out['fd'] = int(val)
                except:
                    pass
            elif name in ('dirfd',):
                try:
                    out['dirfd'] = int(val)
                except:
                    pass
            elif name in ('dev',):
                try:
                    out['dev'] = float(val)
                except:
                    pass
            elif name in ('inode',):
                try:
                    out['inode'] = float(val)
                except:
                    pass
            elif name in ('pid',):
                try:
                    out['pid'] = float(val)
                except:
                    pass
            elif name in ('sig',):
                try:
                    out['sig'] = float(val)
                except:
                    pass
            elif name in ('count',):
                try:
                    out['count'] = float(val)
                except:
                    pass
            elif name in ('pathname', 'path', 'pathname_value'):
                if val is None:
                    continue
                path = str(val)
                out['pathname_len'] = len(path)
                if path.startswith('/proc') or '/proc/' in path:
                    out['pathname_is_proc'] = 1
                if path.startswith('/usr') or '/usr/' in path:
                    out['pathname_is_usr'] = 1
                if '/lib/' in path or path.startswith('/lib'):
                    out['pathname_is_lib'] = 1
                if '/etc/' in path or path.startswith('/etc'):
                    out['pathname_is_etc'] = 1
                if '/home/' in path or path.startswith('/home'):
                    out['pathname_is_home'] = 1
            elif name in ('flags',):
                s = str(val) if val is not None else ''
                out['flags_len'] = len(s)
        except Exception:
            continue
    return out

# ----------------------------
# Main preprocessing
# ----------------------------
def main(data_dir, out_dir, train_frac=0.8, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    if len(csv_files) == 0:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    # read and concat
    dfs = []
    for f in csv_files:
        if verbose:
            print("Reading", f)
        df = pd.read_csv(f, low_memory=False)
        # ensure columns present - if user used slightly different names, try to normalize
        col_map = {}
        for c in df.columns:
            lc = c.strip().lower()
            if lc.startswith('timestamp'):
                col_map[c] = 'timestamp'
            elif lc.startswith('processid'):
                col_map[c] = 'processId'
            elif lc.startswith('parentpro'):
                col_map[c] = 'parentProcessId'
            elif lc.startswith('userid'):
                col_map[c] = 'userId'
            elif lc.startswith('processname'):
                col_map[c] = 'processName'
            elif lc.startswith('eventid'):
                col_map[c] = 'eventId'
            elif lc.startswith('eventname'):
                col_map[c] = 'eventName'
            elif lc.startswith('argsnum'):
                col_map[c] = 'argsNum'
            elif lc.startswith('return'):
                col_map[c] = 'returnValue'
            elif lc.strip().lower() == 'args':
                col_map[c] = 'args'
            elif lc.strip().lower() in ('sus','suspicious'):
                col_map[c] = 'sus'
            elif lc.strip().lower() == 'evil':
                col_map[c] = 'evil'
            elif lc.strip().lower() in ('class_label','classlabel','class'):
                col_map[c] = 'class_label'
        df = df.rename(columns=col_map)
        expected = ['timestamp','processId','parentProcessId','userId','processName',
                    'eventId','eventName','argsNum','returnValue','args','sus','evil','class_label']
        for c in expected:
            if c not in df.columns:
                df[c] = pd.NA
        dfs.append(df[expected])
    data = pd.concat(dfs, ignore_index=True)

    # basic dtype fixes
    for col in ['timestamp','processId','parentProcessId','userId','eventId','argsNum','returnValue','sus','evil']:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    data['parentProcessId'] = data['parentProcessId'].fillna(0).astype(int)
    data['processId'] = data['processId'].fillna(0).astype(int)

    # parse args column and extract features
    extracted_feats = []
    if verbose:
        print("Parsing args column and extracting features...")
    for s in tqdm(data['args'].fillna('[]').tolist()):
        al = safe_literal_eval(s)
        feats = extract_args_features(al)
        extracted_feats.append(feats)
    ext_df = pd.DataFrame(extracted_feats)
    data = pd.concat([data.reset_index(drop=True), ext_df.reset_index(drop=True)], axis=1)

    # create additional engineered features
    if verbose:
        print("Creating engineered features...")

    data['ts_rel'] = data['timestamp'] - data['timestamp'].min()
    data = data.sort_values(['processId','timestamp']).reset_index(drop=True)
    data['prev_ts'] = data.groupby('processId')['timestamp'].shift(1)
    data['dt_from_prev'] = data['timestamp'] - data['prev_ts']
    data['dt_from_prev'] = data['dt_from_prev'].fillna(0)

    # preserve original class_label text column (do not overwrite)
    data['class_label'] = data['class_label'].astype(str)

    # label mapping (numeric) — keep same mapping but maintain original text too
    class_map = {'normal':0, 'sus':1, 'suspicious':1, 'evil':2}
    data['label'] = data['class_label'].str.lower().map(class_map)
    data['label'] = data['label'].fillna(-1).astype(int)

    # ---------- Temporal train split for fitting encoders/scalers ----------
    if verbose:
        print(f"Computing temporal train split with train_frac={train_frac} ...")
    data = data[pd.notna(data['timestamp'])].copy()
    cutoff = data['timestamp'].quantile(train_frac)
    if verbose:
        print(f"Temporal cutoff timestamp = {cutoff:.6f}")
    train_mask_data = data['timestamp'] <= cutoff

    # categorical encoding for processName and eventName, fitted on training split only using SafeLabelEncoder
    if verbose:
        print("Encoding categorical columns (processName, eventName) using training split only (safe to unseen labels)...")
    encoders = {}
    for col in ['processName','eventName']:
        encoder = SafeLabelEncoder()
        data[col] = data[col].fillna('unknown').astype(str)
        train_vals = data.loc[train_mask_data, col].astype(str).tolist()
        if len(train_vals) == 0:
            # fallback: fit on full column
            encoder.fit(data[col].unique().tolist())
        else:
            encoder.fit(pd.Series(train_vals).unique().tolist())
        # transform entire column safely (unseen -> unknown_index)
        data[f'{col}_enc'] = encoder.transform(data[col].astype(str))
        encoders[col] = encoder

    # Build edge list: parentProcessId -> processId
    if verbose:
        print("Building edge list (parentProcessId -> processId)...")
    edges = data[['parentProcessId','processId','timestamp','label','class_label']].copy()
    edges = edges.rename(columns={'parentProcessId':'src','processId':'dst','timestamp':'ts','class_label':'class_label_text'})

    # Edge features columns to include (numeric)
    numeric_edge_cols = [
        'eventId','argsNum','returnValue','fd','dirfd','dev','inode','pid','sig','count',
        'pathname_len','pathname_is_proc','pathname_is_usr','pathname_is_lib','pathname_is_etc','pathname_is_home',
        'flags_len','ts_rel','dt_from_prev'
    ]
    for c in numeric_edge_cols:
        if c not in data.columns:
            data[c] = np.nan

    # attach edge features to edges
    edges = pd.concat([edges.reset_index(drop=True), data[numeric_edge_cols].reset_index(drop=True)], axis=1)

    # attach categorical encoded fields to edges
    edges['processName_enc'] = data['processName_enc']
    edges['eventName_enc'] = data['eventName_enc']

    # ---------- Ensure strictly increasing timestamps per src ----------
    if verbose:
        print("Ensuring strictly increasing timestamps per src (reordering + tiny nudges where needed)...")
    edges = edges.sort_values(['src','ts']).reset_index(drop=True)

    eps = 1e-6
    last_ts = {}
    ts_list = edges['ts'].tolist()
    src_list = edges['src'].tolist()
    new_ts = []
    for src, ts in zip(src_list, ts_list):
        if src not in last_ts:
            last_ts[src] = ts
            new_ts.append(ts)
        else:
            if pd.isna(ts):
                ts = last_ts[src] + eps
            if ts <= last_ts[src]:
                ts = last_ts[src] + eps
            new_ts.append(ts)
            last_ts[src] = ts
    edges['ts'] = new_ts

    # ---------- Node-level aggregation ----------
    if verbose:
        print("Aggregating node (processId) features...")
    node_groups = data.groupby('processId')
    node_feats = pd.DataFrame({
        'node_id': list(node_groups.groups.keys()),
        'node_event_count': node_groups.size().values,
        'node_ts_first': node_groups['timestamp'].min().values,
        'node_ts_last': node_groups['timestamp'].max().values,
        'node_ts_mean': node_groups['timestamp'].mean().values,
        'node_returnValue_mean': node_groups['returnValue'].mean().values,
        'node_argsNum_mean': node_groups['argsNum'].mean().values,
        'node_fd_mean': node_groups['fd'].mean().values,
        'node_dirfd_mean': node_groups['dirfd'].mean().values,
        'node_label_mode': node_groups['label'].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else -1).values,
        'node_processName_mode_enc': node_groups['processName_enc'].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else -1).values,
        'node_eventName_mode_enc': node_groups['eventName_enc'].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else -1).values,
        # Preserve textual label mode per node (most common class_label text)
        'node_label_text': node_groups['class_label'].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else '').values,
    })

    node_feats = node_feats.fillna(0)

    # ---------- Fit scalers on training split only (temporal) ----------
    if verbose:
        print("Fitting scalers on temporal training data only to avoid leakage...")
    train_mask_edges = edges['ts'] <= cutoff
    node_train_mask = node_feats['node_ts_first'] <= cutoff

    edge_num = edges[numeric_edge_cols].fillna(0).astype(float)
    node_num_cols = [c for c in node_feats.columns if c.startswith('node_') and c != 'node_id' and c != 'node_label_text']
    node_num = node_feats[node_num_cols].fillna(0).astype(float)

    if train_mask_edges.sum() >= 1:
        minmax = MinMaxScaler()
        minmax.fit(edge_num.loc[train_mask_edges])
    else:
        if verbose:
            print("Warning: no edges in training split; fitting MinMax on full edge set as fallback.")
        minmax = MinMaxScaler()
        minmax.fit(edge_num)

    if node_train_mask.sum() >= 1:
        stdsc = StandardScaler()
        stdsc.fit(node_num.loc[node_train_mask])
    else:
        if verbose:
            print("Warning: no nodes in training split; fitting StandardScaler on full node set as fallback.")
        stdsc = StandardScaler()
        stdsc.fit(node_num)

    edges_scaled = minmax.transform(edge_num)
    edges_scaled_df = pd.DataFrame(edges_scaled, columns=[f'{c}_mm' for c in numeric_edge_cols])

    node_scaled = stdsc.transform(node_num)
    node_scaled_df = pd.DataFrame(node_scaled, columns=[f'{c}_std' for c in node_num_cols])

    # combine scaled into final outputs
    edges_out = pd.concat([edges[['src','dst','ts','label','class_label_text','processName_enc','eventName_enc']].reset_index(drop=True),
                           edges_scaled_df.reset_index(drop=True)], axis=1)

    node_out = pd.concat([node_feats[['node_id']].reset_index(drop=True),
                          node_feats[node_num_cols].reset_index(drop=True),
                          node_scaled_df.reset_index(drop=True),
                          node_feats[['node_label_text']].reset_index(drop=True)], axis=1)

    # Save outputs
    edges_csv = os.path.join(out_dir, 'edges.csv')
    node_csv = os.path.join(out_dir, 'node_features.csv')
    print("Writing:", edges_csv)
    edges_out.to_csv(edges_csv, index=False)
    print("Writing:", node_csv)
    node_out.to_csv(node_csv, index=False)

    # Save encoders and scalers (safe encoders fitted on training split only)
    enc_and_scalers = {
        'label_map': class_map,
        'processName_encoder': encoders['processName'].to_dict(),
        'eventName_encoder': encoders['eventName'].to_dict(),
        'minmax_scaler_edge_numeric': minmax,
        'standard_scaler_node_numeric': stdsc,
        'numeric_edge_cols': numeric_edge_cols,
        'node_num_cols': node_num_cols,
        'temporal_cutoff': float(cutoff),
        'train_frac': float(train_frac)
    }
    joblib.dump(enc_and_scalers, os.path.join(out_dir, 'encoders_and_scalers.joblib'))

    # Save metadata
    meta = {
        'num_rows_input': len(data),
        'num_edges': len(edges_out),
        'num_nodes': len(node_out),
        'edge_columns': list(edges_out.columns),
        'node_columns': list(node_out.columns),
        'label_map': class_map,
        'notes': ('src->dst uses parentProcessId->processId; label per row from class_label; '
                  'encoders/scalers fitted on temporal train split; timestamps per src made strictly increasing via tiny nudges.')
    }
    with open(os.path.join(out_dir, 'metadata.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)

    if verbose:
        print("Preprocessing complete. Outputs saved to", out_dir)
        print("Edges shape:", edges_out.shape)
        print("Node features shape:", node_out.shape)
        print("Saved encoders/scalers to encoders_and_scalers.joblib")
        print("Temporal cutoff:", cutoff)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocess CSV logs for TGN/TGAT models (fixed v2)")
    parser.add_argument('--data_dir', type=str, default='./DATA_60000', help='Folder containing class CSVs')
    parser.add_argument('--out_dir', type=str, default='./processed_60000', help='Output folder')
    parser.add_argument('--train_frac', type=float, default=0.8, help='Temporal fraction for training split (fit scalers/encoders)')
    args = parser.parse_args()
    main(args.data_dir, args.out_dir, train_frac=args.train_frac)
