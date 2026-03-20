#!/usr/bin/env python3
"""
train_tgn_fixed_final.py  (UPDATED DATA LOADING -> uses preprocessed splits)

Loads preprocessed tensors from <processed_dir>/splits and metadata from <processed_dir>/meta
and trains the same TGN-style model as before. Architecture/learning logic unchanged.

Key changes (to avoid leakage / match your preprocessing):
 - Loads train/val/test tensors from processed_dir/splits/*.pt
 - Concatenates (train, val, test) in the same order and records original split membership
 - Sorts by timestamp for chronological replay but uses orig_split membership to build train/val/test indices
 - Aggregates node features using only training events (orig_split == 0)
 - Builds categorical embeddings for cmd_id/poli_id/state_id/status_id when present
 - Replaces cross-entropy loss with Focal Loss (with per-class alpha computed from TRAIN distribution)
 - Keeps all training/eval/model and plotting code otherwise unchanged

CHANGES vs previous:
 - Precompute categorical/numeric edge tensors once and store on device (no per-batch to_numpy())
 - Remap missing/negative categorical IDs so 0 is reserved as padding index, embeddings consistent
 - Save lighter checkpoints (no memory_snapshot in per-epoch ckpt). Save memory snapshot separately at end.
 - Add reproducibility flags and random.seed usage
 - Use logging for info messages
"""
import os
import time
import json
import argparse
import random
import logging
from collections import defaultdict

import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from sklearn.metrics import precision_recall_fscore_support, classification_report, roc_auc_score, roc_curve, auc
from sklearn.preprocessing import label_binarize

# configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ------------------------
# Models / Utils
# ------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dims, out_dim=None, dropout=0.1, activate_last=False):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            last = h
        self.hidden = nn.Sequential(*layers)
        if out_dim is not None:
            self.final = nn.Linear(last, out_dim)
        else:
            self.final = None
        self.activate_last = activate_last
        if activate_last and self.final is not None:
            self.act_final = nn.ReLU()
        else:
            self.act_final = None

    def forward(self, x):
        h = self.hidden(x)
        if self.final is not None:
            out = self.final(h)
            if self.activate_last and self.act_final is not None:
                out = self.act_final(out)
            return out
        return h

    def get_hidden(self, x):
        # return penultimate hidden representation (before final)
        return self.hidden(x)

def time_encoding_scalar(ts, max_ts, device):
    """
    ts: tensor shape (B,) (float)
    returns: tensor shape (B,2) on same device
    """
    if max_ts <= 0:
        norm = torch.zeros_like(ts, device=device)
    else:
        norm = ts / float(max_ts)
    enc = torch.stack([torch.sin(2 * torch.pi * norm), torch.cos(2 * torch.pi * norm)], dim=1)
    return enc

def empty_emb(B, device, dtype=torch.float32):
    """
    Return a (B,0) zero-tensor on the given device with consistent dtype.
    Use when an embedding is absent.
    """
    return torch.zeros((B, 0), dtype=dtype, device=device)

# ------------------------
# Focal loss implementation
# ------------------------
def focal_loss(logits, targets, alpha=None, gamma=2.0, reduction='mean'):
    """
    logits: Tensor (B, C)
    targets: LongTensor (B,) with class indices
    alpha: None or Tensor (C,) giving per-class weights (on same device as logits)
    gamma: focusing parameter
    reduction: 'mean' or 'sum' or 'none'
    Returns: scalar loss (or per-sample if reduction='none')
    """
    # log probabilities for stability
    logpt = F.log_softmax(logits, dim=1)  # (B,C)
    # gather log-prob of true class
    targets = targets.long()
    logpt_true = logpt.gather(1, targets.unsqueeze(1)).squeeze(1)  # (B,)
    pt_true = logpt_true.exp()  # (B,)
    if alpha is not None:
        # alpha must be tensor indexed by targets
        if isinstance(alpha, (list, tuple, np.ndarray)):
            alpha_t = torch.tensor(alpha, dtype=logpt_true.dtype, device=logpt_true.device)
        else:
            alpha_t = alpha.to(logpt_true.device)
        at = alpha_t[targets]
    else:
        at = torch.ones_like(pt_true, device=logpt_true.device)
    loss = - at * ((1.0 - pt_true) ** gamma) * logpt_true
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss  # per-sample

# ------------------------
# Memory replay utility
# ------------------------
@torch.no_grad()
def build_memory_snapshot(n_nodes, mem_dim, mem_init_proj, node_feats_tensor,
                          src_idx_t, dst_idx_t, edge_feat_tensor_all,
                          msg_net, gru_cell, train_indices, batch_size, device,
                          cat_embs=None, cat_tensors=None):
    """
    Build memory by replaying events indexed by train_indices in chronological order.
    cat_embs: list of tuples (colname, emb_module, dim) used in same order everywhere
    cat_tensors: dict mapping colname -> torch.LongTensor of per-edge remapped categorical indices on device
    """
    memory = torch.zeros((n_nodes, mem_dim), device=device)
    with torch.no_grad():
        memory[:node_feats_tensor.shape[0]] = mem_init_proj(node_feats_tensor).detach()

    def build_cat_emb_for_bidx(bidx):
        if not cat_embs or cat_tensors is None:
            return empty_emb(bidx.size(0), device)
        cat_list = []
        for colname, emb_mod, _ in cat_embs:
            sel = cat_tensors[colname][bidx]  # already on device and remapped
            cat_list.append(emb_mod(sel))
        if len(cat_list) == 0:
            return empty_emb(bidx.size(0), device)
        return torch.cat(cat_list, dim=1)

    for start in range(0, len(train_indices), batch_size):
        bidx = train_indices[start:start+batch_size]
        bidx = torch.as_tensor(bidx, dtype=torch.long, device=device)

        s_idx = src_idx_t[bidx]
        d_idx = dst_idx_t[bidx]
        edge_num = edge_feat_tensor_all[bidx]
        cat_emb_batch = build_cat_emb_for_bidx(bidx)
        edge_f = torch.cat([edge_num, cat_emb_batch], dim=1)

        s_mem = memory[s_idx]
        d_mem = memory[d_idx]

        msg_src_in = torch.cat([s_mem, d_mem, edge_f], dim=1)
        msg_src = msg_net(msg_src_in)
        unique_src, inv_src = torch.unique(s_idx, return_inverse=True)
        agg_src = torch.zeros((unique_src.size(0), msg_src.size(1)), device=device)
        agg_src.index_add_(0, inv_src, msg_src)
        old_mem_src = memory[unique_src]
        new_mem_src = gru_cell(agg_src, old_mem_src)
        memory[unique_src] = new_mem_src

        msg_dst_in = torch.cat([d_mem, s_mem, edge_f], dim=1)
        msg_dst = msg_net(msg_dst_in)
        unique_dst, inv_dst = torch.unique(d_idx, return_inverse=True)
        agg_dst = torch.zeros((unique_dst.size(0), msg_dst.size(1)), device=device)
        agg_dst.index_add_(0, inv_dst, msg_dst)
        old_mem_dst = memory[unique_dst]
        new_mem_dst = gru_cell(agg_dst, old_mem_dst)
        memory[unique_dst] = new_mem_dst

    return memory

# ------------------------
# Training & evaluation
# ------------------------
def main(processed_dir, out_dir,
         epochs=10, batch_size=512, lr=1e-3, mem_dim=64, msg_dim=64,
         hidden_dim=128, device=None, seed=42, grad_clip=1.0, save_every=1):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    # reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        # fallback if not supported on this environment
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    logger.info("Device: %s", device)

    os.makedirs(out_dir, exist_ok=True)

    splits_dir = os.path.join(processed_dir, 'splits')
    meta_dir = os.path.join(processed_dir, 'meta')

    if not os.path.isdir(splits_dir):
        raise FileNotFoundError(f"splits directory not found: {splits_dir} (expected preprocessed splits .pt files)")

    # helper to load .pt safely
    def load_pt(fname):
        p = os.path.join(splits_dir, fname)
        if not os.path.exists(p):
            return None
        return torch.load(p)

    # load train/val/test tensors (these come from your preprocess_ton.py)
    train_src = load_pt('train_sources.pt')
    train_dst = load_pt('train_destinations.pt')
    train_ts = load_pt('train_timestamps.pt')
    train_X_num = load_pt('train_X_num.pt')
    train_cmd = load_pt('train_cmd_id.pt')
    train_poli = load_pt('train_poli_id.pt')
    train_state = load_pt('train_state_id.pt')
    train_status = load_pt('train_status_id.pt')
    train_labels = load_pt('train_labels.pt')
    # synthetic mask filename in preprocess was f"{prefix}_synthetic_mask.pt"
    train_synthetic_mask = load_pt('train_synthetic_mask.pt') if os.path.exists(os.path.join(splits_dir,'train_synthetic_mask.pt')) else None

    val_src = load_pt('val_sources.pt')
    val_dst = load_pt('val_destinations.pt')
    val_ts = load_pt('val_timestamps.pt')
    val_X_num = load_pt('val_X_num.pt')
    val_cmd = load_pt('val_cmd_id.pt')
    val_poli = load_pt('val_poli_id.pt')
    val_state = load_pt('val_state_id.pt')
    val_status = load_pt('val_status_id.pt')
    val_labels = load_pt('val_labels.pt')

    test_src = load_pt('test_sources.pt')
    test_dst = load_pt('test_destinations.pt')
    test_ts = load_pt('test_timestamps.pt')
    test_X_num = load_pt('test_X_num.pt')
    test_cmd = load_pt('test_cmd_id.pt')
    test_poli = load_pt('test_poli_id.pt')
    test_state = load_pt('test_state_id.pt')
    test_status = load_pt('test_status_id.pt')
    test_labels = load_pt('test_labels.pt')

    # sanity check: required train tensors
    if train_src is None or train_ts is None or train_X_num is None or train_labels is None:
        raise RuntimeError("Essential train tensors missing in splits/ (train_sources.pt, train_timestamps.pt, train_X_num.pt, train_labels.pt)")

    # small helper to convert tensors to numpy arrays
    def t2n(x):
        return None if x is None else x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    t_src = t2n(train_src)
    t_dst = t2n(train_dst) if train_dst is not None else np.zeros_like(t_src)
    t_ts = t2n(train_ts)
    t_Xnum = t2n(train_X_num)
    t_cmd = t2n(train_cmd) if train_cmd is not None else None
    t_poli = t2n(train_poli) if train_poli is not None else None
    t_state = t2n(train_state) if train_state is not None else None
    t_status = t2n(train_status) if train_status is not None else None
    t_labels = t2n(train_labels)

    v_src = t2n(val_src)
    v_dst = t2n(val_dst)
    v_ts = t2n(val_ts)
    v_Xnum = t2n(val_X_num)
    v_cmd = t2n(val_cmd) if val_cmd is not None else None
    v_poli = t2n(val_poli) if val_poli is not None else None
    v_state = t2n(val_state) if val_state is not None else None
    v_status = t2n(val_status) if val_status is not None else None
    v_labels = t2n(val_labels)

    te_src = t2n(test_src)
    te_dst = t2n(test_dst)
    te_ts = t2n(test_ts)
    te_Xnum = t2n(test_X_num)
    te_cmd = t2n(test_cmd) if test_cmd is not None else None
    te_poli = t2n(test_poli) if test_poli is not None else None
    te_state = t2n(test_state) if test_state is not None else None
    te_status = t2n(test_status) if test_status is not None else None
    te_labels = t2n(test_labels)

    # Build orig_split array in concatenation order train(0), val(1), test(2)
    train_n = 0 if t_ts is None else len(t_ts)
    val_n = 0 if v_ts is None else len(v_ts)
    test_n = 0 if te_ts is None else len(te_ts)
    parts_counts = []
    if train_n > 0:
        parts_counts.append(train_n)
    if val_n > 0:
        parts_counts.append(val_n)
    if test_n > 0:
        parts_counts.append(test_n)
    if sum(parts_counts) == 0:
        raise RuntimeError("No events present in splits.")

    split_parts = []
    if train_n > 0:
        split_parts.append(np.zeros(train_n, dtype=np.int32))
    if val_n > 0:
        split_parts.append(np.ones(val_n, dtype=np.int32))
    if test_n > 0:
        split_parts.append(np.full(test_n, 2, dtype=np.int32))
    orig_split = np.concatenate(split_parts, axis=0)

    # helper to concatenate arrays in (train,val,test) order
    def maybe_cat(train_arr, val_arr, test_arr):
        res = train_arr
        if val_arr is not None:
            res = np.concatenate([res, val_arr], axis=0)
        if test_arr is not None:
            res = np.concatenate([res, test_arr], axis=0)
        return res

    all_src = maybe_cat(t_src, v_src, te_src)
    all_dst = maybe_cat(t_dst, v_dst, te_dst)
    all_ts = maybe_cat(t_ts, v_ts, te_ts)
    all_Xnum = maybe_cat(t_Xnum, v_Xnum, te_Xnum) if t_Xnum is not None else None
    all_cmd = maybe_cat(t_cmd, v_cmd, te_cmd) if (t_cmd is not None or v_cmd is not None or te_cmd is not None) else None
    all_poli = maybe_cat(t_poli, v_poli, te_poli) if (t_poli is not None or v_poli is not None or te_poli is not None) else None
    all_state = maybe_cat(t_state, v_state, te_state) if (t_state is not None or v_state is not None or te_state is not None) else None
    all_status = maybe_cat(t_status, v_status, te_status) if (t_status is not None or v_status is not None or te_status is not None) else None
    all_labels = maybe_cat(t_labels, v_labels, te_labels)

    n_events = len(all_ts)
    if len(orig_split) != n_events:
        # fallback: build from counts again
        fallback = []
        if train_n > 0:
            fallback.append(np.zeros(train_n, dtype=np.int32))
        if val_n > 0:
            fallback.append(np.ones(val_n, dtype=np.int32))
        if test_n > 0:
            fallback.append(np.full(test_n, 2, dtype=np.int32))
        orig_split = np.concatenate(fallback, axis=0)
        if len(orig_split) != n_events:
            # last resort: all train
            orig_split = np.zeros(n_events, dtype=np.int32)

    logger.info(f"Loaded events totals: {n_events}")

    # load meta.json if exists for numeric column names
    numeric_colnames = None
    meta_json_p = os.path.join(meta_dir, 'meta.json')
    if os.path.exists(meta_json_p):
        try:
            meta = json.load(open(meta_json_p, 'r'))
            numeric_colnames = meta.get('numeric_cols', None)
        except Exception:
            numeric_colnames = None

    if numeric_colnames is None:
        if all_Xnum is not None:
            numeric_colnames = [f'num_{i}' for i in range(all_Xnum.shape[1])]
        else:
            numeric_colnames = []

    # assemble edges dataframe; keep orig_split and original position so we can compute indices after sorting
    edges_df = pd.DataFrame({
        'src': all_src.astype(int),
        'dst': all_dst.astype(int),
        'ts': all_ts.astype(float),
        'label': all_labels.astype(int),
        'orig_split': orig_split.astype(int),
        'orig_pos': np.arange(n_events, dtype=np.int64)
    })
    if all_Xnum is not None:
        Xnum_df = pd.DataFrame(all_Xnum, columns=numeric_colnames)
        edges_df = pd.concat([edges_df, Xnum_df.reset_index(drop=True)], axis=1)

    if all_cmd is not None:
        edges_df['cmd_id'] = all_cmd.astype(float)
    if all_poli is not None:
        edges_df['poli_id'] = all_poli.astype(float)
    if all_state is not None:
        edges_df['state_id'] = all_state.astype(float)
    if all_status is not None:
        edges_df['status_id'] = all_status.astype(float)

    # sort chronologically (replay order)
    edges_df = edges_df.sort_values('ts').reset_index(drop=True)

    # compute train/val/test indices AFTER sorting using orig_split (ensures membership matches preprocessing)
    train_indices = edges_df.index[edges_df['orig_split'] == 0].to_numpy().tolist()
    val_indices = edges_df.index[edges_df['orig_split'] == 1].to_numpy().tolist()
    test_indices = edges_df.index[edges_df['orig_split'] == 2].to_numpy().tolist()

    # final tensors used by training logic
    srcs = edges_df['src'].astype(int).tolist()
    dsts = edges_df['dst'].astype(int).tolist()
    ts_all = torch.from_numpy(edges_df['ts'].astype(np.float32).to_numpy()).float().to(device)
    labels_all = torch.from_numpy(edges_df['label'].astype(np.int64).to_numpy()).long().to(device)
    edge_num_cols = numeric_colnames
    if len(edge_num_cols) == 0:
        edge_num_array = np.zeros((len(edges_df), 0), dtype=np.float32)
    else:
        edge_num_array = edges_df[edge_num_cols].fillna(0).to_numpy(dtype=np.float32)
    edge_feat_tensor_all = torch.from_numpy(edge_num_array).to(device)

    logger.info("Edge numeric columns: %s", edge_num_cols)

    # -------------------------
    # Precompute categorical arrays and remap to reserve 0 as padding index
    # -------------------------
    possible_cat_cols = ['cmd_id', 'poli_id', 'state_id', 'status_id']
    cat_arrays = {}
    cat_tensors = {}
    for col in possible_cat_cols:
        if col in edges_df.columns:
            # fill missing with -1, cast to int
            ser = pd.Series(edges_df[col].to_numpy())
            arr = ser.fillna(-1).astype(int).to_numpy()
            # if any missing (-1) or negative IDs present, shift all IDs by +1 and set missing->0
            mask_missing = (arr == -1)
            if mask_missing.any() or arr.min() < 0:
                arr_shifted = arr + 1
                arr_shifted[mask_missing] = 0
                arr_final = arr_shifted
            else:
                arr_final = arr
            cat_arrays[col] = arr_final
            cat_tensors[col] = torch.from_numpy(arr_final).long().to(device)

    # Build node features by aggregating (mean) only TRAIN events (orig_split == 0) to avoid leakage
    agg_node_feat_dim = edge_num_array.shape[1]
    node_ids = sorted(set(srcs + dsts))
    node_to_index = {int(nid): idx for idx, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)

    node_feats = np.zeros((n_nodes, agg_node_feat_dim), dtype=np.float32)
    node_counts = np.zeros(n_nodes, dtype=int)

    train_mask_positions = edges_df['orig_split'].to_numpy() == 0
    train_positions = np.where(train_mask_positions)[0]
    for i in train_positions:
        nid = int(edges_df.iloc[i]['src'])
        idx = node_to_index[nid]
        if agg_node_feat_dim > 0:
            node_feats[idx] += edge_num_array[i]
        node_counts[idx] += 1
    nonzero = node_counts > 0
    if agg_node_feat_dim > 0:
        node_feats[nonzero] = node_feats[nonzero] / node_counts[nonzero][:, None]
    node_feats_tensor = torch.from_numpy(node_feats).to(device)

    logger.info("Node feature columns determined. n_nodes: %d node_feat_dim: %d", n_nodes, node_feats_tensor.shape[1])

    # src/dst index tensors
    src_idx = torch.tensor([node_to_index[int(x)] for x in srcs], dtype=torch.long, device=device)
    dst_idx = torch.tensor([node_to_index[int(x)] for x in dsts], dtype=torch.long, device=device)

    # categorical embedding creation (cmd_id,poli_id,state_id,status_id) using meta when possible
    cmd_vocab = None
    poli_vocab = None
    state_vocab = None
    status_vocab = None
    try:
        # individual label encoders?
        for nm in ['cmd_le.joblib','poli_le.joblib','state_le.joblib','status_le.joblib']:
            pth = os.path.join(meta_dir, nm)
            if os.path.exists(pth):
                le = joblib.load(pth)
                if nm.startswith('cmd'):
                    cmd_vocab = len(getattr(le, 'classes_', []))
                if nm.startswith('poli'):
                    poli_vocab = len(getattr(le, 'classes_', []))
                if nm.startswith('state'):
                    state_vocab = len(getattr(le, 'classes_', []))
                if nm.startswith('status'):
                    status_vocab = len(getattr(le, 'classes_', []))
        if os.path.exists(os.path.join(meta_dir, 'meta.json')):
            meta = json.load(open(os.path.join(meta_dir, 'meta.json'), 'r'))
            if meta.get('cmd_vocab_size') is not None:
                cmd_vocab = meta.get('cmd_vocab_size')
            if meta.get('poli_classes') is not None:
                poli_vocab = len(meta.get('poli_classes'))
            if meta.get('state_classes') is not None:
                state_vocab = len(meta.get('state_classes'))
            if meta.get('status_classes') is not None:
                status_vocab = len(meta.get('status_classes'))
    except Exception:
        pass

    # infer vocab sizes from precomputed cat_arrays if missing
    if 'cmd_id' in cat_arrays and cmd_vocab is None:
        cmd_vocab = int(cat_arrays['cmd_id'].max()) + 1
    if 'poli_id' in cat_arrays and poli_vocab is None:
        poli_vocab = int(cat_arrays['poli_id'].max()) + 1
    if 'state_id' in cat_arrays and state_vocab is None:
        state_vocab = int(cat_arrays['state_id'].max()) + 1
    if 'status_id' in cat_arrays and status_vocab is None:
        status_vocab = int(cat_arrays['status_id'].max()) + 1

    cat_embs = []
    if 'cmd_id' in cat_arrays and cmd_vocab is not None and cmd_vocab > 0:
        cmd_dim = min(64, max(8, int(np.ceil(np.log2(cmd_vocab+1))*4)))
        cmd_emb = nn.Embedding(cmd_vocab, cmd_dim, padding_idx=0).to(device)
        cat_embs.append(('cmd_id', cmd_emb, cmd_dim))
    if 'poli_id' in cat_arrays and poli_vocab is not None and poli_vocab > 0:
        poli_dim = min(16, max(4, int(np.ceil(np.log2(poli_vocab+1))*2)))
        poli_emb = nn.Embedding(poli_vocab, poli_dim, padding_idx=0).to(device)
        cat_embs.append(('poli_id', poli_emb, poli_dim))
    if 'state_id' in cat_arrays and state_vocab is not None and state_vocab > 0:
        state_dim = min(16, max(4, int(np.ceil(np.log2(state_vocab+1))*2)))
        state_emb = nn.Embedding(state_vocab, state_dim, padding_idx=0).to(device)
        cat_embs.append(('state_id', state_emb, state_dim))
    if 'status_id' in cat_arrays and status_vocab is not None and status_vocab > 0:
        status_dim = min(8, max(2, int(np.ceil(np.log2(status_vocab+1))*1)))
        status_emb = nn.Embedding(status_vocab, status_dim, padding_idx=0).to(device)
        cat_embs.append(('status_id', status_emb, status_dim))

    # Combined edge feature dim
    emb_total_dim = sum([dim for (_, __, dim) in cat_embs]) if len(cat_embs)>0 else 0
    edge_feat_dim = edge_feat_tensor_all.shape[1] + emb_total_dim
    logger.info("Constructed edge_feat_dim: %d (numeric: %d cat_emb_total: %d)", edge_feat_dim, edge_feat_tensor_all.shape[1], emb_total_dim)

    # class information
    unique_labels = np.unique(edges_df['label'].to_numpy())
    n_classes = int(unique_labels.max()) + 1 if unique_labels.size>0 else 1
    logger.info("Detected number of classes (n_classes): %d", n_classes)

    max_ts = float(ts_all.max()) if ts_all.numel() > 0 else 1.0

    # compute class weights (alpha) from TRAIN distribution for focal loss
    try:
        train_label_arr = edges_df.loc[edges_df['orig_split'] == 0, 'label'].to_numpy()
        if train_label_arr.size == 0:
            train_label_arr = np.zeros(1, dtype=int)
        train_counts = np.bincount(train_label_arr, minlength=n_classes).astype(np.float32)
    except Exception:
        # fallback: derive from all labels
        all_label_arr = edges_df['label'].to_numpy()
        train_counts = np.bincount(all_label_arr, minlength=n_classes).astype(np.float32)
    eps = 1e-8
    inv_freq = (train_counts.sum() / (train_counts + eps))
    # normalize so weights sum to 1 (optional but stable)
    class_weights = inv_freq / (inv_freq.sum() + 1e-12)
    class_weights_t = torch.from_numpy(class_weights.astype(np.float32)).float().to(device)
    focal_gamma = 2.0
    logger.info("Train class counts: %s", train_counts.tolist())
    logger.info("Using focal alpha (class weights): %s  gamma: %s", class_weights.tolist(), focal_gamma)

    # Informational temporal cutoff — not used for splitting (we use orig_split)
    temporal_cutoff = None
    if os.path.exists(os.path.join(meta_dir, 'meta.json')):
        try:
            m = json.load(open(os.path.join(meta_dir, 'meta.json'), 'r'))
            temporal_cutoff = float(m.get('temporal_cutoff')) if m.get('temporal_cutoff') is not None else None
        except Exception:
            temporal_cutoff = None
    if temporal_cutoff is None:
        temporal_cutoff = float(edges_df['ts'].quantile(0.8)) if len(edges_df) > 0 else max_ts
    logger.info("Info: temporal_cutoff (info only): %s", temporal_cutoff)

    # Ensure train/val indices exist (fallback)
    if len(train_indices) == 0 or len(val_indices) == 0:
        n = len(edges_df)
        split = int(0.8 * n)
        train_indices = list(range(0, split))
        val_indices = list(range(split, n))

    logger.info("Train events: %d  Val events: %d  n_nodes: %d", len(train_indices), len(val_indices), n_nodes)

    node_feat_dim = node_feats_tensor.shape[1]
    msg_input_dim = mem_dim + mem_dim + edge_feat_dim
    msg_net = MLP(msg_input_dim, [msg_dim], out_dim=msg_dim, dropout=0.1).to(device)

    time_enc_dim = 2
    clf_input_dim = mem_dim + mem_dim + node_feat_dim + node_feat_dim + edge_feat_dim + msg_dim + time_enc_dim
    classifier = MLP(clf_input_dim, [hidden_dim, hidden_dim//2], out_dim=n_classes, dropout=0.2).to(device)

    pen_dim = None
    for m in reversed(list(classifier.hidden)):
        if isinstance(m, nn.Linear):
            pen_dim = m.out_features
            break
    if pen_dim is None:
        pen_dim = clf_input_dim
    classifier.pen_dim = pen_dim

    gru_cell = nn.GRUCell(msg_dim, mem_dim).to(device)

    mem_init_proj = nn.Linear(node_feat_dim, mem_dim).to(device)

    params = list(classifier.parameters()) + list(msg_net.parameters()) + list(gru_cell.parameters()) + list(mem_init_proj.parameters())
    for _, emb_module, _ in cat_embs:
        params += list(emb_module.parameters())

    optim = torch.optim.Adam(params, lr=lr)

    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=10, gamma=0.5)

    memory = torch.zeros((n_nodes, mem_dim), dtype=torch.float32, device=device)
    with torch.no_grad():
        memory[:node_feats_tensor.shape[0]] = mem_init_proj(node_feats_tensor).detach()

    history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[], 'epoch_time':[]}

    # evaluate helper
    @torch.no_grad()
    def evaluate_indices(memory_snapshot, indices, batch_size):
        classifier.eval()
        msg_net.eval()
        preds_all = []
        labels_all_local = []
        losses = []
        penultimate_embs = []
        probs_all = []
        for start in range(0, len(indices), batch_size):
            bidx = torch.as_tensor(indices[start:start+batch_size], dtype=torch.long, device=device)
            s_idx = src_idx[bidx]
            d_idx = dst_idx[bidx]
            edge_num = edge_feat_tensor_all[bidx]
            # build categorical embeddings for this batch using precomputed cat_tensors
            cat_emb_batch_list = []
            for colname, emb_mod, _ in cat_embs:
                sel = cat_tensors[colname][bidx]
                cat_emb_batch_list.append(emb_mod(sel))
            if cat_emb_batch_list:
                cat_emb_batch = torch.cat(cat_emb_batch_list, dim=1)
            else:
                cat_emb_batch = empty_emb(edge_num.shape[0], device)
            edge_f = torch.cat([edge_num, cat_emb_batch], dim=1)

            s_mem = memory_snapshot[s_idx]
            d_mem = memory_snapshot[d_idx]
            s_node = node_feats_tensor[s_idx]
            d_node = node_feats_tensor[d_idx]
            msg_in = torch.cat([s_mem, d_mem, edge_f], dim=1)
            msg = msg_net(msg_in)
            t_enc = time_encoding_scalar(ts_all[bidx], max_ts, device)
            clf_in = torch.cat([s_mem, d_mem, s_node, d_node, edge_f, msg, t_enc], dim=1)
            logits = classifier(clf_in)
            # use focal loss for evaluation
            loss = focal_loss(logits, labels_all[bidx], alpha=class_weights_t, gamma=focal_gamma, reduction='mean')
            losses.append(float(loss.item()))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            probs_all.append(probs)
            preds_all.extend(preds.tolist())
            labels_all_local.extend(labels_all[bidx].cpu().numpy().tolist())
            pen = classifier.get_hidden(clf_in).cpu().numpy()
            penultimate_embs.append(pen)
        if len(penultimate_embs) > 0:
            penultimate_embs = np.vstack(penultimate_embs)
        else:
            penultimate_embs = np.zeros((0, classifier.pen_dim))
        if len(probs_all) > 0:
            probs_all = np.vstack(probs_all)
        else:
            probs_all = np.zeros((0, n_classes))
        avg_loss = float(np.mean(losses)) if losses else 0.0
        acc = float(accuracy_score(labels_all_local, preds_all)) if len(preds_all)>0 else 0.0
        return avg_loss, acc, labels_all_local, preds_all, penultimate_embs, probs_all

    logger.info("Starting training on device: %s", device)
    for epoch in range(1, epochs+1):
        t0 = time.time()
        classifier.train()
        msg_net.train()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0

        for start in range(0, len(train_indices), batch_size):
            bidx_list = train_indices[start:start+batch_size]
            bidx = torch.as_tensor(bidx_list, dtype=torch.long, device=device)

            s_idx = src_idx[bidx]
            d_idx = dst_idx[bidx]
            edge_num = edge_feat_tensor_all[bidx]
            # categorical embeddings (use precomputed cat_tensors)
            cat_emb_batch_list = []
            for colname, emb_mod, _ in cat_embs:
                sel = cat_tensors[colname][bidx]
                cat_emb_batch_list.append(emb_mod(sel))
            if cat_emb_batch_list:
                cat_emb_batch = torch.cat(cat_emb_batch_list, dim=1)
            else:
                cat_emb_batch = empty_emb(edge_num.shape[0], device)
            edge_f = torch.cat([edge_num, cat_emb_batch], dim=1)

            s_mem = memory[s_idx]
            d_mem = memory[d_idx]
            s_node = node_feats_tensor[s_idx]
            d_node = node_feats_tensor[d_idx]

            msg_in = torch.cat([s_mem, d_mem, edge_f], dim=1)
            msg = msg_net(msg_in)
            t_enc = time_encoding_scalar(ts_all[bidx], max_ts, device)
            clf_in = torch.cat([s_mem, d_mem, s_node, d_node, edge_f, msg, t_enc], dim=1)
            logits = classifier(clf_in)
            y = labels_all[bidx]
            # replace cross-entropy with focal loss
            loss = focal_loss(logits, y, alpha=class_weights_t, gamma=focal_gamma, reduction='mean')

            optim.zero_grad()
            loss.backward()
            clip_grad_norm_(params, grad_clip)
            optim.step()

            with torch.no_grad():
                s_mem_post = memory[s_idx]
                d_mem_post = memory[d_idx]
                msg_src_in = torch.cat([s_mem_post, d_mem_post, edge_f], dim=1)
                msg_src = msg_net(msg_src_in)
                unique_src, inv_src = torch.unique(s_idx, return_inverse=True)
                agg_src = torch.zeros((unique_src.size(0), msg_src.size(1)), device=device)
                agg_src.index_add_(0, inv_src, msg_src)
                old_mem_src = memory[unique_src]
                new_mem_src = gru_cell(agg_src, old_mem_src)
                memory[unique_src] = new_mem_src

                msg_dst_in = torch.cat([d_mem_post, s_mem_post, edge_f], dim=1)
                msg_dst = msg_net(msg_dst_in)
                unique_dst, inv_dst = torch.unique(d_idx, return_inverse=True)
                agg_dst = torch.zeros((unique_dst.size(0), msg_dst.size(1)), device=device)
                agg_dst.index_add_(0, inv_dst, msg_dst)
                old_mem_dst = memory[unique_dst]
                new_mem_dst = gru_cell(agg_dst, old_mem_dst)
                memory[unique_dst] = new_mem_dst

            total_loss += float(loss.item()) * len(bidx_list)
            preds = logits.argmax(dim=1)
            total_correct += int((preds == y).sum().item())
            total_seen += len(bidx_list)

        train_loss_epoch = total_loss / total_seen if total_seen>0 else 0.0
        train_acc_epoch = total_correct / total_seen if total_seen>0 else 0.0

        # Rebuild memory snapshot from replay of training events (uses precomputed cat_tensors)
        memory_snapshot = build_memory_snapshot(n_nodes, mem_dim, mem_init_proj, node_feats_tensor,
                                               src_idx, dst_idx, edge_feat_tensor_all,
                                               msg_net, gru_cell, train_indices, batch_size, device,
                                               cat_embs=cat_embs, cat_tensors=cat_tensors)

        val_loss_epoch, val_acc_epoch, val_labels, val_preds, val_embs, val_probs = evaluate_indices(memory_snapshot, val_indices, batch_size)

        epoch_time = time.time() - t0
        history['train_loss'].append(train_loss_epoch)
        history['val_loss'].append(val_loss_epoch)
        history['train_acc'].append(train_acc_epoch)
        history['val_acc'].append(val_acc_epoch)
        history['epoch_time'].append(epoch_time)

        scheduler.step()

        logger.info(f"Epoch {epoch:03d} | time {epoch_time:.2f}s | train_loss {train_loss_epoch:.4f} | val_loss {val_loss_epoch:.4f} | train_acc {train_acc_epoch:.4f} | val_acc {val_acc_epoch:.4f}")

        # Save checkpoint less bloat: do NOT include memory_snapshot in per-epoch checkpoint to avoid large files.
        if save_every is None or save_every <= 0:
            save_cond = True
        else:
            save_cond = (epoch % save_every == 0) or (epoch == epochs)
        if save_cond:
            ckpt = {
                'epoch': epoch,
                'classifier_state': classifier.state_dict(),
                'msg_net_state': msg_net.state_dict(),
                'gru_state': gru_cell.state_dict(),
                'mem_init_proj_state': mem_init_proj.state_dict(),
                'optimizer_state': optim.state_dict(),
                'history': history,
                'node_to_index': node_to_index
            }
            torch.save(ckpt, os.path.join(out_dir, f'model_epoch_{epoch}.pt'))

    # After training: final validation evaluation and plots (use last memory_snapshot)
    logger.info("Training finished — producing final metrics & publication-quality plots...")
    final_val_loss, final_val_acc, val_labels, val_preds, val_embs, val_probs = evaluate_indices(memory_snapshot, val_indices, batch_size)

    # Save final memory snapshot separately (numpy) to avoid checkpoint bloat
    try:
        mem_save_path = os.path.join(out_dir, 'memory_final.npy')
        np.save(mem_save_path, memory_snapshot.cpu().numpy())
        logger.info("Saved final memory snapshot to %s", mem_save_path)
    except Exception as e:
        logger.warning("Failed to save memory snapshot: %s", e)

    # -------------------------
    # Publication-quality plotting settings and color schemes (as requested)
    # -------------------------
    sns.set_style("whitegrid")
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "figure.dpi": 300
    })

    # plotting performance settings
    max_points_for_scatter = 2500
    swarm_safe_threshold = 1500
    plot_seed = int(seed) if 'seed' in locals() else 42
    rng = np.random.RandomState(plot_seed)

    # Colors requested for classes 0..2
    bright_blue = "#007bff"
    bright_red  = "#ff2d2d"
    bright_green = "#00c853"

    # Build class color mapping: keep 0..2 as requested, remaining classes use tab20 palette
    cmap = plt.get_cmap('tab20')
    tsne_palette = []
    for i in range(n_classes):
        if i == 0:
            tsne_palette.append(bright_blue)
        elif i == 1:
            tsne_palette.append(bright_red)
        elif i == 2:
            tsne_palette.append(bright_green)
        else:
            tsne_palette.append(cmap(i % 20))
    # box/violin palettes — for first 3 classes keep requested colors (if n_classes <3 handle gracefully)
    box_palette = [tsne_palette[i] for i in range(min(3, n_classes))]
    violin_palette = [tsne_palette[i] for i in range(min(3, n_classes))]

    # Confusion matrix colormap left unchanged
    cm_cmap = LinearSegmentedColormap.from_list("cm_peach_navy", ["#fde8d6", "#cfa08b", "#6b5b7a", "#0b1226"])

    # -------------------------
    # Confusion matrix
    # -------------------------
    labels_for_cm = list(range(n_classes))
    cm = confusion_matrix(val_labels, val_preds, labels=labels_for_cm)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cm_cmap, xticklabels=labels_for_cm, yticklabels=labels_for_cm, cbar=True)
    plt.xlabel("Prediction", fontsize=13)
    plt.ylabel("Actual", fontsize=13)
    plt.title("Confusion Matrix", fontsize=16)
    cm_path_pdf = os.path.join(out_dir, 'confusion_matrix_pub.pdf')
    cm_path_png = os.path.join(out_dir, 'confusion_matrix_pub.png')
    plt.tight_layout()
    plt.savefig(cm_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
    plt.savefig(cm_path_png, format='png', bbox_inches='tight', dpi=300)
    plt.close()
    logger.info("Saved confusion matrix to %s and %s", cm_path_pdf, cm_path_png)

    # Print metrics
    try:
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(val_labels, val_preds, average='macro', zero_division=0)
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(val_labels, val_preds, average=None, labels=labels_for_cm, zero_division=0)
    except Exception:
        precision_macro = recall_macro = f1_macro = 0.0
        precision_per_class = recall_per_class = f1_per_class = [0.0] * n_classes

    logger.info("\nFinal classification results (validation):")
    logger.info("Accuracy: %.4f", final_val_acc)
    logger.info("Precision (macro): %.4f", precision_macro)
    logger.info("Recall (macro):    %.4f", recall_macro)
    logger.info("F1 (macro):        %.4f", f1_macro)
    logger.info("\nPer-class Precision / Recall / F1:")
    for idx in range(n_classes):
        p = precision_per_class[idx] if idx < len(precision_per_class) else 0.0
        r = recall_per_class[idx] if idx < len(recall_per_class) else 0.0
        f = f1_per_class[idx] if idx < len(f1_per_class) else 0.0
        logger.info("  class %3d -> Precision: %.4f  Recall: %.4f  F1: %.4f", idx, p, r, f)

    logger.info("\nClassification report:\n")
    try:
        logger.info("\n%s", classification_report(val_labels, val_preds, labels=labels_for_cm, zero_division=0))
    except Exception as e:
        logger.warning("Could not print classification_report: %s", e)

    # -------------------------
    # t-SNE
    # -------------------------
    if val_embs.shape[0] > 0:
        n_samples = val_embs.shape[0]
        if n_samples < 3:
            logger.info(f"Too few validation embedding samples for t-SNE (n_samples={n_samples}). Skipping t-SNE.")
        else:
            pca_dim = min(50, val_embs.shape[1], n_samples-1)
            if pca_dim < 1:
                logger.info("PCA dimension computed < 1; skipping t-SNE.")
            else:
                if n_samples > 1000 and pca_dim < val_embs.shape[1]:
                    pca = PCA(n_components=pca_dim, random_state=42)
                    val_embs_reduced = pca.fit_transform(val_embs)
                else:
                    val_embs_reduced = val_embs
                perplexity = min(30, max(5, n_samples//10))
                logger.info("Running t-SNE (perplexity=%s) on %s", perplexity, val_embs_reduced.shape)
                tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate=200, random_state=42, init='pca')
                emb2d = tsne.fit_transform(val_embs_reduced.astype(np.float32))
                plt.figure(figsize=(8,6))
                labels_arr = np.array(val_labels)
                for cls in sorted(np.unique(labels_arr)):
                    mask = labels_arr == cls
                    plt.scatter(emb2d[mask,0], emb2d[mask,1], s=28, label=str(int(cls)), alpha=0.85, linewidths=0, c=[tsne_palette[int(cls) % len(tsne_palette)]])
                plt.legend(title="True class", bbox_to_anchor=(1.02, 1), loc='upper left')
                plt.title(f"t-SNE of validation penultimate embeddings (true class)", fontsize=14)
                plt.xlabel("t-SNE 1")
                plt.ylabel("t-SNE 2")
                tsne_path_pdf = os.path.join(out_dir, 'tsne_val_pub.pdf')
                tsne_path_png = os.path.join(out_dir, 'tsne_val_pub.png')
                plt.tight_layout()
                plt.savefig(tsne_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
                plt.savefig(tsne_path_png, format='png', bbox_inches='tight', dpi=300)
                plt.close()
                logger.info("Saved t-SNE to %s and %s", tsne_path_pdf, tsne_path_png)

        # PCA 2D scatter
        try:
            pca2 = PCA(n_components=2, random_state=42)
            emb_pca2 = pca2.fit_transform(val_embs)
            ev = pca2.explained_variance_ratio_
            plt.figure(figsize=(8,6))
            labels_arr = np.array(val_labels)
            for cls in sorted(np.unique(labels_arr)):
                mask = labels_arr == cls
                plt.scatter(emb_pca2[mask,0], emb_pca2[mask,1], s=28, label=str(int(cls)), alpha=0.85, linewidths=0, c=[tsne_palette[int(cls) % len(tsne_palette)]])
            plt.legend(title="True class", bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.title(f"PCA (2D) of validation penultimate embeddings\nExplained var: PC1={ev[0]:.2f}, PC2={ev[1]:.2f}", fontsize=14)
            plt.xlabel("PC1")
            plt.ylabel("PC2")
            pca_path_pdf = os.path.join(out_dir, 'pca_val_pub.pdf')
            pca_path_png = os.path.join(out_dir, 'pca_val_pub.png')
            plt.tight_layout()
            plt.savefig(pca_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
            plt.savefig(pca_path_png, format='png', bbox_inches='tight', dpi=300)
            plt.close()
            logger.info("Saved PCA plot to %s and %s", pca_path_pdf, pca_path_png)
        except Exception as e:
            logger.warning("PCA plotting failed: %s", e)
    else:
        logger.info("No validation embeddings to run t-SNE/PCA on.")

    # -------------------------
    # Box / Violin / Combined plots (uses the computed palettes above)
    # -------------------------
    try:
        if val_probs.shape[0] > 0:
            prob_cols = [f'prob_{i}' for i in range(val_probs.shape[1])]
            dfp = pd.DataFrame(val_probs, columns=prob_cols)
            dfp['true_label'] = np.array(val_labels)
            dfm = pd.melt(dfp, id_vars=['true_label'], value_vars=prob_cols, var_name='pred_class', value_name='prob')
            dfm['pred_class'] = dfm['pred_class'].str.replace('prob_', '').astype(int)
            sample_counts = dfp['true_label'].value_counts().to_dict()

            # Box plot
            plt.figure(figsize=(8,5))
            palette_use = box_palette if len(box_palette)>0 else None
            sns.boxplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                        showfliers=False, palette=palette_use, width=0.6)
            total_points = dfm.shape[0]
            if total_points <= max_points_for_scatter:
                sns.stripplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                              dodge=True, size=2.5, alpha=0.35, palette=palette_use, jitter=0.2, linewidth=0)
                plt.gca().get_legend().remove()
            else:
                n_sample = min(max_points_for_scatter, total_points)
                dfm_sample = dfm.sample(n=n_sample, random_state=plot_seed)
                sns.stripplot(x='pred_class', y='prob', hue='true_label', data=dfm_sample,
                              dodge=True, size=2.0, alpha=0.25, palette=palette_use, jitter=0.2, linewidth=0)
                plt.gca().get_legend().remove()
            plt.xlabel("Predicted class (0=normal,1=sus,2=evil)", fontsize=13)
            plt.ylabel("Predicted probability", fontsize=13)
            plt.ylim(-0.02, 1.02)
            plt.title("Boxplot of predicted probabilities by true label", fontsize=16)
            txt = "n per true label: " + ", ".join([f"{k}={v}" for k, v in sorted(sample_counts.items())])
            plt.gcf().text(0.99, 0.02, txt, horizontalalignment='right', fontsize=10)
            plt.legend(title='True label', bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.tight_layout()
            box_path_pdf = os.path.join(out_dir, 'boxplot_probs_pub.pdf')
            box_path_png = os.path.join(out_dir, 'boxplot_probs_pub.png')
            plt.savefig(box_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
            plt.savefig(box_path_png, format='png', bbox_inches='tight', dpi=300)
            plt.close()
            logger.info("Saved boxplot to %s and %s", box_path_pdf, box_path_png)

            # Violin
            plt.figure(figsize=(8,5))
            palette_use = violin_palette if len(violin_palette)>0 else None
            sns.violinplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                           dodge=True, bw_method=0.2, cut=0, inner='quartile', palette=palette_use)
            plt.xlabel("Predicted class (0=normal,1=sus,2=evil)", fontsize=13)
            plt.ylabel("Predicted probability", fontsize=13)
            plt.ylim(-0.02, 1.02)
            plt.title("Violin plot of predicted probabilities by true label", fontsize=16)
            plt.legend(title='True label', bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.tight_layout()
            violin_path_pdf = os.path.join(out_dir, 'violinplot_probs_pub.pdf')
            violin_path_png = os.path.join(out_dir, 'violinplot_probs_pub.png')
            plt.savefig(violin_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
            plt.savefig(violin_path_png, format='png', bbox_inches='tight', dpi=300)
            plt.close()
            logger.info("Saved violin plot to %s and %s", violin_path_pdf, violin_path_png)

            # Combined violin + box
            plt.figure(figsize=(9,6))
            ax = plt.gca()
            sns.violinplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                           dodge=True, inner=None, palette=palette_use, cut=0, bw_method=0.2, alpha=0.85)
            sns.boxplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                        showcaps=True, boxprops={'facecolor':'none', "zorder":10},
                        showfliers=False, whiskerprops={'linewidth':1.0}, width=0.12, dodge=True,
                        palette=['k']*min(3,n_classes))
            total_points = dfm.shape[0]
            if total_points <= max_points_for_scatter:
                pts = dfm
            else:
                pts = dfm.sample(n=min(max_points_for_scatter, total_points), random_state=plot_seed)
            sns.stripplot(x='pred_class', y='prob', hue='true_label', data=pts,
                          dodge=True, size=1.8, alpha=0.28, palette=box_palette, jitter=0.2, linewidth=0)
            handles, labels = ax.get_legend_handles_labels()
            if len(handles) > 0:
                ax.legend(handles[0:3], labels[0:3], title='True label', bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.xlabel("Predicted class (0=normal,1=sus,2=evil)", fontsize=13)
            plt.ylabel("Predicted probability", fontsize=13)
            plt.ylim(-0.02, 1.02)
            plt.title("Combined Violin + Boxplot of predicted probabilities by true label", fontsize=16)
            plt.tight_layout()
            violin_box_pdf = os.path.join(out_dir, 'violin_box_probs_pub.pdf')
            violin_box_png = os.path.join(out_dir, 'violin_box_probs_pub.png')
            plt.savefig(violin_box_pdf, format='pdf', bbox_inches='tight', dpi=300)
            plt.savefig(violin_box_png, format='png', bbox_inches='tight', dpi=300)
            plt.close()
            logger.info("Saved combined violin+box plot to %s and %s", violin_box_pdf, violin_box_png)

        else:
            logger.info("No validation probabilities to plot box/violin.")
    except Exception as e:
        logger.warning("Failed to create box/violin plots: %s", e)

    # -------------------------
    # ROC AUC (polished)
    # -------------------------
    try:
        n_classes_roc = val_probs.shape[1] if val_probs.ndim==2 else 0
        if val_probs.shape[0] > 0 and n_classes_roc >= 2 and len(np.unique(val_labels)) > 1:
            y_true = label_binarize(val_labels, classes=list(range(n_classes)))
            if y_true.shape[1] != val_probs.shape[1]:
                pad_cols = val_probs.shape[1] - y_true.shape[1]
                if pad_cols > 0:
                    y_true = np.hstack([y_true, np.zeros((y_true.shape[0], pad_cols), dtype=int)])

            fpr = dict()
            tpr = dict()
            roc_auc = dict()
            plt.figure(figsize=(8,6))
            for i in range(n_classes_roc):
                try:
                    fpr[i], tpr[i], _ = roc_curve(y_true[:, i], val_probs[:, i])
                    roc_auc[i] = auc(fpr[i], tpr[i])
                    plt.plot(fpr[i], tpr[i], lw=2.5, label=f"Class {i} (AUC = {roc_auc[i]:0.3f})", color=tsne_palette[i % len(tsne_palette)])
                except Exception:
                    pass

            try:
                fpr["micro"], tpr["micro"], _ = roc_curve(y_true.ravel(), val_probs.ravel())
                roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
                plt.plot(fpr["micro"], tpr["micro"], label=f"micro-average (AUC = {roc_auc['micro']:.3f})", linestyle='--', color='gray', linewidth=2)
            except Exception:
                pass

            try:
                roc_auc_macro = roc_auc_score(y_true, val_probs, average='macro', multi_class='ovr')
            except Exception:
                roc_auc_macro = None

            plt.plot([0,1], [0,1], 'k--', lw=1)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=13)
            plt.ylabel('True Positive Rate', fontsize=13)
            title = 'ROC Curves (multiclass)'
            if roc_auc_macro is not None:
                title += f' — Macro AUC: {roc_auc_macro:.3f}'
            plt.title(title, fontsize=16)
            plt.legend(loc="lower right", fontsize=10)
            plt.tight_layout()
            roc_path_pdf = os.path.join(out_dir, 'roc_auc_pub.pdf')
            roc_path_png = os.path.join(out_dir, 'roc_auc_pub.png')
            plt.savefig(roc_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
            plt.savefig(roc_path_png, format='png', bbox_inches='tight', dpi=300)
            plt.close()
            logger.info("Saved ROC AUC plots to %s and %s", roc_path_pdf, roc_path_png)
            if roc_auc_macro is not None:
                logger.info("ROC AUC (macro, OVR): %.4f", roc_auc_macro)
        else:
            logger.info("Not enough classes/samples to compute ROC AUC.")
    except Exception as e:
        logger.warning("Failed to compute ROC/ROC AUC: %s", e)

    # -------------------------
    # Train/val curves (use bright colors for lines)
    # -------------------------
    epochs_range = list(range(1, len(history['train_loss'])+1))
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(epochs_range, history['train_loss'], label='train_loss', linewidth=2, marker='o', color=bright_blue)
    plt.plot(epochs_range, history['val_loss'], label='val_loss', linewidth=2, marker='o', color=bright_red)
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
    plt.subplot(1,2,2)
    plt.plot(epochs_range, history['train_acc'], label='train_acc', linewidth=2, marker='o', color=bright_blue)
    plt.plot(epochs_range, history['val_acc'], label='val_acc', linewidth=2, marker='o', color=bright_red)
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(True)
    curves_path_pdf = os.path.join(out_dir, 'train_val_curves_pub.pdf')
    curves_path_png = os.path.join(out_dir, 'train_val_curves_pub.png')
    plt.tight_layout()
    plt.savefig(curves_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
    plt.savefig(curves_path_png, format='png', bbox_inches='tight', dpi=300)
    plt.close()
    logger.info("Saved train/val curves to %s and %s", curves_path_pdf, curves_path_png)

    results = {
        'history': history,
        'final_val_loss': final_val_loss,
        'final_val_acc': final_val_acc,
        'val_confusion_matrix': cm.tolist()
    }
    with open(os.path.join(out_dir, 'train_log.json'), 'w') as fh:
        json.dump(results, fh, indent=2)
    logger.info("Saved train_log.json")

    logger.info("All done. Results stored in: %s", out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_dir', type=str, default='./preprocessed_TON', help='Folder with splits/ and meta/ produced by preprocessing')
    parser.add_argument('--out_dir', type=str, default='./results', help='Folder to save outputs')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--mem_dim', type=int, default=32)
    parser.add_argument('--msg_dim', type=int, default=32)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--save_every', type=int, default=1, help='Save checkpoint every N epochs (set >1 to reduce checkpoint bloat). Default 1 (every epoch).')
    args = parser.parse_args()
    main(args.processed_dir, args.out_dir, epochs=args.epochs, batch_size=args.batch_size,
         lr=args.lr, mem_dim=args.mem_dim, msg_dim=args.msg_dim, hidden_dim=args.hidden_dim,
         seed=args.seed, grad_clip=args.grad_clip, save_every=args.save_every)
