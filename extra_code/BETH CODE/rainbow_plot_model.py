#!/usr/bin/env python3
"""
train_tgn_fixed_final.py

Fixed training script for simplified TGN-style dynamic graph model.
(Training & evaluation logic unchanged; plotting colors updated per user request:
 - bright blue for class 0 (#007bff)
 - bright red  for class 1 (#ff2d2d)
 - bright green for class 2 (#00c853)
 - confusion matrix colormap left unchanged
Added one more plot: combined Violin + Box plot (saved as violin_box_probs_pub.*)
"""
import os
import time
import json
import argparse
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
# Memory replay utility
# ------------------------
@torch.no_grad()
def build_memory_snapshot(n_nodes, mem_dim, mem_init_proj, node_feats_tensor,
                          src_idx_t, dst_idx_t, edge_feat_tensor_all,
                          proc_enc_idx_t, evt_enc_idx_t,
                          process_emb, event_emb,
                          msg_net, gru_cell, train_indices, batch_size, device):
    """
    Build memory by replaying events indexed by train_indices in chronological order.
    Returns memory tensor (n_nodes x mem_dim) on device.
    """
    memory = torch.zeros((n_nodes, mem_dim), device=device)
    with torch.no_grad():
        memory[:node_feats_tensor.shape[0]] = mem_init_proj(node_feats_tensor).detach()

    for start in range(0, len(train_indices), batch_size):
        bidx = train_indices[start:start+batch_size]
        bidx = torch.as_tensor(bidx, dtype=torch.long, device=device)

        s_idx = src_idx_t[bidx]
        d_idx = dst_idx_t[bidx]
        edge_num = edge_feat_tensor_all[bidx]
        p_idx = proc_enc_idx_t[bidx] if proc_enc_idx_t is not None else None
        e_idx = evt_enc_idx_t[bidx] if evt_enc_idx_t is not None else None
        if p_idx is not None:
            p_emb = process_emb(p_idx)
        else:
            p_emb = empty_emb(edge_num.shape[0], device)
        if e_idx is not None:
            e_emb = event_emb(e_idx)
        else:
            e_emb = empty_emb(edge_num.shape[0], device)
        edge_f = torch.cat([edge_num, p_emb, e_emb], dim=1)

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
         hidden_dim=128, device=None, seed=42, grad_clip=1.0):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    os.makedirs(out_dir, exist_ok=True)

    edges_path = os.path.join(processed_dir, 'edges.csv')
    nodes_path = os.path.join(processed_dir, 'node_features.csv')
    enc_path = os.path.join(processed_dir, 'encoders_and_scalers.joblib')

    if not os.path.exists(edges_path) or not os.path.exists(nodes_path):
        raise FileNotFoundError("edges.csv or node_features.csv not found in processed_dir")

    edges = pd.read_csv(edges_path)
    nodes = pd.read_csv(nodes_path)

    encoders = None
    temporal_cutoff = None
    proc_vocab_size = None
    evt_vocab_size = None
    if os.path.exists(enc_path):
        encoders = joblib.load(enc_path)
        temporal_cutoff = encoders.get('temporal_cutoff', None)
        try:
            proc_enc_info = encoders.get('processName_encoder', None)
            if isinstance(proc_enc_info, dict):
                proc_vocab_size = len(proc_enc_info.get('classes_', [])) + 1
            evt_enc_info = encoders.get('eventName_encoder', None)
            if isinstance(evt_enc_info, dict):
                evt_vocab_size = len(evt_enc_info.get('classes_', [])) + 1
        except Exception:
            pass

    if temporal_cutoff is None:
        temporal_cutoff = float(edges['ts'].quantile(0.8))
        print("Warning: temporal_cutoff missing; using 0.8 quantile:", temporal_cutoff)
    temporal_cutoff = float(temporal_cutoff)

    edges = edges[edges['label'] >= 0].copy()
    edges = edges.sort_values('ts').reset_index(drop=True)

    edge_num_cols = [c for c in edges.columns if c.endswith('_mm')]
    if len(edge_num_cols) == 0:
        exclude = {'src','dst','ts','label','class_label_text','processName_enc','eventName_enc'}
        edge_num_cols = [c for c in edges.columns if c not in exclude and np.issubdtype(edges[c].dtype, np.number)]
    print("Edge numeric columns:", edge_num_cols)

    node_std_cols = [c for c in nodes.columns if c.endswith('_std')]
    if len(node_std_cols) > 0:
        node_feat_cols = node_std_cols
    else:
        node_feat_cols = [c for c in nodes.columns if c.startswith('node_') and c not in ('node_id','node_label_text')]
    print("Node feature columns:", node_feat_cols)

    node_ids = nodes['node_id'].astype(int).tolist()
    node_to_index = {int(nid): idx for idx, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)

    node_feat_array = nodes[node_feat_cols].fillna(0).to_numpy(dtype=np.float32)
    node_feats_tensor = torch.from_numpy(node_feat_array).to(device)

    srcs = edges['src'].astype(int).tolist()
    dsts = edges['dst'].astype(int).tolist()

    missing = set(srcs + dsts) - set(node_to_index.keys())
    if missing:
        print("Adding missing nodes from edges to node features with zeros:", len(missing))
        for nid in missing:
            node_to_index[nid] = n_nodes
            node_ids.append(nid)
            n_nodes += 1
        extra = torch.zeros((len(missing), node_feats_tensor.shape[1]), dtype=torch.float32, device=device)
        node_feats_tensor = torch.cat([node_feats_tensor, extra], dim=0)

    src_idx = torch.tensor([node_to_index[int(x)] for x in srcs], dtype=torch.long, device=device)
    dst_idx = torch.tensor([node_to_index[int(x)] for x in dsts], dtype=torch.long, device=device)

    edge_num_array = edges[edge_num_cols].fillna(0).to_numpy(dtype=np.float32)
    edge_feat_tensor_all = torch.from_numpy(edge_num_array).to(device)

    proc_enc_idx_t = None
    evt_enc_idx_t = None
    proc_emb = None
    evt_emb = None
    proc_emb_dim = 8
    evt_emb_dim = 8
    if 'processName_enc' in edges.columns:
        proc_idx = edges['processName_enc'].fillna(0).astype(int).to_numpy()
        proc_enc_idx_t = torch.from_numpy(proc_idx).to(device).long()
        if proc_vocab_size is None:
            proc_vocab_size = int(proc_enc_idx_t.max().item()) + 1
        proc_emb = nn.Embedding(proc_vocab_size, proc_emb_dim, padding_idx=0).to(device)
    if 'eventName_enc' in edges.columns:
        evt_idx = edges['eventName_enc'].fillna(0).astype(int).to_numpy()
        evt_enc_idx_t = torch.from_numpy(evt_idx).to(device).long()
        if evt_vocab_size is None:
            evt_vocab_size = int(evt_enc_idx_t.max().item()) + 1
        evt_emb = nn.Embedding(evt_vocab_size, evt_emb_dim, padding_idx=0).to(device)

    emb_total_dim = 0
    if proc_emb is not None:
        emb_total_dim += proc_emb_dim
    if evt_emb is not None:
        emb_total_dim += evt_emb_dim
    edge_feat_dim = edge_feat_tensor_all.shape[1] + emb_total_dim

    labels_all = torch.from_numpy(edges['label'].astype(int).to_numpy()).long().to(device)
    ts_all = torch.from_numpy(edges['ts'].astype(np.float32).to_numpy()).float().to(device)
    max_ts = float(ts_all.max()) if ts_all.numel() > 0 else 1.0

    train_mask = edges['ts'] <= temporal_cutoff
    val_mask = edges['ts'] > temporal_cutoff
    train_indices = np.where(train_mask.values)[0].tolist()
    val_indices = np.where(val_mask.values)[0].tolist()
    if len(train_indices) == 0 or len(val_indices) == 0:
        n = len(edges)
        split = int(0.8 * n)
        train_indices = list(range(0, split))
        val_indices = list(range(split, n))

    print(f"Train edges: {len(train_indices)}  Val edges: {len(val_indices)}  n_nodes: {n_nodes}")

    node_feat_dim = node_feats_tensor.shape[1]
    msg_input_dim = mem_dim + mem_dim + edge_feat_dim
    msg_net = MLP(msg_input_dim, [msg_dim], out_dim=msg_dim, dropout=0.1).to(device)

    time_enc_dim = 2
    clf_input_dim = mem_dim + mem_dim + node_feat_dim + node_feat_dim + edge_feat_dim + msg_dim + time_enc_dim
    classifier = MLP(clf_input_dim, [hidden_dim, hidden_dim//2], out_dim=3, dropout=0.2).to(device)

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
    if proc_emb is not None:
        params += list(proc_emb.parameters())
    if evt_emb is not None:
        params += list(evt_emb.parameters())
    optim = torch.optim.Adam(params, lr=lr)

    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=10, gamma=0.5)

    memory = torch.zeros((n_nodes, mem_dim), dtype=torch.float32, device=device)
    with torch.no_grad():
        memory[:node_feats_tensor.shape[0]] = mem_init_proj(node_feats_tensor).detach()

    history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[], 'epoch_time':[]}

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
            p_idx = proc_enc_idx_t[bidx] if proc_enc_idx_t is not None else None
            e_idx = evt_enc_idx_t[bidx] if evt_enc_idx_t is not None else None
            if p_idx is not None:
                p_emb_batch = proc_emb(p_idx) if proc_emb is not None else empty_emb(edge_num.shape[0], device)
            else:
                p_emb_batch = empty_emb(edge_num.shape[0], device)
            if e_idx is not None:
                e_emb_batch = evt_emb(e_idx) if evt_emb is not None else empty_emb(edge_num.shape[0], device)
            else:
                e_emb_batch = empty_emb(edge_num.shape[0], device)
            edge_f = torch.cat([edge_num, p_emb_batch, e_emb_batch], dim=1)

            s_mem = memory_snapshot[s_idx]
            d_mem = memory_snapshot[d_idx]
            s_node = node_feats_tensor[s_idx]
            d_node = node_feats_tensor[d_idx]
            msg_in = torch.cat([s_mem, d_mem, edge_f], dim=1)
            msg = msg_net(msg_in)
            t_enc = time_encoding_scalar(ts_all[bidx], max_ts, device)
            clf_in = torch.cat([s_mem, d_mem, s_node, d_node, edge_f, msg, t_enc], dim=1)
            logits = classifier(clf_in)
            loss = F.cross_entropy(logits, labels_all[bidx])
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
            probs_all = np.zeros((0, 3))
        avg_loss = float(np.mean(losses)) if losses else 0.0
        acc = float(accuracy_score(labels_all_local, preds_all)) if len(preds_all)>0 else 0.0
        return avg_loss, acc, labels_all_local, preds_all, penultimate_embs, probs_all

    print("Starting training on device:", device)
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
            p_idx = proc_enc_idx_t[bidx] if proc_enc_idx_t is not None else None
            e_idx = evt_enc_idx_t[bidx] if proc_enc_idx_t is not None else None
            if p_idx is not None:
                p_emb_batch = proc_emb(p_idx) if proc_emb is not None else empty_emb(edge_num.shape[0], device)
            else:
                p_emb_batch = empty_emb(edge_num.shape[0], device)
            if e_idx is not None:
                e_emb_batch = evt_emb(e_idx) if evt_emb is not None else empty_emb(edge_num.shape[0], device)
            else:
                e_emb_batch = empty_emb(edge_num.shape[0], device)
            edge_f = torch.cat([edge_num, p_emb_batch, e_emb_batch], dim=1)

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
            loss = F.cross_entropy(logits, y)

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

        memory_snapshot = build_memory_snapshot(n_nodes, mem_dim, mem_init_proj, node_feats_tensor,
                                               src_idx, dst_idx, edge_feat_tensor_all,
                                               proc_enc_idx_t, evt_enc_idx_t,
                                               proc_emb if proc_emb is not None else (lambda idx: empty_emb(idx.size(0), device)),
                                               evt_emb if evt_emb is not None else (lambda idx: empty_emb(idx.size(0), device)),
                                               msg_net, gru_cell, train_indices, batch_size, device)

        val_loss_epoch, val_acc_epoch, val_labels, val_preds, val_embs, val_probs = evaluate_indices(memory_snapshot, val_indices, batch_size)

        epoch_time = time.time() - t0
        history['train_loss'].append(train_loss_epoch)
        history['val_loss'].append(val_loss_epoch)
        history['train_acc'].append(train_acc_epoch)
        history['val_acc'].append(val_acc_epoch)
        history['epoch_time'].append(epoch_time)

        scheduler.step()

        print(f"Epoch {epoch:03d} | time {epoch_time:.2f}s | train_loss {train_loss_epoch:.4f} | val_loss {val_loss_epoch:.4f} | train_acc {train_acc_epoch:.4f} | val_acc {val_acc_epoch:.4f}")

        ckpt = {
            'epoch': epoch,
            'classifier_state': classifier.state_dict(),
            'msg_net_state': msg_net.state_dict(),
            'gru_state': gru_cell.state_dict(),
            'mem_init_proj_state': mem_init_proj.state_dict(),
            'memory_snapshot': memory_snapshot.cpu().numpy(),
            'optimizer_state': optim.state_dict(),
            'history': history,
            'node_to_index': node_to_index
        }
        torch.save(ckpt, os.path.join(out_dir, f'model_epoch_{epoch}.pt'))

    # After training: final validation evaluation and plots (use last memory_snapshot)
    print("Training finished — producing final metrics & publication-quality plots...")
    final_val_loss, final_val_acc, val_labels, val_preds, val_embs, val_probs = evaluate_indices(memory_snapshot, val_indices, batch_size)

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
    max_points_for_scatter = 2500   # <= this many individual points will be plotted; otherwise subsample
    swarm_safe_threshold = 1500     # only use swarmplot for <= this many points; else use stripplot (much faster)
    plot_seed = int(seed) if 'seed' in locals() else 42
    rng = np.random.RandomState(plot_seed)

    # -------------------------
    # COLOR CHANGES (user request)
    # - bright blue for class 0 (#007bff)
    # - bright red  for class 1 (#ff2d2d)
    # - bright green for class 2 (#00c853)
    # -------------------------
    bright_blue = "#007bff"   # bright blue (class 0)
    bright_red  = "#ff2d2d"   # bright red (class 1)
    bright_green = "#00c853"  # bright green (class 2)

    class_colors = {
        0: bright_blue,
        1: bright_red,
        2: bright_green
    }

    # Box/violin palettes use the same class order [0,1,2]
    box_palette = [class_colors[0], class_colors[1], class_colors[2]]
    violin_palette = [class_colors[0], class_colors[1], class_colors[2]]
    # t-SNE palette (explicit)
    tsne_palette = [class_colors[i] for i in sorted(class_colors.keys())]

    # Confusion matrix: leave the colormap as it was (user asked not to change confusion matrix)
    cm_cmap = LinearSegmentedColormap.from_list("cm_peach_navy", ["#fde8d6", "#cfa08b", "#6b5b7a", "#0b1226"])

    # -------------------------
    # Confusion matrix (styled like image 1) — unchanged colormap
    # -------------------------
    cm = confusion_matrix(val_labels, val_preds, labels=[0,1,2])
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cm_cmap, xticklabels=['normal','sus','evil'], yticklabels=['normal','sus','evil'], cbar=True)
    plt.xlabel("Prediction", fontsize=13)
    plt.ylabel("Actual", fontsize=13)
    plt.title("Confusion Matrix", fontsize=16)
    cm_path_pdf = os.path.join(out_dir, 'confusion_matrix_pub.pdf')
    cm_path_png = os.path.join(out_dir, 'confusion_matrix_pub.png')
    plt.tight_layout()
    plt.savefig(cm_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
    plt.savefig(cm_path_png, format='png', bbox_inches='tight', dpi=300)
    plt.close()
    print("Saved confusion matrix to", cm_path_pdf, "and", cm_path_png)

    # Print metrics
    try:
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(val_labels, val_preds, average='macro', zero_division=0)
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(val_labels, val_preds, average=None, labels=[0,1,2], zero_division=0)
    except Exception:
        precision_macro = recall_macro = f1_macro = 0.0
        precision_per_class = recall_per_class = f1_per_class = [0.0,0.0,0.0]

    print("\nFinal classification results (validation):")
    print(f"Accuracy: {final_val_acc:.4f}")
    print(f"Precision (macro): {precision_macro:.4f}")
    print(f"Recall (macro):    {recall_macro:.4f}")
    print(f"F1 (macro):        {f1_macro:.4f}")
    print("\nPer-class Precision / Recall / F1:")
    for idx, cls_name in enumerate(['normal','sus','evil']):
        p = precision_per_class[idx] if idx < len(precision_per_class) else 0.0
        r = recall_per_class[idx] if idx < len(recall_per_class) else 0.0
        f = f1_per_class[idx] if idx < len(f1_per_class) else 0.0
        print(f"  {cls_name:6s} -> Precision: {p:.4f}  Recall: {r:.4f}  F1: {f:.4f}")

    print("\nClassification report:\n")
    print(classification_report(val_labels, val_preds, labels=[0,1,2], target_names=['normal','sus','evil'], zero_division=0))

    # -------------------------
    # t-SNE (uses tsne_palette above)
    # -------------------------
    if val_embs.shape[0] > 0:
        n_samples = val_embs.shape[0]
        if n_samples < 3:
            print(f"Too few validation embedding samples for t-SNE (n_samples={n_samples}). Skipping t-SNE.")
        else:
            pca_dim = min(50, val_embs.shape[1], n_samples-1)
            if pca_dim < 1:
                print("PCA dimension computed < 1; skipping t-SNE.")
            else:
                if n_samples > 1000 and pca_dim < val_embs.shape[1]:
                    pca = PCA(n_components=pca_dim, random_state=42)
                    val_embs_reduced = pca.fit_transform(val_embs)
                else:
                    val_embs_reduced = val_embs
                perplexity = min(30, max(5, n_samples//10))
                print("Running t-SNE (perplexity=", perplexity, ") on", val_embs_reduced.shape)
                tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate=200, random_state=42, init='pca')
                emb2d = tsne.fit_transform(val_embs_reduced.astype(np.float32))
                plt.figure(figsize=(8,6))
                labels_arr = np.array(val_labels)
                class_names = {0:'normal',1:'sus',2:'evil'}
                for i, cls in enumerate(sorted(np.unique(labels_arr))):
                    mask = labels_arr == cls
                    label_name = class_names.get(int(cls), str(cls))
                    plt.scatter(emb2d[mask,0], emb2d[mask,1], s=28, label=label_name, alpha=0.85, linewidths=0, c=[tsne_palette[int(cls)]])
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
                print("Saved t-SNE to", tsne_path_pdf, "and", tsne_path_png)

        # PCA 2D scatter (match t-SNE colors)
        try:
            pca2 = PCA(n_components=2, random_state=42)
            emb_pca2 = pca2.fit_transform(val_embs)
            ev = pca2.explained_variance_ratio_
            plt.figure(figsize=(8,6))
            labels_arr = np.array(val_labels)
            for cls in sorted(np.unique(labels_arr)):
                mask = labels_arr == cls
                label_name = class_names.get(int(cls), str(cls))
                plt.scatter(emb_pca2[mask,0], emb_pca2[mask,1], s=28, label=label_name, alpha=0.85, linewidths=0, c=[tsne_palette[int(cls)]])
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
            print("Saved PCA plot to", pca_path_pdf, "and", pca_path_png)
        except Exception as e:
            print("PCA plotting failed:", e)
    else:
        print("No validation embeddings to run t-SNE/PCA on.")

    # -------------------------
    # Box plot (uses box_palette changed above)
    # -------------------------
    try:
        if val_probs.shape[0] > 0:
            prob_cols = [f'prob_{i}' for i in range(val_probs.shape[1])]
            dfp = pd.DataFrame(val_probs, columns=prob_cols)
            dfp['true_label'] = np.array(val_labels)
            dfm = pd.melt(dfp, id_vars=['true_label'], value_vars=prob_cols, var_name='pred_class', value_name='prob')
            dfm['pred_class'] = dfm['pred_class'].str.replace('prob_', '').astype(int)
            sample_counts = dfp['true_label'].value_counts().to_dict()

            plt.figure(figsize=(8,5))
            sns.boxplot(
                x='pred_class', y='prob', hue='true_label', data=dfm,
                showfliers=False, palette=box_palette, width=0.6
            )
            total_points = dfm.shape[0]
            if total_points <= max_points_for_scatter:
                sns.stripplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                              dodge=True, size=2.5, alpha=0.35, palette=box_palette, jitter=0.2, linewidth=0)
                plt.gca().get_legend().remove()
            else:
                n_sample = min(max_points_for_scatter, total_points)
                dfm_sample = dfm.sample(n=n_sample, random_state=plot_seed)
                sns.stripplot(x='pred_class', y='prob', hue='true_label', data=dfm_sample,
                              dodge=True, size=2.0, alpha=0.25, palette=box_palette, jitter=0.2, linewidth=0)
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
            print("Saved boxplot to", box_path_pdf, "and", box_path_png)
        else:
            print("No validation probabilities to plot box/violin.")
    except Exception as e:
        print("Failed to create box/violin plots:", e)

    # -------------------------
    # Violin plot (uses violin_palette changed above, bw_method to avoid deprecation)
    # -------------------------
    try:
        if val_probs.shape[0] > 0:
            plt.figure(figsize=(8,5))
            sns.violinplot(
                x='pred_class', y='prob', hue='true_label', data=dfm,
                dodge=True, bw_method=0.2, cut=0, inner='quartile', palette=violin_palette
            )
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
            print("Saved violin plot to", violin_path_pdf, "and", violin_path_png)
    except Exception as e:
        print("Failed to create violin plot:", e)

    # -------------------------
    # NEW: Violin + Box combined plot (user requested)
    # -------------------------
    try:
        if val_probs.shape[0] > 0:
            plt.figure(figsize=(9,6))
            ax = plt.gca()
            # violin (back)
            sns.violinplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                           dodge=True, inner=None, palette=violin_palette, cut=0, bw_method=0.2, alpha=0.85)
            # overlay slim boxplots (black outlines to keep them distinct)
            sns.boxplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                        showcaps=True, boxprops={'facecolor':'none', "zorder":10},
                        showfliers=False, whiskerprops={'linewidth':1.0}, width=0.12, dodge=True,
                        palette=['k']*3)
            # points (subsample if too many)
            total_points = dfm.shape[0]
            if total_points <= max_points_for_scatter:
                pts = dfm
            else:
                pts = dfm.sample(n=min(max_points_for_scatter, total_points), random_state=plot_seed)
            sns.stripplot(x='pred_class', y='prob', hue='true_label', data=pts,
                          dodge=True, size=1.8, alpha=0.28, palette=box_palette, jitter=0.2, linewidth=0)
            # tidy legend: keep only first three entries (true_label)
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
            print("Saved combined violin+box plot to", violin_box_pdf, "and", violin_box_png)
    except Exception as e:
        print("Failed to create combined violin+box plot:", e)

    # -------------------------
    # Swarm/Strip plot (uses box_palette)
    # -------------------------
    try:
        if val_probs.shape[0] > 0:
            plt.figure(figsize=(8,5))
            total_points = dfm.shape[0]
            if total_points <= swarm_safe_threshold:
                sns.swarmplot(x='pred_class', y='prob', hue='true_label', data=dfm, palette=box_palette, size=2.5, dodge=True)
            else:
                n_sample = min(max_points_for_scatter, total_points)
                dfm_sample = dfm.sample(n=n_sample, random_state=plot_seed)
                sns.stripplot(x='pred_class', y='prob', hue='true_label', data=dfm_sample,
                              palette=box_palette, size=2.0, dodge=True, jitter=0.25, linewidth=0)
            plt.xlabel("Predicted class (0=normal,1=sus,2=evil)", fontsize=13)
            plt.ylabel("Predicted probability", fontsize=13)
            plt.ylim(-0.02, 1.02)
            plt.title("Swarm / strip plot of predicted probabilities by true label", fontsize=16)
            plt.legend(title='True label', bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.tight_layout()
            swarm_path_pdf = os.path.join(out_dir, 'swarmplot_probs_pub.pdf')
            swarm_path_png = os.path.join(out_dir, 'swarmplot_probs_pub.png')
            plt.savefig(swarm_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
            plt.savefig(swarm_path_png, format='png', bbox_inches='tight', dpi=300)
            plt.close()
            print("Saved swarm plot to", swarm_path_pdf, "and", swarm_path_png)
    except Exception as e:
        print("Failed to create swarm plot:", e)

    # -------------------------
    # Raincloud approximation (uses box_palette)
    # -------------------------
    try:
        if val_probs.shape[0] > 0:
            plt.figure(figsize=(9,5))
            ax = plt.gca()
            sns.violinplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                           dodge=True, inner=None, palette=box_palette, cut=0, bw_method=0.2, alpha=0.9)
            sns.boxplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                        showcaps=True, boxprops={'facecolor':'none', "zorder":10}, showfliers=False,
                        whiskerprops={'linewidth':1.0}, width=0.12, dodge=True, palette=['k']*3)
            total_points = dfm.shape[0]
            if total_points <= max_points_for_scatter:
                points_df = dfm
            else:
                points_df = dfm.sample(n=min(max_points_for_scatter, total_points), random_state=plot_seed)
            sns.stripplot(x='pred_class', y='prob', hue='true_label', data=points_df,
                          dodge=True, size=1.8, alpha=0.28, palette=box_palette, jitter=0.2, linewidth=0)
            handles, labels = ax.get_legend_handles_labels()
            if len(handles) > 0:
                ax.legend(handles[0:3], labels[0:3], title='True label', bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.xlabel("Predicted class (0=normal,1=sus,2=evil)", fontsize=13)
            plt.ylabel("Predicted probability", fontsize=13)
            plt.ylim(-0.02, 1.02)
            plt.title("Raincloud (violin+box+points) of predicted probabilities by true label", fontsize=16)
            plt.tight_layout()
            raincloud_path_pdf = os.path.join(out_dir, 'raincloud_probs_pub.pdf')
            raincloud_path_png = os.path.join(out_dir, 'raincloud_probs_pub.png')
            plt.savefig(raincloud_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
            plt.savefig(raincloud_path_png, format='png', bbox_inches='tight', dpi=300)
            plt.close()
            print("Saved raincloud plot to", raincloud_path_pdf, "and", raincloud_path_png)
    except Exception as e:
        print("Failed to create raincloud plot:", e)

    # -------------------------
    # Bean approximation (uses violin_palette)
    # -------------------------
    try:
        if val_probs.shape[0] > 0:
            plt.figure(figsize=(9,6))
            ax = plt.gca()
            sns.violinplot(x='pred_class', y='prob', hue='true_label', data=dfm,
                           dodge=True, inner=None, palette=violin_palette, cut=0, bw_method=0.2, alpha=0.9)
            total_points = dfm.shape[0]
            if total_points <= max_points_for_scatter:
                pts = dfm
            else:
                pts = dfm.sample(n=min(max_points_for_scatter, total_points), random_state=plot_seed)
            sns.stripplot(x='pred_class', y='prob', hue='true_label', data=pts,
                          dodge=True, size=1.8, alpha=0.25, palette=violin_palette, jitter=0.25, linewidth=0)
            handles, labels = ax.get_legend_handles_labels()
            if len(handles) > 0:
                ax.legend(handles[0:3], labels[0:3], title='True label', bbox_to_anchor=(1.02, 1), loc='upper left')
            grouped = dfm.groupby(['pred_class', 'true_label'])['prob'].mean().reset_index()
            for _, row in grouped.iterrows():
                xbase = int(row['pred_class'])
                offset = -0.18 if int(row['true_label'])==0 else (0.0 if int(row['true_label'])==1 else 0.18)
                plt.plot(xbase + offset, row['prob'], marker='D', color='k', markersize=5)
            plt.xlabel("Predicted class (0=normal,1=sus,2=evil)", fontsize=13)
            plt.ylabel("Predicted probability", fontsize=13)
            plt.ylim(-0.02, 1.02)
            plt.title("Bean-like plot of predicted probabilities by true label", fontsize=16)
            plt.tight_layout()
            bean_path_pdf = os.path.join(out_dir, 'beanplot_probs_pub.pdf')
            bean_path_png = os.path.join(out_dir, 'beanplot_probs_pub.png')
            plt.savefig(bean_path_pdf, format='pdf', bbox_inches='tight', dpi=300)
            plt.savefig(bean_path_png, format='png', bbox_inches='tight', dpi=300)
            plt.close()
            print("Saved bean plot to", bean_path_pdf, "and", bean_path_png)
    except Exception as e:
        print("Failed to create bean plot:", e)

    # -------------------------
    # ROC AUC (polished) - uses tsne_palette
    # -------------------------
    try:
        n_classes = val_probs.shape[1] if val_probs.ndim==2 else 0
        if val_probs.shape[0] > 0 and n_classes >= 2 and len(np.unique(val_labels)) > 1:
            y_true = label_binarize(val_labels, classes=[0,1,2])
            if y_true.shape[1] != val_probs.shape[1]:
                pad_cols = val_probs.shape[1] - y_true.shape[1]
                if pad_cols > 0:
                    y_true = np.hstack([y_true, np.zeros((y_true.shape[0], pad_cols), dtype=int)])

            fpr = dict()
            tpr = dict()
            roc_auc = dict()
            plt.figure(figsize=(8,6))
            for i in range(n_classes):
                try:
                    fpr[i], tpr[i], _ = roc_curve(y_true[:, i], val_probs[:, i])
                    roc_auc[i] = auc(fpr[i], tpr[i])
                    plt.plot(fpr[i], tpr[i], lw=2.5, label=f"Class {i} (AUC = {roc_auc[i]:0.3f})", color=tsne_palette[i])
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
            print("Saved ROC AUC plots to", roc_path_pdf, "and", roc_path_png)
            if roc_auc_macro is not None:
                print(f"ROC AUC (macro, OVR): {roc_auc_macro:.4f}")
        else:
            print("Not enough classes/samples to compute ROC AUC.")
    except Exception as e:
        print("Failed to compute ROC/ROC AUC:", e)

    # -------------------------
    # Train/val curves (polished) - set explicit colors per user request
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
    print("Saved train/val curves to", curves_path_pdf, "and", curves_path_png)

    results = {
        'history': history,
        'final_val_loss': final_val_loss,
        'final_val_acc': final_val_acc,
        'val_confusion_matrix': cm.tolist()
    }
    with open(os.path.join(out_dir, 'train_log.json'), 'w') as fh:
        json.dump(results, fh, indent=2)
    print("Saved train_log.json")

    print("All done. Results stored in:", out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_dir', type=str, default='./processed_90000', help='Folder with edges.csv and node_features.csv')
    parser.add_argument('--out_dir', type=str, default='./results_90000', help='Folder to save outputs')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--mem_dim', type=int, default=32)
    parser.add_argument('--msg_dim', type=int, default=32)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    args = parser.parse_args()
    main(args.processed_dir, args.out_dir, epochs=args.epochs, batch_size=args.batch_size,
         lr=args.lr, mem_dim=args.mem_dim, msg_dim=args.msg_dim, hidden_dim=args.hidden_dim,
         seed=args.seed, grad_clip=args.grad_clip)
