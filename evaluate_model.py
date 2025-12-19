"""
LightGCN implementation for link prediction using PyTorch's built-in sparse tensors.

Requirements:
    - torch
    - numpy
    - tqdm
"""
import argparse
import os
import pickle
import random
from datetime import date
from typing import Tuple

import numpy as np
import torch
from torch import nn
import time

# =========================
# Utilities (dataset-specific)
# =========================

from utils import (
    NUM_OF_VERTICES,
    calculate_ROC,
    create_training_data_biased,
)

from tqdm import tqdm

# =========================
# Reproducibility
# =========================

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# =========================
# Graph construction
# =========================

def filter_edges_until(full_graph: np.ndarray, until_year: int) -> np.ndarray:
    day_origin = date(1990, 1, 1)
    cutoff = (date(until_year, 12, 31) - day_origin).days
    return full_graph[full_graph[:, 2] < cutoff]


def build_norm_adj_pyg(edge_array: np.ndarray, num_nodes: int, time_decay_alpha: float = 0.0) -> torch.Tensor:
    """
    Build a symmetric normalized adjacency as a PyTorch sparse COO tensor,
    only including nodes < num_nodes.
    
    Returns a coalesced sparse COO tensor of shape (num_nodes, num_nodes).
    """
    # Keep edges where both nodes are within num_nodes
    mask = (edge_array[:, 0] < num_nodes) & (edge_array[:, 1] < num_nodes)
    edge_array = edge_array[mask]

    u, v = edge_array[:, 0], edge_array[:, 1]
    data = np.ones(len(u), dtype=np.float32)

    # Symmetrize edges
    row = np.concatenate([u, v])
    col = np.concatenate([v, u])
    val = np.concatenate([data, data])

    # Degree normalization
    deg = np.bincount(row, weights=val, minlength=num_nodes)
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    deg_inv_sqrt[~np.isfinite(deg_inv_sqrt)] = 0.0
    val_norm = deg_inv_sqrt[row] * deg_inv_sqrt[col] * val

    # Convert to PyTorch sparse COO tensor
    indices = torch.tensor(np.stack([row, col]), dtype=torch.long)
    values = torch.tensor(val_norm, dtype=torch.float32)
    adj = torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes))
    return adj.coalesce()


# =========================
# Model
# =========================

class LightGCN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        embedding_dim: int,
        num_layers: int,
        adj: torch.Tensor,
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.xavier_uniform_(self.embedding.weight)
        self.num_layers = num_layers
        self.adj = adj

    def propagate(self) -> torch.Tensor:
        """
        Compute final node embeddings using LightGCN propagation.
        Executed ONCE per epoch (or per batch for gradient computation).
        """
        x = self.embedding.weight
        out = x

        for _ in range(self.num_layers):
            # Use torch.sparse.mm for sparse matrix multiplication
            x = torch.sparse.mm(self.adj, x)
            out = out + x

        return out / (self.num_layers + 1)

# =========================
# Loss & Sampling
# =========================

def sample_negatives(nodes, num_nodes, adj_lists):
    """Sample negative nodes that are not neighbors of the given nodes."""
    negs = []
    nodes_np = nodes.cpu().numpy()
    device = nodes.device
    for node in nodes_np:
        node = int(node)
        neighbors = adj_lists.get(node, set())
        max_attempts = 100
        for _ in range(max_attempts):
            neg = np.random.randint(num_nodes)
            if neg not in neighbors:
                negs.append(neg)
                break
        else:
            # Fallback: just pick a random node if we can't find a non-neighbor
            negs.append(np.random.randint(num_nodes))
    return torch.tensor(negs, device=device, dtype=torch.long)


def bpr_loss(z, u, v_pos, v_neg):
    """
    z: node embeddings, shape [num_nodes, emb_dim]
    u: batch of users/nodes, shape [batch_size]
    v_pos: batch of positive neighbors, shape [batch_size]
    v_neg: batch of negative neighbors, shape [batch_size]
    """
    u_emb = z[u]         # [batch_size, emb_dim]
    v_pos_emb = z[v_pos] # [batch_size, emb_dim]
    v_neg_emb = z[v_neg] # [batch_size, emb_dim]

    pos_score = (u_emb * v_pos_emb).sum(dim=1)  # [batch_size]
    neg_score = (u_emb * v_neg_emb).sum(dim=1)  # [batch_size]

    loss = -torch.log(torch.sigmoid(pos_score - neg_score) + 1e-8).mean()
    return loss

# =========================
# Evaluation
# =========================

@torch.no_grad()
def evaluate_auc(
    z: torch.Tensor,
    pairs: torch.Tensor,
    labels: np.ndarray,
) -> float:
    scores = (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(dim=1)
    sorted_idx = torch.argsort(scores, descending=True).cpu().numpy()
    return calculate_ROC(sorted_idx, labels)

# =========================
# Training
# =========================
def train_lightgcn(
    args,
    full_dynamic_graph_sparse: np.ndarray,
    unconnected_vertex_pairs: np.ndarray,
    unconnected_vertex_pairs_solution: np.ndarray,
    year_start: int,
    years_delta: int,
    vertex_degree_cutoff: int,
    min_edges: int,
    data_source: str,
):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seed_all(args.seed)

    # ---- positive edges for training ----
    train_edges = filter_edges_until(full_dynamic_graph_sparse, year_start - years_delta)
    eval_edges = filter_edges_until(full_dynamic_graph_sparse, year_start)

    # ---- adjacency matrices ----
    adj_train = build_norm_adj_pyg(train_edges, NUM_OF_VERTICES, args.time_decay_alpha).to(device)
    adj_eval = build_norm_adj_pyg(eval_edges, NUM_OF_VERTICES, args.time_decay_alpha).to(device)

    # ---- train/validation split ----
    perm = np.random.permutation(len(train_edges))
    split = int(0.9 * len(perm))
    train_idx, val_idx = perm[:split], perm[split:]

    train_pairs = torch.tensor(train_edges[train_idx, :2], dtype=torch.long, device=device)
    val_pairs = torch.tensor(train_edges[val_idx, :2], dtype=torch.long, device=device)

    # create adjacency dict for fast negative sampling
    adj_lists = {}
    for u, v in train_edges[:, :2]:
        adj_lists.setdefault(u, set()).add(v)
        adj_lists.setdefault(v, set()).add(u)

    # ---- model ----
    model = LightGCN(NUM_OF_VERTICES, args.embedding_dim, args.layers, adj_train)
    model.adj = adj_train
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    # ---- training loop ----
    num_batches = int(np.ceil(len(train_pairs) / args.batch_size))
    for epoch in range(1, args.epochs + 1):
        model.train()

        perm = torch.randperm(train_pairs.size(0), device=device)
        total_loss = 0.0
        
        batch_range = range(0, train_pairs.size(0), args.batch_size)
        if epoch % args.eval_every == 0:
            batch_range = tqdm(batch_range, desc=f"Epoch {epoch:03d}", unit="batch")
        
        for i in batch_range:
            optimizer.zero_grad(set_to_none=True)
            
            # Compute embeddings (part of computation graph for gradients)
            z = model.propagate()
            
            batch = train_pairs[perm[i : i + args.batch_size]]
            u, v_pos = batch[:, 0], batch[:, 1]
            v_neg = sample_negatives(u, NUM_OF_VERTICES, adj_lists)

            loss = bpr_loss(z, u, v_pos, v_neg)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()


        # ---- validation ----
        if epoch % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                z_val = model.propagate()
                # Sample negatives for validation pairs
                v_neg = sample_negatives(val_pairs[:, 0], NUM_OF_VERTICES, adj_lists)
                val_pairs_full = torch.cat([val_pairs, torch.stack([val_pairs[:, 0], v_neg], dim=1)], dim=0)
                val_labels_full = np.concatenate([np.ones(len(val_pairs)), np.zeros(len(v_neg))])

                val_auc = evaluate_auc(z_val, val_pairs_full, val_labels_full)
            avg_loss = total_loss / num_batches
            print(f"[{data_source}] epoch {epoch:03d} | loss={avg_loss:.4f} | val_auc={val_auc:.4f}")

    # ---- final evaluation on unseen edges ----
    model.eval()
    model.adj = adj_eval
    with torch.no_grad():
        eval_pairs = torch.tensor(unconnected_vertex_pairs, dtype=torch.long, device=device)
        z_final = model.propagate()
        auc_eval = evaluate_auc(z_final, eval_pairs, np.asarray(unconnected_vertex_pairs_solution))

    # Log final result
    log_name = f"logs_lightgcn_{data_source}.txt"
    with open(log_name, "a") as log_file:
        log_file.write(
            f"AUC={auc_eval:.4f} | delta={years_delta} cutoff={vertex_degree_cutoff} "
            f"min_edges={min_edges} edges_used={args.edges_used} "
            f"dim={args.embedding_dim} layers={args.layers} epochs={args.epochs} "
            f"lr={args.learning_rate} wd={args.weight_decay}\n"
        )

    return auc_eval


# =========================
# Main  
# =========================

def main():
    parser = argparse.ArgumentParser("LightGCN (BPR loss, PyTorch sparse tensors)")
    parser.add_argument("--data_dir", default=".")
    parser.add_argument("--dataset_file", default=None)
    parser.add_argument("--edges_used", type=int, default=500_000)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--time_decay_alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval_every", type=int, default=1)
    args = parser.parse_args()

    def run_dataset(path):
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            
            # Unpack: full_dynamic_graph_sparse, unconnected_vertex_pairs, 
            # unconnected_vertex_pairs_solution, year_start, years_delta, 
            # vertex_degree_cutoff, min_edges
            if len(data) != 7:
                print(f"Error: Expected 7 items from pickle, got {len(data)}")
                return
            
            auc = train_lightgcn(args, *data, os.path.basename(path))
            print(f"Finished {path} | AUC={auc:.4f}")
        except Exception as e:
            print(f"Error processing {path}: {e}")
            import traceback
            traceback.print_exc()

    if args.dataset_file:
        run_dataset(args.dataset_file)
        return

    for fname in sorted(os.listdir(args.data_dir)):
        if fname.startswith("SemanticGraph_") and fname.endswith(".pkl"):
            run_dataset(os.path.join(args.data_dir, fname))


if __name__ == "__main__":
    main()
