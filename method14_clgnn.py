"""
Method 14: CL-GNN — Contrastive Learning + GNN (adapted for RNA-ligand)
Adapted from Sun et al., JCIM 2025.

Fix: Supervised contrastive pre-training (NT-Xent / InfoNCE) is now implemented
     within each training fold, rather than being skipped.

Augmentation strategy (applied to graph node features / edges):
  View 1: Random node-feature dropout — mask 10 % of features to 0.
  View 2: Random edge deletion — drop 10 % of edges.

Contrastive loss (NT-Xent):
  Positive pairs  = two augmented views of the same complex.
  Negative pairs  = all other complexes in the batch.
  Temperature     = 0.1  (following original CL-GNN paper).

Combined training loss = regression_loss + lambda * contrastive_loss
  lambda = 0.5  (supervised contrastive; we have labels so we train jointly).

Model: AttentiveFP-style GNN on RNA pocket residue graph + ligand atom graph.
       Graphs parsed by method13_graphscore utilities (20D RNA / 21D ligand).
       5-fold CV; save_results from utils.py.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results
from method13_graphscore import (
    parse_rna_graph, parse_lig_graph, compute_interaction_features,
    RNA_NODE_DIM, LIG_ATOM_DIM
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Contrastive hyperparameters
CL_TEMP       = 0.1   # NT-Xent temperature
CL_LAMBDA     = 0.5   # weight of contrastive loss relative to regression loss
FEAT_MASK_P   = 0.10  # fraction of node features to zero-mask (view 1)
EDGE_DROP_P   = 0.10  # fraction of edges to drop (view 2)
CONTACT_DIM   = 6


# -----------------------------------------------------------------------
# Graph augmentations
# -----------------------------------------------------------------------
def augment_feat_mask(feat, p=FEAT_MASK_P, rng=None):
    """View 1: randomly zero-mask p fraction of feature dimensions."""
    if rng is None:
        rng = np.random.default_rng()
    aug = feat.clone()
    n_feat = feat.shape[-1]
    mask_idx = rng.choice(n_feat, size=max(1, int(p * n_feat)), replace=False)
    aug[:, mask_idx] = 0.0
    return aug


def augment_edge_drop(edge_index, edge_weight, p=EDGE_DROP_P, rng=None):
    """View 2: randomly drop p fraction of edges."""
    if rng is None:
        rng = np.random.default_rng()
    n_edges = edge_index.shape[1]
    if n_edges == 0:
        return edge_index, edge_weight
    keep = rng.random(n_edges) >= p
    return edge_index[:, keep], edge_weight[keep]


# -----------------------------------------------------------------------
# NT-Xent contrastive loss
# -----------------------------------------------------------------------
def nt_xent_loss(z1, z2, temperature=CL_TEMP, eps=1e-8):
    """
    NT-Xent loss on a batch of embeddings.
    z1, z2: (N, D) — two augmented views of the same N complexes.
    Positive pairs: (z1[i], z2[i]).
    Negative pairs: all other (i, j) pairs within the batch.
    """
    n = z1.shape[0]
    if n < 2:
        return torch.tensor(0.0, device=z1.device)

    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    # Build 2N representations: [z1; z2]
    representations = torch.cat([z1, z2], dim=0)             # (2N, D)
    sim_matrix = torch.mm(representations, representations.T) / temperature  # (2N, 2N)

    # Mask self-similarities
    mask = torch.eye(2 * n, device=z1.device).bool()
    sim_matrix = sim_matrix.masked_fill(mask, -1e9)

    # Positive pair indices: (i, i+N) and (i+N, i)
    pos_ij = torch.cat([torch.arange(n), torch.arange(n, 2 * n)], dim=0)  # (2N,)
    pos_ji = torch.cat([torch.arange(n, 2 * n), torch.arange(n)], dim=0)  # (2N,)
    pos_sim = sim_matrix[pos_ij, pos_ji].unsqueeze(1)                       # (2N, 1)

    # Numerator: exp(positive sim)
    # Denominator: sum of exp over all non-self pairs
    logits = torch.cat([pos_sim, sim_matrix], dim=1)           # (2N, 2N+1)  first col = positive
    labels = torch.zeros(2 * n, dtype=torch.long, device=z1.device)  # positive is always index 0
    return F.cross_entropy(logits, labels)


# -----------------------------------------------------------------------
# AttentiveFP-style GNN layer
# -----------------------------------------------------------------------
class AttentiveGNNLayer(nn.Module):
    """AttentiveFP-style layer with gated attention and edge weights."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.msg_fn  = nn.Linear(in_dim * 2, out_dim)
        self.attn_fn = nn.Linear(in_dim * 2, 1)
        self.gru     = nn.GRUCell(out_dim, out_dim)

    def forward(self, x, edge_index, edge_weight=None):
        hidden_size = self.gru.hidden_size
        if edge_index.shape[1] == 0:
            # Isolated nodes — project x and pass as GRU input
            h0 = x[:, :hidden_size] if x.shape[1] >= hidden_size else \
                 F.pad(x, (0, hidden_size - x.shape[1]))
            dummy_in = torch.zeros(x.shape[0], hidden_size, device=x.device)
            return self.gru(dummy_in, h0)

        src, dst = edge_index[0], edge_index[1]
        pair = torch.cat([x[src], x[dst]], dim=-1)
        msgs = torch.relu(self.msg_fn(pair))
        attn = torch.sigmoid(self.attn_fn(pair))

        if edge_weight is not None and len(edge_weight) == msgs.shape[0]:
            attn = attn * edge_weight.unsqueeze(-1)

        weighted_msgs = msgs * attn
        agg = torch.zeros(x.shape[0], hidden_size, device=x.device)
        agg.index_add_(0, dst, weighted_msgs)

        h0 = x[:, :hidden_size] if x.shape[1] >= hidden_size else \
             F.pad(x, (0, hidden_size - x.shape[1]))
        return self.gru(agg, h0)


# -----------------------------------------------------------------------
# CL-GNN model
# -----------------------------------------------------------------------
class CLGNN_RNA(nn.Module):
    """
    AttentiveFP-style GNN with contrastive projection head.
    Outputs: (embedding, regression_prediction).
    """
    def __init__(self, rna_in=RNA_NODE_DIM, lig_in=LIG_ATOM_DIM,
                 contact_dim=CONTACT_DIM, hidden=64, n_layers=3, proj_dim=64):
        super().__init__()
        self.rna_proj = nn.Linear(rna_in, hidden)
        self.lig_proj = nn.Linear(lig_in, hidden)
        self.rna_gnn  = nn.ModuleList([AttentiveGNNLayer(hidden, hidden) for _ in range(n_layers)])
        self.lig_gnn  = nn.ModuleList([AttentiveGNNLayer(hidden, hidden) for _ in range(n_layers)])

        # Regression head
        self.fc_reg = nn.Sequential(
            nn.Linear(hidden * 2 + contact_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

        # Contrastive projection head (MLP onto lower-dim space)
        self.proj_head = nn.Sequential(
            nn.Linear(hidden * 2 + contact_dim, 128), nn.ReLU(),
            nn.Linear(128, proj_dim)
        )

    def encode(self, rna_feat, rna_edge, rna_ew, lig_feat, lig_edge, lig_ew, contact):
        """Shared encoder: GNN + global pooling → joint embedding."""
        rna_h = torch.relu(self.rna_proj(rna_feat))
        for layer in self.rna_gnn:
            rna_h = layer(rna_h, rna_edge, rna_ew)
        rna_g = rna_h.mean(0)                     # (hidden,)

        lig_h = torch.relu(self.lig_proj(lig_feat))
        for layer in self.lig_gnn:
            lig_h = layer(lig_h, lig_edge, lig_ew)
        lig_g = lig_h.mean(0)                     # (hidden,)

        return torch.cat([rna_g, lig_g, contact], dim=-1)  # (hidden*2 + contact_dim,)

    def forward(self, rna_feat, rna_edge, rna_ew, lig_feat, lig_edge, lig_ew, contact):
        z = self.encode(rna_feat, rna_edge, rna_ew, lig_feat, lig_edge, lig_ew, contact)
        return z, self.fc_reg(z.unsqueeze(0)).squeeze()

    def project(self, z):
        return self.proj_head(z)                  # for contrastive loss


# -----------------------------------------------------------------------
# Training with contrastive loss
# -----------------------------------------------------------------------
def train_fold(data_tr, y_tr, data_te, y_te, n_epochs=100, seed=42):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    model     = CLGNN_RNA().to(DEVICE)
    opt       = optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_reg  = nn.MSELoss()
    scheduler = optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)

    N = len(data_tr)

    for ep in range(n_epochs):
        model.train()
        perm = rng.permutation(N)

        # Collect batch embeddings for contrastive loss (process all samples per epoch)
        z_view1_list = []
        z_view2_list = []
        reg_loss_total = torch.tensor(0.0, device=DEVICE)
        n_reg = 0

        for i in perm:
            rf, re, rew, lf, le, lew, cf = [d.to(DEVICE) for d in data_tr[i]]
            y_t = torch.tensor(y_tr[i], dtype=torch.float, device=DEVICE)

            # View 1: feature masking
            rf_v1  = augment_feat_mask(rf, rng=rng)
            lf_v1  = augment_feat_mask(lf, rng=rng)
            z_v1, pred_v1 = model(rf_v1, re, rew, lf_v1, le, lew, cf)

            # View 2: edge dropout
            re_v2, rew_v2 = augment_edge_drop(re, rew, rng=rng)
            le_v2, lew_v2 = augment_edge_drop(le, lew, rng=rng)
            z_v2, pred_v2 = model(rf, re_v2, rew_v2, lf, le_v2, lew_v2, cf)

            z_view1_list.append(model.project(z_v1))
            z_view2_list.append(model.project(z_v2))

            # Regression loss from both views (averaged)
            reg_loss_total = reg_loss_total + loss_reg(pred_v1, y_t) + loss_reg(pred_v2, y_t)
            n_reg += 2

        # Contrastive loss over the full epoch batch
        z1 = torch.stack(z_view1_list, dim=0)   # (N, proj_dim)
        z2 = torch.stack(z_view2_list, dim=0)   # (N, proj_dim)
        cl_loss  = nt_xent_loss(z1, z2, temperature=CL_TEMP)
        mean_reg = reg_loss_total / max(n_reg, 1)

        total_loss = mean_reg + CL_LAMBDA * cl_loss
        opt.zero_grad()
        total_loss.backward()
        opt.step()
        scheduler.step()

    # Inference (no augmentation, no contrastive)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(data_te)):
            rf, re, rew, lf, le, lew, cf = [d.to(DEVICE) for d in data_te[i]]
            _, pred = model(rf, re, rew, lf, le, lew, cf)
            preds.append(pred.item())
    return np.array(preds)


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes | Device: {DEVICE}")

    print("Parsing graphs + interaction features...")
    all_data = []
    for _, row in df.iterrows():
        lig_feat, lig_edge, lig_ew, _, centroid = parse_lig_graph(
            row['lig_mol2'], row['lig_sdf'])
        rna_feat, rna_edge, rna_ew, _ = parse_rna_graph(
            row['rna_pdb'], lig_centroid=centroid)
        contact = torch.FloatTensor(
            compute_interaction_features(row['rna_pdb'], row['lig_mol2'], row['lig_sdf']))
        all_data.append((rna_feat, rna_edge, rna_ew, lig_feat, lig_edge, lig_ew, contact))

    y = df['pKd'].values
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []

    for fold, (tr, te) in enumerate(kf.split(range(len(all_data)))):
        print(f"  Fold {fold+1}/5...")
        pred = train_fold(
            [all_data[i] for i in tr], y[tr],
            [all_data[i] for i in te], y[te],
            seed=42 + fold
        )
        pr, _ = pearsonr(y[te], pred)
        sr, _ = spearmanr(y[te], pred)
        rmse  = np.sqrt(mean_squared_error(y[te], pred))
        mae   = np.mean(np.abs(y[te] - pred))
        prs.append(pr); srs.append(sr); rmses.append(rmse); maes.append(mae)
        print(f"    r={pr:.3f}  RMSE={rmse:.3f}")

    metrics = {
        'pearson_r':      np.mean(prs),         'pearson_r_std':  np.std(prs, ddof=1),
        'spearman_r':     np.mean(srs),          'spearman_r_std': np.std(srs, ddof=1),
        'rmse':           np.mean(rmses),        'rmse_std':       np.std(rmses, ddof=1),
        'mae':            np.mean(maes),         'mae_std':        np.std(maes, ddof=1),
    }
    save_results('CL-GNN-RNA', metrics)


if __name__ == '__main__':
    main()
