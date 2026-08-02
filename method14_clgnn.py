"""
Method 14: CL-GNN — Contrastive Learning + GNN (adapted for RNA-ligand)
Adapted from Sun et al., JCIM 2025.
Features: AttentiveFP-style GNN on RNA pocket residue graph + ligand atom graph
          Self-supervised pretraining via contrastive augmentation (masking/deletion)
          Fine-tuned on RNA-ligand affinity labels
          For small data: skip SSL pretraining (no unlabeled data), use supervised only
Model: AttentiveFP-style GNN + MLP
"""
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results
from method13_graphscore import parse_rna_graph, parse_lig_graph, NT_DIM, ATOM_DIM

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class AttentiveGNNLayer(nn.Module):
    """AttentiveFP-style layer with gated attention."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.msg_fn  = nn.Linear(in_dim * 2, out_dim)
        self.attn_fn = nn.Linear(in_dim * 2, 1)
        self.gru     = nn.GRUCell(out_dim, out_dim)

    def forward(self, x, edge_index):
        if edge_index.shape[1] == 0:
            return x[:, :self.gru.hidden_size] if x.shape[1] > self.gru.hidden_size else x
        src, dst = edge_index[0], edge_index[1]
        pair = torch.cat([x[src], x[dst]], dim=-1)
        msgs = torch.relu(self.msg_fn(pair))
        attn = torch.sigmoid(self.attn_fn(pair))
        weighted_msgs = msgs * attn
        agg = torch.zeros(x.shape[0], msgs.shape[-1], device=x.device)
        agg.index_add_(0, dst, weighted_msgs)
        # project x if needed
        h0 = x[:, :agg.shape[-1]] if x.shape[-1] > agg.shape[-1] else \
             nn.functional.pad(x, (0, agg.shape[-1] - x.shape[-1]))
        return self.gru(agg, h0)


class CLGNN_RNA(nn.Module):
    def __init__(self, rna_in=NT_DIM+3, lig_in=ATOM_DIM, hidden=64, n_layers=3):
        super().__init__()
        self.rna_proj = nn.Linear(rna_in, hidden)
        self.lig_proj = nn.Linear(lig_in, hidden)
        self.rna_gnn  = nn.ModuleList([AttentiveGNNLayer(hidden, hidden) for _ in range(n_layers)])
        self.lig_gnn  = nn.ModuleList([AttentiveGNNLayer(hidden, hidden) for _ in range(n_layers)])
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, rna_feat, rna_edge, lig_feat, lig_edge):
        rna_h = torch.relu(self.rna_proj(rna_feat))
        for layer in self.rna_gnn:
            rna_h = layer(rna_h, rna_edge)
        rna_g = rna_h.mean(0, keepdim=True)

        lig_h = torch.relu(self.lig_proj(lig_feat))
        for layer in self.lig_gnn:
            lig_h = layer(lig_h, lig_edge)
        lig_g = lig_h.mean(0, keepdim=True)

        return self.fc(torch.cat([rna_g, lig_g], dim=-1)).squeeze()


def train_fold(data_tr, y_tr, data_te, y_te, n_epochs=100, seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model   = CLGNN_RNA().to(DEVICE)
    opt     = optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    scheduler = optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)

    for ep in range(n_epochs):
        model.train()
        perm = np.random.permutation(len(data_tr))
        for i in perm:
            rf, re, lf, le = [d.to(DEVICE) for d in data_tr[i]]
            y_t = torch.tensor(y_tr[i], dtype=torch.float).to(DEVICE)
            opt.zero_grad()
            loss_fn(model(rf, re, lf, le), y_t).backward()
            opt.step()
        scheduler.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(data_te)):
            rf, re, lf, le = [d.to(DEVICE) for d in data_te[i]]
            preds.append(model(rf, re, lf, le).item())
    return np.array(preds)


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes | Device: {DEVICE}")

    print("Parsing graphs...")
    all_data = []
    for _, row in df.iterrows():
        rna_feat, rna_edge, _ = parse_rna_graph(row['rna_pdb'])
        lig_feat, lig_edge, _ = parse_lig_graph(row['lig_mol2'], row['lig_sdf'])
        all_data.append((rna_feat, rna_edge, lig_feat, lig_edge))

    y = df['pKd'].values
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []

    for fold, (tr, te) in enumerate(kf.split(range(len(all_data)))):
        print(f"  Fold {fold+1}/5...")
        pred = train_fold([all_data[i] for i in tr], y[tr], [all_data[i] for i in te], y[te], seed=42+fold)
        pr, _ = pearsonr(y[te], pred)
        sr, _ = spearmanr(y[te], pred)
        rmse  = np.sqrt(mean_squared_error(y[te], pred))
        mae   = np.mean(np.abs(y[te] - pred))
        prs.append(pr); srs.append(sr); rmses.append(rmse); maes.append(mae)

    metrics = {
        'pearson_r': np.mean(prs), 'pearson_r_std': np.std(prs),
        'spearman_r': np.mean(srs), 'spearman_r_std': np.std(srs),
        'rmse': np.mean(rmses), 'rmse_std': np.std(rmses),
        'mae': np.mean(maes), 'mae_std': np.std(maes),
    }
    save_results('CL-GNN-RNA', metrics)


if __name__ == '__main__':
    main()
