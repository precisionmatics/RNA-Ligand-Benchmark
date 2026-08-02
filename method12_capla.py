"""
Method 12: CAPLA — Cross-Attention Pocket-Ligand Affinity (adapted for RNA-ligand)
Adapted from CAPLA, Bioinformatics 2023.
RNA: global nucleotide sequence (ACGU integer encoding, max 200 nt)
Ligand: SMILES character encoding
Model: Cross-attention (4-head MHA) between dilated 1D CNN encodings of RNA and SMILES
       Adapted for small data: simplified architecture with global sequence
"""
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results
from method11_deepdtaf import (encode_rna_seq, encode_smiles, get_ligand_smiles_from_sdf,
                                extract_rna_seq_from_pdb, RNA_VOCAB, SMI_VOCAB,
                                RNA_EMB_SIZE, SMI_EMB_SIZE, SEQ_LEN, SMILES_LEN)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class CrossAttention(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.1)

    def forward(self, query, key_value):
        out, _ = self.attn(query, key_value, key_value)
        return out


class CAPLA_RNA(nn.Module):
    def __init__(self, d_model=64, n_filters=32):
        super().__init__()
        # RNA pocket sequence encoder
        self.rna_embed = nn.Embedding(RNA_EMB_SIZE, d_model, padding_idx=0)
        self.rna_conv  = nn.Sequential(
            nn.Conv1d(d_model, n_filters, 3, padding=1, dilation=1), nn.ReLU(),
            nn.Conv1d(n_filters, d_model, 3, padding=2, dilation=2), nn.ReLU(),
        )
        # SMILES encoder
        self.smi_embed = nn.Embedding(SMI_EMB_SIZE, d_model, padding_idx=0)
        self.smi_conv  = nn.Sequential(
            nn.Conv1d(d_model, n_filters, 3, padding=1, dilation=1), nn.ReLU(),
            nn.Conv1d(n_filters, d_model, 3, padding=2, dilation=2), nn.ReLU(),
        )
        # Cross-attention: SMILES attends to RNA
        self.cross_attn = CrossAttention(d_model, n_heads=4)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(d_model * 2, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, rna, smi):
        rna_e = self.rna_embed(rna).permute(0, 2, 1)
        rna_h = self.rna_conv(rna_e).permute(0, 2, 1)
        rna_g = self.pool(rna_h.permute(0, 2, 1)).squeeze(-1)
        smi_e = self.smi_embed(smi).permute(0, 2, 1)
        smi_h = self.smi_conv(smi_e).permute(0, 2, 1)
        fused  = self.cross_attn(smi_h, rna_h)
        fused_g = self.pool(fused.permute(0, 2, 1)).squeeze(-1)
        x = torch.cat([rna_g, fused_g], dim=1)
        return self.fc(x).squeeze(-1)


def train_fold_capla(X_rna_tr, X_smi_tr, y_tr, X_rna_te, X_smi_te, y_te, n_epochs=60, seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    ds = TensorDataset(
        torch.LongTensor(X_rna_tr), torch.LongTensor(X_smi_tr), torch.FloatTensor(y_tr)
    )
    dl = DataLoader(ds, batch_size=16, shuffle=True)
    model   = CAPLA_RNA().to(DEVICE)
    opt     = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    for ep in range(n_epochs):
        model.train()
        for xr, xs, yb in dl:
            xr, xs, yb = xr.to(DEVICE), xs.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(xr, xs), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.LongTensor(X_rna_te).to(DEVICE),
                     torch.LongTensor(X_smi_te).to(DEVICE)).cpu().numpy()
    return pred


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes | Device: {DEVICE}")

    seq_df  = pd.read_csv('/home/stalin/Desktop/PDFL-RNA/RNA_PDFL/data/affinity/rna_sequences.csv')
    seq_map = dict(zip(seq_df['pdb'], seq_df['rna_sequence']))

    rna_seqs, smi_list, ys = [], [], []
    for _, row in df.iterrows():
        pdb = row['pdb']
        seq = seq_map.get(pdb, '')
        if pd.isna(seq) or seq == '':
            seq = extract_rna_seq_from_pdb(row['rna_pdb'])
        smiles = get_ligand_smiles_from_sdf(row['lig_sdf'])
        rna_seqs.append(encode_rna_seq(seq))
        smi_list.append(encode_smiles(smiles))
        ys.append(row['pKd'])

    X_rna = np.array(rna_seqs)
    X_smi = np.array(smi_list)
    y     = np.array(ys)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []
    for fold, (tr, te) in enumerate(kf.split(X_rna)):
        print(f"  Fold {fold+1}/5...")
        pred = train_fold_capla(X_rna[tr], X_smi[tr], y[tr], X_rna[te], X_smi[te], y[te], seed=42+fold)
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
    save_results('CAPLA-RNA', metrics)


if __name__ == '__main__':
    main()
