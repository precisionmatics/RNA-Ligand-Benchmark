"""
Method 12: CAPLA — Cross-Attention Pocket-Ligand Affinity (RNA-ligand)
Adapted from He et al., Bioinformatics 2023.

CAPLA adds bidirectional cross-attention between pocket RNA and SMILES representations
on top of the DeepDTAF 3-branch dilated CNN backbone.

Architecture (faithful to original CAPLA):
  seq_embed: Linear(40 → 128)          [shared for global and pocket branches]
  smi_embed: Embedding(64, 128)

  Branch 1 (global RNA): seq_embed → 4 × DilatedConvBlockA(dil=1,2,4,8,16) → AdaptiveMaxPool → 128D
  Branch 2 (pocket RNA): seq_embed → bidirectional cross-attention with SMILES → 3 × Conv1d → AdaptiveMaxPool → 64D
  Branch 3 (SMILES):     smi_embed → bidirectional cross-attention with pocket → 3 × DilatedConvBlockB → AdaptiveMaxPool → 128D

  Cross-attention (EncoderLayer, hidden=128, ffn=128, 2 heads):
    smi_out = EncoderLayer(smi_embed, pkt_embed)   # SMILES attends to pocket
    pkt_out = EncoderLayer(pkt_embed, smi_embed)   # pocket attends to SMILES

  Concat [128 + 64 + 128] = 320D → FC(320→256→128→1)

40D per-nucleotide features and SMILES encoding are shared with method11_deepdtaf.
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
import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results

# Import shared feature-extraction and constants from method11
from method11_deepdtaf import (
    PT_FEATURE_SIZE, SEQ_LEN, POCKET_LEN, SMILES_LEN,
    CHAR_SMI_SET_LEN,
    build_feature_matrix, get_ligand_smiles, label_smiles,
    DilatedParllelResidualBlockA,   # BlockA used for global seq and td branches
    DilatedParllelResidualBlockB,   # BlockB used for SMILES branch
    _Squeeze,
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ── Self/Cross-attention module (identical to original CAPLA self_attention.py) ──

class _FeedForwardNetwork(nn.Module):
    def __init__(self, hidden_size, ffn_size):
        super().__init__()
        self.layer1 = nn.Linear(hidden_size, ffn_size)
        self.relu   = nn.ReLU(inplace=True)
        self.layer2 = nn.Linear(ffn_size, hidden_size)

    def forward(self, x):
        return self.layer2(self.relu(self.layer1(x)))


class _MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, attention_dropout_rate, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.att_size  = att_size = hidden_size // num_heads
        self.scale     = att_size ** -0.5
        self.linear_q  = nn.Linear(hidden_size, num_heads * att_size)
        self.linear_k  = nn.Linear(hidden_size, num_heads * att_size)
        self.linear_v  = nn.Linear(hidden_size, num_heads * att_size)
        self.att_drop  = nn.Dropout(attention_dropout_rate)
        self.out       = nn.Linear(num_heads * att_size, hidden_size)

    def forward(self, q, k, v):
        orig_size  = q.size()
        B          = q.size(0)
        d_k = d_v  = self.att_size

        q = self.linear_q(q).view(B, -1, self.num_heads, d_k).transpose(1, 2)  # (B,h,Lq,dk)
        k = self.linear_k(k).view(B, -1, self.num_heads, d_k).permute(0, 2, 3, 1)  # (B,h,dk,Lk)
        v = self.linear_v(v).view(B, -1, self.num_heads, d_v).transpose(1, 2)  # (B,h,Lk,dv)

        x = torch.matmul(q * self.scale, k)              # (B,h,Lq,Lk)
        x = torch.softmax(x, dim=3)
        x = self.att_drop(x)
        x = x.matmul(v)                                   # (B,h,Lq,dv)
        x = x.transpose(1, 2).contiguous().view(B, -1, self.num_heads * d_v)
        x = self.out(x)
        assert x.size() == orig_size
        return x


class EncoderLayer(nn.Module):
    """
    Cross-attention EncoderLayer from original CAPLA self_attention.py.
    forward(x, kv): x is query; kv supplies keys and values.
    Residual + FFN as in the original.
    """
    def __init__(self, hidden_size, ffn_size, dropout_rate, attn_dropout_rate, num_heads):
        super().__init__()
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.attn      = _MultiHeadAttention(hidden_size, attn_dropout_rate, num_heads)
        self.attn_drop = nn.Dropout(dropout_rate)
        self.ffn_norm  = nn.LayerNorm(hidden_size)
        self.ffn       = _FeedForwardNetwork(hidden_size, ffn_size)
        self.ffn_drop  = nn.Dropout(dropout_rate)

    def forward(self, x, kv):
        xn  = self.attn_norm(x)
        kvn = self.attn_norm(kv)
        y   = self.attn(xn, kvn, kvn)
        y   = self.attn_drop(y)
        x   = x + y
        y   = self.ffn_drop(self.ffn(self.ffn_norm(x)))
        return x + y


# ── CAPLA model ───────────────────────────────────────────────────────────────

class CAPLA_RNA(nn.Module):
    """
    CAPLA adapted for RNA-ligand with 40D structural features.

    Inputs:
      seq : FloatTensor (N, SEQ_LEN, 40)    — global RNA 40D features
      pkt : FloatTensor (N, POCKET_LEN, 40) — pocket RNA 40D features
      smi : LongTensor  (N, SMILES_LEN)     — SMILES integer encoding

    Output:
      FloatTensor (N,)
    """
    def __init__(self):
        super().__init__()

        smi_embed_size = 128
        seq_embed_size = 128
        seq_oc = 128
        pkt_oc = 64
        smi_oc = 128

        # ── shared projection: 40D → 128D (for both global and pocket RNA)
        self.seq_embed = nn.Linear(PT_FEATURE_SIZE, seq_embed_size)

        # ── Branch 1: global RNA — 4 × BlockA (dil 1,2,4,8,16) → MaxPool → 128D
        layers_seq = []
        ic = seq_embed_size
        for oc in [32, 64, 64, seq_oc]:
            layers_seq.append(DilatedParllelResidualBlockA(ic, oc))
            ic = oc
        layers_seq.append(nn.AdaptiveMaxPool1d(1))
        layers_seq.append(_Squeeze())
        self.conv_seq = nn.Sequential(*layers_seq)

        # ── Branch 3: SMILES — Embedding + 3 × BlockB → MaxPool → 128D
        self.smi_embed = nn.Embedding(CHAR_SMI_SET_LEN + 1, smi_embed_size, padding_idx=0)
        layers_smi = []
        ic = smi_embed_size
        for oc in [32, 64, smi_oc]:
            layers_smi.append(DilatedParllelResidualBlockB(ic, oc))
            ic = oc
        layers_smi.append(nn.AdaptiveMaxPool1d(1))
        layers_smi.append(_Squeeze())
        self.conv_smi = nn.Sequential(*layers_smi)

        # ── Bidirectional cross-attention (pocket ↔ SMILES)
        # Both embeddings are 128D; EncoderLayer(128, 128, dropout=0.1, attn_drop=0.1, heads=2)
        self.smi_attention_poc  = EncoderLayer(128, 128, 0.1, 0.1, 2)  # SMILES queries pocket
        self.poc_attention_smi  = EncoderLayer(128, 128, 0.1, 0.1, 2)  # pocket queries SMILES

        # ── Branch 2: pocket RNA — 3 × plain Conv1d (after cross-attention) → MaxPool → 64D
        layers_pkt = []
        ic = seq_embed_size
        for oc in [32, 64, pkt_oc]:
            layers_pkt.append(nn.Conv1d(ic, oc, 3, padding=1))
            layers_pkt.append(nn.BatchNorm1d(oc))
            layers_pkt.append(nn.PReLU())
            ic = oc
        layers_pkt.append(nn.AdaptiveMaxPool1d(1))
        layers_pkt.append(_Squeeze())
        self.conv_pkt = nn.Sequential(*layers_pkt)

        self.cat_dropout = nn.Dropout(0.2)
        # Final FC: (128 + 64 + 128) = 320 → 256 → 128 → 1  (matches original CAPLA)
        self.classifier  = nn.Sequential(
            nn.Linear(seq_oc + pkt_oc + smi_oc, 256),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, seq, pkt, smi):
        # ── global RNA branch
        seq_e = self.seq_embed(seq).transpose(1, 2)   # (N, 128, L_seq)
        seq_v = self.conv_seq(seq_e)                    # (N, 128)

        # ── pocket and SMILES embeddings (before convolution — for cross-attention)
        pkt_e = self.seq_embed(pkt)                     # (N, L_pkt, 128)  [seq-like embedding]
        smi_e = self.smi_embed(smi)                     # (N, L_smi, 128)

        # ── bidirectional cross-attention
        # SMILES attends to pocket; pocket attends to SMILES (original CAPLA forward)
        smi_context = smi_e   # save for pocket to attend to
        smi_e = self.smi_attention_poc(smi_e, pkt_e)   # (N, L_smi, 128)
        pkt_e = self.poc_attention_smi(pkt_e, smi_context)  # (N, L_pkt, 128)

        # ── pocket branch convolution (post cross-attention)
        pkt_e2 = pkt_e.transpose(1, 2)                 # (N, 128, L_pkt)
        pkt_v  = self.conv_pkt(pkt_e2)                 # (N, 64)

        # ── SMILES branch convolution (post cross-attention)
        smi_e2 = smi_e.transpose(1, 2)                 # (N, 128, L_smi)
        smi_v  = self.conv_smi(smi_e2)                 # (N, 128)

        cat = torch.cat([seq_v, pkt_v, smi_v], dim=1)  # (N, 320)
        cat = self.cat_dropout(cat)
        out = self.classifier(cat)
        return out.squeeze(-1)


# ── training utility ──────────────────────────────────────────────────────────

def train_fold(X_seq_tr, X_pkt_tr, X_smi_tr, y_tr,
               X_seq_te, X_pkt_te, X_smi_te, y_te,
               n_epochs=80, seed=42, batch_size=16, lr=5e-4):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    ds = TensorDataset(
        torch.FloatTensor(X_seq_tr),
        torch.FloatTensor(X_pkt_tr),
        torch.LongTensor(X_smi_tr),
        torch.FloatTensor(y_tr),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    num_workers=0, pin_memory=(DEVICE.type == 'cuda'))

    model   = CAPLA_RNA().to(DEVICE)
    opt     = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched   = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                            epochs=n_epochs,
                                            steps_per_epoch=len(dl))
    loss_fn = nn.MSELoss()

    for ep in range(n_epochs):
        model.train()
        for seq_b, pkt_b, smi_b, y_b in dl:
            seq_b = seq_b.to(DEVICE)
            pkt_b = pkt_b.to(DEVICE)
            smi_b = smi_b.to(DEVICE)
            y_b   = y_b.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(seq_b, pkt_b, smi_b), y_b)
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        pred = model(
            torch.FloatTensor(X_seq_te).to(DEVICE),
            torch.FloatTensor(X_pkt_te).to(DEVICE),
            torch.LongTensor(X_smi_te).to(DEVICE),
        ).cpu().numpy()
    return pred


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes | Device: {DEVICE}")

    # ── Feature extraction (reuse method11 functions)
    print("Extracting 40D RNA structural features + SMILES …")
    X_seq_list, X_pkt_list, X_smi_list, ys = [], [], [], []

    for idx, row in df.iterrows():
        if idx % 20 == 0:
            print(f"  {idx}/{len(df)} …")
        try:
            global_arr, pocket_arr = build_feature_matrix(
                row['rna_pdb'], row['lig_mol2'], row['lig_sdf'],
                max_len=SEQ_LEN, pocket_cutoff=10.0, max_pocket_len=POCKET_LEN,
            )
        except Exception as e:
            print(f"  WARNING: {row['pdb']} feature extraction failed: {e} — using zeros")
            global_arr  = np.zeros((SEQ_LEN,    PT_FEATURE_SIZE), dtype=np.float32)
            pocket_arr  = np.zeros((POCKET_LEN, PT_FEATURE_SIZE), dtype=np.float32)

        smiles  = get_ligand_smiles(row['lig_mol2'], row['lig_sdf'])
        smi_enc = label_smiles(smiles, SMILES_LEN)

        X_seq_list.append(global_arr)
        X_pkt_list.append(pocket_arr)
        X_smi_list.append(smi_enc)
        ys.append(row['pKd'])

    X_seq = np.stack(X_seq_list)   # (N, SEQ_LEN, 40)
    X_pkt = np.stack(X_pkt_list)   # (N, POCKET_LEN, 40)
    X_smi = np.stack(X_smi_list)   # (N, SMILES_LEN)
    y     = np.array(ys, dtype=np.float32)
    print(f"X_seq: {X_seq.shape}, X_pkt: {X_pkt.shape}, X_smi: {X_smi.shape}")

    # ── 5-fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []

    for fold, (tr, te) in enumerate(kf.split(X_seq)):
        print(f"  Fold {fold + 1}/5 …")
        pred = train_fold(
            X_seq[tr], X_pkt[tr], X_smi[tr], y[tr],
            X_seq[te], X_pkt[te], X_smi[te], y[te],
            seed=42 + fold,
        )
        pr, _   = pearsonr(y[te], pred)
        sr, _   = spearmanr(y[te], pred)
        rmse    = np.sqrt(mean_squared_error(y[te], pred))
        mae     = np.mean(np.abs(y[te] - pred))
        prs.append(pr); srs.append(sr); rmses.append(rmse); maes.append(mae)
        print(f"    r={pr:.4f}  RMSE={rmse:.4f}  rho={sr:.4f}")

    metrics = {
        'pearson_r':      np.mean(prs),
        'pearson_r_std':  np.std(prs, ddof=1),
        'spearman_r':     np.mean(srs),
        'spearman_r_std': np.std(srs, ddof=1),
        'rmse':           np.mean(rmses),
        'rmse_std':       np.std(rmses, ddof=1),
        'mae':            np.mean(maes),
        'mae_std':        np.std(maes, ddof=1),
    }
    save_results('CAPLA-RNA', metrics, feature_dim=PT_FEATURE_SIZE, y=y)


if __name__ == '__main__':
    main()
