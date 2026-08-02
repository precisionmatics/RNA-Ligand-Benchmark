"""
Method 11: DeepDTAF — Sequence-based dilated CNN (adapted for RNA-ligand)
Adapted from Wang et al., Briefings in Bioinformatics 2021.
Protein (RNA) features: global RNA sequence + local pocket residue sequence (within 10 Å)
Ligand features: SMILES integer encoding
Model: 3 parallel dilated 1D CNN blocks (global RNA, pocket RNA, SMILES) → concat → FC
       Adapted for small dataset: reduced architecture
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
from rdkit import Chem
from Bio.PDB import PDBParser
import sys, os
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEQ_LEN    = 200   # max global RNA sequence length
POCKET_LEN = 50    # max pocket RNA sequence length
SMILES_LEN = 100   # max SMILES length
RNA_CHARS = list('ACGU') + ['<PAD>']
SMI_CHARS = list("CONSFClBrIPHacdefgilmnoprstuvy=#@+-.[]()123456789%\\") + ['<PAD>']

RNA_VOCAB  = {c: i+1 for i, c in enumerate(RNA_CHARS[:-1])}
RNA_VOCAB['<PAD>'] = 0
SMI_VOCAB  = {c: i+1 for i, c in enumerate(SMI_CHARS[:-1])}
SMI_VOCAB['<PAD>'] = 0
# Safe embedding sizes (use max index + 2 to handle duplicates in char list)
RNA_EMB_SIZE = max(RNA_VOCAB.values()) + 2
SMI_EMB_SIZE = max(SMI_VOCAB.values()) + 2


def encode_rna_seq(seq, max_len=SEQ_LEN):
    seq = str(seq).upper().replace('T', 'U')
    encoded = [RNA_VOCAB.get(c, 0) for c in seq[:max_len]]
    encoded += [0] * (max_len - len(encoded))
    return np.array(encoded, dtype=np.int64)


def encode_pocket_seq(seq, max_len=POCKET_LEN):
    seq = str(seq).upper().replace('T', 'U')
    encoded = [RNA_VOCAB.get(c, 0) for c in seq[:max_len]]
    encoded += [0] * (max_len - len(encoded))
    return np.array(encoded, dtype=np.int64)


def encode_smiles(smiles, max_len=SMILES_LEN):
    if pd.isna(smiles) or smiles == '':
        return np.zeros(max_len, dtype=np.int64)
    encoded = [SMI_VOCAB.get(c, 0) for c in str(smiles)[:max_len]]
    encoded += [0] * (max_len - len(encoded))
    return np.array(encoded, dtype=np.int64)


def get_ligand_smiles_from_sdf(sdf_path):
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
        for mol in suppl:
            if mol is not None:
                return Chem.MolToSmiles(mol)
    except Exception:
        pass
    return ''


def extract_rna_seq_from_pdb(pdb_path):
    """Extract RNA sequence from PDB SEQRES."""
    rna_map = {'A':'A','U':'U','G':'G','C':'C','T':'U',
               'ADE':'A','URA':'U','GUA':'G','CYT':'C',
               'DA':'A','DT':'U','DG':'G','DC':'C'}
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('rna', pdb_path)
    seq = ''
    seen = set()
    for chain in struct.get_chains():
        for res in chain.get_residues():
            r = res.resname.strip()
            if r in rna_map and res.id not in seen:
                seq += rna_map[r]
                seen.add(res.id)
    return seq


def get_pocket_rna_seq(rna_pdb, lig_mol2, lig_sdf, cutoff=10.0):
    """Return RNA residue sequence within cutoff Å of any ligand heavy atom."""
    mol = None
    if Path(lig_mol2).exists():
        mol = Chem.MolFromMol2File(str(lig_mol2), removeHs=True, sanitize=False)
    if mol is None and lig_sdf and Path(lig_sdf).exists():
        suppl = Chem.SDMolSupplier(str(lig_sdf), removeHs=True, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return ''
    try:
        conf = mol.GetConformer()
    except Exception:
        return ''
    lig_coords = np.array([[conf.GetAtomPosition(i).x,
                             conf.GetAtomPosition(i).y,
                             conf.GetAtomPosition(i).z]
                            for i in range(mol.GetNumAtoms())])
    rna_nt_map = {'A':'A','U':'U','G':'G','C':'C','T':'U',
                   'ADE':'A','URA':'U','GUA':'G','CYT':'C',
                   'DA':'A','DT':'U','DG':'G','DC':'C'}
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('rna', rna_pdb)
    pocket_nts = []
    for chain in struct.get_chains():
        for res in chain.get_residues():
            rname = res.resname.strip()
            if rname not in rna_nt_map:
                continue
            for atom in res:
                coord = atom.get_coord()
                dists = np.sqrt(((lig_coords - coord) ** 2).sum(axis=1))
                if dists.min() <= cutoff:
                    pocket_nts.append(rna_nt_map[rname])
                    break
    return ''.join(pocket_nts)


class DilatedCNNBlock(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_filters, max_len):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embed_dim, n_filters, 3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(n_filters, n_filters, 3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(n_filters, n_filters, 3, padding=4, dilation=4)
        self.pool  = nn.AdaptiveMaxPool1d(1)
        self.relu  = nn.ReLU()

    def forward(self, x):
        x = self.embed(x).permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        return self.pool(x).squeeze(-1)


class DeepDTAF_RNA(nn.Module):
    def __init__(self, n_filters=32, embed_dim=32):
        super().__init__()
        # Branch 1: global RNA sequence
        self.rna_global = DilatedCNNBlock(RNA_EMB_SIZE, embed_dim, n_filters, SEQ_LEN)
        # Branch 2: local pocket RNA sequence (within 10Å of ligand)
        self.rna_pocket = DilatedCNNBlock(RNA_EMB_SIZE, embed_dim, n_filters, POCKET_LEN)
        # Branch 3: ligand SMILES
        self.smi_block  = DilatedCNNBlock(SMI_EMB_SIZE, embed_dim, n_filters, SMILES_LEN)
        self.fc = nn.Sequential(
            nn.Linear(n_filters * 3, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, rna_global, rna_pocket, smi):
        rna_g = self.rna_global(rna_global)
        rna_p = self.rna_pocket(rna_pocket)
        smi_f = self.smi_block(smi)
        x = torch.cat([rna_g, rna_p, smi_f], dim=1)
        return self.fc(x).squeeze(-1)


def train_fold_seq(X_rna_tr, X_pkt_tr, X_smi_tr, y_tr,
                   X_rna_te, X_pkt_te, X_smi_te, y_te, n_epochs=60, seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    ds  = TensorDataset(
        torch.LongTensor(X_rna_tr), torch.LongTensor(X_pkt_tr),
        torch.LongTensor(X_smi_tr), torch.FloatTensor(y_tr)
    )
    dl  = DataLoader(ds, batch_size=16, shuffle=True)
    model   = DeepDTAF_RNA().to(DEVICE)
    opt     = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    for ep in range(n_epochs):
        model.train()
        for xr, xp, xs, yb in dl:
            xr, xp, xs, yb = xr.to(DEVICE), xp.to(DEVICE), xs.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(xr, xp, xs), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.LongTensor(X_rna_te).to(DEVICE),
                     torch.LongTensor(X_pkt_te).to(DEVICE),
                     torch.LongTensor(X_smi_te).to(DEVICE)).cpu().numpy()
    return pred


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes | Device: {DEVICE}")

    seq_df = pd.read_csv('/home/stalin/Desktop/PDFL-RNA/RNA_PDFL/data/affinity/rna_sequences.csv')
    seq_map = dict(zip(seq_df['pdb'], seq_df['rna_sequence']))

    rna_seqs, pkt_seqs, smi_list, ys = [], [], [], []
    for i, row in df.iterrows():
        pdb = row['pdb']
        seq = seq_map.get(pdb, '')
        if pd.isna(seq) or seq == '':
            seq = extract_rna_seq_from_pdb(row['rna_pdb'])
        pocket_seq = get_pocket_rna_seq(row['rna_pdb'], row['lig_mol2'], row['lig_sdf'])
        smiles = get_ligand_smiles_from_sdf(row['lig_sdf'])
        rna_seqs.append(encode_rna_seq(seq))
        pkt_seqs.append(encode_pocket_seq(pocket_seq))
        smi_list.append(encode_smiles(smiles))
        ys.append(row['pKd'])
        if i % 30 == 0:
            print(f"  Processed {i}/{len(df)} complexes...")

    X_rna = np.array(rna_seqs)
    X_pkt = np.array(pkt_seqs)
    X_smi = np.array(smi_list)
    y     = np.array(ys)
    print(f"X_rna: {X_rna.shape}, X_pkt: {X_pkt.shape}, X_smi: {X_smi.shape}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []
    for fold, (tr, te) in enumerate(kf.split(X_rna)):
        print(f"  Fold {fold+1}/5...")
        pred = train_fold_seq(X_rna[tr], X_pkt[tr], X_smi[tr], y[tr],
                               X_rna[te], X_pkt[te], X_smi[te], y[te], seed=42+fold)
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
    save_results('DeepDTAF-RNA', metrics)


if __name__ == '__main__':
    main()
