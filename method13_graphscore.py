"""
Method 13: GraphscoreDTA (adapted for RNA-ligand)
Adapted from Wang et al., Bioinformatics 2023.
RNA graph:    nucleotide residues as nodes; C4' distances within 8Å as edges
              Node features: nucleotide one-hot (5D) + normalised C4' coords (3D)
Ligand graph: atoms as nodes; covalent bonds as edges; 10D atom type one-hot
Model: 2-layer GNN on each graph → mean readout → concat → FC → affinity
       Adapted for small data: no interaction graph (interaction layer overfits on n=143)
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
from rdkit import Chem
from Bio.PDB import PDBParser
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

NT_MAP  = {'A': 0, 'U': 1, 'G': 2, 'C': 3, 'T': 1}
NT_DIM  = 5
ATOM_MAP = {'C': 0, 'N': 1, 'O': 2, 'S': 3, 'F': 4,
             'Cl': 5, 'Br': 6, 'I': 7, 'P': 8}
ATOM_DIM = 10
RNA_NT_MAP = {'A':'A','U':'U','G':'G','C':'C','T':'U',
               'ADE':'A','URA':'U','GUA':'G','CYT':'C',
               'DA':'A','DT':'U','DG':'G','DC':'C'}


def parse_rna_graph(pdb_path, cutoff=8.0):
    """RNA nucleotide residue graph. Returns (feat, edge_index, coords)."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('rna', pdb_path)
    residues = []
    for chain in struct.get_chains():
        for res in chain.get_residues():
            rname = res.resname.strip()
            try:
                c4 = res["C4'"]
                coord = c4.get_coord()
            except KeyError:
                atoms = list(res.get_atoms())
                if not atoms:
                    continue
                coord = np.mean([a.get_coord() for a in atoms], axis=0)
            nt_idx = NT_MAP.get(RNA_NT_MAP.get(rname, ''), 4)
            feat = np.zeros(NT_DIM + 3)
            feat[nt_idx] = 1.0
            feat[NT_DIM:] = coord / 50.0
            residues.append((coord, feat))

    if len(residues) == 0:
        return torch.zeros(1, NT_DIM + 3), torch.zeros(2, 0, dtype=torch.long), torch.zeros(1, 3)

    coords = np.array([r[0] for r in residues])
    feats  = np.array([r[1] for r in residues])
    diff   = coords[:, None] - coords[None, :]
    dists  = np.sqrt((diff ** 2).sum(-1))
    src, dst = np.where((dists < cutoff) & (dists > 0))
    edge_index = np.array([src, dst]) if len(src) > 0 else np.zeros((2, 0), dtype=int)

    return (torch.FloatTensor(feats),
            torch.LongTensor(edge_index),
            torch.FloatTensor(coords))


def parse_lig_graph(mol2_path, sdf_path):
    """Ligand atom graph with covalent bond edges. Returns (feat, edge_index, coords)."""
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=True, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return torch.zeros(1, ATOM_DIM), torch.zeros(2, 0, dtype=torch.long), torch.zeros(1, 3)
    try:
        conf = mol.GetConformer()
    except Exception:
        return torch.zeros(1, ATOM_DIM), torch.zeros(2, 0, dtype=torch.long), torch.zeros(1, 3)

    feats, coords = [], []
    for atom in mol.GetAtoms():
        idx = ATOM_MAP.get(atom.GetSymbol(), 9)
        feat = np.zeros(ATOM_DIM)
        feat[idx] = 1.0
        pos = conf.GetAtomPosition(atom.GetIdx())
        feats.append(feat)
        coords.append([pos.x, pos.y, pos.z])

    feats  = np.array(feats)
    coords = np.array(coords)
    src, dst = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        src.extend([i, j]); dst.extend([j, i])
    edge_index = np.array([src, dst]) if src else np.zeros((2, 0), dtype=int)

    return (torch.FloatTensor(feats),
            torch.LongTensor(edge_index),
            torch.FloatTensor(coords))


class GNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim * 2, out_dim), nn.ReLU())

    def forward(self, x, edge_index):
        out_dim = self.mlp[0].out_features
        if edge_index.shape[1] == 0:
            # isolated nodes: pass input through zero-padded self-concat
            pad = torch.zeros(x.shape[0], x.shape[1], device=x.device)
            return self.mlp(torch.cat([x, pad], dim=-1))
        src = edge_index[0].clamp(0, x.shape[0] - 1)
        dst = edge_index[1].clamp(0, x.shape[0] - 1)
        agg = torch.zeros(x.shape[0], x.shape[1] * 2, device=x.device)
        agg.index_add_(0, dst, torch.cat([x[src], x[dst]], dim=-1))
        return self.mlp(agg)


class GraphscoreDTA_RNA(nn.Module):
    def __init__(self, rna_in=NT_DIM+3, lig_in=ATOM_DIM, hidden=64):
        super().__init__()
        self.rna_gnn1 = GNNLayer(rna_in, hidden)
        self.rna_gnn2 = GNNLayer(hidden, hidden)
        self.lig_gnn1 = GNNLayer(lig_in, hidden)
        self.lig_gnn2 = GNNLayer(hidden, hidden)
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, rna_feat, rna_edge, lig_feat, lig_edge):
        rna_h = torch.relu(self.rna_gnn1(rna_feat, rna_edge))
        rna_h = torch.relu(self.rna_gnn2(rna_h, rna_edge))
        rna_g = rna_h.mean(0, keepdim=True)
        lig_h = torch.relu(self.lig_gnn1(lig_feat, lig_edge))
        lig_h = torch.relu(self.lig_gnn2(lig_h, lig_edge))
        lig_g = lig_h.mean(0, keepdim=True)
        return self.fc(torch.cat([rna_g, lig_g], dim=-1)).squeeze()


def train_fold_gnn(data_tr, y_tr, data_te, y_te, n_epochs=80, seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model   = GraphscoreDTA_RNA().to(DEVICE)
    opt     = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for ep in range(n_epochs):
        model.train()
        for i in np.random.permutation(len(data_tr)):
            rf, re, lf, le = [d.to(DEVICE) for d in data_tr[i]]
            y_t = torch.tensor(y_tr[i], dtype=torch.float).to(DEVICE)
            opt.zero_grad()
            loss_fn(model(rf, re, lf, le), y_t).backward()
            opt.step()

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

    print("Parsing RNA and ligand graphs...")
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
        pred = train_fold_gnn([all_data[i] for i in tr], y[tr],
                               [all_data[i] for i in te], y[te], seed=42+fold)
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
    save_results('GraphscoreDTA-RNA', metrics)


if __name__ == '__main__':
    main()
