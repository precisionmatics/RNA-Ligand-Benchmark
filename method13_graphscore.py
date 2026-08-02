"""
Method 13: GraphscoreDTA (adapted for RNA-ligand)
Adapted from Wang et al., Bioinformatics 2023.

Fix (1): RNA nucleotide node features expanded to 20D:
         one-hot nucleotide (5D) + C4' coords norm (3D) + P coords norm (3D) +
         N1/N9 coords norm (3D) + distance to ligand centroid (1D) +
         backbone torsion placeholder (3D, 0) + sugar pucker (1D) +
         pairing indicator (1D) = 20D
Fix (2): Ligand atom node features expanded to 21D using RDKit:
         atom type one-hot (10D) + hybridization SP/SP2/SP3 (3D) +
         formal charge (1D) + aromaticity (1D) + H count (1D) +
         ring membership (1D) + degree (1D) + implicit valence (1D) +
         mass normalised (1D) + Gasteiger partial charge (1D) = 21D
Fix (3): No raw Vina score available; replaced by 6D contact-based interaction
         features (H-bond donors, H-bond acceptors, hydrophobic contacts,
         electrostatic contacts, close contacts, total contact count norm).
Fix (4): Improved message passing with distance-based Gaussian edge weights
         and residual connections.

Model: 2-layer GNN on each graph → mean readout → concat → contact feats → FC
       5-fold CV; save_results from utils.py.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import math
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr
from rdkit import Chem
from rdkit.Chem import rdPartialCharges, Descriptors
from Bio.PDB import PDBParser
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------------------------------------------------
# Feature dimensions (Fix 1 & 2)
# -----------------------------------------------------------------------
NT_MAP  = {'A': 0, 'U': 1, 'G': 2, 'C': 3, 'T': 1}
NT_DIM  = 5    # one-hot nucleotide

# RNA node feature layout (20D total):
#  0-4  : nucleotide one-hot (5)
#  5-7  : C4' coords / 50 (3)
#  8-10 : P coords / 50 (3)
# 11-13 : N1/N9 coords / 50 (3)
# 14    : distance to ligand centroid / 50 (1)
# 15-17 : backbone torsion (placeholder zeros) (3)
# 18    : sugar pucker indicator (1)
# 19    : base-pairing indicator (1)
RNA_NODE_DIM = 20

# Ligand atom feature layout (21D total):
# 0-9   : atom type one-hot (C,N,O,S,F,Cl,Br,I,P,other) (10)
# 10-12 : hybridisation (SP, SP2, SP3) (3)
# 13    : formal charge / 2 (1)
# 14    : aromaticity (1)
# 15    : total H count / 4 (1)
# 16    : ring membership (1)
# 17    : degree / 6 (1)
# 18    : implicit valence / 6 (1)
# 19    : mass / 100 (1)
# 20    : Gasteiger partial charge (1)
LIG_ATOM_DIM = 21

ATOM_MAP = {'C': 0, 'N': 1, 'O': 2, 'S': 3, 'F': 4,
            'Cl': 5, 'Br': 6, 'I': 7, 'P': 8}

RNA_NT_MAP = {'A':'A','U':'U','G':'G','C':'C','T':'U',
               'ADE':'A','URA':'U','GUA':'G','CYT':'C',
               'DA':'A','DT':'U','DG':'G','DC':'C'}

# Gaussian kernel width for edge weights (Å)
GAUSS_SIGMA = 3.0


def _gauss_weight(d, sigma=GAUSS_SIGMA):
    return math.exp(-0.5 * (d / sigma) ** 2)


# -----------------------------------------------------------------------
# RNA graph parser (Fix 1)
# -----------------------------------------------------------------------
def parse_rna_graph(pdb_path, lig_centroid=None, cutoff=8.0):
    """RNA nucleotide residue graph (20D node features, Gaussian edge weights).

    Returns (feat_tensor, edge_index_tensor, edge_weight_tensor, coords_tensor).
    """
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('rna', pdb_path)

    residues = []
    for chain in struct.get_chains():
        for res in chain.get_residues():
            rname = res.resname.strip()
            atom_dict = {a.name: a.get_coord() for a in res.get_atoms()}

            # C4' coords (backbone reference)
            if "C4'" in atom_dict:
                c4_coord = atom_dict["C4'"]
            else:
                all_c = np.array([v for v in atom_dict.values()])
                c4_coord = all_c.mean(axis=0) if len(all_c) > 0 else np.zeros(3)

            # P coords (backbone phosphate)
            p_coord = atom_dict.get('P', c4_coord)

            # N1/N9 coords (glycosidic nitrogen)
            n19_coord = atom_dict.get('N9', atom_dict.get('N1', c4_coord))

            nt_idx = NT_MAP.get(RNA_NT_MAP.get(rname, ''), 4)

            # Sugar pucker: rough indicator — C3' above/below C4'-C5' plane
            try:
                c3 = atom_dict.get("C3'", c4_coord)
                c5 = atom_dict.get("C5'", c4_coord)
                pucker = float(np.dot(c3 - c4_coord, np.cross(c5 - c4_coord, np.array([0, 0, 1]))) > 0)
            except Exception:
                pucker = 0.0

            residues.append({
                'coord':    c4_coord,
                'nt_idx':   nt_idx,
                'c4':       c4_coord,
                'p':        p_coord,
                'n19':      n19_coord,
                'pucker':   pucker,
            })

    if len(residues) == 0:
        empty_feat = torch.zeros(1, RNA_NODE_DIM)
        return empty_feat, torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), torch.zeros(1, 3)

    coords = np.array([r['coord'] for r in residues])

    if lig_centroid is None:
        lig_centroid = coords.mean(axis=0)

    feats = []
    for r in residues:
        feat = np.zeros(RNA_NODE_DIM, dtype=np.float32)
        feat[r['nt_idx']] = 1.0                          # 0-4  nucleotide one-hot
        feat[5:8]  = r['c4']  / 50.0                    # 5-7  C4' coords
        feat[8:11] = r['p']   / 50.0                    # 8-10 P coords
        feat[11:14] = r['n19'] / 50.0                   # 11-13 N1/N9 coords
        feat[14] = float(np.linalg.norm(r['coord'] - lig_centroid)) / 50.0  # 14 dist
        # 15-17: backbone torsion placeholder (0 — would need MDAnalysis)
        feat[18] = r['pucker']                           # 18 sugar pucker
        # 19: base-pairing indicator (placeholder 0)
        feats.append(feat)

    feats = np.array(feats, dtype=np.float32)

    # Build edges: residues within cutoff, weighted by Gaussian of distance
    diff  = coords[:, None] - coords[None, :]
    dists = np.sqrt((diff ** 2).sum(-1))
    src_arr, dst_arr = np.where((dists < cutoff) & (dists > 0))

    if len(src_arr) > 0:
        weights = np.array([_gauss_weight(dists[s, d]) for s, d in zip(src_arr, dst_arr)],
                           dtype=np.float32)
        edge_index = np.array([src_arr, dst_arr])
    else:
        weights    = np.zeros(0, dtype=np.float32)
        edge_index = np.zeros((2, 0), dtype=int)

    return (torch.FloatTensor(feats),
            torch.LongTensor(edge_index),
            torch.FloatTensor(weights),
            torch.FloatTensor(coords))


# -----------------------------------------------------------------------
# Ligand graph parser (Fix 2)
# -----------------------------------------------------------------------
def parse_lig_graph(mol2_path, sdf_path):
    """Ligand atom graph (21D node features, covalent bond edges).

    Returns (feat_tensor, edge_index_tensor, edge_weight_tensor, coords_tensor, centroid_np).
    """
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=True, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]

    empty_feat = torch.zeros(1, LIG_ATOM_DIM)
    empty_edge = torch.zeros(2, 0, dtype=torch.long)
    empty_w    = torch.zeros(0)
    empty_c    = torch.zeros(1, 3)
    centroid0  = np.zeros(3)

    if mol is None:
        return empty_feat, empty_edge, empty_w, empty_c, centroid0

    try:
        conf = mol.GetConformer()
    except Exception:
        return empty_feat, empty_edge, empty_w, empty_c, centroid0

    # Compute Gasteiger charges (Fix 2)
    try:
        Chem.SanitizeMol(mol, catchErrors=True)
        rdPartialCharges.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    hybridisation_map = {
        Chem.rdchem.HybridizationType.SP:  0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
    }

    feats, coords = [], []
    for atom in mol.GetAtoms():
        sym  = atom.GetSymbol()
        pos  = conf.GetAtomPosition(atom.GetIdx())
        xyz  = np.array([pos.x, pos.y, pos.z])

        feat = np.zeros(LIG_ATOM_DIM, dtype=np.float32)
        # 0-9: atom type one-hot
        feat[ATOM_MAP.get(sym, 9)] = 1.0
        # 10-12: hybridisation
        hyb_idx = hybridisation_map.get(atom.GetHybridization(), 2)
        feat[10 + hyb_idx] = 1.0
        # 13: formal charge
        feat[13] = float(atom.GetFormalCharge()) / 2.0
        # 14: aromaticity
        feat[14] = float(atom.GetIsAromatic())
        # 15: total H count
        try:
            feat[15] = float(atom.GetTotalNumHs()) / 4.0
        except Exception:
            feat[15] = 0.0
        # 16: ring membership
        feat[16] = float(atom.IsInRing())
        # 17: degree
        feat[17] = float(atom.GetDegree()) / 6.0
        # 18: implicit valence
        try:
            feat[18] = float(atom.GetImplicitValence()) / 6.0
        except Exception:
            feat[18] = 0.0
        # 19: normalised mass
        feat[19] = float(atom.GetMass()) / 100.0
        # 20: Gasteiger partial charge
        try:
            gc = float(atom.GetDoubleProp('_GasteigerCharge'))
            feat[20] = gc if np.isfinite(gc) else 0.0
        except Exception:
            feat[20] = 0.0

        feats.append(feat)
        coords.append(xyz)

    feats  = np.array(feats,  dtype=np.float32)
    coords = np.array(coords, dtype=np.float32)
    centroid = coords.mean(axis=0)

    # Bond edges
    src, dst = [], []
    bond_dists = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        src.extend([i, j]); dst.extend([j, i])
        d = float(np.linalg.norm(coords[i] - coords[j]))
        bond_dists.extend([d, d])

    if src:
        edge_index = np.array([src, dst])
        weights    = np.array([_gauss_weight(d) for d in bond_dists], dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=int)
        weights    = np.zeros(0, dtype=np.float32)

    return (torch.FloatTensor(feats),
            torch.LongTensor(edge_index),
            torch.FloatTensor(weights),
            torch.FloatTensor(coords),
            centroid)


# -----------------------------------------------------------------------
# Fix (3): Contact-based interaction features (6D) — Vina substitute
# -----------------------------------------------------------------------
_HBOND_DONORS    = {'N', 'O'}
_HBOND_ACCEPTORS = {'N', 'O', 'F'}
_HYDROPHOBIC     = {'C', 'S', 'Cl', 'Br', 'I'}

def compute_interaction_features(rna_pdb, mol2_path, sdf_path,
                                  hb_cutoff=3.5, hydro_cutoff=4.0, close_cutoff=2.5,
                                  elec_cutoff=4.5):
    """Compute 6D contact feature vector (RNA–ligand interaction proxy)."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('rna', rna_pdb)
    rna_atoms = []
    for atom in struct.get_atoms():
        elem = (atom.element or atom.name[0]).strip().upper()
        rna_atoms.append((elem, atom.get_coord()))

    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=True, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]

    if mol is None or not rna_atoms:
        return np.zeros(6, dtype=np.float32)

    try:
        conf = mol.GetConformer()
    except Exception:
        return np.zeros(6, dtype=np.float32)

    lig_atoms = []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        pos = conf.GetAtomPosition(atom.GetIdx())
        lig_atoms.append((sym, np.array([pos.x, pos.y, pos.z])))

    n_hb_donor    = 0
    n_hb_acceptor = 0
    n_hydro       = 0
    n_elec        = 0
    n_close       = 0
    n_total       = 0

    for r_elem, r_coord in rna_atoms:
        for l_sym, l_coord in lig_atoms:
            d = float(np.linalg.norm(r_coord - l_coord))
            if d > hydro_cutoff:
                continue
            n_total += 1
            if d <= close_cutoff:
                n_close += 1
            if d <= hb_cutoff:
                if r_elem in _HBOND_DONORS and l_sym in _HBOND_ACCEPTORS:
                    n_hb_donor += 1
                if r_elem in _HBOND_ACCEPTORS and l_sym in _HBOND_DONORS:
                    n_hb_acceptor += 1
            if r_elem in _HYDROPHOBIC and l_sym in _HYDROPHOBIC and d <= hydro_cutoff:
                n_hydro += 1
            if d <= elec_cutoff:
                # Simple electrostatic proxy: O/N-to-N/O contacts
                if (r_elem in {'O', 'N'}) and (l_sym in {'O', 'N', 'S'}):
                    n_elec += 1

    feat = np.array([
        float(n_hb_donor)    / 10.0,
        float(n_hb_acceptor) / 10.0,
        float(n_hydro)       / 20.0,
        float(n_elec)        / 10.0,
        float(n_close)       /  5.0,
        float(n_total)       / 50.0,
    ], dtype=np.float32)

    # Cap at 1.0
    return np.clip(feat, 0.0, 1.0)


# -----------------------------------------------------------------------
# GNN layer with Gaussian edge weights and residual connection (Fix 4)
# -----------------------------------------------------------------------
class GNNLayerWeighted(nn.Module):
    """Message passing with Gaussian edge weights and residual skip."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_dim * 2, out_dim), nn.ReLU()
        )
        # Residual projection (identity if dims match, else linear)
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x, edge_index, edge_weight=None):
        n = x.shape[0]
        if edge_index.shape[1] == 0:
            # Isolated nodes: self-concat with zeros
            pad = torch.zeros_like(x)
            return torch.relu(self.msg_mlp(torch.cat([x, pad], dim=-1)) + self.residual(x))

        src = edge_index[0].clamp(0, n - 1)
        dst = edge_index[1].clamp(0, n - 1)
        msg_input = torch.cat([x[src], x[dst]], dim=-1)   # (E, 2*in_dim)
        msgs = self.msg_mlp(msg_input)                      # (E, out_dim)

        # Weight messages by Gaussian kernel
        if edge_weight is not None and len(edge_weight) == msgs.shape[0]:
            msgs = msgs * edge_weight.unsqueeze(-1)

        agg = torch.zeros(n, msgs.shape[-1], device=x.device)
        agg.index_add_(0, dst, msgs)

        return torch.relu(agg + self.residual(x))


class GraphscoreDTA_RNA(nn.Module):
    def __init__(self, rna_in=RNA_NODE_DIM, lig_in=LIG_ATOM_DIM,
                 contact_dim=6, hidden=64):
        super().__init__()
        self.rna_gnn1 = GNNLayerWeighted(rna_in, hidden)
        self.rna_gnn2 = GNNLayerWeighted(hidden, hidden)
        self.lig_gnn1 = GNNLayerWeighted(lig_in, hidden)
        self.lig_gnn2 = GNNLayerWeighted(hidden, hidden)
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2 + contact_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, rna_feat, rna_edge, rna_ew, lig_feat, lig_edge, lig_ew, contact_feat):
        rna_h = self.rna_gnn1(rna_feat, rna_edge, rna_ew)
        rna_h = self.rna_gnn2(rna_h, rna_edge, rna_ew)
        rna_g = rna_h.mean(0, keepdim=True)

        lig_h = self.lig_gnn1(lig_feat, lig_edge, lig_ew)
        lig_h = self.lig_gnn2(lig_h, lig_edge, lig_ew)
        lig_g = lig_h.mean(0, keepdim=True)

        combined = torch.cat([rna_g, lig_g, contact_feat.unsqueeze(0)], dim=-1)
        return self.fc(combined).squeeze()


def train_fold_gnn(data_tr, y_tr, data_te, y_te, n_epochs=80, seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model   = GraphscoreDTA_RNA().to(DEVICE)
    opt     = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    scheduler = optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)

    for ep in range(n_epochs):
        model.train()
        for i in np.random.permutation(len(data_tr)):
            rf, re, rew, lf, le, lew, cf = [d.to(DEVICE) for d in data_tr[i]]
            y_t = torch.tensor(y_tr[i], dtype=torch.float).to(DEVICE)
            opt.zero_grad()
            loss_fn(model(rf, re, rew, lf, le, lew, cf), y_t).backward()
            opt.step()
        scheduler.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(data_te)):
            rf, re, rew, lf, le, lew, cf = [d.to(DEVICE) for d in data_te[i]]
            preds.append(model(rf, re, rew, lf, le, lew, cf).item())
    return np.array(preds)


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes | Device: {DEVICE}")

    print("Parsing RNA and ligand graphs + interaction features...")
    all_data = []
    for _, row in df.iterrows():
        # Ligand centroid for distance feature
        lig_feat, lig_edge, lig_ew, lig_coords, centroid = parse_lig_graph(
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
        pred = train_fold_gnn([all_data[i] for i in tr], y[tr],
                               [all_data[i] for i in te], y[te], seed=42+fold)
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
    save_results('GraphscoreDTA-RNA', metrics)


if __name__ == '__main__':
    main()
