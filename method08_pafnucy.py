"""
Method 08: Pafnucy — 3D CNN for binding affinity prediction (adapted for RNA-ligand)
Adapted from Stepniewska-Dziubinska et al., Bioinformatics 2018.
Features: 20Å cubic voxel grid (21×21×21), 19 per-atom features
          Shared RNA/ligand atom vocabulary; +1 for RNA, -1 for ligand
Model: 3D-CNN (3 conv layers + 3 dense layers); PyTorch
       With strong regularization for small dataset (n=143)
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
from joblib import Parallel, delayed
from Bio.PDB import PDBParser
from rdkit import Chem
from rdkit.Chem import rdPartialCharges
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "pafnucy_voxels.npy"
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BOX_SIZE   = 20.0   # Å
RESOLUTION = 1.0    # Å
N_VOXELS   = int(BOX_SIZE / RESOLUTION) + 1   # 21
N_CHANNELS = 19

# Atom types: B, C, N, O, P, S, Se, halogen, metal → 9 bits
ATOM_TYPES = ['B', 'C', 'N', 'O', 'P', 'S', 'SE', 'HAL', 'MET']
HALOGENS   = {'F', 'CL', 'BR', 'I', 'AT'}
METALS     = {'FE', 'ZN', 'CA', 'MG', 'MN', 'CO', 'NI', 'CU', 'K', 'NA'}


def get_atom_type_idx(sym):
    """Map atom symbol to ATOM_TYPES index: B=0,C=1,N=2,O=3,P=4,S=5,SE=6,HAL=7,MET=8"""
    sym = sym.strip().upper()
    if sym == 'B':  return 0
    if sym == 'C':  return 1
    if sym == 'N':  return 2
    if sym == 'O':  return 3
    if sym == 'P':  return 4
    if sym == 'S':  return 5
    if sym == 'SE': return 6
    if sym in HALOGENS: return 7
    if sym in METALS:   return 8
    return 8  # unknown → other


def atom_features_19(atom_sym, hybridization=2, heavy_val=1, het_val=0,
                      is_hydrophobic=False, is_aromatic=False, is_acceptor=False,
                      is_donor=False, in_ring=False, partial_charge=0.0, mol_type=1.0):
    """19-dim atom feature vector (Pafnucy)."""
    feat = np.zeros(19)
    # bits 0-8: atom type one-hot
    t_idx = get_atom_type_idx(atom_sym)
    feat[t_idx] = 1.0
    # bit 9: hybridization (1/2/3)
    feat[9]  = float(hybridization)
    # bit 10: heavy atom valence
    feat[10] = float(heavy_val)
    # bit 11: heteroatom valence
    feat[11] = float(het_val)
    # bits 12-16: SMARTS features
    feat[12] = float(is_hydrophobic)
    feat[13] = float(is_aromatic)
    feat[14] = float(is_acceptor)
    feat[15] = float(is_donor)
    feat[16] = float(in_ring)
    # bit 17: partial charge
    feat[17] = float(partial_charge)
    # bit 18: mol type (+1 RNA, -1 ligand)
    feat[18] = float(mol_type)
    return feat


def voxelize_atoms(atom_list, center, box=BOX_SIZE, res=RESOLUTION):
    """atom_list: [(coord, feat_19), ...] → (N_VOXELS, N_VOXELS, N_VOXELS, 19)"""
    n = N_VOXELS
    grid = np.zeros((n, n, n, N_CHANNELS), dtype=np.float32)
    half = box / 2.0
    for coord, feat in atom_list:
        xyz = coord - center
        if np.any(np.abs(xyz) > half):
            continue
        ix, iy, iz = [int(round((v + half) / res)) for v in xyz]
        if 0 <= ix < n and 0 <= iy < n and 0 <= iz < n:
            grid[ix, iy, iz] += feat
    return grid


def parse_complex_voxel(rna_pdb, lig_mol2, lig_sdf):
    """Parse RNA+ligand into 3D voxel grid."""
    parser = PDBParser(QUIET=True)
    struct  = parser.get_structure('rna', rna_pdb)
    rna_atom_list = []
    for atom in struct.get_atoms():
        sym = (atom.element or atom.name[0]).strip().upper()
        coord = atom.get_coord()
        feat = atom_features_19(sym, mol_type=1.0)
        rna_atom_list.append((coord, feat))

    mol = None
    if Path(lig_mol2).exists():
        mol = Chem.MolFromMol2File(str(lig_mol2), removeHs=True, sanitize=False)
    if mol is None and lig_sdf and Path(lig_sdf).exists():
        suppl = Chem.SDMolSupplier(str(lig_sdf), removeHs=True, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]

    lig_atom_list = []
    if mol is not None:
        try:
            conf = mol.GetConformer()
            for atom in mol.GetAtoms():
                sym   = atom.GetSymbol()
                coord = np.array([conf.GetAtomPosition(atom.GetIdx()).x,
                                   conf.GetAtomPosition(atom.GetIdx()).y,
                                   conf.GetAtomPosition(atom.GetIdx()).z])
                feat  = atom_features_19(sym,
                            is_aromatic=atom.GetIsAromatic(),
                            in_ring=atom.IsInRing(),
                            mol_type=-1.0)
                lig_atom_list.append((coord, feat))
        except Exception:
            pass

    if not lig_atom_list:
        return None
    # center on ligand centroid
    lig_coords = np.array([a[0] for a in lig_atom_list])
    center = lig_coords.mean(axis=0)
    all_atoms = rna_atom_list + lig_atom_list
    grid = voxelize_atoms(all_atoms, center)
    return grid   # (21, 21, 21, 19)


def process_row(row):
    g = parse_complex_voxel(row['rna_pdb'], row['lig_mol2'], row['lig_sdf'])
    if g is None:
        return np.zeros((N_VOXELS, N_VOXELS, N_VOXELS, N_CHANNELS), dtype=np.float32)
    return g


class Pafnucy3D(nn.Module):
    def __init__(self, in_channels=19):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, 32, 5, padding=2), nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 5, padding=2), nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1), nn.ReLU(),
        )
        # After 2 pools of 2: 21→10→5, so 128×5×5×5
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 5 * 5 * 5, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x).squeeze(-1)


def train_fold(X_tr, y_tr, X_te, y_te, n_epochs=50, lr=1e-4, batch=16, seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # X: (N, 21, 21, 21, 19) → (N, 19, 21, 21, 21)
    Xtr = torch.FloatTensor(X_tr).permute(0, 4, 1, 2, 3).to(DEVICE)
    ytr = torch.FloatTensor(y_tr).to(DEVICE)
    Xte = torch.FloatTensor(X_te).permute(0, 4, 1, 2, 3).to(DEVICE)

    ds  = TensorDataset(Xtr, ytr)
    dl  = DataLoader(ds, batch_size=batch, shuffle=True)

    model = Pafnucy3D().to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    best_model_state = None
    best_val_loss = float('inf')

    for epoch in range(n_epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xte).cpu().numpy()
    return pred


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes  |  Device: {DEVICE}")

    if FEAT_FILE.exists():
        print("Loading cached voxels...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing 3D voxels (parallel)...")
        rows = [df.iloc[i] for i in range(len(df))]
        grids = Parallel(n_jobs=8, verbose=5)(delayed(process_row)(r) for r in rows)
        X = np.array(grids, dtype=np.float32)
        np.save(FEAT_FILE, X)
        print(f"Saved voxels: {X.shape}")

    y = df['pKd'].values
    print(f"Voxels shape: {X.shape}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []
    for fold, (tr, te) in enumerate(kf.split(X)):
        print(f"  Fold {fold+1}/5...")
        pred = train_fold(X[tr], y[tr], X[te], y[te], seed=42+fold)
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
    save_results('Pafnucy-RNA', metrics, feature_dim=X.shape[1:])


if __name__ == '__main__':
    main()
