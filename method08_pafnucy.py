"""
Method 08: Pafnucy — 3D CNN for binding affinity prediction (adapted for RNA-ligand)
Adapted from Stepniewska-Dziubinska et al., Bioinformatics 2018.
Features: 20Å cubic voxel grid (21×21×21), 19 per-atom features
          Shared RNA/ligand atom vocabulary; +1 for RNA, -1 for ligand
          Fix (1): Gasteiger partial charges computed and normalised by training-fold std.
          Fix (2): Random 24-rotation octahedral augmentation applied each training epoch.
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
from scipy.ndimage import rotate as ndimage_rotate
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

# -----------------------------------------------------------------------
# 24 octahedral rotation matrices (all combinations of 90° rotations
# around x, y, z that form the chiral octahedral symmetry group).
# Each entry is a 3×3 integer matrix; applied to 3D coords as R @ v.
# -----------------------------------------------------------------------
def _make_24_rotations():
    def Rx(k):  # rotate 90°*k around x
        c, s = [1, 0, -1, 0][k % 4], [0, 1, 0, -1][k % 4]
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    def Ry(k):
        c, s = [1, 0, -1, 0][k % 4], [0, 1, 0, -1][k % 4]
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    def Rz(k):
        c, s = [1, 0, -1, 0][k % 4], [0, 1, 0, -1][k % 4]
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)

    seen = set()
    mats = []
    for ax in range(4):
        for ay in range(4):
            for az in range(4):
                R = Rz(az) @ Ry(ay) @ Rx(ax)
                # keep only proper rotations (det ≈ +1)
                if abs(np.linalg.det(R) - 1.0) > 0.01:
                    continue
                key = tuple(np.round(R.flatten(), 1))
                if key not in seen:
                    seen.add(key)
                    mats.append(R)
    # There are exactly 24 proper rotations in the octahedral group
    assert len(mats) == 24, f"Expected 24 rotations, got {len(mats)}"
    return mats

ROTATIONS_24 = _make_24_rotations()


def apply_rotation_to_grid(grid, R):
    """
    Apply a 3×3 rotation matrix R to a voxel grid of shape (N, N, N, C).
    We rotate each channel's 3D volume using affine mapping via scipy.ndimage.
    The rotation is about the grid centre.
    """
    n = grid.shape[0]
    # scipy.ndimage.rotate works on 3-D arrays; we loop over channels.
    rotated = np.zeros_like(grid)
    # Determine scipy-style rotation angles from matrix — instead use
    # affine_transform for exact 90° rotations to avoid interpolation blurring.
    from scipy.ndimage import affine_transform
    centre = np.array([n / 2.0, n / 2.0, n / 2.0])
    offset = centre - R @ centre   # offset so rotation is about grid centre
    for c in range(grid.shape[-1]):
        rotated[..., c] = affine_transform(
            grid[..., c], R.T,  # scipy uses pull convention: R.T maps output→input
            offset=offset,
            order=1, mode='constant', cval=0.0
        )
    return rotated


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
    # bit 17: partial charge (stored raw; normalised later per training fold)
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
    """Parse RNA+ligand into 3D voxel grid with Gasteiger partial charges."""
    parser = PDBParser(QUIET=True)
    struct  = parser.get_structure('rna', rna_pdb)
    rna_atom_list = []
    for atom in struct.get_atoms():
        sym = (atom.element or atom.name[0]).strip().upper()
        coord = atom.get_coord()
        # RNA atoms: partial charge kept 0 (no easy way to compute for PDB backbone)
        feat = atom_features_19(sym, mol_type=1.0, partial_charge=0.0)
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
        # FIX (1): compute Gasteiger partial charges
        try:
            Chem.SanitizeMol(mol, catchErrors=True)
            rdPartialCharges.ComputeGasteigerCharges(mol)
        except Exception:
            pass

        try:
            conf = mol.GetConformer()
            for atom in mol.GetAtoms():
                sym   = atom.GetSymbol()
                coord = np.array([conf.GetAtomPosition(atom.GetIdx()).x,
                                   conf.GetAtomPosition(atom.GetIdx()).y,
                                   conf.GetAtomPosition(atom.GetIdx()).z])
                # Read computed Gasteiger charge (raw; normalised per-fold later)
                try:
                    charge = float(atom.GetDoubleProp('_GasteigerCharge'))
                    if not np.isfinite(charge):
                        charge = 0.0
                except Exception:
                    charge = 0.0
                feat  = atom_features_19(sym,
                            is_aromatic=atom.GetIsAromatic(),
                            in_ring=atom.IsInRing(),
                            partial_charge=charge,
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
    """
    Train one CV fold with:
      FIX (1): Normalise channel-17 (partial charge) by training-set std.
      FIX (2): Each training epoch applies one randomly-chosen octahedral rotation
               to each sample in the mini-batch before feeding to the network.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # FIX (1): Normalise partial charges by training-set std (channel 17)
    charge_vals = X_tr[..., 17].ravel()
    charge_std  = float(np.std(charge_vals, ddof=1))
    if charge_std < 1e-8:
        charge_std = 1.0

    X_tr = X_tr.copy()
    X_te = X_te.copy()
    X_tr[..., 17] /= charge_std
    X_te[..., 17] /= charge_std

    # X: (N, 21, 21, 21, 19) → (N, 19, 21, 21, 21) for PyTorch
    # We keep numpy for augmentation; convert batches on the fly.
    Xte = torch.FloatTensor(X_te).permute(0, 4, 1, 2, 3).to(DEVICE)
    ytr_t = torch.FloatTensor(y_tr).to(DEVICE)

    N_tr = len(X_tr)
    model = Pafnucy3D().to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(n_epochs):
        model.train()
        # FIX (2): pick one random rotation for this epoch
        rot_idx = int(rng.integers(0, 24))
        R = ROTATIONS_24[rot_idx]

        perm = rng.permutation(N_tr)
        for start in range(0, N_tr, batch):
            idxs = perm[start:start + batch]
            # Augment batch: rotate each grid in numpy, then stack
            batch_grids = []
            for i in idxs:
                g = apply_rotation_to_grid(X_tr[i], R)  # (21,21,21,19)
                batch_grids.append(g)
            xb = torch.FloatTensor(np.array(batch_grids)).permute(0, 4, 1, 2, 3).to(DEVICE)
            yb = ytr_t[torch.from_numpy(idxs).long()]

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
        FEAT_DIR.mkdir(parents=True, exist_ok=True)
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
        print(f"    r={pr:.3f}  RMSE={rmse:.3f}")

    metrics = {
        'pearson_r':      np.mean(prs),         'pearson_r_std':  np.std(prs, ddof=1),
        'spearman_r':     np.mean(srs),          'spearman_r_std': np.std(srs, ddof=1),
        'rmse':           np.mean(rmses),        'rmse_std':       np.std(rmses, ddof=1),
        'mae':            np.mean(maes),         'mae_std':        np.std(maes, ddof=1),
    }
    save_results('Pafnucy-RNA', metrics, feature_dim=X.shape[1:])


if __name__ == '__main__':
    main()
