"""
Method 09: Point Cloud — PointNet on raw 3D point clouds (RNA-ligand)
Adapted from Wang et al., Briefings in Bioinformatics 2022 (pointmodel.py / pointtransform.py).

Point cloud construction:
  - Parse RNA (PDB) + ligand (mol2/sdf) atoms → (N, 11) arrays
    11D features: 7 elem one-hot (C,N,O,H,P,S,X) + 3 coords + 1 mol_type (RNA=+1, lig=-1)
  - Centered on ligand centroid; sample exactly 1024 points (oversample if short)

Model: lightweight PointNet (shared-MLP + global max-pool + FC head)
  - Input:  (B, 11, 1024)  — Conv1d over point axis
  - Encoder: Conv1d 11→64→128→256 with BN + ReLU
  - Aggregation: global max-pool → 256-dim
  - Head: Linear 256→128→64→1 with Dropout(0.3) for small-dataset regularisation
  - Training: 5-fold CV, 50 epochs, Adam (lr=1e-3, weight_decay=1e-4), MSE loss
  - Augmentation (train only): random 3-axis rotation of coords (cols 7-9)
  - GPU: cuda if available

Keeps: utils.load_dataset, utils.save_results
"""

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from Bio.PDB import PDBParser
from rdkit import Chem
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results

warnings.filterwarnings('ignore')

# ── constants ──────────────────────────────────────────────────────────────────
FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "pointcloud_raw.npy"   # (N, 1024, 11) float32

N_SAMPLE  = 1024
PT_DIM    = 11        # 7 one-hot + 3 coords + 1 mol_type

ELEM7    = ['C', 'N', 'O', 'H', 'P', 'S', 'X']
ELEM_MAP = {'F': 'X', 'CL': 'X', 'BR': 'X', 'I': 'X', 'AT': 'X'}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── point cloud construction ───────────────────────────────────────────────────

def sym_to_elem7(sym: str) -> str:
    s = sym.strip().upper()
    if s in ELEM7:
        return s
    return ELEM_MAP.get(s, 'X')


def parse_rna_points(pdb_path: str) -> np.ndarray:
    """Return (M, 11) float32 array for all RNA atoms."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('rna', pdb_path)
    pts = []
    for atom in struct.get_atoms():
        elem = (atom.element or atom.name[0]).strip().upper()
        e7   = sym_to_elem7(elem)
        coord = atom.get_coord().astype(np.float32)
        oh = np.zeros(7, dtype=np.float32)
        oh[ELEM7.index(e7)] = 1.0
        pts.append(np.concatenate([oh, coord, [1.0]]))   # mol_type=+1 for RNA
    return np.array(pts, dtype=np.float32) if pts else np.zeros((0, PT_DIM), dtype=np.float32)


def parse_lig_points(mol2_path: str, sdf_path: str) -> np.ndarray:
    """Return (M, 11) float32 array for all ligand atoms."""
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=False, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return np.zeros((0, PT_DIM), dtype=np.float32)
    try:
        conf = mol.GetConformer()
    except Exception:
        return np.zeros((0, PT_DIM), dtype=np.float32)
    pts = []
    for atom in mol.GetAtoms():
        e7  = sym_to_elem7(atom.GetSymbol())
        pos = conf.GetAtomPosition(atom.GetIdx())
        oh  = np.zeros(7, dtype=np.float32)
        oh[ELEM7.index(e7)] = 1.0
        pts.append(np.concatenate([oh, [pos.x, pos.y, pos.z], [-1.0]]))  # mol_type=-1 for lig
    return np.array(pts, dtype=np.float32) if pts else np.zeros((0, PT_DIM), dtype=np.float32)


def build_point_cloud(row) -> np.ndarray:
    """
    Build a fixed-size (N_SAMPLE, PT_DIM) point cloud for one complex.
    Coords are centred on the ligand centroid.
    If the combined set is shorter than N_SAMPLE, points are oversampled.
    """
    rna_pts = parse_rna_points(row['rna_pdb'])
    lig_pts = parse_lig_points(row['lig_mol2'], row['lig_sdf'])

    if len(rna_pts) == 0 and len(lig_pts) == 0:
        return np.zeros((N_SAMPLE, PT_DIM), dtype=np.float32)

    parts = [p for p in [rna_pts, lig_pts] if len(p) > 0]
    all_pts = np.vstack(parts)

    # Translate so ligand centroid is at origin (invariant to absolute position)
    if len(lig_pts) > 0:
        center = lig_pts[:, 7:10].mean(axis=0)
    else:
        center = all_pts[:, 7:10].mean(axis=0)
    all_pts[:, 7:10] -= center

    # Sample / oversample to exactly N_SAMPLE points
    n = len(all_pts)
    if n >= N_SAMPLE:
        idx = np.random.choice(n, N_SAMPLE, replace=False)
    else:
        # oversample: first fill with all, then pad with random repeats
        pad = np.random.choice(n, N_SAMPLE - n, replace=True)
        idx = np.concatenate([np.arange(n), pad])
    return all_pts[idx].astype(np.float32)   # (N_SAMPLE, PT_DIM)


# ── PyTorch dataset ────────────────────────────────────────────────────────────

def random_rotation_matrix() -> np.ndarray:
    """
    Return a random 3×3 rotation matrix by composing three independent
    2D rotations (XY, XZ, YZ planes) — mirrors the augmentation in
    the original pointmodel.py MyDataset.__getitem__.
    """
    t1, t2, t3 = np.random.uniform(0, 2 * np.pi, 3)
    Rxy = np.array([[np.cos(t1), -np.sin(t1), 0],
                    [np.sin(t1),  np.cos(t1), 0],
                    [0,           0,          1]], dtype=np.float32)
    Rxz = np.array([[ np.cos(t2), 0, np.sin(t2)],
                    [ 0,          1, 0          ],
                    [-np.sin(t2), 0, np.cos(t2)]], dtype=np.float32)
    Ryz = np.array([[1, 0,           0          ],
                    [0, np.cos(t3), -np.sin(t3) ],
                    [0, np.sin(t3),  np.cos(t3) ]], dtype=np.float32)
    return Ryz @ Rxz @ Rxy


class PointCloudDataset(Dataset):
    """
    Wraps pre-built (N, 1024, 11) array + labels.
    augment=True applies random 3-axis rotation to coords (cols 7-9) during training.
    """

    def __init__(self, clouds: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.clouds  = clouds.astype(np.float32)   # (N, 1024, 11)
        self.labels  = labels.astype(np.float32)   # (N,)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        pts = self.clouds[idx].copy()   # (1024, 11)

        if self.augment:
            R = random_rotation_matrix()
            pts[:, 7:10] = pts[:, 7:10] @ R.T   # (1024, 3) @ (3, 3)

        # PointNet Conv1d expects (feat_dim, N_pts) → transpose here
        pts_t = pts.T                            # (11, 1024)
        return torch.from_numpy(pts_t), torch.tensor(self.labels[idx])


# ── PointNet model ─────────────────────────────────────────────────────────────

class PointNetRegressor(nn.Module):
    """
    Lightweight PointNet for regression on small datasets.

    Encoder (shared MLP via Conv1d, applied independently to every point):
      11 → 64 → 128 → 256   (with BN + ReLU after each layer)
    Aggregation:
      Global max-pooling → 256-dim global descriptor
    Head:
      256 → 128 → 64 → 1   (with Dropout(0.3) for regularisation)

    Input tensor shape: (B, 11, 1024)
    Output tensor shape: (B, 1)
    """

    def __init__(self, in_dim: int = PT_DIM, dropout: float = 0.3):
        super().__init__()
        # Shared-MLP encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(in_dim, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            nn.Conv1d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.Conv1d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )

        # Regression head
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),

            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_dim, N_pts)
        feat = self.encoder(x)          # (B, 256, N_pts)
        feat = feat.max(dim=2)[0]       # global max-pool → (B, 256)
        out  = self.head(feat)          # (B, 1)
        return out.squeeze(1)           # (B,)


# ── training helpers ───────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for pts, labels in loader:
        pts, labels = pts.to(device), labels.to(device)
        optimizer.zero_grad()
        preds = model(pts)
        loss  = criterion(preds, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_preds = []
    for pts, _ in loader:
        pts = pts.to(device)
        all_preds.append(model(pts).cpu().numpy())
    return np.concatenate(all_preds)


def train_fold(X_train, y_train, X_val, y_val,
               n_epochs=50, lr=1e-3, weight_decay=1e-4,
               batch_size=16, seed=42, device=DEVICE):
    """
    Train one PointNet fold and return predictions on the validation set.
    """
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)

    train_ds = PointCloudDataset(X_train, y_train, augment=True)
    val_ds   = PointCloudDataset(X_val,   y_val,   augment=False)

    # Small dataset: use drop_last=False; batch_size capped at train set size
    bs = min(batch_size, len(train_ds))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=0, pin_memory=(device.type == 'cuda'))
    val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))

    model     = PointNetRegressor(in_dim=PT_DIM, dropout=0.3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=lr * 0.01)
    criterion = nn.MSELoss()

    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()
        if epoch % 10 == 0:
            print(f"    epoch {epoch:3d}/{n_epochs}  train_loss={train_loss:.4f}")

    val_preds = predict(model, val_loader, device)
    return val_preds


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    np.random.seed(42)
    torch.manual_seed(42)

    print(f"Device: {DEVICE}")
    df = load_dataset()
    n  = len(df)
    print(f"Dataset: {n} complexes")

    # ── step 1: build / load raw point clouds ────────────────────────────────
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    if FEAT_FILE.exists():
        print("Loading cached point clouds...")
        clouds = np.load(FEAT_FILE)          # (N, 1024, 11)
    else:
        print("Building point clouds (this may take a few minutes)...")
        clouds_list = []
        for i, row in df.iterrows():
            if i % 20 == 0:
                print(f"  {i}/{n}...")
            clouds_list.append(build_point_cloud(row))
        clouds = np.stack(clouds_list, axis=0).astype(np.float32)   # (N, 1024, 11)
        np.save(FEAT_FILE, clouds)
        print(f"Saved point clouds: {clouds.shape}")

    y = df['pKd'].values.astype(np.float32)
    print(f"Point clouds shape: {clouds.shape}  |  labels: {y.shape}")

    # ── step 2: 5-fold CV with PyTorch PointNet ──────────────────────────────
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(clouds), 1):
        print(f"\n=== Fold {fold}/5 ===")
        X_tr, X_te = clouds[tr_idx], clouds[te_idx]
        y_tr, y_te = y[tr_idx],      y[te_idx]

        preds = train_fold(
            X_tr, y_tr, X_te, y_te,
            n_epochs=50,
            lr=1e-3,
            weight_decay=1e-4,
            batch_size=16,
            seed=42 + fold,
            device=DEVICE,
        )

        pr, _   = pearsonr(y_te, preds)
        sr, _   = spearmanr(y_te, preds)
        rmse    = float(np.sqrt(mean_squared_error(y_te, preds)))
        mae     = float(np.mean(np.abs(y_te - preds)))

        prs.append(pr); srs.append(sr); rmses.append(rmse); maes.append(mae)
        print(f"  Fold {fold}: r={pr:.4f}  RMSE={rmse:.4f}  rho={sr:.4f}  MAE={mae:.4f}")

    metrics = {
        'pearson_r':      float(np.mean(prs)),
        'pearson_r_std':  float(np.std(prs,   ddof=1)),
        'spearman_r':     float(np.mean(srs)),
        'spearman_r_std': float(np.std(srs,   ddof=1)),
        'rmse':           float(np.mean(rmses)),
        'rmse_std':       float(np.std(rmses, ddof=1)),
        'mae':            float(np.mean(maes)),
        'mae_std':        float(np.std(maes,  ddof=1)),
    }

    save_results('PointCloud-RNA', metrics, feature_dim=PT_DIM * N_SAMPLE, y=y)


if __name__ == '__main__':
    main()
