"""
Method 03: OnionNet (adapted for RNA-ligand)
Adapted from Zheng et al. ACS Omega 2019.
Features: Element-pair contact counts binned into 60 concentric shells (0.5Å each, up to 30.5Å)
RNA element types: {C, N, O, H, P, S, HAX, Du} (8 types)  [HAX=halogens, Du=other]
Ligand element types: same 8 types
64 pairs × 60 shells = 3840D → reshaped to (batch, 1, 64, 60) for 2D CNN
Model: 2D CNN matching original OnionNet architecture (3 conv + 3 dense); PyTorch
Loss: PCC-RMSE combined (alpha=0.1) matching original training objective
Optimizer: SGD(lr=0.0001, momentum=0.9)
"""
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results
from Bio.PDB import PDBParser
from rdkit import Chem

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "onionnet_features.npy"
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# OnionNet 8-element vocabulary (same for RNA and ligand, per original paper)
ELEM8    = ['C', 'N', 'O', 'H', 'P', 'S', 'HAX', 'Du']
ELEM_MAP = {'F': 'HAX', 'CL': 'HAX', 'BR': 'HAX', 'I': 'HAX',
            'Cl': 'HAX', 'Br': 'HAX'}

N_PAIRS   = 64   # 8 × 8
N_SHELLS  = 60
SHELL_START = 1.0   # Å  (first shell lower bound)
SHELL_STEP  = 0.5   # Å  (shell width) → cutoffs from 1.5 to 31.0 Å

# PCC-RMSE loss alpha (matching original default)
ALPHA = 0.1


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def sym_to_elem8(sym):
    sym = sym.strip()
    if sym.upper() in [e.upper() for e in ELEM8]:
        # return canonical form from ELEM8
        for e in ELEM8:
            if e.upper() == sym.upper():
                return e
    upper = sym.upper()
    if upper in ['CL', 'BR', 'I', 'F']:
        return 'HAX'
    if upper in ELEM_MAP:
        return ELEM_MAP[upper]
    if sym in ELEM_MAP:
        return ELEM_MAP[sym]
    if len(sym) > 0:
        return 'Du'
    return 'Du'


def parse_all_atoms(pdb_path):
    """Parse RNA PDB → list of (elem8, coord)."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('rna', pdb_path)
    atoms = []
    for atom in structure.get_atoms():
        elem = atom.element.strip().upper() if atom.element else atom.name[0]
        e8 = sym_to_elem8(elem)
        atoms.append((e8, atom.get_coord()))
    return atoms


def parse_lig_atoms(mol2_path, sdf_path):
    """Parse ligand → list of (elem8, coord); keeps H atoms as in original."""
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=False, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return []
    try:
        conf = mol.GetConformer()
    except Exception:
        return []
    atoms = []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        e8 = sym_to_elem8(sym)
        pos = conf.GetAtomPosition(atom.GetIdx())
        atoms.append((e8, np.array([pos.x, pos.y, pos.z])))
    return atoms


def compute_onionnet_features(rna_atoms, lig_atoms):
    """Compute 3840D OnionNet feature vector.

    Layout: 60 shells × 64 pairs, flattened as (N_PAIRS, N_SHELLS).ravel()
    so that reshaping to (64, 60) gives [pair_index, shell_index].
    """
    pair_idx = {(r, l): i
                for i, (r, l) in enumerate(
                    [(r, l) for r in ELEM8 for l in ELEM8])}  # 64 pairs

    counts = np.zeros((N_PAIRS, N_SHELLS), dtype=np.float32)

    if not rna_atoms or not lig_atoms:
        return counts.ravel()

    rna_e8 = [a[0] for a in rna_atoms]
    rna_c  = np.array([a[1] for a in rna_atoms])
    lig_e8 = [a[0] for a in lig_atoms]
    lig_c  = np.array([a[1] for a in lig_atoms])

    # pairwise distances: (Nr, Nl)
    diff  = rna_c[:, None, :] - lig_c[None, :, :]
    dists = np.sqrt((diff ** 2).sum(-1))

    shell_upper = SHELL_START + N_SHELLS * SHELL_STEP  # 31.0 Å

    for ri, r_e in enumerate(rna_e8):
        for li, l_e in enumerate(lig_e8):
            d = dists[ri, li]
            if d >= shell_upper:
                continue
            shell = int((d - SHELL_START) / SHELL_STEP)
            if 0 <= shell < N_SHELLS:
                pidx = pair_idx.get((r_e, l_e), -1)
                if pidx >= 0:
                    counts[pidx, shell] += 1

    return counts.ravel()   # shape (3840,)


def process_row(row):
    rna_atoms = parse_all_atoms(row['rna_pdb'])
    lig_atoms = parse_lig_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_onionnet_features(rna_atoms, lig_atoms)


# ---------------------------------------------------------------------------
# 2D CNN model — matches original OnionNet architecture
# ---------------------------------------------------------------------------
# Input to CNN: (batch, 1, 64, 60)
#
# Spatial dimension tracking (valid padding = no padding):
#   Conv2d(1→32, 4, valid):      64-4+1=61, 60-4+1=57  → (32, 61, 57)
#   MaxPool2d(2, stride=2, same):  ceil(61/2)=31, ceil(57/2)=29 → (32, 31, 29)
#   Conv2d(32→64, 4, valid):     31-4+1=28, 29-4+1=26  → (64, 28, 26)
#   MaxPool2d(2, stride=2, same):  ceil(28/2)=14, ceil(26/2)=13 → (64, 14, 13)
#   Conv2d(64→128, 4, valid):    14-4+1=11, 13-4+1=10  → (128, 11, 10)
#   MaxPool2d(2, stride=2, same):  ceil(11/2)=6, ceil(10/2)=5   → (128, 6, 5)
#   Flatten: 128 × 6 × 5 = 3840
# ---------------------------------------------------------------------------

class OnionNet2DCNN(nn.Module):
    """2D CNN matching the original OnionNet TF/Keras architecture."""

    def __init__(self, dropout: float = 0.1):
        super().__init__()

        # ---- Conv block 1 ----
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=1, padding=0)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2,
                                  ceil_mode=True)   # ceil_mode reproduces Keras 'same' pooling

        # ---- Conv block 2 ----
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=1, padding=0)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        # ---- Conv block 3 ----
        self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=1, padding=0)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        self.relu = nn.ReLU()

        # Flatten size: 128 × 6 × 5 = 3840
        flat_size = 128 * 6 * 5

        # ---- Dense block 1 (400) ----
        self.fc1 = nn.Linear(flat_size, 400)
        self.bn1 = nn.BatchNorm1d(400)
        self.drop1 = nn.Dropout(dropout)

        # ---- Dense block 2 (200) ----
        self.fc2 = nn.Linear(400, 200)
        self.bn2 = nn.BatchNorm1d(200)
        self.drop2 = nn.Dropout(dropout)

        # ---- Dense block 3 (100) ----
        self.fc3 = nn.Linear(200, 100)
        self.bn3 = nn.BatchNorm1d(100)
        self.drop3 = nn.Dropout(dropout)

        # ---- Output (1) + ReLU (matches original) ----
        self.fc_out = nn.Linear(100, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (batch, 1, 64, 60)
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = self.pool3(self.relu(self.conv3(x)))

        x = x.view(x.size(0), -1)   # flatten

        x = self.drop1(self.bn1(self.relu(self.fc1(x))))
        x = self.drop2(self.bn2(self.relu(self.fc2(x))))
        x = self.drop3(self.bn3(self.relu(self.fc3(x))))

        x = self.relu(self.fc_out(x))   # ReLU on output, matching original
        return x.squeeze(-1)


# ---------------------------------------------------------------------------
# PCC-RMSE combined loss (matches original PCC_RMSE, alpha=0.1)
# ---------------------------------------------------------------------------

def pcc_rmse_loss(pred: torch.Tensor, target: torch.Tensor,
                  alpha: float = ALPHA) -> torch.Tensor:
    """Combined loss: alpha * (1 - PCC) + (1 - alpha) * RMSE."""
    fsp = pred - pred.mean()
    fst = target - target.mean()
    dev_p = pred.std() + 1e-8
    dev_t = target.std() + 1e-8
    pcc = (fsp * fst).mean() / (dev_p * dev_t)
    rmse = torch.sqrt(torch.mean((pred - target) ** 2) + 1e-8)
    return alpha * (1.0 - pcc) + (1.0 - alpha) * rmse


# ---------------------------------------------------------------------------
# Training loop for one fold
# ---------------------------------------------------------------------------

def train_fold(X_tr, y_tr, X_te, y_te,
               n_epochs: int = 100, lr: float = 1e-4,
               batch: int = 32, dropout: float = 0.1,
               seed: int = 42, patience: int = 20) -> np.ndarray:
    """Train OnionNet 2D CNN on one fold, return test predictions."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # Scale inside fold (StandardScaler on flat 3840D, then reshape)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_scaled = scaler.transform(X_te).astype(np.float32)

    # Reshape: (N, 3840) → (N, 1, 64, 60)  [channels-first for PyTorch Conv2d]
    X_tr_t = torch.FloatTensor(X_tr_scaled.reshape(-1, 1, 64, 60)).to(DEVICE)
    y_tr_t = torch.FloatTensor(y_tr).to(DEVICE)
    X_te_t = torch.FloatTensor(X_te_scaled.reshape(-1, 1, 64, 60)).to(DEVICE)

    ds = TensorDataset(X_tr_t, y_tr_t)
    dl = DataLoader(ds, batch_size=batch, shuffle=True,
                    worker_init_fn=None, generator=torch.Generator().manual_seed(seed))

    model = OnionNet2DCNN(dropout=dropout).to(DEVICE)

    # SGD with momentum matching original: lr=0.0001, momentum=0.9, decay≈weight_decay
    optimizer = optim.SGD(model.parameters(), lr=lr,
                          momentum=0.9, weight_decay=1e-6)

    best_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for xb, yb in dl:
            optimizer.zero_grad()
            pred = model(xb)
            loss = pcc_rmse_loss(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)

        # Early stopping on training loss (no separate val split in CV fold)
        if avg_loss < best_loss - 0.01:   # delta=0.01 matching original
            best_loss = avg_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred = model(X_te_t).cpu().numpy()
    return pred


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes  |  Device: {DEVICE}")

    if FEAT_FILE.exists():
        print("Loading cached OnionNet features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing OnionNet features (parallel, 10 cores)...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=5)(
            delayed(process_row)(r) for r in rows)
        X = np.array(feats, dtype=np.float32)
        np.save(FEAT_FILE, X)
        print(f"Saved OnionNet features: {X.shape}")

    y = df['pKd'].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")   # expected (N, 3840)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []

    for fold, (tr, te) in enumerate(kf.split(X)):
        print(f"  Fold {fold + 1}/5 | train={len(tr)} test={len(te)}")
        pred = train_fold(X[tr], y[tr], X[te], y[te],
                          n_epochs=100, lr=1e-4, batch=32,
                          dropout=0.1, seed=42 + fold, patience=20)

        pr, _  = pearsonr(y[te], pred)
        sr, _  = spearmanr(y[te], pred)
        rmse_v = np.sqrt(mean_squared_error(y[te], pred))
        mae_v  = np.mean(np.abs(y[te] - pred))

        prs.append(pr); srs.append(sr)
        rmses.append(rmse_v); maes.append(mae_v)
        print(f"    r={pr:.4f}  RMSE={rmse_v:.4f}  rho={sr:.4f}")

    metrics = {
        'pearson_r':     np.mean(prs),
        'pearson_r_std': np.std(prs, ddof=1),
        'spearman_r':     np.mean(srs),
        'spearman_r_std': np.std(srs, ddof=1),
        'rmse':     np.mean(rmses),
        'rmse_std': np.std(rmses, ddof=1),
        'mae':     np.mean(maes),
        'mae_std': np.std(maes, ddof=1),
    }

    save_results('OnionNet-RNA', metrics, feature_dim=X.shape[1], y=y)


if __name__ == '__main__':
    main()
