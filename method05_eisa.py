"""
Method 05: EISA-Score — Element Interactive Surface Area (adapted for RNA-ligand)
Adapted from Rana & Nguyen, JCIM 2022.
Features: Kernel-based molecular surface areas for 40 RNA–ligand element pairs
          (RNA: 4 types × Ligand: 10 types = 40 pairs)
          Two kernel types: Exponential and Lorentz
          4 isovalue parameters each → 6 stats (sum, mean, median, max, min, std)
          Global surface: 40 × 2 kernels × 4 isovalues × 6 stats = 1920D
          (simplified: 40 × 6 stats = 240D per kernel)
Model: GBT
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import (load_dataset, parse_rna_atoms, parse_ligand_atoms,
                   ELEMENT_PAIRS, cross_validate, save_results)

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "eisa_features.npy"

CUTOFF = 12.0   # Å interaction cutoff
# Kernel width parameters (isovalues, as in EISA-Score paper)
EXP_KAPPAS   = [0.5, 1.0, 2.0, 4.0]   # η for exponential kernel
LORZ_KAPPAS  = [0.5, 1.0, 2.0, 4.0]   # κ for Lorentz kernel


def exponential_kernel(d, eta):
    """Gaussian RBF kernel: exp(-η·d²) as defined in EISA-Score paper."""
    return np.exp(-eta * d ** 2)


def lorentz_kernel(d, kappa):
    """Lorentz kernel: 1 / (1 + (d/κ)^2)"""
    return 1.0 / (1.0 + (d / kappa) ** 2)


def surface_stats(vals):
    """6 statistics from kernel values."""
    if len(vals) == 0:
        return np.zeros(6)
    return np.array([
        np.sum(vals),
        np.mean(vals),
        np.median(vals),
        np.max(vals),
        np.min(vals),
        np.std(vals),
    ])


def compute_eisa_features(rna_coords, lig_coords):
    """Compute EISA feature vector."""
    feat = []
    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))
        if len(rna_pts) == 0 or len(lig_pts) == 0:
            # zeros for each kernel × isovalue × 6 stats = 2 × 4 × 6 = 48
            feat.extend(np.zeros(48))
            continue
        # pairwise distances within cutoff
        diff  = rna_pts[:, None, :] - lig_pts[None, :, :]
        dists = np.sqrt((diff ** 2).sum(-1)).ravel()
        dists = dists[dists < CUTOFF]
        if len(dists) == 0:
            feat.extend(np.zeros(48))
            continue
        # exponential kernels
        for eta in EXP_KAPPAS:
            vals = exponential_kernel(dists, eta)
            feat.extend(surface_stats(vals))
        # Lorentz kernels
        for kappa in LORZ_KAPPAS:
            vals = lorentz_kernel(dists, kappa)
            feat.extend(surface_stats(vals))
    return np.array(feat)


def process_row(row):
    rna_coords = parse_rna_atoms(row['rna_pdb'])
    lig_coords = parse_ligand_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_eisa_features(rna_coords, lig_coords)


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached EISA features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing EISA features...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=2)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved EISA features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")

    def model_fn():
        return GradientBoostingRegressor(
            n_estimators=1000, max_depth=7, min_samples_split=3,
            learning_rate=0.01, subsample=0.3,
            max_features='sqrt', random_state=42
        )

    metrics = cross_validate(X, y, model_fn, n_splits=5)
    save_results('EISA-Score-RNA', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
