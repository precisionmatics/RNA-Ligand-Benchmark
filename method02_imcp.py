"""
Method 02: IMCP-SF — Intermolecular Contact Profile Scoring Function
Adapted from 2022 paper for RNA-ligand binding affinity prediction.
Features: For each of 36 RNA–ligand element pairs × 4 distance thresholds (4,6,8,12 Å):
  - count of contacts within threshold
  - average distance of contacts
= 36 × 4 × 2 = 288D feature vector
Model: Random Forest
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import (load_dataset, parse_rna_atoms, parse_ligand_atoms,
                   ELEMENT_PAIRS, cross_validate, save_results)

FEAT_DIR   = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE  = FEAT_DIR / "imcp_features.npy"
CUTOFFS    = [4.0, 6.0, 8.0, 12.0]   # multi-threshold per original IMCP-SF


def compute_imcp_features(rna_coords, lig_coords):
    """288D: count + avg_distance for each of 36 element pairs × 4 distance thresholds."""
    feat = []
    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))
        if len(rna_pts) == 0 or len(lig_pts) == 0:
            feat.extend([0.0, 0.0] * len(CUTOFFS))
            continue
        # pairwise distances
        diff  = rna_pts[:, None, :] - lig_pts[None, :, :]
        dists = np.sqrt((diff ** 2).sum(-1)).ravel()
        for cutoff in CUTOFFS:
            mask  = dists < cutoff
            count = mask.sum()
            avg_d = dists[mask].mean() if count > 0 else 0.0
            feat.append(float(count))
            feat.append(float(avg_d))
    return np.array(feat)


def process_row(row):
    rna_coords = parse_rna_atoms(row['rna_pdb'])
    lig_coords = parse_ligand_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_imcp_features(rna_coords, lig_coords)


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached IMCP features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing IMCP features...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=2)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved IMCP features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")

    def model_fn():
        return RandomForestRegressor(
            n_estimators=500, max_depth=None,
            min_samples_split=4, max_features='sqrt',
            random_state=42, n_jobs=4
        )

    metrics = cross_validate(X, y, model_fn, n_splits=5)
    save_results('IMCP-SF', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
