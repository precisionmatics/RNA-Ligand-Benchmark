"""
Method 02: IMCP-SF — Intermolecular Contact Profile Scoring Function
Adapted from Cai et al., Comput. Struct. Biotechnol. J. 2022 for RNA-ligand affinity.
Paper (PMC8902473): "profiles of intermolecular contacts (IMCPs) as descriptors."
  - 36 RNA–ligand element pairs: 4 RNA elements {C,N,O,S} × 9 ligand {C,N,O,F,P,S,Cl,Br,I}
  - For each pair: count of contacts + average distance within a cutoff
  - Paper explores cutoffs 4.5, 6, 8, 10, 12, 15, 18, 21, 24, 27, 30, 30.5 Å
    and selects 18 Å as the optimal single-cutoff model.
  - Our adaptation: 36 × 1 × 2 = 72D (count + avg_dist at 18 Å cutoff)
  - Previous incorrect implementation used [4,6,8,12] multi-cutoff (288D);
    corrected to match paper's single optimal cutoff of 18 Å.
Model: Random Forest (300–700 trees in paper; we use 500)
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
CUTOFF = 18.0   # Å — paper's optimal single-cutoff (explored 4.5–30.5 Å, selected 18)


def compute_imcp_features(rna_coords, lig_coords):
    """72D: count + avg_distance for each of 36 element pairs at the 18 Å cutoff.
    Paper: "count n_x-y and average distance d_x-y of intermolecular contacts."
    The optimal distance threshold of 18 Å is used (paper Table S1 analysis).
    """
    feat = []
    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))
        if len(rna_pts) == 0 or len(lig_pts) == 0:
            feat.extend([0.0, 0.0])
            continue
        # pairwise distances
        diff  = rna_pts[:, None, :] - lig_pts[None, :, :]
        dists = np.sqrt((diff ** 2).sum(-1)).ravel()
        mask  = dists < CUTOFF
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
        print("Computing IMCP features (72D: 36 pairs × 18Å cutoff × count+avg_dist)...")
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
