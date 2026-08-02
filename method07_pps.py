"""
Method 07: PPS-ML — Persistent Path-Spectral Machine Learning (adapted for RNA-ligand)
Adapted from Liu et al., JCIM 2023.
Features: k-hopping path-Laplacian eigenvalues (k=1,2) at each filtration step
          RNA elements: {C, N, O, P}; Ligand elements: {C, N, O, S, F, Cl, Br, I, P}
          36 pairs × 24 steps × 2 path orders × 5 attrs = 8,640D → PCA → GBT
Model: GBT
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import (load_dataset, parse_rna_atoms, parse_ligand_atoms,
                   ELEMENT_PAIRS, cross_validate, save_results)

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "pps_features.npy"

FILT_VALS = np.linspace(0.5, 12.0, 24)   # 24 filtration steps


def path_laplacian_k1(adj):
    """1-hop path Laplacian = standard graph Laplacian."""
    deg = adj.sum(axis=1)
    return np.diag(deg) - adj


def path_laplacian_k2(adj):
    """2-hop path Laplacian: binary adjacency for nodes reachable in exactly 2 hops."""
    A2 = adj @ adj
    np.fill_diagonal(A2, 0)
    A2 = (A2 > 0).astype(float)   # binary k-hop per original PPS-ML paper
    deg2 = A2.sum(axis=1)
    return np.diag(deg2) - A2


def path_laplacian_k3(adj):
    """3-hop path Laplacian: A_3 = A^3 (cubed adjacency ignoring diagonal)."""
    A3 = adj @ adj @ adj
    np.fill_diagonal(A3, 0)
    deg3 = A3.sum(axis=1)
    return np.diag(deg3) - A3


def spectral_attrs_5(evals):
    """5 persistent spectral attributes."""
    if len(evals) == 0:
        return np.zeros(5)
    zero_tol = 1e-6
    n_zero = float(np.sum(np.abs(evals) < zero_tol))
    nonzero = evals[np.abs(evals) >= zero_tol]
    emax = float(evals.max())
    emean = float(evals.mean())
    energy = float(np.sum(np.abs(evals)))
    return np.array([n_zero, emax, emean, energy, float(len(evals))])


def compute_pps_features(rna_coords, lig_coords):
    feat = []
    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))
        if len(rna_pts) == 0 or len(lig_pts) == 0:
            feat.extend(np.zeros(len(FILT_VALS) * 2 * 5))
            continue
        # cap atoms
        if len(rna_pts) > 200:
            rna_pts = rna_pts[np.random.choice(len(rna_pts), 200, replace=False)]
        if len(lig_pts) > 80:
            lig_pts = lig_pts[np.random.choice(len(lig_pts), 80, replace=False)]
        pts = np.vstack([rna_pts, lig_pts])
        n = len(pts)
        # pairwise distance matrix
        diff  = pts[:, None, :] - pts[None, :, :]
        dists = np.sqrt((diff ** 2).sum(-1))
        for filt in FILT_VALS:
            adj = (dists < filt).astype(float)
            np.fill_diagonal(adj, 0)
            # 1-hop
            try:
                L1 = path_laplacian_k1(adj)
                e1 = np.linalg.eigvalsh(L1)
                feat.extend(spectral_attrs_5(e1))
            except Exception:
                feat.extend(np.zeros(5))
            # 2-hop
            try:
                L2 = path_laplacian_k2(adj)
                e2 = np.linalg.eigvalsh(L2)
                feat.extend(spectral_attrs_5(e2))
            except Exception:
                feat.extend(np.zeros(5))
    return np.array(feat)


def process_row(row):
    rna_coords = parse_rna_atoms(row['rna_pdb'])
    lig_coords = parse_ligand_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_pps_features(rna_coords, lig_coords)


def main():
    np.random.seed(42)
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached PPS features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing PPS-ML features...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=5)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved PPS features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")

    n_comp = min(100, X.shape[0] - 1)

    def preprocessor_fn():
        from sklearn.pipeline import Pipeline
        return Pipeline([('scaler', StandardScaler()),
                         ('pca', PCA(n_components=n_comp, random_state=42))])

    def model_fn():
        return GradientBoostingRegressor(
            n_estimators=500, max_depth=6, min_samples_split=2,
            learning_rate=0.005, subsample=0.7,
            max_features='sqrt', random_state=42
        )

    metrics = cross_validate(X, y, model_fn, n_splits=5, preprocessor_fn=preprocessor_fn)
    save_results('PPS-ML', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
