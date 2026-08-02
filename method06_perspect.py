"""
Method 06: PerSpect ML — Persistent Spectral Machine Learning (adapted for RNA-ligand)
Adapted from Meng & Xia, Science Advances 2021.
Features: Hodge-0 Laplacian eigenspectrum at each filtration step for 36 ES element pairs
          Filtration: 0–15 Å in 0.5 Å steps (30 steps) — reduced from original 0–25 Å
          11 spectral attributes per filtration step per element pair
          Total: 36 × 30 × 11 = 11,880D → PCA → GBT
Model: GBT (40K estimators in original; 500 for small data)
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
FEAT_FILE = FEAT_DIR / "perspect_features.npy"

FILT_START = 0.0
FILT_END   = 15.0
FILT_STEP  = 0.5
FILT_VALS  = np.arange(FILT_START, FILT_END + FILT_STEP, FILT_STEP)  # 31 values


def laplacian_spectral_attrs(eigenvalues):
    """11 spectral attributes from Hodge-0 Laplacian eigenvalues."""
    if len(eigenvalues) == 0:
        return np.zeros(11)
    zero_tol = 1e-6
    n_zero = np.sum(np.abs(eigenvalues) < zero_tol)   # multiplicity of 0
    nonzero = eigenvalues[np.abs(eigenvalues) >= zero_tol]
    emax = eigenvalues.max() if len(eigenvalues) > 0 else 0.0
    emin = eigenvalues.min() if len(eigenvalues) > 0 else 0.0
    emean = eigenvalues.mean() if len(eigenvalues) > 0 else 0.0
    estd  = eigenvalues.std()  if len(eigenvalues) > 0 else 0.0
    # Graph energy = sum of |eigenvalues|
    energy = np.sum(np.abs(eigenvalues))
    # Generalized mean energy
    gen_energy = np.sum(eigenvalues ** 2) if len(eigenvalues) > 0 else 0.0
    # Second moment
    moment2 = np.sum(eigenvalues ** 2) / len(eigenvalues) if len(eigenvalues) > 0 else 0.0
    # Quasi-Wiener index ≈ sum of reciprocals of nonzero eigenvalues
    wiener = np.sum(1.0 / nonzero[nonzero > 0]) if len(nonzero[nonzero > 0]) > 0 else 0.0
    # Spanning tree number ≈ product of nonzero eigenvalues / n (simplified)
    span = np.log1p(np.sum(np.log1p(np.abs(nonzero)))) if len(nonzero) > 0 else 0.0
    # Placeholder for dim1 multiplicity (0 for graph Laplacian)
    n_zero_dim1 = 0
    return np.array([n_zero, n_zero_dim1, emax, emin, emean, estd,
                     energy, gen_energy, moment2, wiener, span])


def build_graph_laplacian(coords_a, coords_b, filt):
    """Build Hodge-0 graph Laplacian for atoms within filtration distance."""
    pts = np.vstack([coords_a, coords_b])
    n = len(pts)
    if n == 0:
        return np.zeros(0)
    # adjacency: atoms within filt distance
    diff  = pts[:, None, :] - pts[None, :, :]
    dists = np.sqrt((diff ** 2).sum(-1))
    A = (dists < filt).astype(float)
    np.fill_diagonal(A, 0)
    deg = A.sum(axis=1)
    L   = np.diag(deg) - A
    try:
        evals = np.linalg.eigvalsh(L)
        return evals
    except Exception:
        return np.zeros(0)


def compute_perspect_features(rna_coords, lig_coords):
    """Compute PerSpect feature vector."""
    feat = []
    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))
        if len(rna_pts) == 0 or len(lig_pts) == 0:
            feat.extend(np.zeros(len(FILT_VALS) * 11))
            continue
        # cap atoms
        if len(rna_pts) > 300:
            rna_pts = rna_pts[np.random.choice(len(rna_pts), 300, replace=False)]
        if len(lig_pts) > 100:
            lig_pts = lig_pts[np.random.choice(len(lig_pts), 100, replace=False)]
        for filt in FILT_VALS:
            evals = build_graph_laplacian(rna_pts, lig_pts, filt)
            feat.extend(laplacian_spectral_attrs(evals))
    return np.array(feat)


def process_row(row):
    rna_coords = parse_rna_atoms(row['rna_pdb'])
    lig_coords = parse_ligand_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_perspect_features(rna_coords, lig_coords)


def main():
    np.random.seed(42)
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")
    print(f"Expected feature dim: {len(ELEMENT_PAIRS) * len(FILT_VALS) * 11} = "
          f"{len(ELEMENT_PAIRS)} pairs × {len(FILT_VALS)} filt steps × 11 attrs")

    if FEAT_FILE.exists():
        print("Loading cached PerSpect features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing PerSpect ML features (parallel, ~2-3 min)...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=5)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved PerSpect features: {X.shape}")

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
    save_results('PerSpect-ML', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
