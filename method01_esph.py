"""
Method 01: ESPH — Element-Specific Persistent Homology
Adapted from Cang & Wei, Int. J. Numer. Meth. Biomed. Eng. 2018 (doi:10.1002/cnm.2914)
for RNA-ligand binding affinity prediction.

Original paper (protein-ligand):
  - Element-specific Rips persistent homology on bipartite atom sets
  - Protein elements: {C, N, O, S} (H excluded; S rare); Ligand: {C, N, O, S, F, Cl, Br, I, P}
    → 4 × 9 = 36 element pairs (same as OPRC; confirmed in multiple Wei-lab papers)
  - Filtration: Rips complex with increasing edge length; paper finds hydrophobic
    interactions extend ~40 Å but the filtration max for feature extraction is not
    explicitly stated in publicly accessible text. We use MAX_EDGE_LEN=15 Å as a
    conservative choice that captures van der Waals (2–5 Å), H-bond (2–3.5 Å),
    electrostatic (5–12 Å), and hydrophobic (>5 Å) regimes.
  - Barcode statistics: the paper uses binned barcode representation; we compute
    6 summary statistics (sum, mean, max, min, std, count) for Betti-0 and Betti-1
    per element pair → 36 × 2 × 6 = 432D
  - Model: Gradient Boosting Trees (confirmed in paper abstract)

RNA adaptation:
  - Protein {C,N,O,S} → RNA {C,N,O,P} (phosphate backbone replaces sulfur)
  - Same 9 ligand elements: {C,N,O,S,F,Cl,Br,I,P}
  - 36 pairs maintained

Note: No public code exists for ESPH. This is a faithful reimplementation.
MAX_ATOMS=2000 cap is a computational approximation not in the original.
"""
import numpy as np
import pandas as pd
import gudhi
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import (load_dataset, parse_rna_atoms, parse_ligand_atoms,
                   ELEMENT_PAIRS, cross_validate, save_results)

FEAT_DIR = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "esph_features.npy"
MAX_EDGE_LEN = 15.0   # filtration max (Å)
MAX_ATOMS    = 2000   # cap per element type to speed up


def barcode_stats(dgm, max_filt=MAX_EDGE_LEN):
    """Extract statistics from a persistence diagram (birth, death pairs).
    Infinite-death bars (last connected component) are capped at max_filt."""
    if len(dgm) == 0:
        return np.zeros(6)
    births, deaths = dgm[:, 0], dgm[:, 1].copy()
    deaths[~np.isfinite(deaths)] = max_filt   # cap ∞ at filtration max
    lengths = deaths - births
    lengths = lengths[lengths > 0]
    if len(lengths) == 0:
        return np.zeros(6)
    return np.array([
        np.sum(lengths),
        np.mean(lengths),
        np.max(lengths),
        np.min(lengths),
        np.std(lengths),
        float(len(lengths)),
    ])


def compute_esph_features(rna_coords, lig_coords, max_edge=MAX_EDGE_LEN):
    """Compute ESPH feature vector for one complex."""
    feat = []
    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))
        if len(rna_pts) == 0 or len(lig_pts) == 0:
            feat.extend(np.zeros(12))   # dim0 (6) + dim1 (6)
            continue
        # cap atoms for speed
        if len(rna_pts) > MAX_ATOMS:
            idx = np.random.choice(len(rna_pts), MAX_ATOMS, replace=False)
            rna_pts = rna_pts[idx]
        if len(lig_pts) > MAX_ATOMS:
            idx = np.random.choice(len(lig_pts), MAX_ATOMS, replace=False)
            lig_pts = lig_pts[idx]
        pts = np.vstack([rna_pts, lig_pts])
        try:
            rips = gudhi.RipsComplex(points=pts, max_edge_length=max_edge)
            stree = rips.create_simplex_tree(max_dimension=2)
            stree.compute_persistence()
            dgm0 = np.array([[b, d] for b, d in stree.persistence_intervals_in_dimension(0)])
            dgm1 = np.array([[b, d] for b, d in stree.persistence_intervals_in_dimension(1)])
        except Exception:
            feat.extend(np.zeros(12))
            continue
        feat.extend(barcode_stats(dgm0))
        feat.extend(barcode_stats(dgm1))
    return np.array(feat)


def process_row(row):
    rna_coords = parse_rna_atoms(row['rna_pdb'])
    lig_coords = parse_ligand_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_esph_features(rna_coords, lig_coords)


def main():
    np.random.seed(42)
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached ESPH features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing ESPH features (this may take a few minutes)...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=5)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved ESPH features: {X.shape}")

    y = df['pKd'].values
    print(f"Feature matrix: {X.shape}, pKd range: {y.min():.2f}–{y.max():.2f}")

    # Handle NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def model_fn():
        return GradientBoostingRegressor(
            n_estimators=500, max_depth=5, min_samples_split=4,
            learning_rate=0.05, subsample=0.7,
            max_features='sqrt', random_state=42
        )

    metrics = cross_validate(X, y, model_fn, n_splits=5)
    save_results('ESPH', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
