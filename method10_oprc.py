"""
Method 10: OPRC-GBT — Ollivier-Persistent Ricci Curvature (adapted for RNA-ligand)
Adapted from Wee & Xia, JCIM 2021.
Features: Ollivier-Ricci curvature on 36 element-specific bipartite graphs
          Filtration 1–12 Å in 0.5 Å steps (24 steps)
          True ORC via Earth Mover Distance (LP with scipy HiGHS solver)
          α-lazy random walk: α=0.5 on self, (1-α)/deg on each neighbor
          6 statistics of ORC values per filtration step per element pair
          36 × 24 × 6 = 5184D → PCA → GBT
Model: GBT
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import linprog
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import (load_dataset, parse_rna_atoms, parse_ligand_atoms,
                   ELEMENT_PAIRS, cross_validate, save_results)

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "oprc_features.npy"

FILT_VALS = np.arange(1.0, 13.0, 0.5)   # 24 steps, 1–12 Å
ALPHA     = 0.5                           # lazy random walk parameter


def wasserstein_1_lp(m1, m2, cost_matrix):
    """Wasserstein-1 (Earth Mover Distance) via scipy HiGHS LP solver.
    m1: shape (n1,) probability distribution (sums to 1)
    m2: shape (n2,) probability distribution (sums to 1)
    cost_matrix: shape (n1, n2) transport costs
    """
    n1, n2 = len(m1), len(m2)
    c = cost_matrix.ravel()
    # Row constraints: T[i,:] = m1[i]
    # Col constraints: T[:,j] = m2[j]
    A_eq = np.zeros((n1 + n2, n1 * n2))
    for i in range(n1):
        A_eq[i, i * n2:(i + 1) * n2] = 1.0
    for j in range(n2):
        A_eq[n1 + j, j::n2] = 1.0
    b_eq = np.concatenate([m1, m2])
    result = linprog(c, A_eq=A_eq, b_eq=b_eq,
                     bounds=[(0, None)] * (n1 * n2),
                     method='highs', options={'disp': False})
    return float(result.fun) if result.success else 0.0



def compute_orc_for_graph(pts_a, pts_b, filt):
    """Compute true Ollivier-Ricci curvatures for RNA-ligand bipartite graph."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return np.zeros(0)
    na, nb = len(pts_a), len(pts_b)
    # cap atoms for speed
    if na > 100:
        idx = np.random.choice(na, 100, replace=False)
        pts_a = pts_a[idx]
        na = 100
    if nb > 60:
        idx = np.random.choice(nb, 60, replace=False)
        pts_b = pts_b[idx]
        nb = 60

    # All coords stacked: [0..na-1] = RNA, [na..na+nb-1] = ligand
    all_pts = np.vstack([pts_a, pts_b])
    n = na + nb

    # Pairwise distances
    diff  = all_pts[:, None, :] - all_pts[None, :, :]
    dists = np.sqrt((diff ** 2).sum(-1))

    # Bipartite adjacency at this filtration
    adj_r = {i: [] for i in range(na)}   # RNA i → list of LIG indices (na+j)
    adj_l = {j: [] for j in range(nb)}   # LIG j → list of RNA indices (i)
    for i in range(na):
        for j in range(nb):
            if dists[i, na + j] < filt:
                adj_r[i].append(na + j)
                adj_l[j].append(i)

    orcs = []
    for i in range(na):
        if len(adj_r[i]) == 0:
            continue
        for lj_abs in adj_r[i]:
            j = lj_abs - na
            d_ij = dists[i, lj_abs]
            if d_ij < 1e-10:
                orcs.append(1.0)
                continue

            # m_i: α on node i itself, (1-α)/deg(i) on each ligand neighbor
            support_i = [i] + list(adj_r[i])          # RNA node + its LIG neighbors
            weights_i = np.zeros(len(support_i))
            weights_i[0] = ALPHA
            if len(adj_r[i]) > 0:
                weights_i[1:] = (1.0 - ALPHA) / len(adj_r[i])

            # m_lj: α on node lj itself, (1-α)/deg(lj) on each RNA neighbor
            support_j = [lj_abs] + list(adj_l[j])     # LIG node + its RNA neighbors
            weights_j = np.zeros(len(support_j))
            weights_j[0] = ALPHA
            if len(adj_l[j]) > 0:
                weights_j[1:] = (1.0 - ALPHA) / len(adj_l[j])

            # Cost matrix: pairwise distances between supports
            si  = np.array(support_i)
            sj  = np.array(support_j)
            cost = dists[np.ix_(si, sj)]

            w1 = wasserstein_1_lp(weights_i, weights_j, cost)
            kappa = 1.0 - w1 / d_ij
            orcs.append(kappa)

    return np.array(orcs) if orcs else np.zeros(0)


def orc_stats(orcs):
    """6 statistics of ORC distribution."""
    if len(orcs) == 0:
        return np.zeros(6)
    return np.array([
        np.sum(orcs),
        np.mean(orcs),
        np.max(orcs),
        np.min(orcs),
        np.std(orcs),
        float(len(orcs)),
    ])


def compute_oprc_features(rna_coords, lig_coords):
    feat = []
    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))
        if len(rna_pts) == 0 or len(lig_pts) == 0:
            feat.extend(np.zeros(len(FILT_VALS) * 6))
            continue
        for filt in FILT_VALS:
            orcs = compute_orc_for_graph(rna_pts, lig_pts, filt)
            feat.extend(orc_stats(orcs))
    return np.array(feat)


def process_row(row):
    np.random.seed(42)  # reproducible atom capping
    rna_coords = parse_rna_atoms(row['rna_pdb'])
    lig_coords = parse_ligand_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_oprc_features(rna_coords, lig_coords)


def main():
    np.random.seed(42)
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached OPRC features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing true ORC features (LP per edge, parallel)...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=8, verbose=5)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved OPRC features: {X.shape}")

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
    save_results('OPRC-GBT', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
