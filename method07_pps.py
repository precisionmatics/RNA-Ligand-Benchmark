"""
Method 07: PPS-ML — Persistent Path-Spectral Machine Learning (adapted for RNA-ligand)
Adapted from Liu et al., JCIM 2023 (euclid2016.py).

Algorithm (faithful to original):
  For each of the 36 RNA×Ligand element pairs:
    Build a bipartite point cloud (RNA atoms labeled 1, ligand atoms labeled 2).
    Construct cross-type Euclidean distance matrix (same-type distance = INF).
    For each of 100 filtration steps t = 0.1, 0.2, ..., 10.0 Å:
      Build adjacency graph: edge (i,j) exists iff cross-type distance ≤ t.
      Run Dijkstra on the hop-count graph to get shortest-path (in hops) distances.
      For k = 1, 2, 3:
        Build k-hop path Laplacian: L[i,j] = -1 if path_dist(i,j) == k exactly, 0 otherwise;
                                    L[i,i] = number of j with path_dist(i,j) == k.
        Extract non-zero eigenvalues; compute median and mean of those values.
  Feature vector: 36 pairs × 100 steps × 3 hops × 2 attrs = 21,600D → PCA → GBT

RNA elements: {C, N, O, P}; Ligand elements: {C, N, O, S, F, Cl, Br, I, P}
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

# Filtration: max_filtration=10, step=0.1 → 100 steps (matching original euclid2016.py)
MAX_FILTRATION = 10.0
FILT_STEP      = 0.1
N_FILT         = int(MAX_FILTRATION / FILT_STEP)          # 100
FILT_VALS      = [(i + 1) * FILT_STEP for i in range(N_FILT)]  # 0.1, 0.2, ..., 10.0

INF = 1000.0   # sentinel for "not connected" (matches original)


# ---------------------------------------------------------------------------
# Core path-spectral functions (faithful to euclid2016.py)
# ---------------------------------------------------------------------------

def _euclid_cross_dist_matrix(rna_pts, lig_pts):
    """
    Build cross-type Euclidean distance matrix for a bipartite point cloud.

    Rows/cols 0..n_rna-1  → RNA atoms (type 1)
    Rows/cols n_rna..end  → Ligand atoms (type 2)

    Same-type pairs get distance INF (so they are never connected in the graph).
    Cross-type pairs get true Euclidean distance.
    Diagonal is 0.
    """
    n_r = len(rna_pts)
    n_l = len(lig_pts)
    n   = n_r + n_l
    mat = np.full((n, n), INF)
    np.fill_diagonal(mat, 0.0)
    # cross-type block: RNA rows × Ligand cols (upper-right and lower-left)
    for i in range(n_r):
        for j in range(n_l):
            d = float(np.sqrt(np.sum((rna_pts[i] - lig_pts[j]) ** 2)))
            mat[i, n_r + j]     = d
            mat[n_r + j, i]     = d
    return mat


def _build_adjacency(dist_mat, filtration):
    """
    From the cross-type distance matrix, build a hop-count adjacency matrix.

    adjacency[i][j] = 1   if cross-type dist ≤ filtration   (edge exists)
    adjacency[i][j] = INF otherwise                          (no edge)
    Diagonal = 0.

    This matches get_incidence_matrix in the original, where connected entries
    are set to 1 and unconnected entries remain at 1000.
    """
    n   = dist_mat.shape[0]
    adj = np.full((n, n), INF)
    np.fill_diagonal(adj, 0.0)
    mask = (dist_mat <= filtration) & (dist_mat > 0.0)
    adj[mask] = 1.0
    return adj


def _dijkstra_hops(start, adj, k):
    """
    Dijkstra from `start` using hop-count edge weights (1 per edge, INF if no edge).
    Stops relaxing nodes as soon as the closest unvisited node has distance > k
    (sets remaining to INF, matching original behaviour).

    Returns distance vector of length n.
    """
    n   = adj.shape[0]
    dis = adj[start].copy()   # initial tentative distances from start
    passed  = [start]
    nopass  = [x for x in range(n) if x != start]

    while nopass:
        # find the unvisited node with smallest tentative distance
        idx = nopass[0]
        for i in nopass:
            if dis[i] < dis[idx]:
                idx = i
        if dis[idx] > k:
            # all remaining nodes are unreachable within k hops
            for i in nopass:
                dis[i] = INF
            break
        nopass.remove(idx)
        passed.append(idx)
        # relax neighbours
        for i in nopass:
            if dis[idx] + adj[idx][i] < dis[i]:
                dis[i] = dis[idx] + adj[idx][i]

    return dis


def _path_dist_matrix(adj, k):
    """
    Full all-pairs shortest-path matrix (hop-count), capped at k.
    Matches get_path_dis_matrix in the original.
    """
    n   = adj.shape[0]
    mat = np.zeros((n, n))
    for i in range(n):
        dis = _dijkstra_hops(i, adj, k)
        for j in range(i + 1, n):
            mat[i][j] = dis[j]
            mat[j][i] = mat[i][j]
    return mat


def _path_laplacian(path_mat, k):
    """
    k-hop path Laplacian.

    L[i][j] = -1  if path_dist(i,j) == k  (exactly k hops)
    L[i][i] = number of j with path_dist(i,j) == k
    All other off-diagonal entries = 0.

    Matches get_laplacian_matrix in the original.
    """
    n   = path_mat.shape[0]
    lap = np.zeros((n, n))
    for i in range(n):
        count = 0
        for j in range(n):
            if path_mat[i][j] == k:
                lap[i][j] = -1
                count     += 1
        lap[i][i] = count
    return lap


def _nonzero_eigenvalues(lap):
    """
    Compute eigenvalues of a symmetric matrix; return list of eigenvalues > 1e-9.
    Matches get_eigenvalue in the original.
    """
    vals = np.linalg.eigvalsh(lap)
    return [round(float(v), 5) for v in vals if v > 1e-9]


def _safe_median(ls):
    if len(ls) == 0:
        return 0.0
    return float(np.median(ls))


def _safe_mean(ls):
    if len(ls) == 0:
        return 0.0
    return float(np.mean(ls))


# ---------------------------------------------------------------------------
# Per-complex feature extraction
# ---------------------------------------------------------------------------

def compute_pps_features(rna_coords, lig_coords):
    """
    Compute the 21,600-D PPS-ML feature vector for one RNA-ligand complex.

    Layout (matches original):
      outer loop:  36 element pairs  (RNA_elem × Lig_elem)
      middle loop: 100 filtration steps
      inner loop:  hop k = 1, 2, 3
      per (pair, step, hop): [median_nonzero, mean_nonzero]  → 2 values

    Total: 36 × 100 × 3 × 2 = 21,600
    """
    # storage: hop1, hop2, hop3 each hold 36×100 lists of nonzero eigenvalues
    hop_lists = [[], [], []]   # index 0→k=1, 1→k=2, 2→k=3

    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))

        # If either side is empty, push empty lists for all filtration × hops
        if len(rna_pts) == 0 or len(lig_pts) == 0:
            for _ in range(N_FILT):
                for h in range(3):
                    hop_lists[h].append([])
            continue

        # Cap atom counts to keep runtime tractable (same spirit as original
        # which relied on small PDB-bind pockets; RNA pockets can be larger)
        if len(rna_pts) > 150:
            rna_pts = rna_pts[np.random.choice(len(rna_pts), 150, replace=False)]
        if len(lig_pts) > 60:
            lig_pts = lig_pts[np.random.choice(len(lig_pts), 60, replace=False)]

        # Cross-type Euclidean distance matrix (same-type = INF)
        dist_mat = _euclid_cross_dist_matrix(rna_pts, lig_pts)

        for filt in FILT_VALS:
            # Adjacency graph for this filtration threshold
            adj = _build_adjacency(dist_mat, filt)

            # Compute all-pairs shortest-path (hop-count) up to k=3
            # We need the path_matrix up to k=3; run Dijkstra with k=3
            path_mat = _path_dist_matrix(adj, k=3)

            for ki, k in enumerate([1, 2, 3]):
                lap    = _path_laplacian(path_mat, k)
                nz     = _nonzero_eigenvalues(lap)
                hop_lists[ki].append(nz)

    # Convert to (median, mean) feature vector: 36×100×3 entries × 2 attrs
    feat = []
    for ki in range(3):                     # hop k=1,2,3
        for idx in range(36 * N_FILT):      # 36 pairs × 100 filtration steps
            nz = hop_lists[ki][idx]
            feat.append(_safe_median(nz))
            feat.append(_safe_mean(nz))

    return np.array(feat, dtype=np.float32)   # 21,600-D


def process_row(row):
    rna_coords = parse_rna_atoms(row['rna_pdb'])
    lig_coords = parse_ligand_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_pps_features(rna_coords, lig_coords)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    np.random.seed(42)
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")
    print(f"Filtration: {N_FILT} steps  ({FILT_STEP} – {MAX_FILTRATION} Å)")
    print(f"Expected feature dim: 36 × {N_FILT} × 3 hops × 2 attrs = "
          f"{36 * N_FILT * 3 * 2}")

    if FEAT_FILE.exists():
        print("Loading cached PPS features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing PPS-ML features (Dijkstra path-Laplacian)...")
        rows  = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=5)(
            delayed(process_row)(r) for r in rows
        )
        X = np.array(feats)
        FEAT_DIR.mkdir(parents=True, exist_ok=True)
        np.save(FEAT_FILE, X)
        print(f"Saved PPS features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")

    # PCA applied inside each CV fold (no leakage)
    n_comp = min(100, X.shape[0] - 1, X.shape[1])

    def preprocessor_fn():
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ('scaler', StandardScaler()),
            ('pca',    PCA(n_components=n_comp, random_state=42)),
        ])

    def model_fn():
        return GradientBoostingRegressor(
            n_estimators=500,
            max_depth=6,
            min_samples_split=2,
            learning_rate=0.005,
            subsample=0.7,
            max_features='sqrt',
            random_state=42,
        )

    metrics = cross_validate(X, y, model_fn, n_splits=5,
                             preprocessor_fn=preprocessor_fn)
    save_results('PPS-ML', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
