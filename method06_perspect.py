"""
Method 06: PerSpect ML — Persistent Spectral Machine Learning (adapted for RNA-ligand)
Adapted from Meng & Xia, Science Advances 2021.

Features: Hodge-0/1/2 Laplacian eigenspectrum at each filtration step for 36 ES element pairs.
          Filtration: 0.5–15 Å in 0.5 Å steps (30 steps) — reduced from original 0–25 Å.
          11 spectral attributes per filtration step per element pair per Laplacian level.
          Total: 36 pairs × 30 filtration steps × 3 Laplacians × 11 attrs = 35,640D → PCA → GBT

Boundary matrix and Hodge Laplacian logic faithfully translated from:
  LP_Hodge_Laplacian_norm.m and computeVRComplex.m (Meng & Xia 2021).

Simplicial complex:
  Full (not bipartite-only) adjacency is used so that intra-RNA and intra-ligand
  edges are present at each filtration step.  This is necessary for 2-simplices
  (triangles) to form and L1/L2 to be non-trivial; a purely bipartite adjacency
  cannot contain triangles (bipartite graphs have no odd cycles).

  - B1 : signed boundary matrix, shape (n_verts, n_edges)
  - B2 : signed boundary matrix, shape (n_edges, n_tris)
  - L0 = B1 @ B1.T       (n_verts × n_verts)
  - L1 = B1.T @ B1 + B2 @ B2.T  (n_edges × n_edges)
  - L2 = B2.T @ B2       (n_tris × n_tris; no tetrahedra so upper boundary is zero)

RNA adaptation: C, N, O, P for RNA elements (no S).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
import scipy.sparse as sp
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import (load_dataset, parse_rna_atoms, parse_ligand_atoms,
                   ELEMENT_PAIRS, cross_validate, save_results)

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "perspect_features.npy"

FILT_START = 0.0
FILT_END   = 15.0
FILT_STEP  = 0.5
# 30 non-zero filtration steps: 0.5, 1.0, ..., 15.0
FILT_VALS  = np.arange(FILT_STEP, FILT_END + FILT_STEP, FILT_STEP)  # 30 values

N_ATTRS      = 11  # spectral attributes per (Laplacian, filtration step, element pair)
N_LAPLACIANS = 3   # L0, L1, L2

# Max atom counts to cap memory/runtime
RNA_CAP = 150
LIG_CAP = 60

# Simplex-count safety caps.  These control the sizes of L1 (n_edges × n_edges)
# and L2 (n_tris × n_tris) whose full eigendecomposition dominates runtime.
# EDGE_CAP=100  → L1 max 100×100 → ~12 ms eigvalsh → ~5 s per complex at 10 workers.
# Shortest edges are kept (most informative geometrically for interaction features).
EDGE_CAP  = 100
TRI_CAP   = 150


# ---------------------------------------------------------------------------
# Distance matrix
# ---------------------------------------------------------------------------

def pairwise_dists(pts):
    """Return (N, N) Euclidean distance matrix."""
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


# ---------------------------------------------------------------------------
# Vectorized simplicial complex construction
# ---------------------------------------------------------------------------

def build_vr_simplices(pts, filt):
    """
    Build 0-, 1-, and 2-simplex arrays from a point cloud at filtration distance.

    Full symmetric adjacency (intra + inter molecular edges) is used so that
    triangles can form.  Bipartite-only adjacency cannot produce triangles.

    Returns
    -------
    N        : int  — number of vertices
    edges    : int32 ndarray, shape (n_edges, 2)  — sorted pairs (i<j)
    tris     : int32 ndarray, shape (n_tris, 3)   — sorted triples (i<j<k)
    """
    N = len(pts)
    dists = pairwise_dists(pts)

    # Edges: upper-triangle entries with dist < filt
    ei, ej = np.where(np.triu(dists < filt, k=1))
    if len(ei) == 0:
        return N, np.empty((0, 2), dtype=np.int32), np.empty((0, 3), dtype=np.int32)

    edges = np.column_stack([ei, ej]).astype(np.int32)

    # Cap edges before triangle search
    if len(edges) > EDGE_CAP:
        # Keep shortest edges (most informative geometrically)
        edge_dists = dists[edges[:, 0], edges[:, 1]]
        keep = np.argsort(edge_dists)[:EDGE_CAP]
        edges = edges[keep]

    # Triangles: vectorised search using adjacency
    # For each edge (i,j), common neighbours k>j: adj[i,k] and adj[j,k]
    n_pts = N
    # Build dense bool adjacency from (possibly capped) edges
    adj = np.zeros((n_pts, n_pts), dtype=bool)
    adj[edges[:, 0], edges[:, 1]] = True
    adj[edges[:, 1], edges[:, 0]] = True

    tris = []
    for idx in range(len(edges)):
        i, j = int(edges[idx, 0]), int(edges[idx, 1])
        # Neighbours of i AND j that are > j
        common = np.where(adj[i] & adj[j])[0]
        common = common[common > j]
        for k in common:
            tris.append((i, j, int(k)))
        if len(tris) >= TRI_CAP:
            break

    if tris:
        tris_arr = np.array(tris, dtype=np.int32)
        if len(tris_arr) > TRI_CAP:
            tris_arr = tris_arr[:TRI_CAP]
    else:
        tris_arr = np.empty((0, 3), dtype=np.int32)

    return N, edges, tris_arr


# ---------------------------------------------------------------------------
# Vectorised boundary matrices
# ---------------------------------------------------------------------------

def boundary_matrix_B1(N, edges):
    """
    Signed boundary matrix B1 : vertices × edges, shape (N, n_edges).

    For edge e=[i,j] (i<j):
      B1[i, e] = (-1)^(1%2) = -1   (vertex i is at position 0, missing pos is 1)
      B1[j, e] = (-1)^(0%2) = +1   (vertex j is at position 1, missing pos is 0)

    Follows MATLAB: (-1)^mod(indiciesOfMissingElements+1, 2)
    where MATLAB 1-based index p+1 gives mod(p+1+1,2)=mod(p,2).
    """
    n_e = len(edges)
    if n_e == 0:
        return np.zeros((N, 0), dtype=np.float64)

    rows = np.empty(2 * n_e, dtype=np.int32)
    cols = np.tile(np.arange(n_e, dtype=np.int32), 2)
    vals = np.empty(2 * n_e, dtype=np.float64)

    # Edge [i,j], i<j:
    #   vertex i is at simplex position 0; the other vertex (j) is missing from
    #   face {i}: missing position in [i,j] is 1 → (-1)^1 = -1
    #   vertex j is at simplex position 1; vertex i is missing from face {j}:
    #   missing position in [i,j] is 0 → (-1)^0 = +1
    rows[:n_e] = edges[:, 0]   # vertex i
    vals[:n_e] = -1.0

    rows[n_e:] = edges[:, 1]   # vertex j
    vals[n_e:] = +1.0

    B1 = sp.coo_matrix((vals, (rows, cols)), shape=(N, n_e)).toarray()
    return B1


def boundary_matrix_B2(edges, tris):
    """
    Signed boundary matrix B2 : edges × triangles, shape (n_edges, n_tris).

    For triangle t=[i,j,k] (i<j<k), its faces are:
      [j,k] — missing vertex i (position 0) → sign (-1)^0 = +1
      [i,k] — missing vertex j (position 1) → sign (-1)^1 = -1
      [i,j] — missing vertex k (position 2) → sign (-1)^2 = +1

    We look up the column index of each face edge in `edges`.
    """
    n_e = len(edges)
    n_t = len(tris)
    if n_t == 0 or n_e == 0:
        return np.zeros((n_e, n_t), dtype=np.float64)

    # Build edge → index lookup (sorted pairs)
    edge_dict = {(int(edges[k, 0]), int(edges[k, 1])): k for k in range(n_e)}

    row_idx = []
    col_idx = []
    data    = []

    for t_idx in range(n_t):
        i, j, k = int(tris[t_idx, 0]), int(tris[t_idx, 1]), int(tris[t_idx, 2])
        # faces of triangle [i,j,k]:
        #   face 0: omit vertex at position 0 (=i) → edge [j,k], sign +1
        #   face 1: omit vertex at position 1 (=j) → edge [i,k], sign -1
        #   face 2: omit vertex at position 2 (=k) → edge [i,j], sign +1
        for (u, v), sign in [((j, k), +1.0), ((i, k), -1.0), ((i, j), +1.0)]:
            u, v = (u, v) if u < v else (v, u)
            e_idx = edge_dict.get((u, v))
            if e_idx is not None:
                row_idx.append(e_idx)
                col_idx.append(t_idx)
                data.append(sign)

    if not data:
        return np.zeros((n_e, n_t), dtype=np.float64)

    B2 = sp.coo_matrix((data, (row_idx, col_idx)), shape=(n_e, n_t)).toarray()
    return B2


# ---------------------------------------------------------------------------
# Hodge Laplacian eigenvalue computation
# ---------------------------------------------------------------------------

def compute_hodge_eigenvalues(N, edges, tris):
    """
    Compute eigenvalues of L0, L1, L2.

    L0 = B1 @ B1.T       (N × N)
    L1 = B1.T @ B1 + B2 @ B2.T  (n_edges × n_edges)
    L2 = B2.T @ B2       (n_tris × n_tris)

    Speed optimisation for L0:
      The nonzero spectrum of B1 @ B1.T (N×N) equals the nonzero spectrum of
      B1.T @ B1 (n_e×n_e).  Since n_e ≤ EDGE_CAP << N, we compute the smaller
      matrix and pad the zero eigenvalues: n_zero(L0) = N - rank(B1).
      This gives an ~11× speedup for the L0 eigenvalu step.
    """
    n_e = len(edges)
    n_t = len(tris)

    def safe_eigh(M):
        if M.shape[0] == 0:
            return np.zeros(0)
        try:
            return np.linalg.eigvalsh(M)
        except np.linalg.LinAlgError:
            return np.zeros(M.shape[0])

    if n_e == 0:
        return np.zeros(N), np.zeros(0), np.zeros(0)

    B1 = boundary_matrix_B1(N, edges)        # (N, n_e)

    # L0 via the smaller surrogate B1.T @ B1 (n_e × n_e)
    # nonzero evals are identical; we pad zeros for the null space of L0.
    ev_L0_small = safe_eigh(B1.T @ B1)      # n_e eigenvalues
    nz_L0 = ev_L0_small[ev_L0_small > 1e-6]
    n_zero_L0 = N - len(nz_L0)              # true null-space size of L0
    evals_L0 = np.concatenate([np.zeros(n_zero_L0), nz_L0])   # N eigenvalues total

    if n_t == 0:
        L1 = B1.T @ B1                       # (n_e, n_e)
        evals_L1 = safe_eigh(L1)
        return evals_L0, evals_L1, np.zeros(0)

    B2 = boundary_matrix_B2(edges, tris)     # (n_e, n_t)
    L1 = B1.T @ B1 + B2 @ B2.T              # (n_e, n_e)
    evals_L1 = safe_eigh(L1)

    L2 = B2.T @ B2                           # (n_t, n_t)
    evals_L2 = safe_eigh(L2)

    return evals_L0, evals_L1, evals_L2


# ---------------------------------------------------------------------------
# Spectral attribute extraction
# ---------------------------------------------------------------------------

def laplacian_spectral_attrs(eigenvalues):
    """11 spectral attributes from a Hodge Laplacian eigenvalue array."""
    if len(eigenvalues) == 0:
        return np.zeros(N_ATTRS)

    zero_tol   = 1e-6
    n_zero     = int(np.sum(np.abs(eigenvalues) < zero_tol))
    nonzero    = eigenvalues[np.abs(eigenvalues) >= zero_tol]
    pos_nz     = nonzero[nonzero > 0]

    emax       = float(eigenvalues.max())
    emin       = float(eigenvalues.min())
    emean      = float(eigenvalues.mean())
    estd       = float(eigenvalues.std())
    energy     = float(np.sum(np.abs(eigenvalues)))
    gen_energy = float(np.sum(eigenvalues ** 2))
    moment2    = float(np.sum(eigenvalues ** 2) / len(eigenvalues))
    wiener     = float(np.sum(1.0 / pos_nz)) if len(pos_nz) > 0 else 0.0
    span       = float(np.log1p(np.sum(np.log1p(np.abs(nonzero))))) if len(nonzero) > 0 else 0.0
    simplex_ct = float(len(eigenvalues))

    return np.array([n_zero, emax, emin, emean, estd,
                     energy, gen_energy, moment2, wiener, span, simplex_ct],
                    dtype=np.float64)


# ---------------------------------------------------------------------------
# Per-complex feature computation
# ---------------------------------------------------------------------------

def compute_perspect_features(rna_coords, lig_coords):
    """
    Compute PerSpect feature vector for one RNA-ligand complex.

    Feature layout:
      ELEMENT_PAIRS (36) × FILT_VALS (30) × N_LAPLACIANS (3) × N_ATTRS (11) = 35,640 dims.
    """
    feat = []

    for (r_elem, l_elem) in ELEMENT_PAIRS:
        rna_pts = rna_coords.get(r_elem, np.zeros((0, 3)))
        lig_pts = lig_coords.get(l_elem, np.zeros((0, 3)))

        zero_block = np.zeros(len(FILT_VALS) * N_LAPLACIANS * N_ATTRS)

        if len(rna_pts) == 0 or len(lig_pts) == 0:
            feat.extend(zero_block)
            continue

        # Cap atom counts
        if len(rna_pts) > RNA_CAP:
            idx = np.random.choice(len(rna_pts), RNA_CAP, replace=False)
            rna_pts = rna_pts[idx]
        if len(lig_pts) > LIG_CAP:
            idx = np.random.choice(len(lig_pts), LIG_CAP, replace=False)
            lig_pts = lig_pts[idx]

        pts = np.vstack([rna_pts, lig_pts])   # combined point cloud

        pair_feat = []
        for filt in FILT_VALS:
            N, edges, tris = build_vr_simplices(pts, filt)
            if len(edges) == 0:
                pair_feat.extend(np.zeros(N_LAPLACIANS * N_ATTRS))
                continue

            evals0, evals1, evals2 = compute_hodge_eigenvalues(N, edges, tris)

            pair_feat.extend(laplacian_spectral_attrs(evals0))
            pair_feat.extend(laplacian_spectral_attrs(evals1))
            pair_feat.extend(laplacian_spectral_attrs(evals2))

        feat.extend(pair_feat)

    return np.array(feat, dtype=np.float64)


def process_row(row):
    rna_coords = parse_rna_atoms(row['rna_pdb'])
    lig_coords = parse_ligand_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_perspect_features(rna_coords, lig_coords)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    np.random.seed(42)
    df = load_dataset()
    n_pairs = len(ELEMENT_PAIRS)
    n_filt  = len(FILT_VALS)
    expected_dim = n_pairs * n_filt * N_LAPLACIANS * N_ATTRS
    print(f"Dataset: {len(df)} complexes")
    print(f"Expected feature dim: {expected_dim} = "
          f"{n_pairs} pairs × {n_filt} filt steps × "
          f"{N_LAPLACIANS} Laplacians × {N_ATTRS} attrs")

    # Invalidate stale cache from old single-Laplacian implementation
    X = None
    if FEAT_FILE.exists():
        cached = np.load(FEAT_FILE)
        if cached.shape[1] == expected_dim:
            print("Loading cached PerSpect features...")
            X = cached
        else:
            print(f"Cache has dim={cached.shape[1]}, expected {expected_dim}. Recomputing...")
            FEAT_FILE.unlink()

    if X is None:
        print("Computing PerSpect ML features (parallel, 10 workers)...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=5)(
            delayed(process_row)(r) for r in rows
        )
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
    save_results('PerSpect-ML', metrics, feature_dim=X.shape[1], y=y)


if __name__ == '__main__':
    main()
