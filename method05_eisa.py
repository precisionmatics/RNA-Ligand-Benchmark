"""
Method 05: EISA-Score — Element Interactive Surface Area (adapted for RNA-ligand)
Adapted from Rana & Nguyen, JCIM 2022.

Features: 3D volumetric isosurface area features for 40 RNA–ligand element pairs
          RNA elements: ['C', 'N', 'O', 'P']  (4 types, S→P substitution)
          Ligand elements: ['H', 'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I'] (10 types)
          40 element pairs × 15 isovalues → 6 statistics = 240D feature vector
Model: GBT
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist
from sklearn.ensemble import GradientBoostingRegressor
from joblib import Parallel, delayed
import sys

sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, parse_rna_atoms, cross_validate, save_results

# ── paths ──────────────────────────────────────────────────────────────────────
FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "eisa_features.npy"

# ── EISA-Score parameters (identical to original) ──────────────────────────────
KERNEL_TYPE  = 'exponential'
KERNEL_TAU   = 1.0
KERNEL_POWER = 2.0
CUTOFF       = 12.0          # Å — interaction zone cutoff
MESH_SIZE    = 0.5           # Å — grid spacing h
BUFFER       = 2.0           # Å — grid boundary padding
ISOVALUE_LIST = np.arange(0.05, 0.80, 0.05)   # 15 isovalue thresholds
NUM_STATS     = 6            # sum, mean, median, std, max, min

# ── element definitions (original EISA-Score, protein→RNA substitution) ────────
RNA_ATOM_TYPES    = ['C', 'N', 'O', 'P']   # protein had ['C','N','O','S']
LIGAND_ATOM_TYPES = ['H', 'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']

# vdW radii table (same as original EISA-Score, P added for RNA)
ATOM_RADII = {
    'H':  1.20,
    'C':  1.70,
    'N':  1.55,
    'O':  1.52,
    'S':  1.80,
    'P':  1.80,
    'F':  1.80,
    'Cl': 1.47,
    'Br': 1.75,
    'I':  1.98,
}

NUM_FEATURES = len(RNA_ATOM_TYPES) * len(LIGAND_ATOM_TYPES) * NUM_STATS  # 240


# ── kernel ─────────────────────────────────────────────────────────────────────

def exponential_kernel(distances, eta):
    """exp(-(d/eta)^power) — vectorised, matches original EISA-Score."""
    return np.exp(-(distances / eta) ** KERNEL_POWER)


# ── 3-D density field ──────────────────────────────────────────────────────────

def build_density_field(ei_xyz, x, y, z, eta):
    """
    Compute density rho[i,j,k] = sum_a kernel(|grid_point - atom_a|)
    for all atoms in ei_xyz on the mesh defined by x, y, z arrays.

    Uses vectorised numpy (no numba required for n=143 complexes).
    """
    nx, ny, nz = len(x), len(y), len(z)

    # Build (nx*ny*nz, 3) grid-point matrix
    gx, gy, gz = np.meshgrid(x, y, z, indexing='ij')   # each (nx,ny,nz)
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (N_grid, 3)

    # Distances from every grid point to every atom: (N_grid, N_atoms)
    d = cdist(grid, ei_xyz, metric='euclidean')

    # Sum kernel contributions
    rho = exponential_kernel(d, eta).sum(axis=1)        # (N_grid,)
    return rho.reshape(nx, ny, nz)


# ── isosurface area (pure numpy, mirrors numba_utils_methods logic) ────────────

def normal_vector_components(h, f):
    """
    Central-difference gradients of f on the interior grid (ix 1..nx-2 etc.).
    Returns N_x, N_y, N_z each of shape (nx-2, ny-2, nz-2).
    Mirrors nmb.normal_vector_components from the original code.
    """
    # slices: f[2:,1:-1,1:-1] is f[i+1,j,k] for i in 1..nx-2
    N_x = (f[2:, 1:-1, 1:-1] - f[:-2, 1:-1, 1:-1]) / (2 * h)
    N_y = (f[1:-1, 2:, 1:-1] - f[1:-1, :-2, 1:-1]) / (2 * h)
    N_z = (f[1:-1, 1:-1, 2:] - f[1:-1, 1:-1, :-2]) / (2 * h)
    return N_x, N_y, N_z


def surface_area(nx, ny, nz, N_x, N_y, N_z, h, f, isovalue):
    """
    Compute isosurface area via the zero-crossing / normal-projection method.
    Mirrors nmb.surface_area from the original code (pure numpy).

    The original iterates i in range(nx-3), j in range(ny-3), k in range(nz-3),
    which corresponds to interior indices 0..nx-4 of the (nx-2, ny-2, nz-2) arrays
    N_x/N_y/N_z, and indices 0..nx-3 of f (since f index i corresponds to
    original mesh index i).

    Note: N_x etc. have shape (nx-2, ny-2, nz-2) and are indexed as N_x[i,j,k]
    for i in 0..nx-3, j in 0..ny-3, k in 0..nz-3  (i.e. up to index nx-4
    within that array, because the loop uses i and i+1).
    """
    area = 0.0

    # f interior block: indices 0..nx-3 for i (loop range(nx-3))
    # N_x interior indices: same 0..nx-4 for i (loop has i and i+1)
    # We need to avoid out-of-bounds in N_x[i+1,...] so i <= nx-4, i.e. range(nx-3)
    # Same for j,k.  The original loop is range(nx-3) exactly.

    fi   = f          # shape (nx, ny, nz)   — original grid indexing
    # N arrays are (nx-2, ny-2, nz-2); in original they're indexed as N_x[i,j,k]
    # where i starts at 0 (corresponding to original mesh i=1 → interior index 0)

    # Loop via numpy slicing:
    # i in range(nx-3), j in range(ny-3), k in range(nz-3)

    # ── x-direction zero crossings ──
    # condition: fi[i+1,j,k]*fi[i,j,k] <= 0  AND  fi[i+1,j,k]*fi[i-1,j,k] < 0
    # We need i >= 1 (for fi[i-1,...]) and i+1 <= nx-1 → i in 1..nx-2 → range(1, nx-2)
    # But original starts at i=0: fi[i-1,...] = fi[-1,...] (wrap-around) at i=0.
    # To match original exactly we iterate range(nx-3) which starts at 0.
    # At i=0, fi[i-1,...] = fi[-1,...] in Python (last element).  This is what
    # the original numba code does (no boundary guard there either).

    i_idx = np.arange(nx - 3)
    j_idx = np.arange(ny - 3)
    k_idx = np.arange(nz - 3)
    ii, jj, kk = np.meshgrid(i_idx, j_idx, k_idx, indexing='ij')
    ii = ii.ravel(); jj = jj.ravel(); kk = kk.ravel()

    # ── x contribution ──
    cond_x = ((fi[ii+1, jj, kk] * fi[ii, jj, kk] <= 0) &
               (fi[ii+1, jj, kk] * fi[ii-1, jj, kk] < 0))
    No_x = np.zeros(len(ii))
    sel = np.where(cond_x)[0]
    if len(sel):
        si, sj, sk = ii[sel], jj[sel], kk[sel]
        denom = fi[si+1, sj, sk] - fi[si, sj, sk]
        safe  = denom != 0
        factor = np.where(safe, (isovalue - fi[si, sj, sk]) / np.where(safe, denom, 1.0), 0.0)
        no1 = factor * (N_x[si+1, sj, sk] - N_x[si, sj, sk]) + N_x[si, sj, sk]
        no2 = factor * (N_y[si+1, sj, sk] - N_y[si, sj, sk]) + N_y[si, sj, sk]
        no3 = factor * (N_z[si+1, sj, sk] - N_z[si, sj, sk]) + N_z[si, sj, sk]
        norm = np.sqrt(no1**2 + no2**2 + no3**2)
        No_x[sel] = np.where(norm != 0, no1 / np.where(norm != 0, norm, 1.0), 0.0)

    # ── y contribution ──
    cond_y = ((fi[ii, jj+1, kk] * fi[ii, jj, kk] <= 0) &
               (fi[ii, jj+1, kk] * fi[ii, jj-1, kk] < 0))
    No_y = np.zeros(len(ii))
    sel = np.where(cond_y)[0]
    if len(sel):
        si, sj, sk = ii[sel], jj[sel], kk[sel]
        denom = fi[si, sj+1, sk] - fi[si, sj, sk]
        safe  = denom != 0
        factor = np.where(safe, (isovalue - fi[si, sj, sk]) / np.where(safe, denom, 1.0), 0.0)
        no1 = factor * (N_x[si, sj+1, sk] - N_x[si, sj, sk]) + N_x[si, sj, sk]
        no2 = factor * (N_y[si, sj+1, sk] - N_y[si, sj, sk]) + N_y[si, sj, sk]
        no3 = factor * (N_z[si, sj+1, sk] - N_z[si, sj, sk]) + N_z[si, sj, sk]
        norm = np.sqrt(no1**2 + no2**2 + no3**2)
        No_y[sel] = np.where(norm != 0, no2 / np.where(norm != 0, norm, 1.0), 0.0)

    # ── z contribution ──
    cond_z = ((fi[ii, jj, kk+1] * fi[ii, jj, kk] <= 0) &
               (fi[ii, jj, kk+1] * fi[ii, jj, kk-1] < 0))
    No_z = np.zeros(len(ii))
    sel = np.where(cond_z)[0]
    if len(sel):
        si, sj, sk = ii[sel], jj[sel], kk[sel]
        denom = fi[si, sj, sk+1] - fi[si, sj, sk]
        safe  = denom != 0
        factor = np.where(safe, (isovalue - fi[si, sj, sk]) / np.where(safe, denom, 1.0), 0.0)
        no1 = factor * (N_x[si, sj, sk+1] - N_x[si, sj, sk]) + N_x[si, sj, sk]
        no2 = factor * (N_y[si, sj, sk+1] - N_y[si, sj, sk]) + N_y[si, sj, sk]
        no3 = factor * (N_z[si, sj, sk+1] - N_z[si, sj, sk]) + N_z[si, sj, sk]
        norm = np.sqrt(no1**2 + no2**2 + no3**2)
        No_z[sel] = np.where(norm != 0, no3 / np.where(norm != 0, norm, 1.0), 0.0)

    area = np.sum((np.abs(No_x) + np.abs(No_y) + np.abs(No_z)) * h**2)
    return float(area)


# ── per-pair volumetric feature ────────────────────────────────────────────────

def pair_isovalue_features(l_xyz, p_xyz, ligand_vdW, rna_vdW):
    """
    For one (ligand-element, rna-element) pair:
      1. Find atoms within CUTOFF of each other.
      2. Build interaction-zone coordinate set ei_xyz = l_xyz + nearby p_xyz.
      3. Define mesh grid over ei_xyz bounding box + BUFFER.
      4. Compute 3-D density field rho on the grid.
      5. Normalise: rho_bar = rho / rho_max.
      6. For each isovalue: compute isosurface area of (rho_bar - isovalue).
    Returns array of shape (15,) — one area per isovalue.
    """
    n_iso = len(ISOVALUE_LIST)

    if len(l_xyz) == 0 or len(p_xyz) == 0:
        return np.zeros(n_iso)

    dmat    = cdist(l_xyz, p_xyz, metric='euclidean')
    indices = np.where(dmat < CUTOFF)
    p_index = np.unique(indices[1])

    # Interaction zone: all ligand atoms + nearby RNA atoms
    ei_xyz = np.concatenate([l_xyz, p_xyz[p_index, :]], axis=0)

    if ei_xyz.shape[0] == 0:
        return np.zeros(n_iso)

    # Grid bounds
    bf = BUFFER
    h  = MESH_SIZE
    x = np.arange(ei_xyz[:, 0].min() - bf, ei_xyz[:, 0].max() + bf, h)
    y = np.arange(ei_xyz[:, 1].min() - bf, ei_xyz[:, 1].max() + bf, h)
    z = np.arange(ei_xyz[:, 2].min() - bf, ei_xyz[:, 2].max() + bf, h)

    nx, ny, nz = len(x), len(y), len(z)

    # Need at least 4 points per axis for the surface_area loop (range(n-3))
    if nx < 4 or ny < 4 or nz < 4:
        return np.zeros(n_iso)

    # Kernel parameter: eta = kernel_tau * (vdW_ligand + vdW_rna)
    eta = KERNEL_TAU * (ligand_vdW + rna_vdW)

    # 3-D density field
    rho = build_density_field(ei_xyz, x, y, z, eta)

    rho_max = rho.max()
    if rho_max == 0:
        return np.zeros(n_iso)
    rho_bar = rho / rho_max                    # normalise to [0, 1]

    # Pre-compute normal vectors (shared across isovalues for the same density field)
    # f = rho_bar - isovalue  shifts rho_bar, but gradients are the same for all
    # isovalues since  d(rho_bar - c)/dx = d(rho_bar)/dx.
    # So we compute gradients once on rho_bar and reuse them.
    N_x, N_y, N_z = normal_vector_components(h, rho_bar)

    isovalue_areas = np.zeros(n_iso)
    for k, isovalue in enumerate(ISOVALUE_LIST):
        f_shifted = rho_bar - isovalue
        isovalue_areas[k] = surface_area(nx, ny, nz, N_x, N_y, N_z,
                                          h, f_shifted, isovalue)

    return isovalue_areas


# ── ligand atom parser (includes H, matching original EISA-Score) ───────────────

def parse_ligand_atoms_eisa(mol2_path, sdf_path=None):
    """
    Return dict {element: Nx3 coords} for LIGAND_ATOM_TYPES (including H).
    Tries mol2 first, then sdf.  Does NOT remove H (keeps explicit H if present).
    """
    from rdkit import Chem
    coords = {e: [] for e in LIGAND_ATOM_TYPES}
    mol = None

    if Path(mol2_path).exists():
        # removeHs=False to keep explicit hydrogens when present
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=False, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols  = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return {e: np.zeros((0, 3)) for e in LIGAND_ATOM_TYPES}
    try:
        conf = mol.GetConformer()
    except Exception:
        return {e: np.zeros((0, 3)) for e in LIGAND_ATOM_TYPES}

    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in coords:
            pos = conf.GetAtomPosition(atom.GetIdx())
            coords[sym].append([pos.x, pos.y, pos.z])

    return {e: (np.array(v) if v else np.zeros((0, 3))) for e, v in coords.items()}


# ── per-complex feature computation ────────────────────────────────────────────

def compute_eisa_features(rna_coords, lig_coords):
    """
    Compute 240-D EISA feature vector for one complex.

    Outer loop: ligand elements (10) × RNA elements (4) = 40 pairs
    Each pair: 15 isovalue areas → 6 statistics = 6D
    Total: 40 × 6 = 240D
    """
    pair_stats = np.zeros((len(LIGAND_ATOM_TYPES) * len(RNA_ATOM_TYPES), NUM_STATS))
    pair_count  = 0

    for l_elem in LIGAND_ATOM_TYPES:
        l_xyz      = lig_coords.get(l_elem, np.zeros((0, 3)))
        ligand_vdW = ATOM_RADII[l_elem]

        for r_elem in RNA_ATOM_TYPES:
            r_xyz  = rna_coords.get(r_elem, np.zeros((0, 3)))
            rna_vdW = ATOM_RADII.get(r_elem, 1.7)

            iso_areas = pair_isovalue_features(l_xyz, r_xyz, ligand_vdW, rna_vdW)

            stats = np.array([
                np.sum(iso_areas),
                np.mean(iso_areas),
                np.median(iso_areas),
                np.std(iso_areas),
                np.max(iso_areas),
                np.min(iso_areas),
            ])
            pair_stats[pair_count, :] = stats
            pair_count += 1

    return pair_stats.reshape(-1)   # 240D


def process_row(row):
    rna_coords = parse_rna_atoms(row['rna_pdb'], elements=RNA_ATOM_TYPES)
    lig_coords = parse_ligand_atoms_eisa(row['lig_mol2'],
                                          sdf_path=row.get('lig_sdf', None))
    return compute_eisa_features(rna_coords, lig_coords)


# ── main ────────────────────────────────────────────────────────────────────────

def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached EISA features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing EISA volumetric isosurface features...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=2)(
            delayed(process_row)(r) for r in rows
        )
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved EISA features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}  (expected 240D)")

    def model_fn():
        return GradientBoostingRegressor(
            n_estimators=1000, max_depth=7, min_samples_split=3,
            learning_rate=0.01, subsample=0.3,
            max_features='sqrt', random_state=42,
        )

    metrics = cross_validate(X, y, model_fn, n_splits=5)
    save_results('EISA-Score-RNA', metrics, feature_dim=X.shape[1], y=y)


if __name__ == '__main__':
    main()
