"""
Method 09: Point Cloud (adapted for RNA-ligand)
Adapted from Wang et al., Briefings in Bioinformatics 2022.
Features: 3D point cloud with 7-channel atom types (C,N,O,H,P,S,X) + 3D coords + mol_type = 11D
          1024 atoms sampled per complex (RNA + ligand)
          Deep learning backbone (PointNet) overfits on n=143; adapted to
          global per-channel statistics (6 stats × 11 channels) + distance histogram (20 bins) = 86D
Model: XGBoost on aggregated global point cloud statistics
"""
import numpy as np
import pandas as pd
from pathlib import Path
import xgboost as xgb
from joblib import Parallel, delayed
from Bio.PDB import PDBParser
from rdkit import Chem
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "pointcloud_features.npy"
N_SAMPLE  = 1024
ELEM7     = ['C', 'N', 'O', 'H', 'P', 'S', 'X']
ELEM_MAP  = {'F': 'X', 'CL': 'X', 'BR': 'X', 'I': 'X', 'AT': 'X'}
PT_DIM    = 11   # 7 elem one-hot + 3 coord + 1 mol_type

N_SHELLS = 20
MAX_D    = 50.0


def sym_to_elem7(sym):
    s = sym.strip().upper()
    if s in ELEM7:
        return s
    return ELEM_MAP.get(s, 'X')


def parse_rna_points(pdb_path):
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('rna', pdb_path)
    pts = []
    for atom in struct.get_atoms():
        elem  = (atom.element or atom.name[0]).strip().upper()
        e7    = sym_to_elem7(elem)
        coord = atom.get_coord()
        one_hot = np.zeros(7)
        one_hot[ELEM7.index(e7)] = 1.0
        pts.append(np.concatenate([one_hot, coord, [1.0]]))
    return np.array(pts) if pts else np.zeros((0, PT_DIM))


def parse_lig_points(mol2_path, sdf_path):
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=False, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return np.zeros((0, PT_DIM))
    try:
        conf = mol.GetConformer()
    except Exception:
        return np.zeros((0, PT_DIM))
    pts = []
    for atom in mol.GetAtoms():
        sym  = atom.GetSymbol()
        e7   = sym_to_elem7(sym)
        pos  = conf.GetAtomPosition(atom.GetIdx())
        one_hot = np.zeros(7)
        one_hot[ELEM7.index(e7)] = 1.0
        pts.append(np.concatenate([one_hot, [pos.x, pos.y, pos.z], [-1.0]]))
    return np.array(pts) if pts else np.zeros((0, PT_DIM))


def aggregate_pointcloud(pts):
    """Global statistics over point cloud → 86D fixed-size feature vector."""
    if len(pts) == 0:
        return np.zeros(PT_DIM * 6 + N_SHELLS)
    # Per-feature statistics (11 channels × 6 stats = 66D)
    stats = []
    for i in range(pts.shape[1]):
        col = pts[:, i]
        stats.extend([col.mean(), col.std(), col.min(), col.max(),
                       np.percentile(col, 25), np.percentile(col, 75)])
    # Pairwise distance histogram (20 shells, 0–50Å)
    coords = pts[:, 7:10]
    n = len(coords)
    if n > 500:
        idx = np.random.choice(n, 500, replace=False)
        coords = coords[idx]
    diff  = coords[:, None, :] - coords[None, :, :]
    dists = np.sqrt((diff ** 2).sum(-1)).ravel()
    dists = dists[dists > 0]
    hist, _ = np.histogram(dists, bins=np.linspace(0, MAX_D, N_SHELLS + 1), density=False)
    return np.concatenate([stats, hist.astype(float)])


def process_row(row):
    rna_pts = parse_rna_points(row['rna_pdb'])
    lig_pts = parse_lig_points(row['lig_mol2'], row['lig_sdf'])
    if len(rna_pts) == 0:
        all_pts = lig_pts
    elif len(lig_pts) == 0:
        all_pts = rna_pts
    else:
        all_pts = np.vstack([rna_pts, lig_pts])
    # Center on ligand centroid for translation invariance
    if len(lig_pts) > 0:
        center = lig_pts[:, 7:10].mean(axis=0)
        all_pts = all_pts.copy()
        all_pts[:, 7:10] -= center
    if len(all_pts) > N_SAMPLE:
        idx = np.random.choice(len(all_pts), N_SAMPLE, replace=False)
        all_pts = all_pts[idx]
    return aggregate_pointcloud(all_pts)


def main():
    np.random.seed(42)
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached point cloud features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing point cloud features...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=2)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved point cloud features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")

    def model_fn():
        return xgb.XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.7, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=4, verbosity=0
        )

    from utils import cross_validate
    metrics = cross_validate(X, y, model_fn, n_splits=5)
    save_results('PointCloud-RNA', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
