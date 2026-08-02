"""
Method 03: OnionNet (adapted for RNA-ligand)
Adapted from Zheng et al. ACS Omega 2019.
Features: Element-pair contact counts binned into 60 concentric shells (0.5Å each, up to 30.5Å)
RNA element types: {C, N, O, H, P, S, X, Du} (8 types)  [X=halogen-like, Du=other]
Ligand element types: same 8 types
64 pairs × 60 shells = 3840D
Model: GBT (instead of CNN; adapted for small dataset)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, parse_rna_atoms, parse_ligand_atoms, cross_validate, save_results
from Bio.PDB import PDBParser
from rdkit import Chem

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "onionnet_features.npy"

# OnionNet 8-element vocabulary
ELEM8 = ['C', 'N', 'O', 'H', 'P', 'S', 'HAX', 'Du']
ELEM_MAP = {'F': 'HAX', 'Cl': 'HAX', 'Br': 'HAX', 'I': 'HAX'}

N_SHELLS = 60
SHELL_START = 1.0   # Å
SHELL_STEP  = 0.5   # Å


def sym_to_elem8(sym):
    sym = sym.strip().upper()
    if sym in ELEM8:
        return sym
    if sym in ELEM_MAP:
        return ELEM_MAP[sym]
    if sym in ['C', 'N', 'O', 'H', 'P', 'S']:
        return sym
    if len(sym) > 0:
        return 'Du'
    return 'Du'


def parse_all_atoms(pdb_path):
    """Parse RNA PDB → list of (elem8, coord)."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('rna', pdb_path)
    atoms = []
    for atom in structure.get_atoms():
        elem = atom.element.strip().upper() if atom.element else atom.name[0]
        e8 = sym_to_elem8(elem)
        atoms.append((e8, atom.get_coord()))
    return atoms


def parse_lig_atoms(mol2_path, sdf_path):
    """Parse ligand → list of (elem8, coord)."""
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=False, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return []
    try:
        conf = mol.GetConformer()
    except Exception:
        return []
    atoms = []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        e8 = sym_to_elem8(sym)
        pos = conf.GetAtomPosition(atom.GetIdx())
        atoms.append((e8, np.array([pos.x, pos.y, pos.z])))
    return atoms


def compute_onionnet_features(rna_atoms, lig_atoms):
    """Compute 3840D OnionNet feature vector."""
    pair_idx = {(r, l): i for i, (r, l) in enumerate(
        [(r, l) for r in ELEM8 for l in ELEM8])}  # 64 pairs
    counts = np.zeros((64, N_SHELLS))

    if not rna_atoms or not lig_atoms:
        return counts.ravel()

    rna_e8 = np.array([a[0] for a in rna_atoms])
    rna_c  = np.array([a[1] for a in rna_atoms])
    lig_e8 = np.array([a[0] for a in lig_atoms])
    lig_c  = np.array([a[1] for a in lig_atoms])

    # pairwise distances
    diff  = rna_c[:, None, :] - lig_c[None, :, :]
    dists = np.sqrt((diff ** 2).sum(-1))  # (Nr, Nl)

    for ri, r_e in enumerate(rna_e8):
        for li, l_e in enumerate(lig_e8):
            d = dists[ri, li]
            if d >= SHELL_START + N_SHELLS * SHELL_STEP:
                continue
            shell = int((d - SHELL_START) / SHELL_STEP)
            if 0 <= shell < N_SHELLS:
                pidx = pair_idx.get((r_e, l_e), -1)
                if pidx >= 0:
                    counts[pidx, shell] += 1

    return counts.ravel()


def process_row(row):
    rna_atoms = parse_all_atoms(row['rna_pdb'])
    lig_atoms = parse_lig_atoms(row['lig_mol2'], row['lig_sdf'])
    return compute_onionnet_features(rna_atoms, lig_atoms)


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached OnionNet features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing OnionNet features...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=5)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved OnionNet features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")

    n_comp = min(100, X.shape[0] - 1, X.shape[1])

    def preprocessor_fn():
        return Pipeline([('scaler', StandardScaler()),
                         ('pca', PCA(n_components=n_comp, random_state=42))])

    def model_fn():
        return GradientBoostingRegressor(
            n_estimators=500, max_depth=5, min_samples_split=4,
            learning_rate=0.05, subsample=0.7,
            max_features='sqrt', random_state=42
        )

    metrics = cross_validate(X, y, model_fn, n_splits=5, preprocessor_fn=preprocessor_fn)
    save_results('OnionNet-RNA', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
