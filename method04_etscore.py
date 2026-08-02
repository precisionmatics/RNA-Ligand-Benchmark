"""
Method 04: ET-Score — Element-Transfer Score (adapted for RNA-ligand)
Adapted from Rayka et al. Molecular Informatics 2021.
Features: Distance-weighted atom-pair contacts (exponential kernel),
          cutoff 12Å, RNA grouped by nucleotide component (Base, Sugar, Phosphate)
          Ligand: 10 element types
Model: Extra Random Trees (ERT)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, parse_rna_atoms, parse_ligand_atoms, cross_validate, save_results
from Bio.PDB import PDBParser

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "etscore_features.npy"
CUTOFF    = 12.0  # Å
SIGMA     = 2.0   # Å for exponential kernel

# RNA: group atoms by component
# Nucleobases: N, C (ring atoms); Sugar: C, O (ribose); Phosphate: P, O
# For simplicity: use element types {C, N, O, P} like ESPH but with
# distance-weighted kernel instead of counting

# Ligand elements: 10 types
LIG_ELEMENTS_ET = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'H']
RNA_ELEMENTS_ET = ['C', 'N', 'O', 'P']

# RNA nucleotide groupings (by atom name prefix patterns in PDB)
RNA_GROUPS = {
    'Base_C':  ('C', ['C2', 'C4', 'C5', 'C6', 'C8', 'C2\'', 'C3\'']),
    'Base_N':  ('N', ['N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9']),
    'Sugar_C': ('C', ["C1'", "C2'", "C3'", "C4'", "C5'"]),
    'Sugar_O': ('O', ["O2'", "O3'", "O4'", "O5'"]),
    'Phosphate_P': ('P', ['P']),
    'Phosphate_O': ('O', ['OP1', 'OP2', 'O3P', 'O5P']),
}


def parse_rna_grouped(pdb_path):
    """Return dict {group_name: Nx3 coords} using atom names for RNA grouping."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('rna', pdb_path)
    groups = {g: [] for g in RNA_GROUPS}
    groups['Other_C'] = []
    groups['Other_N'] = []
    groups['Other_O'] = []
    groups['Other_P'] = []

    for atom in structure.get_atoms():
        aname = atom.get_name().strip()
        elem  = (atom.element or atom.name[0]).strip().upper()
        coord = atom.get_coord()
        placed = False
        for gname, (g_elem, anames) in RNA_GROUPS.items():
            if elem == g_elem and aname in anames:
                groups[gname].append(coord)
                placed = True
                break
        if not placed and elem in RNA_ELEMENTS_ET:
            groups[f'Other_{elem}'].append(coord)

    return {g: np.array(v) if v else np.zeros((0, 3)) for g, v in groups.items()}


def parse_lig_by_element(mol2_path, sdf_path):
    """Ligand atoms grouped by element."""
    from rdkit import Chem
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=False, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    result = {e: [] for e in LIG_ELEMENTS_ET}
    if mol is None:
        return {e: np.zeros((0, 3)) for e in LIG_ELEMENTS_ET}
    try:
        conf = mol.GetConformer()
    except Exception:
        return {e: np.zeros((0, 3)) for e in LIG_ELEMENTS_ET}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in result:
            pos = conf.GetAtomPosition(atom.GetIdx())
            result[sym].append([pos.x, pos.y, pos.z])
    return {e: np.array(v) if v else np.zeros((0, 3)) for e, v in result.items()}


def exponential_kernel(d, sigma=SIGMA):
    """Exponential decay kernel as in original ET-Score: exp(-d/d0)"""
    return np.exp(-d / sigma)


def compute_etscore_features(rna_groups, lig_atoms):
    """Feature: sum of exponential kernel for each RNA-group × ligand-element pair."""
    group_names = list(rna_groups.keys())
    feat = []
    for gname in group_names:
        rna_pts = rna_groups[gname]
        for l_elem in LIG_ELEMENTS_ET:
            lig_pts = lig_atoms[l_elem]
            if len(rna_pts) == 0 or len(lig_pts) == 0:
                feat.append(0.0)
                continue
            diff  = rna_pts[:, None, :] - lig_pts[None, :, :]
            dists = np.sqrt((diff ** 2).sum(-1)).ravel()
            mask  = dists < CUTOFF
            val   = exponential_kernel(dists[mask]).sum() if mask.any() else 0.0
            feat.append(float(val))
    return np.array(feat)


def process_row(row):
    rna_groups = parse_rna_grouped(row['rna_pdb'])
    lig_atoms  = parse_lig_by_element(row['lig_mol2'], row['lig_sdf'])
    return compute_etscore_features(rna_groups, lig_atoms)


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    if FEAT_FILE.exists():
        print("Loading cached ET-Score features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing ET-Score features...")
        rows = [df.iloc[i] for i in range(len(df))]
        feats = Parallel(n_jobs=10, verbose=2)(delayed(process_row)(r) for r in rows)
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved ET-Score features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")

    def model_fn():
        return ExtraTreesRegressor(
            n_estimators=500, max_depth=None,
            min_samples_split=4, max_features='sqrt',
            random_state=42, n_jobs=4
        )

    metrics = cross_validate(X, y, model_fn, n_splits=5)
    save_results('ET-Score-RNA', metrics, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
