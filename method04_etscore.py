"""
Method 04: ET-Score — Element-Transfer Score (adapted for RNA-ligand)
Adapted from Rayka et al. Molecular Informatics 2021 (doi:10.1002/minf.202060084).
Source code verified at: https://github.com/miladrayka/ET_Score

Original paper uses:
  - Protein: 4 physicochemical amino acid classes × 10 element types
      Charged  (c): ARG, LYS, ASP, GLU
      Polar    (p): GLN, ASN, HIS, SER, THR, CYS
      Aromatic (a): TRP, TYR, MET  (paper groups MET with aromatic)
      Aliphatic(h): ILE, LEU, PHE, VAL, PRO, GLY, ALA
    Within each class, atoms grouped by element: H,C,N,O,S,P,F,Cl,Br,I (10 types)
  - Ligand: same 10 element types
  - Kernel: inverse-power f(d) = 1/d^2  (exp=2, confirmed from source code)
  - Cutoff: 12 Å (default in source code: --cutoff 12)
  - Feature per pair: sum(1/d^2 for all inter-molecular d < cutoff)
  - Protein feature size: 4 classes × 10 × 10 ligand elements = 400D

RNA adaptation (no amino acid classes exist for RNA):
  - RNA grouped by nucleotide chemical component (analogous to AA physicochemical classes):
      Base_pur  : purine  base atoms  (adenine+guanine ring atoms; N/C)
      Base_pyr  : pyrimidine base atoms (cytosine+uracil ring atoms; N/C)
      Sugar     : ribose carbon/oxygen atoms (C1'-C5', O2'-O5')
      Phosphate : phosphate group atoms (P, OP1, OP2, O3', O5')
    Each group further split by element: C, N, O, P (4 RNA elements × H not used)
    Ligand: H,C,N,O,S,P,F,Cl,Br,I (10 types, matching original)
  - Kernel: 1/d^2  (same as original)
  - Cutoff: 12 Å  (same as original)
  - Feature size: 4 RNA groups × 4 RNA elements × 10 lig elements = 160D
Model: Extra Random Trees (ERT), same as original
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
from joblib import Parallel, delayed
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, parse_ligand_atoms, cross_validate, save_results
from Bio.PDB import PDBParser

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "etscore_features.npy"
CUTOFF    = 12.0   # Å — confirmed from ET-Score source code (--cutoff default=12)
EXP       = 2      # exponent in 1/d^exp — confirmed from source code (--exp default=2)

# Ligand elements: 10 types (exact from ET-Score source)
LIG_ELEMENTS_ET = ['H', 'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']

# RNA elements for grouping (analogous to protein elements in original)
RNA_ELEMENTS_ET = ['C', 'N', 'O', 'P']

# RNA nucleotide component groupings — 4 groups analogous to 4 AA physicochemical classes.
# Purine bases: adenine (A) and guanine (G) ring atoms
# Pyrimidine bases: cytosine (C) and uracil (U) ring atoms
# Sugar: ribose atoms
# Phosphate: backbone phosphate atoms
#
# Atom name sets (PDB standard RNA atom names):
_PURINE_BASE_ATOMS = {
    # Adenine ring
    'N1', 'C2', 'N3', 'C4', 'C5', 'C6', 'N6', 'N7', 'C8', 'N9',
    # Guanine ring
    'O6', 'N1', 'N2', 'N7', 'C8',  # N1,N7,C8 overlap — handled by set
}
_PYRIMIDINE_BASE_ATOMS = {
    # Cytosine ring
    'N1', 'C2', 'O2', 'N3', 'C4', 'N4', 'C5', 'C6',
    # Uracil ring
    'O4',  # specific to U
}
_SUGAR_ATOMS = {"C1'", "C2'", "C3'", "C4'", "C5'", "O2'", "O3'", "O4'", "O5'"}
_PHOSPHATE_ATOMS = {'P', 'OP1', 'OP2', "O3P", "O5P"}

# Consolidated: map atom_name -> group_id
# We assign each standard RNA atom to one of 4 groups:
#   0 = Base_pur  (purine bases: A, G)
#   1 = Base_pyr  (pyrimidine bases: C, U)
#   2 = Sugar
#   3 = Phosphate
# Ambiguous atoms (N1, C2 etc.) are assigned by residue name at parse time.
RNA_GROUP_NAMES = ['Base_pur', 'Base_pyr', 'Sugar', 'Phosphate']
PURINE_RES  = {'A', 'DA', 'ADE', 'G', 'DG', 'GUA'}
PYRIMIDINE_RES = {'C', 'DC', 'CYT', 'U', 'DU', 'URI', 'T', 'DT', 'THY'}

# Sugar and phosphate atom name prefixes — same for all nucleotides
_SUGAR_NAMES   = {"C1'", "C2'", "C3'", "C4'", "C5'", "O2'", "O3'", "O4'", "O5'"}
_PHOSPHATE_NAMES = {'P', 'OP1', 'OP2', 'O3P', 'O5P', "O3'P", "O5'P"}


def parse_rna_grouped(pdb_path):
    """Return dict {group_name: {element: Nx3 coords}} for RNA nucleotide groups."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('rna', pdb_path)

    # Initialize: 4 groups × 4 elements
    groups = {g: {e: [] for e in RNA_ELEMENTS_ET} for g in RNA_GROUP_NAMES}

    for residue in structure.get_residues():
        res_name = residue.get_resname().strip().upper()
        is_purine = res_name in PURINE_RES
        is_pyr    = res_name in PYRIMIDINE_RES

        for atom in residue.get_atoms():
            aname = atom.get_name().strip()
            elem  = (atom.element or atom.name[0]).strip().upper()
            if elem not in RNA_ELEMENTS_ET:
                continue
            coord = atom.get_coord()

            if aname in _PHOSPHATE_NAMES:
                groups['Phosphate'][elem].append(coord)
            elif aname in _SUGAR_NAMES:
                groups['Sugar'][elem].append(coord)
            elif is_purine:
                groups['Base_pur'][elem].append(coord)
            elif is_pyr:
                groups['Base_pyr'][elem].append(coord)
            # else: unrecognized residue — skip

    return {g: {e: np.array(v) if v else np.zeros((0, 3))
                for e, v in elems.items()}
            for g, elems in groups.items()}


def parse_lig_by_element(mol2_path, sdf_path):
    """Ligand atoms grouped by element (10 types including H)."""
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


def inverse_power_kernel(dists, cutoff=CUTOFF, exp=EXP):
    """ET-Score kernel: sum(1/d^exp) for d < cutoff.
    Confirmed from source code: filter(n < cutoff) then sum(1/m**exp).
    """
    mask = dists < cutoff
    d = dists[mask]
    if len(d) == 0:
        return 0.0
    return float(np.sum(1.0 / (d ** exp)))


def compute_etscore_features(rna_groups, lig_atoms):
    """160D: sum(1/d^2) for each RNA-group × RNA-element × ligand-element pair.
    4 groups × 4 RNA elements × 10 ligand elements = 160D.
    """
    feat = []
    for gname in RNA_GROUP_NAMES:
        for r_elem in RNA_ELEMENTS_ET:
            rna_pts = rna_groups[gname][r_elem]
            for l_elem in LIG_ELEMENTS_ET:
                lig_pts = lig_atoms[l_elem]
                if len(rna_pts) == 0 or len(lig_pts) == 0:
                    feat.append(0.0)
                    continue
                diff  = rna_pts[:, None, :] - lig_pts[None, :, :]
                dists = np.sqrt((diff ** 2).sum(-1)).ravel()
                val   = inverse_power_kernel(dists)
                feat.append(val)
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
        print("Computing ET-Score features (160D: 4 groups × 4 RNA-elem × 10 lig-elem)...")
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
