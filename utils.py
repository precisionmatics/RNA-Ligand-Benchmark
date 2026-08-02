"""Common utilities for RNA-ligand comparison benchmark."""
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.PDB import PDBParser
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr

DATASET_CSV = "/home/stalin/Desktop/PDFL-RNA/RNA_PDFL/data/affinity/dataset.csv"
NA_L_DIR    = "/home/stalin/Desktop/PDFL-RNA/NA-L"

# RNA element set (4 types: backbone C,N,O,P; ignore S which is rare)
RNA_ELEMENTS = ['C', 'N', 'O', 'P']
# Ligand element set (9 types)
LIG_ELEMENTS = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P']
# All 36 RNA–ligand element pairs
ELEMENT_PAIRS = [(r, l) for r in RNA_ELEMENTS for l in LIG_ELEMENTS]  # 36 pairs


def load_dataset():
    df = pd.read_csv(DATASET_CSV)
    df = df.dropna(subset=['pKd'])
    return df.reset_index(drop=True)


def parse_rna_atoms(pdb_path, elements=None):
    """Return dict {element: Nx3 coords} from RNA PDB file."""
    if elements is None:
        elements = RNA_ELEMENTS
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('rna', pdb_path)
    coords = {e: [] for e in elements}
    for atom in structure.get_atoms():
        elem = atom.element.strip().upper() if atom.element else atom.name[0]
        if elem in coords:
            coords[elem].append(atom.get_coord())
    return {e: np.array(v) if v else np.zeros((0, 3)) for e, v in coords.items()}


def parse_ligand_atoms(mol2_path, sdf_path=None, elements=None):
    """Return dict {element: Nx3 coords} from ligand mol2/sdf."""
    if elements is None:
        elements = LIG_ELEMENTS
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=True, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return {e: np.zeros((0, 3)) for e in elements}
    try:
        conf = mol.GetConformer()
    except Exception:
        return {e: np.zeros((0, 3)) for e in elements}
    coords = {e: [] for e in elements}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in coords:
            pos = conf.GetAtomPosition(atom.GetIdx())
            coords[sym].append([pos.x, pos.y, pos.z])
    return {e: np.array(v) if v else np.zeros((0, 3)) for e, v in coords.items()}


def cross_validate(X, y, model_fn, n_splits=5, seed=42, preprocessor_fn=None):
    """5-fold CV with optional preprocessing fitted strictly inside each fold.

    preprocessor_fn: callable returning a sklearn transformer (fit_transform/transform).
    Preprocessing (e.g. StandardScaler+PCA) must be passed here — NOT applied to X
    before calling this function — to prevent data leakage from test folds.
    """
    from scipy.stats import t as t_dist
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    prs, srs, rmses, maes = [], [], [], []
    for tr, te in kf.split(X):
        X_tr, X_te = X[tr], X[te]
        if preprocessor_fn is not None:
            prep = preprocessor_fn()
            X_tr = prep.fit_transform(X_tr)
            X_te = prep.transform(X_te)
        model = model_fn()
        model.fit(X_tr, y[tr])
        pred = model.predict(X_te)
        pr, _ = pearsonr(y[te], pred)
        sr, _ = spearmanr(y[te], pred)
        rmse = np.sqrt(mean_squared_error(y[te], pred))
        mae  = np.mean(np.abs(y[te] - pred))
        prs.append(pr); srs.append(sr); rmses.append(rmse); maes.append(mae)
    # ddof=1 for unbiased std over 5 folds
    return {
        'pearson_r': np.mean(prs), 'pearson_r_std': np.std(prs, ddof=1),
        'spearman_r': np.mean(srs), 'spearman_r_std': np.std(srs, ddof=1),
        'rmse': np.mean(rmses), 'rmse_std': np.std(rmses, ddof=1),
        'mae': np.mean(maes), 'mae_std': np.std(maes, ddof=1),
    }


def null_rmse(y):
    """Null-model RMSE: std of labels (predicting the global mean)."""
    return float(np.std(y))


def save_results(method_name, metrics, feature_dim=None, y=None):
    """Append results to master CSV."""
    out = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/results/all_results.csv")
    row = {'method': method_name, **metrics}
    if feature_dim is not None:
        row['feature_dim'] = feature_dim
    df_new = pd.DataFrame([row])
    if out.exists():
        df_old = pd.read_csv(out)
        df_old = df_old[df_old['method'] != method_name]
        df_out = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_out = df_new
    df_out.to_csv(out, index=False)
    baseline = f"  null_RMSE={null_rmse(y):.4f}" if y is not None else ""
    print(f"[{method_name}] r={metrics['pearson_r']:.4f}±{metrics['pearson_r_std']:.4f}  "
          f"RMSE={metrics['rmse']:.4f}±{metrics['rmse_std']:.4f}  "
          f"rho={metrics['spearman_r']:.4f}±{metrics['spearman_r_std']:.4f}{baseline}")
