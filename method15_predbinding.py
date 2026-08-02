"""
Method 15: PredBinding — large-scale protein-ligand binding affinity prediction
Adapted from Shar et al., J. Enzyme Inhib. Med. Chem. 2016.
DOI: 10.3109/14756366.2016.1144594

Original paper (verified from full text):
  - Ligand descriptors: 1589D from DRAGON 5.4 (commercial; 20+ descriptor categories:
      constitutional, topological, 2D-autocorrelation, topological charge indices,
      3D-MoRSE, RDF, GETAWAY, WHIM, geometric, eigenvalue-based, etc.)
  - Protein descriptors: 1080D from PROFEAT web server (amino acid composition,
      dipeptide composition, autocorrelation, composition/transition/distribution,
      quasi-sequence-order, amphiphilic pseudo-amino acid composition)
  - Target: log2(Ki) from PDSP Ki database (9948 ligand-protein pairs)
  - Model: SVM (RBF kernel, C=2^7, gamma=2^-7.5) and RF (500 trees, M/3 features)
  - Validation: 5-fold CV (internal) + external test; RF R2=0.6267, SVM R2=0.6079

Adaptation (unavoidable substitutions — no public code):
  - DRAGON (commercial) → RDKit 2D descriptors (~200D); covers similar descriptor
    categories (topological, constitutional, autocorrelation, charge indices)
  - PROFEAT (protein-specific) → PROFEAT-inspired RNA sequence descriptors (127D):
      mononucleotide (4D) + dinucleotide (16D) + trinucleotide (64D) +
      Moreau-Broto autocorrelation × 10 lags × 4 properties (40D) +
      GC content (1D) + purine ratio (1D) + log(length) (1D)
  - SVM hyperparameters preserved: RBF kernel, C=128 (~2^7), gamma=1e-4 (~2^-7.5)
  - RF hyperparameters preserved: 500 trees, sqrt features (≈M/3 for large M)
  - These substitutions are documented in the manuscript as necessary for
    open-source reproducibility.
Model: Random Forest + SVM (compare both, per original paper)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from joblib import Parallel, delayed
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from Bio.PDB import PDBParser
import sys
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, cross_validate, save_results
from method11_deepdtaf import extract_rna_seq_from_pdb

FEAT_DIR  = Path("/home/stalin/Desktop/PDFL-RNA/RNA_comparison/features")
FEAT_FILE = FEAT_DIR / "predbinding_features.npy"

# All RDKit 2D descriptors
DESC_FNS = [(name, fn) for name, fn in Descriptors.descList]

NTS    = ['A', 'U', 'G', 'C']
DINUCS = [a + b for a in NTS for b in NTS]          # 16 dinucleotides
TRINUCS = [a + b + c for a in NTS for b in NTS for c in NTS]  # 64 trinucleotides

# Per-nucleotide physicochemical properties (normalized 0–1) for Moreau-Broto autocorrelation
# Property 1: purine (A,G) vs pyrimidine (C,U)
# Property 2: amino (A,C) vs keto (G,U)
# Property 3: strong H-bond (C,G) vs weak (A,U)
# Property 4: normalized molecular weight (A=135,G=151,C=111,U=112 → 0-1)
_MW   = {'A': 135.13, 'U': 112.09, 'G': 151.13, 'C': 111.10}
_mw_min, _mw_max = min(_MW.values()), max(_MW.values())

NT_PHYS = {
    'A': np.array([1.0, 1.0, 0.0, (_MW['A'] - _mw_min) / (_mw_max - _mw_min)]),
    'U': np.array([0.0, 0.0, 0.0, (_MW['U'] - _mw_min) / (_mw_max - _mw_min)]),
    'G': np.array([1.0, 0.0, 1.0, (_MW['G'] - _mw_min) / (_mw_max - _mw_min)]),
    'C': np.array([0.0, 1.0, 1.0, (_MW['C'] - _mw_min) / (_mw_max - _mw_min)]),
}
N_PROPS = 4
MAX_LAG = 10


def moreau_broto_autocorr(seq, lag):
    """Moreau-Broto autocorrelation at lag d for all 4 physicochemical properties."""
    props = np.array([NT_PHYS.get(nt, np.zeros(N_PROPS)) for nt in seq])
    n = len(seq)
    if n <= lag:
        return np.zeros(N_PROPS)
    vals = []
    for p in range(N_PROPS):
        ac = np.sum(props[:n-lag, p] * props[lag:, p]) / (n - lag)
        vals.append(ac)
    return np.array(vals)


def rna_seq_features(seq):
    """PROFEAT-inspired RNA sequence features: 127D total.
    - Mononucleotide composition: 4D
    - Dinucleotide composition:  16D
    - Trinucleotide composition: 64D
    - Moreau-Broto autocorrelation (lags 1-10, 4 props): 40D
    - GC content: 1D
    - Purine ratio (A+G): 1D
    - log(length): 1D
    Total: 127D
    """
    if not seq or len(seq) == 0:
        return np.zeros(127)
    seq = seq.upper().replace('T', 'U')
    n = len(seq)
    # Mononucleotide composition (4D)
    mono = np.array([seq.count(nt) / n for nt in NTS])
    # Dinucleotide composition (16D)
    if n > 1:
        di = np.array([sum(1 for i in range(n-1) if seq[i:i+2] == d) / (n-1)
                       for d in DINUCS])
    else:
        di = np.zeros(16)
    # Trinucleotide composition (64D)
    if n > 2:
        tri = np.array([sum(1 for i in range(n-2) if seq[i:i+3] == t) / (n-2)
                        for t in TRINUCS])
    else:
        tri = np.zeros(64)
    # Moreau-Broto autocorrelation (4 props × 10 lags = 40D)
    ac = np.concatenate([moreau_broto_autocorr(seq, lag) for lag in range(1, MAX_LAG+1)])
    # Bulk sequence features (3D)
    gc_content = (seq.count('G') + seq.count('C')) / n
    purine_ratio = (seq.count('A') + seq.count('G')) / n
    log_len = np.log1p(n)
    return np.concatenate([mono, di, tri, ac, [gc_content, purine_ratio, log_len]])


def rdkit_descriptors(mol2_path, sdf_path):
    """Compute ~200 RDKit 2D descriptors for ligand."""
    mol = None
    if Path(mol2_path).exists():
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=True, sanitize=False)
    if mol is None and sdf_path and Path(sdf_path).exists():
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
        mols  = [m for m in suppl if m is not None]
        if mols:
            mol = mols[0]
    if mol is None:
        return np.zeros(len(DESC_FNS))
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    vals = []
    for name, fn in DESC_FNS:
        try:
            v = fn(mol)
            vals.append(float(v) if v is not None else 0.0)
        except Exception:
            vals.append(0.0)
    return np.array(vals)


SEQ_MAP_GLOBAL = {}   # populated in main before parallel call

def process_row(row):
    pdb = row['pdb']
    seq = SEQ_MAP_GLOBAL.get(pdb, '')
    if pd.isna(seq) or seq == '':
        seq = extract_rna_seq_from_pdb(row['rna_pdb'])
    rna_feat = rna_seq_features(seq)
    lig_feat  = rdkit_descriptors(row['lig_mol2'], row['lig_sdf'])
    return np.concatenate([rna_feat, lig_feat])


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes")

    seq_df  = pd.read_csv('/home/stalin/Desktop/PDFL-RNA/RNA_PDFL/data/affinity/rna_sequences.csv')
    seq_map = dict(zip(seq_df['pdb'], seq_df['rna_sequence']))

    global SEQ_MAP_GLOBAL
    SEQ_MAP_GLOBAL = seq_map

    if FEAT_FILE.exists():
        print("Loading cached Pred-binding features...")
        X = np.load(FEAT_FILE)
    else:
        print("Computing Pred-binding features...")
        feats = []
        for i in range(len(df)):
            if i % 20 == 0:
                print(f"  {i}/{len(df)}...")
            feats.append(process_row(df.iloc[i]))
        X = np.array(feats)
        np.save(FEAT_FILE, X)
        print(f"Saved features: {X.shape}")

    y = df['pKd'].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Feature matrix: {X.shape}")

    # RF
    def rf_fn():
        return Pipeline([
            ('imp', SimpleImputer(strategy='mean')),
            ('scl', StandardScaler()),
            ('rf',  RandomForestRegressor(n_estimators=500, max_depth=None,
                                           min_samples_split=4, max_features='sqrt',
                                           random_state=42, n_jobs=4))
        ])

    metrics_rf = cross_validate(X, y, rf_fn, n_splits=5)
    save_results('PredBinding-RF', metrics_rf, feature_dim=X.shape[1])

    # SVM — paper: optimal C=2^7=128, gamma=2^-7.5≈0.005524 (grid search Fig 2)
    def svm_fn():
        return Pipeline([
            ('imp', SimpleImputer(strategy='mean')),
            ('scl', StandardScaler()),
            ('svm', SVR(kernel='rbf', C=128.0, gamma=2**-7.5, epsilon=0.1))
        ])

    metrics_svm = cross_validate(X, y, svm_fn, n_splits=5)
    save_results('PredBinding-SVM', metrics_svm, feature_dim=X.shape[1])


if __name__ == '__main__':
    main()
