"""
Method 11: DeepDTAF — Dilated CNN with 40D structural per-nucleotide features (RNA-ligand)
Adapted from Wang et al., Briefings in Bioinformatics 2021.

Original DeepDTAF uses precomputed 40D physicochemical features per protein residue (PT_FEATURE_SIZE=40).
This adaptation computes equivalent 40D structural features per RNA nucleotide from PDB:
  [0:4]   one-hot nucleotide type (A,C,G,U)
  [4]     base-pair status (0 placeholder — no RNAfold dep.)
  [5]     accessibility placeholder (0)
  [6:9]   C1' coords normalised by dataset mean/std
  [9:12]  C4' coords normalised
  [12:15] P coords normalised
  [15:18] N1/N9 coords normalised
  [18]    distance to ligand centroid (normalised 0–1, capped at 50 Å)
  [19:25] backbone torsions alpha,beta,gamma,delta,epsilon,zeta (radians, 0 if atoms missing)
  [25]    base stacking indicator (C4'–C4' ≤ 6 Å)
  [26]    solvent exposure (nearby C4' count / 10, capped at 1)
  [27]    sugar pucker (C3'-endo=1 if delta in 0–1.5 rad)
  [28]    glycosidic chi torsion (radians)
  [29:40] zero-padding (11D)
Total: 40D.

Architecture (faithful to original DeepDTAF):
  Branch 1 (global RNA): Linear(40→128) → 4 × DilatedParllelResidualBlockA → AdaptiveMaxPool → 128D
  Branch 2 (pocket RNA, within 10Å):  Linear(40→128) → 3 × plain Conv1d → AdaptiveMaxPool → 128D
  Branch 3 (SMILES): Embedding(64,128) → 3 × DilatedParllelResidualBlockB → AdaptiveMaxPool → 128D
  Concat 384D → FC(384→128→64→1)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr
from rdkit import Chem
from Bio.PDB import PDBParser, calc_dihedral
import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/stalin/Desktop/PDFL-RNA/RNA_comparison')
from utils import load_dataset, save_results

# ── constants ─────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

PT_FEATURE_SIZE = 40   # per-nucleotide feature dimension (matches original DeepDTAF)
SEQ_LEN    = 200       # max global RNA nucleotides
POCKET_LEN = 50        # max pocket RNA nucleotides (within 10 Å of ligand)
SMILES_LEN = 150       # max SMILES characters (matches original CAPLA/DeepDTAF)

# DeepDTAF original SMILES character vocabulary (64 chars, unchanged)
CHAR_SMI_SET = {
    "(": 1,  ".": 2,  "0": 3,  "2": 4,  "4": 5,  "6": 6,  "8": 7,  "@": 8,
    "B": 9,  "D": 10, "F": 11, "H": 12, "L": 13, "N": 14, "P": 15, "R": 16,
    "T": 17, "V": 18, "Z": 19, "\\": 20, "b": 21, "d": 22, "f": 23, "h": 24,
    "l": 25, "n": 26, "r": 27, "t": 28, "#": 29, "%": 30, ")": 31, "+": 32,
    "-": 33, "/": 34, "1": 35, "3": 36, "5": 37, "7": 38, "9": 39, "=": 40,
    "A": 41, "C": 42, "E": 43, "G": 44, "I": 45, "K": 46, "M": 47, "O": 48,
    "S": 49, "U": 50, "W": 51, "Y": 52, "[": 53, "]": 54, "a": 55, "c": 56,
    "e": 57, "g": 58, "i": 59, "m": 60, "o": 61, "s": 62, "u": 63, "y": 64,
}
CHAR_SMI_SET_LEN = len(CHAR_SMI_SET)  # 64

RNA_MAP = {
    'A': 'A', 'U': 'U', 'G': 'G', 'C': 'C', 'T': 'U',
    'ADE': 'A', 'URA': 'U', 'GUA': 'G', 'CYT': 'C',
    'DA': 'A', 'DT': 'U', 'DG': 'G', 'DC': 'C',
}
PURINE = {'A', 'G'}

_PARSER = PDBParser(QUIET=True)


# ── 40D structural feature extraction ─────────────────────────────────────────

def _get_ligand_centroid(mol2_path, sdf_path):
    """Return 3D centroid of ligand heavy atoms, or zeros on failure."""
    mol = None
    try:
        m = Chem.MolFromMol2File(str(mol2_path), removeHs=True, sanitize=False)
        if m is not None:
            mol = m
    except Exception:
        pass
    if mol is None and sdf_path and Path(str(sdf_path)).exists():
        try:
            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
            mols = [m for m in suppl if m is not None]
            if mols:
                mol = mols[0]
        except Exception:
            pass
    if mol is None:
        return np.zeros(3, dtype=np.float32)
    try:
        conf = mol.GetConformer()
        coords = np.array([[conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z]
                           for i in range(mol.GetNumAtoms())], dtype=np.float32)
        return coords.mean(0)
    except Exception:
        return np.zeros(3, dtype=np.float32)


def _safe_dih(a, b, c, d):
    """Compute dihedral angle in radians; return 0.0 on failure."""
    try:
        return float(calc_dihedral(a.get_vector(), b.get_vector(),
                                   c.get_vector(), d.get_vector()))
    except Exception:
        return 0.0


def extract_rna_40d(pdb_path, mol2_path, sdf_path, pocket_cutoff=None):
    """
    Extract 40D structural per-nucleotide features from an RNA PDB.

    Parameters
    ----------
    pdb_path : str | Path
    mol2_path : str | Path
    sdf_path  : str | Path
    pocket_cutoff : float | None
        If given, also return a boolean list indicating which nucleotides are
        within `pocket_cutoff` Å of the ligand centroid.

    Returns
    -------
    feats : list[np.ndarray shape (40,)]  — one per nucleotide
    pocket_mask : list[bool] | None
    """
    struct   = _PARSER.get_structure('rna', str(pdb_path))
    centroid = _get_ligand_centroid(mol2_path, sdf_path)

    # Collect RNA residues in chain order
    residues = []
    for chain in struct.get_chains():
        for res in chain.get_residues():
            if res.resname.strip() in RNA_MAP:
                residues.append(res)

    # Pre-gather C4' coords (used for stacking / contact / pocket mask)
    c4p_coords = []
    for res in residues:
        try:
            c4p_coords.append(res["C4'"].get_coord().copy())
        except KeyError:
            c4p_coords.append(None)

    # Normalise 3D coords by global C4' mean/std across this structure
    valid = [c for c in c4p_coords if c is not None]
    if valid:
        all_c4p  = np.array(valid, dtype=np.float32)
        cm       = all_c4p.mean(0)
        cs       = all_c4p.std(0) + 1e-8
    else:
        cm = np.zeros(3, dtype=np.float32)
        cs = np.ones(3, dtype=np.float32)

    # Pocket mask
    pocket_mask = None
    if pocket_cutoff is not None:
        pocket_mask = []
        for c in c4p_coords:
            if c is not None:
                pocket_mask.append(bool(np.linalg.norm(c - centroid) <= pocket_cutoff))
            else:
                pocket_mask.append(False)

    feats = []
    for i, res in enumerate(residues):
        nt     = RNA_MAP[res.resname.strip()]
        anames = {a.name: a for a in res.get_atoms()}

        # ── [0:4] one-hot nucleotide type
        onehot = [float(nt == x) for x in 'ACGU']

        # ── [4] base-pair (placeholder)
        # ── [5] accessibility (placeholder)
        bp_acc = [0.0, 0.0]

        # ── [6:18] normalised 3D coords of key atoms (4 atoms × 3D = 12D)
        def gc(name):
            if name in anames:
                return ((anames[name].get_coord() - cm) / cs).astype(np.float32)
            return np.zeros(3, dtype=np.float32)

        c1p    = gc("C1'")
        c4p_n  = gc("C4'")
        p_n    = gc('P')
        nbase  = gc('N9') if nt in PURINE else gc('N1')

        # ── [18] distance to ligand centroid, normalised (cap at 50 Å → 1.0)
        c4p_raw = c4p_coords[i]
        if c4p_raw is not None:
            dist_lig = float(np.linalg.norm(c4p_raw - centroid))
        else:
            dist_lig = 0.0
        dist_lig_norm = min(dist_lig / 50.0, 1.0)

        # ── [19:25] backbone torsions: alpha, beta, gamma, delta, epsilon, zeta
        tors = [0.0] * 6

        # alpha: O3'(i-1) – P – O5' – C5'
        if i > 0 and 'P' in anames and "O5'" in anames and "C5'" in anames:
            pa = {a.name: a for a in residues[i - 1].get_atoms()}
            if "O3'" in pa:
                tors[0] = _safe_dih(pa["O3'"], anames['P'], anames["O5'"], anames["C5'"])

        # beta: P – O5' – C5' – C4'
        if all(k in anames for k in ["P", "O5'", "C5'", "C4'"]):
            tors[1] = _safe_dih(anames['P'], anames["O5'"], anames["C5'"], anames["C4'"])

        # gamma: O5' – C5' – C4' – C3'
        if all(k in anames for k in ["O5'", "C5'", "C4'", "C3'"]):
            tors[2] = _safe_dih(anames["O5'"], anames["C5'"], anames["C4'"], anames["C3'"])

        # delta: C5' – C4' – C3' – O3'
        if all(k in anames for k in ["C5'", "C4'", "C3'", "O3'"]):
            tors[3] = _safe_dih(anames["C5'"], anames["C4'"], anames["C3'"], anames["O3'"])

        # epsilon: C4' – C3' – O3' – P(i+1)   zeta: C3' – O3' – P(i+1) – O5'(i+1)
        if i < len(residues) - 1:
            na = {a.name: a for a in residues[i + 1].get_atoms()}
            if all(k in anames for k in ["C4'", "C3'", "O3'"]) and 'P' in na:
                tors[4] = _safe_dih(anames["C4'"], anames["C3'"], anames["O3'"], na['P'])
            if all(k in anames for k in ["C3'", "O3'"]) and 'P' in na and "O5'" in na:
                tors[5] = _safe_dih(anames["C3'"], anames["O3'"], na['P'], na["O5'"])

        # ── [25] base stacking: any other C4' within 6 Å
        stacked = 0.0
        if c4p_raw is not None:
            for j, cj in enumerate(c4p_coords):
                if j != i and cj is not None and np.linalg.norm(c4p_raw - cj) <= 6.0:
                    stacked = 1.0
                    break

        # ── [26] solvent exposure: #C4' contacts within 8 Å, capped/normalised
        contact_count = 0
        if c4p_raw is not None:
            for j, cj in enumerate(c4p_coords):
                if j != i and cj is not None and np.linalg.norm(c4p_raw - cj) <= 8.0:
                    contact_count += 1
        contact_norm = min(contact_count / 10.0, 1.0)

        # ── [27] sugar pucker: C3'-endo ≈ delta in (0, 1.5) rad
        sugar_pucker = 1.0 if 0.0 < tors[3] < 1.5 else 0.0

        # ── [28] glycosidic chi torsion: O4'–C1'–N9–C8 (purines) or O4'–C1'–N1–C2
        chi = 0.0
        if nt in PURINE and all(k in anames for k in ["O4'", "C1'", 'N9', 'C8']):
            chi = _safe_dih(anames["O4'"], anames["C1'"], anames['N9'], anames['C8'])
        elif all(k in anames for k in ["O4'", "C1'", 'N1', 'C2']):
            chi = _safe_dih(anames["O4'"], anames["C1'"], anames['N1'], anames['C2'])

        # ── [29:40] 11D zero-padding
        pad = [0.0] * 11

        feat = (onehot + bp_acc
                + list(c1p) + list(c4p_n) + list(p_n) + list(nbase)
                + [dist_lig_norm] + tors
                + [stacked, contact_norm, sugar_pucker, chi]
                + pad)
        assert len(feat) == 40, f"Bug: got {len(feat)} features"
        feats.append(np.array(feat, dtype=np.float32))

    return feats, pocket_mask


def build_feature_matrix(pdb_path, mol2_path, sdf_path,
                          max_len=SEQ_LEN, pocket_cutoff=None, max_pocket_len=POCKET_LEN):
    """
    Return padded global (max_len × 40) and pocket (max_pocket_len × 40) feature arrays.
    If pocket_cutoff is None the pocket array is all zeros.
    """
    feats, pmask = extract_rna_40d(pdb_path, mol2_path, sdf_path,
                                    pocket_cutoff=pocket_cutoff)

    # Global array
    global_arr = np.zeros((max_len, PT_FEATURE_SIZE), dtype=np.float32)
    for k, f in enumerate(feats[:max_len]):
        global_arr[k] = f

    # Pocket array
    pocket_arr = np.zeros((max_pocket_len, PT_FEATURE_SIZE), dtype=np.float32)
    if pmask is not None:
        pkt_feats = [f for f, m in zip(feats, pmask) if m]
        for k, f in enumerate(pkt_feats[:max_pocket_len]):
            pocket_arr[k] = f

    return global_arr, pocket_arr


# ── SMILES encoding (identical to original DeepDTAF) ──────────────────────────

def get_ligand_smiles(mol2_path, sdf_path):
    """Return RDKit canonical SMILES from mol2 or sdf, empty string on failure."""
    mol = None
    try:
        m = Chem.MolFromMol2File(str(mol2_path), removeHs=True, sanitize=False)
        if m is not None:
            mol = m
    except Exception:
        pass
    if mol is None and sdf_path and Path(str(sdf_path)).exists():
        try:
            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
            mols = [m for m in suppl if m is not None]
            if mols:
                mol = mols[0]
        except Exception:
            pass
    if mol is None:
        return ''
    try:
        return Chem.MolToSmiles(mol)
    except Exception:
        return ''


def label_smiles(smiles, max_len=SMILES_LEN):
    """Encode SMILES as integer array using DeepDTAF vocabulary. Unknown chars → 0."""
    arr = np.zeros(max_len, dtype=np.int64)
    for i, ch in enumerate(smiles[:max_len]):
        arr[i] = CHAR_SMI_SET.get(ch, 0)  # 0 for unknown (e.g. ':')
    return arr


# ── DeepDTAF model blocks (faithful to original) ─────────────────────────────

class _Squeeze(nn.Module):
    def forward(self, x):
        return x.squeeze(-1)


class _CDilated(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, d=1):
        super().__init__()
        padding = int((kSize - 1) / 2) * d
        self.conv = nn.Conv1d(nIn, nOut, kSize, stride=stride,
                              padding=padding, bias=False, dilation=d)

    def forward(self, x):
        return self.conv(x)


class DilatedParllelResidualBlockA(nn.Module):
    """5-branch dilated residual block (dilation 1,2,4,8,16). Used for global RNA."""
    def __init__(self, nIn, nOut, add=True):
        super().__init__()
        n    = int(nOut / 5)
        n1   = nOut - 4 * n
        self.c1  = nn.Conv1d(nIn, n, 1, padding=0)
        self.br1 = nn.Sequential(nn.BatchNorm1d(n), nn.PReLU())
        self.d1  = _CDilated(n, n1, 3, 1, 1)
        self.d2  = _CDilated(n, n,  3, 1, 2)
        self.d4  = _CDilated(n, n,  3, 1, 4)
        self.d8  = _CDilated(n, n,  3, 1, 8)
        self.d16 = _CDilated(n, n,  3, 1, 16)
        self.br2 = nn.Sequential(nn.BatchNorm1d(nOut), nn.PReLU())
        if nIn != nOut:
            add = False
        self.add = add

    def forward(self, x):
        o = self.br1(self.c1(x))
        d1, d2, d4, d8, d16 = self.d1(o), self.d2(o), self.d4(o), self.d8(o), self.d16(o)
        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8
        add4 = add3 + d16
        out = torch.cat([d1, add1, add2, add3, add4], dim=1)
        if self.add:
            out = x + out
        return self.br2(out)


class DilatedParllelResidualBlockB(nn.Module):
    """4-branch dilated residual block (dilation 1,2,4,8). Used for SMILES."""
    def __init__(self, nIn, nOut, add=True):
        super().__init__()
        n   = int(nOut / 4)
        n1  = nOut - 3 * n
        self.c1  = nn.Conv1d(nIn, n, 1, padding=0)
        self.br1 = nn.Sequential(nn.BatchNorm1d(n), nn.PReLU())
        self.d1  = _CDilated(n, n1, 3, 1, 1)
        self.d2  = _CDilated(n, n,  3, 1, 2)
        self.d4  = _CDilated(n, n,  3, 1, 4)
        self.d8  = _CDilated(n, n,  3, 1, 8)
        self.br2 = nn.Sequential(nn.BatchNorm1d(nOut), nn.PReLU())
        if nIn != nOut:
            add = False
        self.add = add

    def forward(self, x):
        o = self.br1(self.c1(x))
        d1, d2, d4, d8 = self.d1(o), self.d2(o), self.d4(o), self.d8(o)
        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8
        out = torch.cat([d1, add1, add2, add3], dim=1)
        if self.add:
            out = x + out
        return self.br2(out)


class DeepDTAF_RNA(nn.Module):
    """
    DeepDTAF adapted for RNA-ligand with 40D structural features.

    Inputs:
      seq : FloatTensor (N, SEQ_LEN, 40)    — global RNA 40D features
      pkt : FloatTensor (N, POCKET_LEN, 40) — pocket RNA 40D features
      smi : LongTensor  (N, SMILES_LEN)     — SMILES integer encoding
    Output:
      FloatTensor (N,)
    """
    def __init__(self):
        super().__init__()

        smi_embed_size = 128
        seq_embed_size = 128
        seq_oc = 128
        pkt_oc = 128
        smi_oc = 128

        # Project 40D → 128D (matches original nn.Linear(PT_FEATURE_SIZE, seq_embed_size))
        self.seq_embed = nn.Linear(PT_FEATURE_SIZE, seq_embed_size)

        # Branch 1: global RNA — 4 × BlockA → AdaptiveMaxPool → 128D
        layers_seq = []
        ic = seq_embed_size
        for oc in [32, 64, 64, seq_oc]:
            layers_seq.append(DilatedParllelResidualBlockA(ic, oc))
            ic = oc
        layers_seq.append(nn.AdaptiveMaxPool1d(1))
        layers_seq.append(_Squeeze())
        self.conv_seq = nn.Sequential(*layers_seq)

        # Branch 2: pocket RNA — 3 × plain Conv1d (matches original conv_pkt) → 128D
        layers_pkt = []
        ic = seq_embed_size
        for oc in [32, 64, pkt_oc]:
            layers_pkt.append(nn.Conv1d(ic, oc, 3, padding=1))
            layers_pkt.append(nn.BatchNorm1d(oc))
            layers_pkt.append(nn.PReLU())
            ic = oc
        layers_pkt.append(nn.AdaptiveMaxPool1d(1))
        layers_pkt.append(_Squeeze())
        self.conv_pkt = nn.Sequential(*layers_pkt)

        # Branch 3: SMILES — Embedding + 3 × BlockB → AdaptiveMaxPool → 128D
        self.smi_embed = nn.Embedding(CHAR_SMI_SET_LEN + 1, smi_embed_size, padding_idx=0)
        layers_smi = []
        ic = smi_embed_size
        for oc in [32, 64, smi_oc]:
            layers_smi.append(DilatedParllelResidualBlockB(ic, oc))
            ic = oc
        layers_smi.append(nn.AdaptiveMaxPool1d(1))
        layers_smi.append(_Squeeze())
        self.conv_smi = nn.Sequential(*layers_smi)

        self.cat_dropout = nn.Dropout(0.2)
        self.classifier  = nn.Sequential(
            nn.Linear(seq_oc + pkt_oc + smi_oc, 128),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(128, 64),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(64, 1),
            nn.PReLU(),
        )

    def forward(self, seq, pkt, smi):
        # seq: (N, L_seq, 40) → embed → (N, 128, L_seq) → conv_seq → (N, 128)
        seq_e = self.seq_embed(seq)                    # (N, L, 128)
        seq_e = seq_e.transpose(1, 2)                  # (N, 128, L)
        seq_v = self.conv_seq(seq_e)                   # (N, 128)

        # pkt: (N, L_pkt, 40) → same embed → conv_pkt → (N, 128)
        pkt_e = self.seq_embed(pkt)
        pkt_e = pkt_e.transpose(1, 2)
        pkt_v = self.conv_pkt(pkt_e)                   # (N, 128)

        # smi: (N, L_smi) → embedding → (N, 128, L_smi) → conv_smi → (N, 128)
        smi_e = self.smi_embed(smi)                    # (N, L, 128)
        smi_e = smi_e.transpose(1, 2)                  # (N, 128, L)
        smi_v = self.conv_smi(smi_e)                   # (N, 128)

        cat = torch.cat([seq_v, pkt_v, smi_v], dim=1)  # (N, 384)
        cat = self.cat_dropout(cat)
        out = self.classifier(cat)
        return out.squeeze(-1)


# ── training utility ──────────────────────────────────────────────────────────

def train_fold(X_seq_tr, X_pkt_tr, X_smi_tr, y_tr,
               X_seq_te, X_pkt_te, X_smi_te, y_te,
               n_epochs=80, seed=42, batch_size=16, lr=1e-3):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    ds = TensorDataset(
        torch.FloatTensor(X_seq_tr),
        torch.FloatTensor(X_pkt_tr),
        torch.LongTensor(X_smi_tr),
        torch.FloatTensor(y_tr),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    num_workers=0, pin_memory=(DEVICE.type == 'cuda'))

    model   = DeepDTAF_RNA().to(DEVICE)
    opt     = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched   = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                            epochs=n_epochs,
                                            steps_per_epoch=len(dl))
    loss_fn = nn.MSELoss()

    for ep in range(n_epochs):
        model.train()
        for seq_b, pkt_b, smi_b, y_b in dl:
            seq_b = seq_b.to(DEVICE)
            pkt_b = pkt_b.to(DEVICE)
            smi_b = smi_b.to(DEVICE)
            y_b   = y_b.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(seq_b, pkt_b, smi_b), y_b)
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        pred = model(
            torch.FloatTensor(X_seq_te).to(DEVICE),
            torch.FloatTensor(X_pkt_te).to(DEVICE),
            torch.LongTensor(X_smi_te).to(DEVICE),
        ).cpu().numpy()
    return pred


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} complexes | Device: {DEVICE}")

    # ── Feature extraction
    print("Extracting 40D RNA structural features + SMILES …")
    X_seq_list, X_pkt_list, X_smi_list, ys = [], [], [], []

    for idx, row in df.iterrows():
        if idx % 20 == 0:
            print(f"  {idx}/{len(df)} …")
        try:
            global_arr, pocket_arr = build_feature_matrix(
                row['rna_pdb'], row['lig_mol2'], row['lig_sdf'],
                max_len=SEQ_LEN, pocket_cutoff=10.0, max_pocket_len=POCKET_LEN,
            )
        except Exception as e:
            print(f"  WARNING: {row['pdb']} feature extraction failed: {e} — using zeros")
            global_arr  = np.zeros((SEQ_LEN,    PT_FEATURE_SIZE), dtype=np.float32)
            pocket_arr  = np.zeros((POCKET_LEN, PT_FEATURE_SIZE), dtype=np.float32)

        smiles   = get_ligand_smiles(row['lig_mol2'], row['lig_sdf'])
        smi_enc  = label_smiles(smiles, SMILES_LEN)

        X_seq_list.append(global_arr)
        X_pkt_list.append(pocket_arr)
        X_smi_list.append(smi_enc)
        ys.append(row['pKd'])

    X_seq = np.stack(X_seq_list)   # (N, SEQ_LEN, 40)
    X_pkt = np.stack(X_pkt_list)   # (N, POCKET_LEN, 40)
    X_smi = np.stack(X_smi_list)   # (N, SMILES_LEN)
    y     = np.array(ys, dtype=np.float32)
    print(f"X_seq: {X_seq.shape}, X_pkt: {X_pkt.shape}, X_smi: {X_smi.shape}")

    # ── 5-fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    prs, srs, rmses, maes = [], [], [], []

    for fold, (tr, te) in enumerate(kf.split(X_seq)):
        print(f"  Fold {fold + 1}/5 …")
        pred = train_fold(
            X_seq[tr], X_pkt[tr], X_smi[tr], y[tr],
            X_seq[te], X_pkt[te], X_smi[te], y[te],
            seed=42 + fold,
        )
        pr, _   = pearsonr(y[te], pred)
        sr, _   = spearmanr(y[te], pred)
        rmse    = np.sqrt(mean_squared_error(y[te], pred))
        mae     = np.mean(np.abs(y[te] - pred))
        prs.append(pr); srs.append(sr); rmses.append(rmse); maes.append(mae)
        print(f"    r={pr:.4f}  RMSE={rmse:.4f}  rho={sr:.4f}")

    metrics = {
        'pearson_r':      np.mean(prs),
        'pearson_r_std':  np.std(prs, ddof=1),
        'spearman_r':     np.mean(srs),
        'spearman_r_std': np.std(srs, ddof=1),
        'rmse':           np.mean(rmses),
        'rmse_std':       np.std(rmses, ddof=1),
        'mae':            np.mean(maes),
        'mae_std':        np.std(maes, ddof=1),
    }
    save_results('DeepDTAF-RNA', metrics, feature_dim=PT_FEATURE_SIZE, y=y)


if __name__ == '__main__':
    main()
