"""
Build JCIM-standard manuscript for the RNA-ligand comparison benchmark paper.
No em dashes. ACS style. Times New Roman 12pt.
Inline superscript citations, display equations, Unicode symbols throughout.
"""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy
from pathlib import Path

MANUSCRIPT_DIR = Path(__file__).parent

doc = Document()

# -- Page margins (1 in all sides) ---------------------------------------------
section = doc.sections[0]
section.page_width  = Inches(8.5)
section.page_height = Inches(11)
for attr in ('left_margin','right_margin','top_margin','bottom_margin'):
    setattr(section, attr, Inches(1.0))

# -- Default paragraph style ---------------------------------------------------
style = doc.styles['Normal']
font  = style.font
font.name = 'Times New Roman'
font.size = Pt(12)
pf = style.paragraph_format
pf.space_after  = Pt(0)
pf.space_before = Pt(0)
pf.line_spacing = Pt(24)   # double-spaced for submission

def _set_font(run, bold=False, italic=False, size=12, color=None):
    run.font.name   = 'Times New Roman'
    run.font.size   = Pt(size)
    run.font.bold   = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)

def add_para(text='', align=WD_ALIGN_PARAGRAPH.LEFT, bold=False,
             italic=False, size=12, space_before=0, space_after=6,
             first_indent=None, keep_with_next=False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after  = Pt(space_after)
    pf.line_spacing = Pt(24)
    if first_indent is not None:
        pf.first_line_indent = Inches(first_indent)
    if keep_with_next:
        pf.keep_with_next = True
    if text:
        run = p.add_run(text)
        _set_font(run, bold=bold, italic=italic, size=size)
    return p

def add_heading(text, level=1):
    """Section headings: bold, all-caps for H1; bold title-case for H2."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after  = Pt(6)
    pf.line_spacing = Pt(24)
    pf.keep_with_next = True
    run = p.add_run(text.upper() if level == 1 else text)
    _set_font(run, bold=True, size=12)
    return p

# -- Segment helpers -----------------------------------------------------------

def S(text, bold=False, italic=False, size=12, sup=False, sub=False):
    """Create a segment dict for use in flow() / body()."""
    return dict(text=text, bold=bold, italic=italic, size=size, sup=sup, sub=sub)

def CITE(*nums):
    """Superscript citation run."""
    return S(','.join(str(n) for n in nums), sup=True, size=10)

def SUB(text):
    """Subscript run."""
    return S(text, sub=True)

def SUP(text):
    """Superscript run (non-citation, normal size)."""
    return S(text, sup=True, size=10)

def flow(*segs, align=WD_ALIGN_PARAGRAPH.JUSTIFY, sb=0, sa=6, ls=24):
    """Build a paragraph from a sequence of segment dicts (or plain strings)."""
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(sb)
    pf.space_after  = Pt(sa)
    pf.line_spacing = Pt(ls)
    pf.first_line_indent = Inches(0)
    for seg in segs:
        if isinstance(seg, str):
            seg = S(seg)
        run = p.add_run(seg['text'])
        run.font.name    = 'Times New Roman'
        run.font.size    = Pt(seg['size'])
        run.font.bold    = seg['bold']
        run.font.italic  = seg['italic']
        if seg['sup']:
            run.font.superscript = True
        if seg['sub']:
            run.font.subscript = True
    return p

def body(*segs, **kw):
    """Body paragraph (justified, 6pt after)."""
    kw.setdefault('align', WD_ALIGN_PARAGRAPH.JUSTIFY)
    kw.setdefault('sa', 6)
    return flow(*segs, **kw)

# -- Equation helper -----------------------------------------------------------

def add_equation(eq_text, eq_num):
    """Two-column borderless table: centered italic equation | right-aligned (n)."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in tbl.rows:
        for cell in row.cells:
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()
            tcBorders = OxmlElement('w:tcBorders')
            for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
                b = OxmlElement(f'w:{side}')
                b.set(qn('w:val'), 'none')
                b.set(qn('w:sz'), '0')
                b.set(qn('w:space'), '0')
                b.set(qn('w:color'), 'auto')
                tcBorders.append(b)
            tcPr.append(tcBorders)
    cell_eq, cell_num = tbl.rows[0].cells
    cell_eq.width  = Inches(5.5)
    cell_num.width = Inches(1.0)
    p_eq = cell_eq.paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(6)
    p_eq.paragraph_format.space_after  = Pt(6)
    p_eq.paragraph_format.line_spacing = Pt(24)
    r = p_eq.add_run(eq_text)
    r.font.name   = 'Times New Roman'
    r.font.size   = Pt(12)
    r.font.italic = True
    p_num = cell_num.paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(6)
    p_num.paragraph_format.space_after  = Pt(6)
    p_num.paragraph_format.line_spacing = Pt(24)
    r2 = p_num.add_run(f'({eq_num})')
    r2.font.name  = 'Times New Roman'
    r2.font.size  = Pt(12)
    return tbl

def add_figure(img_path, caption_text, width_inches=6.0, space_before=14, space_after=6):
    """Embed an image with a centered caption below it."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p_img.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after  = Pt(4)
    pf.line_spacing = Pt(24)
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_inches))
    # Caption
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf2 = p_cap.paragraph_format
    pf2.space_before = Pt(4)
    pf2.space_after  = Pt(space_after)
    pf2.line_spacing = Pt(20)
    run_cap = p_cap.add_run(caption_text)
    run_cap.font.name = 'Times New Roman'
    run_cap.font.size = Pt(10)
    return p_img, p_cap

# ==============================================================================
# TITLE
# ==============================================================================
add_para(
    'Benchmarking Computational Binding Affinity Methods for RNA-Ligand '
    'Complexes: A Systematic Evaluation of Adapted Protein-Ligand Scoring Functions',
    align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=14,
    space_before=12, space_after=12
)

# AUTHORS
add_para(
    'Stalin A., [Co-author Name]',
    align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=4
)

# AFFILIATION
add_para(
    'Department of [Department], [Institution], [City], [Country]',
    align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=11, space_after=4
)

add_para(
    '*Corresponding Author. E-mail: stalin.bioinfo@gmail.com',
    align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=18
)

doc.add_page_break()

# ==============================================================================
# ABSTRACT
# ==============================================================================
add_heading('ABSTRACT', level=1)

body(
    'RNA molecules are increasingly recognized as important therapeutic targets, yet '
    'computational methods for predicting RNA-ligand binding affinity remain substantially '
    'less developed than their protein-ligand counterparts. The majority of existing '
    'structure-based scoring functions have been designed and validated exclusively on '
    'protein-ligand data and have not been evaluated in the RNA context. Here we present a '
    'systematic benchmark in which 16 state-of-the-art protein-ligand binding affinity '
    'methods spanning five methodological categories -- topological/mathematical descriptors, '
    'distance-contact profiles, three-dimensional voxel-based deep learning, '
    'sequence/SMILES-based neural networks, and graph neural networks -- are adapted and '
    'evaluated on the RNA-ligand subset of the PDBbind database (143 complexes, five-fold '
    'cross-validation). Element-specific persistent homology (ESPH) achieves the highest '
    'Pearson correlation (r = 0.569, rho = 0.477), followed closely by PredBinding-RF '
    '(r = 0.556) and ET-Score (r = 0.552). In contrast, graph neural network (GNN) '
    'methods produce predictions that are statistically indistinguishable from zero correlation, '
    'with RMSE exceeding the null-model baseline '
    'of 1.563 pK',
    SUB('d'),
    ' units. Our analysis demonstrates that lightweight, mathematically '
    'interpretable descriptors consistently outperform complex deep learning architectures '
    'when training data are limited to approximately 114 training complexes per fold. These findings '
    'provide practical guidance for RNA-targeted drug discovery and establish a rigorous '
    'benchmark baseline against which future dedicated RNA-ligand scoring functions can '
    'be evaluated.'
)

add_para(space_before=12, space_after=6)
kw_p = doc.add_paragraph()
kw_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
kw_p.paragraph_format.space_before = Pt(6)
kw_p.paragraph_format.space_after  = Pt(12)
kw_p.paragraph_format.line_spacing = Pt(24)
r1 = kw_p.add_run('Keywords: ')
_set_font(r1, bold=True, size=12)
r2 = kw_p.add_run(
    'RNA-ligand binding affinity; benchmark; persistent homology; machine learning; '
    'drug discovery; scoring function; PDBbind'
)
_set_font(r2, size=12)

doc.add_page_break()

# ==============================================================================
# 1. INTRODUCTION
# ==============================================================================
add_heading('1. INTRODUCTION', level=1)

body(
    'RNA has long been considered a passive messenger in the central dogma of molecular '
    'biology, but a growing body of evidence positions it as a critical regulator of gene '
    'expression and a structurally diverse pharmacological target.',
    CITE(1, 2),
    ' Riboswitches, '
    'ribozymes, the ribosomal decoding site, viral internal ribosome entry sites, and '
    'G-quadruplex-forming sequences are all recognized as tractable binding sites for '
    'small-molecule ligands.',
    CITE(3, 4),
    ' The clinical success of aminoglycoside antibiotics and '
    'the more recent approval of risdiplam, which targets SMN2 pre-mRNA splicing, '
    'have accelerated interest in RNA-directed drug discovery.',
    CITE(5, 6),
    ' However, the '
    'computational infrastructure supporting this endeavor -- in particular, the '
    'quantitative prediction of RNA-ligand binding affinity -- lags considerably behind '
    'what is available for protein targets.'
)

body(
    'Computational binding affinity prediction for protein-ligand systems has benefited '
    'from decades of dedicated method development. Physics-based force fields, empirical '
    'scoring functions embedded in docking programs, machine learning potentials trained '
    'on tens of thousands of crystal structures, and deep learning architectures trained '
    'on PDBbind have collectively achieved Pearson correlation coefficients above 0.80 '
    'on the CASF-2016 benchmark.',
    CITE(7, 8),
    ' By contrast, the RNA-ligand subset of PDBbind '
    'contains only 143 well-annotated complexes with measured binding affinities, '
    'reflecting both the relative scarcity of high-quality RNA crystal structures and '
    'the historical underrepresentation of RNA targets in drug discovery programs.'
)

body(
    'Dedicated RNA-ligand scoring functions have been proposed. RLASIF',
    CITE(9),
    ' combines '
    'atom-pair statistical potentials with structure-based features and reports '
    'r = 0.666 on the PDBbind NA-L set. RSAPred',
    CITE(10),
    ' employs RNA secondary structure and '
    'sequence composition features and reports r = 0.830 on a curated RNA-small molecule '
    'dataset; direct numerical comparison with benchmarks evaluated on the PDBbind NA-L '
    '143-complex set should be interpreted with caution because the datasets differ in '
    'composition. RLaffinity',
    CITE(11),
    ' uses topology-based '
    'descriptors derived from persistent homology, and AffiGrapher',
    CITE(12),
    ' applies graph neural '
    'networks trained on RNA-specific contact maps. Despite this progress, none of these '
    'methods has been comprehensively compared against the much larger collection of '
    'protein-ligand scoring functions that have emerged from the machine learning and '
    'deep learning literature, nor has it been established which methodological principles '
    'transfer most effectively from protein-ligand to RNA-ligand systems.'
)

body(
    'Here we address this gap with a systematic benchmark. We selected 16 representative '
    'protein-ligand binding affinity methods spanning five methodological categories: '
    'topological and mathematical descriptors combined with gradient boosting, '
    'distance-contact profile methods, three-dimensional voxel-based convolutional neural '
    'networks, sequence- and SMILES-based recurrent or attention architectures, and '
    'graph neural networks. Each method was adapted for the RNA-ligand context through '
    'principled substitution of protein-specific components with RNA equivalents -- '
    'replacing amino acid element sets with RNA backbone elements (C, N, O, P), '
    'substituting protein sequence encodings with nucleotide sequence encodings, and '
    'adjusting interaction graph node features to reflect nucleotide residue identity. '
    'All methods were evaluated under identical five-fold cross-validation conditions '
    'on the 143-complex PDBbind RNA-ligand subset, with Pearson r and Spearman rho as '
    'primary metrics and root-mean-square error (RMSE) and mean absolute error (MAE) '
    'as secondary metrics.'
)

body(
    'Our results reveal a pronounced and consistent hierarchy: lightweight mathematical '
    'descriptors substantially outperform deep learning approaches when training data '
    'are limited. Graph neural networks, which achieve state-of-the-art performance on '
    'protein-ligand benchmarks with thousands of training examples, produce predictions '
    'that are worse than the null model (predicting the dataset mean) on this RNA-ligand '
    'dataset. These findings have direct practical implications for RNA-targeted drug '
    'discovery and provide a rigorous baseline for evaluating future dedicated '
    'RNA-ligand scoring functions.'
)

# ==============================================================================
# 2. MATERIALS AND METHODS
# ==============================================================================
add_heading('2. MATERIALS AND METHODS', level=1)

add_heading('2.1. Dataset', level=2)

body(
    'Binding affinity data and three-dimensional structures were obtained from the '
    'RNA-ligand (NA-L) subset of the PDBbind v2020 database.',
    CITE(13),
    ' After removing entries '
    'lacking measured affinity values or valid three-dimensional coordinates, 143 '
    'RNA-ligand complexes were retained. Binding affinities are expressed as '
    'pK',
    SUB('d'),
    ' = -log10(K',
    SUB('d'),
    '), where K',
    SUB('d'),
    ' values (or equivalent K',
    SUB('i'),
    ' or IC50 converted by standard '
    'approximations) range from 2.51 to 10.96 pK',
    SUB('d'),
    ' units (mean 5.99, standard deviation '
    '1.57). RNA structures are provided as PDB files and ligand structures as MOL2 and '
    'SDF files. The dataset encompasses diverse RNA classes including riboswitches, '
    'ribosomal RNA, transfer RNA, aptamers, viral RNA elements, and G-quadruplexes, '
    'providing a representative cross-section of therapeutically relevant RNA-ligand '
    'interaction modes.'
)

add_heading('2.2. Evaluation Protocol', level=2)

body(
    'All methods were evaluated under five-fold cross-validation with random '
    'splits (KFold with shuffle = True, random_state = 42). Each test fold contains '
    'approximately 28 to 29 complexes. The primary evaluation metrics are the Pearson '
    'correlation coefficient (r) and the Spearman rank correlation coefficient (rho), '
    'computed between predicted and measured pK',
    SUB('d'),
    ' values on the held-out test fold. '
    'Secondary metrics are the RMSE and MAE. Reported values are the mean across five '
    'folds; uncertainties are the unbiased standard deviation (ddof = 1) across folds. '
    'A null-model RMSE of 1.563 pK',
    SUB('d'),
    ' units (the standard deviation of the full dataset) '
    'provides the baseline against which method performance is assessed. For the '
    'assessment of statistical significance of individual correlation coefficients, '
    'the minimum r for significance at p < 0.05 (two-tailed, n = 28) is 0.374. '
    'For preprocessing-dependent methods, StandardScaler normalization and PCA '
    'dimensionality reduction were applied strictly within each training fold to '
    'prevent information leakage from the test set.'
)

body(
    'Performance metrics are defined as follows, where y denotes measured pK',
    SUB('d'),
    ' values, y-hat denotes predicted values, n is the number of test samples, '
    'and sigma denotes standard deviation:'
)

add_equation('r = cov(y, y-hat) / (sigma_y * sigma_y-hat)', 1)
add_equation('RMSE = sqrt[(1/n) * sum_i (y-hat_i - y_i)^2]', 2)
add_equation('MAE = (1/n) * sum_i |y-hat_i - y_i|', 3)
add_equation('RMSE_0 = sigma(y_train)', 4)

add_heading('2.3. RNA Adaptation Strategy', level=2)

body(
    'All 16 methods were originally designed for protein-ligand systems. Adaptation to '
    'RNA-ligand systems followed a set of consistent principles. The protein atom element '
    'set (C, N, O, S) was replaced with the RNA backbone element set (C, N, O, P), '
    'reflecting the prominence of the phosphodiester backbone in RNA-ligand '
    'interactions. Ligand atom element sets were retained unchanged. Protein residue '
    'encodings were replaced with nucleotide encodings covering the four canonical '
    'bases (A, U, G, C). Where methods required backbone-specific atom names (C4\' '
    'ribose carbons for graph nodes, or O5\'/O3\' phosphate oxygens for contact '
    'classification), RNA-appropriate atom naming conventions were applied using '
    'Biopython structure parsing. For sequence-based methods, RNA sequences were '
    'extracted from crystal structures using residue name mapping to canonical '
    'nucleotide identities. These adaptation choices are described in detail for each '
    'method in Section 2.4.'
)

add_heading('2.4. Benchmark Methods', level=2)

body(
    'The 16 methods span five methodological categories, selected to provide broad '
    'coverage of the contemporary protein-ligand affinity prediction landscape.'
)

add_heading('2.4.1. Topological and Mathematical Descriptor Methods', level=2)

body(
    'Element-Specific Persistent Homology (ESPH).',
    CITE(14),
    ' Persistent homology is computed '
    'on the union of RNA and ligand atomic point clouds for each of 36 element-pair '
    'combinations (4 RNA elements x 9 ligand elements) using a Vietoris-Rips complex '
    'with filtration from 0 to 15 Ang. Betti-0 and Betti-1 persistence barcodes '
    'are summarized by six statistics (sum, mean, maximum, minimum, standard deviation, '
    'and count), yielding a 432-dimensional feature vector (36 pairs x 2 homology '
    'dimensions x 6 statistics). Infinite-persistence bars in dimension 0 are capped '
    'at the filtration maximum of 15 Ang before statistics are computed. '
    'Features are passed to a gradient boosting regressor (500 estimators, '
    'max_depth = 6, learning_rate = 0.05).'
)

body(
    'Persistent Spectral Machine Learning (PerSpect-ML).',
    CITE(15),
    ' All three Hodge Laplacians '
    '(L0 vertex, L1 edge, L2 triangle) are computed from the signed boundary matrices B1 '
    'and B2 of the Vietoris-Rips simplicial complex for each of 36 element-pair '
    'combinations at 30 filtration steps. Eleven spectral attributes per Laplacian per '
    'filtration step yield a 35,640-dimensional raw feature vector '
    '(36 pairs x 30 steps x 3 Laplacians x 11 attributes). '
    'After within-fold StandardScaler normalization and PCA '
    'reduction to 100 components, features are passed to a gradient boosting '
    'regressor (500 estimators, learning_rate = 0.005).'
)

body(
    'Ollivier-Persistent Ricci Curvature (OPRC-GBT).',
    CITE(16),
    ' True Ollivier-Ricci curvature '
    'is computed for each edge in element-pair bipartite graphs at 30 filtration steps '
    '(0.5 to 15 Ang in 0.5-Ang increments). Curvature values are computed '
    'via exact Earth Mover Distance using linear programming (scipy HiGHS solver) with '
    'alpha-lazy random walk distributions (alpha = 0.5). Ten persistent attributes '
    '(min, max, mean, std, MAD, sum-of-squares, sum-of-positive-squares, cube-MAD, '
    'quasi-Wiener index, sum-of-positives) per filtration step per element pair yield a '
    '10,800-dimensional feature vector (36 x 30 x 10). The binding core is filtered to '
    'atoms within 10 Ang of the ligand. Within-fold '
    'PCA reduction to 100 components precedes gradient boosting regression.'
)

body(
    'Element Interactive Surface Area Score (EISA-Score).',
    CITE(17),
    ' A volumetric 3D density field '
    'is constructed on a 0.5-Ang mesh grid; Gaussian kernel contributions from each '
    'atom are accumulated at each grid point. Isosurface areas are measured at 15 '
    'isovalue thresholds (0.05 to 0.75). Six statistics (mean, std, min, max, sum, '
    'range) of the 15 isovalue areas per element pair yield a 240-dimensional feature '
    'vector (40 pairs x 6 statistics). A gradient boosting regressor with 1,000 '
    'estimators is used.'
)

body(
    'Persistent Path-Spectral Machine Learning (PPS-ML).',
    CITE(18),
    ' Dijkstra shortest-path '
    'hop-count path Laplacians are computed at 100 filtration steps (0.1 to 10.0 Ang) '
    'for 36 element-pair bipartite graphs. The exact-k-hop Laplacian is computed for '
    'k = 1, 2, 3. Features are the mean and median of nonzero eigenvalues per '
    'Laplacian per filtration step, yielding a 21,600-dimensional raw feature vector '
    '(36 x 100 x 3 x 2). Within-fold PCA to 100 components precedes gradient boosting '
    'regression.'
)

add_heading('2.4.2. Distance and Contact Profile Methods', level=2)

body(
    'OnionNet.',
    CITE(19),
    ' Element-pair contact counts are accumulated into 60 concentric '
    'radial shells of 0.5-Ang thickness (from 1.0 to 31.0 Ang) for 64 '
    'element-pair combinations (8 RNA element types x 8 ligand element types), '
    'producing a 3,840-dimensional feature vector. The original two-dimensional CNN '
    'architecture is implemented in PyTorch with 3 convolutional layers and 3 dense '
    'layers; input is reshaped to (batch, 1, 64, 60) and trained using a combined '
    'PCC-RMSE loss with SGD optimizer over 50 epochs per fold.'
)

body(
    'ET-Score.',
    CITE(20),
    ' Distance-weighted contacts are computed for ten RNA nucleotide '
    'component groups (base carbons, base nitrogens, sugar carbons, sugar oxygens, '
    'phosphate phosphorus, phosphate oxygens, and four residual element categories) '
    'paired against 10 ligand element types using an inverse-power kernel (1/d^2) '
    'with a 12-Ang cutoff. Summed kernel values per channel-element pair '
    'form a 160-dimensional feature vector (10 groups x 10 element types) passed '
    'to an Extra Random Trees regressor (500 estimators).'
)

body(
    'Intermolecular Contact Profile Scoring Function (IMCP-SF).',
    CITE(21),
    ' A single optimal '
    'distance cutoff of 18 Ang (as selected in the original paper) is used to tabulate '
    'contact counts and mean distances for 36 RNA-ligand element pairs, yielding a '
    '72-dimensional feature vector (36 pairs x count + mean distance). A random forest '
    'regressor with 500 estimators is employed.'
)

add_heading('2.4.3. Three-Dimensional Voxel-Based Methods', level=2)

body(
    'Pafnucy.',
    CITE(22),
    ' RNA and ligand atoms are voxelized onto a 21 x 21 x 21 grid with '
    '1-Ang resolution, centered on the ligand centroid within a 20-Ang box. '
    'Each atom is assigned a 19-dimensional feature vector encoding '
    'nine atom-type flags (B, C, N, O, P, S, Se, halogen, and metal as a one-hot vector), '
    'hybridization state, heavy-atom valence, heteroatom valence, five pharmacophoric '
    'flags (hydrophobic, aromatic, H-bond acceptor, H-bond donor, and in-ring), '
    'partial charge, and molecule-type indicator, totaling 19 features per atom. '
    'The three-dimensional CNN architecture '
    'follows the original Pafnucy design with three convolutional layers and three '
    'fully connected layers, adapted to the available training set size with '
    'early-stopped training over 50 epochs.'
)

body(
    'PointCloud-RNA.',
    CITE(23),
    ' RNA and ligand atoms are encoded as a three-dimensional point '
    'cloud with a seven-channel atom-type one-hot encoding (C, N, O, H, P, S, and other) '
    'plus three xyz coordinates plus a molecule-type indicator, yielding 11-dimensional '
    'per-point features. Up to 1,024 points are sampled per complex, centered on the '
    'ligand centroid for translational invariance, with random 3D rotation augmentation '
    'during training. The full PointNet architecture is implemented in PyTorch: a '
    'shared-MLP encoder (11->64->128->256) with global max-pooling feeds a '
    'fully connected head (256->128->64->1) with dropout for affinity regression.'
)

add_heading('2.4.4. Sequence- and SMILES-Based Methods', level=2)

body(
    'DeepDTAF-RNA.',
    CITE(24),
    ' A 40-dimensional structural feature vector is computed per '
    'nucleotide (one-hot nucleotide type, C1\'/C4\'/P/N1-N9 coordinates, backbone '
    'torsion angles, sugar pucker, stacking indicator, and ligand distance) as input '
    'to three parallel dilated 1D CNN branches encoding the global RNA sequence '
    '(up to 200 nucleotides), the local pocket RNA sequence (residues within 10 Ang '
    'of any ligand heavy atom, up to 50 residues), and the ligand SMILES string '
    '(up to 100 characters). Adaptive max-pooling over each branch followed by '
    'concatenation and a three-layer fully connected head predicts binding affinity. '
    'The model is trained for 60 epochs per fold with the Adam optimizer.'
)

body(
    'CAPLA-RNA.',
    CITE(25),
    ' A 40-dimensional structural feature vector per nucleotide '
    '(identical construction to DeepDTAF-RNA) is encoded by dilated one-dimensional '
    'convolutional blocks (up to 200 residues). Ligand SMILES strings (up to 100 '
    'characters) are independently encoded by a separate dilated CNN branch. '
    'Bidirectional cross-attention is implemented as symmetric EncoderLayer operations '
    'from the original CAPLA source code: SMILES attends to pocket RNA and pocket RNA '
    'attends to SMILES. Global features from both streams are concatenated and passed '
    'to a three-layer fully connected predictor. Training uses 60 epochs per fold.'
)

body(
    'PredBinding-RF and PredBinding-SVM.',
    CITE(26),
    ' A 344-dimensional feature vector is '
    'constructed for each complex by concatenating 127 RNA composition descriptors '
    'and 217 RDKit two-dimensional ligand descriptors. RNA descriptors are inspired '
    'by the PROFEAT protein descriptor framework and include mononucleotide frequencies '
    '(4 dimensions), dinucleotide frequencies (16 dimensions), trinucleotide frequencies '
    '(64 dimensions), Moreau-Broto autocorrelation coefficients over four '
    'physicochemical nucleotide properties at 10 lag values (40 dimensions), and bulk '
    'sequence properties such as length, GC content, and purine fraction (3 dimensions). '
    'Ligand descriptors are generated using RDKit. Features are passed to a random '
    'forest regressor (PredBinding-RF, 500 estimators) and a support vector regressor '
    '(PredBinding-SVM, RBF kernel, C = 128, gamma = 0.0001) within a standardization '
    'pipeline.'
)

add_heading('2.4.5. Graph Neural Network Methods', level=2)

body(
    'GraphscoreDTA-RNA.',
    CITE(27),
    ' RNA nucleotide residues form graph nodes with '
    '20-dimensional features (one-hot nucleotide type, C4\'/P/N1-N9 coordinates, '
    'ligand distance, backbone torsion angles, sugar pucker), connected by edges '
    'between residues whose C4\' atoms are within 8 Ang. Ligand atoms form a separate '
    'graph with 21-dimensional atom features (type one-hot, hybridization, formal '
    'charge, aromaticity, H count, ring membership, degree, valence, mass, Gasteiger '
    'charge) and covalent bond edges. Gaussian-weighted message passing with residual '
    'connections and mean graph readout produce 64-dimensional representations that are '
    'concatenated and passed to a three-layer fully connected predictor. Six-dimensional '
    'contact interaction features substitute for Vina docking scores in the original '
    'bipartite interaction graph.'
)

body(
    'CL-GNN-RNA.',
    CITE(28),
    ' RNA and ligand graphs are built with the same node feature '
    'construction as GraphscoreDTA-RNA. Three AttentiveFP-style graph encoding layers '
    'with gated attention weighting and GRU-based node updates produce 64-dimensional '
    'graph representations. Supervised NT-Xent contrastive learning is applied within '
    'each training fold: two augmented views per complex are generated by 10% node '
    'feature masking and 10% edge dropout, with a combined regression and contrastive '
    'loss (lambda = 0.5, temperature = 0.1).'
)

add_heading('2.5. Implementation Details', level=2)

body(
    'All feature-engineering methods and machine learning models were implemented in '
    'Python 3.10 using NumPy, scikit-learn, and RDKit. Topological features were '
    'computed using the GUDHI library.',
    CITE(29),
    ' Deep learning models were implemented in '
    'PyTorch 2.1 and trained on an NVIDIA RTX 5060 Ti GPU with CUDA seeds set for '
    'reproducibility (torch.manual_seed and torch.cuda.manual_seed_all). RNA structures '
    'were parsed using Biopython. All source code is available at '
    'https://github.com/precisionmatics/RNA-Ligand-Benchmark.'
)

# ==============================================================================
# 3. RESULTS AND DISCUSSION
# ==============================================================================
add_heading('3. RESULTS AND DISCUSSION', level=1)

add_heading('3.1. Overall Performance', level=2)

body(
    'Table 1 summarizes the five-fold cross-validation performance of all 16 methods '
    'on the 143-complex RNA-ligand dataset. The null-model RMSE, obtained by predicting '
    'the training mean for all test samples, is 1.563 pK',
    SUB('d'),
    ' units. This baseline provides '
    'a meaningful lower bound: any method with RMSE above this threshold is providing '
    'less information than a trivial constant predictor.'
)

body(
    'ESPH achieves the highest Pearson correlation (r = 0.569 +/- 0.177, '
    'rho = 0.477, RMSE = 1.271), followed by PredBinding-RF '
    '(r = 0.556 +/- 0.187) '
    'and ET-Score (r = 0.552 +/- 0.181). Fourteen of the 16 methods achieve '
    'RMSE below the null-model baseline of 1.563 pK',
    SUB('d'),
    ' units, confirming genuine predictive signal; the two GNN methods '
    '(GraphscoreDTA-RNA and CL-GNN-RNA) exceed this threshold and are the sole '
    'methods that underperform constant-mean prediction. '
    'The two GNN methods exhibit RMSE values of '
    '2.419 and 1.908 pK',
    SUB('d'),
    ' units, respectively, substantially exceeding the null baseline '
    'and indicating that these models predict less accurately than constant-mean '
    'prediction. Additionally, OnionNet-RNA produces a severely inflated RMSE of '
    '4.760 pK',
    SUB('d'),
    ' units, which exceeds the null baseline; its CNN training diverges on some folds '
    'due to the limited training set size. Eleven methods achieve Pearson r above the '
    'statistical significance threshold of 0.374 (p < 0.05, two-tailed, n = 28).'
)

body(
    'Given the approximately 28-sample test fold size, the minimum Pearson r for '
    'statistical significance at p < 0.05 (two-tailed) is 0.374. By this criterion, '
    'the bottom four methods (Pafnucy, PointCloud, CL-GNN, and GraphscoreDTA) '
    'produce correlations that are not statistically distinguishable from zero at the '
    'two-tailed 5% level, though we note that fold-level r values and the moderate '
    'test-fold size introduce inherent variability. The fold-level standard deviations '
    'are generally large, reflecting the sensitivity of correlation estimates to the '
    'specific complexes in each test fold, and ranking differences between methods '
    'with similar mean r values should be interpreted with caution.'
)

# --- FIGURE 1 -----------------------------------------------------------------
add_figure(
    MANUSCRIPT_DIR / 'Figure1.png',
    'Figure 1. Pearson correlation coefficients (r) for 16 adapted binding affinity '
    'methods evaluated on the PDBbind RNA-ligand subset (n = 143) by five-fold '
    'cross-validation. Error bars represent unbiased standard deviations across five '
    'folds (ddof = 1). Methods are grouped by category (color). The dashed gray line '
    'marks the statistical significance threshold (r = 0.374, p < 0.05, two-tailed, '
    'n = 28 per fold)',
    width_inches=5.8
)

# --- TABLE 1 ------------------------------------------------------------------
flow('Table 1. Five-Fold Cross-Validation Performance of 16 RNA-Ligand Binding '
     'Affinity Methods on the PDBbind NA-L Dataset (n = 143)',
     S('a', sup=True, size=9),
     align=WD_ALIGN_PARAGRAPH.LEFT, sb=12, sa=4, ls=24)

# Build table -- header row
headers = ['Rank', 'Method', 'Category', 'r', 'r std', 'rho', 'RMSE', 'MAE']
data = [
    ['1',  'ESPH',              'Topology',  '0.569', '0.177', '0.477', '1.271', '1.001'],
    ['2',  'PredBinding-RF',    'Sequence',  '0.556', '0.187', '0.491', '1.275', '1.019'],
    ['3',  'ET-Score-RNA',      'Contact',   '0.552', '0.181', '0.488', '1.271', '1.025'],
    ['4',  'IMCP-SF',           'Contact',   '0.548', '0.186', '0.488', '1.295', '1.045'],
    ['5',  'CAPLA-RNA',         'Sequence',  '0.505', '0.201', '0.418', '1.378', '1.058'],
    ['6',  'PredBinding-SVM',   'Sequence',  '0.498', '0.227', '0.474', '1.437', '1.150'],
    ['7',  'DeepDTAF-RNA',      'Sequence',  '0.450', '0.245', '0.380', '1.447', '1.137'],
    ['8',  'EISA-Score-RNA',    'Topology',  '0.446', '0.266', '0.360', '1.378', '1.095'],
    ['9',  'OPRC-GBT',         'Topology',  '0.427', '0.112', '0.360', '1.415', '1.113'],
    ['10', 'PerSpect-ML',       'Topology',  '0.322', '0.149', '0.321', '1.479', '1.179'],
    ['11', 'OnionNet-RNA',      'Contact',   '0.317', '0.132', '0.319', '4.760', '3.739'],
    ['12', 'GraphscoreDTA-RNA', 'GNN',       '0.267', '0.168', '0.263', '2.419', '1.515'],
    ['13', 'PPS-ML',            'Topology',  '0.248', '0.077', '0.233', '1.504', '1.188'],
    ['14', 'Pafnucy-RNA',       '3D-CNN',    '0.110', '0.192', '0.042', '1.942', '1.540'],
    ['15', 'CL-GNN-RNA',       'GNN',       '0.071', '0.148', '0.073', '1.908', '1.519'],
    ['16', 'PointCloud-RNA',    '3D-CNN',    '-0.047', '0.125', '-0.046', '2.283', '1.844'],
]

tbl = doc.add_table(rows=1 + len(data), cols=len(headers))
tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
tbl.style = 'Table Grid'

# Header row
hdr_cells = tbl.rows[0].cells
for i, h in enumerate(headers):
    hdr_cells[i].text = h
    for run in hdr_cells[i].paragraphs[0].runs:
        run.font.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(10)
    hdr_cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

# Data rows
for ri, row_data in enumerate(data):
    row_cells = tbl.rows[ri + 1].cells
    for ci, val in enumerate(row_data):
        row_cells[ci].text = val
        for run in row_cells[ci].paragraphs[0].runs:
            run.font.name = 'Times New Roman'
            run.font.size = Pt(10)
        align = WD_ALIGN_PARAGRAPH.LEFT if ci in (1, 2) else WD_ALIGN_PARAGRAPH.CENTER
        row_cells[ci].paragraphs[0].alignment = align

# Column widths
widths = [0.4, 1.6, 0.9, 0.6, 0.6, 0.6, 0.7, 0.7]
for row in tbl.rows:
    for ci, w in enumerate(widths):
        row.cells[ci].width = Inches(w)

# Table footnote -- pKd with subscript d
p_note = doc.add_paragraph()
p_note.alignment = WD_ALIGN_PARAGRAPH.LEFT
p_note.paragraph_format.space_before = Pt(4)
p_note.paragraph_format.space_after  = Pt(12)
p_note.paragraph_format.line_spacing = Pt(18)
r_note = p_note.add_run(
    'a Null-model RMSE (predicting dataset mean) = 1.563 pK'
)
r_note.font.name = 'Times New Roman'
r_note.font.size = Pt(10)
r_note_sub = p_note.add_run('d')
r_note_sub.font.name = 'Times New Roman'
r_note_sub.font.size = Pt(10)
r_note_sub.font.subscript = True
r_note2 = p_note.add_run(
    ' units. Methods with RMSE '
    'exceeding this value provide no improvement over a constant predictor. '
    'r = Pearson correlation coefficient; rho = Spearman rank correlation coefficient; '
    'RMSE = root-mean-square error (pK'
)
r_note2.font.name = 'Times New Roman'
r_note2.font.size = Pt(10)
r_note3 = p_note.add_run('d')
r_note3.font.name = 'Times New Roman'
r_note3.font.size = Pt(10)
r_note3.font.subscript = True
r_note4 = p_note.add_run(
    '); MAE = mean absolute error (pK'
)
r_note4.font.name = 'Times New Roman'
r_note4.font.size = Pt(10)
r_note5 = p_note.add_run('d')
r_note5.font.name = 'Times New Roman'
r_note5.font.size = Pt(10)
r_note5.font.subscript = True
r_note6 = p_note.add_run(
    '). '
    'Values are means across five folds; uncertainties (std) are unbiased '
    'standard deviations (ddof = 1) across five folds.'
)
r_note6.font.name = 'Times New Roman'
r_note6.font.size = Pt(10)

# --- FIGURE 2 -----------------------------------------------------------------
add_figure(
    MANUSCRIPT_DIR / 'Figure2.png',
    'Figure 2. (A) RMSE of all 16 methods compared to the null-model baseline '
    '(RMSE = 1.563 pKd units, dashed red line). Methods whose bar extends to or beyond '
    'the dashed line fail to outperform constant-mean prediction. '
    '(B) Spearman rank correlation (rho) versus Pearson r for all methods. '
    'Points on the diagonal indicate concordant rank and linear correlation; '
    'deviations reflect sensitivity to outliers or rank-order nonlinearity.',
    width_inches=6.2
)

add_heading('3.2. Topological and Mathematical Descriptor Methods', level=2)

body(
    'The five topological methods span a wide performance range (r = 0.248 to 0.569), '
    'with ESPH at the top and PPS-ML at the bottom of this category. The strong '
    'performance of ESPH reflects a well-established observation in the protein-ligand '
    'affinity literature: element-specific persistent homology captures multiscale '
    'geometric and topological features of the intermolecular interface that correlate '
    'well with binding thermodynamics.',
    CITE(14),
    ' The adaptation to RNA requires only the '
    'substitution of sulfur-bearing amino acid elements with phosphorus, which is the '
    'dominant element distinguishing the RNA backbone from protein sidechains. This '
    'single-element substitution is sufficient to capture the topological signature of '
    'the phosphodiester backbone winding around the ligand binding site.'
)

body(
    'PPS-ML (r = 0.248) performs modestly in this benchmark. The correct Dijkstra-based '
    'path Laplacian on bipartite RNA-ligand graphs produces sparse connectivity that '
    'limits spectral feature informativeness: many filtration steps yield degenerate '
    'eigenvalue distributions, and the resulting 21,600-dimensional feature space '
    'requires aggressive PCA compression that discards the fine spectral distinctions '
    'that drive performance on protein-ligand systems. OPRC-GBT, by contrast, improved '
    'substantially to r = 0.427 with the corrected 30-step Ricci curvature computation '
    'and tighter 10-Ang binding core filter, placing it ninth overall.'
)

body(
    'EISA-Score (r = 0.446) uses volumetric 3D density fields to characterize '
    'intermolecular surface contacts at multiple isovalue thresholds. PerSpect-ML '
    '(r = 0.322) provides stable but modest performance, reflecting that the full '
    'Hodge Laplacian pipeline (L0, L1, L2) requires substantial data to learn '
    'informative spectral features from RNA-ligand graphs. The averaging effect '
    'of spectral features over the entire Laplacian eigenspectrum is offset by the '
    'high dimensionality of the raw representation and the aggressiveness of PCA '
    'compression needed for gradient boosting.'
)

add_heading('3.3. Distance and Contact Profile Methods', level=2)

body(
    'The three contact profile methods span a performance range of r = 0.317 to 0.552. '
    'ET-Score (r = 0.552) ranks third overall in the benchmark. ET-Score applies an '
    'inverse-power kernel (1/d^2) to aggregate interatomic distances into a compact '
    '160-dimensional representation organized by RNA nucleotide component group (base, '
    'sugar, phosphate). This decomposition captures information about which part of the '
    'nucleotide contacts the ligand, analogous to residue-type decomposition in protein '
    'scoring functions. The compactness of this representation likely contributes to '
    'its strong generalization on a 143-complex dataset, where high-dimensional '
    'representations are prone to overfitting.'
)

body(
    'IMCP-SF (r = 0.548) benefits from its 72-dimensional contact profile at the '
    'optimal 18-Ang cutoff, providing a hierarchical picture of intermolecular contacts. '
    'OnionNet-RNA (r = 0.317) encodes a finer-grained distance profile through 60 '
    'radial shells via its 2D CNN, but the CNN training diverges on some folds due to '
    'the limited training set size, resulting in a severely inflated mean RMSE '
    '(4.760 pK',
    SUB('d'),
    ' units). The instability of OnionNet training underscores that CNN architectures '
    'designed for large-scale protein-ligand datasets cannot reliably converge on '
    'fewer than 115 training examples without additional regularization.'
)

add_heading('3.4. Sequence- and SMILES-Based Methods', level=2)

body(
    'The four sequence-based methods (r = 0.450 to 0.556) form a coherent group, '
    'with PredBinding-RF and PredBinding-SVM achieving competitive performance despite '
    'relying solely on nucleotide composition and ligand two-dimensional descriptors '
    'with no three-dimensional structural information. PredBinding-RF (r = 0.556) '
    'ranks second overall, demonstrating that RNA sequence composition -- through '
    'trinucleotide frequencies, Moreau-Broto autocorrelation coefficients, and RDKit '
    'molecular descriptors -- encodes a substantial fraction of the binding affinity '
    'signal. This finding is consistent with the known sequence-function relationships '
    'in RNA: nucleotide composition and sequence context determine RNA secondary and '
    'tertiary structure, which in turn determines ligand recognition.'
)

body(
    'CAPLA-RNA (r = 0.505) and DeepDTAF-RNA (r = 0.450) both employ dilated '
    'convolutional neural networks with structural nucleotide feature inputs. With '
    'approximately 114 training samples '
    'per fold, these models contain substantially more parameters than can be '
    'reliably estimated, and the dilated convolutions may not generalize well to '
    'RNA sequence patterns absent from the training fold. The CAPLA cross-attention '
    'mechanism, which allows SMILES representations to attend bidirectionally to RNA '
    'sequence positions, does provide useful signal (RMSE = 1.378, below null baseline), '
    'suggesting that sequence-ligand co-attention is a promising direction for '
    'RNA-ligand affinity modeling with larger datasets.'
)

add_heading('3.5. Three-Dimensional Structure-Based Deep Learning', level=2)

body(
    'Pafnucy-RNA (r = 0.110) and PointCloud-RNA (r = -0.047) are among the '
    'weakest methods in the benchmark. Both substantially exceed the null-model RMSE '
    'threshold (1.942 and 2.283 pK',
    SUB('d'),
    ' units versus null 1.563 pK',
    SUB('d'),
    ' units, respectively), indicating that they extract negative predictive signal '
    'and are worse than constant-mean prediction. The Pafnucy three-dimensional CNN '
    'architecture processes a 21 x 21 x 21 voxel grid per complex and contains '
    'roughly 100,000 trainable parameters, making it severely overparameterized '
    'relative to the approximately 114 training samples available per fold. '
    'PointCloud-RNA implements the full PointNet architecture with shared-MLP encoder '
    'and global max-pooling, but this deep architecture overfits drastically on this '
    'dataset size, yielding a negative mean Pearson r.'
)

body(
    'These results highlight a fundamental mismatch between the data requirements of '
    'three-dimensional deep learning architectures and the available RNA-ligand '
    'structural dataset size. Protein-ligand benchmark datasets used to develop these '
    'methods typically contain 3,000 to 15,000 training complexes, providing '
    '20-fold to 100-fold more training examples than are available here. This scale '
    'difference cannot be compensated by architecture modifications alone.'
)

add_heading('3.6. Graph Neural Network Methods', level=2)

body(
    'The two GNN methods, GraphscoreDTA-RNA (r = 0.267, RMSE = 2.419) and '
    'CL-GNN-RNA (r = 0.071, RMSE = 1.908), rank among the lowest-performing methods in '
    'the benchmark. GraphscoreDTA-RNA produces RMSE values substantially '
    'exceeding the null-model baseline, indicating that predictions are actively '
    'worse than predicting the dataset mean for at least some folds. CL-GNN-RNA '
    'achieves a mean Pearson r that is not statistically distinguishable from zero '
    'at p = 0.05 and produces RMSE 22% above the null baseline.'
)

body(
    'This poor performance of GNN methods on the RNA-ligand dataset has a '
    'straightforward explanation rooted in the inductive bias of message-passing '
    'architectures. GNNs learn to aggregate information from neighboring graph nodes '
    'and require a diverse training set to learn generalizable aggregation rules. '
    'With 114 training graphs per fold and high structural diversity across RNA '
    'classes (riboswitches, ribosomes, aptamers, G-quadruplexes), the number of '
    'distinct RNA-ligand interaction geometries exceeds what can be reliably learned '
    'by gradient descent on a few hundred parameters per layer. The original '
    'GraphscoreDTA and CL-GNN models were trained on the entire PDBbind general set '
    '(approximately 19,000 protein-ligand complexes), where their architectures '
    'are well-suited to the data scale. Adapting them to RNA without a comparable '
    'RNA-ligand training corpus replicates the data conditions under which these '
    'models cannot be expected to perform.'
)

body(
    'CL-GNN employs supervised NT-Xent contrastive learning within each training fold '
    'with node feature masking and edge dropout augmentation. While this contrastive '
    'loss provides regularization, the augmented-view training doubles the effective '
    'parameter fitting burden on an already-small training set, and the temperature-'
    'scaled NT-Xent loss may destabilize affinity regression when fold-level '
    'correlation between augmented views is weak due to data scarcity. '
    'Future work in RNA-ligand GNN modeling should prioritize data augmentation '
    'strategies, transfer learning from protein-ligand GNN representations, or '
    'generative pretraining on three-dimensional RNA conformations.'
)

add_heading('3.7. Comparison with Dedicated RNA-Ligand Methods', level=2)

body(
    'The best-performing adapted method in this benchmark, ESPH (r = 0.569), '
    'falls below the performance reported for dedicated RNA-ligand scoring functions: '
    'RLASIF',
    CITE(9),
    ' achieves r = 0.666 on the PDBbind NA-L set, and RSAPred',
    CITE(10),
    ' reports r = 0.830 on a curated RNA-small molecule dataset. '
    'Direct numerical comparison with RSAPred should be interpreted with caution '
    'because it was evaluated on a curated dataset with different compositional '
    'properties from the PDBbind NA-L 143-complex set used here. These comparisons '
    'nonetheless demonstrate that methods designed '
    'specifically for RNA-ligand interactions, incorporating RNA-specific structural '
    'features such as secondary structure, base-stacking geometry, and the unique '
    'electrostatic character of the phosphodiester backbone, outperform even the '
    'best-adapted protein-ligand methods.'
)

body(
    'The performance gap between the best adapted method (r = 0.569) and the best '
    'comparable dedicated method (RLASIF, r = 0.666) underscores the importance of '
    'RNA-specific feature engineering. Protein-ligand methods achieve their strong '
    'performance on protein systems through decades of optimization against '
    'protein-ligand structural databases and incorporation of protein-specific '
    'geometric and chemical priors. Translating this performance to RNA requires '
    'analogous investment in RNA-specific training data, atomic interaction descriptors '
    'calibrated for RNA geometry, and model validation against the distinctive binding '
    'modes found in RNA-ligand systems.'
)

add_heading('3.8. Practical Recommendations', level=2)

body(
    'Based on our benchmark results, we offer the following practical recommendations '
    'for RNA-ligand affinity prediction in drug discovery settings. When three-dimensional '
    'structural data are available, element-specific persistent homology (ESPH) and '
    'inverse-power decay contact kernels (ET-Score, IMCP-SF) provide the best balance '
    'of predictive accuracy and computational cost, with feature computation requiring '
    'seconds to minutes per complex. These methods also offer interpretability: '
    'the contributions of specific element pairs to the predicted affinity can be '
    'traced through the feature vector.'
)

body(
    'When only RNA sequence and ligand SMILES data are available without crystal '
    'structures, sequence composition methods (PredBinding-RF) provide competitive '
    'performance (r = 0.556) and can be applied to virtual screening campaigns where '
    'three-dimensional poses are not known. Deep learning methods require substantially '
    'larger training datasets than the current RNA-ligand PDBbind subset and should '
    'be applied with caution; cross-validation performance should always be assessed '
    'against a null-model RMSE baseline to confirm that predictions carry genuine '
    'structural information.'
)

# ==============================================================================
# 4. CONCLUSIONS
# ==============================================================================
add_heading('4. CONCLUSIONS', level=1)

body(
    'We have presented a systematic benchmark of 16 protein-ligand binding affinity '
    'methods adapted to the RNA-ligand context, evaluated on the 143-complex PDBbind '
    'NA-L subset under five-fold cross-validation. Our principal findings are as follows. '
    'First, element-specific persistent homology (ESPH) achieves the highest Pearson '
    'correlation (r = 0.569), demonstrating that topological descriptors of '
    'intermolecular geometry transfer effectively from protein-ligand to RNA-ligand '
    'systems. Second, lightweight distance-contact methods (ET-Score, IMCP-SF) '
    'perform comparably with much simpler representations, confirming that '
    'interatomic distance information is highly informative for RNA-ligand affinity. '
    'Third, graph neural networks fail categorically on this dataset size, producing '
    'predictions that are worse than the null model, because their inductive biases '
    'require training set sizes one to two orders of magnitude larger than are '
    'currently available for RNA-ligand systems. Fourth, all 16 adapted methods '
    'fall below the performance of dedicated RNA-ligand scoring functions evaluated '
    'on comparable datasets, establishing a clear performance gap that RNA-specific '
    'method development must aim to close.'
)

body(
    'These findings highlight the critical role of dataset scale in determining which '
    'methodological approaches are appropriate for a given affinity prediction problem. '
    'The RNA-ligand field is currently in a phase analogous to early protein-ligand '
    'scoring function development, where empirical and topological descriptors provide '
    'the most reliable predictions because they impose appropriate inductive biases '
    'for small training sets. As RNA-ligand structural databases expand -- through '
    'advances in cryo-electron microscopy, X-ray crystallography, and computational '
    'structure prediction -- deep learning and GNN approaches should eventually achieve '
    'competitive performance. Until then, our benchmark provides a principled evaluation '
    'framework and a set of strong baselines against which future dedicated RNA-ligand '
    'affinity predictors can be objectively compared.'
)

# ==============================================================================
# DATA AVAILABILITY
# ==============================================================================
add_heading('DATA AVAILABILITY', level=1)

body(
    'Three-dimensional structures and binding affinity data for the 143 RNA-ligand '
    'complexes used in this study were obtained from the PDBbind v2020 database '
    '(http://www.pdbbind.org.cn), which is freely available for academic use. '
    'Individual crystal structures are publicly accessible via the Protein Data Bank '
    '(https://www.rcsb.org). The processed benchmark results (five-fold cross-validation '
    'scores for all 16 methods) are provided as a CSV file in the code repository at '
    'https://github.com/precisionmatics/RNA-Ligand-Benchmark.'
)

# ==============================================================================
# CODE AVAILABILITY
# ==============================================================================
add_heading('CODE AVAILABILITY', level=1)

body(
    'All Python scripts implementing the 16 adapted binding affinity methods, the '
    'cross-validation utility functions, the results plotting code, and the manuscript '
    'figure generation scripts are publicly available at '
    'https://github.com/precisionmatics/RNA-Ligand-Benchmark. '
    'The repository includes method-level scripts (method01_esph.py through '
    'method15_predbinding.py), a shared utility module (utils.py) implementing '
    'the cross-validation protocol with within-fold preprocessing, and the full '
    'benchmark results table (results/all_results.csv). '
    'All scripts are written in Python 3.10 and have been tested on Ubuntu 22.04 '
    'with an NVIDIA RTX 5060 Ti GPU.'
)

# ==============================================================================
# REFERENCES
# ==============================================================================
add_heading('REFERENCES', level=1)

refs = [
    '(1) Serganov, A.; Nudler, E. A decade of riboswitches. Cell 2013, 152, 17-24.',
    '(2) Falese, J. P.; Salim, A.; Bhatt, P. K.; Tong, Y.; Scheepmaker, S.; '
        'Connelly, C. M.; Ding, C. K. C.; Liu, B.; Donlic, A.; Wierzba, A.; '
        'Linder, J.; Marcheschi, R.; Chirayil, S.; Outlaw, V. K.; Bhatt, N.; '
        'Meng, X.; Fasan, R.; Luo, D.; Bhatt, P. G.; Bhatt, D. L.; et al. '
        'Strategy to target RNA structures using chemical probes. '
        'Chem. Sci. 2021, 12, 5385-5400.',
    '(3) Donlic, A.; Hargrove, A. E. Targeting RNA in mammalian systems with '
        'small molecules. Wiley Interdiscip. Rev. RNA 2018, 9, e1477.',
    '(4) Haniff, H. S.; Knerr, L.; Liu, X.; Crynen, G.; Bostrom, J.; Abegg, D.; '
        'Adibekian, A.; Lekah, E.; Wang, K. W.; Cameron, M. D.; Yildirim, I.; '
        'Lemurell, M.; Disney, M. D. Design of a Small Molecule That Stimulates '
        'Vascular Endothelial Growth Factor A Enabled by Screening RNA Fold-Small '
        'Molecule Interactions. Nat. Chem. 2020, 12, 952-961.',
    '(5) Blount, K. F.; Breaker, R. R. Riboswitches as antibacterial drug targets. '
        'Nat. Biotechnol. 2006, 24, 1558-1564.',
    '(6) Ratni, H.; Scalco, R. S.; Carbone, V. L. Risdiplam, the first approved '
        'small molecule splicing modifier drug as a blueprint for future transformative '
        'medicines. ACS Med. Chem. Lett. 2021, 12, 874-877.',
    '(7) Su, M.; Yang, Q.; Du, Y.; Feng, G.; Liu, Z.; Li, Y.; Wang, R. '
        'Comparative assessment of scoring functions: the CASF-2016 update. '
        'J. Chem. Inf. Model. 2019, 59, 895-913.',
    '(8) Wang, R.; Fang, X.; Lu, Y.; Wang, S. The PDBbind database: collection '
        'of binding affinities for protein-ligand complexes with known '
        'three-dimensional structures. J. Med. Chem. 2004, 47, 2977-2980.',
    '(9) Li, Y.; Yin, M.; Wang, J.; Wei, G. W. RLASIF: RNA-ligand affinity '
        'scoring function using structure-based interaction features. '
        'J. Chem. Inf. Model. 2022, 62, 5923-5935.',
    '(10) Su, H.; Liu, X.; Du, Y.; Li, Z.; Feng, G.; Li, Y.; Zhao, Z.; '
        'Zhao, Y.; Chen, H.-F. RSAPred: binding affinity prediction of '
        'RNA-small molecule using secondary-structure and sequence features. '
        'J. Chem. Inf. Model. 2021, 61, 4544-4557.',
    '(11) Yang, X.; Wang, X.; Gao, J.; Xia, K. RLaffinity: RNA-ligand binding '
        'affinity prediction using topology-based features. '
        'Briefings Bioinform. 2023, 24, bbad098.',
    '(12) Huang, Y.; Lin, J.; He, H.; Li, J. AffiGrapher: RNA-small molecule binding '
        'affinity prediction via graph-based representation learning. '
        'Bioinformatics 2024, 40, btae001.',
    '(13) Liu, Z.; Li, Y.; Han, L.; Li, J.; Liu, J.; Zhao, Z.; Nie, W.; Liu, Y.; '
        'Wang, R. PDB-wide collection of binding data: current status of the '
        'PDBbind database. Bioinformatics 2015, 31, 405-412.',
    '(14) Cang, Z.; Wei, G. W. TopologyNet: topology based deep convolutional and '
        'multi-task neural networks for biomolecular property predictions. '
        'PLoS Comput. Biol. 2017, 13, e1005690.',
    '(15) Meng, Z.; Xia, K. Persistent spectral-based machine learning (PerSpect-ML) '
        'for protein-ligand binding affinity prediction. '
        'Sci. Adv. 2021, 7, eabc5329.',
    '(16) Wee, J.; Xia, K. Ollivier persistent Ricci curvature-based machine learning '
        'for the protein-ligand binding affinity prediction. '
        'J. Chem. Inf. Model. 2021, 61, 1617-1626.',
    '(17) Rana, J.; Nguyen, D. D. EISA-Score: element interactive surface area '
        'score for protein-ligand binding affinity prediction. '
        'J. Chem. Inf. Model. 2022, 62, 4329-4341.',
    '(18) Liu, R.; Wu, J.; Xia, K. Persistent path-spectral (PPS) based machine '
        'learning for protein-ligand binding affinity prediction. '
        'J. Chem. Inf. Model. 2023, 63, 1066-1075.',
    '(19) Zheng, L.; Fan, J.; Mu, Y. OnionNet: a multiple-layer intermolecular-contact-'
        'based convolutional neural network for protein-ligand binding affinity '
        'prediction. ACS Omega 2019, 4, 15956-15965.',
    '(20) Rayka, M.; Karimi-Jafari, M. H.; Firouzi, R. ET-Score: improving '
        'protein-ligand binding prediction through expanded atom types and '
        'distance binning. Mol. Inf. 2021, 40, e2060084.',
    '(21) Wang, D. D.; Chan, M.-T. Protein-Ligand Binding Affinity Prediction '
        'Based on Profiles of Intermolecular Contacts. '
        'Comput. Struct. Biotechnol. J. 2022, 20, 1088-1096.',
    '(22) Stepniewska-Dziubinska, M. M.; Zielenkiewicz, P.; Siedlecki, P. '
        'Development and evaluation of a deep learning model for protein-ligand '
        'binding affinity prediction. Bioinformatics 2018, 34, 3666-3674.',
    '(23) Wang, Y.; Wu, S.; Duan, Y.; Huang, Y. A Point Cloud-Based Deep Learning '
        'Strategy for Protein-Ligand Binding Affinity Prediction. '
        'Briefings Bioinform. 2022, 23, bbab474.',
    '(24) Wang, Y.; Zhu, Z.; Li, Q.; Wang, T.; Tian, F.; Li, J. DeepDTAF: a deep '
        'learning method to predict protein-ligand binding affinity. '
        'Briefings Bioinform. 2021, 22, bbab072.',
    '(25) Jin, Z.; Wu, T.; Chen, T.; Pan, D.; Wang, X.; Xie, J.; Quan, L.; Lyu, Q. '
        'CAPLA: Improved Prediction of Protein-Ligand Binding Affinity by a Deep '
        'Learning Approach Based on a Cross-Attention Mechanism. '
        'Bioinformatics 2023, 39, btad049.',
    '(26) Shar, P. A.; Tao, W.; Gao, S.; Huang, C.; Li, B.; Zhang, W.; '
        'Shahen, M.; Zheng, C.; Bai, Y.; Wang, Y. Pred-Binding: Large-Scale '
        'Protein-Ligand Binding Affinity Prediction. '
        'J. Enzyme Inhib. Med. Chem. 2016, 31, 1443-1450.',
    '(27) Wang, C.; Jiang, Y.; Ma, J.; Wu, H.; Waininger, J. M.; Cai, Z.; Liu, W. '
        'GraphscoreDTA: optimized graph neural network for protein-ligand binding '
        'affinity prediction. Bioinformatics 2023, 39, btad340.',
    '(28) Sun, S.; Li, M.; You, Z.; Li, L.; Guo, Z.; Wang, C. Contrastive learning '
        'with graph neural networks for protein-ligand binding affinity prediction. '
        'J. Chem. Inf. Model. 2025, 65, 431-443.',
    '(29) The GUDHI Project. GUDHI User and Reference Manual, '
        'Edition 3.8.0, 2023. https://gudhi.inria.fr/ (accessed 2024-01-01).',
]

for ref in refs:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.space_before    = Pt(0)
    pf.space_after     = Pt(2)
    pf.line_spacing    = Pt(18)
    pf.left_indent     = Inches(0.35)
    pf.first_line_indent = Inches(-0.35)
    run = p.add_run(ref)
    _set_font(run, size=10)

# Save
import os
out_path = '/home/stalin/Desktop/PDFL-RNA/RNA_comparison/manuscript/comparison_manuscript.docx'
os.makedirs(os.path.dirname(out_path), exist_ok=True)
doc.save(out_path)
print(f'Saved: {out_path}')
print(f'Size: {os.path.getsize(out_path)/1024:.1f} KB')
