# RNA-Ligand Binding Affinity Benchmark

Benchmark of 16 protein-ligand binding affinity methods adapted for RNA-ligand complexes.

**Dataset:** PDBbind NA-L subset, 143 RNA-ligand complexes  
**Evaluation:** 5-fold cross-validation, Pearson *r*, Spearman *ρ*, RMSE, MAE  
**Best adapted method:** ESPH (*r* = 0.585)

## Methods Benchmarked

| # | Method | Category | Pearson *r* |
|---|--------|----------|-------------|
| 1 | ESPH | Topology/Math | 0.585 |
| 2 | ET-Score-RNA | Contact/Distance | 0.568 |
| 3 | PredBinding-RF | Sequence-Based | 0.556 |
| 4 | IMCP-SF | Contact/Distance | 0.530 |
| 5 | CAPLA-RNA | Sequence-Based | 0.505 |
| 6 | PredBinding-SVM | Sequence-Based | 0.498 |
| 7 | PPS-ML | Topology/Math | 0.479 |
| 8 | EISA-Score-RNA | Topology/Math | 0.475 |
| 9 | DeepDTAF-RNA | Sequence-Based | 0.450 |
| 10 | OnionNet-RNA | Contact/Distance | 0.421 |
| 11 | PerSpect-ML | Topology/Math | 0.420 |
| 12 | Pafnucy-RNA | 3D Structure-DL | 0.363 |
| 13 | PointCloud-RNA | 3D Structure-DL | 0.336 |
| 14 | OPRC-GBT | Topology/Math | 0.307 |
| 15 | GraphscoreDTA-RNA | GNN | 0.267 |
| 16 | CL-GNN-RNA | GNN | 0.071 |

Null-model RMSE (predicting dataset mean) = 1.5685 pK_d units.

## Repository Structure

```
method01_esph.py          Element-specific persistent homology (ESPH)
method02_imcp.py          Intermolecular contact profile (IMCP-SF)
method03_onionnet.py      Radial shell contact counts (OnionNet)
method04_etscore.py       Exponential decay contact kernel (ET-Score)
method05_eisa.py          Element interactive surface area (EISA-Score)
method06_perspect.py      Persistent spectral ML (PerSpect-ML)
method07_pps.py           Persistent path-spectral ML (PPS-ML)
method08_pafnucy.py       3D CNN voxel grid (Pafnucy)
method09_pointcloud.py    Point cloud statistics (PointCloud)
method10_oprc.py          Ollivier-Ricci curvature (OPRC-GBT)
method11_deepdtaf.py      Dilated CNN sequence model (DeepDTAF)
method12_capla.py         Cross-attention sequence model (CAPLA)
method13_graphscore.py    Graph neural network (GraphscoreDTA)
method14_clgnn.py         Contrastive GNN (CL-GNN)
method15_predbinding.py   Sequence + 2D ligand descriptors (PredBinding)
utils.py                  Cross-validation, preprocessing, result saving
plot_results.py           Generate comparison figures
results/all_results.csv   Final benchmark results (all 16 methods)
manuscript/               Manuscript build scripts (python-docx)
```

## Key Methodological Notes

- All preprocessing (StandardScaler, PCA) is applied **inside** cross-validation folds to prevent data leakage
- Standard deviations across folds use `ddof=1` (unbiased)
- Deep learning methods use both `torch.manual_seed` and `torch.cuda.manual_seed_all` for reproducibility
- ESPH infinite-persistence H0 bars are capped at 15 Å (filtration maximum) before statistics
- EISA-Score uses Gaussian RBF kernel `exp(-ηd²)` as specified in the original paper

## Requirements

```
python >= 3.10
numpy, scipy, scikit-learn, pandas, rdkit
gudhi                    # persistent homology (ESPH, PerSpect, PPS)
torch >= 2.1             # deep learning methods
torch-geometric          # GNN methods
biopython                # structure parsing
xgboost, lightgbm
python-docx              # manuscript generation
```

## Citation

Stalin A. et al. Benchmarking Computational Binding Affinity Methods for RNA-Ligand Complexes:
A Systematic Evaluation of Adapted Protein-Ligand Scoring Functions. *J. Chem. Inf. Model.* 2026, submitted.
