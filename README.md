# RNA-Ligand Binding Affinity Benchmark

Benchmark of 16 protein-ligand binding affinity methods (15 scripts; PredBinding reports RF and SVM variants) adapted for RNA-ligand complexes.

**Dataset:** PDBbind NA-L subset, 143 RNA-ligand complexes  
**Evaluation:** 5-fold cross-validation, Pearson *r*, Spearman *ρ*, RMSE, MAE  
**Best adapted method:** ESPH (*r* = 0.569)

## Methods Benchmarked

| # | Method | Category | Pearson *r* |
|---|--------|----------|-------------|
| 1 | ESPH | Topology/Math | 0.569 |
| 2 | PredBinding-RF | Sequence-Based | 0.556 |
| 3 | ET-Score-RNA | Contact/Distance | 0.552 |
| 4 | IMCP-SF | Contact/Distance | 0.548 |
| 5 | CAPLA-RNA | Sequence-Based | 0.505 |
| 6 | PredBinding-SVM | Sequence-Based | 0.498 |
| 7 | DeepDTAF-RNA | Sequence-Based | 0.450 |
| 8 | EISA-Score-RNA | Topology/Math | 0.446 |
| 9 | OPRC-GBT | Topology/Math | 0.427 |
| 10 | PerSpect-ML | Topology/Math | 0.322 |
| 11 | OnionNet-RNA | Contact/Distance | 0.317 |
| 12 | GraphscoreDTA-RNA | GNN | 0.267 |
| 13 | PPS-ML | Topology/Math | 0.248 |
| 14 | Pafnucy-RNA | 3D Structure-DL | 0.110 |
| 15 | CL-GNN-RNA | GNN | 0.071 |
| 16 | PointCloud-RNA | 3D Structure-DL | -0.047 |

Null-model RMSE (predicting dataset mean) = 1.563 pK_d units.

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
- EISA-Score uses volumetric 3D density field with 0.5 Å mesh grid and isosurface area computation at 15 isovalue thresholds (240D)
- ET-Score uses inverse-power kernel (1/d²), not exponential decay
- IMCP-SF uses single optimal cutoff of 18 Å (72D), as reported in the original paper
- PPS-ML uses Dijkstra shortest-path hop-count path Laplacian with 100 filtration steps (21,600D)
- PerSpect-ML computes all three Hodge Laplacians (L0, L1, L2) from signed boundary matrices (35,640D)
- OPRC-GBT uses 10 persistent attributes and 30 filtration steps with 10 Å binding-core filter (10,800D)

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

