"""Generate comparison figures for all 16 methods."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

df = pd.read_csv('/home/stalin/Desktop/PDFL-RNA/RNA_comparison/results/all_results.csv')
df = df.sort_values('pearson_r', ascending=False).reset_index(drop=True)

# Category colors
CATS = {
    'Topology/Math-GBT': ['ESPH', 'PerSpect-ML', 'PPS-ML', 'OPRC-GBT', 'EISA-Score-RNA'],
    'Contact/Distance':  ['IMCP-SF', 'ET-Score-RNA', 'OnionNet-RNA'],
    '3D Structure-DL':   ['Pafnucy-RNA', 'PointCloud-RNA'],
    'Sequence-Based':    ['DeepDTAF-RNA', 'CAPLA-RNA', 'PredBinding-RF', 'PredBinding-SVM'],
    'GNN':               ['GraphscoreDTA-RNA', 'CL-GNN-RNA'],
}
COLORS = {
    'Topology/Math-GBT': '#2196F3',
    'Contact/Distance':  '#4CAF50',
    '3D Structure-DL':   '#FF9800',
    'Sequence-Based':    '#9C27B0',
    'GNN':               '#F44336',
}

def get_cat(method):
    for cat, methods in CATS.items():
        if method in methods:
            return cat
    return 'Other'

df['category'] = df['method'].apply(get_cat)
df['color']    = df['category'].map(COLORS)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# --- Plot 1: Pearson r bar chart ---
ax = axes[0]
bars = ax.barh(range(len(df)), df['pearson_r'], xerr=df['pearson_r_std'],
               color=df['color'], capsize=3, edgecolor='white', linewidth=0.5, height=0.7)
ax.set_yticks(range(len(df)))
ax.set_yticklabels(df['method'], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Pearson r (5-fold CV)', fontsize=11)
ax.set_title('RNA-Ligand Affinity Prediction:\nMethod Comparison (n=143)', fontsize=12, fontweight='bold')
ax.axvline(0, color='black', linewidth=0.5)
ax.set_xlim(-0.05, 0.85)
# Annotate values
for i, (r, std) in enumerate(zip(df['pearson_r'], df['pearson_r_std'])):
    ax.text(r + std + 0.01, i, f'{r:.3f}', va='center', fontsize=8)
# Legend
patches = [mpatches.Patch(color=COLORS[c], label=c) for c in COLORS]
ax.legend(handles=patches, loc='lower right', fontsize=8, framealpha=0.9)
ax.grid(axis='x', alpha=0.3)

# --- Plot 2: Spearman r vs RMSE scatter ---
ax2 = axes[1]
for cat in CATS:
    sub = df[df['category'] == cat]
    ax2.scatter(sub['spearman_r'], sub['rmse'], c=COLORS[cat], s=80, label=cat,
                edgecolors='black', linewidths=0.5, zorder=5)
    for _, row in sub.iterrows():
        ax2.annotate(row['method'].replace('-RNA', '').replace('PredBinding-', 'PB-'),
                     (row['spearman_r'], row['rmse']),
                     textcoords='offset points', xytext=(4, 2), fontsize=7)
ax2.set_xlabel('Spearman ρ', fontsize=11)
ax2.set_ylabel('RMSE (pKd units)', fontsize=11)
ax2.set_title('Spearman ρ vs RMSE\n(top-left = best)', fontsize=12, fontweight='bold')
ax2.legend(fontsize=8, framealpha=0.9)
ax2.grid(alpha=0.3)
ax2.invert_yaxis()

plt.tight_layout()
out = '/home/stalin/Desktop/PDFL-RNA/RNA_comparison/results/comparison_figure.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved: {out}")

# --- Print summary table ---
print("\n=== FINAL RESULTS (sorted by Pearson r) ===")
print(f"{'Rank':<5} {'Method':<22} {'r':<8} {'±':<8} {'ρ':<8} {'RMSE':<8} {'MAE':<8} {'Category'}")
print('-' * 90)
for i, row in df.iterrows():
    print(f"{i+1:<5} {row['method']:<22} {row['pearson_r']:.4f}   {row['pearson_r_std']:.4f}   "
          f"{row['spearman_r']:.4f}   {row['rmse']:.4f}   {row['mae']:.4f}   {row['category']}")
