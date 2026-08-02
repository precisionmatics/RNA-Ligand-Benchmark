"""
Generate publication-quality figures for the RNA-ligand comparison manuscript.
Outputs Figure1.png and Figure2.png at 300 Dpi in the manuscript/ directory.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from pathlib import Path

OUT_DIR = Path(__file__).parent
RESULTS = '/home/stalin/Desktop/PDFL-RNA/RNA_comparison/results/all_results.csv'

df = pd.read_csv(RESULTS)
df = df.sort_values('pearson_r', ascending=False).reset_index(drop=True)

CATS = {
    'Topology/Math':   ['ESPH', 'PPS-ML', 'EISA-Score-RNA', 'PerSpect-ML', 'OPRC-GBT'],
    'Contact/Distance':['ET-Score-RNA', 'IMCP-SF', 'OnionNet-RNA'],
    'Sequence-Based':  ['PredBinding-RF', 'CAPLA-RNA', 'PredBinding-SVM', 'DeepDTAF-RNA'],
    '3D Structure-DL': ['Pafnucy-RNA', 'PointCloud-RNA'],
    'GNN':             ['GraphscoreDTA-RNA', 'CL-GNN-RNA'],
}
COLORS = {
    'Topology/Math':   '#1565C0',
    'Contact/Distance':'#2E7D32',
    'Sequence-Based':  '#6A1B9A',
    '3D Structure-DL': '#E65100',
    'GNN':             '#C62828',
}

def get_cat(m):
    for cat, ms in CATS.items():
        if m in ms:
            return cat
    return 'Other'

df['category'] = df['method'].apply(get_cat)
df['color']    = df['category'].map(COLORS)

NULL_RMSE = 1.5685
PDFL_R    = 0.6423
SIG_R     = 0.374    # p<0.05 threshold for n~28

# ─── FIGURE 1: Pearson r horizontal bar chart ────────────────────────────────
fig1, ax = plt.subplots(figsize=(8, 7))

y_pos = np.arange(len(df))
bars = ax.barh(y_pos, df['pearson_r'], xerr=df['pearson_r_std'],
               color=df['color'], capsize=3, edgecolor='white',
               linewidth=0.4, height=0.72, error_kw=dict(elinewidth=0.9, ecolor='#333'))

# Significance threshold
ax.axvline(SIG_R, color='#888', linewidth=1.0, linestyle='--', zorder=2,
           label=f'Significance threshold (r = {SIG_R}, p < 0.05)')

# PDFL reference
ax.axvline(PDFL_R, color='black', linewidth=1.4, linestyle=':', zorder=3,
           label=f'PDFL (this work, r = {PDFL_R})')

ax.set_yticks(y_pos)
ax.set_yticklabels(df['method'], fontsize=9.5, fontfamily='Times New Roman')
ax.invert_yaxis()
ax.set_xlabel('Pearson r (5-fold cross-validation)', fontsize=11, fontfamily='Times New Roman')
ax.set_xlim(-0.08, 0.82)
ax.set_title('Prediction Performance of 16 Adapted Methods\non RNA-Ligand Binding Affinity (n = 143)',
             fontsize=11.5, fontfamily='Times New Roman', pad=10)

# Value annotations
for i, (r, std) in enumerate(zip(df['pearson_r'], df['pearson_r_std'])):
    ax.text(r + std + 0.012, i, f'{r:.3f}', va='center', fontsize=8.2,
            fontfamily='Times New Roman')

# Category legend
patches = [mpatches.Patch(facecolor=COLORS[c], label=c, edgecolor='white') for c in COLORS]
sig_line  = mlines.Line2D([], [], color='#888', linestyle='--', linewidth=1.0,
                           label=f'Significance (r = {SIG_R})')
pdfl_line = mlines.Line2D([], [], color='black', linestyle=':', linewidth=1.4,
                           label=f'PDFL (r = {PDFL_R})')
ax.legend(handles=patches + [sig_line, pdfl_line], fontsize=8.2,
          framealpha=0.92, loc='lower right',
          prop={'family': 'Times New Roman', 'size': 8.2})

ax.grid(axis='x', alpha=0.25, linewidth=0.6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
fig1.savefig(OUT_DIR / 'Figure1.png', dpi=300, bbox_inches='tight')
print('Saved Figure1.png')
plt.close(fig1)

# ─── FIGURE 2: Two-panel — RMSE vs null  +  Spearman scatter ─────────────────
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

# --- Panel A: RMSE bar chart with null baseline ---
ax1.barh(y_pos, df['rmse'], xerr=df['rmse_std'],
         color=df['color'], capsize=3, edgecolor='white',
         linewidth=0.4, height=0.72, error_kw=dict(elinewidth=0.9, ecolor='#333'))
ax1.axvline(NULL_RMSE, color='#C62828', linewidth=1.6, linestyle='--', zorder=3,
            label=f'Null-model RMSE ({NULL_RMSE:.2f})')
ax1.set_yticks(y_pos)
ax1.set_yticklabels(df['method'], fontsize=9)
ax1.invert_yaxis()
ax1.set_xlabel('RMSE (pKd units)', fontsize=11)
ax1.set_title('RMSE vs Null-Model Baseline', fontsize=11, pad=8)

# Dynamic xlim: enough room for the widest error bar + annotation text
x_max = (df['rmse'] + df['rmse_std']).max()
ax1.set_xlim(0.8, x_max + 0.45)

# Value annotations: just past each error bar tip
for i, (v, s) in enumerate(zip(df['rmse'], df['rmse_std'])):
    ax1.text(v + s + 0.05, i, f'{v:.3f}', va='center', fontsize=7.8)

ax1.legend(fontsize=8.5, framealpha=0.92)
ax1.grid(axis='x', alpha=0.25, linewidth=0.6)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# --- Panel B: Spearman r vs Pearson r scatter (adjustText for non-clashing labels) ---
from adjustText import adjust_text

texts_b = []
for cat in CATS:
    sub = df[df['category'] == cat]
    ax2.scatter(sub['spearman_r'], sub['pearson_r'], c=COLORS[cat], s=68,
                label=cat, edgecolors='black', linewidths=0.5, zorder=5)
    for _, row in sub.iterrows():
        short = (row['method']
                 .replace('-RNA', '')
                 .replace('PredBinding-', 'PB-')
                 .replace('-Score', '')
                 .replace('Score-', '')
                 .replace('GraphscoreDTA', 'GraphDTA'))
        t = ax2.text(row['spearman_r'], row['pearson_r'], short,
                     fontsize=7.2, zorder=6)
        texts_b.append(t)

adjust_text(
    texts_b, ax=ax2,
    arrowprops=dict(arrowstyle='-', color='#888', lw=0.5),
    expand=(1.3, 1.5),
    force_points=(0.4, 0.6),
    force_text=(0.5, 0.8),
    only_move={'points': 'xy', 'texts': 'xy'},
)

# diagonal guide
lo = min(df['spearman_r'].min(), df['pearson_r'].min()) - 0.05
hi = max(df['spearman_r'].max(), df['pearson_r'].max()) + 0.05
ax2.plot([lo, hi], [lo, hi], 'k--', linewidth=0.8, alpha=0.35, zorder=1)

ax2.set_xlabel('Spearman rank correlation (rho)', fontsize=11)
ax2.set_ylabel('Pearson correlation (r)', fontsize=11)
ax2.set_title('Spearman rho vs Pearson r', fontsize=11, pad=8)
ax2.legend(fontsize=8.0, framealpha=0.92, loc='lower right')
ax2.grid(alpha=0.22, linewidth=0.6)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
fig2.savefig(OUT_DIR / 'Figure2.png', dpi=300, bbox_inches='tight')
print('Saved Figure2.png')
plt.close(fig2)
