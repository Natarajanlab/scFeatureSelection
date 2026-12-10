#!/usr/bin/env python3
"""SERGIO simulations: PR-AUC against the number of random genes for six
simulated datasets, and genes needed against between-class variance.

    python code/plot_sergio.py

Output: figures/figure12_sergio
"""
import glob, os, re, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_manuscript_figures import DOUBLE, MM, style

R = 'results/sergio'
# measured from the simulated matrices
SEP = {'5_10_high': 0.0163, '20_30_high': 0.0102, '50_60_high': 0.0057,
       '5_10_low': 0.0026, '20_30_low': 0.0014, '50_60_low': 0.0011}
CORR = {'5_10_high': .082, '20_30_high': .064, '50_60_high': .068,
        '5_10_low': .049, '20_30_low': .058, '50_60_low': .068}
LBL = {'5_10_high': '5-10, high', '20_30_high': '20-30, high',
       '50_60_high': '50-60, high', '5_10_low': '5-10, low',
       '20_30_low': '20-30, low', '50_60_low': '50-60, low'}
COL = {'5_10_high': '#004C6D', '20_30_high': '#0072B2', '50_60_high': '#56B4E9',
       '5_10_low': '#8C3B00', '20_30_low': '#D55E00', '50_60_low': '#E69F00'}
ORDER = ['5_10_high', '20_30_high', '50_60_high', '5_10_low', '20_30_low', '50_60_low']


def load():
    drv, tgt = {}, {}
    for f in glob.glob(f'{R}/*.csv'):
        b = os.path.basename(f)
        m = re.match(r'(\d+_\d+)_gene_(high|low)_var', b)
        if not m: continue
        k = f'{m.group(1)}_{m.group(2)}'
        s = pd.read_csv(f).set_index('Random Gene Set Size')['PR AUC Mean']
        (drv if 'genes_1_30' in b else tgt)[k] = s
    return drv, tgt


drv, tgt = load()
style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(DOUBLE, 64 * MM))

for k in ORDER:
    if k in drv:
        d = drv[k]; d = d[d.index > 0]
        ax.plot(d.index, d.values, '-', lw=1.5, color=COL[k])
    if k in tgt:
        t = tgt[k]
        ax.plot(t.index, t.values, '--', lw=1.1, color=COL[k], alpha=.8)
ax.set_xlim(0, 60); ax.set_ylim(0.15, 1.03)
ax.axhline(0.2, color='#999', ls=':', lw=.8)
ax.set_xlabel('random genes drawn', fontsize=7)
ax.set_ylabel('PR-AUC (Random Forest)', fontsize=7)
ax.set_title('a   privileged genes (solid) vs the rest (dashed)',
             fontsize=7.4, loc='left', pad=5)
ax.text(31, .225, 'chance', fontsize=5.4, color='#777')
from matplotlib.lines import Line2D
ax.legend([Line2D([], [], color=COL[k], lw=1.5) for k in ORDER],
          [LBL[k] for k in ORDER], frameon=False, fontsize=5.6,
          loc='lower right', ncol=2, handlelength=1.4, columnspacing=1.0,
          title='network size, separability', title_fontsize=5.8)

for k in ORDER:
    if k not in tgt: continue
    y = tgt[k].get(30, np.nan)
    bx.scatter(SEP[k], y, s=34, color=COL[k], zorder=3, edgecolors='none')
    # the two lowest points sit close together: one label goes above its point
    off, ha = {'50_60_low': ((-4, 7), 'left'), '5_10_high': ((-5, -1), 'right')}.get(k, ((5, -1), 'left'))
    bx.annotate(LBL[k], (SEP[k], y), textcoords='offset points',
                xytext=off, ha=ha, fontsize=5.4, color=COL[k])
xs = np.array([SEP[k] for k in ORDER]); ys = np.array([tgt[k].get(30, np.nan) for k in ORDER])
o = np.argsort(xs)
bx.plot(xs[o], ys[o], '-', color='#999999', lw=.9, zorder=1)
bx.set_xscale('log')
# labelled ticks out to the last point (0.0163): with only decades labelled the axis
# appeared to stop at 0.01 while the line ran past it
bx.set_xlim(0.0009, 0.022)
bx.set_xticks([0.001, 0.002, 0.005, 0.01, 0.02], ['0.001', '0.002', '0.005', '0.01', '0.02'])
bx.minorticks_off()
bx.set_xlabel('between-class variance of the drawn genes\n'
              '(the simulation varies gene expression variance;\nit lands between classes)',
              fontsize=6.6)
bx.set_ylabel('PR-AUC from 30 random genes', fontsize=7)
bx.set_title('b   between-class variance orders the conditions; correlation does not',
             fontsize=7.4, loc='left', pad=5)
bx.text(.02, .96, 'high vs low setting: total variance 1.4\u00d7,\nbetween-class variance 6.3\u00d7\ngene-gene |r| 0.05-0.08 throughout, unrelated',
        transform=bx.transAxes, va='top', fontsize=5.6, color='#555')

note = ('SERGIO simulations · 5 balanced cell types, 500 cells each, 300 genes '
        '· Random Forest, macro PR-AUC, 30 draws per point\n'
        'genes 1-30 carry 15-20× the between-class variance of genes 31-300 in the '
        'high-separability conditions · chance = 0.20')
fig.text(0.0, 1.02, note, fontsize=5.2, color='#666666', va='bottom', ha='left',
         linespacing=1.6, transform=fig.transFigure)
os.makedirs('figures', exist_ok=True)
for e in ('pdf', 'png'):
    fig.savefig(f'figures/figure12_sergio.{e}', bbox_inches='tight')
print('wrote figures/figure12_sergio.pdf and .png')
