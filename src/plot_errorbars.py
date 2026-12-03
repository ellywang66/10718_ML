"""Test-year L90 and W by method with 95% bootstrap intervals (results/uncertainty.json).

Run from the repository root. Writes results/errorbars.png (report Figure 1, right)."""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob
for f in glob.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf'): fm.fontManager.addfont(f)
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8})
if any('Pagella' in f.name for f in fm.fontManager.ttflist):     # the report's font, when installed
    plt.rcParams.update({'font.family': 'TeX Gyre Pagella', 'mathtext.fontset': 'custom',
                         'mathtext.rm': 'TeX Gyre Pagella', 'mathtext.it': 'TeX Gyre Pagella:italic'})
RED = '#C8102E'
u = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'results/uncertainty.json'))['test']
rows = [('gradient_boosting', 'Gradient boosting (chosen)'), ('logistic_regression', 'Logistic regression'),
        ('random_forest', 'Random forest'), ('decision_tree', 'Decision tree'), ('lr_5_features', 'LR, 5 features'),
        ('history_rate_rule', 'History-rate rule'), ('most_overdue_first', 'Most overdue first')]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5), sharey=True)
for ax, m, lab, rnd in ((axes[0], 'L90', r'Test $L_{90}$ (% of list)', 90), (axes[1], 'W', r'Test $W$ (days)', 182.4)):
    for i, (k, name) in enumerate(rows):
        r = u[k][m]; c = RED if i == 0 else '#111111'
        ax.errorbar(r['value'], i, xerr=[[r['value'] - r['ci95'][0]], [r['ci95'][1] - r['value']]], fmt='o', color=c,
                    ms=5, capsize=3, lw=1.4)
    ax.axvline(rnd, color='#888888', ls=':', lw=1.2)
    ax.text(rnd, -0.75, 'random', ha='center', va='bottom', fontsize=10.5, color='#555555')
    ax.set_xlabel(lab); ax.set_ylim(len(rows) - 0.5, -0.9)
axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([n for _, n in rows])
axes[0].get_yticklabels()[0].set_color(RED)
fig.tight_layout(); fig.savefig('results/errorbars.png', dpi=300)
