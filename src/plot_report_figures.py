"""Report figures: the test-year recall curve (Figure 1, left) and the uninspected-restaurant scatter (Figure 2).

Reads results/l90_line2_scores.csv (q = the chosen model's score, e = the inspection model's score, for every
Jan 1, 2025 candidate; line2_propensity.py), results/ml_test_rankings.csv and results/test_rankings.csv.
Writes results/recall_curve.png and results/uninspected.png. Figure 1, right comes from plot_errorbars.py.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS

RED, INK = '#C8102E', '#111111'
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})


def recall_curve(scores):
    t = scores[scores.inspected == 1]
    m = pd.read_csv(RESULTS / 'ml_test_rankings.csv', dtype={'id': str})
    r = pd.read_csv(RESULTS / 'test_rankings.csv', dtype={'id': str})
    df = m.merge(r[['id', 'rank_most_overdue']], on='id').merge(t[['id', 'q']], on='id')
    df['rank_gbm'] = df.q.rank(ascending=False, method='first')
    n, p = len(df), df.serious_violator.sum()
    x = np.arange(1, n + 1) / n
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot([0, 1], [0, 1], color='#999999', ls=':', lw=1.4, label='Random')
    l90 = {}
    for col, lab, kw in [('rank_most_overdue', 'Most overdue', dict(color='#777777', ls='--', lw=1.6)),
                         ('rank_history_rate_rule', 'History-rate rule', dict(color=INK, lw=1.8)),
                         ('rank_gbm', 'Ours (GBM)', dict(color=RED, lw=2.4))]:
        y = np.cumsum(df.sort_values(col).serious_violator.values) / p
        ax.plot(x, y, label=lab, **kw)
        l90[col] = (np.argmax(y >= 0.9) + 1) / n
        if col != 'rank_most_overdue':
            ax.plot([l90[col]] * 2, [0.47, 0.9], color=kw['color'], lw=1)
    ax.axhline(0.9, color=INK, lw=0.8, alpha=.5)
    ax.text(0.01, 0.915, '90% of serious violators')
    a, b = l90['rank_gbm'], l90['rank_history_rate_rule']
    ax.annotate('', xy=(a, 0.52), xytext=(b, 0.52), arrowprops=dict(arrowstyle='<->', color=RED, lw=1.4))
    ax.text(b + 0.015, 0.52, f'{100 * (b - a):.1f} pts', color=RED, va='center')
    ax.set_xlabel('Share of routine list inspected (rank order)')
    ax.set_ylabel('Share of serious violators found')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ticks = [0, .25, .5, .75, 1]
    ax.set_xticks(ticks); ax.set_xticklabels([f'{int(100 * v)}%' for v in ticks])
    ax.set_yticks(ticks); ax.set_yticklabels([f'{int(100 * v)}%' for v in ticks])
    ax.legend(frameon=False, loc='lower right', fontsize=11)
    fig.tight_layout(); fig.savefig(RESULTS / 'recall_curve.png', dpi=300); plt.close(fig)
    return l90, int(round(a * n))


def uninspected(scores, k90):
    ins, un = scores[scores.inspected == 1], scores[scores.inspected == 0]
    cut = ins.q.sort_values(ascending=False).iloc[k90 - 1]     # score of the restaurant where recall reaches 90%
    above = int((un.q >= cut).sum())
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 4.6), sharey=True)
    for ax, g, title in [(axes[0], ins, f'Inspected\n{len(ins):,} with labels'),
                         (axes[1], un, f'Not inspected\n{len(un):,} without labels')]:
        ax.scatter(g.e, g.q, s=5, c='0.35', alpha=0.4, linewidths=0, rasterized=True)
        ax.axhline(cut, color=INK, lw=1, ls=':')
        ax.set_yscale('log'); ax.set_title(title, fontsize=13)
        ax.set_xlabel('Predicted chance\nof inspection'); ax.set_xlim(-0.03, 1.0)
        ax.set_xticks([0, 0.5]); ax.set_xticklabels(['0%', '50%'])
        ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(['1%', '10%', '100%']); ax.minorticks_off()
        ax.set_ylim(0.004, 1.2)
    axes[0].set_ylabel('Predicted chance of serious violation')
    axes[1].text(0.98, 0.0046, f'{above:,} score above\nthe dotted cutoff', color=RED, ha='right', va='bottom',
                 transform=axes[1].get_yaxis_transform())
    fig.tight_layout(); fig.savefig(RESULTS / 'uninspected.png', dpi=300); plt.close(fig)
    return len(un), above, int((ins.q >= cut).sum())


if __name__ == '__main__':
    s = pd.read_csv(RESULTS / 'l90_line2_scores.csv', dtype={'id': str})
    l90, k90 = recall_curve(s)
    print('L90', {k: round(100 * v, 1) for k, v in l90.items()}, 'K90', k90)
    print('uninspected, above cutoff, inspected above cutoff:', uninspected(s, k90))
