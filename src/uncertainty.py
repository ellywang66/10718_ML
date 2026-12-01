"""Error bars and significance for the model comparison.

For every method's selected configuration (results/recall_targets.json) and the rules, on each development year
and on the test year: L90, L80, AUC and the task metric W with a bootstrap standard error and 95% interval
(4,000 resamples of restaurants). Differences against the history-rate rule and against the chosen model are
paired: every method is scored on the same resampled restaurants. The two-sided p-value of a difference is
2 * min(share of resamples <= 0, share >= 0). Writes results/uncertainty.json.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import history
import ml_features
import splits
import train_models as tm
from config import DEV_YEARS, RESULTS, SEED, SERIOUS, TEST_SCORING_DATE
from recall_targets import list_share, rank, rule_orders
from train_lr5 import X5

N_BOOT = 4000
REF = 'history_rate_rule'


def stats(pos, y):
    """pos: 0-based list position of each restaurant (0 = first); y: 1 for serious violators."""
    o = np.argsort(pos, kind='stable')
    return dict(L90=100 * list_share(o, y, 0.9), L80=100 * list_share(o, y, 0.8),
                auc=float(roc_auc_score(y, -pos)), W=float(365 * np.argsort(o)[y == 1].mean() / len(y)))


def summarize(pos, y, chosen, rng):
    point = {k: stats(p, y) for k, p in pos.items()}
    boot = {k: {m: [] for m in ('L90', 'L80', 'auc', 'W')} for k in pos}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        for k, p in pos.items():
            for m, v in stats(p[i], y[i]).items():
                boot[k][m].append(v)
    boot = {k: {m: np.array(v) for m, v in b.items()} for k, b in boot.items()}
    out = {}
    for k in pos:
        r = {}
        for m in ('L90', 'L80', 'auc', 'W'):
            b = boot[k][m]
            r[m] = dict(value=round(point[k][m], 3), se=round(float(b.std()), 3),
                        ci95=[round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])])
        for ref, tag in ((REF, 'vs_rule'), (chosen, 'vs_chosen')):
            if k == ref:
                continue
            for m in ('L90', 'W', 'auc'):
                d = boot[ref][m] - boot[k][m]              # positive = this method needs less list / fewer days
                if m == 'auc':
                    d = -d                                  # positive = this method has the higher AUC
                p = 2 * min(float((d <= 0).mean()), float((d >= 0).mean()))
                sign = -1 if m == 'auc' else 1
                r[f'{tag}_{m}'] = dict(lead=round(sign * (point[ref][m] - point[k][m]), 3), se=round(float(d.std()), 3),
                                       ci95=[round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])],
                                       p=max(round(p, 4), 1 / N_BOOT))
        out[k] = r
    return out


def positions(models, feats, f):
    orders = rule_orders(f)
    for fam, m in models.items():
        orders[fam] = rank(m.predict_proba(f[feats[fam]])[:, 1], f)
    return {k: np.argsort(o) for k, o in orders.items()}


def main():
    rt = json.loads((RESULTS / 'recall_targets.json').read_text())
    chosen = rt['chosen']['family']
    make = {fam: mk for fam, (_, mk) in tm.GRID.items()}
    make['lr_5_features'] = make['logistic_regression']
    feats = {fam: (X5 if fam == 'lr_5_features' else tm.X) for fam in rt['family_best']}
    ins = history.load_inspections()
    rows = pd.concat([tm.labeled(ins, y) for y in tm.TRAIN_YEARS])
    rng = np.random.default_rng(SEED)

    def fit(scoring_date):
        tr = tm.train_rows(rows, scoring_date)
        return {fam: make[fam](r['params']).fit(tr[feats[fam]], tr.y) for fam, r in rt['family_best'].items()}

    out = dict(n_boot=N_BOOT, chosen=chosen)
    for v in DEV_YEARS:
        dv = rows[rows.year == v]
        out[f'dev{v}'] = summarize(positions(fit(f'{v}-01-01'), feats, dv), dv.y.to_numpy(), chosen, rng)
    lab = splits.test_set(ins)
    ft = ml_features.build(ins, lab.id.tolist(), TEST_SCORING_DATE)
    yt = (lab.set_index('id').n_high.reindex(ft.index) >= SERIOUS).astype(int).to_numpy()
    out['test'] = summarize(positions(fit(TEST_SCORING_DATE), feats, ft), yt, chosen, rng)
    (RESULTS / 'uncertainty.json').write_text(json.dumps(out, indent=1))
    for k, r in out['test'].items():
        print(f"{k:22s} L90 {r['L90']['value']:.1f} {r['L90']['ci95']}  W {r['W']['value']:.1f} {r['W']['ci95']}  "
              f"AUC {r['auc']['value']:.3f} {r['auc']['ci95']}  vs rule {r.get('vs_rule_L90')}")


if __name__ == '__main__':
    main()
