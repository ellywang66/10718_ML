"""Task metric W: mean days from the start of the inspection year to a serious violator's routine inspection.

If ACHD visits its N listed restaurants in rank order, evenly over 365 days, the restaurant at rank r is inspected
on day 365 (r - 1) / N. W averages that day over the P serious violators (lower is better). Computed on the test
set for every method's selected configuration (results/recall_targets.json) and the rules, with a bootstrap by
restaurant of the difference against the chosen model. Writes results/task_metric_wait.json.
"""
import json

import numpy as np

import history
import ml_features
import splits
import train_models as tm
from config import RESULTS, SEED, SERIOUS, TEST_SCORING_DATE
from recall_targets import rank, rule_orders
from train_lr5 import X5

N_BOOT = 4000


def wait(pos, y):
    """pos: 0-based position of each restaurant in the list; y: 1 for serious violators."""
    return float(365 * pos[y == 1].mean() / len(y))


def main():
    rt = json.loads((RESULTS / 'recall_targets.json').read_text())
    ins = history.load_inspections()
    import pandas as pd
    rows = pd.concat([tm.labeled(ins, y) for y in tm.TRAIN_YEARS])
    lab = splits.test_set(ins)
    ft = ml_features.build(ins, lab.id.tolist(), TEST_SCORING_DATE)
    y = (lab.set_index('id').n_high.reindex(ft.index) >= SERIOUS).astype(int).to_numpy()
    tr = tm.train_rows(rows, TEST_SCORING_DATE)
    make = {fam: mk for fam, (_, mk) in tm.GRID.items()}
    make['lr_5_features'] = make['logistic_regression']
    orders = rule_orders(ft)
    for fam, r in rt['family_best'].items():
        X = X5 if fam == 'lr_5_features' else tm.X
        orders[fam] = rank(make[fam](r['params']).fit(tr[X], tr.y).predict_proba(ft[X])[:, 1], ft)
    pos = {k: np.argsort(o) for k, o in orders.items()}
    w0 = {k: wait(p, y) for k, p in pos.items()}
    out = dict(n=int(len(y)), serious=int(y.sum()), random=round(365 * (len(y) - 1) / 2 / len(y), 1),
               mean_wait_days={k: round(v, 1) for k, v in w0.items()})
    chosen = rt['chosen']['family']
    rng = np.random.default_rng(SEED)
    diffs = {k: [] for k in pos if k != chosen}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        w = {k: wait(np.argsort(np.argsort(p[i], kind='stable'), kind='stable'), y[i]) for k, p in pos.items()}
        for k in diffs:
            diffs[k].append(w[k] - w[chosen])
    out['minus_chosen_model'] = {k: dict(days=round(w0[k] - w0[chosen], 1),
                                         bootstrap_se=round(float(np.std(d)), 1),
                                         ci95=[round(float(x), 1) for x in np.percentile(d, [2.5, 97.5])])
                                 for k, d in diffs.items()}
    (RESULTS / 'task_metric_wait.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
