"""Module 2: distribution shift. Detects drift between the development years and the test year, and tests two
responses: changing the training data (window, post-switch labels) and random draws against the feedback loop.

Detect
- label drift: serious-violator rate by label year.
- feature drift: per-feature population stability index (PSI) and the AUC of a classifier that separates one
  year's rows from another's (5-fold), for 2023 vs 2024 (same records system) and 2024 vs test (across the switch).
- concept drift: mean predicted probability against the observed rate, AUC and L90 per evaluation year.

Respond
- training window: the chosen configuration fit on all years, the last five, or the last three.
- post-switch labels: add the Aug-Dec 2025 test rows to training and score Jan-Jul 2026.
- feedback loop: replay 2021-2024 (or 2023-2024) as if the model had chosen which restaurants get a routine
  inspection. Each year the model, trained on the labels this policy produced so far, ranks that year's
  inspected restaurants; only the selected ones keep their routine inspection, in the training labels and in
  the history that later features are computed from. Policies: all (no loop), top 65%, top 72.5%, and
  top 65% plus 7.5% drawn at random from the rest. The final model is scored on the unchanged test labels.
Writes results/shift_analysis.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import history
import ml_features
import splits
import train_models as tm
from config import DEV_YEARS, RESULTS, SEED, SERIOUS, TEST_SCORING_DATE
from recall_targets import list_share, rank

X = tm.X
PARAMS = json.loads((RESULTS / 'recall_targets.json').read_text())['chosen']['params']
MAKE = tm.GRID['gradient_boosting'][1]
TOP, DRAW = 0.65, 0.075          # model's test L90, and the list share it frees against the history-rate rule
N_SEEDS = 20


def fit(tr, weight=None):
    return MAKE(PARAMS).fit(tr[X], tr.y, sample_weight=weight)


def scores(m, f):
    return m.predict_proba(f[X])[:, 1]


def evaluate(s, f):
    y = f.y.to_numpy()
    return dict(n=int(len(y)), serious=int(y.sum()), rate=float(y.mean()), mean_pred=float(s.mean()),
                auc=float(roc_auc_score(y, s)), L90=list_share(rank(s, f), y, 0.9),
                rule_L90=list_share(rank(f.history_rate.to_numpy(), f), y, 0.9))


def test_features(ins, lab):
    ft = ml_features.build(ins, lab.id.tolist(), TEST_SCORING_DATE)
    ft['y'] = (lab.set_index('id').n_high.reindex(ft.index) >= SERIOUS).astype(int).to_numpy()
    ft['label_date'] = lab.set_index('id').date.reindex(ft.index).to_numpy()
    return ft


def psi(a, b, bins=10):
    """Population stability index of b against a; missing values form their own bin."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    edges = np.unique(np.nanquantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
    def share(v):
        c = np.bincount(np.searchsorted(edges, v[~np.isnan(v)], side='right'), minlength=len(edges) + 1)
        return np.clip(np.append(c, np.isnan(v).sum()) / len(v), 1e-4, None)
    p, q = share(a), share(b)
    return float(np.sum((q - p) * np.log(q / p)))


def drift(a, b):
    d = pd.concat([a[X], b[X]])
    z = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=SEED)
    p = cross_val_predict(clf, d, z, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method='predict_proba')[:, 1]
    per = {c: round(psi(a[c], b[c]), 3) for c in X}
    return dict(domain_auc=float(roc_auc_score(z, p)), psi=dict(sorted(per.items(), key=lambda kv: -kv[1])),
                n_psi_above_0_1=int(sum(v > 0.1 for v in per.values())),
                n_psi_above_0_25=int(sum(v > 0.25 for v in per.values())))


def detect(rows, ft):
    out = dict(label_rate={int(y): dict(n=int(len(g)), rate=round(float(g.y.mean()), 4)) for y, g in rows.groupby('year')})
    out['label_rate']['test'] = dict(n=int(len(ft)), rate=round(float(ft.y.mean()), 4))
    r = {y: rows[rows.year == y] for y in (2022, 2023, 2024)}
    out['feature_drift'] = {'2022_vs_2023': drift(r[2022], r[2023]), '2023_vs_2024': drift(r[2023], r[2024]),
                            '2024_vs_test': drift(r[2024], ft)}
    ev = {}
    for v in DEV_YEARS:
        dv = rows[rows.year == v]
        ev[f'dev{v}'] = evaluate(scores(fit(tm.train_rows(rows, f'{v}-01-01')), dv), dv)
    ev['test'] = evaluate(scores(fit(tm.train_rows(rows, TEST_SCORING_DATE)), ft), ft)
    out['concept'] = ev
    return out


def windows(rows, ft):
    out = {}
    for name, span in (('all_years', 99), ('last_5', 5), ('last_3', 3)):
        r = {}
        for v in DEV_YEARS:
            tr, dv = tm.train_rows(rows, f'{v}-01-01'), rows[rows.year == v]
            r[f'dev{v}'] = evaluate(scores(fit(tr[tr.year >= v - span]), dv), dv)['L90']
        tr = tm.train_rows(rows, TEST_SCORING_DATE)
        tr = tr[tr.year >= 2025 - span]
        r.update(dev_mean=float(np.mean([r[f'dev{v}'] for v in DEV_YEARS])), n_train_test=int(len(tr)),
                 test=evaluate(scores(fit(tr), ft), ft))
        out[name] = r
    return out


def post_switch(rows, ft):
    """Does adding post-switch labels help? Train rows + Aug-Dec 2025 test rows, scored on Jan-Jul 2026."""
    early = pd.to_datetime(ft.label_date).dt.year.eq(2025).to_numpy()
    a, b = ft[early], ft[~early]
    tr = tm.train_rows(rows, TEST_SCORING_DATE)
    both = pd.concat([tr[X + ['y']], a[X + ['y']]])
    out = dict(n_added=int(len(a)), n_eval=int(len(b)), original=evaluate(scores(fit(tr), b), b),
               added=evaluate(scores(fit(both), b), b))
    for w in (5, 20):
        weight = np.r_[np.ones(len(tr)), np.full(len(a), float(w))]
        out[f'added_weight_{w}'] = evaluate(scores(fit(both, weight), b), b)
    out['post_switch_only'] = evaluate(scores(fit(a), b), b)
    return out


def loop(ins, rows, lab, years, policy, rng):
    """Replay `years` under a selection policy; return test metrics of the model trained on what it produced."""
    insw, roww = ins, rows[rows.year < years[0]]
    kept, audit = {}, {}
    for t in years:
        true = rows[rows.year == t]                       # restaurants ACHD inspected in year t, true labels
        f = ml_features.build(insw, true.index.tolist(), f'{t}-01-01')
        f['y'], f['label_known'], f['year'] = true.y.to_numpy(), true.label_known.to_numpy(), t
        n = len(f)
        if policy == 'all':
            sel = np.ones(n, bool)
        else:
            o = rank(scores(fit(tm.train_rows(roww, f'{t}-01-01')), f), f)
            share = TOP + DRAW if policy == 'top_more' else TOP
            sel = np.zeros(n, bool); sel[o[:int(round(share * n))]] = True
            if policy == 'top_plus_random':
                rest = np.flatnonzero(~sel)
                draw = rng.choice(rest, int(round(DRAW * n)), replace=False)
                audit[t] = dict(true_rate_unselected=float(f.y.to_numpy()[rest].mean()),
                                draw_rate=float(f.y.to_numpy()[draw].mean()), n_draw=int(len(draw)))
                sel[draw] = True
        kept[t] = float(sel.mean())
        dropped = set(f.index[~sel])
        insw = insw[~(insw.routine & insw.date.dt.year.eq(t) & insw.id.isin(dropped))]
        roww = pd.concat([roww, f[sel]])
    ft = test_features(insw, lab)
    tr = tm.train_rows(roww, TEST_SCORING_DATE)
    out = evaluate(scores(fit(tr), ft), ft)
    out.update(n_train=int(len(tr)), kept=kept)
    if audit:
        out['audit'] = audit
    return out


def feedback(ins, rows, lab):
    out = {}
    for years in ((2021, 2022, 2023, 2024), (2023, 2024)):
        res = {p: loop(ins, rows, lab, years, p, None) for p in ('all', 'top', 'top_more')}
        runs = [loop(ins, rows, lab, years, 'top_plus_random', np.random.default_rng(SEED + s)) for s in range(N_SEEDS)]
        l90 = np.array([r['L90'] for r in runs]); auc = np.array([r['auc'] for r in runs])
        err = [abs(a['draw_rate'] - a['true_rate_unselected']) for r in runs for a in r['audit'].values()]
        res['top_plus_random'] = dict(L90_mean=float(l90.mean()), L90_sd=float(l90.std()), L90_min=float(l90.min()),
                                      L90_max=float(l90.max()), auc_mean=float(auc.mean()),
                                      rule_L90_mean=float(np.mean([r['rule_L90'] for r in runs])),
                                      n_train_mean=float(np.mean([r['n_train'] for r in runs])), seeds=N_SEEDS,
                                      audit_abs_error_mean=float(np.mean(err)),
                                      audit_example=runs[0]['audit'], L90_runs=[float(x) for x in l90])
        out['-'.join(map(str, (years[0], years[-1])))] = res
        print(years, {k: (v.get('L90', v.get('L90_mean'))) for k, v in res.items()}, flush=True)
    return out


def main():
    ins = history.load_inspections()
    rows = pd.concat([tm.labeled(ins, y) for y in tm.TRAIN_YEARS])
    lab = splits.test_set(ins)
    ft = test_features(ins, lab)
    out = dict(params=PARAMS, top=TOP, draw=DRAW)
    out['detect'] = detect(rows, ft); print('detect done', flush=True)
    out['training_window'] = windows(rows, ft); print('windows done', flush=True)
    out['post_switch_labels'] = post_switch(rows, ft); print('post-switch done', flush=True)
    (RESULTS / 'shift_analysis.json').write_text(json.dumps(out, indent=1, default=str))
    out['feedback_loop'] = feedback(ins, rows, lab)
    (RESULTS / 'shift_analysis.json').write_text(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
