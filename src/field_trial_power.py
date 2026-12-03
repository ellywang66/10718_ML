"""Simulated pilot and power of the inspector-randomized field trial (report Section 6.1, Appendix E).

Design: 14 ZIP-based pseudo-territories stand for ACHD's 14 inspectors; 7 are assigned at random to the model's order
and 7 to ACHD's current order, for one 12-week window whose starting week is drawn uniformly over the year.
Primary outcome per inspector: serious violators (2+ high-risk violations) found in the first half of the window.
Test: two-sample t-test, 7 vs. 7, 5% level.

One simulated trial: restaurants ACHD inspected before the window are removed; each inspector makes
(territory size) x 12/52 visits; an ACHD-arm inspector takes restaurants in ACHD's actual 2025-26 order; a model-arm
inspector takes the model's next restaurant with probability a_j and ACHD's next otherwise, with
a_j ~ Beta(mean = scenario adherence, SD 0.15) drawn per inspector.

    python src/field_trial_power.py prep           # builds results/field_trial_input.csv (needs data/raw)
    python src/field_trial_power.py sim [n_sims]   # writes results/field_trial_power.json (default 4,000 trials)

Run from the repository root. `prep` needs results/ml_test_rankings.csv and results/l90_line2_scores.csv
(train_models.py, recall_targets.py, line2_propensity.py). The input file is committed, so `sim` runs on its own.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

J, SEED = 14, 20261130
WEEKS = 12
INPUT, OUTPUT = 'results/field_trial_input.csv', 'results/field_trial_power.json'
OUTCOMES = {'count_first_half': 1, 'share_first_half': 0}   # primary, then the secondary outcome


def prep():
    """One row per test restaurant: territory t, outcome y, model order (mkey), ACHD's actual order (ckey)."""
    ml = pd.read_csv('results/ml_test_rankings.csv', dtype={'id': str})
    s = pd.read_csv('results/l90_line2_scores.csv', dtype={'id': str})
    s = s[s.inspected == 1]
    d = s[['id', 'q', 'y']].merge(ml[['id']], on='id')
    rep = pd.read_csv('data/processed/accela_reports.csv', dtype={'old_id': str})
    rep['date'] = pd.to_datetime(rep.inspection_date)
    rep = rep[rep.purpose.eq('Comprehensive') & rep.date.between('2025-08-11', '2026-07-31') & rep.n_high.notna()
              & rep.old_id.notna()].sort_values('date').drop_duplicates('old_id')
    d = d.merge(rep[['old_id', 'date', 'n_high']].rename(columns={'old_id': 'id'}), on='id', how='left')
    assert d.date.notna().all()
    ins = pd.read_csv('data/raw/inspections_2014_2025.csv', dtype=str, usecols=['id', 'zip', 'municipal', 'inspect_dt'])
    ins = ins[ins.inspect_dt < '2025-01-01'].sort_values('inspect_dt').drop_duplicates('id', keep='last')
    d = d.merge(ins[['id', 'zip', 'municipal']], on='id', how='left').sort_values(['zip', 'municipal', 'id'])
    d = d.reset_index(drop=True)
    d['t'] = np.arange(len(d)) * J // len(d)          # 14 territories of 115 or 116 restaurants, by ZIP code
    d['mkey'], d['ckey'] = -d.q, d.date
    d[['id', 't', 'y', 'n_high', 'mkey', 'ckey', 'zip']].to_csv(INPUT, index=False)


def load(path):
    d = pd.read_csv(path, parse_dates=['ckey'])
    return [{'y': x.y.to_numpy(), 'm': x.mkey.rank(method='first').to_numpy(),
             'c': x.ckey.rank(method='first').to_numpy()} for _, x in d.groupby('t')]


def adherence(mu, rng, sd=.15):
    if mu >= 1: return 1.
    if mu <= 0: return 0.
    c = mu * (1 - mu) / sd ** 2 - 1
    return rng.beta(mu * c, (1 - mu) * c)


def inspector(u, start, a, rng):
    n = len(u['y'])
    idx = np.arange(n)
    jit = rng.random(len(idx)) * 1e-3
    cp = np.argsort(u['c'][idx] + jit); mp = np.argsort(u['m'][idx] + jit)
    m = len(idx)
    s0 = int(round(m * start / 52))
    seen = np.zeros(m, bool); seen[cp[:s0]] = True          # visited by ACHD before the window
    k = max(2, int(round(m * WEEKS / 52)))
    im, ic, found = 0, s0, []
    for v, f in enumerate(rng.random(k) < a):
        if f:
            while im < m and seen[mp[im]]: im += 1
            if im >= m: break
            p = mp[im]
        else:
            while ic < m and seen[cp[ic]]: ic += 1
            if ic >= m: break
            p = cp[ic]
        seen[p] = True
        if u['y'][idx[p]] == 1: found.append(v)
    f = np.array(found)
    first = float((f < k / 2).sum()) if len(f) else 0.
    return (float(np.mean(f < k / 2)) if len(f) else np.nan, first, float(len(f)))


METRIC = 0
def trial(T, adh, rng, null=False):
    start = rng.integers(0, 53 - WEEKS)
    arm = rng.permutation(J) < 7
    y = np.array([inspector(u, start, adherence(adh, rng) if (arm[j] and not null) else 0., rng)[METRIC]
                  for j, u in enumerate(T)])
    tr, co = y[arm], y[~arm]
    tr, co = tr[~np.isnan(tr)], co[~np.isnan(co)]
    p = stats.ttest_ind(tr, co).pvalue if len(tr) > 1 and len(co) > 1 else 1.
    return tr.mean() - co.mean(), co.mean(), np.nanstd(np.r_[tr - tr.mean(), co - co.mean()], ddof=2), p


def simulate(T, sims):
    rng = np.random.default_rng(SEED)
    out = {'sims': sims}
    for a in (1., .75, .5):
        r = np.array([trial(T, a, rng) for _ in range(sims)])
        pw = float((r[:, 3] <= .05).mean())
        out[f'adherence_{a}'] = {'effect': float(r[:, 0].mean()), 'achd_arm_mean': float(r[:, 1].mean()),
                                 'sd_within_arm': float(r[:, 2].mean()), 'power_7v7': pw,
                                 'power_se': float(np.sqrt(pw * (1 - pw) / sims))}
    r0 = np.array([trial(T, 1., rng, null=True) for _ in range(sims)])
    out['false_positive_rate'] = float((r0[:, 3] <= .05).mean())
    sd = out['adherence_1.0']['sd_within_arm']
    out['sd_used'] = sd
    out['mde_7v7'] = float((stats.t.ppf(.975, 12) + stats.t.ppf(.80, 12)) * sd * np.sqrt(2 / 7))
    need = {}
    for a in (1., .75, .5):
        n = 2
        while (stats.t.ppf(.975, 2 * n - 2) + stats.t.ppf(.80, 2 * n - 2)) * sd * np.sqrt(2 / n) > \
                out[f'adherence_{a}']['effect'] and n < 2000:
            n += 1
        need[str(a)] = n
    out['n_per_arm_for_80'] = need
    return out


def main(sims):
    global METRIC
    T = load(INPUT)
    out = {'weeks': WEEKS, 'inspectors': J}
    for name, METRIC in OUTCOMES.items():
        out[name] = simulate(T, sims)
        print(name, json.dumps(out[name])[:300], flush=True)
    json.dump(out, open(OUTPUT, 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'prep':
        prep()
    else:
        main(int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
