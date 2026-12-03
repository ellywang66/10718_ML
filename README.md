# Which Restaurant Should Allegheny County Inspect First?

Team TELOS (Benhao Huang, Joseph Liu, Yitong Wang, Shushi Hong), CMU 10-718 Machine Learning in Practice, Fall 2026.

The Allegheny County Health Department (ACHD) gave a routine inspection to between 31% and 58% of its restaurants
in each year from 2020 to 2024. This repository ranks the restaurants on a year's routine-inspection list by their chance of a serious
violation (two or more high-risk violations at the routine inspection), so that inspectors reach serious violators
sooner. It holds the non-ML baselines, the ML models, the evaluation, the distribution-shift analysis and the
simulated field trial behind the final report.

## Results

Test year: scoring date January 1, 2025, routine inspections from August 11, 2025 to July 31, 2026 (new records
system); 1,616 restaurants, 332 serious violators. Parentheses give 95% bootstrap intervals.

| Method | L90 | W, days | AUC |
|---|---:|---:|---:|
| **Gradient boosting (chosen on the development years)** | **64.9% (60.1–69.9)** | **110 (102–118)** | 0.750 |
| Logistic regression | 64.5% (59.6–71.3) | 111 (103–119) | 0.747 |
| Random forest | 64.0% (58.6–69.6) | 109 (101–117) | 0.751 |
| Decision tree | 67.6% (60.3–72.2) | 117 (109–125) | 0.725 |
| Logistic regression, 5 features | 70.7% (65.1–75.6) | 122 (113–131) | 0.707 |
| History-rate rule (best non-ML baseline) | 72.5% (69.1–77.5) | 126 (117–135) | 0.693 |
| Most overdue first | 83.4% (80.0–87.8) | 163 (153–172) | 0.568 |
| Random order | 90% | 182 | 0.500 |

- **L90** (model metric): share of the ranked list that must be inspected to find 90% of serious violators. Lower is better.
- **W** (task metric): mean days from the start of the year to a serious violator's routine inspection, if the list
  is visited in rank order at an even pace. Lower is better.

The chosen model leads the history-rate rule by 7.6 points of L90 (95% interval 3.0 to 13.1, p = 0.002) and by
16.5 days of W (9.8 to 23.2, p < 0.001).

## Install

Python 3.10.

```bash
git clone https://github.com/ellywang66/10718_ML.git
cd 10718_ML
pip install -r requirements.txt
```

## Data

```bash
python src/download_wprdc.py     # public WPRDC tables into data/raw/ (about 150 MB)
```

`data/processed/accela_reports.csv` is committed. It holds the violation counts parsed from 3,556 new-system
inspection reports (no inspector names) and supplies the test labels. To rebuild it from ACHD's portal (slow,
about one request per second):

```bash
python src/accela/collect_reports.py 0 1   # or split across shards: <shard> <n_shards>
python src/accela/parse_reports.py
```

Sources:

- [Allegheny County Restaurant/Food Facility Inspections and Locations (WPRDC)](https://data.wprdc.org/dataset/allegheny-county-restaurant-food-facility-inspection-violations): inspections and violations from 2014 to July 2025, and the new system's inspection table from August 2025.
- [ACHD Accela Citizen Access portal](https://aca-prod.accela.com/ALLEGHENYCO/Cap/CapHome.aspx?module=EnvHealth&TabName=Home): new-system inspection reports.

## Run

Run every command from the repository root, in this order. Each script writes to `results/`, and the committed
`results/` holds the output of the runs behind the report.

```bash
# 1. Baselines and capacity
python src/run_baselines.py        # rules on the development years and the test year
python src/capacity.py             # restaurants given a routine inspection each year

# 2. Models: 54 configurations in five families, selected on the development years
python src/train_models.py         # gradient boosting, logistic regression, random forest, decision tree
python src/train_lr5.py            # logistic regression on five features (simple ML baseline)
python src/recall_targets.py       # L90 and L80 for every configuration; picks the model

# 3. Test-year evaluation
python src/task_metric_wait.py     # task metric W for every method
python src/uncertainty.py          # bootstrap intervals and paired p-values
python src/subgroup_l90.py         # L90 within subgroups

# 4. Module 2: distribution shift
python src/shift_analysis.py       # drift detection, training window, post-switch labels, feedback-loop replay

# 5. Field trial
python src/field_trial_power.py sim   # 4,000 simulated trials, about one minute

# 6. Uninspected restaurants and figures
python src/line2_propensity.py     # model of which candidates ACHD inspects
python src/plot_line2.py           # scores for every candidate (results/l90_line2_scores.csv)
python src/plot_report_figures.py  # recall curve and uninspected-restaurant scatter
python src/plot_errorbars.py       # L90 and W by method with intervals
```

`shift_analysis.py` is the slowest step, because the feedback-loop replay refits the model for every replay year
and random draw. Random seeds are fixed in the scripts, so reruns give the same numbers.

## Where each number in the report comes from

| Report item | Script | Output in `results/` |
|---|---|---|
| Sec. 2 capacity numbers | `capacity.py` | `capacity.json` |
| Sec. 4 development table, Appendix C | `recall_targets.py` | `recall_targets.json` |
| Sec. 4 standard errors and p-values | `uncertainty.py` | `uncertainty.json` |
| Sec. 4.1 test table, Appendix D | `uncertainty.py`, `task_metric_wait.py` | `uncertainty.json`, `task_metric_wait.json` |
| Figure 1 | `plot_report_figures.py`, `plot_errorbars.py` | `recall_curve.png`, `errorbars.png` |
| Sec. 4.1 subgroup table | `subgroup_l90.py` | `subgroup_l90.json` |
| Sec. 5 and Appendix D, Module 2 | `shift_analysis.py` | `shift_analysis.json` |
| Sec. 6.1 and Appendix E, power | `field_trial_power.py` | `field_trial_power.json` |
| Appendix F and Figure 2 | `line2_propensity.py`, `plot_line2.py`, `plot_report_figures.py` | `line2_propensity.json`, `uninspected.png` |
| Baselines table | `run_baselines.py` | `baseline_results.json`, `results_table.md` |

## Evaluation setup

| | Dev 2023 | Dev 2024 | Test |
|---|---|---|---|
| Scoring date | Jan 1, 2023 | Jan 1, 2024 | Jan 1, 2025 |
| Label window | Jan–Dec 2023 | Jan–Dec 2024 | Aug 11, 2025–Jul 31, 2026 |
| Records system | old | old | new |
| Restaurants | 1,658 | 2,157 | 1,616 |
| Serious violators | 187 | 332 | 332 |

Features and rules use only inspection reports dated at least 30 days before the scoring date. Models are fit
only on labels known before the scoring date. The two development years select the model, and the test year is
scored once. Restaurants without a routine inspection in the label window have no label and are left out.

## Code layout

Setup and data

| File | Contents |
|---|---|
| `src/config.py` | paths, data sources, dates and constants of the evaluation setup |
| `src/download_wprdc.py` | downloads the public inspection and violation tables |
| `src/accela/` | collects and parses new-system inspection reports |
| `src/history.py` | one row per old-system inspection with its high, medium and low violation counts |
| `src/splits.py` | candidate lists and labels for the development and test sets |
| `src/features.py` | point-in-time history features used by the rules |
| `src/ml_features.py` | the 23 model features |

Baselines and models

| File | Contents |
|---|---|
| `src/baselines.py` | the non-ML rules and their tie-breaking order |
| `src/run_baselines.py` | evaluates every rule |
| `src/train_models.py` | hyperparameter grids, training rows, fitting and selection |
| `src/train_lr5.py` | five-feature logistic regression |
| `src/recall_targets.py` | L90 and L80, model selection on L90 |

Evaluation and analysis

| File | Contents |
|---|---|
| `src/task_metric_wait.py` | task metric W |
| `src/uncertainty.py` | bootstrap intervals and paired significance tests |
| `src/subgroup_l90.py` | L90 by inspection period, location, chain status and history length |
| `src/shift_analysis.py` | Module 2: label, feature and concept drift; training window; post-switch labels; feedback-loop replay with and without random draws |
| `src/field_trial_power.py` | simulated 7-vs-7 inspector-randomized trial, minimum detectable effect and power |
| `src/line2_propensity.py`, `src/plot_line2.py` | inspection model and scores for uninspected candidates |
| `src/plot_report_figures.py`, `src/plot_errorbars.py` | report figures |
| `src/capacity.py` | routine inspections per year |

Earlier checks kept for reference: `prior_check.py` (smoothing constants of the history rate), `recall_noise.py`,
`rule_nohistory_first.py`, `line1_audit.py`, `l90_followups.py`, `report_numbers.py`.

Each script starts with a docstring that states what it computes, its inputs and its output file.
