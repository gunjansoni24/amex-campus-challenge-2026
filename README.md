# Amex Campus Challenge 2026 — Premier Card Profitability Ranking

**Result: 87.1% precision · Top 2% (200th of 9,000+ teams) · Live leaderboard**

Round 1 of American Express's Campus Challenge 2026 asked participants to design a
framework for ranking ~500,000 anonymized Premier Card cardmembers by estimated
profitability to the issuer, using only 23 masked behavioral/financial attributes
(spend, revolving balance, risk score, benefit usage, engagement) — with **no
ground-truth profitability label provided**.

This repo contains the modeling pipeline used for the final submission.

## Problem

- Rank-order ~500K cardmembers by estimated Net Present Value (NPV) to the issuer.
- Select the top 100K (20%) as the "most profitable" segment.
- Scored by precision against the actual top-20% profitable segment, on a held-out
  70/30 public/private split.
- No new rows, no identifier variables, and the solution must run on all customers.

Full problem statement: [`docs/problem_statement.pdf`](docs/problem_statement.pdf)

## Approach

Since there's no labeled target, the pipeline builds its own supervision signal,
then learns from it, then distills the learned model back into something simple
and auditable:

```
Stage 1                    Stage 2                      Stage 3
────────────────────────   ──────────────────────────   ─────────────────────────
10 hand-built P&L       →  Blend ML probabilities     →  Distill trained GBM into
formulas → weighted         with rule-based scores;       an interpretable linear
consensus pseudo-labels     compare candidate rankings     equation via OLS
→ train HistGradient-       (anchor swaps / full            regression against the
BoostingClassifier          rebuilds) before finalizing     raw input features
```

| Stage | File | What it does |
|---|---|---|
| 1 | [`src/01_consensus_pseudolabels_and_gbm.py`](src/01_consensus_pseudolabels_and_gbm.py) | Builds 10 diverse P&L scoring formulas (revolve income, interchange, risk-adjusted variants, etc.), combines their top-100K selections into weighted-consensus pseudo-labels, engineers 25+ features, and trains a `HistGradientBoostingClassifier` against the pseudo-labels. |
| 2 | [`src/02_score_blending_and_ranking.py`](src/02_score_blending_and_ranking.py) | Builds percentile-rank-based scoring "engines" (revolver / interchange / fee-engagement driven), applies soft risk penalties instead of hard exclusion rules, and tests blending/anchor strategies against a prior best submission to compare candidate rankings. |
| 3 | [`src/03_ols_distilled_final_model.py`](src/03_ols_distilled_final_model.py) | Distills the trained GBM into an interpretable linear equation via OLS regression of the model's output scores against the raw features — this is the equation actually submitted for scoring. |

**Why distill a GBM into a linear equation?** The round's guidelines called for a
scalable, deployable equation. A raw gradient boosting model isn't easily
auditable or deployable as a simple scoring rule, so the final step regresses
the GBM's learned output against the original features to recover an
interpretable linear surrogate — keeping the nonlinear pattern-learning benefit
of the GBM while submitting something transparent and simple to compute at scale.

## Key engineered features

- **Expected credit loss** — interaction term `f1 * f11` (balance × risk score), proxying balance exposed to default.
- **Reward/points liability** — `5× premium spend + 1× non-premium spend`, matching the card's actual rewards structure.
- **Reward density / net redemption** — reward liability normalized by spend; redemption net of fees.
- **Risk-adjusted revolving balance**, **spend-per-card**, **log/sqrt transforms of balance** — to capture diminishing/nonlinear marginal effects.
- **Structural missing-value flags** — missing values in limit/benefit fields (f17, f18, f22, f23) were treated as informative signals (e.g., "benefit never activated") rather than imputed away.

## Business logic

- Hard exclusions applied only to terminal/negative states — documented churn intent and default flags override the score entirely, since these customers aren't viable profitability targets regardless of spend.
- Premium-tier spend is treated as a plausible near-term loss-leader if it drives wallet share and retention, consistent with typical premium card economics.

## Results

- **87.1% precision** identifying the top 20% most profitable cardmembers on the live leaderboard.
- **Top 2%** overall — ranked 200th of 9,000+ registered teams.

## Repo structure

```
├── src/
│   ├── 01_consensus_pseudolabels_and_gbm.py
│   ├── 02_score_blending_and_ranking.py
│   └── 03_ols_distilled_final_model.py
├── docs/
│   ├── problem_statement.pdf
│   └── profitability_framework.md
├── requirements.txt
└── README.md
```

> **Note on data:** Per competition rules, the raw customer dataset is not
> redistributed in this repo. Scripts expect a `data/` folder with the
> competition CSV and submission template (see each script's `--data` /
> `--template` arguments).

## Running

```bash
pip install -r requirements.txt

python src/01_consensus_pseudolabels_and_gbm.py --data data/campus_challenge_r1_data.csv --template data/submission_template.xlsx
python src/02_score_blending_and_ranking.py --data data/campus_challenge_r1_data.csv --template data/submission_template.xlsx
python src/03_ols_distilled_final_model.py --data data/campus_challenge_r1_data.csv --template data/submission_template.xlsx
```

## Context

American Express Campus Challenge is a national analytics/strategy competition
for campus students, run by Amex India's Centre of Excellence. Round 1 is a
data-driven analytical round; later rounds involve a case study and presentation.
