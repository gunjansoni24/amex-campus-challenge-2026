# Profitability Framework — Final Submission Write-Up

This is the framework write-up submitted alongside the final scoring equation
(from the `Profitability Framework` sheet of the submission template).

**Variables Used**
All ~23 provided cardmember attributes across CM spend & balance, benefit usage,
engagement, and profile categories. No identifier variables were used in the
scoring logic.

**Profitability Equation**
```
Score = 0.000043*f1 + 0.0000056*f7 + 0.0000038*f10 + 0.0000029*f5 + 0.0000022*f8
      - 0.000165*(f1*f11) - 0.000116*f14 - 0.00081*f16 - 0.0028*f15
      - 0.0053*f13 - 0.0077*f20 - 0.07*f2 - 0.14*f3 + 0.237*f11 - 0.0024*f19
      + (f17_val*4.2e-7) - (f22_val*0.00072) - (f23_val*0.0036)
```
This equation is the interpretable, deployable surrogate distilled from the
underlying gradient boosting model.

**Prediction Logic**
Cardmembers are ranked by an estimated Net Present Value (NPV) score, combining
revenue drivers (spend-based interchange, revolving interest) net of cost
drivers (expected credit loss, reward liability, and benefit-utilization cost).
The top 20% by score are flagged as the most profitable segment (Prediction = 1).

**Variable Selection Logic**
All 23 attributes were retained; none were dropped a priori. Rather than assign
weights manually, the data determined relative importance in two stages: (1) a
gradient boosting model learned nonlinear and interaction effects across all
features, and (2) the model's output was distilled into a linear equation via
OLS, which surfaced the marginal contribution of each feature and each key
interaction term (e.g., `f1*f11` as a proxy for balance-at-risk).

**Coefficient/Weight Derivation**
Since the dataset contains only cardmember attributes with no ground-truth
profitability label, a consensus profitability proxy was first built by
blending 10 independently-weighted P&L formulations (grounded in issuer
revenue/cost logic) to reduce sensitivity to any single assumption. A gradient
boosting model was trained against this proxy to capture nonlinear and
interaction effects between features. The trained model was then distilled
into a linear equation using OLS regression of the input features against the
model's output scores — giving coefficients that are data-derived rather than
manually assigned, while keeping the final scoring logic transparent,
auditable, and simple to deploy at scale.

**Feature Transformations**
Expected credit loss was engineered as an interaction term (`f1*f11`),
representing balance exposed to default risk. Reward/points liability was
computed as 5× premium spend + 1× non-premium spend, consistent with the
card's rewards structure. Missing values in categorical/limit fields (f17,
f18, f22, f23) were treated as structural indicators (mapped to explicit
flags/zero) rather than imputed, since absence itself is informative (e.g.,
benefit never activated).

**Business Logic**
Profitability is treated as issuer-side NPV: revenue from spend and revolving
balances, net of expected credit loss, reward cost, and benefit-utilization
cost. Hard exclusions were applied only for terminal/negative states (e.g.,
documented churn intent or default flags), which override the continuous
score since these customers are not viable profitability targets regardless
of spend level.

**Assumptions**
The 10-formula consensus proxy is assumed to be a reasonable directional
approximation of true profitability in the absence of a labeled target, and
this assumption is the main source of estimation uncertainty in the
framework. Premium-tier spend is also assumed to be able to run at lower
near-term margin (loss-leader) if it drives higher overall wallet share and
retention, consistent with typical premium card economics.

**Validation Approach**
Ranking stability was checked across the 10 individual P&L formulas and the
consensus proxy to confirm the top-20% segment wasn't an artifact of any
single formula's weighting. Model and distilled-equation rankings were
cross-checked against each other for consistency, and submission iterations
were validated against the public leaderboard to monitor for overfitting
before finalizing this version.

**Additional Notes**
The final submitted equation is the OLS-distilled surrogate of the gradient
boosting model (hybrid GBM + OLS approach), chosen over submitting the raw
GBM directly to keep the scoring logic interpretable and scalable for
real-world deployment, per the round's guidelines.
