"""
Stage 1 -- Consensus Pseudo-Labels + Gradient Boosting
-------------------------------------------------------
The competition provides only raw cardmember attributes with no ground-truth
profitability label. To work around this:

  1. Build 10 independently-reasoned P&L formulas (revolve income, interchange,
     rewards cost, risk, engagement, etc.), each reflecting a different plausible
     view of issuer economics.
  2. Combine their top-100K selections into a weighted-consensus pseudo-label,
     reducing sensitivity to any single formula's assumptions.
  3. Train a HistGradientBoostingClassifier against the consensus labels to learn
     nonlinear and interaction effects across all 23 features.

Output of this stage feeds Stage 2 (blending) and Stage 3 (OLS distillation).

Usage:
    python 01_consensus_pseudolabels_and_gbm.py
"""
import argparse
import pandas as pd
import numpy as np
import os
import shutil
from openpyxl import load_workbook
import warnings
from sklearn.ensemble import HistGradientBoostingClassifier  # Handles NaN natively

warnings.filterwarnings('ignore')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/campus_challenge_r1_data.csv")
    p.add_argument("--template", default="data/submission_template.xlsx")
    p.add_argument("--baseline", default="outputs/submission_baseline.xlsx",
                    help="Earlier baseline submission used as a comparison anchor")
    p.add_argument("--output-dir", default="outputs")
    return p.parse_args()


ARGS = parse_args()
DATA_PATH = ARGS.data
TEMPLATE_PATH = ARGS.template
V7_PATH = ARGS.baseline
OUTPUT_DIR = ARGS.output_dir

def write_submission(df, selected_indices, name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"submission_{name}.xlsx")
    shutil.copy(TEMPLATE_PATH, out_path)
    pred = np.zeros(len(df), dtype=int)
    pred[selected_indices] = 1
    wb = load_workbook(out_path)
    ws = wb["Predictions"]
    ids = df['id'].values
    for r, (idv, pv) in enumerate(zip(ids, pred), start=2):
        ws.cell(row=r, column=1, value=int(idv))
        ws.cell(row=r, column=2, value=int(pv))
    if "Profitability Framework" in wb.sheetnames:
        ws2 = wb["Profitability Framework"]
        rows = [
            ("Variables Used", "All 23 features + engineered features via ML."),
            ("Profitability Equation", f"HistGradientBoosting ensemble trained on consensus of 10 diverse P&L formulas. Variant: {name}"),
            ("Prediction Logic", "ML model predicts profitability probability, top 100k selected."),
            ("Variable Selection Logic", "Tree model auto-selects features based on information gain."),
            ("Coefficient/Weight Derivation", "Learned via gradient boosting on diverse formula consensus."),
            ("Feature Transformations", "Engineered: expected_loss, total_spend, sqrt_f1, f1*spend interaction, reward_ratio."),
            ("Business Logic", "Ensemble of 10 formulas captures interest income, interchange, rewards cost, benefits, risk."),
            ("Assumptions", "Nonlinear patterns exist that linear formulas miss."),
            ("Validation Approach", "Overlap analysis with 0.799 baseline."),
            ("Additional Notes", f"Variant: {name}"),
        ]
        for r, (sec, resp) in enumerate(rows, start=2):
            ws2.cell(row=r, column=1, value=sec)
            ws2.cell(row=r, column=2, value=resp)
    wb.save(out_path)
    print(f"  Saved {out_path}")

def main():
    df = pd.read_csv(DATA_PATH)
    
    # Fill NAs for formula calculations only
    df_filled = df.copy()
    for c in df_filled.columns:
        if c in ['f19', 'f20']:
            df_filled[c] = df_filled[c].fillna(1)
        elif c not in ['f17', 'f18', 'f22', 'f23']:  # Keep NaN for ML (tree handles it)
            df_filled[c] = df_filled[c].fillna(0)
    
    v7_mask = pd.read_excel(V7_PATH, sheet_name="Predictions")['Prediction'].fillna(0).astype(int).values == 1
    
    f1=df_filled['f1'].values; f2=df_filled['f2'].values; f3=df_filled['f3'].values
    f4=df_filled['f4'].values; f5=df_filled['f5'].values
    f6=df_filled['f6'].values; f7=df_filled['f7'].values; f8=df_filled['f8'].values
    f9=df_filled['f9'].values; f10=df_filled['f10'].values; f11=df_filled['f11'].values
    f12=df_filled['f12'].values; f13=df_filled['f13'].values; f14=df_filled['f14'].values
    f15=df_filled['f15'].values; f16=df_filled['f16'].values
    f19=df_filled['f19'].values; f20=df_filled['f20'].values; f21=df_filled['f21'].values
    f22=df_filled['f22'].values; f23=df_filled['f23'].values
    
    tcs = f6+f7+f8+f9+f10
    ps = f6+f9
    pe = 5*ps + 1*(tcs-ps)
    risk_adj = np.clip(1.0 - 10.0 * f11, 0, 1)
    
    # ================================================================
    # Create 10 diverse formulas for consensus pseudo-labels
    # ================================================================
    print("Creating diverse formula ensemble...")
    
    diverse = {}
    
    # 1. v7 (our 0.799 baseline)
    diverse['v7'] = (
        f1*0.22*risk_adj + tcs*0.025 + f5*0.025
        + (f20-1)*200 + (f19-1)*100
        - pe*0.006 - f4*0.002 - f21*0.004
        - f13*35 - f14 - f15*15 - f16
        - f3*5000 - f2*3000 + f12*2
    )
    
    # 2. Pure revolving income
    diverse['revolve'] = f1*0.20 - f1*f11*2.0 - f3*5000 - f2*3000
    
    # 3. Pure interchange
    diverse['spend'] = tcs*0.025 + f5*0.025 - pe*0.008 - f3*5000 - f2*3000
    
    # 4. Only pe for rewards (no double-count)
    diverse['pe_only'] = (
        f1*0.20 - f1*f11*2.0 + tcs*0.025 + f5*0.025
        + (f20-1)*200 + (f19-1)*100
        - pe*0.007 - f13*35 - f14 - f15*15 - f16
        - f3*5000 - f2*3000 + f12*2
    )
    
    # 5. Only f21 for rewards
    diverse['f21_only'] = (
        f1*0.20 - f1*f11*2.0 + tcs*0.025 + f5*0.025
        + (f20-1)*200 + (f19-1)*100
        - f21*0.008 - f13*35 - f14 - f15*15 - f16
        - f3*5000 - f2*3000 + f12*2
    )
    
    # 6. Engagement heavy
    diverse['engage'] = (
        f1*0.22*risk_adj + tcs*0.025 + f5*0.025
        - pe*0.006 - f4*0.002 - f21*0.004
        - f13*35 - f14 - f15*15 - f16
        - f3*5000 - f2*3000 + f12*10 + f22*10
    )
    
    # 7. Low risk focus
    diverse['low_risk'] = (
        f1*0.15 - f1*f11*5.0 + tcs*0.030 + f5*0.030
        - pe*0.006 - f13*35 - f14 - f15*15 - f16
        - f3*10000 - f2*5000
    )
    
    # 8. High NIM
    diverse['hi_nim'] = (
        f1*0.30*risk_adj + tcs*0.020 + f5*0.020
        - pe*0.006 - f4*0.002 - f21*0.004
        - f13*35 - f14 - f15*15 - f16
        - f3*5000 - f2*3000 + f12*2
    )
    
    # 9. Category-specific
    diverse['cat_ic'] = (
        f1*0.22*risk_adj + f6*0.030 + f7*0.025 + f8*0.018 + f9*0.030 + f10*0.020 + f5*0.020
        - pe*0.006 - f4*0.002 - f21*0.004
        - f13*35 - f14 - f15*15 - f16
        - f3*5000 - f2*3000 + f12*2
    )
    
    # 10. Sqrt f1
    diverse['sqrt'] = (
        np.sqrt(f1)*20*risk_adj + tcs*0.025 + f5*0.025
        - pe*0.006 - f4*0.002 - f21*0.004
        - f13*35 - f14 - f15*15 - f16
        - f3*5000 - f2*3000 + f12*2
    )
    
    # Consensus: weighted vote
    weights = {'v7': 3.0, 'revolve': 1.0, 'spend': 1.0, 'pe_only': 2.0,
               'f21_only': 2.0, 'engage': 1.0, 'low_risk': 1.0,
               'hi_nim': 1.5, 'cat_ic': 1.5, 'sqrt': 1.5}
    
    consensus = np.zeros(len(df))
    total_w = 0
    for name, scores in diverse.items():
        sel = np.argsort(scores)[-100000:]
        m = np.zeros(len(df)); m[sel] = 1.0
        w = weights[name]
        consensus += m * w
        total_w += w
        ov = (m.astype(bool) & v7_mask).sum()
        print(f"  {name}: overlap={ov}")
    consensus /= total_w
    
    high_conf = (consensus > 0.8).sum()
    low_conf = (consensus < 0.2).sum()
    print(f"\nHigh confidence: {high_conf}, Low confidence: {low_conf}, Uncertain: {500000-high_conf-low_conf}")
    
    # ================================================================
    # Build features for ML (keep NaN for f17, f18, f22, f23 - tree handles them)
    # ================================================================
    print("\nBuilding feature matrix...")
    
    features = pd.DataFrame({
        'f1': df['f1'].fillna(0),
        'f2': df['f2'].fillna(0),
        'f3': df['f3'].fillna(0),
        'f4': df['f4'].fillna(0),
        'f5': df['f5'].fillna(0),
        'f6': df['f6'].fillna(0),
        'f7': df['f7'].fillna(0),
        'f8': df['f8'].fillna(0),
        'f9': df['f9'].fillna(0),
        'f10': df['f10'].fillna(0),
        'f11': df['f11'].fillna(0),
        'f12': df['f12'].fillna(0),
        'f13': df['f13'].fillna(0),
        'f14': df['f14'].fillna(0),
        'f15': df['f15'].fillna(0),
        'f16': df['f16'].fillna(0),
        'f17': df['f17'],  # Keep NaN - tree handles it
        'f18': df['f18'],  # Keep NaN
        'f19': df['f19'].fillna(1),
        'f20': df['f20'].fillna(1),
        'f21': df['f21'].fillna(0),
        'f22': df['f22'],  # Keep NaN
        'f23': df['f23'],  # Keep NaN
        # Engineered
        'total_spend': tcs,
        'premium_spend': ps,
        'points_earned': pe,
        'expected_loss': f1 * f11,
        'log_f1': np.log1p(f1),
        'sqrt_f1': np.sqrt(f1),
        'f1_x_spend': np.sqrt(f1 * (tcs + 1)),
        'spend_per_card': tcs / np.maximum(f20, 1),
        'f1_risk_adj': f1 * (1 - f11),
        'reward_density': np.where(tcs > 0, pe / (tcs + 1), 0),
        'net_redemption': f21 - f4,
    })
    
    # ================================================================
    # Train HistGradientBoosting (handles NaN natively)
    # ================================================================
    # Create labels from consensus
    consensus_top = np.argsort(consensus)[-100000:]
    y = np.zeros(len(df), dtype=int)
    y[consensus_top] = 1
    
    configs = [
        {'n_estimators': 500, 'max_depth': 6, 'learning_rate': 0.05, 'min_samples_leaf': 50, 'name': 'deep'},
        {'n_estimators': 300, 'max_depth': 4, 'learning_rate': 0.1, 'min_samples_leaf': 200, 'name': 'shallow'},
        {'n_estimators': 800, 'max_depth': 8, 'learning_rate': 0.03, 'min_samples_leaf': 30, 'name': 'ultra'},
    ]
    
    for cfg in configs:
        print(f"\nTraining {cfg['name']} model (n={cfg['n_estimators']}, depth={cfg['max_depth']})...")
        
        model = HistGradientBoostingClassifier(
            max_iter=cfg['n_estimators'],
            max_depth=cfg['max_depth'],
            learning_rate=cfg['learning_rate'],
            min_samples_leaf=cfg['min_samples_leaf'],
            random_state=42
        )
        model.fit(features, y)
        
        proba = model.predict_proba(features)[:, 1]
        
        # Pure ML selection
        ml_sel = np.argsort(proba)[-100000:]
        ml_mask = np.zeros(len(df), dtype=bool)
        ml_mask[ml_sel] = True
        ml_ov = (ml_mask & v7_mask).sum()
        
        print(f"  Pure ML: overlap={ml_ov}, f1={df.loc[ml_mask,'f1'].mean():.0f}, "
              f"prem={(df.loc[ml_mask,'f6']+df.loc[ml_mask,'f9']).mean():.0f}, "
              f"f2={df.loc[ml_mask,'f2'].mean():.4f}, f11={df.loc[ml_mask,'f11'].mean():.4f}")
        
        write_submission(df, ml_sel, f"v15_ml_{cfg['name']}")
        
        # Blend with v7
        v7_scores = diverse['v7']
        v7_n = (v7_scores - v7_scores.min()) / (v7_scores.max() - v7_scores.min())
        ml_n = (proba - proba.min()) / (proba.max() - proba.min())
        
        print(f"  Blends:")
        for bw in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
            blended = (1-bw)*v7_n + bw*ml_n
            sel = np.argsort(blended)[-100000:]
            m = np.zeros(len(df), dtype=bool); m[sel] = True
            ov = (m & v7_mask).sum()
            f1_m = df.loc[m,'f1'].mean()
            prem_m = (df.loc[m,'f6']+df.loc[m,'f9']).mean()
            f2_m = df.loc[m,'f2'].mean()
            print(f"    {int(bw*100)}% ML: overlap={ov}, f1={f1_m:.0f}, prem={prem_m:.0f}, f2={f2_m:.4f}")
            
            if bw == 0.3:
                write_submission(df, sel, f"v16_blend_{cfg['name']}_30pct")
            elif bw == 0.5:
                write_submission(df, sel, f"v16_blend_{cfg['name']}_50pct")
    
    print("\nDone! All submissions saved.")

if __name__ == '__main__':
    main()
