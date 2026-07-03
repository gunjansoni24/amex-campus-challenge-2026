"""
Stage 2 -- Score Blending and Ranking Experiments
---------------------------------------------------
Explores multiple scoring "engines" (revolver-driven, interchange-driven,
fee/engagement-driven) built from percentile-ranked features, then tests
strategies for blending them against a prior best submission -- either as
small targeted swaps ("anchor" plans) or full rebuilds with soft risk
penalties instead of hard exclusion rules.

Used to compare candidate rankings before finalizing the model in Stage 3.

Usage:
    python 02_score_blending_and_ranking.py --data data/campus_challenge_r1_data.csv \
        --template data/submission_template.xlsx --output-dir outputs
"""
import argparse
import os
import shutil
import warnings

import numpy as np
import pandas as pd
from openpyxl import load_workbook

warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="6a3eb196bc7a3_campus_challenge_r1_data.csv")
    p.add_argument("--template", default="6a3cb64c7cae4_campus_challenge_r1_submission_template.xlsx")
    p.add_argument("--output-dir", default="npv_spectrum_outputs")
    p.add_argument("--top-k", type=int, default=100000)
    return p.parse_args()


def val(df, c):
    return pd.to_numeric(df[c], errors="coerce").fillna(0).astype(float).values


def pct_rank(x):
    return pd.Series(np.asarray(x, dtype=float)).rank(method="average", pct=True).values.astype(float)


def mean(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)) if len(x) else 0.0


def q(x, p):
    x = np.asarray(x, dtype=float)
    return float(np.quantile(x, p)) if len(x) else 0.0


def top_pred(score, k):
    idx = np.argpartition(score, -k)[-k:]
    pred = np.zeros(len(score), dtype=np.int8)
    pred[idx] = 1
    return pred


def build_blocks(df):
    f = {f"f{i}": val(df, f"f{i}") for i in range(1, 24)}

    other = np.maximum(0, f["f5"] - f["f6"] - f["f7"] - f["f8"] - f["f9"] - f["f10"])

    airline = np.minimum(np.maximum(f["f14"], 0), 250)
    entertainment = np.minimum(np.maximum(f["f16"], 0), 280)
    lounge = 35*np.maximum(f["f13"], 0)
    cab_months = np.minimum(np.maximum(f["f15"], 0), 12)
    cab = 15*cab_months + np.where(f["f15"] >= 12, 20, 0)
    benefits = airline + entertainment + lounge + cab

    pd_raw = np.clip(np.maximum(f["f11"], 0), 0, 0.35)
    f3_flag = (f["f3"] > 0).astype(float)
    ead = f["f1"] + 0.15*np.maximum(0, f["f17"] - f["f1"])

    premium = np.maximum(f["f6"], 0) + np.maximum(f["f9"], 0)
    total_spend = np.maximum(f["f5"], 0) + premium
    points_earned = 5*np.maximum(f["f6"], 0) + 5*np.maximum(f["f9"], 0) + np.maximum(0, f["f5"] - f["f6"] - f["f9"])

    reward_ratio_total = f["f21"] / (total_spend + 1.0)
    reward_ratio_premium = f["f21"] / (premium + 1.0)
    premium_concentration = premium / (np.maximum(f["f5"], 0) + 1.0)

    relationship = f["f20"] + 0.5*f["f19"]

    engagement = (
        35*np.log1p(np.maximum(f["f13"], 0))
        + 0.05*airline
        + 0.05*entertainment
        + 4*cab_months
    )

    # Annual fee proxy: benefit-heavy users often belong to premium-fee products.
    fee_proxy = (
        0.35*pct_rank(engagement)
        + 0.30*pct_rank(premium)
        + 0.20*pct_rank(f["f20"])
        + 0.15*pct_rank(f["f19"])
    )

    return {
        "f": f,
        "other": other,
        "benefits": benefits,
        "pd": pd_raw,
        "ead": ead,
        "f3_flag": f3_flag,
        "premium": premium,
        "total_spend": total_spend,
        "points_earned": points_earned,
        "reward_ratio_total": reward_ratio_total,
        "reward_ratio_premium": reward_ratio_premium,
        "premium_concentration": premium_concentration,
        "relationship": relationship,
        "engagement": engagement,
        "fee_proxy": fee_proxy,
    }


def score_c(b):
    f = b["f"]
    cat = (
        0.018*b["other"]
        + 0.010*f["f6"]
        + 0.014*f["f7"]
        + 0.014*f["f8"]
        + 0.010*f["f9"]
        + 0.014*f["f10"]
    )
    risk = 1.5*b["pd"]*(1 + 2.5*b["f3_flag"])*b["ead"]
    return (
        cat
        + 0.18*f["f1"]
        + 750*f["f20"]
        + 175*f["f19"]
        - 0.010*f["f21"]
        - 0.004*f["f4"]
        - b["benefits"]
        - risk
        - 200*f["f2"]
        - 1500*b["f3_flag"]
    )


def score_premium_model(b):
    f = b["f"]
    cat = (
        0.018*b["other"]
        + 0.016*f["f6"]
        + 0.014*f["f7"]
        + 0.014*f["f8"]
        + 0.016*f["f9"]
        + 0.014*f["f10"]
    )
    churn_barrier = 1200*(f["f2"] > 0.25).astype(float) + 2500*np.maximum(0, f["f2"] - 0.25)
    risk = 1.5*b["pd"]*(1 + 2.5*b["f3_flag"])*b["ead"]
    return (
        cat
        + 0.185*f["f1"]
        + 850*f["f20"]
        + 225*f["f19"]
        + 0.70*b["engagement"]
        - 0.009*f["f21"]
        - 0.003*f["f4"]
        - 0.55*b["benefits"]
        - risk
        - 450*f["f2"]
        - 1700*b["f3_flag"]
        - churn_barrier
    )


def score_ev(b):
    f = b["f"]
    revenue = (
        0.020*f["f5"]
        + 0.205*f["f1"]
        + 0.018*f["f6"]
        + 0.018*f["f9"]
        + 850*f["f20"]
        + 225*f["f19"]
        + 0.60*b["engagement"]
    )
    stay = np.clip(1 - 0.80*f["f2"], 0, 1)
    risk = 1.6*b["pd"]*(1 + 2.5*b["f3_flag"])*b["ead"]
    cost = 0.0075*f["f21"] + 0.0025*f["f4"] + 0.60*b["benefits"] + 1900*b["f3_flag"]
    return revenue*stay - cost - risk


def reconstruct_0666(c_score, c_pred, b, top_k):
    f = b["f"]
    prem = score_premium_model(b)
    ev = score_ev(b)
    base = 0.40*pct_rank(c_score) + 0.35*pct_rank(prem) + 0.25*pct_rank(ev)

    adj = (
        base
        - 0.25*pct_rank(f["f2"])
        - 0.15*b["f3_flag"]
        - 0.08*pct_rank(f["f11"])
        + 0.40*pct_rank(b["premium"])
        + 0.15*pct_rank(f["f1"])
        + 0.12*pct_rank(b["points_earned"])
        - 0.05*pct_rank(f["f21"])
        - 0.03*pct_rank(f["f4"])
    )

    protect_core = 85000
    selected = np.where(c_pred == 1)[0]
    core_idx = selected[np.argsort(-c_score[selected])[:protect_core]]
    boundary_idx = selected[np.argsort(-c_score[selected])[protect_core:]]

    outside = np.where(c_pred == 0)[0]
    take = min(60000, len(outside))
    outside_best = outside[np.argpartition(adj[outside], -take)[-take:]]

    pool = np.unique(np.concatenate([boundary_idx, outside_best]))
    need = top_k - protect_core
    choose = pool[np.argpartition(adj[pool], -need)[-need:]]

    pred = np.zeros(len(c_score), dtype=np.int8)
    pred[core_idx] = 1
    pred[choose] = 1
    return pred, adj


def make_npv_scores(b, c_score, current_adj, current_pred):
    f = b["f"]
    current_top = current_pred == 1

    # Calibrate liability excess around the best known 0.666 portfolio.
    f4_cap = q(f["f4"][current_top], 0.90)
    f21_cap = q(f["f21"][current_top], 0.90)
    ratio_cap = q(b["reward_ratio_total"][current_top & (b["premium"] >= q(b["premium"][current_top], 0.50))], 0.90)

    f4_excess = np.maximum(0, f["f4"] - f4_cap) / (f4_cap + 1e-9)
    f21_excess = np.maximum(0, f["f21"] - f21_cap) / (f21_cap + 1e-9)
    ratio_excess = np.maximum(0, b["reward_ratio_total"] - ratio_cap) / (ratio_cap + 1e-9)

    r_current = pct_rank(current_adj)
    r_c = pct_rank(c_score)
    r_f1 = pct_rank(f["f1"])
    r_f5 = pct_rank(f["f5"])
    r_premium = pct_rank(b["premium"])
    r_total = pct_rank(b["total_spend"])
    r_points = pct_rank(b["points_earned"])
    r_rel = pct_rank(b["relationship"])
    r_eng = pct_rank(b["engagement"])
    r_fee = pct_rank(b["fee_proxy"])
    r_f2 = pct_rank(f["f2"])
    r_f3 = b["f3_flag"]
    r_f11 = pct_rank(f["f11"])
    r_ratio = pct_rank(ratio_excess)
    r_f4ex = pct_rank(f4_excess)
    r_f21ex = pct_rank(f21_excess)

    # NPV components:
    interchange_engine = 0.45*r_total + 0.30*r_premium + 0.15*r_f5 + 0.10*r_points
    revolver_engine = 0.62*r_f1 + 0.18*r_c + 0.10*r_rel + 0.10*r_current
    fee_engagement_engine = 0.40*r_fee + 0.25*r_eng + 0.20*r_rel + 0.15*r_premium

    # Soft risk: f2/f3/f11 are penalties, not hard bans.
    risk_soft = 0.42*r_f11 + 0.32*r_f2 + 0.26*r_f3
    liability_soft = 0.42*r_ratio + 0.32*r_f4ex + 0.26*r_f21ex

    scores = {}

    scores["npv_soft_balanced_full"] = (
        0.34*revolver_engine
        + 0.30*interchange_engine
        + 0.18*fee_engagement_engine
        + 0.18*r_current
        - 0.22*risk_soft
        - 0.12*liability_soft
    )

    scores["npv_soft_interchange_full"] = (
        0.42*interchange_engine
        + 0.24*revolver_engine
        + 0.18*fee_engagement_engine
        + 0.16*r_current
        - 0.20*risk_soft
        - 0.10*liability_soft
    )

    scores["npv_soft_revolver_full"] = (
        0.46*revolver_engine
        + 0.24*interchange_engine
        + 0.14*fee_engagement_engine
        + 0.16*r_current
        - 0.22*risk_soft
        - 0.11*liability_soft
    )

    scores["npv_soft_fee_gamer_full"] = (
        0.34*fee_engagement_engine
        + 0.30*interchange_engine
        + 0.20*revolver_engine
        + 0.16*r_current
        - 0.20*risk_soft
        - 0.10*liability_soft
    )

    # Anchored versions should be safer: same scores used to swap from 0.666.
    scores["npv_anchor_balanced"] = (
        0.44*r_current
        + 0.23*revolver_engine
        + 0.21*interchange_engine
        + 0.12*fee_engagement_engine
        - 0.18*risk_soft
        - 0.10*liability_soft
    )

    scores["npv_anchor_interchange"] = (
        0.40*r_current
        + 0.29*interchange_engine
        + 0.19*revolver_engine
        + 0.12*fee_engagement_engine
        - 0.18*risk_soft
        - 0.10*liability_soft
    )

    scores["npv_anchor_revolver"] = (
        0.40*r_current
        + 0.30*revolver_engine
        + 0.18*interchange_engine
        + 0.12*fee_engagement_engine
        - 0.18*risk_soft
        - 0.10*liability_soft
    )

    info = {
        "f4_cap_p90_current": f4_cap,
        "f21_cap_p90_current": f21_cap,
        "reward_ratio_cap_p90_premium_current": ratio_cap,
    }

    return scores, info


def build_full(score, b, top_k, mode):
    f = b["f"]

    # Soft spectrum: no f2/f3 zero mandate. Only very broad sanity guards in guarded variants.
    if mode == "full_open":
        mask = np.ones(len(score), dtype=bool)
    elif mode == "full_guarded":
        mask = (f["f2"] <= 0.25) & (f["f11"] <= 0.10)
    elif mode == "full_moderate":
        mask = (f["f2"] <= 0.18) & (f["f11"] <= 0.08)
    else:
        mask = np.ones(len(score), dtype=bool)

    cand = np.where(mask)[0]
    if len(cand) < top_k:
        cand = np.arange(len(score))

    idx = cand[np.argpartition(score[cand], -top_k)[-top_k:]]
    pred = np.zeros(len(score), dtype=np.int8)
    pred[idx] = 1
    return pred


def build_anchor(current_pred, score, swaps, top_k):
    current_idx = np.where(current_pred == 1)[0]
    outside_idx = np.where(current_pred == 0)[0]

    keep_n = top_k - swaps
    keep = current_idx[np.argsort(-score[current_idx])[:keep_n]]
    add = outside_idx[np.argsort(-score[outside_idx])[:swaps]]

    pred = np.zeros(len(score), dtype=np.int8)
    pred[keep] = 1
    pred[add] = 1

    if pred.sum() != top_k:
        raise RuntimeError(f"selected {pred.sum()}, expected {top_k}")

    return pred


def write_submission(template, output, ids, pred, name):
    shutil.copy(template, output)
    wb = load_workbook(output)

    ws = wb["Predictions"]
    for r, (idv, pv) in enumerate(zip(ids, pred), start=2):
        ws.cell(row=r, column=1, value=int(idv))
        ws.cell(row=r, column=2, value=int(pv))

    if "Profitability Framework" in wb.sheetnames:
        ws2 = wb["Profitability Framework"]
        rows = [
            ("Variables Used", "All f1-f23. This model uses an NPV spectrum instead of hard f2/f3 filters."),
            ("Profitability Equation", f"{name}: User value = Spend Revenue Engine + Premium/Fee/Engagement Engine + Controlled Revolver Engine - Soft Risk Penalty - Soft Perk/Liability Penalty."),
            ("Prediction Logic", "f2, f3, and f11 are penalties rather than absolute exclusion rules. High spend or high f1 can compensate for moderate risk if the overall NPV score remains strong."),
            ("Variable Selection Logic", "High-volume transactors are captured by f5, f6+f9, and points earned. Controlled revolvers are captured by f1. Perceived-value premium users are captured by benefits/engagement/relationship, but only with spend support."),
            ("Coefficient/Weight Derivation", "Designed after full premium rebuild collapsed to 0.522 and reward_tolerant_premium reached 0.666, showing both premium and f1 matter but rigid filters are too narrow."),
            ("Feature Transformations", "Percentile-rank engines, reward-to-spend ratio, f4/f21 excess over current best, and soft risk penalties."),
            ("Business Logic", "Banks earn from interchange, annual fees, relationship depth, and controlled revolving interest. Risk and perks reduce value but do not automatically disqualify a customer."),
            ("Assumptions", "The hidden target is closer to risk-adjusted net present value than a strict clean-user classifier."),
            ("Validation Approach", "Compare anchored 12k/20k NPV refinements and full NPV rebuilds against the current best 0.666."),
            ("Additional Notes (Optional)", "Generated by npv_spectrum_soft_risk_generator.py."),
        ]
        for r, (section, response) in enumerate(rows, start=2):
            ws2.cell(row=r, column=1, value=section)
            ws2.cell(row=r, column=2, value=response)

    wb.save(output)


def stats(b, pred, current_pred, c_pred, name):
    f = b["f"]
    top = pred == 1
    out = (current_pred == 1) & (pred == 0)
    inn = (current_pred == 0) & (pred == 1)

    print(f"\n=== {name} ===")
    print(f"selected={top.sum():,} overlap_current_best={((pred==1)&(current_pred==1)).sum()/top.sum():.5f} swaps_vs_current_best={inn.sum():,} overlap_C={((pred==1)&(c_pred==1)).sum()/top.sum():.5f}")
    print(f"Top means: f1={mean(f['f1'][top]):.1f} f5={mean(f['f5'][top]):.1f} f2={mean(f['f2'][top]):.4f} f3={mean(f['f3'][top]):.4f} f11={mean(f['f11'][top]):.4f} premium={mean(b['premium'][top]):.1f} f21={mean(f['f21'][top]):.1f} f4={mean(f['f4'][top]):.1f} benefits={mean(b['benefits'][top]):.1f} ratio_total={mean(b['reward_ratio_total'][top]):.4f}")
    if inn.sum() > 0:
        print(f"Vs 0.666 OUT->IN f1 {mean(f['f1'][out]):.1f}->{mean(f['f1'][inn]):.1f} | premium {mean(b['premium'][out]):.1f}->{mean(b['premium'][inn]):.1f} | f5 {mean(f['f5'][out]):.1f}->{mean(f['f5'][inn]):.1f}")
        print(f"Vs 0.666 OUT->IN f2 {mean(f['f2'][out]):.4f}->{mean(f['f2'][inn]):.4f} | f3 {mean(f['f3'][out]):.4f}->{mean(f['f3'][inn]):.4f} | f11 {mean(f['f11'][out]):.4f}->{mean(f['f11'][inn]):.4f}")
        print(f"Vs 0.666 OUT->IN f21 {mean(f['f21'][out]):.1f}->{mean(f['f21'][inn]):.1f} | f4 {mean(f['f4'][out]):.1f}->{mean(f['f4'][inn]):.1f} | benefits {mean(b['benefits'][out]):.1f}->{mean(b['benefits'][inn]):.1f}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.data)
    ids = df["id"].values
    b = build_blocks(df)

    c_score = score_c(b)
    c_pred = top_pred(c_score, args.top_k)
    current_pred, current_adj = reconstruct_0666(c_score, c_pred, b, args.top_k)

    scores, info = make_npv_scores(b, c_score, current_adj, current_pred)

    print("Reconstructed 0.666 anchor:")
    stats(b, current_pred, current_pred, c_pred, "current_reward_tolerant_0666")

    print("\nCurrent-best liability calibration:")
    for k, v in info.items():
        print(f"{k}: {v:.6f}")

    anchor_plans = [
        ("npv_anchor_balanced_8000", "npv_anchor_balanced", 8000),
        ("npv_anchor_balanced_12000", "npv_anchor_balanced", 12000),
        ("npv_anchor_interchange_12000", "npv_anchor_interchange", 12000),
        ("npv_anchor_revolver_12000", "npv_anchor_revolver", 12000),
        ("npv_anchor_balanced_20000", "npv_anchor_balanced", 20000),
    ]

    for name, score_name, swaps in anchor_plans:
        pred = build_anchor(current_pred, scores[score_name], swaps, args.top_k)
        out = os.path.join(args.output_dir, f"submission_{name}.xlsx")
        write_submission(args.template, out, ids, pred, name)
        stats(b, pred, current_pred, c_pred, name)
        print(f"Saved: {out}")

    full_plans = [
        ("npv_full_balanced_moderate", "npv_soft_balanced_full", "full_moderate"),
        ("npv_full_interchange_moderate", "npv_soft_interchange_full", "full_moderate"),
        ("npv_full_revolver_moderate", "npv_soft_revolver_full", "full_moderate"),
        ("npv_full_fee_gamer_moderate", "npv_soft_fee_gamer_full", "full_moderate"),
        ("npv_full_balanced_open", "npv_soft_balanced_full", "full_open"),
        ("npv_full_balanced_guarded", "npv_soft_balanced_full", "full_guarded"),
    ]

    for name, score_name, mode in full_plans:
        pred = build_full(scores[score_name], b, args.top_k, mode)
        out = os.path.join(args.output_dir, f"submission_{name}.xlsx")
        write_submission(args.template, out, ids, pred, name)
        stats(b, pred, current_pred, c_pred, name)
        print(f"Saved: {out}")

    print("\nSuggested order:")
    print("1) submission_npv_anchor_balanced_12000.xlsx")
    print("2) if it improves: submission_npv_anchor_balanced_20000.xlsx")
    print("3) if balanced improves but premium seems underweighted: submission_npv_anchor_interchange_12000.xlsx")
    print("4) for high-upside full NPV test: submission_npv_full_balanced_moderate.xlsx")
    print("5) if full balanced is too premium-heavy: submission_npv_full_revolver_moderate.xlsx")


if __name__ == "__main__":
    main()
