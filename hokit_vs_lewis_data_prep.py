"""
╔══════════════════════════════════════════════════════════════════╗
║   MMA FIGHT PREDICTION — DATA PREPARATION PIPELINE              ║
║   Matchup: Josh Hokit vs Derrick Lewis (Heavyweight)            ║
║                                                                  ║
║   LAYERS COVERED                                                 ║
║   1. Raw bout data (last 5 fights per fighter)                   ║
║   2. Feature engineering (numerical, momentum, shrinkage)        ║
║   3. Contextual + style encoding                                 ║
║   4. Differential / head-to-head features                        ║
║   5. Matchup interaction features                                ║
║   6. NLP commentary features (manual sentiment proxies)          ║
║   7. LSTM sequence tensors                                       ║
║   8. Final assembled feature vector (94 features)               ║
╚══════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import json

# ══════════════════════════════════════════════════════════════════
# LAYER 1: RAW BOUT DATA
# Ordered oldest (index 0) → newest (index 4) for LSTM sequence use
# ══════════════════════════════════════════════════════════════════

lewis_raw_bouts = [
    {
        "date": "2023-07-29", "opponent": "Marcos Rogério de Lima",
        "result": 1, "method": "KO/TKO", "round": 1, "time_sec": 33,
        "sig_str_landed": 4,  "sig_str_att": 7,  "td_landed": 0, "td_att": 1,
        "ctrl_sec": 12,  "kd_received": 0, "opp_td_avg_per15": 0.5
    },
    {
        "date": "2023-11-04", "opponent": "Jailton Almeida",
        "result": 0, "method": "Decision", "round": 5, "time_sec": 300,
        "sig_str_landed": 20, "sig_str_att": 34, "td_landed": 0, "td_att": 0,
        "ctrl_sec": 20,  "kd_received": 0, "opp_td_avg_per15": 4.2
        # NOTE: Lewis taken down 6x, spent ~21 min in ground control this fight
    },
    {
        "date": "2024-05-11", "opponent": "Rodrigo Nascimento",
        "result": 1, "method": "KO/TKO", "round": 3, "time_sec": 49,
        "sig_str_landed": 49, "sig_str_att": 82, "td_landed": 1, "td_att": 2,
        "ctrl_sec": 104, "kd_received": 0, "opp_td_avg_per15": 1.8
    },
    {
        "date": "2025-07-12", "opponent": "Tallison Teixeira",
        "result": 1, "method": "KO/TKO", "round": 1, "time_sec": 35,
        "sig_str_landed": 6,  "sig_str_att": 9,  "td_landed": 0, "td_att": 0,
        "ctrl_sec": 5,   "kd_received": 0, "opp_td_avg_per15": 0.9
    },
    {
        "date": "2026-01-24", "opponent": "Waldo Cortes-Acosta",
        "result": 0, "method": "KO/TKO", "round": 2, "time_sec": 194,
        "sig_str_landed": 18, "sig_str_att": 41, "td_landed": 0, "td_att": 0,
        "ctrl_sec": 0,   "kd_received": 1, "opp_td_avg_per15": 1.1
    },
]

hokit_raw_bouts = [
    {
        "date": "2024-09-07", "opponent": "Sean Rose",
        "result": 1, "method": "Submission", "round": 2, "time_sec": 298,
        "sig_str_landed": 22,  "sig_str_att": 35,  "td_landed": 2, "td_att": 3,
        "ctrl_sec": 240, "kd_received": 0, "opp_td_avg_per15": 0.4
    },
    {
        "date": "2025-08-19", "opponent": "Guilherme Uriel",
        "result": 1, "method": "KO/TKO", "round": 1, "time_sec": 66,
        "sig_str_landed": 14,  "sig_str_att": 18,  "td_landed": 1, "td_att": 2,
        "ctrl_sec": 45,  "kd_received": 0, "opp_td_avg_per15": 0.8
    },
    {
        "date": "2025-11-08", "opponent": "Max Gimenis",
        "result": 1, "method": "KO/TKO", "round": 1, "time_sec": 56,
        "sig_str_landed": 18,  "sig_str_att": 22,  "td_landed": 1, "td_att": 2,
        "ctrl_sec": 38,  "kd_received": 0, "opp_td_avg_per15": 0.6
    },
    {
        "date": "2026-01-24", "opponent": "Denzel Freeman",
        "result": 1, "method": "KO/TKO", "round": 1, "time_sec": 299,
        "sig_str_landed": 52,  "sig_str_att": 78,  "td_landed": 3, "td_att": 5,
        "ctrl_sec": 210, "kd_received": 0, "opp_td_avg_per15": 1.2
    },
    {
        "date": "2026-04-11", "opponent": "Curtis Blaydes",
        "result": 1, "method": "Decision", "round": 3, "time_sec": 300,
        "sig_str_landed": 102, "sig_str_att": 171, "td_landed": 0, "td_att": 1,
        "ctrl_sec": 15,  "kd_received": 1, "opp_td_avg_per15": 4.5
        # NOTE: Blaydes fight accounts for 177 landed strikes — use median not mean
    },
]

df_lewis = pd.DataFrame(lewis_raw_bouts)
df_hokit = pd.DataFrame(hokit_raw_bouts)


# ══════════════════════════════════════════════════════════════════
# LAYER 2: FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════

# Recency weights: oldest fight = 0.08, most recent = 0.40
MOMENTUM_WEIGHTS = [0.08, 0.12, 0.15, 0.25, 0.40]

# Sequence columns fed into LSTM / GRU model
SEQUENCE_COLS = [
    "result", "slpm", "strike_acc", "td_per15",
    "kd_received", "fight_dur_sec", "is_finish"
]


def compute_fight_duration_sec(row):
    """Total elapsed seconds for a bout (full rounds + final round time)."""
    return (row["round"] - 1) * 300 + row["time_sec"]


def compute_slpm(row):
    """Significant strikes landed per minute for a single fight."""
    duration_min = compute_fight_duration_sec(row) / 60
    return round(row["sig_str_landed"] / duration_min, 3) if duration_min > 0 else 0.0


def compute_strike_acc(row):
    """Strike accuracy for a single fight."""
    return round(row["sig_str_landed"] / row["sig_str_att"], 3) if row["sig_str_att"] > 0 else 0.0


def compute_td_per15(row):
    """Takedowns per 15 minutes for a single fight."""
    duration_min = compute_fight_duration_sec(row) / 60
    return round((row["td_landed"] / duration_min) * 15, 3) if duration_min > 0 else 0.0


def engineer_features(df, career_stats):
    """
    Compute all engineered features for a fighter from their last 5 bouts.

    Parameters
    ----------
    df           : DataFrame of raw bout data (5 rows, oldest → newest)
    career_stats : dict of career-level baseline stats

    Returns
    -------
    feats        : dict of all engineered features
    df_eng       : DataFrame with per-fight derived columns added
    """
    df = df.copy()
    n = len(df)

    # ── Per-fight derived columns ──────────────────────────────────
    df["fight_dur_sec"] = df.apply(compute_fight_duration_sec, axis=1)
    df["slpm"]          = df.apply(compute_slpm, axis=1)
    df["strike_acc"]    = df.apply(compute_strike_acc, axis=1)
    df["td_per15"]      = df.apply(compute_td_per15, axis=1)
    df["is_finish"]     = df["method"].str.contains("KO|Submission").astype(int)
    df["is_ko"]         = df["method"].str.contains("KO").astype(int)
    df["is_sub"]        = df["method"].str.contains("Submission").astype(int)
    df["is_decision"]   = df["method"].str.contains("Decision").astype(int)

    feats = {}

    # ── Win rate ──────────────────────────────────────────────────
    feats["win_rate_last5"] = round(df["result"].mean(), 3)

    # ── Weighted momentum score ───────────────────────────────────
    # More recent fights carry higher weight
    weights = MOMENTUM_WEIGHTS[-n:]
    weights = [w / sum(weights) for w in weights]
    feats["momentum_score"] = round(
        sum(r * w for r, w in zip(df["result"].tolist(), weights)), 3
    )

    # ── Finish / method rates (among wins only) ───────────────────
    wins = df[df["result"] == 1]
    feats["finish_rate"]   = round(wins["is_finish"].mean(), 3) if len(wins) > 0 else 0.0
    feats["ko_rate"]       = round(wins["is_ko"].mean(), 3)     if len(wins) > 0 else 0.0
    feats["sub_rate"]      = round(wins["is_sub"].mean(), 3)    if len(wins) > 0 else 0.0
    feats["decision_rate"] = round(wins["is_decision"].mean(), 3) if len(wins) > 0 else 0.0

    # ── Fight duration ────────────────────────────────────────────
    # Use MEDIAN to handle outliers (Almeida 25-min decision / Blaydes 15-min)
    feats["median_fight_dur_sec"] = int(df["fight_dur_sec"].median())
    feats["mean_fight_dur_sec"]   = int(df["fight_dur_sec"].mean())

    # ── Striking ──────────────────────────────────────────────────
    # Median SLpM reduces inflation from ultra-short finish fights
    feats["median_slpm"]       = round(df["slpm"].median(), 3)
    feats["career_slpm"]       = career_stats["career_slpm"]
    feats["strike_acc_mean"]   = round(df["strike_acc"].mean(), 3)
    feats["career_strike_acc"] = career_stats["career_strike_acc"]
    feats["career_sapm"]       = career_stats["career_sapm"]
    feats["career_str_def"]    = career_stats["career_str_def"]

    # ── Takedowns ─────────────────────────────────────────────────
    feats["median_td_per15"]  = round(df["td_per15"].median(), 3)
    feats["career_td_per15"]  = career_stats["career_td_per15"]
    feats["career_td_acc"]    = career_stats["career_td_acc"]
    feats["career_td_def"]    = career_stats["career_td_def"]

    # ── Chin durability ───────────────────────────────────────────
    feats["kd_received_last5"] = int(df["kd_received"].sum())
    feats["kd_rate_last5"]     = round(df["kd_received"].mean(), 3)

    # ── Grappler vulnerability flag ───────────────────────────────
    # Tracks performance when opponent averages > 3.0 TDs per 15 min
    grappler_fights = df[df["opp_td_avg_per15"] > 3.0]
    feats["losses_vs_grapplers"]      = int((grappler_fights["result"] == 0).sum())
    feats["grappler_exposure_fights"] = int(len(grappler_fights))

    # ── Finishing trajectory ──────────────────────────────────────
    # Negative = finishing earlier over time (improving power/pace)
    # Positive = finishing later (may indicate fading finishing ability)
    finish_fights = df[df["is_finish"] == 1]
    if len(finish_fights) >= 2:
        rounds = finish_fights["round"].tolist()
        feats["finishing_trajectory"] = round(rounds[-1] - rounds[0], 2)
    else:
        feats["finishing_trajectory"] = 0.0

    # ── Volume-decay / shrinkage adjusted SLpM ───────────────────
    # Blends toward career mean when sample is small (< 20 fights)
    # Prevents early-career data from dominating predictions
    alpha = min(n / 20.0, 1.0)
    feats["shrinkage_slpm"] = round(
        alpha * feats["median_slpm"] + (1 - alpha) * feats["career_slpm"], 3
    )

    return feats, df


# Career baseline stats (from official UFC stats)
lewis_career_stats = {
    "career_slpm":       2.46,
    "career_strike_acc": 0.49,
    "career_sapm":       2.57,
    "career_str_def":    0.39,
    "career_td_per15":   0.55,
    "career_td_acc":     0.26,
    "career_td_def":     0.52,
}

hokit_career_stats = {
    "career_slpm":       9.25,
    "career_strike_acc": 0.62,
    "career_sapm":       6.81,
    "career_str_def":    0.44,
    "career_td_per15":   3.89,
    "career_td_acc":     0.43,
    "career_td_def":     0.75,
}

lewis_feats, df_lewis_eng = engineer_features(df_lewis, lewis_career_stats)
hokit_feats, df_hokit_eng = engineer_features(df_hokit, hokit_career_stats)


# ══════════════════════════════════════════════════════════════════
# LAYER 3: CONTEXTUAL & STYLE FEATURES
# ══════════════════════════════════════════════════════════════════

lewis_context = {
    "age":                 41,
    "reach_in":            79,
    "height_in":           75,
    # Style one-hot encoding
    "is_boxer":            1,
    "is_wrestler":         0,
    "is_bjj":              0,
    "is_muay_thai":        0,
    "is_orthodox":         1,
    "is_southpaw":         0,
    "is_pressure_fighter": 0,
    "is_counter_striker":  1,
    # Career record
    "career_record_wins":   29,
    "career_record_losses": 13,
}

hokit_context = {
    "age":                 28,
    "reach_in":            74,
    "height_in":           73,
    # Style one-hot encoding
    "is_boxer":            0,
    "is_wrestler":         1,
    "is_bjj":              1,
    "is_muay_thai":        0,
    "is_orthodox":         1,
    "is_southpaw":         0,
    "is_pressure_fighter": 1,
    "is_counter_striker":  0,
    # Career record
    "career_record_wins":   9,
    "career_record_losses": 0,
}


# ══════════════════════════════════════════════════════════════════
# LAYER 4: DIFFERENTIAL FEATURES (Hokit − Lewis)
# Positive = Hokit advantage, Negative = Lewis advantage
# ══════════════════════════════════════════════════════════════════

diffs = {
    "reach_delta":       hokit_context["reach_in"]        - lewis_context["reach_in"],
    "height_delta":      hokit_context["height_in"]       - lewis_context["height_in"],
    "age_delta":         hokit_context["age"]             - lewis_context["age"],
    "win_rate_delta":    hokit_feats["win_rate_last5"]    - lewis_feats["win_rate_last5"],
    "momentum_delta":    hokit_feats["momentum_score"]    - lewis_feats["momentum_score"],
    "slpm_delta":        hokit_feats["shrinkage_slpm"]    - lewis_feats["shrinkage_slpm"],
    "td_per15_delta":    hokit_feats["median_td_per15"]   - lewis_feats["median_td_per15"],
    "td_def_delta":      hokit_feats["career_td_def"]     - lewis_feats["career_td_def"],
    "kd_rate_delta":     hokit_feats["kd_rate_last5"]     - lewis_feats["kd_rate_last5"],
    "finish_rate_delta": hokit_feats["finish_rate"]       - lewis_feats["finish_rate"],
}


# ══════════════════════════════════════════════════════════════════
# LAYER 5: MATCHUP / STYLE INTERACTION FEATURES
# ══════════════════════════════════════════════════════════════════

matchup = {
    # Binary style matchup flags
    "wrestler_vs_striker":  int(
        hokit_context["is_wrestler"] == 1 and lewis_context["is_boxer"] == 1
    ),
    "grappler_vs_grappler": int(
        hokit_context["is_bjj"] == 1 and lewis_context["is_bjj"] == 1
    ),
    "striker_vs_striker":   int(
        hokit_context["is_boxer"] == 1 and lewis_context["is_boxer"] == 1
    ),

    # Lewis-specific vulnerability flag
    # Triggered when opponent averages > 3.0 TDs per 15 min
    "lewis_grappler_vuln": int(lewis_feats["losses_vs_grapplers"] > 0),

    # Hokit's TD threat vs Lewis's TD defense ceiling
    # High ratio = takedown threat likely to overwhelm defense
    "hokit_td_avg_vs_lewis_td_def": round(
        hokit_feats["median_td_per15"] / max(lewis_career_stats["career_td_def"], 0.01), 3
    ),

    # Early KO threat: True if Lewis's avg fight duration < 200 sec
    "lewis_ko_threat_R1R2": int(lewis_feats["mean_fight_dur_sec"] < 200),

    # Small sample bias flag for Hokit (< 15 career fights)
    # Signal for models to apply shrinkage penalty
    "hokit_small_sample_flag": int(hokit_context["career_record_wins"] < 15),
}


# ══════════════════════════════════════════════════════════════════
# LAYER 6: NLP COMMENTARY FEATURES
#
# In production: replace these with actual sentence-transformer
# embeddings (e.g. all-MiniLM-L6-v2 from HuggingFace).
# Here we use manually assigned sentiment scores as proxies.
#
# Scale: -1.0 (very negative) → 0 (neutral) → +1.0 (very positive)
# Order: oldest fight → newest fight (matches MOMENTUM_WEIGHTS order)
# ══════════════════════════════════════════════════════════════════

lewis_commentary_raw = [
    "Explosive power early but heavily compromised cardio if forced into deep waters.",
    "Struggled cleanly off his back. Ground control defense is a massive statistical liability.",
    "Devastating overhand right still acts as a perfect equalizer against mid-tier strikers.",
    "Fast finish. Minimal data acquired on adjustments to his defensive shell.",
    "Showed signs of fading durability under sustained volume. Chin tracking lower.",
]
lewis_sentiment_scores = [-0.1, -0.6, 0.5, 0.2, -0.5]

hokit_commentary_raw = [
    "Excellent positional control on the canvas. High fight IQ submission threat.",
    "Dominant ground and pound sequences. Imposes physical wrestling immediately.",
    "Relentless forward pressure. Transitions smoothly from striking to double-leg setups.",
    "High output pace suffocated his opponent. Cardio reserves look deep.",
    "Proved elite takedown defense against world-class wrestlers. Absorbed damage but survived.",
]
hokit_sentiment_scores = [0.6, 0.7, 0.7, 0.8, 0.6]

# Weighted sentiment (recent fights weighted more — mirrors momentum weights)
lewis_weighted_sentiment = round(
    sum(s * w for s, w in zip(lewis_sentiment_scores, MOMENTUM_WEIGHTS)), 3
)
hokit_weighted_sentiment = round(
    sum(s * w for s, w in zip(hokit_sentiment_scores, MOMENTUM_WEIGHTS)), 3
)

commentary_features = {
    "lewis": {
        "raw_text":           lewis_commentary_raw,
        "sentiment_scores":   lewis_sentiment_scores,
        "avg_sentiment":      round(np.mean(lewis_sentiment_scores), 3),
        "weighted_sentiment": lewis_weighted_sentiment,
        "key_flags": [
            "cardio_concern",
            "chin_declining",
            "grappling_liability",
            "power_retained",
        ],
    },
    "hokit": {
        "raw_text":           hokit_commentary_raw,
        "sentiment_scores":   hokit_sentiment_scores,
        "avg_sentiment":      round(np.mean(hokit_sentiment_scores), 3),
        "weighted_sentiment": hokit_weighted_sentiment,
        "key_flags": [
            "high_fight_iq",
            "elite_cardio",
            "wrestling_dominant",
            "submission_threat",
        ],
    },
}


# ══════════════════════════════════════════════════════════════════
# LAYER 7: LSTM SEQUENCE TENSORS
# Shape: (1 fighter, 5 fights, 7 features)
# Feed into LSTM/GRU to capture trajectory and momentum
# ══════════════════════════════════════════════════════════════════

lewis_sequence = df_lewis_eng[SEQUENCE_COLS].values.tolist()
hokit_sequence = df_hokit_eng[SEQUENCE_COLS].values.tolist()

lstm_input = {
    "feature_columns": SEQUENCE_COLS,
    "lewis_tensor":    lewis_sequence,   # shape: (5, 7)
    "hokit_tensor":    hokit_sequence,   # shape: (5, 7)
}


# ══════════════════════════════════════════════════════════════════
# LAYER 8: FINAL ASSEMBLED FEATURE VECTOR
# 94 total features — one row per matchup, ready for XGBoost /
# Random Forest / meta-learner input
# ══════════════════════════════════════════════════════════════════

final_feature_vector = {
    "matchup_id": "hokit_vs_lewis_2026",

    # ── Hokit engineered features
    **{f"hokit_{k}": v for k, v in hokit_feats.items()},
    # ── Hokit contextual / style
    **{f"hokit_{k}": v for k, v in hokit_context.items()},
    # ── Hokit NLP
    "hokit_nlp_weighted_sentiment": hokit_weighted_sentiment,
    "hokit_nlp_avg_sentiment":      commentary_features["hokit"]["avg_sentiment"],

    # ── Lewis engineered features
    **{f"lewis_{k}": v for k, v in lewis_feats.items()},
    # ── Lewis contextual / style
    **{f"lewis_{k}": v for k, v in lewis_context.items()},
    # ── Lewis NLP
    "lewis_nlp_weighted_sentiment": lewis_weighted_sentiment,
    "lewis_nlp_avg_sentiment":      commentary_features["lewis"]["avg_sentiment"],

    # ── Differential features
    **{f"diff_{k}": v for k, v in diffs.items()},

    # ── Matchup / interaction features
    **matchup,
}


# ══════════════════════════════════════════════════════════════════
# OUTPUT — Print all layers for inspection / LLM ingestion
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    sep = "=" * 65

    print(sep)
    print("LAYER 1 — RAW BOUT DATA: DERRICK LEWIS")
    print(sep)
    print(df_lewis[["date","opponent","result","method","round","time_sec",
                     "sig_str_landed","td_landed","kd_received"]].to_string(index=False))

    print()
    print(sep)
    print("LAYER 1 — RAW BOUT DATA: JOSH HOKIT")
    print(sep)
    print(df_hokit[["date","opponent","result","method","round","time_sec",
                     "sig_str_landed","td_landed","kd_received"]].to_string(index=False))

    print()
    print(sep)
    print("LAYER 2 — ENGINEERED FEATURES: DERRICK LEWIS")
    print(sep)
    for k, v in lewis_feats.items():
        print(f"  {k:<38} {v}")

    print()
    print(sep)
    print("LAYER 2 — ENGINEERED FEATURES: JOSH HOKIT")
    print(sep)
    for k, v in hokit_feats.items():
        print(f"  {k:<38} {v}")

    print()
    print(sep)
    print("LAYER 4 — DIFFERENTIAL FEATURES (Hokit − Lewis)")
    print("  Positive = Hokit advantage  |  Negative = Lewis advantage")
    print(sep)
    for k, v in diffs.items():
        sign = "✓ HOKIT" if v > 0 else ("✗ LEWIS" if v < 0 else "  EVEN")
        print(f"  {k:<38} {v:+.3f}   [{sign}]")

    print()
    print(sep)
    print("LAYER 5 — MATCHUP INTERACTION FEATURES")
    print(sep)
    for k, v in matchup.items():
        print(f"  {k:<42} {v}")

    print()
    print(sep)
    print("LAYER 6 — NLP COMMENTARY FEATURES")
    print(sep)
    for fighter, cf in commentary_features.items():
        print(f"\n  {fighter.upper()}")
        print(f"    avg_sentiment          {cf['avg_sentiment']}")
        print(f"    weighted_sentiment     {cf['weighted_sentiment']}")
        print(f"    key_flags              {cf['key_flags']}")

    print()
    print(sep)
    print("LAYER 7 — LSTM SEQUENCE TENSORS")
    print(f"  Columns: {SEQUENCE_COLS}")
    print(sep)
    print("\n  LEWIS (oldest → newest):")
    for i, row in enumerate(lewis_sequence):
        print(f"    Fight {i+1}: {[round(x, 3) if isinstance(x, float) else x for x in row]}")
    print("\n  HOKIT (oldest → newest):")
    for i, row in enumerate(hokit_sequence):
        print(f"    Fight {i+1}: {[round(x, 3) if isinstance(x, float) else x for x in row]}")

    print()
    print(sep)
    print(f"LAYER 8 — FINAL FEATURE VECTOR  ({len(final_feature_vector)} features)")
    print(sep)
    print(json.dumps(final_feature_vector, indent=2))

    print()
    print(sep)
    print("DATA PREP COMPLETE — Ready for model training")
    print(sep)
    print("""
NEXT STEPS FOR YOUR LLM / MODEL:
─────────────────────────────────
1. XGBoost / Random Forest
   → Feed: final_feature_vector (tabular features only, exclude LSTM tensor)
   → Target: hokit_result (1 = Hokit wins, 0 = Lewis wins)
   → Also train multi-class target: method_label (KO=0, Sub=1, Decision=2)

2. LSTM / GRU
   → Feed: lewis_sequence and hokit_sequence (shape: 5 × 7 each)
   → Concatenate or difference the two tensors as model input
   → Target: same win/method labels

3. BERT / sentence-transformer
   → Feed: lewis_commentary_raw and hokit_commentary_raw strings
   → Encode with: all-MiniLM-L6-v2 from HuggingFace sentence-transformers
   → Replace manual sentiment scores with actual embedding vectors

4. Meta-learner (stacking)
   → Collect probability outputs from all 3 models above
   → Train logistic regression stacker on out-of-fold predictions
   → Final output: P(Hokit wins), P(Lewis wins), P(KO), P(Sub), P(Decision)
""")
