"""Export out-of-fold ROC, PR, Calibration curves and threshold confusion matrices for the Streamlit dashboard."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

REPO_DIR = Path(r"C:\Users\shopu\LeadSight")
DATA_PATH = REPO_DIR / "data" / "processed" / "LeadSight_Modeling_Dataset.csv"
SCHEMA_PATH = REPO_DIR / "docs" / "feature_schema.json"
OUT_JSON = REPO_DIR / "docs" / "model_curves.json"


def build_preprocessor(num_cols, cat_cols, scale_num=False):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_models():
    return [
        ("LogisticRegression", LogisticRegression(C=0.5, max_iter=1000, random_state=42), True),
        ("RandomForest", RandomForestClassifier(
            n_estimators=250, min_samples_leaf=10, max_features="sqrt", n_jobs=-1, random_state=42
        ), False),
        ("HistGradientBoosting", HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=30, l2_regularization=1.0, random_state=42
        ), False),
        ("MLP_NeuralNet", MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=0.05, early_stopping=True,
            max_iter=100, random_state=42
        ), True),
    ]


def downsample_xy(x, y, max_pts=75):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) > max_pts:
        idx = np.unique(np.linspace(0, len(x) - 1, max_pts, dtype=int))
        x, y = x[idx], y[idx]
    return np.round(x, 4).tolist(), np.round(y, 4).tolist()


def compute_calibration_bins(y, p, w=None, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    mean_pred, frac_pos, counts = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() < 15:
            continue
        if w is None:
            mp = float(np.mean(p[m]))
            fp = float(np.mean(y[m]))
        else:
            wb = w[m]
            if wb.sum() <= 0:
                continue
            mp = float(np.sum(wb * p[m]) / wb.sum())
            fp = float(np.sum(wb * y[m]) / wb.sum())
        mean_pred.append(round(mp, 4))
        frac_pos.append(round(fp, 4))
        counts.append(int(m.sum()))
    return {"mean_pred": mean_pred, "frac_pos": frac_pos, "counts": counts}


def compute_threshold_sweep(y, p, w=None):
    rows = []
    for thr in np.round(np.arange(0.10, 0.91, 0.05), 2):
        pred = (p >= thr).astype(int)
        if w is None:
            tp = float(np.sum((pred == 1) & (y == 1)))
            fp = float(np.sum((pred == 1) & (y == 0)))
            tn = float(np.sum((pred == 0) & (y == 0)))
            fn = float(np.sum((pred == 0) & (y == 1)))
            total = tp + fp + tn + fn
        else:
            tp = float(np.sum(w[(pred == 1) & (y == 1)]))
            fp = float(np.sum(w[(pred == 1) & (y == 0)]))
            tn = float(np.sum(w[(pred == 0) & (y == 0)]))
            fn = float(np.sum(w[(pred == 0) & (y == 1)]))
            total = tp + fp + tn + fn

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        flagged = (tp + fp) / total if total > 0 else 0.0

        rows.append({
            "threshold": float(thr),
            "tp": round(tp, 1),
            "fp": round(fp, 1),
            "tn": round(tn, 1),
            "fn": round(fn, 1),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1, 4),
            "flagged_pct": round(flagged * 100.0, 2),
        })
    return rows


def summarize_mode(y, p, w=None):
    fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
    prec, rec, _ = precision_recall_curve(y, p, sample_weight=w)
    fpr_s, tpr_s = downsample_xy(fpr, tpr, max_pts=70)
    # Sort PR by ascending recall for clean plotting
    order = np.argsort(rec)
    rec_s, prec_s = downsample_xy(rec[order], prec[order], max_pts=70)

    return {
        "roc_auc": round(float(roc_auc_score(y, p, sample_weight=w)), 4),
        "pr_auc": round(float(average_precision_score(y, p, sample_weight=w)), 4),
        "brier": round(float(brier_score_loss(y, p, sample_weight=w)), 4),
        "roc": {"fpr": fpr_s, "tpr": tpr_s},
        "pr": {"recall": rec_s, "precision": prec_s},
        "calibration": compute_calibration_bins(y, p, w=w, n_bins=10),
        "thresholds": compute_threshold_sweep(y, p, w=w),
    }


def evaluate_tier(df_sub, num_cols, cat_cols, target_col):
    df_sub = df_sub.reset_index(drop=True)
    X = df_sub[num_cols + cat_cols].copy()
    y = df_sub[target_col].astype(int).values
    groups = df_sub["PSU"].values
    w = pd.to_numeric(df_sub["chblweight"], errors="coerce").fillna(0.0).clip(lower=0.0).values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(X, y, groups))

    models_out = {}
    for model_name, estimator, scale_num in get_models():
        oof_prob = np.zeros(len(df_sub), dtype=float)
        for tr_idx, va_idx in splits:
            pipe = Pipeline([
                ("prep", build_preprocessor(num_cols, cat_cols, scale_num=scale_num)),
                ("clf", estimator),
            ])
            pipe.fit(X.iloc[tr_idx], y[tr_idx])
            oof_prob[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]

        models_out[model_name] = {
            "unweighted": summarize_mode(y, oof_prob, w=None),
            "weighted": summarize_mode(y, oof_prob, w=w),
        }

    return {
        "n": int(len(df_sub)),
        "target": target_col,
        "prevalence_unweighted": round(float(y.mean()), 4),
        "prevalence_weighted": round(float(np.sum(w * y) / w.sum()), 4),
        "models": models_out,
    }


def main():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(
        DATA_PATH,
        dtype={"division_code": str, "district_code": str},
        low_memory=False,
    )

    p_num = schema["parent_features"]["numeric"]
    p_cat = schema["parent_features"]["categorical"]
    soil_num = schema["soil_env_features"]
    geo_cat = ["area_type", "division_code", "district_code"]

    df_soil = df.loc[df[soil_num].notna().all(axis=1)].copy()

    tiers = [
        ("T1_Geo_Only", "Geo-Only Baseline (3 features)", df, [], geo_cat, "Elevated_Lead"),
        ("T3_Parent_Full", "Parent Model (Full, >= 5 ug/dL)", df, p_num, p_cat, "Elevated_Lead"),
        ("T3b_Parent_SoilCohort", "Parent Model (Soil Cohort, n=10,535)", df_soil, p_num, p_cat, "Elevated_Lead"),
        ("T4_Parent_Plus_Soil", "Parent + Lab Soil Metals (n=10,535)", df_soil, p_num + soil_num, p_cat, "Elevated_Lead"),
        ("T5_Parent_Sens_3_5", "Sensitivity Check (>= 3.5 ug/dL)", df, p_num, p_cat, "Elevated_Lead_3_5"),
    ]

    payload = {"tier_labels": {}, "tiers": {}}
    for key, label, dsub, n_cols, c_cols, tgt in tiers:
        print(f"Exporting curves for {key} (n={len(dsub)})...")
        payload["tier_labels"][key] = label
        payload["tiers"][key] = evaluate_tier(dsub, n_cols, c_cols, tgt)

    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"\nSaved dashboard curve bundle: {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")
    for k, v in payload["tiers"].items():
        lr = v["models"]["LogisticRegression"]["weighted"]["roc_auc"]
        hgb = v["models"]["HistGradientBoosting"]["weighted"]["roc_auc"]
        print(f"  {k:22s} | LogReg Wtd AUC={lr:.4f} | HGB Wtd AUC={hgb:.4f}")


if __name__ == "__main__":
    main()
