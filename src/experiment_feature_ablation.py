"""
LeadSight feature ablation experiment.

Compares:
1. District only
2. Geographic features
3. Non-geographic parent features
4. All parent features

Uses identical PSU-grouped CV folds and survey weights.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/LeadSight_Modeling_Dataset.csv"
SCHEMA_PATH = ROOT / "docs/feature_schema.json"

OUT_DIR = ROOT / "docs/experiments"

RANDOM_STATE = 42
N_SPLITS = 5
C_VALUE = 0.25
THRESHOLD = 0.40


def make_preprocessor(num_cols, cat_cols):

    transformers = []

    if num_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ))

    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first",
                    sparse_output=False,
                )),
            ]),
            cat_cols,
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def weighted_ece(y, probabilities, weights, n_bins=10):

    bins = np.linspace(0, 1, n_bins + 1)

    bin_ids = np.clip(
        np.digitize(probabilities, bins) - 1,
        0,
        n_bins - 1,
    )

    total_weight = weights.sum()
    ece = 0.0

    for b in range(n_bins):

        mask = bin_ids == b

        if not mask.any():
            continue

        wb = weights[mask]

        if wb.sum() == 0:
            continue

        observed = np.sum(wb * y[mask]) / wb.sum()
        predicted = np.sum(wb * probabilities[mask]) / wb.sum()

        ece += (wb.sum() / total_weight) * abs(
            observed - predicted
        )

    return ece


def threshold_metrics(y, probabilities, weights):

    predicted = probabilities >= THRESHOLD

    tp = weights[(y == 1) & predicted].sum()
    fp = weights[(y == 0) & predicted].sum()
    fn = weights[(y == 1) & ~predicted].sum()
    tn = weights[(y == 0) & ~predicted].sum()

    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan

    flagged = weights[predicted].sum() / weights.sum()

    return {
        "Sensitivity_040": sensitivity,
        "Precision_040": precision,
        "Specificity_040": specificity,
        "Population_Flagged_040": flagged,
    }


def within_district_metrics(df, y, probabilities, weights):

    results = []

    districts = df["district_code"].astype(str).values

    for district in np.unique(districts):

        mask = districts == district

        if mask.sum() < 50:
            continue

        if len(np.unique(y[mask])) < 2:
            continue

        auc_unweighted = roc_auc_score(
            y[mask],
            probabilities[mask],
        )

        auc_weighted = roc_auc_score(
            y[mask],
            probabilities[mask],
            sample_weight=weights[mask],
        )

        results.append({
            "district": district,
            "n": int(mask.sum()),
            "weight": float(weights[mask].sum()),
            "auc_unweighted": auc_unweighted,
            "auc_weighted": auc_weighted,
        })

    if not results:
        return np.nan, np.nan, 0

    result_df = pd.DataFrame(results)

    unweighted_mean = np.average(
        result_df["auc_unweighted"],
        weights=result_df["n"],
    )

    weighted_mean = np.average(
        result_df["auc_weighted"],
        weights=result_df["weight"],
    )

    return unweighted_mean, weighted_mean, len(result_df)


def evaluate_model(
    label,
    num_cols,
    cat_cols,
    df,
    y,
    weights,
    splits,
):

    features = num_cols + cat_cols

    X = df[features].copy()

    oof = np.zeros(len(df))
    fold_ids = np.full(len(df), -1)

    fold_aucs = []

    print(f"\nRunning {label} ({len(features)} features)...")

    for fold, (train_idx, valid_idx) in enumerate(splits, 1):

        preprocessor = make_preprocessor(
            num_cols,
            cat_cols,
        )

        model = Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(
                C=C_VALUE,
                max_iter=2000,
                random_state=RANDOM_STATE,
            )),
        ])

        train_weights = (
            weights[train_idx] / weights[train_idx].mean()
        )

        model.fit(
            X.iloc[train_idx],
            y[train_idx],
            clf__sample_weight=train_weights,
        )

        probabilities = model.predict_proba(
            X.iloc[valid_idx]
        )[:, 1]

        oof[valid_idx] = probabilities
        fold_ids[valid_idx] = fold

        fold_auc = roc_auc_score(
            y[valid_idx],
            probabilities,
            sample_weight=weights[valid_idx],
        )

        fold_aucs.append(fold_auc)

        print(f"  Fold {fold}: weighted AUC = {fold_auc:.4f}")

    if (fold_ids < 0).any():
        raise RuntimeError("Some rows did not receive OOF predictions.")

    weighted_auc = roc_auc_score(
        y, oof, sample_weight=weights
    )

    weighted_pr = average_precision_score(
        y, oof, sample_weight=weights
    )

    weighted_brier = brier_score_loss(
        y, oof, sample_weight=weights
    )

    ece = weighted_ece(y, oof, weights)

    mean_prediction = np.average(
        oof, weights=weights
    )

    within_unweighted, within_weighted, district_count = (
        within_district_metrics(
            df, y, oof, weights
        )
    )

    threshold_result = threshold_metrics(
        y, oof, weights
    )

    result = {
        "Model": label,
        "N_Features": len(features),
        "Weighted_ROC_AUC": weighted_auc,
        "ROC_AUC_Fold_Mean": np.mean(fold_aucs),
        "ROC_AUC_Fold_SD": np.std(fold_aucs),
        "Weighted_PR_AUC": weighted_pr,
        "Weighted_Brier": weighted_brier,
        "Weighted_ECE": ece,
        "Weighted_Mean_Prediction": mean_prediction,
        "Within_District_AUC_Unweighted": within_unweighted,
        "Within_District_AUC_Weighted": within_weighted,
        "Districts_Evaluated": district_count,
    }

    result.update(threshold_result)

    return result, oof, fold_ids


def main():

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    schema = json.loads(
        SCHEMA_PATH.read_text(encoding="utf-8")
    )

    df = pd.read_csv(
        DATA_PATH,
        dtype={
            "division_code": str,
            "district_code": str,
        },
        low_memory=False,
    )

    num_cols = schema["parent_features"]["numeric"]
    cat_cols = schema["parent_features"]["categorical"]

    geo_cols = [
        "area_type",
        "division_code",
        "district_code",
    ]

    required = (
        num_cols
        + cat_cols
        + ["Elevated_Lead", "PSU", "chblweight"]
    )

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    y = df["Elevated_Lead"].astype(int).values

    weights = pd.to_numeric(
        df["chblweight"],
        errors="coerce",
    ).values

    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Survey weights contain invalid values.")

    groups = df["PSU"].values

    district_only = ["district_code"]

    geographic = [
        "area_type",
        "division_code",
        "district_code",
    ]

    non_geographic_num = num_cols.copy()

    non_geographic_cat = [
        c for c in cat_cols
        if c not in geo_cols
    ]

    full_num = num_cols.copy()
    full_cat = cat_cols.copy()

    configurations = [
        (
            "A_District_Only",
            [],
            district_only,
        ),
        (
            "B_Geographic_All",
            [],
            geographic,
        ),
        (
            "C_Non_Geographic",
            non_geographic_num,
            non_geographic_cat,
        ),
        (
            "D_Combined_All",
            full_num,
            full_cat,
        ),
    ]

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Generate folds once so every model uses identical splits.
    base_X = df[num_cols + cat_cols]

    splits = list(
        splitter.split(base_X, y, groups)
    )

    print("=" * 75)
    print("LEADSIGHT FEATURE ABLATION EXPERIMENT")
    print("=" * 75)

    print("Dataset:", df.shape)
    print("Children:", len(df))
    print("Unique PSUs:", df["PSU"].nunique())
    print("Districts:", df["district_code"].nunique())
    print("Weighted prevalence:", f"{np.average(y, weights=weights):.4%}")
    print("CV:", N_SPLITS, "PSU-grouped folds")
    print("Logistic Regression C:", C_VALUE)

    rows = []

    predictions = pd.DataFrame({
        "row_id": np.arange(len(df)),
        "PSU": groups,
        "district_code": df["district_code"],
        "Elevated_Lead": y,
        "chblweight": weights,
    })

    for label, nums, cats in configurations:

        result, oof, fold_ids = evaluate_model(
            label,
            nums,
            cats,
            df,
            y,
            weights,
            splits,
        )

        rows.append(result)

        predictions[f"prob_{label}"] = oof

        if "fold_id" not in predictions:
            predictions["fold_id"] = fold_ids

    results = pd.DataFrame(rows)

    results.to_csv(
        OUT_DIR / "feature_ablation_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "feature_ablation_oof_predictions.csv",
        index=False,
    )

    display_cols = [
        "Model",
        "N_Features",
        "Weighted_ROC_AUC",
        "Weighted_PR_AUC",
        "Weighted_Brier",
        "Weighted_ECE",
        "Within_District_AUC_Unweighted",
        "Within_District_AUC_Weighted",
        "Sensitivity_040",
        "Precision_040",
    ]

    print("\n" + "=" * 100)
    print("FINAL FEATURE ABLATION RESULTS")
    print("=" * 100)

    print(
        results[display_cols].round(4).to_string(index=False)
    )

    print("\nSaved:")
    print(OUT_DIR / "feature_ablation_metrics.csv")
    print(OUT_DIR / "feature_ablation_oof_predictions.csv")


if __name__ == "__main__":
    main()
