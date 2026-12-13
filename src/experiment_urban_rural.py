"""
LeadSight Experiment 2:
Urban vs Rural Childhood Lead Risk Analysis.

Outputs:
- Subgroup model comparison
- Survey-weighted prevalence
- Household feature prevalence profiles
- Out-of-fold predictions
- Research archive updates

Does not modify the production model.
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

OUT = ROOT / "docs/experiments"

N_SPLITS = 5
RANDOM_STATE = 42
C_VALUE = 0.25
THRESHOLD = 0.40

GEO_FEATURES = ["division_code", "district_code"]


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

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


def weighted_ece(y, p, w, n_bins=10):

    bins = np.linspace(0, 1, n_bins + 1)

    bin_ids = np.clip(
        np.digitize(p, bins) - 1,
        0,
        n_bins - 1,
    )

    total_w = w.sum()
    ece = 0.0

    for b in range(n_bins):

        mask = bin_ids == b

        if not mask.any():
            continue

        wb = w[mask]

        observed = np.sum(wb * y[mask]) / wb.sum()
        predicted = np.sum(wb * p[mask]) / wb.sum()

        ece += (
            wb.sum() / total_w
        ) * abs(observed - predicted)

    return ece


def evaluate_threshold(y, p, w):

    pred = p >= THRESHOLD

    tp = w[(y == 1) & pred].sum()
    fp = w[(y == 0) & pred].sum()
    fn = w[(y == 1) & ~pred].sum()
    tn = w[(y == 0) & ~pred].sum()

    return {
        "Sensitivity_040": tp / (tp + fn) if tp + fn else np.nan,
        "Precision_040": tp / (tp + fp) if tp + fp else np.nan,
        "Specificity_040": tn / (tn + fp) if tn + fp else np.nan,
        "Population_Flagged_040": w[pred].sum() / w.sum(),
    }


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

def evaluate_model(
    label,
    area,
    sub,
    num_cols,
    cat_cols,
    y,
    weights,
    splits,
):

    X = sub[num_cols + cat_cols].copy()

    oof = np.zeros(len(sub))
    fold_aucs = []

    print(f"\n  Model: {label}")
    print(f"  Features: {len(num_cols + cat_cols)}")

    for fold, (tr, va) in enumerate(splits, 1):

        pipe = Pipeline([
            ("prep", make_preprocessor(num_cols, cat_cols)),
            ("clf", LogisticRegression(
                C=C_VALUE,
                max_iter=2000,
                random_state=RANDOM_STATE,
            )),
        ])

        train_weights = weights[tr] / weights[tr].mean()

        pipe.fit(
            X.iloc[tr],
            y[tr],
            clf__sample_weight=train_weights,
        )

        p = pipe.predict_proba(X.iloc[va])[:, 1]

        oof[va] = p

        auc = roc_auc_score(
            y[va],
            p,
            sample_weight=weights[va],
        )

        fold_aucs.append(auc)

        print(f"    Fold {fold}: weighted AUC = {auc:.4f}")

    if len(np.unique(y)) != 2:
        raise ValueError(f"{area} contains only one target class.")

    metrics = {
        "Area": area,
        "Model": label,
        "N": len(sub),
        "N_Features": len(num_cols + cat_cols),
        "Unique_PSUs": sub["PSU"].nunique(),
        "Unique_Districts": sub["district_code"].nunique(),

        "Weighted_ROC_AUC": roc_auc_score(
            y, oof, sample_weight=weights
        ),

        "ROC_AUC_Fold_Mean": np.mean(fold_aucs),
        "ROC_AUC_Fold_SD": np.std(fold_aucs),

        "Weighted_PR_AUC": average_precision_score(
            y, oof, sample_weight=weights
        ),

        "Weighted_Brier": brier_score_loss(
            y, oof, sample_weight=weights
        ),

        "Weighted_ECE": weighted_ece(y, oof, weights),

        "Weighted_Mean_Prediction": np.average(
            oof, weights=weights
        ),
    }

    metrics.update(evaluate_threshold(y, oof, weights))

    return metrics, oof


# --------------------------------------------------
# SUBGROUP PREVALENCE
# --------------------------------------------------

def calculate_area_prevalence(df):

    rows = []

    for area, g in df.groupby("area_type"):

        y = g["Elevated_Lead"].astype(int).to_numpy()
        w = g["chblweight"].to_numpy()

        rows.append({
            "Area": area,
            "Children": len(g),
            "PSUs": g["PSU"].nunique(),
            "Districts": g["district_code"].nunique(),
            "Unweighted_Prevalence_Pct": 100 * y.mean(),
            "Weighted_Prevalence_Pct": (
                100 * np.average(y, weights=w)
            ),
            "Weighted_Population_Share_Pct": (
                100 * w.sum() / df["chblweight"].sum()
            ),
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# HOUSEHOLD FEATURE PROFILES
# --------------------------------------------------

def feature_prevalence_profiles(df, num_cols, cat_cols):

    rows = []

    for area, group in df.groupby("area_type"):

        w = group["chblweight"].to_numpy()
        y = group["Elevated_Lead"].astype(int).to_numpy()

        features = num_cols + cat_cols

        for feature in features:

            series = group[feature]

            if feature in num_cols:

                numeric = pd.to_numeric(
                    series, errors="coerce"
                )

                try:
                    categories = pd.qcut(
                        numeric,
                        q=4,
                        duplicates="drop",
                    ).astype("string")

                    categories = categories.fillna("Missing")

                except ValueError:
                    categories = numeric.astype("string").fillna("Missing")

                feature_type = "Numeric_Quartile"

            else:

                categories = (
                    series.astype("string")
                    .fillna("Missing")
                )

                feature_type = "Categorical"

            temp = pd.DataFrame({
                "Category": categories,
                "Target": y,
                "Weight": w,
            })

            for category, sub in temp.groupby("Category", observed=True):

                # Suppress unstable tiny groups.
                if len(sub) < 30:
                    continue

                total_weight = sub["Weight"].sum()

                if total_weight <= 0:
                    continue

                rows.append({
                    "Area": area,
                    "Feature": feature,
                    "Feature_Type": feature_type,
                    "Category": str(category),
                    "N": len(sub),
                    "Weighted_Prevalence_Pct": (
                        100 * np.average(
                            sub["Target"],
                            weights=sub["Weight"],
                        )
                    ),
                    "Weighted_Group_Share_Pct": (
                        100 * total_weight / w.sum()
                    ),
                })

    return pd.DataFrame(rows)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUT.mkdir(parents=True, exist_ok=True)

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

    df["area_type"] = (
        df["area_type"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    num_cols = schema["parent_features"]["numeric"]
    cat_cols = schema["parent_features"]["categorical"]

    required = (
        num_cols
        + cat_cols
        + [
            "Elevated_Lead",
            "PSU",
            "chblweight",
            "area_type",
        ]
    )

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isna().all(axis=1).any():
        raise ValueError("Unexpected completely empty predictor rows.")

    if (df["chblweight"] <= 0).any():
        raise ValueError("Invalid survey weights.")

    areas = sorted(df["area_type"].unique())

    if set(areas) != {"Urban", "Rural"}:
        raise ValueError(
            f"Unexpected area categories: {areas}"
        )

    # Remove geographic and area variables from household predictors.
    household_cat = [
        c for c in cat_cols
        if c not in [
            "area_type",
            "division_code",
            "district_code",
        ]
    ]

    configurations = [
        ("Geographic_Only", [], GEO_FEATURES),
        ("Household_Only", num_cols, household_cat),
        ("Combined", num_cols, GEO_FEATURES + household_cat),
    ]

    print("=" * 75)
    print("LEADSIGHT: URBAN VS RURAL ANALYSIS")
    print("=" * 75)

    print("Dataset:", df.shape)
    print("Area distribution:")
    print(df["area_type"].value_counts().to_string())

    print("\nFeature counts:")
    print("Geographic:", len(GEO_FEATURES))
    print("Household:", len(num_cols + household_cat))
    print("Combined:", len(num_cols + GEO_FEATURES + household_cat))

    # 1. Weighted prevalence
    prevalence = calculate_area_prevalence(df)

    prevalence.to_csv(
        OUT / "urban_rural_weighted_prevalence.csv",
        index=False,
    )

    print("\nWEIGHTED PREVALENCE")
    print(prevalence.round(3).to_string(index=False))

    # 2. Household risk profiles
    print("\nCalculating household feature prevalence profiles...")

    profiles = feature_prevalence_profiles(
        df,
        num_cols,
        household_cat,
    )

    profiles.to_csv(
        OUT / "urban_rural_feature_prevalence.csv",
        index=False,
    )

    print("Feature profile rows:", len(profiles))

    # 3. Subgroup models
    metrics_rows = []

    oof_predictions = pd.DataFrame({
        "row_id": np.arange(len(df)),
        "area_type": df["area_type"],
        "PSU": df["PSU"],
        "district_code": df["district_code"],
        "Elevated_Lead": df["Elevated_Lead"].astype(int),
        "chblweight": df["chblweight"],
    })

    for label, _, _ in configurations:
        oof_predictions[f"prob_{label}"] = np.nan

    oof_predictions["fold_id"] = -1

    fold_details = []

    for area in ["Urban", "Rural"]:

        print("\n" + "=" * 75)
        print(f"ANALYSIS: {area.upper()}")
        print("=" * 75)

        mask = df["area_type"].eq(area).to_numpy()

        global_idx = np.flatnonzero(mask)

        sub = df.iloc[global_idx].reset_index(drop=True)

        y = sub["Elevated_Lead"].astype(int).to_numpy()
        w = sub["chblweight"].to_numpy()
        groups = sub["PSU"].to_numpy()

        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        splits = list(
            splitter.split(
                np.zeros(len(sub)),
                y,
                groups,
            )
        )

        for fold, (tr, va) in enumerate(splits, 1):

            fold_details.append({
                "Area": area,
                "Fold": fold,
                "Train_N": len(tr),
                "Validation_N": len(va),
                "Train_PSUs": len(np.unique(groups[tr])),
                "Validation_PSUs": len(np.unique(groups[va])),
            })

        for label, nums, cats in configurations:

            print(f"\n  Evaluating {label}...")

            metrics, oof = evaluate_model(
                label,
                area,
                sub,
                nums,
                cats,
                y,
                w,
                splits,
            )

            metrics_rows.append(metrics)

            oof_predictions.loc[
                global_idx, f"prob_{label}"
            ] = oof

        oof_predictions.loc[
            global_idx, "fold_id"
        ] = np.concatenate([
            np.full(len(va), fold)
            for fold, (_, va) in enumerate(splits, 1)
        ]) if False else -1

        # Assign fold identifiers in their original row order.
        local_fold = np.full(len(sub), -1)

        for fold, (_, va) in enumerate(splits, 1):
            local_fold[va] = fold

        oof_predictions.loc[global_idx, "fold_id"] = local_fold

    metrics_df = pd.DataFrame(metrics_rows)
    folds_df = pd.DataFrame(fold_details)

    metrics_df.to_csv(
        OUT / "urban_rural_model_metrics.csv",
        index=False,
    )

    oof_predictions.to_csv(
        OUT / "urban_rural_oof_predictions.csv",
        index=False,
    )

    folds_df.to_csv(
        OUT / "urban_rural_cv_fold_details.csv",
        index=False,
    )

    print("\n" + "=" * 105)
    print("URBAN VS RURAL MODEL RESULTS")
    print("=" * 105)

    print(
        metrics_df[[
            "Area",
            "Model",
            "N",
            "Weighted_ROC_AUC",
            "Weighted_PR_AUC",
            "Weighted_Brier",
            "Weighted_ECE",
            "Sensitivity_040",
            "Precision_040",
        ]].round(4).to_string(index=False)
    )

    # 4. Save structured summary.
    summary = {
        "experiment": "Urban vs Rural Risk Analysis",
        "version": "1.0",
        "cohort_n": len(df),
        "target": "Elevated_Lead >= 5 ug/dL",
        "validation": {
            "method": "StratifiedGroupKFold",
            "folds": N_SPLITS,
            "group": "PSU",
            "survey_weight": "chblweight",
            "model": "L2 Logistic Regression",
            "C": C_VALUE,
        },
        "area_prevalence": prevalence.to_dict(orient="records"),
        "model_metrics": metrics_df.to_dict(orient="records"),
        "feature_profile_rows": len(profiles),
        "limitations": [
            "Subgroup results are conditional on urban/rural classification.",
            "PSU-grouped validation does not establish unseen-district generalization.",
            "Feature prevalence profiles are descriptive, not causal.",
            "No design-based confidence intervals are calculated in this experiment.",
            "Threshold 0.40 is exploratory and is not clinically validated.",
            "Questionnaire screening cannot replace venous BLL testing."
        ],
        "artifacts": [
            "urban_rural_weighted_prevalence.csv",
            "urban_rural_feature_prevalence.csv",
            "urban_rural_model_metrics.csv",
            "urban_rural_oof_predictions.csv",
            "urban_rural_cv_fold_details.csv",
        ],
    }

    summary_path = OUT / "urban_rural_research_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        ),
        encoding="utf-8",
    )

    # 5. Update permanent research archive.
    archive_path = OUT / "research_findings.json"

    if archive_path.exists():
        archive = json.loads(
            archive_path.read_text(encoding="utf-8")
        )
    else:
        archive = {
            "project": "LeadSight Bangladesh",
            "findings": [],
        }

    archive.setdefault("findings", [])

    f03 = {
        "id": "F-03",
        "title": "Urban-rural differences in childhood lead risk patterns",
        "status": "exploratory",
        "experiment": "Urban vs Rural Risk Analysis",
        "summary_file": "urban_rural_research_summary.json",
        "metrics_file": "urban_rural_model_metrics.csv",
        "prevalence_file": "urban_rural_weighted_prevalence.csv",
        "feature_profile_file": "urban_rural_feature_prevalence.csv",
        "interpretation": (
            "Subgroup analysis evaluates whether geographic and "
            "household information provide different predictive "
            "performance in urban and rural children."
        ),
        "limitations": [
            "Exploratory subgroup analysis",
            "No causal interpretation",
            "No design-based confidence intervals",
            "No formal adjusted interaction tests yet"
        ],
    }

    archive["findings"] = [
        item for item in archive["findings"]
        if item.get("id") != "F-03"
    ]

    archive["findings"].append(f03)

    archive_path.write_text(
        json.dumps(archive, indent=2),
        encoding="utf-8",
    )

    # 6. Create human-readable report.
    report = [
        "# Urban vs Rural Childhood Lead Risk Analysis",
        "",
        "## Research question",
        "",
        "Do household characteristics provide different predictive "
        "information in urban and rural Bangladesh?",
        "",
        "## Weighted prevalence",
        "",
        prevalence.to_markdown(index=False),
        "",
        "## Model comparison",
        "",
        metrics_df.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "The model comparison evaluates geographic-only, household-only "
        "and combined predictors separately within urban and rural groups.",
        "Higher subgroup AUC indicates better ranking discrimination "
        "within that subgroup, not causal effects.",
        "",
        "## Limitations",
        "",
    ]

    for item in summary["limitations"]:
        report.append(f"- {item}")

    report_path = OUT / "urban_rural_research_report.md"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    # Append/update F-03 in master Markdown archive.
    master_path = OUT / "research_findings.md"

    start_marker = "<!-- BEGIN F-03 -->"
    end_marker = "<!-- END F-03 -->"

    section = [
        start_marker,
        "",
        "## F-03: Urban-rural childhood lead risk patterns",
        "",
        "Status: Exploratory; formal interaction testing remains pending.",
        "",
        "### Weighted prevalence",
        "",
        prevalence.to_markdown(index=False),
        "",
        "### Model comparison",
        "",
        metrics_df.to_markdown(index=False),
        "",
        "Interpretation: These results compare the predictive performance "
        "of geographic-only, household-only and combined models within "
        "urban and rural children.",
        "",
        "Limitations: Descriptive subgroup results are not causal. "
        "Design-based confidence intervals and formal interaction tests "
        "are still required.",
        "",
        "Source: urban_rural_research_summary.json and associated CSV files.",
        "",
        end_marker,
    ]

    section_text = "\n".join(section)

    if master_path.exists():
        master = master_path.read_text(encoding="utf-8")

        if start_marker in master and end_marker in master:
            before = master.split(start_marker)[0]
            after = master.split(end_marker, 1)[1]
            master = before + section_text + after
        else:
            master += "\n\n" + section_text
    else:
        master = section_text

    master_path.write_text(master, encoding="utf-8")

    print("\n" + "=" * 75)
    print("EXPERIMENT COMPLETE")
    print("=" * 75)

    print("Saved research archive:", archive_path)
    print("Saved research summary:", summary_path)
    print("Saved research report:", report_path)
    print("Saved model metrics and subgroup profiles in:", OUT)


if __name__ == "__main__":
    main()
