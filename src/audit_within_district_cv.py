import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "docs/experiments/feature_ablation_oof_predictions.csv"
OUTPUT = ROOT / "docs/experiments/within_district_corrected_metrics.csv"
DETAIL = ROOT / "docs/experiments/within_district_fold_details.csv"

df = pd.read_csv(INPUT, dtype={"district_code": str})

models = [
    "A_District_Only",
    "B_Geographic_All",
    "C_Non_Geographic",
    "D_Combined_All",
]

details = []
summary = []

for model in models:

    prob_col = f"prob_{model}"

    total_unweighted_numerator = 0
    total_unweighted_denominator = 0

    total_weighted_numerator = 0
    total_weighted_denominator = 0

    for (district, fold), g in df.groupby(
        ["district_code", "fold_id"]
    ):

        y = g["Elevated_Lead"].to_numpy()
        p = g[prob_col].to_numpy()
        w = g["chblweight"].to_numpy()

        positives = y == 1
        negatives = y == 0

        if not positives.any() or not negatives.any():
            continue

        auc_unweighted = roc_auc_score(y, p)

        auc_weighted = roc_auc_score(
            y, p, sample_weight=w
        )

        positive_n = positives.sum()
        negative_n = negatives.sum()

        pair_count = positive_n * negative_n

        pair_weight = (
            w[positives].sum() *
            w[negatives].sum()
        )

        total_unweighted_numerator += auc_unweighted * pair_count
        total_unweighted_denominator += pair_count

        total_weighted_numerator += auc_weighted * pair_weight
        total_weighted_denominator += pair_weight

        details.append({
            "Model": model,
            "District": district,
            "Fold": fold,
            "N": len(g),
            "Positive": positive_n,
            "Negative": negative_n,
            "AUC_Unweighted": auc_unweighted,
            "AUC_Weighted": auc_weighted,
            "Pair_Count": pair_count,
            "Weighted_Pair_Mass": pair_weight,
        })

    summary.append({
        "Model": model,
        "Within_District_AUC_Unweighted":
            total_unweighted_numerator /
            total_unweighted_denominator,
        "Within_District_AUC_Weighted":
            total_weighted_numerator /
            total_weighted_denominator,
        "District_Fold_Groups": sum(
            x["Model"] == model for x in details
        ),
        "Districts_Evaluated": len(set(
            x["District"] for x in details
            if x["Model"] == model
        )),
    })

result = pd.DataFrame(summary)

detail_df = pd.DataFrame(details)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

result.to_csv(OUTPUT, index=False)
detail_df.to_csv(DETAIL, index=False)

print("\nCORRECTED WITHIN-DISTRICT RESULTS")
print("=" * 80)

print(result.round(4).to_string(index=False))

print("\nSaved:")
print(OUTPUT)
print(DETAIL)
