# Urban vs Rural Childhood Lead Risk Analysis

## Research Question

Do household characteristics provide different predictive
information in urban and rural Bangladesh?

## Weighted Prevalence

| Area | Children | PSUs | Districts | Unweighted_Prevalence_Pct | Weighted_Prevalence_Pct | Weighted_Population_Share_Pct |
| --- | --- | --- | --- | --- | --- | --- |
| Rural | 7982 | 2199 | 64 | 28.6520 | 33.7899 | 70.7308 |
| Urban | 2640 | 786 | 67 | 40.9091 | 49.9324 | 29.2692 |

## Model Comparison

| Area | Model | N | N_Features | Unique_PSUs | Unique_Districts | Weighted_ROC_AUC | ROC_AUC_Fold_Mean | ROC_AUC_Fold_SD | Weighted_PR_AUC | Weighted_Brier | Weighted_ECE | Weighted_Mean_Prediction | Sensitivity_040 | Precision_040 | Specificity_040 | Population_Flagged_040 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Urban | Geographic_Only | 2640 | 2 | 786 | 67 | 0.7643 | 0.7659 | 0.0242 | 0.7606 | 0.1945 | 0.0477 | 0.4990 | 0.7862 | 0.6497 | 0.5773 | 0.6042 |
| Urban | Household_Only | 2640 | 29 | 786 | 67 | 0.7316 | 0.7330 | 0.0430 | 0.7256 | 0.2101 | 0.0206 | 0.4974 | 0.7927 | 0.6247 | 0.5250 | 0.6336 |
| Urban | Combined | 2640 | 31 | 786 | 67 | 0.7871 | 0.7866 | 0.0363 | 0.8029 | 0.1876 | 0.0354 | 0.4995 | 0.7803 | 0.6711 | 0.6187 | 0.5805 |
| Rural | Geographic_Only | 7982 | 2 | 2199 | 64 | 0.7134 | 0.7152 | 0.0162 | 0.5694 | 0.1920 | 0.0194 | 0.3372 | 0.5565 | 0.5308 | 0.7489 | 0.3543 |
| Rural | Household_Only | 7982 | 29 | 2199 | 64 | 0.6498 | 0.6494 | 0.0162 | 0.4925 | 0.2089 | 0.0210 | 0.3376 | 0.3991 | 0.4770 | 0.7767 | 0.2827 |
| Rural | Combined | 7982 | 31 | 2199 | 64 | 0.7208 | 0.7205 | 0.0165 | 0.5923 | 0.1906 | 0.0192 | 0.3371 | 0.5435 | 0.5471 | 0.7703 | 0.3357 |

## Preliminary Findings

1. Weighted elevated-BLL prevalence was higher in the urban subgroup.

2. Household-only prediction performed better in the urban subgroup.

3. Combining geographic and household predictors produced
   the highest weighted ROC-AUC in both subgroups.

4. The improvement over geographic-only prediction was larger
   in the urban subgroup.

## Limitations

- Exploratory subgroup analysis.
- No design-based confidence intervals yet.
- No formal interaction tests yet.
- PSU-grouped validation does not establish unseen-district generalization.
- Associations are not causal effects.
- Threshold 0.40 is exploratory.
- Questionnaire-based screening cannot replace venous BLL testing.
