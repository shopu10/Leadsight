# LeadSight Bangladesh - Research Findings

Dataset: Bangladesh MICS7 2025
Cohort: 10,622 children aged 12-59 months
Primary target: Elevated BLL >= 5 ug/dL

## F-01: Household information provides within-district discrimination

Method:
- Five-fold StratifiedGroupKFold.
- PSU-grouped validation.
- Survey-weighted logistic regression.
- Within-district comparisons restricted to the same validation fold.
- Aggregation based on positive-negative pair mass.

Results:

| Model | Weighted AUC | Unweighted AUC |
|---|---:|---:|
| District only | 0.5000 | 0.5000 |
| All geographic | 0.5210 | 0.5207 |
| Non-geographic | 0.5854 | 0.5594 |
| Combined | 0.5952 | 0.5690 |

Coverage:
- 323 district-fold groups.
- 67 districts.

Interpretation:

Household and behavioral information provides discriminatory
information among children living in the same district.

The combined model performs best, although its within-district
discrimination remains modest.

The district-only result of 0.5000 is expected because district
identity is constant among children within a district.

## F-02: Geography and household information provide complementary signals

National out-of-fold results:

| Model | Features | Weighted ROC-AUC |
|---|---:|---:|
| District only | 1 | 0.7434 |
| All geographic | 3 | 0.7447 |
| Non-geographic | 29 | 0.6892 |
| Combined | 32 | 0.7576 |

Additional combined-model metrics:

- Weighted PR-AUC: 0.6930
- Weighted Brier: 0.1873
- Weighted ECE: 0.0161

Interpretation:

Household information has predictive signal without geographic
features. Combining both feature groups produces the strongest
national discrimination in this experiment.

## Methodological boundaries

1. These are observational predictive results, not causal findings.
2. PSU-grouped validation does not test unseen-district generalization.
3. Within-district AUC is not equivalent to national ROC-AUC.
4. AUC around 0.595 within districts indicates modest discrimination.
5. Questionnaire-based risk assessment cannot replace venous BLL testing.
6. These experiments are separate from the production model benchmark.

## Next investigations

- Urban versus rural household patterns.
- Household-by-region interactions.
- District-held-out validation.
- Feature ablation and permutation importance.
- Risk profile discovery.
- PSU-aware uncertainty intervals.
