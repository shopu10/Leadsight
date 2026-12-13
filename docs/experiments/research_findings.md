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


<!-- BEGIN F-03 -->

## F-03: Urban-rural childhood lead risk patterns

Status: Exploratory; formal interaction testing pending.

### Weighted prevalence

| Area | Children | PSUs | Districts | Unweighted_Prevalence_Pct | Weighted_Prevalence_Pct | Weighted_Population_Share_Pct |
| --- | --- | --- | --- | --- | --- | --- |
| Rural | 7982 | 2199 | 64 | 28.6520 | 33.7899 | 70.7308 |
| Urban | 2640 | 786 | 67 | 40.9091 | 49.9324 | 29.2692 |

### Predictive performance

| Area | Model | N | Weighted_ROC_AUC | Weighted_PR_AUC | Weighted_Brier | Weighted_ECE |
| --- | --- | --- | --- | --- | --- | --- |
| Urban | Geographic_Only | 2640 | 0.7643 | 0.7606 | 0.1945 | 0.0477 |
| Urban | Household_Only | 2640 | 0.7316 | 0.7256 | 0.2101 | 0.0206 |
| Urban | Combined | 2640 | 0.7871 | 0.8029 | 0.1876 | 0.0354 |
| Rural | Geographic_Only | 7982 | 0.7134 | 0.5694 | 0.1920 | 0.0194 |
| Rural | Household_Only | 7982 | 0.6498 | 0.4925 | 0.2089 | 0.0210 |
| Rural | Combined | 7982 | 0.7208 | 0.5923 | 0.1906 | 0.0192 |

### Interpretation

Urban children had higher weighted elevated-BLL prevalence
than rural children in this analytical cohort.

The combined model produced the highest weighted ROC-AUC
in both subgroups.

Household-only prediction also performed better in the
urban subgroup than the rural subgroup.

These findings require formal statistical testing before
claiming that risk relationships differ between areas.

Source: urban_rural_research_summary.json

Limitations: No design-based confidence intervals or formal
interaction tests have yet been conducted.

<!-- END F-03 -->


<!-- BEGIN F-04 -->

## F-04: Urban-rural interaction analysis

Status: Exploratory; not robust across population definitions.

### Primary analysis: 64 matched districts

| Feature | Interaction_p | Interaction_p_BH |
| --- | --- | --- |
| battery_factor | 0.4258 | 0.7055 |
| ewaste_factor | 0.2399 | 0.7055 |
| paint_factor | 0.5879 | 0.7055 |
| wall_factor | 0.4733 | 0.7055 |
| education_factor | 0.2649 | 0.7055 |
| water_factor | 0.8271 | 0.8271 |

### Sensitivity analysis: all 67 geographic units

| Feature | Interaction_p | Interaction_p_BH |
| --- | --- | --- |
| battery_factor | 0.5342 | 0.6060 |
| ewaste_factor | 0.6060 | 0.6060 |
| paint_factor | 0.1199 | 0.3597 |
| wall_factor | 0.2788 | 0.5575 |
| education_factor | 0.0057 | 0.0340 |
| water_factor | 0.5714 | 0.6060 |

### Interpretation

No interaction survived multiple-testing correction in the primary
64-district analysis.

Maternal education showed a sensitivity-only interaction signal
in the all-67-unit analysis (BH-adjusted p = 0.0340).

This result requires further investigation before substantive
interpretation. In particular, we need to examine the influence
of the three additional city-corporation geographic units.

Full results: urban_rural_interactions_report.md

<!-- END F-04 -->
