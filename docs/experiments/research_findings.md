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

## F-05 — Household Wealth Inequality and Urban-Rural Differences

**Date:** 13 December 2026  
**Status:** Exploratory finding archived; not a publication.

### Research question

Does the association between household wealth and elevated childhood blood lead status differ between urban and rural populations?

### Cohort and method

The analysis used 10,622 children aged 12–59 months from the Bangladesh MICS7 child blood-lead cohort. The outcome was elevated blood lead status (BLL ≥ 5 µg/dL). Survey-weighted estimates and regression models accounted for the child blood-lead sample weight (`chblweight`), PSU (`PSU`) and strata (`stratum`).

The primary interaction analysis included 10,308 children in 64 matched geographic districts. The all-67-geographic-unit analysis was treated as a sensitivity analysis. Models adjusted for district, residential area, child age and sex.

### National weighted prevalence

| Wealth quintile | Weighted prevalence | 95% CI |
|---|---:|---:|
| Poorest | 30.24% | 27.91–32.56 |
| Second | 30.55% | 28.10–32.99 |
| Middle | 36.72% | 34.03–39.41 |
| Fourth | 47.30% | 44.36–50.24 |
| Richest | 51.88% | 48.51–55.24 |

The crude national pattern increased across wealth quintiles. However, after district and demographic adjustment, the richest-versus-poorest OR was 0.790 (95% CI 0.631–0.989; p = 0.039), while the adjusted ordinal trend was not significant (OR per quintile 0.965; 95% CI 0.919–1.013; p = 0.155). The crude gradient therefore should not be interpreted as an independent or monotonic wealth effect.

### Main finding: wealth-by-residential-area interaction

| Analysis | N | F statistic | Interaction p-value |
|---|---:|---:|---:|
| Matched 64 districts — primary | 10,308 | 3.256 | **0.01129** |
| All 67 geographic units — sensitivity | 10,622 | 6.011 | **0.0000817** |

The interaction was statistically significant in both analyses.

The clearest contrast was the fourth wealth quintile compared with the poorest:

| Analysis | Rural OR | Urban OR | Ratio of ORs |
|---|---:|---:|---:|
| Matched 64 districts | 0.776 (0.629–0.958) | 1.686 (1.094–2.596) | **2.171 (1.343–3.510)** |
| All 67 units | 0.776 (0.629–0.958) | 1.972 (1.288–3.020) | **2.541 (1.580–4.087)** |

The ratio of odds ratios measures how the wealth association differs between urban and rural areas; it is not a prevalence ratio.

After Benjamini–Hochberg correction across the four wealth interaction contrasts separately within each analysis, the fourth-quintile interaction remained significant in both the primary matched-district analysis (adjusted p = 0.00628) and the all-67 sensitivity analysis (adjusted p = 0.000485). The second-quintile interaction also remained significant in both analyses (adjusted p = 0.03126 and 0.01999, respectively).

### Interpretation

A single national wealth gradient does not adequately describe the observed pattern. The wealth association differs by residential context, with the fourth-versus-poorest contrast showing the strongest and most consistent interaction. This supports analyzing household socioeconomic position jointly with urban-rural context.

### Limitations

This is observational cross-sectional evidence and does not establish causation. The wealth index measures relative household asset-based economic position, not income. Odds ratios are not prevalence ratios. The environmental mechanisms behind the observed interaction remain untested. Urban and rural local wealth quintiles are relative to their respective populations and should not be compared directly.

### Reproducibility files

- `src/experiment_wealth_inequality.R`
- `wealth_national_prevalence.csv`
- `wealth_urban_rural_prevalence.csv`
- `wealth_local_quintile_sensitivity.csv`
- `wealth_regression_results.csv`
- `wealth_trend_results.csv`
- `wealth_interaction_results.csv`
- `wealth_continuous_bll_sensitivity.csv`
- `wealth_area_simple_effects.csv`
- `wealth_model_diagnostics.txt`

**Research status:** Archived for future LeadSight dashboard and research use. No paper or publication is being prepared at this stage.
