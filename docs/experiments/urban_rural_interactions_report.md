# LeadSight: Urban-Rural Interaction Analysis

## Finding F-04

Status: Exploratory; not robust across population definitions.

### Research question

Do household characteristics have different associations with
elevated childhood blood lead levels in urban and rural areas?

### Methodology

- Survey-weighted logistic regression.
- MICS sampling weights: chblweight.
- PSU: PSU.
- Sampling strata: stratum.
- Survey package: R survey 4.5.
- Primary analysis: 64 matched geographic units.
- Sensitivity analysis: all 67 geographic units.
- Six global interaction tests per population.
- Benjamini-Hochberg correction applied separately within each population.

### Primary analysis: matched 64 districts

| Feature | N | F_statistic | Interaction_p | Interaction_p_BH |
| --- | --- | --- | --- | --- |
| battery_factor | 10305 | 0.6345 | 0.4258 | 0.7055 |
| ewaste_factor | 10305 | 1.4281 | 0.2399 | 0.7055 |
| paint_factor | 10305 | 0.5313 | 0.5879 | 0.7055 |
| wall_factor | 10305 | 0.8829 | 0.4733 | 0.7055 |
| education_factor | 10305 | 1.2909 | 0.2649 | 0.7055 |
| water_factor | 10305 | 0.3743 | 0.8271 | 0.8271 |

### Sensitivity analysis: all 67 geographic units

| Feature | N | F_statistic | Interaction_p | Interaction_p_BH |
| --- | --- | --- | --- | --- |
| battery_factor | 10619 | 0.3866 | 0.5342 | 0.6060 |
| ewaste_factor | 10619 | 0.5009 | 0.6060 | 0.6060 |
| paint_factor | 10619 | 2.1226 | 0.1199 | 0.3597 |
| wall_factor | 10619 | 1.2718 | 0.2788 | 0.5575 |
| education_factor | 10619 | 3.2978 | 0.0057 | 0.0340 |
| water_factor | 10619 | 0.7300 | 0.5714 | 0.6060 |

### Main interpretation

No household characteristic demonstrated a statistically significant
urban-rural interaction in the primary matched-64-district analysis
after multiple-testing correction.

Maternal education demonstrated a significant global interaction
in the all-67-unit sensitivity analysis (BH-adjusted p = 0.0340).

This result did not replicate in the primary analysis.

Therefore, the maternal education result is exploratory and cannot
currently be considered a robust finding.

### Important limitations

1. The sensitivity result may be influenced by the three
   additional urban city-corporation geographic units.
2. Education category codes require confirmation against the
   original questionnaire labels before substantive interpretation.
3. These are observational associations, not causal effects.
4. The six regression models adjust for different covariates
   depending on the exposure being tested.
5. Category-specific p-values are exploratory; global interaction
   tests are the primary comparisons.
6. Further sensitivity analysis is required.

### Source artifacts

- urban_rural_interaction_tests.csv
- urban_rural_interaction_effects.csv
- experiment_urban_rural_interactions.R
