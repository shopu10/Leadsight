import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "experiments"

def read_csv(filename):
    with open(OUT / filename, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def numeric_rows(rows):
    result = []

    for row in rows:
        converted = {}

        for key, value in row.items():
            try:
                number = float(value)
                converted[key] = (
                    int(number) if number.is_integer() else number
                )
            except (ValueError, TypeError):
                converted[key] = value

        result.append(converted)

    return result

def markdown_table(rows, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |"
    ]

    for row in rows:
        values = []

        for col in columns:
            value = row.get(col, "")

            if isinstance(value, float):
                value = f"{value:.4f}"

            values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


# Load actual statistical outputs
tests = numeric_rows(
    read_csv("urban_rural_interaction_tests.csv")
)

effects = numeric_rows(
    read_csv("urban_rural_interaction_effects.csv")
)

primary = [
    x for x in tests
    if x["Population"] == "Matched_64_Districts"
]

sensitivity = [
    x for x in tests
    if x["Population"] == "All_67_Geographic_Units"
]

primary_significant = [
    x for x in primary
    if x["Interaction_p_BH"] < 0.05
]

sensitivity_significant = [
    x for x in sensitivity
    if x["Interaction_p_BH"] < 0.05
]

# Create detailed report
report = """# LeadSight: Urban-Rural Interaction Analysis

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

"""

report += markdown_table(
    primary,
    ["Feature", "N", "F_statistic",
     "Interaction_p", "Interaction_p_BH"]
)

report += """

### Sensitivity analysis: all 67 geographic units

"""

report += markdown_table(
    sensitivity,
    ["Feature", "N", "F_statistic",
     "Interaction_p", "Interaction_p_BH"]
)

report += """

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
"""

(OUT / "urban_rural_interactions_report.md").write_text(
    report, encoding="utf-8"
)

# Update permanent JSON archive
archive_path = OUT / "research_findings.json"

archive = json.loads(
    archive_path.read_text(encoding="utf-8")
)

finding = {
    "id": "F-04",
    "title": "Urban-rural interaction analysis of household risk factors",
    "status": "exploratory_not_robust",
    "primary_population": "Matched_64_Districts",
    "sensitivity_population": "All_67_Geographic_Units",
    "method": "Survey-weighted logistic regression using R survey 4.5",
    "sampling_design": {
        "weight": "chblweight",
        "psu": "PSU",
        "strata": "stratum"
    },
    "multiple_testing": {
        "method": "Benjamini-Hochberg",
        "correction_scope": "Six global interaction tests within each population"
    },
    "primary_results": primary,
    "sensitivity_results": sensitivity,
    "area_specific_effects": effects,
    "primary_significant_interactions": primary_significant,
    "sensitivity_significant_interactions": sensitivity_significant,
    "main_conclusion": (
        "No interaction survived multiple-testing correction in the "
        "matched 64-district primary analysis. Maternal education showed "
        "a sensitivity-only interaction signal in the all-67-unit analysis."
    ),
    "limitations": [
        "The maternal education interaction was not replicated in the primary analysis.",
        "Potential influence of three additional city corporations requires investigation.",
        "Education category labels require verification.",
        "Associations are observational, not causal.",
        "Further sensitivity analysis is necessary."
    ],
    "source_files": [
        "urban_rural_interaction_tests.csv",
        "urban_rural_interaction_effects.csv",
        "urban_rural_interactions_report.md",
        "experiment_urban_rural_interactions.R"
    ]
}

archive["findings"] = [
    x for x in archive.get("findings", [])
    if x.get("id") != "F-04"
]

archive["findings"].append(finding)
archive["updated"] = "2026-12-13"

archive_path.write_text(
    json.dumps(archive, indent=2),
    encoding="utf-8"
)

# Update Markdown master archive
master_path = OUT / "research_findings.md"

start = "<!-- BEGIN F-04 -->"
end = "<!-- END F-04 -->"

section = f"""{start}

## F-04: Urban-rural interaction analysis

Status: Exploratory; not robust across population definitions.

### Primary analysis: 64 matched districts

{markdown_table(primary, ["Feature", "Interaction_p", "Interaction_p_BH"])}

### Sensitivity analysis: all 67 geographic units

{markdown_table(sensitivity, ["Feature", "Interaction_p", "Interaction_p_BH"])}

### Interpretation

No interaction survived multiple-testing correction in the primary
64-district analysis.

Maternal education showed a sensitivity-only interaction signal
in the all-67-unit analysis (BH-adjusted p = 0.0340).

This result requires further investigation before substantive
interpretation. In particular, we need to examine the influence
of the three additional city-corporation geographic units.

Full results: urban_rural_interactions_report.md

{end}
"""

if master_path.exists():
    master = master_path.read_text(encoding="utf-8")

    if start in master and end in master:
        before = master.split(start)[0]
        after = master.split(end, 1)[1]
        master = before + section + after
    else:
        master += "\n\n" + section
else:
    master = section

master_path.write_text(master, encoding="utf-8")

print("F-04 successfully archived.")
print("Primary significant interactions:", len(primary_significant))
print("Sensitivity significant interactions:", len(sensitivity_significant))
print("JSON archive updated.")
print("Markdown archive updated.")
print("Detailed interaction report generated.")
