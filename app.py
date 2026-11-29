"""LeadSight — Parent-Friendly Childhood Lead Exposure Risk Assessment & 4-Model Dashboard."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inference import load_bundle, predict_and_explain

REPO_DIR = Path(__file__).resolve().parent
BENCHMARK_CSV = REPO_DIR / "docs" / "benchmark_results.csv"
SUMMARY_JSON = REPO_DIR / "docs" / "production_model_summary.json"
CURVES_JSON = REPO_DIR / "docs" / "model_curves.json"

MODEL_COLORS = {
    "LogisticRegression": "#2ecc71",
    "HistGradientBoosting": "#3498db",
    "RandomForest": "#f39c12",
    "MLP_NeuralNet": "#e74c3c",
}

st.set_page_config(
    page_title="LeadSight Bangladesh — Childhood Lead Risk Screener",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_curves():
    if CURVES_JSON.exists():
        return json.loads(CURVES_JSON.read_text(encoding="utf-8"))
    return None


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render_contribution_chart(contrib_df: pd.DataFrame):
    top = contrib_df[contrib_df["LogOdds_Shift"].abs() >= 0.015].head(10).iloc[::-1]
    if top.empty:
        st.info("All inputs sit close to the national MICS 2025 baseline.")
        return

    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in top["LogOdds_Shift"]]
    fig = go.Figure(
        go.Bar(
            x=top["LogOdds_Shift"],
            y=top["Factor"],
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Log-Odds Shift: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_dash="dash", line_color="#9aa0a6")
    fig.update_layout(
        title="Exact Model Factor Contributions vs. National Average",
        xaxis_title="← Protective (Lower Risk) | Increases Risk →",
        yaxis_title="",
    )
    st.plotly_chart(style_plotly(fig, height=max(300, 38 * len(top) + 90)), use_container_width=True)


def render_model_dashboard(curves: dict, metrics: dict, bundle: dict):
    st.subheader("1. Production Model Summary (15-Question Survey-Weighted Logistic Regression)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Weighted ROC-AUC", f"{metrics['roc_auc_weighted']:.4f}")
    c2.metric("Unweighted ROC-AUC", f"{metrics['roc_auc_unweighted']:.4f} (±{metrics['roc_auc_fold_sd']:.4f})")
    c3.metric("Weighted PR-AUC", f"{metrics['pr_auc_weighted']:.4f}")
    c4.metric("Weighted ECE / Brier", f"{metrics['ece_weighted']:.4f} / {metrics['brier_weighted']:.4f}")

    st.divider()
    st.subheader("2. Interactive 4-Model Benchmark Dashboard (5-Fold PSU-Grouped CV)")

    tier_labels = curves["tier_labels"]
    tier_keys = list(tier_labels.keys())
    default_idx = tier_keys.index("T3_Parent_Full") if "T3_Parent_Full" in tier_keys else 0

    ctrl1, ctrl2 = st.columns([2.2, 1.0])
    with ctrl1:
        selected_tier = st.selectbox(
            "Select Feature Tier / Experiment",
            options=tier_keys,
            index=default_idx,
            format_func=lambda k: tier_labels[k],
        )
    with ctrl2:
        mode_choice = st.radio(
            "Evaluation Mode",
            options=["weighted", "unweighted"],
            format_func=lambda m: "Survey-Weighted (National)" if m == "weighted" else "Unweighted (Sample)",
            horizontal=True,
        )

    tier_data = curves["tiers"][selected_tier]
    prev = tier_data[f"prevalence_{mode_choice}"]
    st.caption(
        f"**Cohort:** n = {tier_data['n']:,} children | **Target:** `{tier_data['target']}` | "
        f"**Base Rate ({mode_choice}):** {prev * 100:.2f}%"
    )

    models_dict = tier_data["models"]
    model_names = list(models_dict.keys())

    # Side-by-side summary bar charts
    summary_rows = []
    for m in model_names:
        md = models_dict[m][mode_choice]
        summary_rows.append({
            "Model": m,
            "ROC-AUC": md["roc_auc"],
            "PR-AUC": md["pr_auc"],
            "Brier Score": md["brier"],
        })
    sdf = pd.DataFrame(summary_rows)

    b1, b2 = st.columns(2)
    with b1:
        fig_disc = go.Figure()
        fig_disc.add_trace(go.Bar(
            name="ROC-AUC", x=sdf["Model"], y=sdf["ROC-AUC"],
            text=sdf["ROC-AUC"].map(lambda v: f"{v:.4f}"), textposition="outside",
            marker_color="#3498db",
        ))
        fig_disc.add_trace(go.Bar(
            name="PR-AUC", x=sdf["Model"], y=sdf["PR-AUC"],
            text=sdf["PR-AUC"].map(lambda v: f"{v:.4f}"), textposition="outside",
            marker_color="#2ecc71",
        ))
        fig_disc.update_layout(
            title="Discrimination Comparison (Higher is Better)",
            barmode="group",
            yaxis=dict(range=[max(0.4, sdf[["ROC-AUC", "PR-AUC"]].min().min() - 0.08), 0.92]),
        )
        st.plotly_chart(style_plotly(fig_disc, height=350), use_container_width=True)

    with b2:
        fig_brier = go.Figure(go.Bar(
            x=sdf["Model"],
            y=sdf["Brier Score"],
            text=sdf["Brier Score"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            marker_color=[MODEL_COLORS.get(m, "#95a5a6") for m in sdf["Model"]],
        ))
        fig_brier.update_layout(
            title="Calibration Error — Brier Score (Lower is Better)",
            yaxis=dict(range=[0.15, sdf["Brier Score"].max() + 0.025]),
        )
        st.plotly_chart(style_plotly(fig_brier, height=350), use_container_width=True)

    # Interactive overlaid ROC, PR, and Calibration curves
    ctab_roc, ctab_pr, ctab_cal = st.tabs([
        "ROC Curves (All 4 Models)",
        "Precision-Recall Curves",
        "Calibration (Reliability) Curves",
    ])

    with ctab_roc:
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random (0.500)",
            line=dict(dash="dash", color="#7f8c8d"),
        ))
        for m in model_names:
            md = models_dict[m][mode_choice]
            fig_roc.add_trace(go.Scatter(
                x=md["roc"]["fpr"], y=md["roc"]["tpr"], mode="lines",
                name=f"{m} (AUC={md['roc_auc']:.4f})",
                line=dict(color=MODEL_COLORS.get(m), width=2.5),
            ))
        fig_roc.update_layout(
            title="Out-of-Fold ROC Curves",
            xaxis_title="False Positive Rate (1 − Specificity)",
            yaxis_title="True Positive Rate (Sensitivity / Recall)",
        )
        st.plotly_chart(style_plotly(fig_roc, height=420), use_container_width=True)

    with ctab_pr:
        fig_pr = go.Figure()
        fig_pr.add_hline(
            y=prev, line_dash="dash", line_color="#7f8c8d",
            annotation_text=f"Base Rate ({prev:.3f})", annotation_position="bottom right",
        )
        for m in model_names:
            md = models_dict[m][mode_choice]
            fig_pr.add_trace(go.Scatter(
                x=md["pr"]["recall"], y=md["pr"]["precision"], mode="lines",
                name=f"{m} (PR-AUC={md['pr_auc']:.4f})",
                line=dict(color=MODEL_COLORS.get(m), width=2.5),
            ))
        fig_pr.update_layout(
            title="Out-of-Fold Precision-Recall Curves",
            xaxis_title="Recall (Sensitivity)",
            yaxis_title="Precision (Positive Predictive Value)",
        )
        st.plotly_chart(style_plotly(fig_pr, height=420), use_container_width=True)

    with ctab_cal:
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration",
            line=dict(dash="dash", color="#7f8c8d"),
        ))
        for m in model_names:
            md = models_dict[m][mode_choice]
            cal = md["calibration"]
            fig_cal.add_trace(go.Scatter(
                x=cal["mean_pred"], y=cal["frac_pos"], mode="lines+markers",
                name=f"{m} (Brier={md['brier']:.4f})",
                line=dict(color=MODEL_COLORS.get(m), width=2.5),
                marker=dict(size=7),
            ))
        fig_cal.update_layout(
            title="Calibration Reliability Diagram (10 Bins)",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Observed Elevated Lead Rate",
        )
        st.plotly_chart(style_plotly(fig_cal, height=420), use_container_width=True)

    # Interactive Threshold Simulator & Confusion Matrix
    st.divider()
    st.subheader("3. Screening Threshold Simulator & Confusion Matrix")
    th1, th2 = st.columns([1.2, 1.8])
    with th1:
        thr_model = st.selectbox("Model to Inspect", options=model_names, index=0)
    with th2:
        thr_val = st.slider(
            "Screening Decision Threshold (Probability Cutoff)",
            min_value=0.10, max_value=0.90, value=0.40, step=0.05,
        )

    thr_list = models_dict[thr_model][mode_choice]["thresholds"]
    row = min(thr_list, key=lambda r: abs(r["threshold"] - thr_val))

    cm_col, kpi_col = st.columns([1.15, 1.0], gap="large")
    with cm_col:
        z_mat = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
        text_mat = [
            [f"TN<br>{row['tn']:,.0f}", f"FP<br>{row['fp']:,.0f}"],
            [f"FN<br>{row['fn']:,.0f}", f"TP<br>{row['tp']:,.0f}"],
        ]
        fig_cm = go.Figure(go.Heatmap(
            z=z_mat,
            x=["Predicted Low", "Predicted Elevated"],
            y=["Actual Below Cutoff", "Actual Elevated"],
            text=text_mat,
            texttemplate="%{text}",
            textfont=dict(size=14),
            colorscale="Blues",
            showscale=False,
        ))
        fig_cm.update_layout(
            title=f"{thr_model} Confusion Matrix @ Threshold = {row['threshold']:.2f} ({mode_choice})",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(style_plotly(fig_cm, height=320), use_container_width=True)

    with kpi_col:
        k1, k2 = st.columns(2)
        k1.metric("Recall (Sensitivity)", f"{row['recall'] * 100:.1f}%")
        k2.metric("Precision (PPV)", f"{row['precision'] * 100:.1f}%")
        k3, k4 = st.columns(2)
        k3.metric("Specificity", f"{row['specificity'] * 100:.1f}%")
        k4.metric("Children Flagged", f"{row['flagged_pct']:.1f}%")
        st.caption(
            f"**F1 Score:** {row['f1']:.4f} — Lowering the threshold catches more elevated cases (higher recall) "
            "at the cost of referring more children for confirmatory blood testing."
        )

    st.divider()
    with st.expander("View Out-of-Fold 4-Tier Calibration, Full Benchmark Table & Odds Ratios"):
        st.markdown("**Out-of-Fold 4-Tier Risk Stratification (15-Question Production Model)**")
        tier_df = pd.DataFrame(bundle["risk_tiers"]["oof_validation"])
        tier_df.columns = [
            "Risk Tier", "Validated Children (n)", "Weighted Pop Share (%)",
            "Observed Unweighted Rate (%)", "Observed Weighted Rate (%)",
        ]
        st.dataframe(tier_df, use_container_width=True, hide_index=True)

        if BENCHMARK_CSV.exists():
            st.markdown("**Full 6-Tier × 4-Model Benchmark Table**")
            st.dataframe(pd.read_csv(BENCHMARK_CSV), use_container_width=True, hide_index=True)

        if SUMMARY_JSON.exists():
            st.markdown("**Verified Non-Geographic Odds Ratios (Survey-Weighted Logistic Regression)**")
            summary_data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
            st.dataframe(pd.DataFrame(summary_data["non_geographic_odds_ratios"]), use_container_width=True, hide_index=True)


def main():
    bundle = get_bundle()
    curves = get_curves()
    metrics = bundle["metrics"]

    st.title("LeadSight — Childhood Lead Exposure Risk Assessment (Bangladesh)")
    st.caption(
        "Parent-friendly screening tool trained on Bangladesh MICS 2025 (MICS7) data "
        f"(n = {metrics['n_children']:,} validated children aged 12–59 months; threshold ≥ 5 µg/dL)."
    )

    st.warning(
        "**Important Medical Notice:** LeadSight estimates statistical risk from parent-reported household "
        "and community information. It is **not** a medical diagnosis and cannot replace a laboratory blood lead test."
    )

    tab_assess, tab_evidence, tab_method = st.tabs([
        "1. Parent Risk Assessment (15 Questions)",
        "2. Interactive 4-Model Dashboard",
        "3. Methodology & Scope Limits",
    ])

    # =========================================================================
    # TAB 1: PARENT RISK ASSESSMENT
    # =========================================================================
    with tab_assess:
        st.markdown(
            "Answer **15 simple questions** about your child (aged **1 to 4 years / 12–59 months**), "
            "your home, and your surrounding area. No blood test, lab report, or income document is required."
        )

        col_left, col_right = st.columns([1.15, 1.0], gap="large")

        with col_left:
            st.subheader("A. Child & Caregiver")
            c1, c2 = st.columns(2)
            with c1:
                child_age_months = st.slider(
                    "1. Child's age (months)",
                    min_value=12, max_value=59, value=30,
                    help="LeadSight is validated strictly for children aged 12–59 months (1–4 years).",
                )
            with c2:
                child_sex = st.radio("2. Child's sex", options=["Male", "Female"], horizontal=True)

            edu_map = {
                "No formal education / Pre-primary": 0.0,
                "Primary (Class 1–5)": 1.0,
                "Lower Secondary (Class 6–8)": 2.0,
                "Secondary / SSC (Class 9–10)": 3.0,
                "Higher Secondary / HSC (Class 11–12)": 4.0,
                "Higher (University / Degree)": 5.0,
            }
            edu_choice = st.selectbox("3. Mother's highest education level", list(edu_map.keys()), index=3)

            st.subheader("B. Location & Home Conditions")
            div_labels = bundle["division_labels"]
            div_codes = sorted(div_labels.keys(), key=lambda k: div_labels[k])

            g1, g2, g3 = st.columns(3)
            with g1:
                selected_div = st.selectbox(
                    "4. Division",
                    options=div_codes,
                    format_func=lambda c: div_labels[c],
                    index=div_codes.index("30") if "30" in div_codes else 0,
                )
            with g2:
                dist_options = bundle["division_to_districts"][selected_div]
                dist_codes = [d["code"] for d in dist_options]
                dist_name_map = {d["code"]: d["name"] for d in dist_options}
                selected_dist = st.selectbox(
                    "5. District / City Corp",
                    options=dist_codes,
                    format_func=lambda c: dist_name_map[c],
                )
            with g3:
                area_type = st.radio("6. Area type", options=["Urban", "Rural"], horizontal=True)

            h1, h2 = st.columns(2)
            with h1:
                room_map = {"1 room": 1.0, "2 rooms": 2.0, "3 rooms": 3.0, "4 or more rooms": 4.0}
                room_choice = st.selectbox("7. Rooms used for sleeping", list(room_map.keys()), index=1)

                floor_map = {
                    "Earth / Sand / Mud": "Natural_Earth_Dung",
                    "Cement": "Finished_Cement",
                    "Ceramic Tiles / Finished Wood / Carpet": "Finished_Tiles_Other",
                    "Wood Planks / Other Rudimentary": "Rudimentary_Other",
                }
                floor_choice = st.selectbox("8. Main floor material", list(floor_map.keys()), index=1)

                paint_map = {
                    "No paint on inside walls/doors/windows": "No_Paint",
                    "Painted — good condition (not peeling)": "Good_Paint",
                    "Painted — peeling, chipping, or cracking": "Peeling_Paint",
                }
                paint_choice = st.selectbox("9. Inside wall/door paint condition", list(paint_map.keys()), index=0)

            with h2:
                wall_map = {
                    "Tin / Corrugated Sheet": "Tin",
                    "Cement / Concrete / Stone": "Cement_Concrete",
                    "Bricks": "Bricks",
                    "Mud / Bamboo / Palm / Natural": "Natural_Mud_Bamboo",
                    "Wood Planks / Other": "Other_Wood",
                }
                wall_choice = st.selectbox("10. Main exterior wall material", list(wall_map.keys()), index=1)

                water_map = {
                    "Shallow Tube Well / Borehole": "Tubewell_Shallow",
                    "Deep Tube Well / Borehole": "Tubewell_Deep",
                    "Piped Water into Home or Yard": "Piped_Dwelling_Yard",
                    "Shared / Public Piped Tap": "Piped_Shared_Public",
                    "Dug Well / Rainwater / Kiosk / Surface / Other": "Other_Water_Source",
                }
                water_choice = st.selectbox("11. Main drinking water source", list(water_map.keys()), index=0)

            st.subheader("C. Daily Habits & Nearby Lead Sources (Last 3 Months)")
            freq_map = {
                "Not at all": 1.0,
                "Less than once a week": 2.0,
                "At least once a week": 3.0,
                "Almost every day": 4.0,
            }
            b1, b2 = st.columns(2)
            with b1:
                pica_choice = st.selectbox(
                    "12. Child puts soil, dirt, clay, or paint chips in mouth",
                    list(freq_map.keys()), index=0,
                )
            with b2:
                surma_choice = st.selectbox(
                    "13. Anyone in regular contact with child uses surma (kohl)",
                    list(freq_map.keys()), index=0,
                )

            nearby_options = [
                "Vehicle battery making, melting, or acid-breaking workshop",
                "Electronic waste (e-waste) recycling (phones, computers, scrap)",
                "Automobile repair garage or jewelry making/recycling",
                "Not sure about nearby workshops",
            ]
            nearby_selected = st.multiselect(
                "14. Are any of these activities located near your home?",
                options=nearby_options, default=[],
                help="Select all that apply, or leave blank if none.",
            )

            contact_choice = st.radio(
                "15. Does anyone in regular contact with the child work in battery making/recycling, e-waste, auto repair, or jewelry?",
                options=["No", "Yes", "Not sure"], horizontal=True,
            )

            st.button("Estimate Childhood Lead Risk", type="primary", use_container_width=True)

        inputs = {
            "child_age_months": float(child_age_months),
            "mother_education_ord": edu_map[edu_choice],
            "sleeping_rooms_capped": room_map[room_choice],
            "pica_freq_ord": freq_map[pica_choice],
            "contact_surma_ord": freq_map[surma_choice],
            "nearby_battery_yes": int(nearby_options[0] in nearby_selected),
            "nearby_ewaste_yes": int(nearby_options[1] in nearby_selected),
            "nearby_auto_jewelry_yes": int(nearby_options[2] in nearby_selected),
            "nearby_unsure_any": int(nearby_options[3] in nearby_selected),
            "contact_high_risk_job": int(contact_choice == "Yes"),
            "contact_unsure_any": int(contact_choice == "Not sure"),
            "child_sex": child_sex,
            "area_type": area_type,
            "division_code": selected_div,
            "district_code": selected_dist,
            "floor_group": floor_map[floor_choice],
            "wall_group": wall_map[wall_choice],
            "interior_paint": paint_map[paint_choice],
            "water_source_group": water_map[water_choice],
        }

        with col_right:
            st.subheader("Risk Assessment Result")
            res = predict_and_explain(inputs, bundle)
            tier = res["tier"]

            m1, m2 = st.columns(2)
            m1.metric(
                "Estimated Risk (≥ 5 µg/dL)",
                f"{res['probability_pct']:.1f}%",
                delta=f"{res['probability_pct'] - res['national_weighted_avg_pct']:+.1f}pp vs avg",
                delta_color="inverse",
            )
            m2.metric("Risk Tier", tier)
            st.caption(
                f"**MICS 2025 Tier Benchmark:** {res['oof_observed_weighted_pct']:.1f}% weighted observed "
                f"elevated rate (n = {res['oof_n_children']:,} validated children in this tier)."
            )

            if tier == "Very High":
                st.error(
                    f"**Very High Risk Tier ({res['probability_pct']:.1f}%):** In Bangladesh MICS 2025 validation, "
                    f"**{res['oof_observed_weighted_pct']:.1f}%** of children in this tier had elevated blood lead (≥ 5 µg/dL). "
                    "Strongly consider consulting a doctor for a venous blood lead test."
                )
            elif tier == "High":
                st.warning(
                    f"**High Risk Tier ({res['probability_pct']:.1f}%):** In MICS 2025 validation, "
                    f"**{res['oof_observed_weighted_pct']:.1f}%** of children in this tier had elevated blood lead (≥ 5 µg/dL)."
                )
            elif tier == "Moderate":
                st.info(
                    f"**Moderate Risk Tier ({res['probability_pct']:.1f}%):** Close to the national weighted prevalence "
                    f"({res['national_weighted_avg_pct']:.1f}%). Review household risk drivers below."
                )
            else:
                st.success(
                    f"**Low Risk Tier ({res['probability_pct']:.1f}%):** Below the national weighted prevalence "
                    f"({res['national_weighted_avg_pct']:.1f}%), though routine lead-safe practices remain worthwhile."
                )

            render_contribution_chart(res["contributions"])

            with st.expander("View Exact Factor Contribution Table"):
                st.dataframe(res["contributions"], use_container_width=True, hide_index=True)

            st.subheader("Recommended Next Steps")
            for rec in res["recommendations"]:
                st.markdown(f"**[{rec['priority']}] {rec['title']}**  \n{rec['detail']}")

    # =========================================================================
    # TAB 2: INTERACTIVE 4-MODEL DASHBOARD
    # =========================================================================
    with tab_evidence:
        if curves is None:
            st.error("Missing `docs/model_curves.json`. Run `python src/export_dashboard_curves.py` first.")
        else:
            render_model_dashboard(curves, metrics, bundle)

    # =========================================================================
    # TAB 3: METHODOLOGY & SCOPE LIMITS
    # =========================================================================
    with tab_method:
        st.subheader("Cohort Construction & Data Integrity")
        st.markdown(
            "- **Source:** Bangladesh MICS 2025 (MICS7) `CH.sav` (`24,680` children) linked many-to-one with `HH.sav` (`62,980` households) on `(HH1, HH2)` with 100% match rate.\n"
            "- **Validated Blood-Lead Cohort:** `10,622` children aged **12–59 months** after excluding `12` invalid `C_Lead == 999` lab records (`0` infants under 12 months were tested).\n"
            "- **Targets:** Primary binary target `Elevated_Lead` at **≥ 5 µg/dL** (`31.70%` unweighted / `38.51%` survey-weighted using `chblweight`); secondary sensitivity benchmark at **≥ 3.5 µg/dL**.\n"
            "- **Leakage Prevention:** Cluster-grouped 5-fold CV (`StratifiedGroupKFold` on `PSU`) prevents neighboring children from leaking spatial context across folds."
        )

        st.subheader("Confounding Traps Identified & Excluded")
        st.markdown(
            "- **Piped Natural Gas (`EU1 == 3`):** Showed `73.6%` raw elevated lead, but collapsed to `-1.6pp to +3.0pp` inside Dhaka/Narayanganj/Chattogram—purely an industrial-corridor proxy. Excluded to prevent false advice.\n"
            "- **Water Filtration (`HC7G`) & Water Treatment (`WS9`):** Spiked in raw data (`52.6%` Wtd) because urban metro residents treat municipal water. Excluded.\n"
            "- **PCA Wealth Index (`windex5`):** Inverted positively (`30.2% → 51.9%` Wtd) due to urban concentration and unanswerable by ordinary parents. Replaced with **Mother's Education (`melevel`)** and **Sleeping Rooms (`HC3`)**."
        )

        st.subheader("Scientific Limitations (Why LeadSight Is Non-Diagnostic)")
        st.markdown(
            "- **Unmeasured Micro-Pathways:** MICS7 does not measure household turmeric/spice adulteration, aluminum/brass cookware leaching, or exact meter-level distance to informal smelters—limiting within-district discrimination (`0.5475` mean within-district AUC).\n"
            "- **Eligibility Boundary:** Strictly validated for children aged **12–59 months** in Bangladesh. Do not extrapolate to infants under 12 months or older children.\n"
            "- **Decision Boundary:** A low estimate cannot guarantee a blood lead level below 5 µg/dL, and a high estimate requires confirmation via a clinical venous blood lead test."
        )


if __name__ == "__main__":
    main()
