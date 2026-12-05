"""Precompute national, division, 67-district, 15-feature weight & data correlation insights."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.inference import _group_label

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_DIR / "data" / "processed" / "LeadSight_Modeling_Dataset.csv"
MODEL_PATH = REPO_DIR / "models" / "leadsight_parent_model.joblib"
SUMMARY_PATH = REPO_DIR / "docs" / "production_model_summary.json"
OUT_PATH = REPO_DIR / "docs" / "epidemiology_insights.json"

DOMAIN_COLORS = {
    "Geography": "#BE123C",
    "Home & Water": "#0F766E",
    "Child & Caregiver": "#2563EB",
    "Habits & Lead Sources": "#D97706",
}


def _clean_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _weighted_rate(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return 0.0
    return float((values[mask] * weights[mask]).sum() / weights[mask].sum() * 100.0)


def _weighted_median(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return 0.0
    v = values[mask].to_numpy(dtype=float)
    w = weights[mask].to_numpy(dtype=float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[np.searchsorted(cdf, 0.5)])


def _weighted_pearson_r(x: pd.Series, y: pd.Series, w: pd.Series) -> float:
    mask = x.notna() & y.notna() & w.notna() & (w > 0)
    if mask.sum() < 10:
        return 0.0
    xv = x[mask].to_numpy(dtype=float)
    yv = y[mask].to_numpy(dtype=float)
    wv = w[mask].to_numpy(dtype=float)
    wsum = float(wv.sum())
    mx = float(np.sum(wv * xv) / wsum)
    my = float(np.sum(wv * yv) / wsum)
    vx = float(np.sum(wv * (xv - mx) ** 2))
    vy = float(np.sum(wv * (yv - my) ** 2))
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return float(np.sum(wv * (xv - mx) * (yv - my)) / np.sqrt(vx * vy))


def _weighted_cramers_v(cat: pd.Series, y: pd.Series, w: pd.Series) -> float:
    mask = cat.notna() & y.notna() & w.notna() & (w > 0)
    n = int(mask.sum())
    if n < 20:
        return 0.0
    sub = pd.DataFrame({
        "c": cat[mask].astype(str),
        "y": y[mask].astype(int),
        "w": w[mask].astype(float),
    })
    sub["w"] = sub["w"] * (n / sub["w"].sum())
    table = sub.pivot_table(index="c", columns="y", values="w", aggfunc="sum", fill_value=0.0)
    table = table[table.sum(axis=1) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    obs = table.to_numpy(dtype=float)
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    exp = (row_sums @ col_sums) / n
    valid = exp > 0
    chi2 = float(np.sum(((obs[valid] - exp[valid]) ** 2) / exp[valid]))
    phi2 = chi2 / n
    r_cnt, c_cnt = obs.shape
    phi2_corr = max(0.0, phi2 - ((r_cnt - 1) * (c_cnt - 1)) / max(1, n - 1))
    r_corr = r_cnt - ((r_cnt - 1) ** 2) / max(1, n - 1)
    c_corr = c_cnt - ((c_cnt - 1) ** 2) / max(1, n - 1)
    denom = max(1e-9, min(r_corr - 1.0, c_corr - 1.0))
    return float(min(1.0, np.sqrt(phi2_corr / denom)))


def _prevalence_spread_pp(series: pd.Series, y: pd.Series, w: pd.Series, kind: str) -> float:
    mask = series.notna() & y.notna() & w.notna() & (w > 0)
    if mask.sum() < 40:
        return 0.0
    s = series[mask]
    yv = y[mask]
    wv = w[mask]
    if kind == "num" and s.nunique() > 6:
        grp = pd.cut(s.astype(float), bins=[11, 23, 35, 47, 60], labels=["12-23m", "24-35m", "36-47m", "48-59m"])
    else:
        grp = s.astype(str)
    rates = []
    for _, idx in grp.groupby(grp, observed=True).groups.items():
        if len(idx) >= 20:
            rates.append(_weighted_rate(yv.loc[idx], wv.loc[idx]))
    if len(rates) < 2:
        return 0.0
    return round(float(max(rates) - min(rates)), 1)


def _feature_spec(fnames_in_group: list[str]) -> tuple[str, str, str]:
    joined = " ".join(fnames_in_group)
    if "district_code" in joined:
        return ("Geography", "cat", "district_code")
    if "division_code" in joined:
        return ("Geography", "cat", "division_code")
    if "area_type" in joined:
        return ("Geography", "cat", "area_type")
    if "water_source" in joined:
        return ("Home & Water", "cat", "water_source_group")
    if "floor_group" in joined:
        return ("Home & Water", "cat", "floor_group")
    if "wall_group" in joined:
        return ("Home & Water", "cat", "wall_group")
    if "interior_paint" in joined:
        return ("Home & Water", "cat", "interior_paint")
    if "sleeping_rooms" in joined:
        return ("Home & Water", "num", "sleeping_rooms_capped")
    if "child_age" in joined:
        return ("Child & Caregiver", "num", "child_age_months")
    if "child_sex" in joined:
        return ("Child & Caregiver", "cat", "child_sex")
    if "mother_education" in joined:
        return ("Child & Caregiver", "num", "mother_education_ord")
    if "pica_freq" in joined:
        return ("Habits & Lead Sources", "num", "pica_freq_ord")
    if "contact_surma" in joined:
        return ("Habits & Lead Sources", "num", "contact_surma_ord")
    if "nearby_" in joined:
        return ("Habits & Lead Sources", "num", "nearby_lead_any")
    return ("Habits & Lead Sources", "num", "contact_lead_any")


def _build_15_features(bundle: dict, df: pd.DataFrame) -> tuple[list[dict], list[dict], list[dict]]:
    lr_pipe = bundle["models"]["logistic_regression"]["pipeline"]
    prep = lr_pipe.named_steps["prep"]
    clf = lr_pipe.named_steps["clf"]
    coefs = clf.coef_[0]
    fnames = bundle["transformed_feature_names"]
    baseline = np.asarray(bundle["baseline_transformed_mean"], dtype=float)

    scaled_prefixes = set()
    for tname, transformer, _cols in prep.transformers_:
        if hasattr(transformer, "scale_"):
            scaled_prefixes.add(tname)
        elif hasattr(transformer, "steps"):
            if any(hasattr(st, "scale_") for _, st in transformer.steps):
                scaled_prefixes.add(tname)

    grouped_idx = {}
    for i, fname in enumerate(fnames):
        grp = _group_label(fname)
        grouped_idx.setdefault(grp, []).append(i)

    work_df = df.copy()
    work_df["nearby_lead_any"] = (work_df["nearby_lead_count"].fillna(0) > 0).astype(float)
    work_df["contact_lead_any"] = (work_df["contact_lead_count"].fillna(0) > 0).astype(float)

    rows = []
    for grp, idxs in grouped_idx.items():
        grp_fnames = [fnames[i] for i in idxs]
        domain, kind, col = _feature_spec(grp_fnames)

        first_prefix = grp_fnames[0].split("__", 1)[0] if "__" in grp_fnames[0] else ""
        if first_prefix == "cat":
            p = np.clip(baseline[idxs], 0.0, 1.0)
            p_rem = max(0.0, 1.0 - float(p.sum()))
            probs = np.append(p, p_rem) if p_rem > 1e-6 else p
            betas = np.append(coefs[idxs], 0.0) if p_rem > 1e-6 else coefs[idxs]
            probs = probs / probs.sum()
            mean_b = float(np.sum(probs * betas))
            sd = float(np.sqrt(np.sum(probs * (betas - mean_b) ** 2)))
        else:
            var_sum = 0.0
            for i in idxs:
                pref = fnames[i].split("__", 1)[0] if "__" in fnames[i] else ""
                if pref in scaled_prefixes:
                    var_sum += float(coefs[i] ** 2)
                else:
                    p_i = float(np.clip(baseline[i], 0.0, 1.0))
                    var_sum += p_i * (1.0 - p_i) * float(coefs[i] ** 2)
            sd = float(np.sqrt(var_sum))

        if kind == "cat":
            assoc = _weighted_cramers_v(work_df[col], work_df["Elevated_Lead"], work_df["chblweight"])
            signed_r = None
            metric_type = "Cramér's V"
        else:
            r_val = _weighted_pearson_r(work_df[col], work_df["Elevated_Lead"], work_df["chblweight"])
            assoc = abs(r_val)
            signed_r = round(r_val, 4)
            metric_type = "Pearson r"

        spread_pp = _prevalence_spread_pp(work_df[col], work_df["Elevated_Lead"], work_df["chblweight"], kind)

        rows.append({
            "factor": grp,
            "domain": domain,
            "color": DOMAIN_COLORS[domain],
            "is_geographic": domain == "Geography",
            "log_odds_sd": round(sd, 4),
            "odds_per_sd": round(float(np.exp(sd)), 3),
            "data_assoc": round(float(assoc), 4),
            "signed_r": signed_r,
            "metric_type": metric_type,
            "prevalence_spread_pp": spread_pp,
        })

    rows.sort(key=lambda r: r["log_odds_sd"], reverse=True)
    total_sd = sum(r["log_odds_sd"] for r in rows) or 1.0
    home_sd = sum(r["log_odds_sd"] for r in rows if not r["is_geographic"]) or 1.0
    for r in rows:
        r["weight_share_all_pct"] = round(r["log_odds_sd"] / total_sd * 100.0, 1)
        r["weight_share_home_pct"] = (
            0.0 if r["is_geographic"] else round(r["log_odds_sd"] / home_sd * 100.0, 1)
        )

    def _aggregate_domains(subset: list[dict]) -> list[dict]:
        grouped = {}
        for item in subset:
            d = item["domain"]
            entry = grouped.setdefault(d, {"domain": d, "color": item["color"], "count": 0, "sd_sum": 0.0})
            entry["count"] += 1
            entry["sd_sum"] += item["log_odds_sd"]
        denom = sum(v["sd_sum"] for v in grouped.values()) or 1.0
        out = []
        for v in grouped.values():
            out.append({
                "domain": v["domain"],
                "color": v["color"],
                "feature_count": v["count"],
                "share_pct": round(v["sd_sum"] / denom * 100.0, 1),
                "log_odds_sd_sum": round(v["sd_sum"], 4),
            })
        out.sort(key=lambda x: x["share_pct"], reverse=True)
        return out

    domains_all = _aggregate_domains(rows)
    domains_home = _aggregate_domains([r for r in rows if not r["is_geographic"]])
    return rows, domains_all, domains_home


def main():
    df = pd.read_csv(DATA_PATH, dtype={"division_code": str, "district_code": str})
    df["division_code"] = _clean_code(df["division_code"])
    df["district_code"] = _clean_code(df["district_code"])

    bundle = joblib.load(MODEL_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    div_labels = bundle["division_labels"]
    dist_labels = bundle["district_labels"]

    nat_prev = round(_weighted_rate(df["Elevated_Lead"], df["chblweight"]), 2)
    nat_median_bll = round(_weighted_median(df["C_Lead"], df["chblweight"]), 2)

    divisions = []
    for dcode, dname in sorted(div_labels.items(), key=lambda kv: kv[1]):
        sub = df[df["division_code"] == dcode]
        divisions.append({
            "code": dcode,
            "name": dname,
            "n": int(len(sub)),
            "elevated_n": int(sub["Elevated_Lead"].sum()),
            "weighted_pct": round(_weighted_rate(sub["Elevated_Lead"], sub["chblweight"]), 1),
            "median_bll": round(_weighted_median(sub["C_Lead"], sub["chblweight"]), 2),
        })
    divisions.sort(key=lambda x: x["weighted_pct"], reverse=True)

    districts = []
    for dist_code, sub in df.groupby("district_code"):
        div_code = str(sub["division_code"].mode().iloc[0])
        name = dist_labels.get(dist_code, dist_code)
        districts.append({
            "code": dist_code,
            "name": name,
            "division_code": div_code,
            "division_name": div_labels.get(div_code, div_code),
            "is_city_corp": "City Corporation" in name,
            "n": int(len(sub)),
            "elevated_n": int(sub["Elevated_Lead"].sum()),
            "weighted_pct": round(_weighted_rate(sub["Elevated_Lead"], sub["chblweight"]), 1),
            "median_bll": round(_weighted_median(sub["C_Lead"], sub["chblweight"]), 2),
        })
    districts.sort(key=lambda x: x["weighted_pct"], reverse=True)

    features_15, domains_all, domains_home = _build_15_features(bundle, df)
    geo_share = next((d["share_pct"] for d in domains_all if d["domain"] == "Geography"), 0.0)

    risk_tiers = []
    for row in summary.get("oof_risk_tiers", []):
        obs = float(row["observed_weighted_pct"])
        risk_tiers.append({
            **row,
            "lift_vs_national": round(obs / nat_prev, 2) if nat_prev else 1.0,
        })

    payload = {
        "national": {
            "n_children": int(len(df)),
            "elevated_n": int(df["Elevated_Lead"].sum()),
            "weighted_pct_5": nat_prev,
            "median_bll": nat_median_bll,
            "max_district": districts[0],
            "min_district": districts[-1],
            "geographic_ratio": round(districts[0]["weighted_pct"] / max(0.1, districts[-1]["weighted_pct"]), 1),
            "geo_weight_share_pct": geo_share,
            "home_weight_share_pct": round(100.0 - geo_share, 1),
        },
        "divisions": divisions,
        "districts": districts,
        "features_15": features_15,
        "domain_shares_all": domains_all,
        "domain_shares_household": domains_home,
        "risk_tiers": risk_tiers,
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"BUILT {OUT_PATH} | features_15={len(features_15)} | geo_share={geo_share}%")


if __name__ == "__main__":
    main()
