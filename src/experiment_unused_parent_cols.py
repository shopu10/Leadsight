"""Test unused parent-accessible CSV columns vs. baseline on 5-fold PSU-grouped CV."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/processed/LeadSight_Modeling_Dataset.csv", low_memory=False)
y = df["Elevated_Lead"].astype(int).values
w = df["chblweight"].astype(float).values
groups = df["PSU"].values

BASE_COLS = [
    "child_age_months", "mother_education_ord", "sleeping_rooms_capped",
    "pica_freq_ord", "contact_surma_ord", "nearby_battery_any",
    "nearby_lead_count", "contact_battery_any", "contact_lead_count",
    "child_sex", "area_type", "division_code", "district_code",
    "floor_group", "wall_group", "interior_paint", "water_source_group",
]
BEHAVIOR_COLS = ["outdoor_hours", "zero_outdoor_flag", "amulet_mouth_ord"]
GRANULAR_COLS = [
    "nearby_make_battery", "nearby_melt_battery", "nearby_break_battery",
    "nearby_jewelry", "nearby_ewaste", "nearby_auto_repair",
    "contact_make_battery", "contact_melt_battery", "contact_break_battery",
    "contact_jewelry", "contact_ewaste", "contact_auto_repair",
]

FORCE_CAT = {"child_sex", "area_type", "division_code", "district_code", "floor_group", "wall_group", "interior_paint", "water_source_group"}

def eval_cols(cols, label):
    num_cols = [c for c in cols if c not in FORCE_CAT and pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in cols if c not in num_cols]
    gkf = GroupKFold(n_splits=5)
    lr_oof = np.zeros(len(df))
    hgb_oof = np.zeros(len(df))

    for tr, va in gkf.split(df, y, groups):
        X_tr, X_va = df.iloc[tr][cols], df.iloc[va][cols]
        y_tr, w_tr = y[tr], w[tr]

        pre_lr = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ])
        lr = Pipeline([("pre", pre_lr), ("clf", LogisticRegression(max_iter=1000, C=0.5))])
        lr.fit(X_tr, y_tr, clf__sample_weight=w_tr)
        lr_oof[va] = lr.predict_proba(X_va)[:, 1]

        pre_hgb = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ])
        hgb = Pipeline([("pre", pre_hgb), ("clf", HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, random_state=42))])
        hgb.fit(X_tr, y_tr, clf__sample_weight=w_tr)
        hgb_oof[va] = hgb.predict_proba(X_va)[:, 1]

    print(f"[{label:30s}] LR: {roc_auc_score(y, lr_oof, sample_weight=w):.4f} | HGB: {roc_auc_score(y, hgb_oof, sample_weight=w):.4f}")

eval_cols(BASE_COLS, "1. Baseline (Current)")
eval_cols(BASE_COLS + BEHAVIOR_COLS, "2. + Outdoor & Amulet (3)")
eval_cols(BASE_COLS + GRANULAR_COLS, "3. + Granular Workshops (12)")
eval_cols(BASE_COLS + BEHAVIOR_COLS + GRANULAR_COLS, "4. All Parent Columns (+15)")
