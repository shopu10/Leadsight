"""Test interaction & composite feature engineering vs. baseline on 5-fold PSU-grouped CV."""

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

BASE_NUM = [
    "child_age_months", "mother_education_ord", "sleeping_rooms_capped",
    "pica_freq_ord", "contact_surma_ord", "nearby_battery_any",
    "nearby_lead_count", "contact_battery_any", "contact_lead_count",
]
BASE_CAT = [
    "child_sex", "area_type", "division_code", "district_code",
    "floor_group", "wall_group", "interior_paint", "water_source_group",
]

# --- Feature Engineering (Combining Existing Parent Features) ---
df_eng = df.copy()
df_eng["total_lead_pathway_count"] = df_eng["nearby_lead_count"].fillna(0) + df_eng["contact_lead_count"].fillna(0)
df_eng["any_battery_exposure"] = ((df_eng["nearby_battery_any"].fillna(0) > 0) | (df_eng["contact_battery_any"].fillna(0) > 0)).astype(int)
df_eng["pica_x_battery"] = df_eng["pica_freq_ord"].fillna(0) * df_eng["any_battery_exposure"]
df_eng["pica_x_age"] = df_eng["pica_freq_ord"].fillna(0) * df_eng["child_age_months"].fillna(0)
df_eng["crowding_x_edu"] = df_eng["sleeping_rooms_capped"].fillna(1) * (df_eng["mother_education_ord"].fillna(0) + 1)
df_eng["district_x_area"] = df_eng["district_code"].astype(str) + "_" + df_eng["area_type"].astype(str)

ENG_NUM = BASE_NUM + ["total_lead_pathway_count", "any_battery_exposure", "pica_x_battery", "pica_x_age", "crowding_x_edu"]
ENG_CAT = BASE_CAT + ["district_x_area"]

def eval_feature_set(data, num_cols, cat_cols, label):
    gkf = GroupKFold(n_splits=5)
    lr_oof = np.zeros(len(data))
    hgb_oof = np.zeros(len(data))

    for tr, va in gkf.split(data, y, groups):
        X_tr, X_va = data.iloc[tr][num_cols + cat_cols], data.iloc[va][num_cols + cat_cols]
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

    print(f"[{label}] Weighted ROC-AUC -> LR: {roc_auc_score(y, lr_oof, sample_weight=w):.4f} | HGB: {roc_auc_score(y, hgb_oof, sample_weight=w):.4f}")

eval_feature_set(df, BASE_NUM, BASE_CAT, "Baseline")
eval_feature_set(df_eng, ENG_NUM, ENG_CAT, "Engineered (+6 interactions)")
