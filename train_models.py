import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    "age_years", "sex_encoded", "bmi_kg_m2",
    "systolic_bp_mmHg", "diastolic_bp_mmHg", "resting_heart_rate_bpm",
    "body_temperature_C", "spo2_percent",
    "fasting_glucose_mg_dL", "hba1c_percent",
    "hemoglobin_g_dL", "wbc_10e3_uL", "platelets_10e3_uL", "rbc_10e6_uL", "mcv_fL",
    "total_cholesterol_mg_dL", "ldl_cholesterol_mg_dL", "hdl_cholesterol_mg_dL", "triglycerides_mg_dL",
    "urea_mg_dL", "creatinine_mg_dL", "egfr_mL_min", "sodium_mmol_L", "potassium_mmol_L", "calcium_mg_dL",
    "total_bilirubin_mg_dL", "ast_U_L", "alt_U_L", "alp_U_L",
    "tsh_mIU_L", "free_t4_ng_dL",
    "alcohol_encoded", "activity_encoded", "smoking_encoded"
]

CONDITIONS = [
    ("diabetes_metabolic", "Diabetes / Insulin Resistance"),
    ("dyslipidemia", "Dyslipidemia / Hyperlipidemia"),
    ("hypertension", "Hypertension (Elevated BP)"),
    ("hepatic_strain", "Hepatic Stress / Fatty Liver"),
    ("renal_stress", "Renal Filtration Decline"),
    ("anemia", "Anemia (Hematologic Deficit)"),
    ("thyroid_dysfunction", "Thyroid Dysfunction"),
]


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sex_encoded"] = (out["sex"].astype(str).str.lower() == "male").astype(int)
    alc_map = {"none": 0, "occasional": 1, "regular": 2, "heavy": 3}
    act_map = {"sedentary": 0, "low": 1, "moderate": 2, "active": 3}
    smk_map = {"non-smoker": 0, "former": 1, "smoker": 2}
    out["alcohol_encoded"] = out["alcohol_use"].astype(str).str.lower().map(alc_map).fillna(0)
    out["activity_encoded"] = out["physical_activity"].astype(str).str.lower().map(act_map).fillna(2)
    out["smoking_encoded"] = out["smoking_status"].astype(str).str.lower().map(smk_map).fillna(0)
    return out


def build_training_corpus(healthy_df: pd.DataFrame, n_augmented: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Create balanced multi-label synthetic clinical cohorts anchored on the healthy baseline distribution."""
    rng = np.random.default_rng(seed)
    base = healthy_df.sample(n=n_augmented, replace=True, random_state=seed).reset_index(drop=True)

    for key, _ in CONDITIONS:
        base[key] = 0

    # Inject realistic multi-biomarker clinical phenotypes (including comorbidities)
    for i in range(n_augmented):
        # 35% remain pure healthy baseline (with natural measurement jitter)
        if i < int(n_augmented * 0.35):
            continue

        # Sample 1 to 3 overlapping conditions for realistic multi-morbidity
        k_conds = rng.choice([1, 2, 3], p=[0.55, 0.32, 0.13])
        chosen = rng.choice([c[0] for c in CONDITIONS], size=k_conds, replace=False)

        for cond in chosen:
            base.loc[i, cond] = 1
            if cond == "diabetes_metabolic":
                is_overt = rng.random() > 0.35
                base.loc[i, "fasting_glucose_mg_dL"] = round(rng.uniform(128, 225) if is_overt else rng.uniform(106, 125), 1)
                base.loc[i, "hba1c_percent"] = round(rng.uniform(6.5, 9.8) if is_overt else rng.uniform(5.8, 6.4), 2)
                base.loc[i, "bmi_kg_m2"] = round(rng.uniform(25.5, 35.0), 1)
                base.loc[i, "triglycerides_mg_dL"] = round(rng.uniform(155, 290), 1)
                base.loc[i, "physical_activity"] = rng.choice(["Sedentary", "Low"])

            elif cond == "dyslipidemia":
                base.loc[i, "ldl_cholesterol_mg_dL"] = round(rng.uniform(135, 220), 1)
                base.loc[i, "total_cholesterol_mg_dL"] = round(rng.uniform(208, 310), 1)
                base.loc[i, "triglycerides_mg_dL"] = round(rng.uniform(160, 340), 1)
                base.loc[i, "hdl_cholesterol_mg_dL"] = round(rng.uniform(28, 41), 1)

            elif cond == "hypertension":
                base.loc[i, "systolic_bp_mmHg"] = int(rng.integers(134, 178))
                base.loc[i, "diastolic_bp_mmHg"] = int(rng.integers(86, 112))
                base.loc[i, "resting_heart_rate_bpm"] = int(rng.integers(78, 102))

            elif cond == "hepatic_strain":
                base.loc[i, "alt_U_L"] = int(rng.integers(58, 195))
                base.loc[i, "ast_U_L"] = int(rng.integers(50, 165))
                base.loc[i, "total_bilirubin_mg_dL"] = round(rng.uniform(1.1, 2.8), 2)
                base.loc[i, "alp_U_L"] = int(rng.integers(115, 210))
                base.loc[i, "alcohol_use"] = rng.choice(["Regular", "Heavy", "Occasional"], p=[0.5, 0.25, 0.25])

            elif cond == "renal_stress":
                base.loc[i, "creatinine_mg_dL"] = round(rng.uniform(1.38, 2.9), 2)
                base.loc[i, "egfr_mL_min"] = round(rng.uniform(24, 62), 1)
                base.loc[i, "urea_mg_dL"] = round(rng.uniform(44, 88), 1)
                if rng.random() > 0.55:
                    base.loc[i, "potassium_mmol_L"] = round(rng.uniform(5.1, 5.9), 2)

            elif cond == "anemia":
                is_female = str(base.loc[i, "sex"]).lower() == "female"
                base.loc[i, "hemoglobin_g_dL"] = round(rng.uniform(7.8, 11.4 if is_female else 12.4), 1)
                base.loc[i, "rbc_10e6_uL"] = round(rng.uniform(3.1, 4.1), 2)
                base.loc[i, "mcv_fL"] = round(rng.choice([rng.uniform(66, 79), rng.uniform(100, 114)]), 1)

            elif cond == "thyroid_dysfunction":
                if rng.random() > 0.25:  # Hypothyroid
                    base.loc[i, "tsh_mIU_L"] = round(rng.uniform(5.0, 18.5), 2)
                    base.loc[i, "free_t4_ng_dL"] = round(rng.uniform(0.45, 0.85), 2)
                else:  # Hyperthyroid
                    base.loc[i, "tsh_mIU_L"] = round(rng.uniform(0.05, 0.38), 2)
                    base.loc[i, "free_t4_ng_dL"] = round(rng.uniform(1.85, 3.1), 2)

    return encode_categoricals(base)


def train_and_save():
    healthy_df = pd.read_csv(DATA_DIR / "synthetic_healthy_human_dataset.csv")
    corpus_df = build_training_corpus(healthy_df, n_augmented=3000, seed=42)
    corpus_df.to_csv(DATA_DIR / "synthetic_training_corpus.csv", index=False)

    X = corpus_df[FEATURE_COLS]
    feature_medians = X.median().to_dict()

    metrics_report = {
        "training_samples": len(corpus_df),
        "healthy_baseline_samples": len(healthy_df),
        "feature_count": len(FEATURE_COLS),
        "algorithm": "RandomForestClassifier (200 Trees, Balanced Class Weights)",
        "models": {}
    }

    trained_models = {}
    for cond_key, cond_label in CONDITIONS:
        y = corpus_df[cond_key]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]

        importances = sorted(
            zip(FEATURE_COLS, clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True
        )[:5]

        metrics_report["models"][cond_key] = {
            "label": cond_label,
            "accuracy": round(float(accuracy_score(y_test, preds)) * 100, 2),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)) * 100, 2),
            "f1_score": round(float(f1_score(y_test, preds, zero_division=0)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "top_features": [{"feature": f, "importance": round(float(imp), 4)} for f, imp in importances]
        }
        trained_models[cond_key] = clf

    # Verify healthy false-positive rate on original 500 healthy baseline rows
    X_healthy = encode_categoricals(healthy_df)[FEATURE_COLS]
    any_flag = np.zeros(len(X_healthy), dtype=bool)
    for cond_key, clf in trained_models.items():
        any_flag |= (clf.predict_proba(X_healthy)[:, 1] >= 0.55)
    metrics_report["healthy_cohort_specificity"] = round(float((~any_flag).mean()) * 100, 2)

    joblib.dump(
        {"models": trained_models, "feature_cols": FEATURE_COLS, "medians": feature_medians},
        MODELS_DIR / "asha_clinical_models.joblib"
    )
    with open(MODELS_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics_report, f, indent=2)

    print("Training complete! Metrics summary:")
    print(json.dumps(metrics_report, indent=2))


if __name__ == "__main__":
    train_and_save()
