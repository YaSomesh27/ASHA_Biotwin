import json
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Clinical & Lal-PathLabs-aligned reference intervals (used alongside synthetic cohort z-scores)
BIOMARKER_META = {
    "bmi_kg_m2": {"label": "BMI", "unit": "kg/m²", "category": "Metabolic & Glucose", "ref_male": (18.5, 24.9), "ref_female": (18.5, 24.9)},
    "systolic_bp_mmHg": {"label": "Systolic Blood Pressure", "unit": "mmHg", "category": "Cardiovascular & Lipids", "ref_male": (90.0, 129.0), "ref_female": (90.0, 129.0)},
    "diastolic_bp_mmHg": {"label": "Diastolic Blood Pressure", "unit": "mmHg", "category": "Cardiovascular & Lipids", "ref_male": (60.0, 84.0), "ref_female": (60.0, 84.0)},
    "resting_heart_rate_bpm": {"label": "Resting Heart Rate", "unit": "bpm", "category": "Cardiovascular & Lipids", "ref_male": (60.0, 100.0), "ref_female": (60.0, 100.0)},
    "body_temperature_C": {"label": "Body Temperature", "unit": "°C", "category": "Blood & Oxygen (CBC)", "ref_male": (36.1, 37.4), "ref_female": (36.1, 37.4)},
    "spo2_percent": {"label": "SpO2 Oxygen Saturation", "unit": "%", "category": "Blood & Oxygen (CBC)", "ref_male": (95.0, 100.0), "ref_female": (95.0, 100.0)},
    "fasting_glucose_mg_dL": {"label": "Fasting Blood Glucose", "unit": "mg/dL", "category": "Metabolic & Glucose", "ref_male": (70.0, 99.0), "ref_female": (70.0, 99.0)},
    "hba1c_percent": {"label": "HbA1c", "unit": "%", "category": "Metabolic & Glucose", "ref_male": (4.0, 5.6), "ref_female": (4.0, 5.6)},
    # CBC Panel (Lal PathLabs aligned)
    "hemoglobin_g_dL": {"label": "Hemoglobin", "unit": "g/dL", "category": "Blood & Oxygen (CBC)", "ref_male": (13.0, 17.0), "ref_female": (12.0, 15.5)},
    "pcv_percent": {"label": "Packed Cell Volume (PCV)", "unit": "%", "category": "Blood & Oxygen (CBC)", "ref_male": (40.0, 50.0), "ref_female": (36.0, 46.0)},
    "rbc_10e6_uL": {"label": "RBC Count", "unit": "mill/mm³", "category": "Blood & Oxygen (CBC)", "ref_male": (4.5, 5.5), "ref_female": (3.8, 4.8)},
    "mcv_fL": {"label": "Mean Corpuscular Volume (MCV)", "unit": "fL", "category": "Blood & Oxygen (CBC)", "ref_male": (80.0, 100.0), "ref_female": (80.0, 100.0)},
    "mch_pg": {"label": "MCH", "unit": "pg", "category": "Blood & Oxygen (CBC)", "ref_male": (27.0, 32.0), "ref_female": (27.0, 32.0)},
    "mchc_g_dL": {"label": "MCHC", "unit": "g/dL", "category": "Blood & Oxygen (CBC)", "ref_male": (32.0, 35.0), "ref_female": (32.0, 35.0)},
    "rdw_percent": {"label": "RDW", "unit": "%", "category": "Blood & Oxygen (CBC)", "ref_male": (11.5, 14.5), "ref_female": (11.5, 14.5)},
    "wbc_10e3_uL": {"label": "Total Leukocyte Count (TLC)", "unit": "thou/mm³", "category": "Blood & Oxygen (CBC)", "ref_male": (4.0, 10.0), "ref_female": (4.0, 10.0)},
    "eosinophils_percent": {"label": "Eosinophils (%)", "unit": "%", "category": "Blood & Oxygen (CBC)", "ref_male": (1.0, 6.0), "ref_female": (1.0, 6.0)},
    "abs_eosinophils_thou_uL": {"label": "Absolute Eosinophils", "unit": "thou/mm³", "category": "Blood & Oxygen (CBC)", "ref_male": (0.02, 0.50), "ref_female": (0.02, 0.50)},
    "platelets_10e3_uL": {"label": "Platelet Count", "unit": "thou/mm³", "category": "Blood & Oxygen (CBC)", "ref_male": (150.0, 450.0), "ref_female": (150.0, 450.0)},
    "mpv_fL": {"label": "Mean Platelet Volume (MPV)", "unit": "fL", "category": "Blood & Oxygen (CBC)", "ref_male": (6.5, 12.0), "ref_female": (6.5, 12.0)},
    # Lipid Panel
    "total_cholesterol_mg_dL": {"label": "Total Cholesterol", "unit": "mg/dL", "category": "Cardiovascular & Lipids", "ref_male": (0.0, 200.0), "ref_female": (0.0, 200.0)},
    "ldl_cholesterol_mg_dL": {"label": "LDL Cholesterol", "unit": "mg/dL", "category": "Cardiovascular & Lipids", "ref_male": (0.0, 100.0), "ref_female": (0.0, 100.0)},
    "hdl_cholesterol_mg_dL": {"label": "HDL Cholesterol", "unit": "mg/dL", "category": "Cardiovascular & Lipids", "ref_male": (40.0, 90.0), "ref_female": (46.0, 95.0)},
    "triglycerides_mg_dL": {"label": "Triglycerides", "unit": "mg/dL", "category": "Cardiovascular & Lipids", "ref_male": (0.0, 150.0), "ref_female": (0.0, 150.0)},
    # Kidney Panel
    "urea_mg_dL": {"label": "Blood Urea", "unit": "mg/dL", "category": "Kidney & Electrolytes", "ref_male": (15.0, 40.0), "ref_female": (15.0, 40.0)},
    "creatinine_mg_dL": {"label": "Serum Creatinine", "unit": "mg/dL", "category": "Kidney & Electrolytes", "ref_male": (0.7, 1.3), "ref_female": (0.55, 1.1)},
    "egfr_mL_min": {"label": "eGFR", "unit": "mL/min/1.73m²", "category": "Kidney & Electrolytes", "ref_male": (60.0, 130.0), "ref_female": (60.0, 130.0)},
    "potassium_mmol_L": {"label": "Potassium (K+)", "unit": "mmol/L", "category": "Kidney & Electrolytes", "ref_male": (3.5, 5.1), "ref_female": (3.5, 5.1)},
    # Liver Function (Lal PathLabs LFT aligned)
    "ast_U_L": {"label": "AST (SGOT)", "unit": "U/L", "category": "Liver (Hepatic)", "ref_male": (0.0, 40.0), "ref_female": (0.0, 35.0)},
    "alt_U_L": {"label": "ALT (SGPT)", "unit": "U/L", "category": "Liver (Hepatic)", "ref_male": (0.0, 41.0), "ref_female": (0.0, 33.0)},
    "ast_alt_ratio": {"label": "AST:ALT Ratio", "unit": "ratio", "category": "Liver (Hepatic)", "ref_male": (0.0, 1.0), "ref_female": (0.0, 1.0)},
    "ggtp_U_L": {"label": "GGTP", "unit": "U/L", "category": "Liver (Hepatic)", "ref_male": (0.0, 71.0), "ref_female": (0.0, 42.0)},
    "alp_U_L": {"label": "Alkaline Phosphatase (ALP)", "unit": "U/L", "category": "Liver (Hepatic)", "ref_male": (30.0, 128.0), "ref_female": (30.0, 128.0)},
    "total_bilirubin_mg_dL": {"label": "Total Bilirubin", "unit": "mg/dL", "category": "Liver (Hepatic)", "ref_male": (0.1, 1.1), "ref_female": (0.1, 1.1)},
    "direct_bilirubin_mg_dL": {"label": "Direct Bilirubin", "unit": "mg/dL", "category": "Liver (Hepatic)", "ref_male": (0.0, 0.20), "ref_female": (0.0, 0.20)},
    "indirect_bilirubin_mg_dL": {"label": "Indirect Bilirubin", "unit": "mg/dL", "category": "Liver (Hepatic)", "ref_female": (0.0, 1.1), "ref_male": (0.0, 1.1)},
    "total_protein_g_dL": {"label": "Total Protein", "unit": "g/dL", "category": "Liver (Hepatic)", "ref_male": (6.4, 8.3), "ref_female": (6.4, 8.3)},
    "albumin_g_dL": {"label": "Albumin", "unit": "g/dL", "category": "Liver (Hepatic)", "ref_male": (3.97, 4.94), "ref_female": (3.5, 5.0)},
    # Thyroid
    "tsh_mIU_L": {"label": "TSH", "unit": "mIU/L", "category": "Thyroid & Endocrine", "ref_male": (0.4, 4.5), "ref_female": (0.4, 4.5)},
    "free_t4_ng_dL": {"label": "Free T4", "unit": "ng/dL", "category": "Thyroid & Endocrine", "ref_male": (0.8, 1.9), "ref_female": (0.8, 1.9)},
}


class AshaClinicalEngine:
    def __init__(self):
        self.healthy_df = pd.read_csv(DATA_DIR / "synthetic_healthy_human_dataset.csv")
        self.dictionary_df = pd.read_csv(DATA_DIR / "synthetic_healthy_human_dataset_data_dictionary.csv")
        with open(DATA_DIR / "medicines_db.json", "r") as f:
            self.medicines = json.load(f)

        artifact_path = MODELS_DIR / "asha_clinical_models.joblib"
        if not artifact_path.exists():
            from train_models import train_and_save
            train_and_save()

        bundle = joblib.load(artifact_path)
        self.ml_models = bundle["models"]
        self.feature_cols = bundle["feature_cols"]
        self.feature_medians = bundle["medians"]

        with open(MODELS_DIR / "model_metrics.json", "r") as f:
            self.model_metrics = json.load(f)

    def get_reference_ranges(self, sex: str = "Male") -> dict:
        is_female = str(sex).lower() == "female"
        subset = self.healthy_df[self.healthy_df["sex"].str.lower() == sex.lower()]
        if subset.empty:
            subset = self.healthy_df

        ranges = {}
        for col, meta in BIOMARKER_META.items():
            ref_low, ref_high = meta["ref_female"] if is_female else meta["ref_male"]
            if col in subset.columns:
                series = pd.to_numeric(subset[col], errors="coerce").dropna()
                mean_val = float(series.mean())
                std_val = float(series.std()) if float(series.std()) > 0 else 1.0
            else:
                mean_val = (ref_low + ref_high) / 2.0
                std_val = max((ref_high - ref_low) / 4.0, 0.1)

            ranges[col] = {
                "label": meta["label"],
                "unit": meta["unit"],
                "category": meta["category"],
                "mean": round(mean_val, 2),
                "std": round(std_val, 2),
                "healthy_min": ref_low,
                "healthy_max": ref_high,
            }
        return ranges

    def _build_feature_vector(self, patient_data: dict) -> pd.DataFrame:
        row = dict(self.feature_medians)
        for k, v in patient_data.items():
            if k in row and v not in (None, ""):
                try:
                    row[k] = float(v)
                except (ValueError, TypeError):
                    pass

        sex_str = str(patient_data.get("sex", "Male")).lower()
        row["sex_encoded"] = 1 if sex_str == "male" else 0

        alc_map = {"none": 0, "occasional": 1, "regular": 2, "heavy": 3}
        act_map = {"sedentary": 0, "low": 1, "moderate": 2, "active": 3}
        smk_map = {"non-smoker": 0, "former": 1, "smoker": 2}
        row["alcohol_encoded"] = alc_map.get(str(patient_data.get("alcohol_use", "None")).lower(), 0)
        row["activity_encoded"] = act_map.get(str(patient_data.get("physical_activity", "Moderate")).lower(), 2)
        row["smoking_encoded"] = smk_map.get(str(patient_data.get("smoking_status", "Non-smoker")).lower(), 0)

        return pd.DataFrame([row])[self.feature_cols]

    def predict_ml_probabilities(self, patient_data: dict) -> dict:
        X_vec = self._build_feature_vector(patient_data)
        probs = {}
        for cond_key, clf in self.ml_models.items():
            p = float(clf.predict_proba(X_vec)[0, 1])
            probs[cond_key] = round(p * 100, 1)
        return probs

    def analyze_report(self, patient_data: dict) -> dict:
        sex = str(patient_data.get("sex", "Male"))
        age = int(patient_data.get("age_years", 30))
        symptoms = str(patient_data.get("symptom_screen", "None"))
        lifestyle = {
            "smoking_status": patient_data.get("smoking_status", "Non-smoker"),
            "alcohol_use": patient_data.get("alcohol_use", "None"),
            "physical_activity": patient_data.get("physical_activity", "Moderate"),
        }

        if "bmi_kg_m2" not in patient_data and "height_cm" in patient_data and "weight_kg" in patient_data:
            h_m = float(patient_data["height_cm"]) / 100.0
            if h_m > 0:
                patient_data["bmi_kg_m2"] = round(float(patient_data["weight_kg"]) / (h_m ** 2), 1)

        ref_ranges = self.get_reference_ranges(sex)
        biomarker_results = []
        abnormal_map = {}
        minor_alerts = []

        for col, ref in ref_ranges.items():
            if col not in patient_data or patient_data[col] is None or patient_data[col] == "":
                continue
            try:
                val = float(patient_data[col])
            except (ValueError, TypeError):
                continue

            z_score = round((val - ref["mean"]) / ref["std"], 2)
            status = "NORMAL"
            severity = "Optimal"

            if val < ref["healthy_min"]:
                status = "LOW"
                severity = "Low vs Ref"
                abnormal_map[col] = {"status": "LOW", "value": val, "z": z_score, "label": ref["label"], "unit": ref["unit"], "ref_min": ref["healthy_min"], "ref_max": ref["healthy_max"]}
            elif val > ref["healthy_max"]:
                status = "HIGH"
                severity = "High vs Ref"
                abnormal_map[col] = {"status": "HIGH", "value": val, "z": z_score, "label": ref["label"], "unit": ref["unit"], "ref_min": ref["healthy_min"], "ref_max": ref["healthy_max"]}

            biomarker_results.append({
                "key": col,
                "label": ref["label"],
                "category": ref["category"],
                "value": val,
                "unit": ref["unit"],
                "healthy_min": ref["healthy_min"],
                "healthy_max": ref["healthy_max"],
                "cohort_mean": ref["mean"],
                "z_score": z_score,
                "status": status,
                "severity": severity,
            })

        # Build explicit minor/borderline lab finding list (like Direct Bilirubin 0.29, Eosinophils 9.30%, MPV 12.50)
        for col, info in abnormal_map.items():
            note = self._explain_minor_marker(col, info["value"], info["status"], info["ref_min"], info["ref_max"])
            minor_alerts.append({
                "key": col,
                "marker": info["label"],
                "value": f"{info['value']} {info['unit']}",
                "ref_range": f"{info['ref_min']} – {info['ref_max']} {info['unit']}",
                "status": info["status"],
                "note": note,
            })

        ml_probs = self.predict_ml_probabilities(patient_data)
        diseases = self._diagnose_diseases(patient_data, abnormal_map, ml_probs, lifestyle, symptoms)
        auto_prescription = self._generate_auto_prescription(diseases, patient_data)
        evaluated_keys = {b["key"] for b in biomarker_results}
        organ_scores = self._compute_organ_scores(abnormal_map, ml_probs, evaluated_keys)

        # Calibrated Wellness Index: reflects both ML disease risk and minor out-of-range lab markers
        active_risks = [p for p in ml_probs.values() if p >= 55.0]
        minor_penalty = min(len(minor_alerts) * 3.0, 12.0)
        if not active_risks and diseases[0]["disease_code"] == "HEALTHY":
            wellness_score = max(78, min(100, round(100 - minor_penalty)))
        else:
            avg_organ = sum(v["score"] for v in organ_scores.values() if v["tested_count"] > 0) / max(
                sum(1 for v in organ_scores.values() if v["tested_count"] > 0), 1
            )
            wellness_score = max(14, min(84, round(avg_organ - len(active_risks) * 4)))

        if diseases and diseases[0]["disease_code"] != "HEALTHY":
            disease_names = [d["disease_name"] for d in diseases]
            if len(disease_names) == 1:
                headline_summary = f"Diagnostic & ML Summary: {disease_names[0]} ({diseases[0]['ml_probability']}% model risk)."
            else:
                joined = ", ".join(disease_names[:-1]) + f" and {disease_names[-1]}"
                headline_summary = f"Diagnostic & ML Summary: {len(disease_names)} active conditions — {joined}."
        elif minor_alerts:
            alert_names = ", ".join(m["marker"] for m in minor_alerts[:3])
            headline_summary = f"No major disease pattern detected, but {len(minor_alerts)} lab marker(s) are outside reference range ({alert_names})."
        else:
            headline_summary = "All evaluated biomarkers and all 7 trained clinical classifiers are within healthy reference limits."

        return {
            "patient_summary": {
                "age_years": age,
                "sex": sex,
                "symptoms": symptoms,
                "lifestyle": lifestyle,
                "wellness_score": wellness_score,
                "total_markers_evaluated": len(biomarker_results),
                "abnormal_count": len(abnormal_map),
                "headline_summary": headline_summary,
            },
            "minor_lab_alerts": minor_alerts,
            "ml_risk_probabilities": ml_probs,
            "organ_health": organ_scores,
            "diagnosed_diseases": diseases,
            "auto_prescription": auto_prescription,
            "biomarkers": biomarker_results,
        }

    def _explain_minor_marker(self, col: str, val: float, status: str, low: float, high: float) -> str:
        explanations = {
            "direct_bilirubin_mg_dL": "Mildly above lab reference (<0.20 mg/dL) while total bilirubin and AST/ALT stay normal; often benign/transient, worth correlating clinically.",
            "eosinophils_percent": "Elevated eosinophil percentage above reference interval; commonly associated with allergic sensitivity, mild airway/skin allergy, or parasitic exposure.",
            "abs_eosinophils_thou_uL": "Absolute eosinophil count slightly above reference range; clinically correlate for allergies, atopy, or mild inflammatory/parasitic triggers.",
            "mpv_fL": "Slightly elevated Mean Platelet Volume with normal platelet count; often reflects younger/larger platelets in circulation.",
        }
        return explanations.get(col, f"{status} relative to lab reference interval ({low} – {high}).")

    def _compute_organ_scores(self, abnormal: dict, ml_probs: dict, evaluated_keys: set) -> dict:
        systems = {
            "Metabolic & Glucose": (["fasting_glucose_mg_dL", "hba1c_percent", "bmi_kg_m2"], ml_probs.get("diabetes_metabolic", 0)),
            "Cardiovascular & Lipids": (["systolic_bp_mmHg", "diastolic_bp_mmHg", "ldl_cholesterol_mg_dL", "triglycerides_mg_dL", "total_cholesterol_mg_dL", "hdl_cholesterol_mg_dL"], max(ml_probs.get("dyslipidemia", 0), ml_probs.get("hypertension", 0))),
            "Liver (Hepatic)": (["alt_U_L", "ast_U_L", "total_bilirubin_mg_dL", "direct_bilirubin_mg_dL", "alp_U_L", "ggtp_U_L"], ml_probs.get("hepatic_strain", 0)),
            "Kidney & Electrolytes": (["creatinine_mg_dL", "egfr_mL_min", "urea_mg_dL", "potassium_mmol_L"], ml_probs.get("renal_stress", 0)),
            "Blood & Oxygen (CBC)": (["hemoglobin_g_dL", "rbc_10e6_uL", "wbc_10e3_uL", "eosinophils_percent", "abs_eosinophils_thou_uL", "mpv_fL", "mcv_fL"], ml_probs.get("anemia", 0)),
            "Thyroid & Endocrine": (["tsh_mIU_L", "free_t4_ng_dL"], ml_probs.get("thyroid_dysfunction", 0)),
        }
        result = {}
        for sys_name, (keys, risk_pct) in systems.items():
            tested = [k for k in keys if k in evaluated_keys]
            abn_in_sys = [k for k in tested if k in abnormal]
            if not tested:
                result[sys_name] = {"score": 95, "status": "Not Tested in Report", "ml_risk_pct": risk_pct, "tested_count": 0}
                continue

            if risk_pct < 55.0:
                # Deduct 4 pts per minor out-of-range marker in this system so subtle lab flags remain visible
                score = max(80, min(100, round(100 - len(abn_in_sys) * 4.5)))
                status = "Optimal" if score >= 92 else "Minor Flag"
            else:
                z_pen = sum(min(abs(abnormal[k]["z"]) * 4.5, 35) for k in abn_in_sys)
                score = max(18, min(72, round(100 - (risk_pct * 0.45 + z_pen * 0.45))))
                status = "Attention Needed" if score >= 58 else "High Strain"

            result[sys_name] = {"score": score, "status": status, "ml_risk_pct": risk_pct, "tested_count": len(tested)}
        return result

    def _diagnose_diseases(self, patient: dict, abnormal: dict, ml_probs: dict, lifestyle: dict, symptoms: str) -> list:
        diseases = []
        THRESHOLD = 55.0

        if ml_probs.get("diabetes_metabolic", 0) >= THRESHOLD:
            gluc = patient.get("fasting_glucose_mg_dL")
            hba1c = patient.get("hba1c_percent")
            bmi = patient.get("bmi_kg_m2")
            tg = patient.get("triglycerides_mg_dL")
            is_dm = (gluc is not None and float(gluc) >= 126) or (hba1c is not None and float(hba1c) >= 6.5)
            d_name = "Type 2 Diabetes Mellitus" if is_dm else "Prediabetes / Insulin Resistance"
            evidence = [f"{abnormal[k]['label']}: {abnormal[k]['value']} {abnormal[k]['unit']} (HIGH)"
                        for k in ["fasting_glucose_mg_dL", "hba1c_percent"] if k in abnormal]
            if not evidence:
                evidence = [f"Fasting Glucose: {gluc} mg/dL, HbA1c: {hba1c}%"]

            reasons = []
            if bmi and float(bmi) >= 25:
                reasons.append(f"Elevated BMI ({bmi} kg/m²) promotes visceral adipose free fatty acids that blunt insulin receptor signaling.")
            if tg and float(tg) > 150:
                reasons.append(f"Elevated triglycerides ({tg} mg/dL) reflect hepatic insulin resistance and high glycemic carbohydrate intake.")
            if lifestyle.get("physical_activity") in ["Sedentary", "Low"]:
                reasons.append("Sedentary daily activity reduces skeletal muscle GLUT4 glucose uptake.")
            if not reasons:
                reasons.append("High dietary glycemic load, genetic insulin resistance, or elevated stress cortisol.")

            diseases.append({
                "disease_code": "E11" if is_dm else "R73.03",
                "disease_name": d_name,
                "ml_probability": ml_probs["diabetes_metabolic"],
                "severity": "High Severity" if is_dm else "Moderate Severity",
                "evidence_markers": evidence,
                "clinical_explanation": f"You have {d_name} (ML Risk Score: {ml_probs['diabetes_metabolic']}%). Cells are resisting insulin, leaving excess glucose in circulation.",
                "primary_root_causes": reasons,
                "candidate_medicines": ["Metformin", "Sitagliptin", "Dapagliflozin", "Glimepiride"],
                "lifestyle_protocol": "Cut refined sugars, walk 20 mins after meals, and target 150 mins/week aerobic + resistance activity."
            })

        if ml_probs.get("dyslipidemia", 0) >= THRESHOLD:
            high_ldl = "ldl_cholesterol_mg_dL" in abnormal
            high_tg = "triglycerides_mg_dL" in abnormal
            d_name = "Mixed Hyperlipidemia" if (high_ldl and high_tg) else ("Hypertriglyceridemia" if high_tg else "Hypercholesterolemia / Dyslipidemia")
            evidence = [f"{abnormal[k]['label']}: {abnormal[k]['value']} {abnormal[k]['unit']} ({abnormal[k]['status']})"
                        for k in ["total_cholesterol_mg_dL", "ldl_cholesterol_mg_dL", "hdl_cholesterol_mg_dL", "triglycerides_mg_dL"] if k in abnormal]
            reasons = []
            bmi = patient.get("bmi_kg_m2")
            if bmi and float(bmi) >= 25:
                reasons.append(f"Elevated BMI ({bmi} kg/m²) stimulates hepatic VLDL and LDL synthesis.")
            if lifestyle.get("alcohol_use") in ["Regular", "Heavy"]:
                reasons.append("Regular alcohol intake directly elevates liver triglyceride output.")
            if not reasons:
                reasons.append("High dietary saturated/trans fats, low soluble fiber, or familial lipid clearance traits.")

            diseases.append({
                "disease_code": "E78.2" if "Mixed" in d_name else "E78.0",
                "disease_name": d_name,
                "ml_probability": ml_probs["dyslipidemia"],
                "severity": "Moderate-High Severity",
                "evidence_markers": evidence,
                "clinical_explanation": f"You have {d_name} (ML Risk Score: {ml_probs['dyslipidemia']}%). Excess atherogenic lipids increase arterial plaque risk.",
                "primary_root_causes": reasons,
                "candidate_medicines": ["Atorvastatin", "Rosuvastatin", "Ezetimibe", "Fenofibrate"],
                "lifestyle_protocol": "Replace saturated fats with omega-3s/nuts, increase soluble fiber, and maintain daily cardio."
            })

        if ml_probs.get("hypertension", 0) >= THRESHOLD:
            sbp_val = float(patient.get("systolic_bp_mmHg", 120))
            dbp_val = float(patient.get("diastolic_bp_mmHg", 80))
            stage = "Stage 2 Hypertension" if (sbp_val >= 140 or dbp_val >= 90) else "Stage 1 Hypertension"
            diseases.append({
                "disease_code": "I10",
                "disease_name": f"Hypertension ({stage})",
                "ml_probability": ml_probs["hypertension"],
                "severity": "High Severity" if "Stage 2" in stage else "Moderate Severity",
                "evidence_markers": [f"Blood Pressure: {int(sbp_val)}/{int(dbp_val)} mmHg (Elevated)"],
                "clinical_explanation": f"You have {stage} (ML Risk Score: {ml_probs['hypertension']}%). Arterial pressure is sustained above healthy baseline.",
                "primary_root_causes": [
                    "High dietary sodium causing intravascular fluid retention.",
                    "Elevated peripheral vascular resistance from stress, sleep deficit, or arterial stiffness."
                ],
                "candidate_medicines": ["Telmisartan", "Amlodipine", "Losartan", "Hydrochlorothiazide"],
                "lifestyle_protocol": "Reduce sodium under 2g/day, boost potassium-rich foods, and track resting BP daily."
            })

        if ml_probs.get("hepatic_strain", 0) >= THRESHOLD:
            evidence = [f"{abnormal[k]['label']}: {abnormal[k]['value']} {abnormal[k]['unit']} (HIGH)"
                        for k in ["alt_U_L", "ast_U_L", "total_bilirubin_mg_dL", "alp_U_L"] if k in abnormal]
            reasons = []
            if lifestyle.get("alcohol_use") in ["Regular", "Heavy", "Occasional"]:
                reasons.append(f"Alcohol consumption ({lifestyle.get('alcohol_use')}) induces hepatocellular oxidative stress.")
            reasons.append("Metabolic steatotic liver pattern (fatty liver) or hepatotoxic medication/supplement load.")
            diseases.append({
                "disease_code": "K76.0",
                "disease_name": "Hepatic Enzyme Elevation / Fatty Liver",
                "ml_probability": ml_probs["hepatic_strain"],
                "severity": "High Severity" if float(patient.get("alt_U_L", 0)) > 110 else "Moderate Severity",
                "evidence_markers": evidence,
                "clinical_explanation": f"You have Hepatic Enzyme Elevation / Fatty Liver stress (ML Risk Score: {ml_probs['hepatic_strain']}%). Liver cells are releasing transaminases into blood.",
                "primary_root_causes": reasons,
                "candidate_medicines": ["Ursodeoxycholic Acid (UDCA)", "Silymarin"],
                "lifestyle_protocol": "Avoid alcohol completely and avoid liver-metabolized drugs (Statins/Paracetamol) unless cleared."
            })

        if ml_probs.get("renal_stress", 0) >= THRESHOLD:
            evidence = [f"{abnormal[k]['label']}: {abnormal[k]['value']} {abnormal[k]['unit']} ({abnormal[k]['status']})"
                        for k in ["creatinine_mg_dL", "egfr_mL_min", "urea_mg_dL", "potassium_mmol_L"] if k in abnormal]
            diseases.append({
                "disease_code": "N18.9",
                "disease_name": "Renal Filtration Decline / Kidney Stress",
                "ml_probability": ml_probs["renal_stress"],
                "severity": "High Severity" if float(patient.get("egfr_mL_min", 90)) < 60 else "Moderate Severity",
                "evidence_markers": evidence,
                "clinical_explanation": f"You have Renal Filtration Decline (ML Risk Score: {ml_probs['renal_stress']}%). Glomerular filtration is reduced compared to healthy baseline.",
                "primary_root_causes": [
                    "Reduced glomerular filtration efficiency from dehydration, hypertension, or microvascular nephron strain.",
                    "Potential nephrotoxic stress from NSAID painkillers (Ibuprofen/Diclofenac)."
                ],
                "candidate_medicines": ["Dapagliflozin", "Telmisartan"],
                "lifestyle_protocol": "Strictly avoid NSAID painkillers, stay hydrated, and monitor potassium & creatinine."
            })

        if ml_probs.get("anemia", 0) >= THRESHOLD:
            mcv = float(patient.get("mcv_fL", 88))
            is_macro = mcv > 98
            d_name = "Megaloblastic / Macrocytic Anemia" if is_macro else "Iron-Deficiency / Microcytic Anemia"
            evidence = [f"{abnormal[k]['label']}: {abnormal[k]['value']} {abnormal[k]['unit']} ({abnormal[k]['status']})"
                        for k in ["hemoglobin_g_dL", "rbc_10e6_uL", "mcv_fL"] if k in abnormal]
            diseases.append({
                "disease_code": "D51.9" if is_macro else "D50.9",
                "disease_name": d_name,
                "ml_probability": ml_probs["anemia"],
                "severity": "High Severity" if float(patient.get("hemoglobin_g_dL", 13)) < 10.0 else "Moderate Severity",
                "evidence_markers": evidence,
                "clinical_explanation": f"You have {d_name} (ML Risk Score: {ml_probs['anemia']}%). Reduced hemoglobin limits tissue oxygen delivery.",
                "primary_root_causes": [
                    "Vitamin B12 or Folate deficiency impairing red blood cell maturation." if is_macro else
                    "Depleted iron stores, poor dietary iron absorption, or chronic occult blood loss."
                ],
                "candidate_medicines": ["Methylcobalamin (Vitamin B12)", "Folic Acid"] if is_macro else ["Ferrous Sulfate"],
                "lifestyle_protocol": "Take iron with Vitamin C and separate from tea/coffee by at least 1 hour."
            })

        if ml_probs.get("thyroid_dysfunction", 0) >= THRESHOLD:
            is_hypo = float(patient.get("tsh_mIU_L", 2.0)) > 4.2
            d_name = "Primary Hypothyroidism" if is_hypo else "Hyperthyroidism / Thyrotoxicosis"
            diseases.append({
                "disease_code": "E03.9" if is_hypo else "E05.9",
                "disease_name": d_name,
                "ml_probability": ml_probs["thyroid_dysfunction"],
                "severity": "Moderate Severity",
                "evidence_markers": [f"TSH: {patient.get('tsh_mIU_L')} mIU/L"],
                "clinical_explanation": f"You have {d_name} (ML Risk Score: {ml_probs['thyroid_dysfunction']}%). Thyroid hormone regulation is outside normal homeostasis.",
                "primary_root_causes": ["Autoimmune thyroiditis (Hashimoto's/Graves'), iodine/selenium imbalance, or pituitary-thyroid dysregulation."],
                "candidate_medicines": ["Levothyroxine"] if is_hypo else ["Carbimazole"],
                "lifestyle_protocol": "Take thyroid hormone on an empty stomach 45 mins before breakfast."
            })

        if not diseases:
            diseases.append({
                "disease_code": "HEALTHY",
                "disease_name": "Healthy Baseline Profile (No Major Disease Detected)",
                "ml_probability": round(100 - max(ml_probs.values(), default=0), 1),
                "severity": "Optimal",
                "evidence_markers": ["All 7 trained clinical classifiers below risk threshold"],
                "clinical_explanation": "No major metabolic, hepatic, renal, cardiac, hematologic, or thyroid disease pattern was predicted by the ML models.",
                "primary_root_causes": ["Balanced major organ homeostasis; review any minor borderline lab alerts below with a physician."],
                "candidate_medicines": [],
                "lifestyle_protocol": "Maintain balanced nutrition, regular physical activity, and physician review of any borderline lab markers."
            })

        return diseases

    def _generate_auto_prescription(self, diseases: list, patient_data: dict) -> list:
        prescriptions = []
        for dis in diseases:
            if dis["disease_code"] == "HEALTHY" or not dis["candidate_medicines"]:
                continue

            evaluated = []
            for med_name in dis["candidate_medicines"]:
                drug = next((d for d in self.medicines if d["drug_name"].lower() == med_name.lower()), None)
                if not drug:
                    continue
                sim = self.simulate_medicine(drug["drug_name"], drug["standard_dose_mg"], 1, patient_data)
                evaluated.append((sim, drug))

            safe_opts = [x for x in evaluated if x[0]["verdict"] == "SAFE"]
            caution_opts = [x for x in evaluated if x[0]["verdict"] == "CAUTION"]
            unsafe_opts = [x for x in evaluated if x[0]["verdict"] == "UNSAFE"]

            chosen = safe_opts[0] if safe_opts else (caution_opts[0] if caution_opts else None)
            avoid_names = [u[1]["drug_name"] for u in unsafe_opts]

            if chosen:
                sim_res, drug_obj = chosen
                prescriptions.append({
                    "for_disease": dis["disease_name"],
                    "recommended_medicine": drug_obj["drug_name"],
                    "generic_salt": drug_obj["generic_salt"],
                    "category": drug_obj["category"],
                    "suggested_regimen": drug_obj["recommended_regimen"],
                    "safety_verdict": sim_res["verdict"],
                    "safety_score": sim_res["safety_score"],
                    "why_selected": f"Passed {drug_obj['primary_clearance']} organ safety check. {drug_obj['expected_effect']}",
                    "avoid_drugs_for_this_patient": avoid_names,
                })
        return prescriptions

    def simulate_medicine(self, drug_name: str, prescribed_dose_mg: float, frequency_per_day: int, patient_data: dict) -> dict:
        drug = next((d for d in self.medicines if d["drug_name"].lower() == drug_name.strip().lower()), None)
        if not drug:
            drug = next((d for d in self.medicines if drug_name.strip().lower() in d["drug_name"].lower()), None)

        if not drug:
            return {
                "verdict": "UNKNOWN_DRUG",
                "verdict_label": "Medicine Not Found in Database",
                "safety_score": 0,
                "is_safe": False,
                "is_beneficial": False,
                "safety_reasons": [f"'{drug_name}' is not in the pharmacopoeia database."],
                "benefit_analysis": ["N/A"],
            }

        total_daily_dose = round(prescribed_dose_mg * frequency_per_day, 3)
        sex = str(patient_data.get("sex", "Male"))
        ref_ranges = self.get_reference_ranges(sex)

        safety_flags = []
        overall_status = "SAFE"

        if total_daily_dose > drug["max_daily_dose_mg"]:
            overall_status = "UNSAFE"
            safety_flags.append(
                f"OVERDOSE ALERT: Total daily dose ({total_daily_dose} mg/day) exceeds the maximum safe daily ceiling of {drug['max_daily_dose_mg']} mg/day."
            )
        elif prescribed_dose_mg > drug["standard_dose_mg"] * 2.5:
            overall_status = "CAUTION"
            safety_flags.append(
                f"HIGH SINGLE DOSE: {prescribed_dose_mg} mg is significantly above standard starting dose ({drug['standard_dose_mg']} mg)."
            )

        for rule in drug["contraindications"]:
            col = rule["biomarker"]
            if col in patient_data and patient_data[col] not in (None, ""):
                val = float(patient_data[col])
                thresh = rule["threshold"]
                triggered = (rule["operator"] == "<" and val < thresh) or (rule["operator"] == ">" and val > thresh)
                if triggered:
                    if rule["severity"] == "UNSAFE":
                        overall_status = "UNSAFE"
                    elif rule["severity"] == "CAUTION" and overall_status == "SAFE":
                        overall_status = "CAUTION"
                    safety_flags.append(f"[{rule['severity']}] {rule['reason']} (Your lab value: {val})")

        is_beneficial = False
        benefit_notes = []
        for target_col in drug["target_biomarkers"]:
            if target_col in patient_data and target_col in ref_ranges and patient_data[target_col] not in (None, ""):
                val = float(patient_data[target_col])
                ref = ref_ranges[target_col]
                if drug["target_direction"] == "high" and val > ref["healthy_max"]:
                    is_beneficial = True
                    benefit_notes.append(
                        f"Directly treats your elevated {ref['label']} ({val} {ref['unit']} vs healthy max {ref['healthy_max']} {ref['unit']}). {drug['expected_effect']}"
                    )
                elif drug["target_direction"] == "low" and val < ref["healthy_min"]:
                    is_beneficial = True
                    benefit_notes.append(
                        f"Directly treats your low {ref['label']} ({val} {ref['unit']} vs healthy min {ref['healthy_min']} {ref['unit']}). {drug['expected_effect']}"
                    )

        if not benefit_notes:
            if not drug["target_biomarkers"]:
                is_beneficial = True
                benefit_notes.append(f"Symptomatic / supportive medication for {', '.join(drug['indication_diseases'])}. {drug['expected_effect']}")
            else:
                benefit_notes.append(
                    f"NOT NECESSARY: Your target markers ({', '.join(drug['target_biomarkers'])}) are already within healthy limits."
                )

        if not safety_flags:
            safety_flags.append(
                f"Organ clearance pathways ({drug['primary_clearance']}) are healthy with zero contraindications for your profile."
            )

        safety_score = 95 if overall_status == "SAFE" else (55 if overall_status == "CAUTION" else 15)
        if total_daily_dose > drug["max_daily_dose_mg"]:
            safety_score = 8

        return {
            "drug_name": drug["drug_name"],
            "generic_salt": drug["generic_salt"],
            "category": drug["category"],
            "indication_diseases": drug["indication_diseases"],
            "prescribed_regimen": f"{prescribed_dose_mg} mg × {frequency_per_day}/day ({total_daily_dose} mg/day)",
            "standard_regimen": drug["recommended_regimen"],
            "max_daily_dose_mg": drug["max_daily_dose_mg"],
            "primary_clearance": drug["primary_clearance"],
            "half_life_hours": drug["half_life_hours"],
            "mechanism": drug["mechanism"],
            "verdict": overall_status,
            "verdict_label": (
                "SAFE TO TAKE" if overall_status == "SAFE" else
                "CAUTION — DOSE ADJUSTMENT NEEDED" if overall_status == "CAUTION" else
                "UNSAFE — DO NOT TAKE"
            ),
            "safety_score": safety_score,
            "is_safe": overall_status == "SAFE",
            "is_beneficial": is_beneficial,
            "benefit_label": "BENEFICIAL FOR YOUR CONDITION" if is_beneficial else "UNNECESSARY FOR YOUR LABS",
            "safety_reasons": safety_flags,
            "benefit_analysis": benefit_notes,
        }

    def parse_uploaded_report(self, filename: str, raw_bytes: bytes) -> dict:
        lower_name = filename.lower()
        if not raw_bytes:
            raise ValueError("The uploaded file is empty.")

        if lower_name.endswith(".json"):
            data = json.loads(raw_bytes.decode("utf-8-sig"))
            if isinstance(data, list):
                if not data or not isinstance(data[0], dict):
                    raise ValueError("JSON report must contain an object or a non-empty list of objects.")
                data = data[0]
            if not isinstance(data, dict):
                raise ValueError("JSON report must contain an object of patient measurements.")
            return data

        if lower_name.endswith(".csv"):
            import io
            df = pd.read_csv(io.BytesIO(raw_bytes))
            if df.empty:
                raise ValueError("The CSV report contains no patient data rows.")
            return df.iloc[0].dropna().to_dict()

        text = ""
        if lower_name.endswith(".pdf"):
            try:
                import io
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
                if not reader.pages:
                    raise ValueError("The PDF contains no pages.")
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as exc:
                raise ValueError("The uploaded PDF is invalid, encrypted, or could not be read.") from exc
        else:
            text = raw_bytes.decode("utf-8-sig", errors="ignore")

        extracted = self._extract_biomarkers_from_text(text)
        if not any(key != "sex" and isinstance(value, (int, float)) for key, value in extracted.items()):
            raise ValueError("No supported biomarker values were found in this report. Upload a text-based lab report or a JSON/CSV file with supported field names.")
        return extracted

    def _extract_biomarkers_from_text(self, text: str) -> dict:
        """Parser tuned for Dr. Lal PathLabs style LFT/CBC PDFs as well as standard key: value reports."""
        patterns = {
            "age_years": r"(?:(\d{2})\s*Years|(?:age)[:\s]+(\d{2}))",
            "bmi_kg_m2": r"(?:bmi)[:\s]+(\d+\.?\d*)",
            "systolic_bp_mmHg": r"(?:systolic|bp|blood pressure)[:\s]+(\d{2,3})",
            "diastolic_bp_mmHg": r"(?:diastolic)[:\s]+(\d{2,3})|(?:bp|blood pressure)[:\s]+\d{2,3}\s*/\s*(\d{2,3})",
            "resting_heart_rate_bpm": r"(?:heart rate|pulse)[:\s]+(\d{2,3})",
            "spo2_percent": r"(?:spo2|oxygen saturation)[:\s]+(\d{2,3}\.?\d*)",
            "body_temperature_C": r"(?:temperature|temp)[:\s]+(\d{2}\.?\d*)",
            "fasting_glucose_mg_dL": r"(?:fasting glucose|fasting blood sugar|fbs)[:\s]+(\d+\.?\d*)",
            "hba1c_percent": r"(?:hba1c|glycated hemoglobin)[:\s]+(\d+\.?\d*)",
            # Lal PathLabs LFT layout (value precedes test name on same line)
            "ast_U_L": r"(?:(\d+\.?\d*)\s*AST\s*\(SGOT\)|(?:ast|sgot)[:\s]+(\d+\.?\d*))",
            "alt_U_L": r"(?:(\d+\.?\d*)\s*ALT\s*\(SGPT\)|(?:alt|sgpt)[:\s]+(\d+\.?\d*))",
            "ast_alt_ratio": r"(?:(\d+\.?\d*)\s*AST:ALT\s*Ratio|(?:ast:alt ratio)[:\s]+(\d+\.?\d*))",
            "ggtp_U_L": r"(?:(\d+\.?\d*)\s*GGTP|(?:ggtp)[:\s]+(\d+\.?\d*))",
            "alp_U_L": r"(?:(\d+\.?\d*)\s*Alkaline\s*Phosphatase\s*\(ALP\)|(?:alp|alkaline phosphatase)[:\s]+(\d+\.?\d*))",
            "total_bilirubin_mg_dL": r"(?:(\d+\.?\d*)\s*Bilirubin\s+Total|(?:total bilirubin|bilirubin)[:\s]+(\d+\.?\d*))",
            "direct_bilirubin_mg_dL": r"(?:(\d+\.?\d*)\s*Bilirubin\s+Direct|(?:direct bilirubin|bilirubin direct)[:\s]+(\d+\.?\d*))",
            "indirect_bilirubin_mg_dL": r"(?:(\d+\.?\d*)\s*Bilirubin\s+Indirect|(?:bilirubin indirect|indirect bilirubin)[:\s]+(\d+\.?\d*))",
            "total_protein_g_dL": r"(?:(\d+\.?\d*)\s*Protein\s+Total|(?:total protein)[:\s]+(\d+\.?\d*))",
            "albumin_g_dL": r"(?:(\d+\.?\d*)\s*Albumin|(?:albumin)[:\s]+(\d+\.?\d*))",
            # Lal PathLabs CBC layout (value follows unit on same line)
            "hemoglobin_g_dL": r"(?:Hemoglobin[^\n]*?g/dL\s*(\d+\.?\d*)|(?:hemoglobin|hb)[:\s]+(\d+\.?\d*))",
            "pcv_percent": r"(?:Packed\s*Cell\s*Volume\s*\(PCV\)[^\n]*?%\s*(\d+\.?\d*)|(?:pcv)[:\s]+(\d+\.?\d*))",
            "rbc_10e6_uL": r"(?:RBC\s*Count[^\n]*?mill/mm3\s*(\d+\.?\d*)|(?:rbc)[:\s]+(\d+\.?\d*))",
            "mcv_fL": r"(?:\bMCV[^\n]*?fL\s*(\d+\.?\d*)|(?:mcv)[:\s]+(\d+\.?\d*))",
            "mch_pg": r"(?:\bMCH[^\n]*?pg\s*(\d+\.?\d*)|(?:mch)[:\s]+(\d+\.?\d*))",
            "mchc_g_dL": r"(?:\bMCHC[^\n]*?g/dL\s*(\d+\.?\d*)|(?:mchc)[:\s]+(\d+\.?\d*))",
            "rdw_percent": r"(?:\(RDW\)[^\n]*?%\s*(\d+\.?\d*)|(?:rdw)[:\s]+(\d+\.?\d*))",
            "wbc_10e3_uL": r"(?:\(TLC\)[^\n]*?thou/mm3\s*(\d+\.?\d*)|(?:wbc|tlc)[:\s]+(\d+\.?\d*))",
            "eosinophils_percent": r"(?:Eosinophils\s*%\s*(\d+\.?\d*)|(?:eosinophils)[:\s]+(\d+\.?\d*)\s*%)",
            "abs_eosinophils_thou_uL": r"(?:Eosinophils\s*thou/mm3\s*(\d+\.?\d*)|(?:absolute eosinophils)[:\s]+(\d+\.?\d*))",
            "platelets_10e3_uL": r"(?:Platelet\s*Count[^\n]*?thou/mm3\s*(\d+\.?\d*)|(?:platelets|platelet count)[:\s]+(\d+\.?\d*))",
            "mpv_fL": r"(?:\(MPV\)[^\n]*?fL\s*(\d+\.?\d*)|(?:mpv)[:\s]+(\d+\.?\d*))",
            # Lipids, Kidney & Thyroid
            "total_cholesterol_mg_dL": r"(?:total cholesterol)[:\s]+(\d+\.?\d*)",
            "ldl_cholesterol_mg_dL": r"(?:ldl|ldl cholesterol)[:\s]+(\d+\.?\d*)",
            "hdl_cholesterol_mg_dL": r"(?:hdl|hdl cholesterol)[:\s]+(\d+\.?\d*)",
            "triglycerides_mg_dL": r"(?:triglycerides)[:\s]+(\d+\.?\d*)",
            "urea_mg_dL": r"(?:urea|blood urea)[:\s]+(\d+\.?\d*)",
            "creatinine_mg_dL": r"(?:creatinine|serum creatinine)[:\s]+(\d+\.?\d*)",
            "egfr_mL_min": r"(?:egfr)[:\s]+(\d+\.?\d*)",
            "potassium_mmol_L": r"(?:potassium)[:\s]+(\d+\.?\d*)",
            "tsh_mIU_L": r"(?:tsh)[:\s]+(\d+\.?\d*)",
            "free_t4_ng_dL": r"(?:free t4|ft4)[:\s]+(\d+\.?\d*)",
        }
        extracted = {"sex": "Female" if re.search(r"\bfemale\b", text, re.I) else "Male"}
        for key, pat in patterns.items():
            m = re.search(pat, text, re.I)
            if m:
                val_str = next((g for g in m.groups() if g is not None), None)
                if val_str:
                    extracted[key] = float(val_str)
        return extracted
