# ASHA BioTwin — Trained Clinical Diagnostics & PK/PD Pharmacology Lab

## Folder Structure
- `backend/train_models.py`: Builds a 3,000-sample stratified clinical training corpus from your synthetic healthy baseline and trains 7 Random Forest classifiers (`asha_clinical_models.joblib` + `model_metrics.json`).
- `backend/analyzer.py`: Runs trained ML condition inference, z-score cohort benchmarking, root-cause reasoning, and 31-drug organ clearance simulation.
- `backend/main.py`: FastAPI REST API + static UI host.
- `frontend/`: Interactive 3D holographic human bio-twin landing page, diagnostic dashboard, medicine safety lab, and model validation metrics view.

## Run Instructions
1. Install dependencies:
   `pip install -r requirements.txt`
2. Start the app inside `backend/`:
   `python main.py`
3. Open **http://127.0.0.1:8000** in your browser.
