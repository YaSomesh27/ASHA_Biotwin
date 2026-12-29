from pathlib import Path
from typing import Any, Dict
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from analyzer import AshaClinicalEngine

app = FastAPI(title="ASHA BioTwin — Clinical Diagnostics & PK/PD Lab", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = AshaClinicalEngine()
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class ReportPayload(BaseModel):
    patient_data: Dict[str, Any]


class DrugSimulationPayload(BaseModel):
    drug_name: str
    prescribed_dose_mg: float = Field(gt=0, le=100000)
    frequency_per_day: int = Field(default=1, ge=1, le=24)
    patient_data: Dict[str, Any]


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "dataset_rows": len(engine.healthy_df),
        "medicine_count": len(engine.medicines),
    }


@app.get("/api/model-metrics")
def get_model_metrics():
    return engine.model_metrics


@app.get("/api/medicines")
def list_medicines():
    return {"medicines": engine.medicines}


@app.post("/api/upload-report")
async def upload_report(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        parsed = engine.parse_uploaded_report(file.filename or "report.txt", raw)
        analysis = engine.analyze_report(parsed)
        return {"parsed_data": parsed, "analysis": analysis}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse report: {exc}")


@app.post("/api/analyze")
def analyze_json(payload: ReportPayload):
    return engine.analyze_report(payload.patient_data)


@app.post("/api/simulate-drug")
def simulate_drug(payload: DrugSimulationPayload):
    return engine.simulate_medicine(
        drug_name=payload.drug_name,
        prescribed_dose_mg=payload.prescribed_dose_mg,
        frequency_per_day=payload.frequency_per_day,
        patient_data=payload.patient_data,
    )


app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_ui():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


if __name__ == "__main__":
    print("\n>>> Starting ASHA BioTwin at http://127.0.0.1:8000 <<<\n")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
