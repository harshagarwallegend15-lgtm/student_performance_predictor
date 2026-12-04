from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ai_coach import StudyActionGuide, compute_what_if_levers, generate_enhancement_guide

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "student_12feat_ridge_pipeline.joblib"
FRONTEND_PATH = BASE_DIR / "index.html"

app = FastAPI(title="ML + LangChain Student Performance Coach API", version="2.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class StudentInput(BaseModel):
    Hours_Studied: int = Field(..., ge=1, le=44)
    Attendance: int = Field(..., ge=60, le=100)
    Previous_Scores: int = Field(..., ge=50, le=100)
    Tutoring_Sessions: int = Field(..., ge=0, le=8)
    Parental_Involvement: Literal["Low", "Medium", "High"]
    Access_to_Resources: Literal["Low", "Medium", "High"]
    Teacher_Quality: Literal["Low", "Medium", "High"]
    Peer_Influence: Literal["Negative", "Neutral", "Positive"]
    Family_Income: Literal["Low", "Medium", "High"]
    Parental_Education_Level: Literal["High School", "College", "Postgraduate"]
    Motivation_Level: Literal["Low", "Medium", "High"]
    Internet_Access: Literal["No", "Yes"]


class PredictionOutput(BaseModel):
    predicted_exam_score: float
    expected_error_margin: str


class GuideRequest(BaseModel):
    student: StudentInput
    predicted_exam_score: float = Field(..., ge=0, le=100)


@app.get("/")
def serve_frontend():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(FRONTEND_PATH)


@app.post("/predict", response_model=PredictionOutput)
def predict_exam_score(payload: StudentInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model .joblib file not found.")
    input_df = pd.DataFrame([payload.model_dump()])
    pred = round(max(0.0, min(100.0, float(model.predict(input_df)[0]))), 2)
    return PredictionOutput(
        predicted_exam_score=pred,
        expected_error_margin="±0.53 pts (Holdout MAE)",
    )


@app.post("/generate-guide", response_model=StudyActionGuide)
def generate_ai_guide(payload: GuideRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model .joblib file not found.")
    try:
        student_dict = payload.student.model_dump()
        levers = compute_what_if_levers(model, student_dict, payload.predicted_exam_score)
        return generate_enhancement_guide(student_dict, payload.predicted_exam_score, levers)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LangChain API error: {exc}") from exc




if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)