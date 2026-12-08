import os
import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.data_loader import DataLoader
from backend.inference import ModelInference, ModelUnavailableError

BASE_DIR = Path(__file__).resolve().parents[1]
FRONTEND_ORIGINS = [origin.strip() for origin in os.getenv("PERS_FRONTEND_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5500,http://localhost:5500").split(",") if origin.strip()]
app = FastAPI(title="Personalized Education Recommendation System (PERS)", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=FRONTEND_ORIGINS, allow_credentials=False, allow_methods=["GET"], allow_headers=["Accept", "Content-Type"])
loader = DataLoader(BASE_DIR)
inference_engine = ModelInference(loader)

@app.get("/api/health")
def health_check():
    return {"status": "online", "models_loaded": inference_engine.model_status(), "model_errors": inference_engine.model_errors, "num_students": loader.num_students, "num_courses": loader.num_courses}

@app.get("/api/students")
def get_students():
    return loader.get_all_students()

@app.get("/api/students/{student_id}")
def get_student_profile(student_id: str):
    profile = loader.get_student_profile(student_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Student '{student_id}' not found.")
    return profile

@app.get("/api/courses")
def get_courses(search: str | None = None, category: str | None = None, difficulty: str | None = None):
    return loader.get_all_courses(search, category, difficulty)

@app.get("/api/courses/{course_id}")
def get_course_detail(course_id: str):
    detail = loader.get_course_detail(course_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Course '{course_id}' not found.")
    return detail

@app.get("/api/recommendations/{student_id}")
def get_recommendations(student_id: str, model: Literal["mmgcn", "transformer", "ncf"] = Query("mmgcn"), top_k: int = Query(5, ge=1, le=50), filter_interacted: bool = True):
    profile = loader.get_student_profile(student_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Student '{student_id}' not found.")
    try:
        recommendations = inference_engine.get_recommendations(profile["student_idx"], model, top_k, filter_interacted)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"student_id": profile["student_id"], "student_idx": profile["student_idx"], "model": model, "top_k": top_k, "filter_interacted": filter_interacted, "recommendations": recommendations}

@app.get("/api/model-comparison")
def get_model_comparison():
    comparison = loader.get_model_comparison()
    if not comparison:
        raise HTTPException(status_code=404, detail="Model comparison file not found.")
    return comparison

@app.get("/api/media/{media_type}/{filename}")
def serve_media(media_type: Literal["audio", "video", "script"], filename: str):
    config = {"audio": ("audio", ".mp3", "audio/mpeg"), "video": ("videos", ".mp4", "video/mp4"), "script": ("scripts", ".txt", "text/plain")}
    directory, extension, content_type = config[media_type]
    if Path(filename).name != filename or not re.fullmatch(r"C\d{4}" + re.escape(extension), filename):
        raise HTTPException(status_code=400, detail="Invalid media filename.")
    path = BASE_DIR / directory / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found.")
    return FileResponse(path, media_type=content_type)

app.mount("/", StaticFiles(directory=BASE_DIR / "frontend", html=True), name="frontend")
