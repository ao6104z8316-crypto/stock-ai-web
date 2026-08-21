from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from backend.api.finmind import download_finmind_data

from backend.api.fugle import (
    download_fugle_data
)

from backend.api.recommend import (
    get_recommendation,
    get_finmind_recommendation,
    get_fugle_recommendation,
    get_comparison
)

import os
import sys
import subprocess
from pathlib import Path


# =====================================
# 基本路徑
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


# =====================================
# ENV
# =====================================

load_dotenv()


# =====================================
# FastAPI
# =====================================

app = FastAPI(
    title="V AI Stock API",
    version="1.0.0"
)


# =====================================
# CORS
# =====================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================
# Root
# =====================================

@app.get("/")
def root():
    return {
        "message": "V API Running"
    }


# =====================================
# ENV TEST
# =====================================

@app.get("/test-env")
def test_env():
    return {
        "fugle_loaded": os.getenv("FUGLE_API_KEY") is not None,
        "finmind_loaded": os.getenv("FINMIND_TOKEN") is not None
    }


# =====================================
# FinMind
# =====================================

@app.post("/load-finmind")
def load_finmind():
    return download_finmind_data()


# =====================================
# Fugle
# =====================================

@app.post("/load-fugle")
def load_fugle():

    return download_fugle_data()


# =====================================
# AI Recommendation
# =====================================

@app.get("/recommend")
def recommend():
    return get_recommendation()
# =====================================
# FinMind Recommendation
# =====================================

@app.get("/recommend/finmind")
def recommend_finmind():

    return get_finmind_recommendation()


# =====================================
# Fugle Recommendation
# =====================================

@app.get("/recommend/fugle")
def recommend_fugle():

    return get_fugle_recommendation()


# =====================================
# Cross Source Comparison
# =====================================

@app.get("/compare")
def compare():

    return get_comparison()


# =====================================
# 執行 Python 腳本工具
# =====================================

def run_script(script_name):
    script_path = BASE_DIR / script_name

    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        encoding="utf-8"
    )

    return {
        "success": result.returncode == 0,
        "output": result.stdout,
        "error": result.stderr
    }


# =====================================
# Create Label
# =====================================

@app.post("/create-label")
def create_label():
    return run_script("create_label.py")


# =====================================
# Train Model
# =====================================

@app.post("/train-model")
def train_model():
    return run_script("train_model.py")


# =====================================
# Predict Today
# =====================================

@app.post("/predict-today")
def predict_today():
    return run_script("predict_today.py")


# =====================================
# Backtest
# =====================================

@app.post("/backtest")
def backtest():
    return run_script("backtest.py")


# =====================================
# Frontend
# =====================================

if FRONTEND_DIR.exists():

    app.mount(
        "/web",
        StaticFiles(
            directory=str(FRONTEND_DIR),
            html=True
        ),
        name="frontend"
    )