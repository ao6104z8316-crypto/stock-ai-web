from fastapi import FastAPI

from fastapi.middleware.cors import CORSMiddleware

from fastapi.staticfiles import StaticFiles

from dotenv import load_dotenv

from backend.api.finmind import download_finmind_data
from backend.api.recommend import get_recommendation

import os

import subprocess

load_dotenv()

app = FastAPI()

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

        "message":
        "V API Running"

    }

# =====================================
# ENV TEST
# =====================================

@app.get("/test-env")
def test_env():

    return {

        "fugle_loaded":
        os.getenv("FUGLE_API_KEY") is not None,

        "finmind_loaded":
        os.getenv("FINMIND_TOKEN") is not None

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

    return {

        "message":
        "Fugle開發中"

    }
# =====================================
# AI Recommendation
# =====================================

@app.get("/recommend")
def recommend():

    return get_recommendation()

@app.post("/create-label")
def create_label():

    result = subprocess.run(
        ["python", "create_label.py"],
        capture_output=True,
        text=True,
        encoding="utf-8"
    )

    return {
        "success": result.returncode == 0,
        "output": result.stdout,
        "error": result.stderr
    }

@app.post("/train-model")
def train_model():

    result = subprocess.run(
        ["python", "train_model.py"],
        capture_output=True,
        text=True,
        encoding="utf-8"
    )

    return {
        "success": result.returncode == 0,
        "output": result.stdout,
        "error": result.stderr
    }

@app.post("/predict-today")
def predict_today():

    result = subprocess.run(
        ["python", "predict_today.py"],
        capture_output=True,
        text=True,
        encoding="utf-8"
    )

    return {
        "success": result.returncode == 0,
        "output": result.stdout,
        "error": result.stderr
    }

@app.post("/backtest")
def backtest():

    result = subprocess.run(
        ["python", "backtest.py"],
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
# Frontend
# =====================================

app.mount(

    "/web",

    StaticFiles(

        directory="frontend",

        html=True

    ),

    name="frontend"

)