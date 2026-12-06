
from nio import optimize
from pydantic import Field
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from regression import predict, metadata, ARTIFACTS
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"

app = FastAPI(
    title="HYPER - GPT Parameter Optimization",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


class GPTConfig(BaseModel):
    layers: int
    embed_dim: int
    heads: int
    mlp_ratio: int
    bias: bool
    learning_rate: float
    batch_size: int
    dropout: float
    epoch: int



@app.post("/predict")
def predict_loss(config: GPTConfig):

    data = config.model_dump()

    if data["learning_rate"] <= 0:
        raise HTTPException(400, "Invalid learning rate")

    if data["heads"] <= 0 or data["embed_dim"] % data["heads"] != 0:
        raise HTTPException(400, "Invalid embedding/head combination")

    raw = data.copy()
    raw["log10_learning_rate"] = math.log10(data["learning_rate"])

    for feature in metadata["feature_order"]:
        allowed = metadata["input_space"][feature]["allowed_values"]

        if not any(math.isclose(float(raw[feature]), float(v),
                                rel_tol=1e-6, abs_tol=1e-8)
                   for v in allowed):
            raise HTTPException(400, f"Invalid value for {feature}")

    return predict(data)


@app.get("/metadata")
def get_metadata():
    return metadata


@app.get("/metrics")
def get_metrics():
    with open(ARTIFACTS / "metrics.json") as f:
        return json.load(f)


@app.get("/recommendation")
def get_recommendation():
    with open(ARTIFACTS / "nio_recommendation.json") as f:
        return json.load(f)


@app.get("/health")
def health():
    return {"status": "online", "model": "loaded"}

@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/static/{filename}")
def frontend_files(filename: str):

    allowed_files = {
        "style.css",
        "app.js",
        "evaluation.png",
        "nio_progress.png",
        "nio_penalties.png"
    }

    if filename not in allowed_files:
        raise HTTPException(404, "File not found")

    return FileResponse(FRONTEND / filename)

class NIORequest(BaseModel):
    max_parameters: int = Field(12000000, ge=1, le=12000000)
    n_starts: int = Field(12, ge=1, le=12)
    steps: int = Field(250, ge=1, le=250)


@app.post("/optimize")
def run_optimization(config: NIORequest):

    try:
        return optimize(
            max_parameters=config.max_parameters,
            n_starts=config.n_starts,
            steps=config.steps
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

