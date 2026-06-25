import os
import io
import base64
import zipfile
from pathlib import Path
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import rasterio
from rasterio.enums import Resampling
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.model import ConvLSTMClassifier
from app.preprocessing import (
    scan_sequences, build_aligned_sequences, sequence_to_tensor,
    load_tif_resized, normalise, IMG_SIZE, TOTAL_CHANNELS,
)

DATA_ROOT = os.environ.get("FLOOD_DATA_ROOT", "/data/sen12flood")
MODEL_PATH = os.environ.get("FLOOD_MODEL_PATH", "model/best_flood_model.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model: ConvLSTMClassifier | None = None
sequences: list = []
seq_map: dict = {}


def tif_to_base64(arr: np.ndarray) -> str:
    arr = np.nan_to_num(arr)
    lo, hi = np.percentile(arr, [2, 98])
    arr = np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1)
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(arr, cmap="gray", aspect="equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=60)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, sequences, seq_map
    model = ConvLSTMClassifier(TOTAL_CHANNELS).to(DEVICE)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
        model.eval()
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print(f"WARNING: {MODEL_PATH} not found — model will return random predictions")

    if os.path.isdir(DATA_ROOT):
        seq_ids, sf = scan_sequences(DATA_ROOT)
        sequences = build_aligned_sequences(seq_ids, sf, DATA_ROOT)
        seq_map = {s["seq_id"]: s for s in sequences}
        print(f"Found {len(sequences)} sequences in {DATA_ROOT}")
    else:
        print(f"WARNING: {DATA_ROOT} not found — dataset endpoints disabled")
    yield


app = FastAPI(title="Flood Detection", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="app/static"), name="static")


# ─── Frontend ────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    html = Path("app/static/index.html").read_text()
    return html


# ─── API: list sequences ─────────────────────────────────────────────

@app.get("/api/sequences")
async def list_sequences():
    return [{"id": s["seq_id"], "timesteps": len(s["dates"]), "dates": s["dates"]}
            for s in sequences]


# ─── API: upload single GeoTIFF and predict ─────────────────────────



@app.post("/api/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(400, "Only .tif / .tiff files accepted")
    contents = await file.read()
    try:
        with rasterio.open(io.BytesIO(contents)) as src:
            arr = src.read(1, out_shape=(IMG_SIZE, IMG_SIZE),
                           resampling=Resampling.bilinear).astype(np.float32)
    except Exception as e:
        raise HTTPException(400, f"Could not read GeoTIFF: {e}")
    raw_arr = arr.copy()
    arr = normalise(arr)
    inp = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).repeat(1, TOTAL_CHANNELS, 1, 1).float()
    inp = inp.unsqueeze(0)
    with torch.no_grad():
        logits = model(inp.to(DEVICE))
        prob = torch.softmax(logits, -1).squeeze(0).squeeze(0)
    flood_prob = float(prob[1].item())
    preview = tif_to_base64(raw_arr)
    return {"flood": flood_prob > 0.5, "flood_probability": round(flood_prob, 4), "preview": preview}


# ─── API: upload zip of GeoTIFFs (simulate sequence) ─────────────────

@app.post("/api/predict/upload-sequence")
async def predict_upload_sequence(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(400, "Only .zip files accepted")
    contents = await file.read()
    frames = []
    raw_frames = []
    try:
        with zipfile.ZipFile(io.BytesIO(contents)) as zf:
            names = sorted(n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff")))
            if not names:
                raise HTTPException(400, "No GeoTIFFs found in zip")
            for name in names:
                with zf.open(name) as f:
                    buf = f.read()
                with rasterio.open(io.BytesIO(buf)) as src:
                    arr = src.read(1, out_shape=(IMG_SIZE, IMG_SIZE),
                                   resampling=Resampling.bilinear).astype(np.float32)
                raw_frames.append(arr.copy())
                arr = normalise(arr)
                ch = np.stack([arr] * TOTAL_CHANNELS, axis=0)
                frames.append(ch)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not process zip: {e}")
    T = len(frames)
    seq_arr = np.stack(frames, axis=0)
    if T < 30:
        pad = 30 - T
        seq_arr = np.pad(seq_arr, ((0, pad), (0, 0), (0, 0), (0, 0)))
        mask = np.zeros(30, dtype=np.float32)
        mask[:T] = 1.0
    else:
        seq_arr = seq_arr[:30]
        mask = np.ones(30, dtype=np.float32)
    inp = torch.from_numpy(seq_arr).unsqueeze(0).float()
    with torch.no_grad():
        logits = model(inp.to(DEVICE))
        preds = logits.argmax(-1).squeeze(0).cpu().numpy()
        probs = torch.softmax(logits, -1).squeeze(0).cpu().numpy()
    valid_mask = mask > 0.5
    previews = [tif_to_base64(f) for f in raw_frames]
    return {
        "timesteps": T,
        "predictions": [
            {
                "file": names[t] if t < len(names) else f"frame_{t}.tif",
                "flood": bool(preds[t]),
                "confidence": float(probs[t][1]) if preds[t] else float(probs[t][0]),
                "preview": previews[t],
            }
            for t in range(T)
            if valid_mask[t]
        ],
    }


# ─── API: predict sequence (must be after static upload routes) ─────

@app.post("/api/predict/{seq_id}")
async def predict_sequence(seq_id: str):
    if seq_id not in seq_map:
        raise HTTPException(404, f"Sequence {seq_id} not found")
    seq = seq_map[seq_id]
    x, _, mask = sequence_to_tensor(seq)
    with torch.no_grad():
        logits = model(x.unsqueeze(0).to(DEVICE))
        preds = logits.argmax(-1).squeeze(0).cpu().numpy()
        probs = torch.softmax(logits, -1).squeeze(0).cpu().numpy()
    valid_mask = mask.numpy() > 0.5
    return {
        "seq_id": seq_id,
        "timesteps": len(seq["dates"]),
        "predictions": [
            {
                "date": seq["dates"][t],
                "flood": bool(preds[t]),
                "confidence": float(probs[t][1]) if preds[t] else float(probs[t][0]),
            }
            for t in range(len(seq["dates"]))
            if valid_mask[t]
        ],
    }


# ─── Health ──────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "sequences_found": len(sequences),
    }
