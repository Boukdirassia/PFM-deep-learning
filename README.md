# Flood Prediction from Satellite Imagery

AI-powered flood detection using Sentinel-1 (SAR) and Sentinel-2 (multispectral) satellite time series, with a CNN + Bidirectional LSTM classifier.

**Test set: Accuracy 80.0%, F1 0.845, IoU 0.731**

## Overview

This project detects flood presence at each timestep in a satellite image sequence by fusing:

- **Sentinel-1** — SAR radar (VV, VH polarizations), cloud-penetrating
- **Sentinel-2** — Multispectral (B02 Blue, B03 Green, B04 Red, B08 NIR)

A CNN encoder extracts per-frame features, a Bidirectional LSTM models temporal dependencies across the sequence (up to 30 timesteps), and an MLP produces per-timestep flood/no-flood logits.

## Architecture

```
Input: (T, 6, 128, 128) tensor — up to 30 timesteps x 6 channels
       │
       ▼
   CNN Encoder (shared per frame)
   Conv2d(6→32) → BN → ReLU → MaxPool
   Conv2d(32→64) → BN → ReLU → MaxPool
   Conv2d(64→128) → BN → ReLU → MaxPool
   Conv2d(128→256) → BN → ReLU → Global AvgPool
       │  (256-dim vector per frame)
       ▼
   BiLSTM (2 layers, 128 hidden, bidirectional)
       │  (256-dim per timestep)
       ▼
   MLP: Linear(256→64) → ReLU → Dropout → Linear(64→2)
       │
       ▼
   Output: (T, 2) logits per timestep (flood / no-flood)
```

**Parameters**: ~1.1M

## Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 0.800 |
| Precision (flood) | 0.923 |
| Recall (flood) | 0.779 |
| F1 Score | 0.845 |
| IoU | 0.731 |
| Best Val F1 (epoch 28) | 0.903 |

## Project Structure

```
├── app/
│   ├── main.py              FastAPI app — routes, model loading, frontend
│   ├── model.py             ConvLSTMClassifier definition
│   ├── preprocessing.py     Data loading, parsing, normalization, Dataset
│   └── static/index.html    Browser UI (vanilla JS)
├── model/
│   ├── best_flood_model.pth Trained weights (~4.8 MB)
│   └── flood-model.ipynb    Full training & EDA notebook
├── rapport/
│   ├── rapport.tex          LaTeX report (French)
│   └── rapport.pdf          Compiled PDF
├── Dockerfile
├── requirements.txt
└── README.md
```

## Dataset

Uses the [SEN12-FLOOD](https://www.kaggle.com/datasets/rhythmroy/sen12flood-flood-detection-dataset) dataset from Kaggle. GeoTIFF files are organized in numbered sequence folders; metadata (date, polarization, band) is extracted from filenames. Pseudo-labels for training are generated from Sentinel-1 VV backscatter (low backscatter → water).

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000.

### Docker

```bash
docker build -t flood-detection .
docker run -p 8000:8000 -v /path/to/sen12flood:/data/sen12flood flood-detection
```

### Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `FLOOD_DATA_ROOT` | `/data/sen12flood` | Path to SEN12-FLOOD dataset |
| `FLOOD_MODEL_PATH` | `model/best_flood_model.pth` | Path to model weights |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Frontend UI |
| `GET` | `/api/sequences` | List available sequences |
| `POST` | `/api/predict/{seq_id}` | Predict on a dataset sequence |
| `POST` | `/api/predict/upload` | Predict on a single uploaded GeoTIFF |
| `POST` | `/api/predict/upload-sequence` | Predict on a ZIP of GeoTIFFs |
| `GET` | `/health` | Health check with model status |

## Training

See `model/flood-model.ipynb` for the full training pipeline: data exploration, pseudo-labeling, train/val/test split, class-weighted loss, cosine annealing LR scheduling, gradient clipping, and checkpointing.

## Report

A detailed project report (in French) is available at `rapport/rapport.pdf`.

## License

MIT
