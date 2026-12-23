# Arrhythmia Guard v2 (ShockGuardNet)

Real-time ventricular arrhythmia / shockable-rhythm risk monitor built on the CU Ventricular Tachyarrhythmia Database (cudb), using a compact 1D-ResNet (GroupNorm) + BiLSTM + DSP/HRV tabular fusion architecture, ONNX export, and a FastAPI WebSocket telemetry backend.

## Benchmark Summary (cudb, 5-Fold StratifiedGroupKFold)
- Windows: 7,070 windows (~2.0% positive rate; 21-34 positives per 1,414-window fold)
- Out-of-fold AUROC: 0.6996 (fold range 0.6138 - 0.8039)
- Out-of-fold PR-AUC: 0.0462 (baseline ~0.02 due to sparse positive labels)

## Quickstart
1. pip install -r requirements.txt
2. python3 -m src.dataset
3. python3 -m src.train
4. python3 -m src.verify_onnx
5. python3 -m uvicorn backend.server:app --reload --port 8000

WebSocket endpoint: ws://127.0.0.1:8000/ws/telemetry (expects JSON with 1250 ECG samples at 250 Hz, returns logit and risk).

## Technical Report
See the paper/ folder for the full PDF and LaTeX source.
