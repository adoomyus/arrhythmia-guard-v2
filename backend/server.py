import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from src.features import extract_window_features

app = FastAPI(title="Arrhythmia Guard v2")
sess = ort.InferenceSession("checkpoints/arrhythmia_guard.onnx", providers=["CPUExecutionProvider"])
scaler = np.load("checkpoints/scaler.npz")


@app.websocket("/ws/telemetry")
async def telemetry(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            payload = await ws.receive_json()
            ecg = np.asarray(payload["ecg"], dtype=np.float32)[None, None, :]
            feat = extract_window_features(ecg[0, 0], fs=250.0)
            feat_norm = ((feat - scaler["mean"]) / np.where(scaler["scale"] < 1e-8, 1.0, scaler["scale"]))[None, :].astype(np.float32)
            logit = float(sess.run(None, {"ecg_window": ecg, "feat_metrics": feat_norm})[0][0])
            risk = float(1.0 / (1.0 + np.exp(-logit)))
            await ws.send_json({"logit": logit, "risk": risk})
    except WebSocketDisconnect:
        return
