import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("checkpoints/arrhythmia_guard.onnx", providers=["CPUExecutionProvider"])
ecg = np.random.randn(1, 1, 1250).astype(np.float32)
feat = np.random.randn(1, 5).astype(np.float32)
out = sess.run(None, {"ecg_window": ecg, "feat_metrics": feat})
print("ONNX output shape:", out[0].shape, "logit:", float(out[0][0]))
