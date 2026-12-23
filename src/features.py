import numpy as np
from scipy.signal import welch


def extract_window_features(ecg: np.ndarray, fs: float = 250.0) -> np.ndarray:
    x = np.asarray(ecg, dtype=np.float32).ravel()
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-8))
    coastline = float(np.mean(np.abs(np.diff(x))))
    kurt = float(np.mean(((x - x.mean()) / (x.std() + 1e-8)) ** 4))

    freqs, psd = welch(x, fs=fs, nperseg=min(len(x), int(fs * 2)))
    total_p = float(np.sum(psd) + 1e-8)
    vf_band = float(np.sum(psd[(freqs >= 3.0) & (freqs <= 9.0)]) / total_p)
    low_band = float(np.sum(psd[(freqs >= 0.5) & (freqs < 3.0)]) / total_p)

    return np.array([rms, coastline, kurt, vf_band, low_band], dtype=np.float32)
