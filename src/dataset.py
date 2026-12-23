import glob
import os
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, resample_poly
from src.features import extract_window_features

SHOCK_TOKENS = ("VF", "VFIB", "VFL", "VT", "[")


def bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    b, a = butter(3, [0.5 / (fs / 2), 35.0 / (fs / 2)], btype="band")
    return filtfilt(b, a, x).astype(np.float32)


def build_cudb_dataset(raw_dir: str, out_path: str, win_sec: float = 5.0, step_sec: float = 2.5):
    X_wave, X_feat, y_list, groups = [], [], [], []
    headers = sorted(glob.glob(os.path.join(raw_dir, "**", "*.hea"), recursive=True))

    for hea in headers:
        rec_id = os.path.splitext(os.path.basename(hea))[0]
        rec_path = os.path.splitext(hea)[0]
        rec = wfdb.rdrecord(rec_path)
        fs = float(rec.fs)
        sig = rec.p_signal[:, 0].astype(np.float32)
        sig = np.nan_to_num(sig)

        target_fs = 250.0
        if int(fs) != int(target_fs):
            sig = resample_poly(sig, int(target_fs), int(fs)).astype(np.float32)
            scale_fs = target_fs / fs
        else:
            scale_fs = 1.0

        sig = bandpass(sig, target_fs)

        shock_samples = []
        try:
            ann = wfdb.rdann(rec_path, "atr")
            for s, sym, aux in zip(ann.sample, ann.symbol, ann.aux_note):
                tag = f"{sym} {(aux or '')}".upper()
                if any(tok in tag for tok in SHOCK_TOKENS):
                    shock_samples.append(int(s * scale_fs))
        except Exception:
            pass

        win_len = int(win_sec * target_fs)
        step_len = int(step_sec * target_fs)

        for start in range(0, len(sig) - win_len + 1, step_len):
            end = start + win_len
            label = 1 if any(start <= sp < end + int(2.0 * target_fs) for sp in shock_samples) else 0
            seg = sig[start:end]
            X_wave.append(seg[None, :])
            X_feat.append(extract_window_features(seg, fs=target_fs))
            y_list.append(label)
            groups.append(rec_id)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        X_wave=np.asarray(X_wave, dtype=np.float32),
        X_feat=np.asarray(X_feat, dtype=np.float32),
        y=np.asarray(y_list, dtype=np.int64),
        groups=np.asarray(groups),
    )
    print(f"Saved {len(y_list)} windows -> {out_path} (pos_rate={np.mean(y_list):.3f})")


if __name__ == "__main__":
    build_cudb_dataset("data/raw/cudb", "data/processed/cudb_windows.npz")
