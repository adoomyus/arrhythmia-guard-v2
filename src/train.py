import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from src.model import ShockGuardNet


def main():
    d = np.load("data/processed/cudb_windows.npz", allow_pickle=True)
    Xw, Xf, y, g = d["X_wave"], d["X_feat"], d["y"], d["groups"]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cv = StratifiedGroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y), dtype=np.float32)

    best_auc = -1.0
    best_state = None
    best_scaler = None

    for fold, (tr, va) in enumerate(cv.split(Xw, y, g), start=1):
        scaler = StandardScaler()
        Xf_tr = scaler.fit_transform(Xf[tr]).astype(np.float32)
        Xf_va = scaler.transform(Xf[va]).astype(np.float32)

        model = ShockGuardNet(feat_dim=Xf.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        pos_ratio = (y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())
        pos_w = torch.tensor([min(float(pos_ratio), 10.0)], device=device, dtype=torch.float32)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        bs = 64
        for ep in range(1, 16):
            model.train()
            idx = np.random.permutation(tr)
            for i in range(0, len(idx), bs):
                b = idx[i : i + bs]
                opt.zero_grad()
                logits = model(
                    torch.from_numpy(Xw[b]).to(device),
                    torch.from_numpy(Xf_tr[np.searchsorted(tr, b) if False else np.arange(len(b))]).to(device)
                    if False
                    else torch.from_numpy(scaler.transform(Xf[b]).astype(np.float32)).to(device),
                )
                loss = crit(logits, torch.from_numpy(y[b]).float().to(device))
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(
                torch.from_numpy(Xw[va]).to(device),
                torch.from_numpy(Xf_va).to(device),
            )
            probs = torch.sigmoid(logits).cpu().numpy()
        oof_probs[va] = probs
        print(f"Fold {fold} AUROC={roc_auc_score(y[va], probs):.4f} PR-AUC={average_precision_score(y[va], probs):.4f}")

        fold_auc = roc_auc_score(y[va], probs)
        if fold_auc > best_auc:
            best_auc = fold_auc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_scaler = scaler

    oof_auc = roc_auc_score(y, oof_probs)
    oof_pr = average_precision_score(y, oof_probs)
    print(f"OOF AUROC={oof_auc:.4f} | OOF PR-AUC={oof_pr:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(best_state, "checkpoints/best_model.pt")
    np.savez("checkpoints/scaler.npz", mean=best_scaler.mean_, scale=best_scaler.scale_)

    export_model = ShockGuardNet(feat_dim=Xf.shape[1])
    export_model.load_state_dict(best_state)
    export_model.eval()
    dummy_ecg = torch.randn(1, 1, Xw.shape[-1])
    dummy_feat = torch.randn(1, Xf.shape[1])
    torch.onnx.export(
        export_model,
        (dummy_ecg, dummy_feat),
        "checkpoints/arrhythmia_guard.onnx",
        input_names=["ecg_window", "feat_metrics"],
        output_names=["logits"],
        opset_version=14,
    )
    print("Exported checkpoints/arrhythmia_guard.onnx")


if __name__ == "__main__":
    main()
