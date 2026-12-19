"""LPIPS (AlexNet, Zhang et al. 2018) of the saved test predictions of evaluate.py.

    python scripts/lpips_eval.py --config configs/nsclc.yaml --tag eval

Reads <results_dir>/<tag>/preds/<Model>.npy and test_indices.npy, writes lpips_per_image.csv,
lpips_per_patient.csv and lpips_summary.csv in the same folder. Lower LPIPS = perceptually closer to HR.
"""
import argparse
import glob
import os

import lpips
import numpy as np
import pandas as pd
import torch

import _bootstrap  # noqa: F401
from stfusion.data import ProcessedData
from stfusion.utils import get_device, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = get_device(a.device)
    data = ProcessedData(cfg["paths"]["processed_dir"])
    out = os.path.join(cfg["paths"]["results_dir"], a.tag)
    idx = np.load(os.path.join(out, "test_indices.npy"))
    hr = np.asarray(data.hr[idx], dtype=np.float32)
    net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    def to_t(x):  # (N,H,W) in [0,1] -> (N,3,H,W) in [-1,1]
        x = torch.from_numpy(np.clip(x, 0, 1)).to(device)
        return (x * 2 - 1).unsqueeze(1).repeat(1, 3, 1, 1)

    rows = []
    for p in sorted(glob.glob(os.path.join(out, "preds", "*.npy"))):
        name = os.path.splitext(os.path.basename(p))[0]
        pred = np.load(p).reshape(hr.shape)
        vals = []
        with torch.no_grad():
            for s in range(0, len(hr), a.batch):
                vals.append(net(to_t(pred[s:s + a.batch]), to_t(hr[s:s + a.batch])).flatten().cpu().numpy())
        for i, v in zip(idx, np.concatenate(vals)):
            rows.append({"model": name, "index": int(i), "lpips": float(v)})
        print(f"{name:22s} LPIPS {np.mean(np.concatenate(vals)):.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "lpips_per_image.csv"), index=False)
    cases = data.meta.get("cases")
    if cases:
        from stfusion.nifti import patient_of
        vid = np.load(os.path.join(data.dir, "volume_ids.npy"))
        df["patient"] = df["index"].map({int(i): patient_of(cases[int(vid[i])]["name"]) for i in idx})
        df.groupby(["patient", "model"])["lpips"].mean().reset_index().to_csv(
            os.path.join(out, "lpips_per_patient.csv"), index=False)
    df.groupby("model")["lpips"].agg(["mean", "std"]).reset_index().to_csv(
        os.path.join(out, "lpips_summary.csv"), index=False)


if __name__ == "__main__":
    main()
