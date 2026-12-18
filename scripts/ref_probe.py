"""Inference-time probe of the reference branch of a trained reference-based model (no retraining).

The trained network is evaluated on the test set with the reference it receives replaced:
    psnr      the reference it was trained with (most similar slice of another patient, by PSNR at LR)
    random    a random slice of another patient
    zero      an all-zero reference (no information)
    adjacent  HR of the neighbouring slice of the SAME patient (the next/previous lung slice kept in the data)
    oracle    HR of the target slice itself (upper bound: a perfectly aligned reference)

If 'random' and 'zero' score like 'psnr', the network ignores the reference; if 'oracle' or 'adjacent' score clearly
higher, the network can use a reference and the limit is the inter-patient retrieval.

    python scripts/ref_probe.py --config configs/covid_pretrained.yaml --checkpoint <runs>/SwinCTextureFusion/best.pt
    python scripts/ref_probe.py --config configs/nsclc.yaml --checkpoint <covid runs>/SwinCTextureFusion/best.pt \
        --foreign-refs --tag ref_probe_covidpt_on_nsclc

Outputs (<results_dir>/<tag>/): per_image.csv, per_patient.csv, summary.csv (mean and patient-level delta vs psnr).
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import _bootstrap  # noqa: F401
from stfusion.checkpoint import load_model
from stfusion.data import ProcessedData, prepare_dataset
from stfusion.metrics import image_metrics
from stfusion.nifti import patient_of
from stfusion.utils import get_device, load_config

MODES = ["psnr", "random", "zero", "adjacent", "oracle"]


def neighbour_indices(idx, vid):
    """For every global index, the closest other slice of the same volume (next one, else previous)."""
    out = np.empty(len(idx), np.int64)
    n = len(vid)
    for k, i in enumerate(idx):
        if i + 1 < n and vid[i + 1] == vid[i]:
            out[k] = i + 1
        elif i - 1 >= 0 and vid[i - 1] == vid[i]:
            out[k] = i - 1
        else:
            out[k] = i  # single-slice volume: fall back to itself (counted below)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--foreign-refs", action="store_true", help="checkpoint trained on another cohort")
    ap.add_argument("--tag", default="ref_probe")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    cfg = load_config(a.config)
    device = get_device(a.device)
    prepare_dataset(cfg)
    data = ProcessedData(cfg["paths"]["processed_dir"])
    refs = data.refs(pool=cfg["train"].get("reference_pool", "bank"))
    model, info = load_model(a.checkpoint, device, refs=refs, foreign_refs=a.foreign_refs)
    if not getattr(model, "uses_references", False) or not hasattr(model, "select_reference"):
        raise SystemExit(f"{info['model_name']} has no swappable reference branch")
    out_dir = os.path.join(cfg["paths"]["results_dir"], a.tag)
    os.makedirs(out_dir, exist_ok=True)

    idx = data.indices("test")
    vid = np.load(os.path.join(data.dir, "volume_ids.npy"))
    nb = neighbour_indices(idx, vid)
    print(f"[probe] {info['model_name']} | {len(idx)} test slices | adjacent = itself for {(nb == idx).sum()} slices")
    cases = data.meta["cases"]
    patient = {int(i): patient_of(cases[int(vid[i])]["name"]) for i in idx}
    rmode, frange = cfg["eval"].get("metric_range", "hr"), cfg["eval"].get("fixed_range", 1.0)
    groups = torch.from_numpy(data.slice_groups())
    original = model.select_reference

    rows = []
    for mode in [m.strip() for m in a.modes.split(",")]:
        if mode in ("psnr", "random"):
            model.ref_mode = mode
            model.select_reference = original
            if mode == "random":
                model._gen.manual_seed(0)
        for s in tqdm(range(0, len(idx), a.batch_size), desc=f"[probe] {mode}", leave=False):
            bi = idx[s:s + a.batch_size]
            x = torch.from_numpy(np.asarray(data.lr[bi], dtype=np.float32))[:, None].to(device)
            if mode in ("zero", "adjacent", "oracle"):
                src = {"zero": None, "adjacent": nb[s:s + a.batch_size], "oracle": bi}[mode]
                ref = (torch.zeros(len(bi), 1, *data.hr.shape[1:]) if src is None
                       else torch.from_numpy(np.asarray(data.hr[src], dtype=np.float32))[:, None]).to(device)
                model.select_reference = lambda x_, exclude=None, r=ref: (None, r.to(dtype=x_.dtype))
            with torch.no_grad():
                pred = model(x, exclude=groups[bi].to(device)).float()[:, 0].cpu().numpy()
            for k, i in enumerate(bi):
                m = image_metrics(np.asarray(data.hr[i], dtype=np.float32), pred[k], rmode, frange)
                rows.append(dict(mode=mode, index=int(i), patient=patient[int(i)], **m))
        model.select_reference = original
        d = pd.DataFrame([r for r in rows if r["mode"] == mode])
        print(f"- {mode:9s} PSNR {d.psnr.mean():.4f} dB | SSIM {d.ssim.mean():.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_image.csv"), index=False)
    pp = df.groupby(["patient", "mode"])[["psnr", "ssim"]].mean().reset_index()
    pp.to_csv(os.path.join(out_dir, "per_patient.csv"), index=False)
    pv = pp.pivot(index="patient", columns="mode", values="psnr")
    rng = np.random.default_rng(0)
    summ = []
    for mode in df["mode"].unique():
        d = df[df["mode"] == mode]
        r = dict(mode=mode, psnr_mean=d.psnr.mean(), ssim_mean=d.ssim.mean(), n=len(d))
        if "psnr" in pv and mode != "psnr":
            dd = (pv[mode] - pv["psnr"]).values
            boots = rng.choice(dd, size=(10000, len(dd)), replace=True).mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            r.update(delta_psnr_patient_mean=dd.mean(), delta_psnr_patient_ci95_lo=lo, delta_psnr_patient_ci95_hi=hi,
                     patients_better=f"{int((dd > 0).sum())}/{len(dd)}")
        summ.append(r)
    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print("\n" + summary.round(4).to_string(index=False))
    print(f"\n[probe] results in {out_dir}")


if __name__ == "__main__":
    main()
