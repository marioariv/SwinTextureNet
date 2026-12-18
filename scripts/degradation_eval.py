"""Robustness of trained SR models to degradations they were not trained on (no retraining).

Training used clean LR images: HR -> anti-aliased resize to 64x64. Here the LR test input is generated again from
the HR slice with extra blur and/or noise:
    blur  : Gaussian blur of the HR slice before downsampling (sigma in HR pixels; a smoother reconstruction kernel)
    noise : additive Gaussian noise on the LR image (sigma in HU, converted with the lung window; clipped to [0, 1])
The same noisy inputs (fixed seed per condition) are given to every model. References are retrieved from the clean
pool, as an archive of standard-dose scans would be.

    python scripts/degradation_eval.py --config configs/covid_pretrained.yaml --checkpoints <runs_v2_pt/COVID>

Outputs (<results_dir>/<tag>/): per_slice.csv, per_patient.csv, summary.csv, stats_vs_<highlight>.csv, robustness.png
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from tqdm import tqdm

import _bootstrap  # noqa: F401
from evaluate import ORDER, discover
from stfusion.checkpoint import load_model
from stfusion.data import ProcessedData, degrade
from stfusion.masks import lung_mask
from stfusion.metrics import image_metrics
from stfusion.models import NEEDS_REFERENCES, PAPER_LABELS, build_model
from stfusion.nifti import patient_of
from stfusion.utils import get_device, load_config

# (name, HR blur sigma [px], LR noise sigma [HU])
CONDITIONS = [("clean", 0.0, 0.0), ("noise15", 0.0, 15.0), ("noise30", 0.0, 30.0), ("noise60", 0.0, 60.0),
              ("blur1", 1.0, 0.0), ("blur2", 2.0, 0.0), ("blur1+noise30", 1.0, 30.0)]


def make_lr(hr, lr_size, blur, noise_hu, window, seed):
    rng = np.random.default_rng(seed)
    out = np.empty((len(hr), lr_size, lr_size), np.float32)
    sigma = noise_hu / (window[1] - window[0])
    for k, h in enumerate(hr):
        x = ndi.gaussian_filter(h, blur) if blur > 0 else h
        x = degrade(x, lr_size)
        if sigma > 0:
            x = np.clip(x + rng.normal(0, sigma, x.shape).astype(np.float32), 0, 1)
        out[k] = x
    return out


def predict(model, lr, device, bs):
    preds = []
    with torch.no_grad():
        for s in range(0, len(lr), bs):
            x = torch.from_numpy(lr[s:s + bs])[:, None].to(device)
            preds.append(model(x).float()[:, 0].cpu().numpy())
    return np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoints", help="dir with <Model>/best.pt (default: runs_dir)")
    ap.add_argument("--models", help="comma list (default: every model found)")
    ap.add_argument("--conditions", help="comma list of condition names (default: all)")
    ap.add_argument("--foreign-refs", action="store_true")
    ap.add_argument("--highlight", default="SwinCTextureFusion")
    ap.add_argument("--tag", default="robustness")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--append", action="store_true",
                    help="keep <tag>/per_slice.csv and evaluate only the models (and conditions) not in it yet")
    a = ap.parse_args()

    cfg = load_config(a.config)
    window = cfg["data"]["window"]
    device = get_device(a.device)
    data = ProcessedData(cfg["paths"]["processed_dir"])
    out_dir = os.path.join(cfg["paths"]["results_dir"], a.tag)
    os.makedirs(out_dir, exist_ok=True)
    idx = data.indices("test")
    hr = np.asarray(data.hr[idx], np.float32)
    lr_size = data.meta["lr_size"]
    vid = np.load(os.path.join(data.dir, "volume_ids.npy"))
    patients = [patient_of(data.meta["cases"][int(vid[i])]["name"]) for i in idx]
    lungs = [lung_mask(hr[k], window, np.asarray(data.labels[i])) for k, i in enumerate(idx)]

    found = discover(a.checkpoints or cfg["paths"]["runs_dir"])
    if a.models:
        found = {k: v for k, v in found.items() if k in a.models.split(",")}
    names = ["Bicubic"] + sorted(found, key=lambda n: ORDER.index(n) if n in ORDER else 99)
    conds = [c for c in CONDITIONS if not a.conditions or c[0] in a.conditions.split(",")]

    # inputs, generated once per condition; 'clean' must reproduce the stored LR images
    inputs = {c[0]: make_lr(hr, lr_size, c[1], c[2], window, seed=1000 + i) for i, c in enumerate(conds)}
    if "clean" in inputs:
        err = float(np.abs(inputs["clean"] - np.asarray(data.lr[idx], np.float32)).max())
        print(f"[robust] clean LR vs stored LR: max abs diff {err:.2e}")

    refs_cache, rows, done = None, [], set()
    prev = os.path.join(out_dir, "per_slice.csv")
    if a.append and os.path.exists(prev):
        old = pd.read_csv(prev)
        old = old[old.condition.isin([c[0] for c in conds])]
        rows = old.to_dict("records")
        done = {m for m, g in old.groupby("model") if set(g.condition) >= {c[0] for c in conds}}
        print(f"[robust] --append: keeping {sorted(done)}")
    for name in [n for n in names if n not in done]:
        if name == "Bicubic":
            model = build_model("Bicubic", scale=cfg["data"]["scale"]).to(device)
        else:
            refs = None
            if name in NEEDS_REFERENCES:
                refs_cache = refs_cache or data.refs(pool=cfg["train"].get("reference_pool", "bank"))
                refs = refs_cache
            model, _ = load_model(found[name], device, refs=refs, foreign_refs=a.foreign_refs and refs is not None)
        model.eval()
        for cname, blur, noise in conds:
            pred = predict(model, inputs[cname], device, a.batch_size)
            for k in range(len(idx)):
                m = image_metrics(hr[k], pred[k], "fixed", 1.0)
                lm = lungs[k]
                lse = float(((pred[k] - hr[k])[lm] ** 2).sum()) if lm.any() else np.nan
                rows.append(dict(model=name, condition=cname, blur=blur, noise_hu=noise, index=int(idx[k]),
                                 patient=patients[k], psnr=m["psnr"], ssim=m["ssim"], lung_sse=lse,
                                 lung_px=int(lm.sum())))
            d = [r for r in rows if r["model"] == name and r["condition"] == cname]
            print(f"- {name:18s} {cname:14s} PSNR {np.mean([r['psnr'] for r in d]):.3f} | "
                  f"SSIM {np.mean([r['ssim'] for r in d]):.4f}")
        del model
        pd.DataFrame(rows).to_csv(prev, index=False)  # checkpoint: --append resumes from here
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_slice.csv"), index=False)
    pp = (df.groupby(["condition", "model", "patient"])
          .apply(lambda g: pd.Series(dict(psnr=g.psnr.mean(), ssim=g.ssim.mean(),
                                          lung_psnr=10 * np.log10(g.lung_px.sum() / g.lung_sse.sum()))),
                 include_groups=False).reset_index())
    pp.to_csv(os.path.join(out_dir, "per_patient.csv"), index=False)
    summ = pp.groupby(["condition", "model"])[["psnr", "ssim", "lung_psnr"]].mean().reset_index()
    summ["label"] = summ.model.map(lambda m: PAPER_LABELS.get(m, m))
    summ.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    rng, st = np.random.default_rng(0), []
    if a.highlight in names:
        for cname, *_ in conds:
            sub = pp[pp.condition == cname]
            for other in names:
                if other == a.highlight:
                    continue
                r = dict(condition=cname, baseline=other)
                for k in ("psnr", "lung_psnr", "ssim"):
                    pv = sub.pivot(index="patient", columns="model", values=k)
                    d = (pv[a.highlight] - pv[other]).values
                    lo, hi = np.percentile(rng.choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
                    r.update({f"delta_{k}": d.mean(), f"delta_{k}_ci_lo": lo, f"delta_{k}_ci_hi": hi,
                              f"{k}_patients_better": f"{int((d > 0).sum())}/{len(d)}"})
                st.append(r)
        pd.DataFrame(st).to_csv(os.path.join(out_dir, f"stats_vs_{a.highlight}.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, cs in ((axs[0], "noise", ["clean", "noise15", "noise30", "noise60"]),
                        (axs[1], "blur", ["clean", "blur1", "blur2"])):
        cs = [c for c in cs if c in set(summ.condition)]
        for name in names:
            if name in ("Bicubic", "SRCNN"):
                continue
            y = [summ[(summ.condition == c) & (summ.model == name)].psnr.iloc[0] for c in cs]
            ax.plot(range(len(cs)), y, marker="o", lw=2.2 if name == a.highlight else 1,
                    label=PAPER_LABELS.get(name, name))
        ax.set_xticks(range(len(cs)), cs)
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(f"{cfg['name']}: {key}")
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "robustness.png"), dpi=200)
    fig.savefig(os.path.join(out_dir, "robustness.pdf"))

    pd.set_option("display.width", 200)
    print("\nPSNR (dB), mean over patients:\n" +
          summ.pivot(index="model", columns="condition", values="psnr")[[c[0] for c in conds]].round(3).to_string())
    if st:
        s = pd.DataFrame(st)
        print(f"\n{a.highlight} minus baseline (whole-image PSNR, patient level):\n" +
              s[["condition", "baseline", "delta_psnr", "delta_psnr_ci_lo", "delta_psnr_ci_hi",
                 "psnr_patients_better"]].round(3).to_string(index=False))
    print(f"\n[robust] results in {out_dir}")


if __name__ == "__main__":
    main()
