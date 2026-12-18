"""Region-restricted image metrics from saved predictions (no inference).

Regions (stfusion/masks.py, computed on the HR slice): whole image, body, lung, lung boundary (+-3 px), lesion and
lesion boundary (tumour for NSCLC, infection for COVID-19; slices with >= 20 lesion pixels).
Metrics per region: PSNR (R = 1, pixel-pooled MSE), SSIM (mean of the SSIM map inside the region), gradient error
(mean |Sobel magnitude(SR) - Sobel magnitude(HR)| inside the region, lower is better).

    python scripts/region_metrics.py --config configs/covid_pretrained.yaml --eval-dir <results>/eval_sctf

Inputs: <eval-dir>/preds/<Model>.npy and test_indices.npy (written by evaluate.py).
Outputs (<eval-dir>/regions/): per_slice.csv, per_patient.csv, summary.csv, stats_vs_<highlight>.csv,
table_regions.tex, masks_check.png.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
from tqdm import tqdm

import _bootstrap  # noqa: F401
from stfusion.data import ProcessedData
from stfusion.masks import regions
from stfusion.models import PAPER_LABELS
from stfusion.nifti import patient_of
from stfusion.utils import load_config

REGIONS = ["image", "body", "lung", "lung_boundary", "lesion", "lesion_boundary"]


def grad_mag(x):
    return np.hypot(ndi.sobel(x, 0), ndi.sobel(x, 1))


def mask_figure(path, hr, masks_list, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(hr), figsize=(3.2 * len(hr), 3.4))
    for ax, img, m in zip(np.atleast_1d(axs), hr, masks_list):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.contour(m["lung"], [0.5], colors="cyan", linewidths=0.8)
        ax.contour(m["body"], [0.5], colors="yellow", linewidths=0.6)
        if "lesion" in m:
            ax.contour(m["lesion"], [0.5], colors="red", linewidths=0.8)
        ax.axis("off")
    fig.suptitle(title + "  (cyan lung, yellow body, red lesion)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bootstrap_ci(d, rng, n=10000):
    boots = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return np.percentile(boots, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--highlight", default="SwinCTextureFusion")
    ap.add_argument("--models", help="comma list (default: every preds/*.npy)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    window = cfg["data"]["window"]
    data = ProcessedData(cfg["paths"]["processed_dir"])
    idx = np.load(os.path.join(a.eval_dir, "test_indices.npy"))
    assert np.array_equal(idx, data.indices("test")), "test_indices.npy does not match this config's test split"
    names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(a.eval_dir, "preds", "*.npy")))
    if a.models:
        names = [n for n in names if n in a.models.split(",")]
    out_dir = os.path.join(a.eval_dir, "regions")
    os.makedirs(out_dir, exist_ok=True)
    vid = np.load(os.path.join(data.dir, "volume_ids.npy"))
    cases = data.meta["cases"]

    # ---- regions (HR only, shared by every model)
    hr = np.asarray(data.hr[idx], np.float32)
    lab = np.asarray(data.labels[idx])
    masks = [regions(hr[k], window, lab[k]) for k in tqdm(range(len(idx)), desc="[regions] masks")]
    g_hr = np.stack([grad_mag(h) for h in hr])
    # sanity figure: lesion slices first, then random ones
    with_les = [k for k, m in enumerate(masks) if "lesion" in m]
    rng = np.random.default_rng(0)
    pick = (with_les[:: max(1, len(with_les) // 3)][:3] + list(rng.choice(len(idx), 3, replace=False)))[:6]
    mask_figure(os.path.join(out_dir, "masks_check.png"), hr[pick], [masks[k] for k in pick], cfg["name"])
    frac = {r: np.mean([m[r].mean() for m in masks if r in m]) for r in REGIONS}
    print("[regions] mean area fraction:", {r: round(v, 3) for r, v in frac.items()},
          f"| lesion slices {len(with_les)}/{len(idx)}")

    rows = []
    for name in names:
        pred = np.load(os.path.join(a.eval_dir, "preds", f"{name}.npy"), mmap_mode="r")
        assert pred.shape[0] == len(idx), f"{name}: {pred.shape[0]} predictions for {len(idx)} slices"
        for k in tqdm(range(len(idx)), desc=f"[regions] {name}", leave=False):
            p = np.asarray(pred[k], np.float32)
            _, smap = structural_similarity(hr[k], p, data_range=1.0, full=True)
            se = (p - hr[k]) ** 2
            ge = np.abs(grad_mag(p) - g_hr[k])
            i = int(idx[k])
            for r, m in masks[k].items():
                n = int(m.sum())
                if n == 0:
                    continue
                rows.append(dict(model=name, index=i, patient=patient_of(cases[int(vid[i])]["name"]), region=r,
                                 n_px=n, sse=float(se[m].sum()), ssim_sum=float(smap[m].sum()),
                                 gerr_sum=float(ge[m].sum())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_slice.csv"), index=False)

    def agg(g):
        n = g.n_px.sum()
        mse = g.sse.sum() / n
        return pd.Series(dict(psnr=10 * np.log10(1.0 / mse), ssim=g.ssim_sum.sum() / n, grad_err=g.gerr_sum.sum() / n,
                              n_slices=len(g)))

    pp = df.groupby(["region", "model", "patient"]).apply(agg, include_groups=False).reset_index()
    pp.to_csv(os.path.join(out_dir, "per_patient.csv"), index=False)
    summ = pp.groupby(["region", "model"])[["psnr", "ssim", "grad_err"]].mean().reset_index()
    summ["label"] = summ.model.map(lambda m: PAPER_LABELS.get(m, m))
    summ.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # ---- patient-level comparison of the highlight model with every other model, per region
    st = []
    rng = np.random.default_rng(0)
    for r in REGIONS:
        sub = pp[pp.region == r]
        if sub.empty or a.highlight not in set(sub.model):
            continue
        for other in names:
            if other == a.highlight:
                continue
            row = dict(region=r, baseline=other, label=PAPER_LABELS.get(other, other))
            for k in ("psnr", "ssim", "grad_err"):
                pv = sub.pivot(index="patient", columns="model", values=k)
                d = (pv[a.highlight] - pv[other]).dropna().values
                lo, hi = bootstrap_ci(d, rng)
                better = (d > 0) if k != "grad_err" else (d < 0)
                row.update({f"delta_{k}": d.mean(), f"delta_{k}_ci_lo": lo, f"delta_{k}_ci_hi": hi,
                            f"{k}_patients_better": f"{int(better.sum())}/{len(d)}"})
            st.append(row)
    st = pd.DataFrame(st)
    st.to_csv(os.path.join(out_dir, f"stats_vs_{a.highlight}.csv"), index=False)

    # ---- LaTeX: PSNR per region (patient mean), best in bold
    piv = summ.pivot(index="model", columns="region", values="psnr")[[r for r in REGIONS if r in set(summ.region)]]
    order = piv["image"].sort_values().index if "image" in piv else piv.index
    hdr = {"image": "Image", "body": "Body", "lung": "Lung", "lung_boundary": "Lung bound.", "lesion": "Lesion",
           "lesion_boundary": "Lesion bound."}
    lines = ["\\begin{tabularx}{\\textwidth}{l" + "C" * piv.shape[1] + "}", "\\toprule",
             "\\textbf{Model} & " + " & ".join(f"\\textbf{{{hdr[c]}}}" for c in piv.columns) + " \\\\", "\\midrule"]
    for m in order:
        cells = [(f"\\textbf{{{v:.2f}}}" if np.isclose(v, piv[c].max()) else f"{v:.2f}") for c, v in piv.loc[m].items()]
        lines.append(f"{PAPER_LABELS.get(m, m)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}"]
    with open(os.path.join(out_dir, "table_regions.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    pd.set_option("display.width", 200)
    print("\nPSNR (dB) per region, mean over patients:\n" + piv.loc[order[::-1]].round(3).to_string())
    if not st.empty:
        cols = ["region", "baseline", "delta_psnr", "delta_psnr_ci_lo", "delta_psnr_ci_hi", "psnr_patients_better",
                "delta_ssim", "delta_grad_err", "grad_err_patients_better"]
        print(f"\n{a.highlight} minus baseline (patient level):\n" + st[cols].round(4).to_string(index=False))
    print(f"\n[regions] results in {out_dir}")


if __name__ == "__main__":
    main()
