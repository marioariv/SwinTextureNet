"""Generate paper figures from the outputs of evaluate.py (CPU only, no re-inference).

    python scripts/make_figures.py --config configs/covid.yaml
    python scripts/make_figures.py --config configs/covid.yaml --cases best,random,1234 --patches
    python scripts/make_figures.py --config configs/covid.yaml --histories D:/drive/Articulos/COVID

Figures go to <results_dir>/<tag>/figures/ as PNG (300 dpi) + PDF:
    training_curves      train/val loss per model (small multiples)
    metrics_bars         mean PSNR and SSIM with 95% CI
    metrics_distribution per-slice PSNR / SSIM box plots
    delta_vs_highlight   paired per-slice PSNR/SSIM gain of the highlight model over each baseline
    efficiency           PSNR vs parameters and vs inference time
    case_<slice>         LR / HR / every model + |error| maps + zoomed regions
    patches/             per-patch grids + patch_metrics.csv (as in inferencia.ipynb), with --patches
    seg_dice, seg_case_<slice>   downstream segmentation (if evaluate.py ran the U-Net)
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import _bootstrap  # noqa: F401
from stfusion.data import ProcessedData
from stfusion.metrics import image_metrics
from stfusion.models import PAPER_LABELS
from stfusion.plotting import (ACCENT, ERROR_CMAP, NEUTRAL, SECOND, TEXT2, color_for, display_window, save,
                               set_style)
from stfusion.utils import load_config

HIST_ALIASES = {"SRResNetDense": "SRResNet", "model_STFusionNet": "STFusionNet"}


def lab(n):
    return PAPER_LABELS.get(n, n)


# ----------------------------------------------------------------------------- training curves
def load_histories(dirs):
    hist = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*", "history.json")):
            hist[os.path.basename(os.path.dirname(p))] = p
        for p in glob.glob(os.path.join(d, "*_history.json")):  # notebook naming
            n = os.path.basename(p)[: -len("_history.json")]
            hist.setdefault(HIST_ALIASES.get(n, n), p)
    out = {}
    for n, p in hist.items():
        with open(p, encoding="utf-8") as f:
            h = json.load(f)
        if h.get("epochs") and "train_loss" in h["epochs"][0] and n != "UNet":
            out[n] = h
    return out


def fig_training_curves(hists, order, out):
    names = [n for n in order if n in hists] + [n for n in hists if n not in order]
    if not names:
        return print("[fig] no training histories found, skipping training_curves")
    cols = min(4, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols + 0.5, 1.9 * rows + 0.4), squeeze=False)
    for ax, n in zip(axes.flat, names):
        ep = [e["epoch"] for e in hists[n]["epochs"]]
        ax.plot(ep, [e["train_loss"] for e in hists[n]["epochs"]], color=ACCENT, label="train")
        ax.plot(ep, [e["val_loss"] for e in hists[n]["epochs"]], color=SECOND, label="validation")
        be = hists[n].get("best_epoch")
        if be:
            ax.axvline(be, color=TEXT2, lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_title(lab(n))
        ax.grid(True, axis="y")
        ax.set_xlabel("epoch")
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    loss = {hists[n].get("loss", "mse") for n in names}
    axes[0, 0].set_ylabel(f"{'/'.join(sorted(loss)).upper()} loss (log)")
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, os.path.join(out, "training_curves"))


# ----------------------------------------------------------------------------- summary charts
def fig_metric_bars(summary, hl, out):
    s = summary.copy()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(s) + 1.0))
    for ax, k, unit in zip(axes, ("psnr", "ssim"), ("PSNR (dB)", "SSIM")):
        d = s.sort_values(f"{k}_mean")
        y = np.arange(len(d))
        ax.barh(y, d[f"{k}_mean"], xerr=d[f"{k}_ci95"], height=0.62,
                color=[color_for(n, hl) for n in d.model], error_kw=dict(ecolor=TEXT2, lw=0.8, capsize=2))
        ax.set_yticks(y, [lab(n) for n in d.model])
        lo = d[f"{k}_mean"].min() - 3 * d[f"{k}_ci95"].max()
        hi = d[f"{k}_mean"].max() + 3 * d[f"{k}_ci95"].max()
        pad = (hi - lo) * 0.25
        ax.set_xlim(lo - pad, hi + pad)
        for yy, v in zip(y, d[f"{k}_mean"]):
            ax.text(v + (hi - lo) * 0.06, yy, f"{v:.2f}" if k == "psnr" else f"{v:.4f}", va="center",
                    fontsize=7, color=TEXT2)
        ax.set_xlabel(f"{unit}, mean ± 95% CI")
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, os.path.join(out, "metrics_bars"))


def fig_distributions(df, order, hl, out):
    names = [n for n in order if n in df.model.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(names) + 1.0))
    for ax, k, unit in zip(axes, ("psnr", "ssim"), ("PSNR (dB)", "SSIM")):
        data = [df[df.model == n][k].replace([np.inf, -np.inf], np.nan).dropna().values for n in names]
        bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.5), whiskerprops=dict(color=TEXT2, lw=0.8),
                        capprops=dict(color=TEXT2, lw=0.8), boxprops=dict(lw=0))
        for patch, n in zip(bp["boxes"], names):
            patch.set_facecolor(color_for(n, hl))
        ax.set_yticks(range(1, len(names) + 1), [lab(n) for n in names])
        ax.set_xlabel(f"{unit} per test slice")
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, os.path.join(out, "metrics_distribution"))


def fig_delta(df, order, hl, out):
    if hl not in df.model.unique():
        return
    others = [n for n in order if n in df.model.unique() and n != hl]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(others) + 1.1))
    for ax, k, unit in zip(axes, ("psnr", "ssim"), ("Δ PSNR (dB)", "Δ SSIM")):
        piv = df.pivot(index="index", columns="model", values=k).replace([np.inf, -np.inf], np.nan)
        data = [(piv[hl] - piv[o]).dropna().values for o in others]
        bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.5), whiskerprops=dict(color=TEXT2, lw=0.8),
                        capprops=dict(color=TEXT2, lw=0.8), boxprops=dict(lw=0))
        for p in bp["boxes"]:
            p.set_facecolor(ACCENT)
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_yticks(range(1, len(others) + 1), [f"vs {lab(o)}" for o in others])
        for i, d in enumerate(data, 1):
            ax.text(1.0, i, f"{100 * np.mean(d > 0):.0f}% better", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=7, color=TEXT2)
        ax.set_xlabel(f"{unit} = {lab(hl)} − baseline, per slice")
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, os.path.join(out, "delta_vs_highlight"), bbox_inches="tight")  # "% better" labels sit outside the axes


# label offsets (points) for the efficiency plot, tuned for the paper figure; other models use (5, 3)
EFF_OFFSETS = {
    "params": {"SwinIR": (-6, 4, "right"), "SwinTextureNetRef": (0, 8, "center"), "SwinIR_boost": (-8, -12, "right"),
               "RCAN": (6, -3, "left"), "STFusionNet": (-6, 5, "right"), "SRResNet": (-6, -3, "right"),
               "EDSR": (6, -3, "left")},
    "time_ms_per_img": {"SwinTextureNetRef": (-6, 8, "right"), "SwinIR_boost": (-8, -12, "right"),
                        "SwinIR": (-6, 4, "right"), "RCAN": (-6, -3, "right"), "STFusionNet": (6, -3, "left"),
                        "EDSR": (4, 6, "left"), "SRResNet": (-6, -3, "right")},
}


def fig_efficiency(summary, hl, out):
    s = summary[summary.model != "Bicubic"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, col, xl in zip(axes, ("params", "time_ms_per_img"), ("trainable parameters", "inference time (ms / slice)")):
        for _, r in s.iterrows():
            ax.scatter(r[col], r["psnr_mean"], s=46, color=color_for(r.model, hl), edgecolor="white", lw=1.5,
                       zorder=3)
            dx, dy, ha = EFF_OFFSETS.get(col, {}).get(r.model, (5, 3, "left"))
            far = abs(dx) > 6 or abs(dy) > 8
            ax.annotate(lab(r.model), (r[col], r["psnr_mean"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7, color=TEXT2, ha=ha, va="center" if dy < 0 else "baseline",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=TEXT2, shrinkA=0, shrinkB=3) if far else None)
        ax.set_xscale("log")
        ax.set_xlabel(xl + " (log)")
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("PSNR (dB)")
    fig.tight_layout()
    save(fig, os.path.join(out, "efficiency"))


# ----------------------------------------------------------------------------- qualitative
def fig_case(pos, gidx, data, preds, names, hl, coords, ps, out, rmode, frange):
    hr = np.asarray(data.hr[gidx], dtype=np.float32)
    lr = np.asarray(data.lr[gidx], dtype=np.float32)
    f = hr.shape[0] // lr.shape[0]
    lr_up = np.kron(lr, np.ones((f, f), dtype=np.float32))  # nearest, for display only
    vmin, vmax = display_window(hr)
    errs = {n: np.abs(hr - preds[n][pos].astype(np.float32)) for n in names}
    allerr = np.concatenate([e.ravel() for e in errs.values()])
    allerr = allerr[np.isfinite(allerr)]
    # shared scale, robust to a diverged model: 99th percentile of the per-model 99.5th percentiles' median
    per_model = [np.percentile(e[np.isfinite(e)], 99.5) for e in errs.values() if np.isfinite(e).any()]
    emax = float(np.median(per_model)) if per_model else 1.0
    emax = emax if np.isfinite(emax) and emax > 0 else 1.0

    cols = ["LR (input)", "HR (ground truth)"] + names
    n = len(cols)
    nz = len(coords)
    fig, axes = plt.subplots(2 + nz, n, figsize=(1.45 * n, 1.5 * (2 + nz) + 0.3), squeeze=False)
    for j, c in enumerate(cols):
        img = lr_up if j == 0 else hr if j == 1 else preds[c][pos].astype(np.float32)
        if j < 2:
            title = c
        else:
            m = image_metrics(hr, img, rmode, frange)
            title = f"{lab(c)}\n{m['psnr']:.2f} dB / {m['ssim']:.4f}"
        ax = axes[0, j]
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=7, color=ACCENT if c == hl else "black",
                     fontweight="bold" if c == hl else "normal")
        if j == 1:
            for (y, x), ls in zip(coords, ("-", "--", ":", "-.")):
                ax.add_patch(Rectangle((x, y), ps, ps, fill=False, ec=ACCENT, lw=1, ls=ls))
        ax_e = axes[1, j]
        if j >= 2:
            im = ax_e.imshow(errs[c], cmap=ERROR_CMAP, vmin=0, vmax=emax)
        for r, (y, x) in enumerate(coords):
            axes[2 + r, j].imshow(img[y:y + ps, x:x + ps], cmap="gray", vmin=vmin, vmax=vmax,
                                  interpolation="nearest")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[1, 0].text(0.5, 0.5, "|HR − SR|", ha="center", va="center", transform=axes[1, 0].transAxes,
                    color=TEXT2)
    for r, (y, x) in enumerate(coords):
        axes[2 + r, 0].set_ylabel(f"zoom y={y}, x={x}", fontsize=6, color=TEXT2)
    fig.subplots_adjust(wspace=0.03, hspace=0.12, right=0.93)
    cax = fig.add_axes([0.945, 0.55, 0.008, 0.18])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=6)
    save(fig, os.path.join(out, f"case_{gidx}"))


def patch_grids(pos, gidx, data, preds, names, ps, out, rmode, frange):
    """Equivalent of compare_models_by_patches() in inferencia.ipynb."""
    hr = np.asarray(data.hr[gidx], dtype=np.float32)
    H, W = hr.shape
    vmin, vmax = display_window(hr)
    pdir = os.path.join(out, f"patches_{gidx}")
    rows = []
    for y in range(0, H - ps + 1, ps):
        for x in range(0, W - ps + 1, ps):
            h = hr[y:y + ps, x:x + ps]
            cols = 3
            nimg = 1 + len(names)
            fig, axes = plt.subplots(int(np.ceil(nimg / cols)), cols, figsize=(6, 2.1 * np.ceil(nimg / cols)),
                                     squeeze=False)
            axes.flat[0].imshow(h, cmap="gray", vmin=vmin, vmax=vmax)
            axes.flat[0].set_title(f"HR (y={y}, x={x})", fontsize=7)
            for k, n in enumerate(names, 1):
                p = preds[n][pos].astype(np.float32)[y:y + ps, x:x + ps]
                m = image_metrics(h, p, rmode, frange)
                rows.append(dict(slice=gidx, patch_y=y, patch_x=x, model=n, psnr=m["psnr"], ssim=m["ssim"]))
                axes.flat[k].imshow(p, cmap="gray", vmin=vmin, vmax=vmax)
                axes.flat[k].set_title(f"{lab(n)}\n{m['psnr']:.2f} dB / {m['ssim']:.4f}", fontsize=7)
            for ax in axes.flat:
                ax.axis("off")
            fig.tight_layout()
            save(fig, os.path.join(pdir, f"patch_y{y:03d}_x{x:03d}"), formats=("png",))
    pd.DataFrame(rows).to_csv(os.path.join(pdir, "patch_metrics.csv"), index=False)


# ----------------------------------------------------------------------------- segmentation
def fig_seg(eval_dir, hl, order, out):
    p = os.path.join(eval_dir, "seg_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    names = ["HR"] + [n for n in order if n in s.model.values]
    s = s.set_index("model")
    s = s.loc[[n for n in names if n in s.index]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(s) + 1.0), sharey=True)
    for ax, col, xl in zip(axes, ("dice_mean", "dice_lesion_slices"), ("Dice, all test slices",
                                                                         "Dice, slices with lesion")):
        y = np.arange(len(s))
        ax.barh(y, s[col], height=0.62, color=[color_for(n, hl) for n in s.index])
        for yy, v in zip(y, s[col]):
            ax.text(v + 0.005, yy, f"{v:.3f}", va="center", fontsize=7, color=TEXT2)
        ax.set_yticks(y, ["HR (upper bound)" if n == "HR" else lab(n) for n in s.index])
        ax.set_xlim(max(0, s[col].min() - 0.1), min(1.0, s[col].max() + 0.06))
        ax.set_xlabel(xl)
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, os.path.join(out, "seg_dice"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--histories", nargs="*", help="extra folders with history JSONs (e.g. the Drive folder)")
    ap.add_argument("--cases", default="best,random,lesion", help="comma list: best, random, lesion, or slice indices")
    ap.add_argument("--models", help="subset/order of models in qualitative figures")
    ap.add_argument("--patches", action="store_true", help="also write per-patch grids for each case")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--highlight", help="model compared against every other one (overrides eval.highlight)")
    a = ap.parse_args()

    set_style()
    cfg = load_config(a.config)
    ecfg = cfg["eval"]
    PAPER_LABELS.update(ecfg.get("labels", {}))  # e.g. SwinTextureNetRef -> "SwinTextureNet"
    hl = a.highlight or ecfg.get("highlight", "SwinIR_boost")
    eval_dir = os.path.join(cfg["paths"]["results_dir"], a.tag)
    out = os.path.join(eval_dir, "figures")
    os.makedirs(out, exist_ok=True)
    from evaluate import ORDER  # same ordering everywhere

    hists = load_histories([cfg["paths"]["runs_dir"]] + (a.histories or []))
    if a.models:  # only the models shown in the other figures
        keep = set(a.models.split(","))
        hists = {k: v for k, v in hists.items() if k in keep}
    fig_training_curves(hists, ORDER, out)

    summary = pd.read_csv(os.path.join(eval_dir, "summary.csv"))
    df = pd.read_csv(os.path.join(eval_dir, "per_image_metrics.csv"))
    fig_metric_bars(summary, hl, out)
    fig_distributions(df, ORDER, hl, out)
    fig_delta(df, ORDER, hl, out)
    fig_efficiency(summary, hl, out)
    fig_seg(eval_dir, hl, ORDER, out)

    idx = np.load(os.path.join(eval_dir, "test_indices.npy"))
    pred_files = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(eval_dir, "preds", "*.npy"))}
    names = [m.strip() for m in a.models.split(",")] if a.models else [n for n in ORDER if n in pred_files]
    if names:
        data = ProcessedData(cfg["paths"]["processed_dir"])
        preds = {n: np.load(pred_files[n], mmap_mode="r") for n in names}
        rng = np.random.default_rng(a.seed)
        for c in a.cases.split(","):
            c = c.strip()
            if c == "best":
                bp = os.path.join(eval_dir, "best_case.json")
                if not os.path.exists(bp):
                    continue
                with open(bp) as f:
                    pos = json.load(f)["position"]
            elif c == "random":
                pos = int(rng.integers(len(idx)))
            elif c == "lesion":  # test slice with the largest lesion (tumour / infection) area
                areas = np.asarray(data.labels[idx]).reshape(len(idx), -1).sum(1)
                if areas.max() == 0:
                    print("[fig] no lesion in the evaluated split, skipping 'lesion'")
                    continue
                pos = int(areas.argmax())
            else:
                hits = np.where(idx == int(c))[0]
                if not len(hits):
                    print(f"[fig] slice {c} is not in the evaluated split, skipping")
                    continue
                pos = int(hits[0])
            gidx = int(idx[pos])
            ps = ecfg.get("patch_size", 64)
            coords = [tuple(x) for x in ecfg.get("patch_coords", [])]
            lab = np.asarray(data.labels[gidx])
            if lab.any():  # first zoom = region centred on the lesion
                ys, xs = np.nonzero(lab)
                H = lab.shape[0]
                cy = int(np.clip(ys.mean() - ps / 2, 0, H - ps))
                cx = int(np.clip(xs.mean() - ps / 2, 0, H - ps))
                coords = [(cy, cx)] + coords[:2]
            fig_case(pos, gidx, data, preds, names, hl, coords,
                     ecfg.get("patch_size", 64), out, ecfg.get("metric_range", "hr"), ecfg.get("fixed_range", 1.0))
            if a.patches:
                patch_grids(pos, gidx, data, preds, names, ecfg.get("patch_size", 64), out,
                            ecfg.get("metric_range", "hr"), ecfg.get("fixed_range", 1.0))
            print(f"[fig] case {c}: slice {gidx}")
    print(f"[fig] figures written to {out}")


if __name__ == "__main__":
    main()
