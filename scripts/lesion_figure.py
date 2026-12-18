"""Lesion-focused qualitative figure (CPU, from saved predictions).

For each test patient the slice with the largest lesion (tumour / infection) is selected; the figure shows, per case,
the full HR slice with the crop box, then for every method a crop around the lesion (lesion contour in red on all
crops) and below it the |SR - HR| error map with ONE colour scale shared by every method and case. Titles give the
PSNR inside the lesion mask.

    python scripts/lesion_figure.py --config configs/covid_pretrained.yaml --eval-dir <results>/eval_sctf
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import _bootstrap  # noqa: F401,E402
from stfusion.data import ProcessedData  # noqa: E402
from stfusion.models import PAPER_LABELS  # noqa: E402
from stfusion.nifti import patient_of  # noqa: E402
from stfusion.utils import load_config  # noqa: E402

DEFAULT_MODELS = "Bicubic,RCAN,SwinIR,SwinTextureNetRef,SwinCTextureFusion"


def crop_box(mask, margin=10, min_size=64, max_size=128, size=256):
    """Square crop around the largest connected lesion component."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(mask)
    if n > 1:
        mask = lab == (int(np.argmax(ndi.sum(mask, lab, range(1, n + 1)))) + 1)
    ys, xs = np.where(mask)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    s = int(max(min_size, np.ptp(ys) + 2 * margin, np.ptp(xs) + 2 * margin))
    s = min(s, max_size, size)
    y0 = int(np.clip(round(cy - s / 2), 0, size - s))
    x0 = int(np.clip(round(cx - s / 2), 0, size - s))
    return y0, x0, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--highlight", default="SwinCTextureFusion")
    ap.add_argument("--max-cases", type=int, default=4)
    ap.add_argument("--name", default="lesion_cases")
    ap.add_argument("--label", action="append", default=[], help="MODEL=label shown in the figure")
    ap.add_argument("--out-dir", help="default: <eval-dir>/figures")
    a = ap.parse_args()
    PAPER_LABELS.update(x.split("=", 1) for x in a.label)

    cfg = load_config(a.config)
    data = ProcessedData(cfg["paths"]["processed_dir"])
    idx = np.load(os.path.join(a.eval_dir, "test_indices.npy"))
    models = [m for m in a.models.split(",") if os.path.exists(os.path.join(a.eval_dir, "preds", f"{m}.npy"))]
    preds = {m: np.load(os.path.join(a.eval_dir, "preds", f"{m}.npy"), mmap_mode="r") for m in models}
    vid = np.load(os.path.join(data.dir, "volume_ids.npy"))
    cases = data.meta["cases"]

    # largest lesion per patient
    area = (np.asarray(data.labels[idx]).reshape(len(idx), -1) > 0).sum(1).astype(np.int64)
    best = {}
    for pos, i in enumerate(idx):
        p = patient_of(cases[int(vid[i])]["name"])
        if area[pos] > 0 and (p not in best or area[pos] > area[best[p]]):
            best[p] = pos
    sel = sorted(best.items(), key=lambda kv: -area[kv[1]])[:a.max_cases]
    if not sel:
        raise SystemExit("no test slice with a lesion")

    # one error scale for the whole figure: 99th percentile of |error| in the crops of the non-bicubic methods
    crops, errs = [], []
    for p, pos in sel:
        hr = np.asarray(data.hr[idx[pos]], np.float32)
        les = np.asarray(data.labels[idx[pos]]) > 0
        y0, x0, s = crop_box(les)
        crops.append((p, pos, hr, les, (y0, x0, s)))
        for m in models:
            if m != "Bicubic":
                e = np.abs(np.asarray(preds[m][pos], np.float32) - hr)[y0:y0 + s, x0:x0 + s]
                errs.append(e.ravel())
    vmax = float(np.percentile(np.concatenate(errs), 99))

    ncol = 2 + len(models)
    fig, axs = plt.subplots(2 * len(crops), ncol, figsize=(1.9 * ncol, 1.95 * 2 * len(crops)),
                            gridspec_kw=dict(wspace=0.04, hspace=0.12))
    for r, (p, pos, hr, les, (y0, x0, s)) in enumerate(crops):
        top, bot = axs[2 * r], axs[2 * r + 1]
        top[0].imshow(hr, cmap="gray", vmin=0, vmax=1)
        top[0].add_patch(Rectangle((x0, y0), s, s, fill=False, ec="#1f77b4", lw=1.2))
        top[0].set_ylabel(p.replace("radiopaedia_", "rp_").replace("coronacases_", "cc_"), fontsize=7)
        bot[0].axis("off")
        cols = [("HR", hr)] + [(m, np.asarray(preds[m][pos], np.float32)) for m in models]
        for c, (m, img) in enumerate(cols, start=1):
            ax = top[c]
            ax.imshow(img[y0:y0 + s, x0:x0 + s], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.contour(les[y0:y0 + s, x0:x0 + s], [0.5], colors="red", linewidths=0.6)
            hl = m == a.highlight
            if m == "HR":
                bot[c].axis("off")
            else:
                mse = float(((img - hr)[les] ** 2).mean())
                ax.text(0.03, 0.03, f"{10 * np.log10(1 / mse):.2f} dB", transform=ax.transAxes, fontsize=6.5,
                        color="white", fontweight="bold" if hl else "normal",
                        bbox=dict(facecolor="#1f5fa8" if hl else "black", alpha=0.75, pad=1.2, lw=0))
                im = bot[c].imshow(np.abs(img - hr)[y0:y0 + s, x0:x0 + s], cmap="magma", vmin=0, vmax=vmax,
                                   interpolation="nearest")
                bot[c].contour(les[y0:y0 + s, x0:x0 + s], [0.5], colors="cyan", linewidths=0.5)
            if r == 0:
                ax.set_title("HR (crop)" if m == "HR" else PAPER_LABELS.get(m, m), fontsize=7,
                             fontweight="bold" if hl else "normal", color="#1f5fa8" if hl else "black")
        if r == 0:
            top[0].set_title("HR (full slice)", fontsize=7)
        for ax in list(top) + list(bot):
            ax.set_xticks([])
            ax.set_yticks([])
    cax = fig.add_axes([0.92, 0.25, 0.008, 0.5])
    fig.colorbar(im, cax=cax, label="|SR - HR|")
    # caption (for the paper): largest lesion of each test patient; crop around its largest connected component;
    # red/cyan = lesion contour; dB = PSNR inside the lesion mask; one |SR - HR| scale for every method and case.
    out = a.out_dir or os.path.join(a.eval_dir, "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{a.name}.{ext}"), dpi=300, bbox_inches="tight")
    print(f"[figure] {os.path.join(out, a.name)}.png  (cases: {[p for p, *_ in crops]}, error vmax {vmax:.3f})")


if __name__ == "__main__":
    main()
