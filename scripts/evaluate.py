"""Evaluate trained SR models on the test split (+ optional downstream U-Net segmentation).

    python scripts/evaluate.py --config configs/covid.yaml                       # models in runs_dir
    python scripts/evaluate.py --config configs/covid.yaml --checkpoints D:/drive/Articulos/COVID
                                                                     # the notebook's model_*.pth files
Outputs (<results_dir>/<tag>/):
    per_image_metrics.csv   one row per (model, test slice)
    summary.csv / .json     mean, std, 95% CI, params, inference time
    table_metrics.tex       paper-style table (best in bold)
    table_diffs.tex         highlight model minus each baseline (+ Wilcoxon p-values)
    stats_wilcoxon.csv      paired tests on per-image PSNR / SSIM / MSE
    seg_per_image.csv, seg_summary.csv   (if a U-Net checkpoint exists)
    preds/<Model>.npy       float32 SR predictions (test order), used by make_figures.py
    test_indices.npy, best_case.json
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader
from tqdm import tqdm

import _bootstrap  # noqa: F401
from stfusion.checkpoint import load_model
from stfusion.data import ProcessedData, prepare_dataset
from stfusion.metrics import image_metrics, seg_metrics_per_image
from stfusion.models import NEEDS_REFERENCES, PAPER_LABELS, build_model, count_parameters
from stfusion.models.swinir import WindowAttention
from stfusion.utils import get_device, load_config, safe_write_json

ORDER = ["Bicubic", "SRCNN", "SRCNNSE", "SRResNet", "EDSR", "RCAN", "SwinIR", "STFusionNet", "SwinIR_boost",
         "SwinTextureNetRef", "SwinTextureNetTT", "SwinCTextureFusion_noref", "SwinCTextureFusion_noedge",
         "SwinCTextureFusion_randref", "SwinCTextureFusion"]


def discover(ck_dir):
    """{model_name: path}. Accepts runs_dir layout (<Model>/best.pt), the released weights (<Model>.pt)
    or the notebook's model_*.pth."""
    found = {}
    for p in sorted(glob.glob(os.path.join(ck_dir, "*.pt"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if name != "UNet":
            found[name] = p
    for p in sorted(glob.glob(os.path.join(ck_dir, "*", "best.pt"))):
        name = os.path.basename(os.path.dirname(p))
        if name != "UNet":
            found[name] = p
    for p in sorted(glob.glob(os.path.join(ck_dir, "model_*.pth"))):
        from stfusion.checkpoint import infer_name_from_path
        found.setdefault(infer_name_from_path(p), p)
    return found


def timed_predict(model, loader, device, n_warmup=2):
    model.eval()
    preds, t_total, n = [], 0.0, 0
    with torch.no_grad():
        it = iter(loader)
        for _ in range(n_warmup):  # warm-up (cuDNN autotune, lazy init)
            try:
                lr_img, _, _ = next(iter(loader))
                model(lr_img.to(device))
            except StopIteration:
                break
        for lr_img, _, _ in it:
            x = lr_img.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_total += time.perf_counter() - t0
            n += x.shape[0]
            preds.append(out.float()[:, 0].cpu().numpy())
    return np.concatenate(preds), t_total / max(1, n)


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def latex_metrics_table(summary, caption, label):
    rows = summary.copy()
    best = dict(ssim=rows["ssim_mean"].max(), psnr=rows["psnr_mean"].max(), mse=rows["mse_mean"].min())
    fmt = lambda v, b, d: (f"\\textbf{{{v:.{d}f}}}" if np.isclose(v, b) else f"{v:.{d}f}")
    lines = ["\\begin{table}[H]", f"\\caption{{{caption}\\label{{{label}}}}}",
             "\\begin{tabularx}{\\textwidth}{lCCCC}", "\\toprule",
             "\\textbf{Model} & \\textbf{SSIM} $\\uparrow$ & \\textbf{PSNR (dB)} $\\uparrow$ & "
             "\\textbf{MSE} $\\downarrow$ & \\textbf{Params} \\\\", "\\midrule"]
    for _, r in rows.iterrows():
        lines.append(f"{r['label']} & {fmt(r['ssim_mean'], best['ssim'], 4)} $\\pm$ {r['ssim_std']:.4f} & "
                     f"{fmt(r['psnr_mean'], best['psnr'], 2)} $\\pm$ {r['psnr_std']:.2f} & "
                     f"{fmt(r['mse_mean'], best['mse'], 4)} & {int(r['params']):,} \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}", "\\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoints", help="dir with <Model>/best.pt or model_*.pth (default: runs_dir)")
    ap.add_argument("--models", help="comma list (default: everything found)")
    ap.add_argument("--unet", help="U-Net checkpoint (default: <runs_dir>/UNet/best.pt if present)")
    ap.add_argument("--tag", default="eval", help="sub-folder of results_dir")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--attention", choices=["fused", "literal"], default="fused")
    ap.add_argument("--highlight", help="model compared against every other one (overrides eval.highlight)")
    ap.add_argument("--foreign-refs", action="store_true",
                    help="cross-cohort: the checkpoints were trained on another cohort; retrieve references from "
                         "THIS config's pool (reference_pool of --config) instead of the training pool")
    a = ap.parse_args()

    cfg = load_config(a.config)
    ecfg = cfg["eval"]
    PAPER_LABELS.update(ecfg.get("labels", {}))  # e.g. SwinTextureNetRef -> "SwinTextureNet"
    WindowAttention.fused = a.attention == "fused"
    device = get_device(a.device)
    prepare_dataset(cfg)
    data = ProcessedData(cfg["paths"]["processed_dir"])
    out_dir = os.path.join(cfg["paths"]["results_dir"], a.tag)
    os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)

    ck_dir = a.checkpoints or cfg["paths"]["runs_dir"]
    found = discover(ck_dir)
    if a.models:
        keep = [m.strip() for m in a.models.split(",")]
        found = {k: v for k, v in found.items() if k in keep}
    if ecfg.get("include_bicubic", True):
        found = {"Bicubic": None, **found}
    if len(found) <= (1 if "Bicubic" in found else 0):
        raise SystemExit(f"No checkpoints found in {ck_dir}")
    names = sorted(found, key=lambda n: ORDER.index(n) if n in ORDER else 99)
    print(f"[eval] models: {names}")

    ds = data.sr_dataset(a.split)
    idx = data.indices(a.split)
    np.save(os.path.join(out_dir, "test_indices.npy"), idx)
    loader = DataLoader(ds, batch_size=ecfg.get("batch_size", 16), shuffle=False)
    hr_all = np.asarray(data.hr[idx], dtype=np.float32)
    rmode, frange = ecfg.get("metric_range", "hr"), ecfg.get("fixed_range", 1.0)

    rows, summ, preds_by_model = [], [], {}
    for name in names:
        if found[name] is None:
            model, info = build_model("Bicubic", scale=cfg["data"]["scale"]).to(device), dict(legacy=False)
        else:
            refs = data.refs(pool=cfg["train"].get("reference_pool", "bank")) if name in NEEDS_REFERENCES else None
            model, info = load_model(found[name], device, refs=refs, foreign_refs=a.foreign_refs and refs is not None)
        n_params = count_parameters(model)
        pred, t_img = timed_predict(model, loader, device)
        preds_by_model[name] = pred
        if ecfg.get("save_predictions", True):
            np.save(os.path.join(out_dir, "preds", f"{name}.npy"), pred.astype(np.float32))
        for k in tqdm(range(len(idx)), desc=f"[eval] {name}", leave=False):
            m = image_metrics(hr_all[k], pred[k], rmode, frange)
            rows.append(dict(model=name, index=int(idx[k]), **m))
        dfm = pd.DataFrame([r for r in rows if r["model"] == name])
        s = dict(model=name, label=PAPER_LABELS.get(name, name), params=n_params, time_ms_per_img=1e3 * t_img,
                 n=len(dfm), legacy_checkpoint=bool(info.get("legacy")), checkpoint=found[name])
        for k in ("psnr", "ssim", "mse", "mae"):
            s[f"{k}_mean"], s[f"{k}_std"], s[f"{k}_ci95"] = dfm[k].mean(), dfm[k].std(ddof=1), ci95(dfm[k])
        summ.append(s)
        print(f"- {name:18s} SSIM {s['ssim_mean']:.4f} | PSNR {s['psnr_mean']:.4f} dB | MSE {s['mse_mean']:.6f} "
              f"| {s['time_ms_per_img']:.3f} ms/img | {n_params:,} params")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_image_metrics.csv"), index=False)
    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    safe_write_json(dict(config=cfg, metric_range=rmode, split=a.split, models=summ),
                    os.path.join(out_dir, "summary.json"))
    trained = summary[summary.model != "Bicubic"]
    with open(os.path.join(out_dir, "table_metrics.tex"), "w", encoding="utf-8") as f:
        f.write(latex_metrics_table(trained, f"Mean $\\pm$ std metrics on the {cfg['name']} {a.split} set "
                                             f"(n={len(idx)} slices). Best values in bold.",
                                    f"tab:metrics_{cfg['name']}"))

    # ---- paired statistics: highlight vs every other model
    hl = a.highlight or ecfg.get("highlight", "SwinIR_boost")
    if hl in preds_by_model:
        piv = {k: df.pivot(index="index", columns="model", values=k) for k in ("psnr", "ssim", "mse")}
        st_rows = []
        for other in names:
            if other == hl:
                continue
            r = dict(baseline=other, label=PAPER_LABELS.get(other, other))
            for k in ("psnr", "ssim", "mse"):
                d = (piv[k][hl] - piv[k][other]).replace([np.inf, -np.inf], np.nan).dropna()
                r[f"delta_{k}_mean"] = d.mean()
                r[f"{k}_win_rate"] = float((d > 0).mean() if k != "mse" else (d < 0).mean())
                try:
                    r[f"{k}_wilcoxon_p"] = stats.wilcoxon(d).pvalue
                except ValueError:
                    r[f"{k}_wilcoxon_p"] = np.nan
            mb, mo = summary.set_index("model").loc[hl, "mse_mean"], summary.set_index("model").loc[other, "mse_mean"]
            r["mse_reduction_pct"] = 100 * (mo - mb) / mo
            st_rows.append(r)
        # ---- patient-level analysis: slices of one patient are correlated, so the unit of inference is the patient
        cases = data.meta.get("cases")
        if cases:
            from stfusion.nifti import patient_of
            vid = np.load(os.path.join(data.dir, "volume_ids.npy"))
            pat = {int(i): patient_of(cases[int(vid[i])]["name"]) for i in idx}
            df["patient"] = df["index"].map(pat)
            pp = df.groupby(["patient", "model"])[["psnr", "ssim", "mse"]].mean().reset_index()
            pp.to_csv(os.path.join(out_dir, "per_patient_metrics.csv"), index=False)
            rng = np.random.default_rng(0)
            for r in st_rows:
                for k in ("psnr", "ssim"):
                    pv = pp.pivot(index="patient", columns="model", values=k)
                    d = (pv[hl] - pv[r["baseline"]]).values
                    boots = rng.choice(d, size=(10000, len(d)), replace=True).mean(1)
                    r[f"delta_{k}_patient_mean"] = float(d.mean())
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                    r[f"delta_{k}_patient_ci95_lo"], r[f"delta_{k}_patient_ci95_hi"] = float(lo), float(hi)
                    r[f"{k}_patients_better"] = f"{int((d > 0).sum())}/{len(d)}"
        st = pd.DataFrame(st_rows)
        st.to_csv(os.path.join(out_dir, "stats_wilcoxon.csv"), index=False)
        has_pat = "delta_psnr_patient_ci95_lo" in st
        last_hdr = "\\textbf{$\\Delta$PSNR 95\\% CI (patients)}" if has_pat else "\\textbf{p (PSNR)}"
        lines = ["\\begin{tabularx}{\\textwidth}{lCCCC}", "\\toprule",
                 "\\textbf{Baseline} & $\\Delta$\\textbf{SSIM} & $\\Delta$\\textbf{PSNR (dB)} & "
                 "\\textbf{MSE red. (\\%)} & " + last_hdr + " \\\\", "\\midrule"]
        for _, r in st.iterrows():
            p = r["psnr_wilcoxon_p"]
            if has_pat:
                last = (f"[{r['delta_psnr_patient_ci95_lo']:+.2f}, {r['delta_psnr_patient_ci95_hi']:+.2f}] "
                        f"({r['psnr_patients_better']})")
            else:
                last = "$<$0.001" if p < 1e-3 else f"{p:.3f}"
            lines.append(f"{r['label']} & {r['delta_ssim_mean']:+.4f} & {r['delta_psnr_mean']:+.2f} & "
                         f"{r['mse_reduction_pct']:.2f} & {last} \\\\")
        lines += ["\\bottomrule", "\\end{tabularx}"]
        with open(os.path.join(out_dir, "table_diffs.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print("\n[eval] paired comparison vs", hl)
        print(st[["baseline", "delta_psnr_mean", "delta_ssim_mean", "mse_reduction_pct", "psnr_wilcoxon_p",
                  "psnr_win_rate"]].to_string(index=False))

        # best case (as in inferencia.ipynb): max PSNR margin of the highlight model over every trained model
        others = [n for n in names if n not in (hl, "Bicubic")]
        if others:
            margin = piv["psnr"][hl] - piv["psnr"][others].max(axis=1)
            best_idx = int(margin.idxmax())
            safe_write_json(dict(highlight=hl, index=best_idx, position=int(np.where(idx == best_idx)[0][0]),
                                 margin_db=float(margin.max())), os.path.join(out_dir, "best_case.json"))
            print(f"[eval] best case for {hl}: slice {best_idx} (+{margin.max():.3f} dB over the best other model)")

    # ---- downstream segmentation
    unet_path = a.unet or os.path.join(cfg["paths"]["runs_dir"], "UNet", "best.pt")
    if data.meta.get("has_labels") and os.path.exists(unet_path):
        unet, _ = load_model(unet_path, device)
        masks = torch.from_numpy(np.asarray(data.labels[idx], dtype=np.float32))[:, None]
        sources = {"HR": hr_all, **preds_by_model}
        seg_rows, seg_sum = [], []
        bs = ecfg.get("batch_size", 16)
        for name, imgs in sources.items():
            agg = np.zeros(3)
            with torch.no_grad():
                for s in range(0, len(idx), bs):
                    x = torch.from_numpy(np.asarray(imgs[s:s + bs], dtype=np.float32))[:, None].to(device)
                    t = masks[s:s + bs].to(device)
                    dice, iou, inter, ps, ts = seg_metrics_per_image(unet(x), t)
                    agg += [inter.sum(), ps.sum(), ts.sum()]
                    for j in range(len(dice)):
                        seg_rows.append(dict(model=name, index=int(idx[s + j]), dice=dice[j], iou=iou[j],
                                             has_lesion=bool(ts[j] > 0)))
            d = pd.DataFrame([r for r in seg_rows if r["model"] == name])
            pos = d[d.has_lesion]
            seg_sum.append(dict(model=name, label=PAPER_LABELS.get(name, name), dice_mean=d.dice.mean(),
                                iou_mean=d.iou.mean(), dice_lesion_slices=pos.dice.mean(),
                                iou_lesion_slices=pos.iou.mean(),
                                dice_global=2 * agg[0] / max(1e-8, agg[1] + agg[2]), n_lesion_slices=len(pos)))
            print(f"[seg] {name:18s} Dice {seg_sum[-1]['dice_mean']:.4f} | Dice(lesion slices) "
                  f"{seg_sum[-1]['dice_lesion_slices']:.4f} | global Dice {seg_sum[-1]['dice_global']:.4f}")
        pd.DataFrame(seg_rows).to_csv(os.path.join(out_dir, "seg_per_image.csv"), index=False)
        pd.DataFrame(seg_sum).to_csv(os.path.join(out_dir, "seg_summary.csv"), index=False)
    else:
        print("[eval] no U-Net checkpoint / labels: skipping segmentation evaluation")
    print(f"\n[eval] results in {out_dir}")


if __name__ == "__main__":
    main()
