"""Train the super-resolution models.

    python scripts/train_sr.py --config configs/covid.yaml                     # every enabled model
    python scripts/train_sr.py --config configs/covid.yaml --models SwinIR_boost,RCAN
    python scripts/train_sr.py --config configs/covid.yaml --resume            # continue interrupted runs
    python scripts/train_sr.py --config configs/covid.yaml --smoke             # 2 epochs x 3 batches sanity check

Outputs per model in <runs_dir>/<Model>/: best.pt, last.pt, history.json, test_metrics.json
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

import _bootstrap  # noqa: F401
from stfusion.data import ProcessedData, prepare_dataset
from stfusion.models import ALL_SR_MODELS, NEEDS_REFERENCES, build_model, count_parameters
from stfusion.models.swinir import WindowAttention, compile_swin_blocks
from stfusion.training import quick_test, train_sr
from stfusion.utils import get_device, load_config, safe_write_json, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", default="all", help="'all', a group from the config (fast / heavy) or a comma list (enabled: false is skipped "
                                                     "unless named explicitly)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the Swin blocks (Linux)")
    ap.add_argument("--epochs", type=int, help="override epochs for every model")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--micro-batch", type=int, help="accumulate gradients over chunks of this size (8 GB GPUs)")
    ap.add_argument("--seed", type=int, help="override train.seed")
    ap.add_argument("--amp", action="store_true", help="bf16 mixed precision")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-done", action="store_true", help="skip models that already have test_metrics.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs-dir", help="override paths.runs_dir")
    ap.add_argument("--attention", choices=["fused", "literal"], help="Swin window attention implementation")
    ap.add_argument("--no-grad-checkpoint", action="store_true", help="disable gradient checkpointing (needs >40 GB "
                                                                     "for SwinIR_boost at batch 16)")
    ap.add_argument("--init-from", help="runs dir of another cohort: start every model from its <Model>/best.pt "
                                        "(cross-cohort pretraining); overrides train.init_from in the config")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    tcfg = cfg["train"]
    if a.seed is not None:
        tcfg["seed"] = a.seed
    if os.name == "nt":  # keep Windows awake while training (released when the process ends)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    device = get_device(a.device)
    runs_dir = a.runs_dir or cfg["paths"]["runs_dir"]
    prepare_dataset(cfg)
    data = ProcessedData(cfg["paths"]["processed_dir"])
    scale, hr_size = cfg["data"]["scale"], data.meta["hr_size"]
    print(f"[train] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})  "
          f"sizes={data.meta['sizes']}")

    WindowAttention.fused = (a.attention or tcfg.get("attention", "fused")) == "fused"
    gc = tcfg.get("grad_checkpoint", "auto")
    if gc == "auto":
        gc = device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 60e9
    grad_ckpt = bool(gc) and not a.no_grad_checkpoint
    print(f"[train] gradient checkpointing for Swin models: {grad_ckpt}")
    import platform, numpy, skimage, timm
    env = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), timm=timm.__version__, numpy=numpy.__version__,
               scikit_image=skimage.__version__,
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               gpu_memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if device.type == "cuda" else 0)
    os.makedirs(runs_dir, exist_ok=True)
    safe_write_json(env, os.path.join(runs_dir, "environment.json"))
    print(f"[train] environment: {env}")
    bs = a.batch_size or tcfg["batch_size"]
    nw = tcfg.get("num_workers", 0)
    mcfgs = cfg["models"]
    enabled = [m for m in ALL_SR_MODELS if m in mcfgs and mcfgs[m].get("enabled", True)]
    if a.models == "all":
        names = enabled
    elif a.models in {mcfgs[m].get("group") for m in enabled}:  # a group name, e.g. fast / heavy
        names = [m for m in enabled if mcfgs[m].get("group") == a.models]
    else:
        names = [m.strip() for m in a.models.split(",")]

    pool = tcfg.get("reference_pool", "bank")
    groups = data.slice_groups()
    refs_cache = None
    summary = {}
    for name in names:
        mc = mcfgs.get(name, {})
        out_dir = os.path.join(runs_dir, name)
        if a.skip_done and os.path.exists(os.path.join(out_dir, "test_metrics.json")):
            print(f"[train] {name}: done, skipping")
            continue
        seed_everything(tcfg.get("seed", 42))
        g = torch.Generator().manual_seed(tcfg.get("seed", 42))
        train_loader = DataLoader(data.sr_dataset("train"), batch_size=bs, shuffle=True, num_workers=nw,
                                  generator=g, pin_memory=device.type == "cuda", drop_last=False)
        val_loader = DataLoader(data.sr_dataset("val"), batch_size=bs, shuffle=False, num_workers=nw)
        test_loader = DataLoader(data.sr_dataset("test"), batch_size=bs, shuffle=False, num_workers=nw)

        refs = None
        if name in NEEDS_REFERENCES:
            refs_cache = refs_cache or data.refs(pool=pool)
            refs = refs_cache
            print(f"[train] reference pool '{pool}': {refs['lr'].shape[0]} slices from "
                  f"{len(set(refs['group'].tolist()))} patients (own patient always excluded)")
        params = dict(mc.get("params", {}))
        if name.startswith("Swin") and grad_ckpt:
            params["use_checkpoint"] = True  # same maths, recomputes activations in backward (fits 8 GB GPUs)
        model = build_model(name, params, scale, hr_size, refs=refs)
        if (a.compile or tcfg.get("compile", False)) and name.startswith("Swin"):
            if params.get("use_checkpoint"):
                # torch.compile + gradient checkpointing crashes in backward (CheckpointError): run eager
                print("[train] --compile ignored: incompatible with gradient checkpointing (GPU < 60 GB); running eager")
            else:
                print(f"[train] torch.compile on {compile_swin_blocks(model)} Swin blocks")
        init_from = a.init_from or tcfg.get("init_from")
        init_ckpt = None
        if init_from:
            init_ckpt = os.path.join(init_from, name, "best.pt")
            if not os.path.exists(init_ckpt):
                raise FileNotFoundError(f"{name}: no pretrained checkpoint {init_ckpt}")
            sd = torch.load(init_ckpt, map_location="cpu", weights_only=False)["state_dict"]
            sd = {k: v for k, v in sd.items() if not k.startswith(("ct_ref", "ref_"))}  # never the other cohort's refs
            missing, unexpected = model.load_state_dict(sd, strict=False)
            bad = [k for k in missing if not k.startswith(("ct_ref", "ref_"))] + list(unexpected)
            if bad:
                raise RuntimeError(f"{name}: pretrained weights do not match the model: {bad[:5]}")
            print(f"[train] {name}: initialised from {init_ckpt}")
        epochs = 2 if a.smoke else (a.epochs or mc["epochs"])
        print(f"\n=== {name} | params={count_parameters(model):,} | epochs={epochs} | lr={mc['lr']} | bs={bs} | "
              f"loss={tcfg.get('loss', 'mse')} | scheduler={tcfg.get('scheduler')} | augment={tcfg.get('augment')}")
        t0 = time.time()
        model, hist = train_sr(model, name, params, train_loader, val_loader, out_dir, epochs=epochs, lr=mc["lr"],
                               device=device, patience=tcfg.get("patience", 8), loss=tcfg.get("loss", "mse"),
                               amp=a.amp or tcfg.get("amp", False), resume=a.resume, scale=scale, hr_size=hr_size,
                               log_every=tcfg.get("log_every", 1), max_train_batches=3 if a.smoke else None,
                               scheduler=tcfg.get("scheduler"), augment=tcfg.get("augment"), slice_groups=groups,
                               micro_batch=a.micro_batch,
                               ckpt_meta=dict(**(dict(reference_pool=pool, n_references=int(refs["lr"].shape[0]))
                                                 if refs is not None else {}),
                                              **(dict(init_from=init_ckpt) if init_ckpt else {})) or None)
        tm = quick_test(model, test_loader, device, cfg["eval"].get("metric_range", "hr"))
        tm.update(train_minutes=(time.time() - t0) / 60, best_epoch=hist["best_epoch"])
        safe_write_json(tm, os.path.join(out_dir, "test_metrics.json"))
        summary[name] = tm
        print(f"[{name}] test: PSNR {tm['psnr']:.4f} dB | SSIM {tm['ssim']:.4f} | MSE {tm['mse']:.6f} "
              f"| {tm['train_minutes']:.1f} min")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if summary:
        print("\n=== summary (test set) ===")
        for k, v in summary.items():
            print(f"{k:18s} PSNR {v['psnr']:.4f}  SSIM {v['ssim']:.4f}  MSE {v['mse']:.6f}")


if __name__ == "__main__":
    main()
