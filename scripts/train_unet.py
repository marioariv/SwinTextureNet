"""Train the U-Net used for the downstream segmentation evaluation (HR image -> lesion mask).

    python scripts/train_unet.py --config configs/covid.yaml
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader

import _bootstrap  # noqa: F401
from stfusion.data import ProcessedData, prepare_dataset
from stfusion.models import UNet
from stfusion.training import train_unet
from stfusion.utils import get_device, load_config, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    prepare_dataset(cfg)
    data = ProcessedData(cfg["paths"]["processed_dir"])
    if not data.meta["has_labels"]:
        raise SystemExit("No labels_batch_*.npy found: cannot train the U-Net.")
    ucfg = cfg["unet"]
    seed_everything(cfg["train"].get("seed", 42))
    device = get_device(a.device)
    bs = a.batch_size or ucfg.get("batch_size", 8)
    tl = DataLoader(data.seg_dataset("train"), batch_size=bs, shuffle=True,
                    generator=torch.Generator().manual_seed(42))
    vl = DataLoader(data.seg_dataset("val"), batch_size=bs, shuffle=False)
    train_unet(UNet(1, 1), tl, vl, os.path.join(cfg["paths"]["runs_dir"], "UNet"),
               epochs=2 if a.smoke else (a.epochs or ucfg["epochs"]), lr=ucfg["lr"], device=device,
               patience=ucfg.get("patience", 10), amp=a.amp, hr_size=data.meta["hr_size"],
               max_train_batches=3 if a.smoke else None)


if __name__ == "__main__":
    main()
