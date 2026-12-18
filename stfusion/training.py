"""Training loops (SR models and the downstream U-Net) with early stopping, history and resume."""
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .checkpoint import save_checkpoint
from .metrics import image_metrics, seg_metrics_per_image
from .utils import safe_write_json


def _autocast(device, amp):
    # bf16 autocast only (no loss scaling needed); silently disabled where bf16 is unsupported.
    if amp and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def make_loss(name):
    return {"mse": nn.MSELoss(), "l1": nn.L1Loss()}[name]


def make_scheduler(optimizer, scfg):
    """None, or ReduceLROnPlateau on the validation loss ({type: plateau, factor, patience, min_lr})."""
    if not scfg or scfg.get("type", "none") == "none":
        return None
    if scfg["type"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=float(scfg.get("factor", 0.5)),
                                                          patience=int(scfg.get("patience", 5)),
                                                          min_lr=float(scfg.get("min_lr", 1e-6)))
    raise ValueError(f"Unknown scheduler '{scfg['type']}'")


def _augment(lr_img, hr_img, mode):
    """Random left-right flip of the (LR, HR) pair. Only anatomically plausible transforms are used:
    a vertical flip or a 90 degree rotation would produce orientations that never occur in axial CT."""
    if mode in (None, False, "none"):
        return lr_img, hr_img
    if mode in (True, "hflip"):
        m = torch.rand(lr_img.shape[0], device=lr_img.device) < 0.5
        lr_img, hr_img = lr_img.clone(), hr_img.clone()
        lr_img[m], hr_img[m] = lr_img[m].flip(-1), hr_img[m].flip(-1)
        return lr_img, hr_img
    raise ValueError(f"Unknown augment '{mode}'")


def train_sr(model, model_name, model_params, train_loader, val_loader, out_dir, *, epochs, lr, device,
             patience=8, loss="mse", amp=False, resume=False, scale=4, hr_size=256, log_every=1,
             grad_clip=None, max_train_batches=None, scheduler=None, augment=None, slice_groups=None,
             ckpt_meta=None, micro_batch=None):
    """Adam + early stopping on the validation loss (best weights restored at the end), optional
    ReduceLROnPlateau and left-right flips, per-epoch checkpointing so a run can be resumed.

    micro_batch: split every batch into chunks and accumulate their gradients (same optimisation step, less GPU memory).
    slice_groups: patient id of every global slice index; passed to reference-based models during
    training so that a slice never retrieves a reference of its own patient."""
    os.makedirs(out_dir, exist_ok=True)
    best_path, last_path, hist_path = (os.path.join(out_dir, f) for f in ("best.pt", "last.pt", "history.json"))
    model = model.to(device)
    criterion = make_loss(loss)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = make_scheduler(optimizer, scheduler)
    uses_refs = getattr(model, "uses_references", False)
    groups_t = torch.as_tensor(slice_groups, dtype=torch.long) if (uses_refs and slice_groups is not None) else None

    history = dict(model=model_name, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), device=str(device),
                   early_stopping_patience=int(patience), total_epochs_planned=int(epochs), lr=lr, loss=loss,
                   amp=bool(amp), scheduler=scheduler or None, augment=augment or None,
                   reference_pool=(ckpt_meta or {}).get("reference_pool"), best_val_loss=None, best_epoch=None, early_stopped=False, stopped_epoch=None,
                   epochs=[])
    start_epoch, best_val, no_improve = 0, float("inf"), 0
    if resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        if sched is not None and ck.get("scheduler"):
            sched.load_state_dict(ck["scheduler"])
        history, start_epoch = ck["history"], ck["epoch"]
        best_val, no_improve = ck["best_val"], ck["no_improve"]
        print(f"[{model_name}] resumed from epoch {start_epoch}")
        if history.get("early_stopped") or start_epoch >= epochs:
            print(f"[{model_name}] run already finished")
            ck = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["state_dict"])
            return model, history

    ck_kw = dict(model_name=model_name, model_params=model_params, scale=scale, hr_size=hr_size)
    base_meta = dict(ckpt_meta or {})
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        run, nb = 0.0, 0
        for b, (lr_img, hr_img, gidx) in enumerate(train_loader):
            if max_train_batches and b >= max_train_batches:
                break
            lr_img, hr_img = lr_img.to(device, non_blocking=True), hr_img.to(device, non_blocking=True)
            lr_img, hr_img = _augment(lr_img, hr_img, augment)
            excl = groups_t[gidx].to(device) if groups_t is not None else None
            optimizer.zero_grad(set_to_none=True)
            n, mb, total = lr_img.shape[0], micro_batch or lr_img.shape[0], 0.0
            for i in range(0, n, mb):
                part = lr_img[i:i + mb]
                with _autocast(device, amp):
                    out = model(part, **(dict(exclude=excl[i:i + mb]) if excl is not None else {}))
                l_ = criterion(out.float(), hr_img[i:i + mb]) * (part.shape[0] / n)
                l_.backward()
                total += float(l_.item())
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            run += total
            nb += 1
        train_loss = run / max(1, nb)

        model.eval()
        vrun, vb = 0.0, 0
        with torch.no_grad():
            for b, (lr_img, hr_img, _) in enumerate(val_loader):
                if max_train_batches and b >= max_train_batches:
                    break
                lr_img, hr_img = lr_img.to(device), hr_img.to(device)
                with _autocast(device, amp):
                    out = model(lr_img)
                vrun += float(criterion(out.float(), hr_img).item())
                vb += 1
        val_loss = vrun / max(1, vb)
        dt = time.time() - t0

        improved = val_loss < best_val
        if improved:
            best_val, no_improve = val_loss, 0
            save_checkpoint(best_path, model, meta=dict(base_meta, epoch=epoch + 1, val_loss=val_loss), **ck_kw)
            history["best_val_loss"], history["best_epoch"] = float(val_loss), epoch + 1
        else:
            no_improve += 1
        history["epochs"].append(dict(epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss,
                                      lrs=optimizer.param_groups[0]["lr"], seconds=dt))
        if sched is not None:
            sched.step(val_loss)
        if (epoch + 1) % log_every == 0 or improved:
            print(f"[{model_name}] epoch {epoch + 1:3d}/{epochs}  train {train_loss:.5f}  val {val_loss:.5f}"
                  f"  lr {history['epochs'][-1]['lrs']:.1e}{'  *' if improved else ''}  ({dt:.1f}s)", flush=True)
        if no_improve >= patience:
            print(f"[{model_name}] early stopping at epoch {epoch + 1} (best epoch {history['best_epoch']})")
            history["early_stopped"], history["stopped_epoch"] = True, epoch + 1
        safe_write_json(history, hist_path)
        torch.save(dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), history=history,
                        scheduler=sched.state_dict() if sched is not None else None,
                        epoch=epoch + 1, best_val=best_val, no_improve=no_improve), last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        if history["early_stopped"]:
            break

    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    safe_write_json(history, hist_path)
    return model, history


@torch.no_grad()
def predict(model, loader, device, amp=False):
    """Yield (global_indices, lr, hr, pred) numpy batches; pred is float32 [B,H,W]."""
    model.eval()
    for lr_img, hr_img, idx in loader:
        x = lr_img.to(device)
        with _autocast(device, amp):
            out = model(x)
        yield idx.numpy(), lr_img[:, 0].numpy(), hr_img[:, 0].numpy(), out.float()[:, 0].cpu().numpy()


def quick_test(model, loader, device, range_mode="hr", amp=False):
    """Mean PSNR/SSIM/MSE on the *whole* test set (the notebook's version stopped early)."""
    vals = []
    for _, _, hr, pred in predict(model, loader, device, amp):
        vals += [image_metrics(h, p, range_mode) for h, p in zip(hr, pred)]
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]} | {"n": len(vals)}


# ----------------------------------------------------------------------------- U-Net
def train_unet(model, train_loader, val_loader, out_dir, *, epochs, lr, device, patience=10, amp=False,
               hr_size=256, max_train_batches=None):
    os.makedirs(out_dir, exist_ok=True)
    best_path, hist_path = os.path.join(out_dir, "best.pt"), os.path.join(out_dir, "history.json")
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss()
    history = dict(model="UNet", lr=lr, epochs=[], best_epoch=None, best_val_dice=None)
    best, no_imp = -1.0, 0
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        tl, n = 0.0, 0
        for b, (img, msk, _) in enumerate(train_loader):
            if max_train_batches and b >= max_train_batches:
                break
            img, msk = img.to(device), msk.to(device)
            opt.zero_grad(set_to_none=True)
            with _autocast(device, amp):
                out = model(img)
            loss = crit(out.float(), msk)
            loss.backward()
            opt.step()
            tl += loss.item() * img.size(0)
            n += img.size(0)
        model.eval()
        vl, vn, dices = 0.0, 0, []
        with torch.no_grad():
            for b, (img, msk, _) in enumerate(val_loader):
                if max_train_batches and b >= max_train_batches:
                    break
                img, msk = img.to(device), msk.to(device)
                with _autocast(device, amp):
                    out = model(img).float()
                vl += crit(out, msk).item() * img.size(0)
                vn += img.size(0)
                dices.append(seg_metrics_per_image(out, msk)[0])
        dice = float(np.mean(np.concatenate(dices)))
        history["epochs"].append(dict(epoch=epoch + 1, train_loss=tl / max(1, n), val_loss=vl / max(1, vn),
                                      val_dice=dice, seconds=time.time() - t0))
        star = dice > best
        if star:
            best, no_imp = dice, 0
            save_checkpoint(best_path, model, "UNet", {}, 1, hr_size, meta=dict(epoch=epoch + 1, val_dice=dice))
            history["best_epoch"], history["best_val_dice"] = epoch + 1, dice
        else:
            no_imp += 1
        print(f"[UNet] epoch {epoch + 1:3d}/{epochs}  train {tl / max(1, n):.4f}  val {vl / max(1, vn):.4f}  "
              f"dice {dice:.4f}{'  *' if star else ''}", flush=True)
        safe_write_json(history, hist_path)
        if no_imp >= patience:
            print("[UNet] early stopping")
            break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["state_dict"])
    history["done"] = True
    safe_write_json(history, hist_path)
    return model, history
