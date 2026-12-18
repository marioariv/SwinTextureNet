"""Data preparation and datasets.

Raw input (same as the notebooks): ``<raw_dir>/images_batch_{i}.npy`` and
``<raw_dir>/labels_batch_{i}.npy`` with either

* ``layout: slices``  -> arrays of shape (N, H, W)        (COVID cohort)
* ``layout: volumes`` -> arrays of shape (N, H, W, D)     (NSCLC / lungtumour cohort)

``prepare_dataset`` normalises, builds the LR inputs, separates the reference set,
makes a *seeded* train/val/test split and writes everything to ``processed_dir``:

    hr.npy  lr.npy  labels.npy  volume_ids.npy  ref_hr.npy  ref_lr.npy  split.json  meta.json

Training, evaluation and figure scripts all read this cache, so every script sees
exactly the same split (the original notebooks re-shuffled without a seed in the
inference notebook, so the "test" set there overlapped the training set).
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import torch
from skimage.transform import resize
from torch.utils.data import Dataset
from tqdm import tqdm

CACHE_FILES = ("hr.npy", "lr.npy", "labels.npy", "volume_ids.npy", "ref_hr.npy", "ref_lr.npy", "split.json",
               "meta.json")


# ----------------------------------------------------------------------------- raw IO
def list_batches(raw_dir, file_type):
    files = glob.glob(os.path.join(raw_dir, f"{file_type}_batch_*.npy"))
    key = lambda p: int(re.search(r"_batch_(\d+)\.npy$", p).group(1))
    return sorted(files, key=key)


def raw_statistics(raw_dir, max_files=None):
    """Quick look at the raw arrays (dtype / range / label values) to choose a normalisation."""
    out = {}
    for ft in ("images", "labels"):
        files = list_batches(raw_dir, ft)[:max_files]
        info = []
        for f in files:
            a = np.load(f, mmap_mode="r")
            sub = np.asarray(a[: min(len(a), 8)])
            rec = dict(file=os.path.basename(f), shape=list(a.shape), dtype=str(a.dtype),
                       min=float(sub.min()), max=float(sub.max()), mean=float(sub.mean()),
                       p1=float(np.percentile(sub, 1)), p99=float(np.percentile(sub, 99)))
            if ft == "labels":
                rec["unique_values(first items)"] = [float(v) for v in np.unique(np.round(sub))[:20]]
            info.append(rec)
        out[ft] = info
    return out


# ----------------------------------------------------------------------------- transforms
def normalize(x, cfg):
    """Intensity normalisation. ``legacy255`` reproduces the notebooks (x / 255)."""
    mode = cfg.get("normalization", "legacy255")
    x = x.astype(np.float32, copy=False)
    if mode == "legacy255":
        return x / 255.0
    if mode == "window":
        lo, hi = cfg.get("window", [-1000.0, 400.0])
        return (np.clip(x, lo, hi) - lo) / float(hi - lo)
    if mode == "minmax":
        lo, hi = cfg["minmax_range"]  # fixed dataset-wide range, e.g. computed with `prepare_data --inspect`
        return (x - lo) / float(hi - lo)
    if mode == "none":
        return x
    raise ValueError(f"Unknown normalization '{mode}'")


def degrade(hr_slice, lr_size):
    """HR -> LR exactly as in the notebooks: skimage ``resize`` with anti-aliasing.

    Applied to the *normalised* float image with preserve_range=True. For float raw
    data this equals the notebook's ``resize(raw) / 255``. (If the raw data were uint8,
    the notebook version would have divided the LR input by 255 twice; this one does not.)
    """
    return resize(hr_slice, (lr_size, lr_size), anti_aliasing=True, preserve_range=True).astype(np.float32)


def _iter_slices(files, layout):
    """Yield (array_of_slices[N,H,W], volume_id_start_or_None) per raw batch file."""
    for f in files:
        a = np.load(f, mmap_mode="r")
        if layout == "slices":
            assert a.ndim == 3, f"{f}: expected (N,H,W) for layout=slices, got {a.shape}"
            yield a
        elif layout == "volumes":
            assert a.ndim == 4, f"{f}: expected (N,H,W,D) for layout=volumes, got {a.shape}"
            for v in range(a.shape[0]):
                yield np.moveaxis(np.asarray(a[v]), -1, 0)  # (D,H,W)
        else:
            raise ValueError(layout)


def _count(files, layout):
    n, groups = 0, []
    for f in files:
        a = np.load(f, mmap_mode="r")
        if layout == "slices":
            n += a.shape[0]
            groups.append(a.shape[0])
        else:
            for _ in range(a.shape[0]):
                n += a.shape[-1]
                groups.append(a.shape[-1])
        hw = a.shape[1:3]
    return n, groups, hw


# ----------------------------------------------------------------------------- prepare
def prepare_dataset(cfg, force=False, verbose=True):
    dcfg = cfg["data"]
    raw_dir, out_dir = cfg["paths"].get("raw_dir"), cfg["paths"]["processed_dir"]
    if not force and all(os.path.exists(os.path.join(out_dir, f)) for f in CACHE_FILES):
        if verbose:
            fp = json.load(open(os.path.join(out_dir, "meta.json"))).get("split_fingerprint", "-")
            print(f"[data] cache found in {out_dir} (split fingerprint {fp}; use --force to rebuild)")
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    if dcfg.get("source") == "nifti":
        from .nifti import prepare_nifti
        return prepare_nifti(cfg, out_dir, verbose)
    layout = dcfg.get("layout", "slices")
    img_files, lab_files = list_batches(raw_dir, "images"), list_batches(raw_dir, "labels")
    if not img_files:
        raise FileNotFoundError(f"No images_batch_*.npy in {raw_dir}")
    has_labels = len(lab_files) == len(img_files)
    n, groups, (H, W) = _count(img_files, layout)
    lr_size = H // dcfg["scale"]
    assert H == W == dcfg.get("hr_size", H), f"Expected square {dcfg.get('hr_size')} slices, got {H}x{W}"

    # Writing through memmaps keeps memory bounded for large (volumetric) cohorts.
    hr = np.lib.format.open_memmap(os.path.join(out_dir, "hr.npy"), "w+", np.float32, (n, H, W))
    lr = np.lib.format.open_memmap(os.path.join(out_dir, "lr.npy"), "w+", np.float32, (n, lr_size, lr_size))
    lab = np.lib.format.open_memmap(os.path.join(out_dir, "labels.npy"), "w+", np.uint8, (n, H, W))
    vol_ids = np.repeat(np.arange(len(groups)), groups) if layout == "volumes" else np.full(n, -1)

    i = 0
    lab_iter = _iter_slices(lab_files, layout) if has_labels else None
    for block in tqdm(_iter_slices(img_files, layout), desc="[data] preprocessing", disable=not verbose,
                      total=len(groups) if layout == "volumes" else len(img_files)):
        block = normalize(np.asarray(block), dcfg)
        k = block.shape[0]
        hr[i:i + k] = block
        for j in range(k):
            lr[i + j] = degrade(block[j], lr_size)
        if has_labels:
            lb = np.round(np.asarray(next(lab_iter)))
            lab[i:i + k] = (lb > 0) if dcfg.get("binarize_labels", True) else lb.astype(np.uint8)
        i += k
    hr.flush(); lr.flush(); lab.flush()
    np.save(os.path.join(out_dir, "volume_ids.npy"), vol_ids)

    # ---- reference set (excluded from train/val/test), as in the notebooks
    ref = dcfg.get("reference", {})
    if layout == "slices":
        ref_idx = np.arange(int(ref.get("n_slices", 271)))
    else:
        nv = int(ref.get("n_volumes", 1))
        ref_idx = np.where(vol_ids < nv)[0]
    np.save(os.path.join(out_dir, "ref_hr.npy"), np.asarray(hr[ref_idx]))
    np.save(os.path.join(out_dir, "ref_lr.npy"), np.asarray(lr[ref_idx]))

    split = make_split(n, ref_idx, vol_ids, dcfg.get("split", {}))
    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in split.items()}, f)

    meta = dict(n_slices=int(n), hr_size=int(H), lr_size=int(lr_size), layout=layout, has_labels=has_labels,
                n_volumes=int(len(groups)) if layout == "volumes" else None,
                sizes={k: len(split[k]) for k in ("train", "val", "test")}, n_ref=int(len(ref_idx)),
                data_cfg=dcfg, hr_min=float(np.min(hr[:: max(1, n // 200)])),
                hr_max=float(np.max(hr[:: max(1, n // 200)])))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if verbose:
        print(f"[data] {n} slices -> train {meta['sizes']['train']} | val {meta['sizes']['val']} | "
              f"test {meta['sizes']['test']} | ref {len(ref_idx)} | HR range ~[{meta['hr_min']:.3f}, {meta['hr_max']:.3f}]")
    return out_dir


def make_split(n, ref_idx, vol_ids, scfg):
    """Seeded split. ``by: slice`` reproduces the notebooks (random slice-level 80/10/10);
    ``by: volume`` keeps whole patients together (no slice of a test patient in training);
    ``file: path.json`` with {"train_volumes": [...], "val_volumes": [...], "test_volumes": [...]}
    uses a predefined patient split (e.g. the official MSD Task06 split)."""
    rng = np.random.default_rng(int(scfg.get("seed", 42)))
    test_size = float(scfg.get("test_size", 0.2))
    val_frac = float(scfg.get("val_fraction_of_test", 0.5))
    by = scfg.get("by", "slice")
    pool = np.setdiff1d(np.arange(n), ref_idx)

    if scfg.get("file"):
        with open(scfg["file"]) as f:
            sv = json.load(f)
        sel = lambda vs: pool[np.isin(vol_ids[pool], vs)]
        return dict(train=sel(sv["train_volumes"]), val=sel(sv["val_volumes"]), test=sel(sv["test_volumes"]),
                    by="file")
    if by == "slice":
        perm = rng.permutation(pool)
        n_test = int(len(perm) * test_size)
        n_val = int(n_test * val_frac)
        test_all = perm[:n_test]
        return dict(train=np.sort(perm[n_test:]), val=np.sort(test_all[:n_val]), test=np.sort(test_all[n_val:]),
                    by="slice")
    if by == "volume":
        vols = np.unique(vol_ids[pool])
        if vols[0] < 0:
            raise ValueError("split.by=volume needs layout=volumes (volume ids unknown for slice data)")
        perm = rng.permutation(vols)
        n_test = max(1, int(round(len(perm) * test_size)))
        n_val = max(1, int(round(n_test * val_frac)))
        n_test = max(n_test, n_val + 1)
        if n_test >= len(perm):
            raise ValueError(f"Too few volumes ({len(perm)}) for a volume-level split")
        test_v, val_v, train_v = perm[n_val:n_test], perm[:n_val], perm[n_test:]
        sel = lambda vs: pool[np.isin(vol_ids[pool], vs)]
        return dict(train=sel(train_v), val=sel(val_v), test=sel(test_v), by="volume",
                    train_volumes=train_v.tolist(), val_volumes=val_v.tolist(), test_volumes=test_v.tolist())
    raise ValueError(f"Unknown split.by '{by}'")


# ----------------------------------------------------------------------------- loading
class ProcessedData:
    """Handle to a prepared cache. Arrays are memory-mapped unless ``in_memory``."""

    def __init__(self, processed_dir, in_memory="auto", max_ram_gb=6.0):
        self.dir = processed_dir
        with open(os.path.join(processed_dir, "meta.json")) as f:
            self.meta = json.load(f)
        with open(os.path.join(processed_dir, "split.json")) as f:
            self.split = {k: np.asarray(v) if isinstance(v, list) else v for k, v in json.load(f).items()}
        mm = lambda name: np.load(os.path.join(processed_dir, name), mmap_mode="r")
        self.hr, self.lr, self.labels = mm("hr.npy"), mm("lr.npy"), mm("labels.npy")
        nbytes = self.hr.nbytes + self.lr.nbytes + self.labels.nbytes
        if in_memory is True or (in_memory == "auto" and nbytes < max_ram_gb * 1e9):
            self.hr, self.lr, self.labels = np.asarray(self.hr), np.asarray(self.lr), np.asarray(self.labels)
        self.ref_hr = np.load(os.path.join(processed_dir, "ref_hr.npy"))
        self.ref_lr = np.load(os.path.join(processed_dir, "ref_lr.npy"))

    def slice_groups(self):
        """Patient id (int) of every slice; -1 when unknown (legacy npy data)."""
        vid = np.load(os.path.join(self.dir, "volume_ids.npy"))
        cases = self.meta.get("cases")
        if not cases:
            return np.full(len(vid), -1, np.int64)
        from .nifti import patient_of
        pids = sorted({patient_of(c["name"]) for c in cases})
        vol_to_pid = np.array([pids.index(patient_of(c["name"])) for c in cases], np.int64)
        return np.where(vid >= 0, vol_to_pid[np.clip(vid, 0, None)], -1)

    def reference_indices(self):
        """Global indices of the held-out reference-bank slices (nifti data)."""
        vols = self.split.get("volumes", {}).get("reference") if isinstance(self.split.get("volumes"), dict) else None
        if vols is None:
            return None
        names = [c["name"] for c in self.meta["cases"]]
        vid = np.load(os.path.join(self.dir, "volume_ids.npy"))
        return np.where(np.isin(vid, [names.index(v) for v in vols]))[0]

    def refs(self, device="cpu", pool="bank"):
        """Reference pool for the retrieval-based models.

        pool="bank":       the held-out reference patients only (never used for train/val/test).
        pool="bank+train": the reference patients plus every training patient. Validation and test patients
                           are never in the pool; a training slice never retrieves a slice of its own patient
                           (see ``select_most_similar``), so the reference is always another person's scan.
        """
        if pool == "bank":
            ref_hr, ref_lr = self.ref_hr, self.ref_lr
            ridx = self.reference_indices()
            group = self.slice_groups()[ridx] if ridx is not None and len(ridx) == len(ref_hr) else                 np.full(len(ref_hr), -1, np.int64)
        elif pool == "bank+train":
            ridx = self.reference_indices()
            if ridx is None:
                raise ValueError("reference_pool 'bank+train' needs patient-level (nifti) data")
            idx = np.sort(np.concatenate([ridx, self.indices("train")]))
            assert not np.isin(idx, np.concatenate([self.indices("val"), self.indices("test")])).any()
            ref_hr, ref_lr, group = np.asarray(self.hr[idx]), np.asarray(self.lr[idx]), self.slice_groups()[idx]
        else:
            raise ValueError(f"Unknown reference_pool '{pool}'")
        return dict(hr=torch.from_numpy(np.ascontiguousarray(ref_hr)).unsqueeze(1).to(device),
                    lr=torch.from_numpy(np.ascontiguousarray(ref_lr)).unsqueeze(1).to(device),
                    group=torch.from_numpy(np.asarray(group, np.int64)).to(device))

    def indices(self, split):
        return np.asarray(self.split[split], dtype=np.int64)

    def sr_dataset(self, split):
        return SRDataset(self.lr, self.hr, self.indices(split))

    def seg_dataset(self, split, source="hr"):
        return SegDataset(self.lr if source == "lr" else self.hr, self.labels, self.indices(split))


class SRDataset(Dataset):
    """(lr [1,h,w], hr [1,H,W], global_index)"""

    def __init__(self, lr, hr, idx):
        self.lr, self.hr, self.idx = lr, hr, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return (torch.from_numpy(np.array(self.lr[j], dtype=np.float32))[None],
                torch.from_numpy(np.array(self.hr[j], dtype=np.float32))[None], j)


class SegDataset(Dataset):
    """(image [1,H,W], mask [1,H,W] float, global_index)"""

    def __init__(self, images, labels, idx):
        self.images, self.labels, self.idx = images, labels, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return (torch.from_numpy(np.array(self.images[j], dtype=np.float32))[None],
                torch.from_numpy(np.array(self.labels[j], dtype=np.float32))[None], j)
