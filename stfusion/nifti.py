"""Build the processed cache directly from the public NIfTI releases (patient-level split).

COVID-19 (Zenodo 3757476):  COVID-19-CT-Seg_20cases/*.nii.gz  + Infection_Mask/*.nii.gz (+ Lung_and_Infection_Mask/)
NSCLC (MSD Task06_Lung):    imagesTr/lung_XXX.nii.gz          + labelsTr/lung_XXX.nii.gz

Per volume:
  1. load, reorient to RAS (nibabel) and convert to axial slices in radiological display
     (anterior up, patient's right on the image left);
  2. intensity: HU clipped to ``window`` and scaled to [0, 1].  Volumes that are already 8-bit
     grey (0..255, e.g. the Radiopaedia cases of the COVID set) are scaled by /255;
  3. keep only slices that contain lung (lung mask if available, otherwise an HU criterion);
  4. HR = in-plane resize of the full field of view to ``hr_size`` (anti-aliased, bilinear);
     LR = HR resized by 1/scale with the same operator  -> 2-D, in-plane 4x SR, z untouched;
  5. labels resized with nearest neighbour.

Split: whole patients are assigned to reference / test / val / train (seeded, optionally stratified by
source), and written to split.json with the case names, so it can be reported in the paper.
"""
import glob
import json
import os
import shutil

import nibabel as nib
import numpy as np
from skimage.transform import resize
from tqdm import tqdm


def _case_files(d, pattern="*.nii.gz"):
    return sorted(f for f in glob.glob(os.path.join(d, pattern)) if not os.path.basename(f).startswith("._"))


def case_name(path):
    b = os.path.basename(path)
    return b[:-7] if b.endswith(".nii.gz") else os.path.splitext(b)[0]


def load_axial(path, dtype=np.float32):
    """Return (slices [Z, rows, cols], spacing (sx, sy, sz)) in radiological display orientation."""
    img = nib.as_closest_canonical(nib.load(path))
    vol = np.asarray(img.dataobj, dtype=dtype)  # RAS+: x increases towards the patient's Right
    # rows: anterior at the top (flip y); cols: patient's right on the image left (flip x)
    sl = np.transpose(vol[::-1, ::-1, :], (2, 1, 0))
    return np.ascontiguousarray(sl), tuple(float(z) for z in img.header.get_zooms()[:3])


def normalize_volume(sl, window):
    lo, hi = window
    vmin, vmax = float(sl.min()), float(sl.max())
    if vmin >= 0 and vmax <= 255:  # already 8-bit grey, not HU
        return np.clip(sl / 255.0, 0, 1).astype(np.float32), "gray8"
    return ((np.clip(sl, lo, hi) - lo) / float(hi - lo)).astype(np.float32), "hu"


def pad_square(a, value=0.0):
    """Pad [Z, r, c] to square rows == cols (centred) so the in-plane resize keeps the aspect ratio."""
    z, r, c = a.shape
    m = max(r, c)
    if r == c:
        return a
    pr, pc = m - r, m - c
    return np.pad(a, ((0, 0), (pr // 2, pr - pr // 2), (pc // 2, pc - pc // 2)), constant_values=value)


def lung_slices(sl_raw, mode, lung_mask=None, min_fraction=0.02, intensity_mode="hu"):
    z = sl_raw.shape[0]
    if mode == "none":
        return np.arange(z)
    if mode == "lung_mask" and lung_mask is not None:
        frac = (lung_mask > 0).reshape(z, -1).mean(1)
    else:  # HU criterion: aerated lung parenchyma
        if intensity_mode == "gray8":
            return np.arange(z)
        frac = ((sl_raw > -950) & (sl_raw < -500)).reshape(z, -1).mean(1)
    keep = np.where(frac >= min_fraction)[0]
    return keep if len(keep) else np.arange(z)


def source_of(name):
    for key in ("coronacases", "radiopaedia"):
        if key in name.lower():
            return key
    return "default"


def patient_of(name):
    """Several files can belong to one patient (e.g. radiopaedia_10_85902_1 / _3 are two series of case 10)."""
    parts = name.split("_")
    if parts[0].lower() == "radiopaedia" and len(parts) > 1:
        return f"radiopaedia_{parts[1]}"
    return name


def assign_split(names, scfg):
    """Patient-level split (all series of a patient go to the same role). Returns role -> list of case names."""
    rng = np.random.default_rng(int(scfg.get("seed", 42)))
    if scfg.get("file"):
        with open(scfg["file"]) as f:
            return json.load(f)
    patients = {}
    for n in names:
        patients.setdefault(patient_of(n), []).append(n)
    strata = {}
    for pid in sorted(patients):
        strata.setdefault(source_of(pid) if scfg.get("stratify_by_source", True) else "all", []).append(pid)
    for k in strata:
        strata[k] = list(rng.permutation(strata[k]))
    keys = sorted(strata)
    roles = {"reference": [], "test": [], "val": [], "train": []}
    turn = 0
    for role in ("reference", "test", "val"):
        for _ in range(int(scfg[f"n_{role}"])):
            for _try in range(len(keys)):
                k = keys[turn % len(keys)]
                turn += 1
                if strata[k]:
                    roles[role].append(str(strata[k].pop()))
                    break
    for k in keys:
        roles["train"] += [str(n) for n in strata[k]]
    # counts above are in patients; expand to files
    return {r: sorted(f for pid in pids for f in patients[pid]) for r, pids in roles.items()}


def prepare_nifti(cfg, out_dir, verbose=True):
    d = cfg["data"]
    H, scale = int(d["hr_size"]), int(d["scale"])
    h = H // scale
    imgs = _case_files(d["images_dir"])
    if not imgs:
        raise FileNotFoundError(f"No NIfTI files in {d['images_dir']}")
    names = [case_name(p) for p in imgs]
    lab_dir, lung_dir = d.get("labels_dir"), d.get("lung_mask_dir")
    fcfg = d.get("slice_filter", {"mode": "none"})
    stride = int(d.get("slice_stride", 1))

    tmp = os.path.join(out_dir, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    per_case = []
    for p, name in tqdm(list(zip(imgs, names)), desc="[nifti] volumes", disable=not verbose):
        raw, spacing = load_axial(p)
        flip = any(k in name.lower() for k in d.get("flip_vertical_for", []))  # wrong header orientation
        if flip:
            raw = raw[:, ::-1].copy()
        norm, imode = normalize_volume(raw, d.get("window", [-1000, 400]))
        lab = lung = None
        if lab_dir and os.path.exists(os.path.join(lab_dir, os.path.basename(p))):
            lab = load_axial(os.path.join(lab_dir, os.path.basename(p)), np.float32)[0]
            lab = lab[:, ::-1] if flip else lab
        if lung_dir and os.path.exists(os.path.join(lung_dir, os.path.basename(p))):
            lung = load_axial(os.path.join(lung_dir, os.path.basename(p)), np.float32)[0]
            lung = lung[:, ::-1] if flip else lung
        keep = lung_slices(raw, fcfg.get("mode", "none"), lung, fcfg.get("min_fraction", 0.02), imode)[::stride]
        norm_k = pad_square(norm[keep], 0.0)
        hr = resize(norm_k, (len(keep), H, H), order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)
        lr = resize(hr, (len(keep), h, h), order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)
        if lab is not None:
            lb = resize(pad_square((lab[keep] > 0).astype(np.float32)), (len(keep), H, H), order=0, anti_aliasing=False,
                        preserve_range=True) > 0.5
        else:
            lb = np.zeros((len(keep), H, H), bool)
        np.save(os.path.join(tmp, f"{name}_hr.npy"), hr)
        np.save(os.path.join(tmp, f"{name}_lr.npy"), lr)
        np.save(os.path.join(tmp, f"{name}_lb.npy"), lb.astype(np.uint8))
        per_case.append(dict(name=name, n_slices=int(len(keep)), n_slices_total=int(raw.shape[0]),
                             in_plane=list(raw.shape[1:]), spacing=spacing, intensity=imode,
                             raw_min=float(raw.min()), raw_max=float(raw.max()), source=source_of(name),
                             has_label=lab is not None, flipped_vertically=bool(flip), lesion_slices=int(lb.reshape(len(keep), -1).any(1).sum())))

    n = sum(c["n_slices"] for c in per_case)
    hr_all = np.lib.format.open_memmap(os.path.join(out_dir, "hr.npy"), "w+", np.float32, (n, H, H))
    lr_all = np.lib.format.open_memmap(os.path.join(out_dir, "lr.npy"), "w+", np.float32, (n, h, h))
    lb_all = np.lib.format.open_memmap(os.path.join(out_dir, "labels.npy"), "w+", np.uint8, (n, H, H))
    vol_ids = np.zeros(n, np.int64)
    i = 0
    for v, c in enumerate(per_case):
        k = c["n_slices"]
        hr_all[i:i + k] = np.load(os.path.join(tmp, f"{c['name']}_hr.npy"))
        lr_all[i:i + k] = np.load(os.path.join(tmp, f"{c['name']}_lr.npy"))
        lb_all[i:i + k] = np.load(os.path.join(tmp, f"{c['name']}_lb.npy"))
        vol_ids[i:i + k] = v
        i += k
    hr_all.flush(); lr_all.flush(); lb_all.flush()
    shutil.rmtree(tmp, ignore_errors=True)
    np.save(os.path.join(out_dir, "volume_ids.npy"), vol_ids)

    roles = assign_split(names, d.get("split", {}))
    vidx = {nm: v for v, nm in enumerate(names)}
    sel = lambda role: np.where(np.isin(vol_ids, [vidx[nm] for nm in roles[role]]))[0]
    ref_idx = sel("reference")
    np.save(os.path.join(out_dir, "ref_hr.npy"), np.asarray(hr_all[ref_idx]))
    np.save(os.path.join(out_dir, "ref_lr.npy"), np.asarray(lr_all[ref_idx]))
    split = dict(train=sel("train").tolist(), val=sel("val").tolist(), test=sel("test").tolist(),
                 by="patient", volumes=roles)
    split_txt = json.dumps(split, sort_keys=True)
    with open(os.path.join(out_dir, "split.json"), "w") as f:
        f.write(split_txt)
    import hashlib
    fingerprint = hashlib.sha256(split_txt.encode()).hexdigest()[:12]
    meta = dict(source="nifti", n_slices=int(n), hr_size=H, lr_size=h, layout="nifti", has_labels=bool(lab_dir),
                sizes={k: len(split[k]) for k in ("train", "val", "test")}, n_ref=int(len(ref_idx)),
                split_volumes=roles, split_fingerprint=fingerprint, cases=per_case, data_cfg=d, hr_min=0.0, hr_max=1.0)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if verbose:
        print(f"[nifti] {len(names)} volumes ({len(set(map(patient_of, names)))} patients), {n} slices -> " +
              " | ".join(f"{r} {len(set(map(patient_of, roles[r])))} pts / {len(sel(r))} slices" for r in ("train", "val", "test", "reference")))
        modes = {}
        for c in per_case:
            modes[c["intensity"]] = modes.get(c["intensity"], 0) + 1
        print(f"[nifti] intensity modes: {modes}")
        print(f"[nifti] split fingerprint: {fingerprint}  (must be identical on every machine)")
    return out_dir
