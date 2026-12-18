"""Anatomical regions of a normalised HR slice, for region-restricted metrics.

The processed data keep only the lesion labels (tumour for NSCLC, infection for COVID-19), so the lung and body masks
are derived from the HR intensities, with the same rule in both cohorts:

    HU = lo + v * (hi - lo)                  (inverse of the lung window used in preprocessing)
    air   = HU < -400
    lungs = air components that do not touch the image border (removes outside air and the zero padding),
            holes filled per component (vessels, nodules), closed with a 3-px disk, plus the lesion label
    body  = largest component of HU > -500, holes filled, plus the lungs
    lung boundary / lesion boundary = band of +-3 px around the mask edge

Regions are computed on the HR (ground-truth) slice only, so they are identical for every model.
"""
import numpy as np
from scipy import ndimage as ndi

AIR_HU, BODY_HU, MIN_LUNG_FRAC, BAND_PX = -400.0, -500.0, 0.002, 3


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def to_hu(v, window):
    lo, hi = window
    return lo + np.asarray(v, np.float32) * (hi - lo)


def lung_mask(hr, window, lesion=None):
    hu = to_hu(hr, window)
    air = hu < AIR_HU
    lab, n = ndi.label(air)
    if n == 0:
        return np.zeros_like(air)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if (i + 1) not in border and s >= MIN_LUNG_FRAC * air.size]
    m = np.zeros_like(air)
    for k in keep:
        m |= ndi.binary_fill_holes(lab == k)
    m = ndi.binary_closing(m, structure=_disk(3))
    if lesion is not None:
        m |= lesion > 0
    return ndi.binary_fill_holes(m)


def body_mask(hr, window, lungs=None):
    tissue = to_hu(hr, window) > BODY_HU
    lab, n = ndi.label(tissue)
    if n == 0:
        return np.zeros_like(tissue)
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    m = ndi.binary_fill_holes(lab == (int(np.argmax(sizes)) + 1))
    if lungs is not None:
        m |= lungs
    return ndi.binary_fill_holes(m)


def boundary_band(mask, px=BAND_PX):
    if not mask.any():
        return mask
    d = _disk(px)
    return ndi.binary_dilation(mask, structure=d) & ~ndi.binary_erosion(mask, structure=d)


def regions(hr, window, lesion=None, min_lesion_px=20):
    """{name: bool mask}. Lesion regions only when the slice has >= min_lesion_px lesion pixels."""
    lungs = lung_mask(hr, window, lesion)
    out = {"image": np.ones(hr.shape, bool), "body": body_mask(hr, window, lungs), "lung": lungs,
           "lung_boundary": boundary_band(lungs)}
    if lesion is not None and (lesion > 0).sum() >= min_lesion_px:
        les = lesion > 0
        out["lesion"] = les
        out["lesion_boundary"] = boundary_band(les)
    return out
