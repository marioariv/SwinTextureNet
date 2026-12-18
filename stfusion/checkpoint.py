"""Checkpoint save/load, including the whole-model pickles written by the Colab notebooks.

New checkpoints are plain dicts:
    {"format": "stfusion-v1", "model_name", "model_params", "scale", "hr_size", "state_dict", "meta"}

Legacy checkpoints (``torch.save(model, 'model_X.pth')`` in the notebook) pickle classes as
``__main__.SwinIR`` etc. ``load_model`` remaps those names to the classes in ``stfusion.models``.
"""
import os
import pickle
import types

import torch

from .models import LEGACY_FILE_NAMES, NEEDS_REFERENCES, build_model, legacy_class_map


def save_checkpoint(path, model, model_name, model_params, scale, hr_size, meta=None, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    obj = dict(format="stfusion-v1", model_name=model_name, model_params=model_params or {}, scale=scale,
               hr_size=hr_size, state_dict=model.state_dict(), meta=meta or {})
    if extra:
        obj.update(extra)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class _LegacyUnpickler(pickle.Unpickler):
    _classes = None

    def find_class(self, module, name):
        if module == "__main__":
            if _LegacyUnpickler._classes is None:
                _LegacyUnpickler._classes = legacy_class_map()
            if name in _LegacyUnpickler._classes:
                return _LegacyUnpickler._classes[name]
            raise pickle.UnpicklingError(f"Legacy checkpoint references unknown class __main__.{name}")
        if module.startswith("timm.models.layers"):
            module = module.replace("timm.models.layers", "timm.layers")
        return super().find_class(module, name)


legacy_pickle_module = types.SimpleNamespace(Unpickler=_LegacyUnpickler, load=pickle.load, __name__="legacy_pickle")


def _fix_legacy_buffers(model):
    """Legacy STFusionNet stored the references as plain attributes; promote them to buffers."""
    for m in model.modules():
        for attr in ("ct_ref_normal", "ct_ref_downsampled"):
            if attr in m.__dict__ and isinstance(m.__dict__[attr], torch.Tensor):
                t = m.__dict__.pop(attr)
                m.register_buffer(attr, t)
        if "ct_ref_downsampled" in m._buffers and "ref_group" not in m._buffers:
            n = m._buffers["ct_ref_downsampled"].shape[0]
            m.register_buffer("ref_group", torch.full((n,), -1, dtype=torch.long), persistent=False)
    return model


def infer_name_from_path(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem in LEGACY_FILE_NAMES:
        return LEGACY_FILE_NAMES[stem]
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return parent if parent else stem


def load_model(path, device="cpu", refs=None, foreign_refs=False):
    """Return (model, info dict). Works with new checkpoints and with notebook pickles.

    ``foreign_refs=True``: use ``refs`` (e.g. another cohort's pool) instead of the pool the model was trained with:
    any bank stored in the checkpoint is dropped and the pool-size check is skipped (cross-cohort evaluation)."""
    obj = torch.load(path, map_location=device, weights_only=False, pickle_module=legacy_pickle_module)
    if isinstance(obj, torch.nn.Module):
        model = _fix_legacy_buffers(obj)
        info = dict(model_name=infer_name_from_path(path), legacy=True, path=path)
    elif isinstance(obj, dict) and obj.get("format") == "stfusion-v1":
        name = obj["model_name"]
        sd = obj["state_dict"]
        if name in NEEDS_REFERENCES:
            ref_keys = [k for k in sd if k.endswith(("ct_ref_downsampled", "ct_ref_normal", "ref_group"))]
            if foreign_refs:
                if refs is None:
                    raise ValueError(f"{path}: foreign_refs=True needs refs")
                sd = {k: v for k, v in sd.items() if k not in ref_keys}
            elif ref_keys:
                # older checkpoints stored the (small, held-out) reference bank inside the state_dict
                lr_k = [k for k in ref_keys if k.endswith("ct_ref_downsampled")][0]
                hr_k = [k for k in ref_keys if k.endswith("ct_ref_normal")]
                refs = dict(lr=sd[lr_k], hr=sd[hr_k[0]] if hr_k else None)
                sd = {k: v for k, v in sd.items() if k not in ref_keys}
            elif refs is None:
                raise ValueError(f"{path}: {name} needs the reference pool it was trained with: "
                                 f"load_model(path, refs=data.refs(pool=...)) (meta: {obj.get('meta', {})})")
            else:
                want = obj.get("meta", {}).get("n_references")
                if want is not None and int(want) != int(refs["lr"].shape[0]):
                    raise ValueError(f"{path}: trained with {want} references, got {refs['lr'].shape[0]} "
                                     f"(different reference_pool?)")
        model = build_model(name, obj["model_params"], obj["scale"], obj["hr_size"], refs=refs)
        model.load_state_dict(sd)
        info = dict(model_name=name, legacy=False, path=path, meta=obj.get("meta", {}),
                    model_params=obj["model_params"])
    elif isinstance(obj, dict) and "unet" in os.path.basename(path).lower() and \
            all(isinstance(v, torch.Tensor) for v in obj.values()):
        # notebook: torch.save(unet.state_dict(), '.../unet_model.pth')
        model = build_model("UNet", {"n_channels": 1, "n_classes": 1})
        model.load_state_dict(obj)
        info = dict(model_name="UNet", legacy=True, path=path)
    else:
        raise ValueError(f"{path}: unrecognised checkpoint (a bare state_dict? then build the model and "
                         f"call load_state_dict yourself).")
    return model.to(device).eval(), info
