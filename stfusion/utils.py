import json
import os
import random
import tempfile

import numpy as np
import torch
import yaml


def load_config(path, overrides=None):
    """Load a YAML config. Relative paths in ``paths`` are resolved against the repo root."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = repo_root()
    os.environ.setdefault("STF_DATA", os.path.join(os.path.expanduser("~"), "stf_data"))

    def fix(v):
        v = os.path.expandvars(v)
        return os.path.normpath(v if os.path.isabs(v) else os.path.join(root, v))

    for k, v in cfg.get("paths", {}).items():
        if isinstance(v, str):
            cfg["paths"][k] = fix(v)
    for k, v in cfg.get("data", {}).items():
        if isinstance(v, str) and k.endswith("_dir"):
            cfg["data"][k] = fix(v)
    if isinstance(cfg.get("train", {}).get("init_from"), str):
        cfg["train"]["init_from"] = fix(cfg["train"]["init_from"])
    if isinstance(cfg.get("data", {}).get("split", {}).get("file"), str):
        cfg["data"]["split"]["file"] = fix(cfg["data"]["split"]["file"])
    for k, v in (overrides or {}).items():
        d = cfg
        keys = k.split(".")
        for kk in keys[:-1]:
            d = d.setdefault(kk, {})
        d[keys[-1]] = v
    cfg["_config_path"] = os.path.abspath(path)
    return cfg


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def seed_everything(seed=42, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_write_json(obj, path):
    """Atomic JSON write (survives interruptions)."""
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=float)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
