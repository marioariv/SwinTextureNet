"""Build the processed cache (normalise, LR generation, reference bank, seeded split).

    python scripts/prepare_data.py --config configs/covid.yaml --inspect   # look at raw ranges first
    python scripts/prepare_data.py --config configs/covid.yaml             # build cache
"""
import argparse
import json

import _bootstrap  # noqa: F401
from stfusion.data import prepare_dataset, raw_statistics
from stfusion.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--inspect", action="store_true", help="print raw dtype/range/label values and exit")
    ap.add_argument("--force", action="store_true", help="rebuild even if the cache exists")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.inspect:
        print(json.dumps(raw_statistics(cfg["paths"]["raw_dir"]), indent=2))
        print("\nHint: legacy255 divides by 255. If values look like HU (about -1024..3000) consider "
              "`normalization: window`; if they are already in [0,1] use `none`.")
        return
    prepare_dataset(cfg, force=a.force)


if __name__ == "__main__":
    main()
