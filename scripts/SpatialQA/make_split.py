#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from SpatialQA import dataio, paths, splits

DEV = {"auto": 1000, "human": 12}
SEED = 20260927


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if splits.SPLIT_FILE.exists() and not a.force:
        print(f"{splits.SPLIT_FILE} exists (pass --force to rewrite it)")
        return 1
    n = {ds: len(dataio.load(paths.data_file(ds, "train"))["data"]) for ds in DEV}
    spec = splits.make_split(n, DEV, SEED)
    splits.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    splits.SPLIT_FILE.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    for ds in DEV:
        obj = dataio.load(paths.data_file(ds, "train"))
        fit, dev = splits.split_train(obj, ds, spec)
        nq = lambda o: sum(len(s["questions"]) for s in o["data"])
        print(f"{ds}: train_fit {len(fit['data'])} stories / {nq(fit)} q; dev {len(dev['data'])} stories / {nq(dev)} q")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
