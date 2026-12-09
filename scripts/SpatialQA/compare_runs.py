#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from SpatialQA import dataio, paths, splits
from SpatialQA.compare import compare


def run_dir(name: str) -> Path:
    p = Path(name)
    return p if p.is_dir() else paths.artifacts("runs", name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--datasets", nargs="+", default=["human", "auto"], choices=["human", "auto"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--part", choices=["dev", "cv"], default="dev", help="dev predictions, or cross-validation over the whole train file")
    a = ap.parse_args(argv)
    ra, rb = run_dir(a.run_a), run_dir(a.run_b)
    result = {"run_a": ra.name, "run_b": rb.name}
    for ds in a.datasets:
        fa, fb = ra / f"pred_{ds}_{a.part}.json", rb / f"pred_{ds}_{a.part}.json"
        if not (fa.is_file() and fb.is_file()):
            print(f"{ds}: skipped (no pred_{ds}_{a.part}.json in both runs)")
            continue
        pa, pb = dataio.load(fa), dataio.load(fb)
        train = dataio.load(paths.data_file(ds, "train"))
        if a.part == "cv":
            dev = train
        else:
            _, dev = splits.split_train(train, ds)
            if len(pa["data"]) != len(dev["data"]):
                dev = splits.subset(dev, list(range(len(pa["data"]))))
        res = compare(dev, pa, pb, n_boot=a.n_boot)
        result[ds] = res
        print(f"== {ds} {a.part}, {res['_meta']['stories']} stories, B = {rb.name} minus A = {ra.name}")
        for m, r in res.items():
            if m.startswith("_") or r["delta"] is None:
                continue
            print(f"  {m:13s} A {r['a']:.4f}  B {r['b']:.4f}  delta {r['delta']:+.4f}  95% [{r['lo']:+.4f}, {r['hi']:+.4f}]"
                  f"  P(B better) {r['p_b_better']:.2f}")
    (rb / f"compare_{a.part}_vs_{ra.name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
