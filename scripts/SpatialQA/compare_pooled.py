#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from SpatialQA import dataio, paths, splits
from SpatialQA.compare import compare_pooled


def run_dir(name: str) -> Path:
    p = Path(name)
    return p if p.is_dir() else paths.artifacts("runs", name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--dataset", choices=["human", "auto"], default="human")
    ap.add_argument("--part", choices=["dev", "cv"], default="cv")
    ap.add_argument("--label", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    fname = f"pred_{a.dataset}_{a.part}.json"
    preds_a = [dataio.load(run_dir(r) / fname) for r in a.a]
    preds_b = [dataio.load(run_dir(r) / fname) for r in a.b]
    train = dataio.load(paths.data_file(a.dataset, "train"))
    if a.part == "cv":
        gold = train
    else:
        _, gold = splits.split_train(train, a.dataset)
        if len(preds_a[0]["data"]) != len(gold["data"]):
            gold = splits.subset(gold, list(range(len(preds_a[0]["data"]))))
    res = compare_pooled(gold, preds_a, preds_b, n_boot=a.n_boot)
    print(f"== {a.dataset} {a.part}, {res['_meta']['stories']} stories, replicates A {len(preds_a)} / B {len(preds_b)}"
          + (f" [{a.label}]" if a.label else ""))
    for m, r in res.items():
        if m.startswith("_") or r["delta"] is None:
            continue
        reps = " ".join(f"{d:+.4f}" for d in r["replicate_deltas"] if d is not None)
        print(f"  {m:13s} A {r['a']:.4f}  B {r['b']:.4f}  delta {r['delta']:+.4f}  95% [{r['lo']:+.4f}, {r['hi']:+.4f}]"
              f"  P(B better) {r['p_b_better']:.2f}" + (f"  per replicate {reps}" if reps else ""))
    if a.label:
        out = paths.artifacts("claims", f"{a.label}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"a": a.a, "b": a.b, "dataset": a.dataset, "part": a.part, "result": res}, indent=1),
                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
