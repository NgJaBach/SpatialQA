#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from SpatialQA import dataio


def stories(d):
    return d["data"] if isinstance(d, dict) else d


def make(a) -> int:
    d = dataio.load(a.input)
    sub = copy.deepcopy(d)
    n = 0
    for st in stories(sub):
        st["questions"] = [q for q in st["questions"] if q.get("reasoning_type")]
        n += len(st["questions"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
    print(f"subset: {n} tagged questions in {len(stories(sub))} stories -> {a.out}")
    return 0


def merge(a) -> int:
    test = dataio.load(a.input)
    base = dataio.load(a.base)
    take = dataio.load(a.take)
    types = set(a.types.split(","))
    got = {}
    for si, st in enumerate(stories(take)):
        for q in st["questions"]:
            got[(si, q["q_id"])] = (q["q_type"], q["answer"])
    out = copy.deepcopy(base)
    changed = taken = 0
    for si, st in enumerate(stories(out)):
        for q in st["questions"]:
            k = (si, q["q_id"])
            if k in got and got[k][0] in types:
                taken += 1
                if sorted(map(str, q["answer"])) != sorted(map(str, got[k][1])):
                    changed += 1
                q["answer"] = got[k][1]
    errs = dataio.validate_prediction(test, out, "human")
    if errs:
        print(f"INVALID: {len(errs)} problems, first {errs[:2]}; not written")
        return 1
    dataio.save(out, Path(a.out))
    print(f"merged: {taken} subset answers of {sorted(types)} taken, {changed} differ from the base -> {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make"); m.add_argument("--input", required=True); m.add_argument("--out", required=True)
    g = sp.add_parser("merge")
    for k in ("--input", "--base", "--take", "--out"):
        g.add_argument(k, required=True)
    g.add_argument("--types", default="YN,FR,FB,CO")
    a = ap.parse_args(argv)
    return make(a) if a.cmd == "make" else merge(a)


if __name__ == "__main__":
    raise SystemExit(main())
