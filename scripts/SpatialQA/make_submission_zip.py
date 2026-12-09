#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from SpatialQA import dataio


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", required=True, help="Auto prediction file")
    ap.add_argument("--human", required=True, help="Human prediction file")
    ap.add_argument("--auto-test", required=True, help="the Auto test file it answers")
    ap.add_argument("--human-test", required=True, help="the Human test file it answers")
    ap.add_argument("--out", required=True, help="the zip to write (must not exist)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        ap.error(f"{out} exists; pick a new name")
    members = {"auto.json": (Path(a.auto), a.auto_test, "auto"), "human.json": (Path(a.human), a.human_test, "human")}
    for name, (src, test, ds) in members.items():
        raw = src.read_bytes()
        errs = dataio.validate_prediction(dataio.load(test), json.loads(raw.decode("utf-8")), ds)
        if errs:
            print(f"NOT written: {name} has {len(errs)} validation problems (first: {errs[:3]})")
            return 1
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, (src, _, _) in members.items():
            z.write(src, name)
    with zipfile.ZipFile(out) as z:
        if sorted(z.namelist()) != sorted(members):
            print(f"BAD zip: members {z.namelist()}")
            return 1
        for name, (src, _, _) in members.items():
            if z.read(name) != src.read_bytes():
                print(f"BAD zip: {name} differs from {src}")
                return 1
    n = {ds: sum(1 for _ in dataio.iter_questions(dataio.load(src))) for _, (src, _, ds) in members.items()}
    print(f"wrote {out}: auto.json {n['auto']} questions, human.json {n['human']} questions, 0 validation problems; "
          f"sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
