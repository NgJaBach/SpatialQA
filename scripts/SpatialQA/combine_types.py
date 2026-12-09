#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from SpatialQA import dataio, metrics, paths, splits
from SpatialQA.dataio import iter_questions


def _pred_path(name: str, fname: str | None) -> Path:
    p = Path(name)
    if p.is_file():
        return p
    d = p if p.is_dir() else paths.artifacts("runs", name)
    if fname is None:
        raise SystemExit(f"{name} is a folder: give --part")
    return d / fname


def combine(base: dict, take: dict, types: set[str]) -> tuple[dict, int]:
    out = json.loads(json.dumps(base))
    rb, rt, ro = list(iter_questions(base)), list(iter_questions(take)), list(iter_questions(out))
    if len(rb) != len(rt) or any((a.story_index, a.question_index, a.q["q_type"]) != (b.story_index, b.question_index, b.q["q_type"])
                                   for a, b in zip(rb, rt)):
        raise SystemExit("base and take do not answer the same questions in the same order")
    n = 0
    for o, t in zip(ro, rt):
        if o.q["q_type"] in types:
            o.q["answer"] = t.q["answer"]
            n += 1
    return out, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--take", required=True)
    ap.add_argument("--types", required=True, help="comma list of question types taken from --take, e.g. FR")
    ap.add_argument("--dataset", choices=["human", "auto"], required=True)
    ap.add_argument("--part", choices=["cv", "dev"], default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--input", default=None, help="test file: validate the result against it")
    ap.add_argument("--out", default=None, help="with --input: where to write the submission file")
    a = ap.parse_args(argv)
    types = {t.strip() for t in a.types.split(",") if t.strip()}
    fname = f"pred_{a.dataset}_{a.part}.json" if a.part else None
    base, take = dataio.load(_pred_path(a.base, fname)), dataio.load(_pred_path(a.take, fname))
    out, n = combine(base, take, types)

    if a.input:
        if not a.out:
            ap.error("--input needs --out")
        errs = dataio.validate_prediction(dataio.load(a.input), out, a.dataset)
        if errs:
            print(f"NOT written: {len(errs)} validation problems (first: {errs[:3]})")
            return 1
        dataio.save(out, a.out)
        print(f"valid submission: {len(list(iter_questions(out)))} questions, {n} of type {sorted(types)} from --take -> {a.out}")
        return 0

    if not (a.part and a.tag):
        ap.error("give --part and --tag (a derived run), or --input and --out (a submission file)")
    train = dataio.load(paths.data_file(a.dataset, "train"))
    gold = train if a.part == "cv" else splits.split_train(train, a.dataset)[1]
    scores = {a.dataset: metrics.score_files(gold, out)}
    run = paths.artifacts("runs", f"{datetime.now():%Y%m%d-%H%M%S}_{a.tag}")
    run.mkdir(parents=True)
    dataio.save(out, run / fname)
    (run / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"), "system": "combine_types",
        "derived_from": {"base": a.base, "take": a.take, "types": sorted(types)},
        "dataset": a.dataset, "part": a.part, "questions_taken": n, "llm_calls": 0}, indent=1), encoding="utf-8")
    print(f"{run.name}: {n} {sorted(types)} answers from {a.take}; {a.dataset} primary {scores[a.dataset]['primary_mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
