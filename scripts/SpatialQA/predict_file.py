#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from SpatialQA import dataio, paths, systems, telemetry
from SpatialQA.dataio import iter_questions


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--dataset", required=True, choices=["human", "auto"])
    ap.add_argument("--input", required=True, help="a test file in the organizers' format (no answers)")
    ap.add_argument("--out", required=True, help="where to write the submission file")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--backend", choices=["cli", "api"], default="cli")
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2", "v3"],
                    help="LLM prompt version (v2: + dataset flags; v3: v2 + the FR far-from convention)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--samples", type=int, default=1, help="self-consistency: majority of N calls per question")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    systems.configure_llm(a.backend, a.model, a.effort, a.workers, a.prompt, a.samples)
    t0 = time.monotonic()
    test = dataio.load(a.input)
    train = dataio.load(paths.data_file(a.dataset, "train"))
    sysobj = systems.build(a.system, a.dataset, train)
    refs = list(iter_questions(test))
    answers = sysobj.predict_many(refs) if hasattr(sysobj, "predict_many") else \
        {(r.story_index, r.question_index): sysobj.predict(r.story, r.q) for r in refs}
    pred = dataio.fill_answers(test, answers)
    errs = dataio.validate_prediction(test, pred, a.dataset)
    tag = a.tag or f"file_{a.system}_{a.dataset}"
    rd = paths.artifacts("runs", f"{datetime.now():%Y%m%d-%H%M%S}_{tag}")
    rd.mkdir(parents=True, exist_ok=True)
    dataio.save(pred, rd / f"pred_{a.dataset}_{Path(a.input).stem}.json")
    rep = getattr(sysobj, "report", None)
    manifest = {"system": a.system, "dataset": a.dataset, "input": str(Path(a.input).resolve()),
                "input_sha256": __import__("hashlib").sha256(Path(a.input).read_bytes()).hexdigest(),
                "questions": len(refs), "stories": len(test["data"]), "fit": "full train file",
                "report": rep() if callable(rep) else None, "validation_problems": errs[:50],
                "seconds": round(time.monotonic() - t0, 1), "created": datetime.now().isoformat(timespec="seconds")}
    from run_system import failed_calls

    manifest["failed_calls"] = failed_calls(manifest["report"])
    usage = telemetry.write_run(rd, manifest["seconds"])
    manifest["usage"] = usage["all"]
    (rd / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    if usage["all"]["calls"]:
        print("usage: " + telemetry.one_line(usage))
    if manifest["failed_calls"]:
        print(f"WARNING: {manifest['failed_calls']} LLM calls failed and fell back to B0; rerun to fill them from the cache")
    if errs:
        print(f"INVALID: {len(errs)} problems, first {errs[:3]}; --out not written; run {rd}")
        return 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rd / f"pred_{a.dataset}_{Path(a.input).stem}.json", a.out)
    print(f"valid submission: {len(refs)} questions in {len(test['data'])} stories -> {a.out} "
          f"({manifest['seconds']} s; run {rd.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
