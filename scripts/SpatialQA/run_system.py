#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from SpatialQA import dataio, metrics, paths, splits, systems, telemetry
from SpatialQA.dataio import iter_questions


def predict_file(system, obj):
    refs = list(iter_questions(obj))
    if hasattr(system, "predict_many"):
        return system.predict_many(refs)
    return {(r.story_index, r.question_index): system.predict(r.story, r.q) for r in refs}


def system_report(system):
    rep = getattr(system, "report", None)
    return rep() if callable(rep) else None


def failed_calls(obj) -> int:
    if isinstance(obj, dict):
        return sum(v if isinstance(v, int) and ("cli_error" in k or k.startswith(("error_", "fallback_error_", "sample_error_")))
                   else failed_calls(v) for k, v in obj.items())
    if isinstance(obj, list):
        return sum(failed_calls(x) for x in obj)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--datasets", nargs="+", default=["human", "auto"], choices=["human", "auto"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-public", action="store_true", help="skip the public-test prediction files")
    ap.add_argument("--backend", choices=["cli", "api"], default="cli", help="LLM systems: claude -p (cli) or the Anthropic API")
    ap.add_argument("--model", default=None, help="LLM systems: Claude model id (default: claude-opus-5-5 on cli, claude-opus-5 on api)")
    ap.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2", "v3"],
                    help="LLM prompt version (v2: + dataset flags; v3: v2 + the FR far-from convention)")
    ap.add_argument("--workers", type=int, default=8, help="LLM systems: concurrent requests")
    ap.add_argument("--samples", type=int, default=1, help="LLM systems: self-consistency, majority of N calls per question")
    ap.add_argument("--conv-from", default=None, metavar="PRED_FILE",
                    help="llm_conv: induce conventions from this cross-validation prediction file (no inner-fold runs)")
    ap.add_argument("--conv-rules", type=int, default=10, help="llm_conv: at most N induced rules")
    ap.add_argument("--limit-stories", type=int, default=None, help="first N dev stories only (smoke run; no public files)")
    ap.add_argument("--cv", type=int, default=0, metavar="K",
                    help="K-fold cross-validation over the WHOLE training file instead of dev (pred_<ds>_cv.json); no public files")
    ap.add_argument("--public-fit", choices=["fit", "full"], default="fit",
                    help="training view behind the public-test files: train_fit (default) or the whole train file")
    ap.add_argument("--replicate", type=int, default=0,
                    help="LLM systems: replicate R > 0 redraws every sampled call from sample index 100 * R (systems.REPLICATE)")
    a = ap.parse_args(argv)
    systems.REPLICATE["r"] = a.replicate
    systems.configure_llm(a.backend, a.model, a.effort, a.workers, a.prompt, a.samples)
    systems.CONV_OPTIONS.update({"pred_file": a.conv_from, "max_rules": a.conv_rules})
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    tag = a.tag or a.system
    out = paths.artifacts("runs", f"{datetime.now():%Y%m%d-%H%M%S}_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    scores, manifest = {}, {"system": a.system, "tag": tag, "created": datetime.now().isoformat(timespec="seconds"),
                           "split": splits.load_split()["version"], "datasets": a.datasets, "seconds": {},
                           "limit_stories": a.limit_stories, "public_fit": a.public_fit, "replicate": a.replicate, "reports": {}}
    for ds in a.datasets:
        t0 = time.monotonic()
        train = dataio.load(paths.data_file(ds, "train"))
        if a.cv:
            folds = splits.cv_folds(train, ds, a.cv)
            answers: dict = {}
            reports = []
            for j, fold in enumerate(folds):
                others = sorted(set(range(len(train["data"]))) - set(fold))
                sysobj = systems.build(a.system, ds, splits.subset(train, others))
                part = splits.subset(train, fold)
                got = predict_file(sysobj, part)
                answers.update({(fold[si], qi): v for (si, qi), v in got.items()})
                reports.append(system_report(sysobj))
                print(f"{ds} cv fold {j + 1}/{a.cv}: {len(fold)} stories done")
            pred_cv = dataio.fill_answers(train, answers)
            dataio.save(pred_cv, out / f"pred_{ds}_cv.json")
            scores[ds] = metrics.score_files(train, pred_cv)
            manifest["reports"][f"{ds}_cv"] = reports
            manifest["cv"] = {"k": a.cv, "folds": folds}
            manifest["seconds"][ds] = round(time.monotonic() - t0, 1)
            s = scores[ds]
            print(f"{ds} cv: " + " ".join(f"{m} {s[m]:.4f}" for m in (*metrics.METRICS, "primary_mean") if s[m] is not None)
                  + f" | n {s['n']}")
            continue
        fit, dev = splits.split_train(train, ds)
        if a.limit_stories:
            dev = splits.subset(dev, list(range(min(a.limit_stories, len(dev["data"])))))
        sysobj = systems.build(a.system, ds, fit)
        pred_dev = dataio.fill_answers(dev, predict_file(sysobj, dev))
        dataio.save(pred_dev, out / f"pred_{ds}_dev.json")
        scores[ds] = metrics.score_files(dev, pred_dev)
        manifest["reports"][f"{ds}_dev"] = system_report(sysobj)
        if not a.no_public and not a.limit_stories:
            test = dataio.load(paths.data_file(ds, "public"))
            pub_sys = systems.build(a.system, ds, train) if a.public_fit == "full" else sysobj
            pred = dataio.fill_answers(test, predict_file(pub_sys, test))
            manifest["reports"][f"{ds}_public"] = system_report(pub_sys)
            errs = dataio.validate_prediction(test, pred, ds)
            if errs:
                print(f"{ds} public: {len(errs)} validation problems, first: {errs[:3]}")
                manifest[f"{ds}_public_problems"] = errs[:50]
            dataio.save(pred, out / f"pred_{ds}_public.json")
        manifest["seconds"][ds] = round(time.monotonic() - t0, 1)
        s = scores[ds]
        print(f"{ds} dev: " + " ".join(f"{m} {s[m]:.4f}" for m in (*metrics.METRICS, "primary_mean") if s[m] is not None)
              + f" | n {s['n']}")
    if {"human", "auto"} <= set(scores):
        scores["combined"] = metrics.combine(scores["human"], scores["auto"])
        print("combined (Human + Auto) / 2: " + " ".join(f"{m} {v:.4f}" for m, v in scores["combined"].items()))
    bad = failed_calls(manifest["reports"])
    if bad:
        manifest["failed_calls"] = scores["failed_calls"] = bad
        print(f"WARNING: {bad} LLM calls failed and fell back to B0; these scores do not measure the system")
    (out / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    usage = telemetry.write_run(out, sum(manifest["seconds"].values()))
    manifest["usage"] = usage["all"]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    if usage["all"]["calls"]:
        print("usage: " + telemetry.one_line(usage))
    print(f"run: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
