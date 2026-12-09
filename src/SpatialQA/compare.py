from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from .dataio import iter_questions
from .metrics import METRICS, PRIMARY, _norm, jaccard


def question_scores(gold: dict[str, Any], pred: dict[str, Any]) -> list[tuple[int, str, float]]:
    g, p = list(iter_questions(gold)), list(iter_questions(pred))
    if len(g) != len(p):
        raise ValueError(f"{len(p)} predicted questions vs {len(g)} gold")
    out = []
    for gq, pq in zip(g, p):
        if (gq.story_index, gq.question_index, gq.q_type) != (pq.story_index, pq.question_index, pq.q_type):
            raise ValueError(f"misaligned question at story {gq.story_index} q {gq.question_index}")
        t = gq.q_type
        pa, ga = _norm(t, pq.q.get("answer")), _norm(t, gq.q["answer"])
        hit = float(pa is not None and pa == ga)
        if t in ("YN", "CO"):
            out.append((gq.story_index, f"{t}_acc", hit))
        else:
            out.append((gq.story_index, f"{t}_em", hit))
            out.append((gq.story_index, f"{t}_jaccard", jaccard(pa, ga) if pa is not None else 0.0))
    return out


def _metrics(by_story: dict[int, dict[str, list[float]]], stories: list[int]) -> dict[str, float | None]:
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for s in stories:
        for m, vals in by_story[s].items():
            sums[m] += sum(vals)
            counts[m] += len(vals)
    out: dict[str, float | None] = {m: (sums[m] / counts[m] if counts[m] else None) for m in METRICS}
    prim = [out[m] for m in PRIMARY if out[m] is not None]
    out["primary_mean"] = sum(prim) / len(prim) if prim else None
    return out


def compare(gold: dict[str, Any], pred_a: dict[str, Any], pred_b: dict[str, Any], *, n_boot: int = 2000,
            seed: int = 20260928) -> dict[str, dict[str, float | None]]:
    per: list[dict[int, dict[str, list[float]]]] = []
    for pred in (pred_a, pred_b):
        d: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for s, m, v in question_scores(gold, pred):
            d[s][m].append(v)
        per.append(d)
    stories = sorted(set(per[0]) | set(per[1]))
    a_full, b_full = _metrics(per[0], stories), _metrics(per[1], stories)
    rng = random.Random(seed)
    deltas: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        draw = [rng.choice(stories) for _ in stories]
        ma, mb = _metrics(per[0], draw), _metrics(per[1], draw)
        for m in (*METRICS, "primary_mean"):
            if ma[m] is not None and mb[m] is not None:
                deltas[m].append(mb[m] - ma[m])
    out: dict[str, dict[str, float | None]] = {}
    for m in (*METRICS, "primary_mean"):
        ds = sorted(deltas[m])
        a, b = a_full[m], b_full[m]
        out[m] = {"a": a, "b": b, "delta": None if a is None or b is None else b - a,
                  "lo": ds[int(0.025 * (len(ds) - 1))] if ds else None,
                  "hi": ds[int(0.975 * (len(ds) - 1))] if ds else None,
                  "p_b_better": (sum(x > 0 for x in ds) / len(ds)) if ds else None}
    out["_meta"] = {"stories": len(stories), "n_boot": n_boot, "seed": seed}
    return out


def compare_pooled(gold: dict[str, Any], preds_a: list[dict[str, Any]], preds_b: list[dict[str, Any]], *,
                   n_boot: int = 2000, seed: int = 20260930) -> dict[str, dict[str, Any]]:
    def per_story(preds):
        d: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for pred in preds:
            for s, m, v in question_scores(gold, pred):
                d[s][m].append(v)
        return d
    pa, pb = per_story(preds_a), per_story(preds_b)
    stories = sorted(set(pa) | set(pb))
    a_full, b_full = _metrics(pa, stories), _metrics(pb, stories)
    rng = random.Random(seed)
    deltas: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        draw = [rng.choice(stories) for _ in stories]
        ma, mb = _metrics(pa, draw), _metrics(pb, draw)
        for m in (*METRICS, "primary_mean"):
            if ma[m] is not None and mb[m] is not None:
                deltas[m].append(mb[m] - ma[m])
    pairs = []
    if len(preds_a) == len(preds_b):
        for x, y in zip(preds_a, preds_b):
            one = compare(gold, x, y, n_boot=200, seed=seed)
            pairs.append({m: one[m]["delta"] for m in (*METRICS, "primary_mean")})
    out: dict[str, dict[str, Any]] = {}
    for m in (*METRICS, "primary_mean"):
        ds = sorted(deltas[m])
        a, b = a_full[m], b_full[m]
        out[m] = {"a": a, "b": b, "delta": None if a is None or b is None else b - a,
                  "lo": ds[int(0.025 * (len(ds) - 1))] if ds else None,
                  "hi": ds[int(0.975 * (len(ds) - 1))] if ds else None,
                  "p_b_better": (sum(x > 0 for x in ds) / len(ds)) if ds else None,
                  "replicate_deltas": [p[m] for p in pairs]}
    out["_meta"] = {"stories": len(stories), "n_boot": n_boot, "seed": seed, "replicates": [len(preds_a), len(preds_b)]}
    return out
