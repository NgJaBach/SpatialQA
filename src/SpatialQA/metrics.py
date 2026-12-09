from __future__ import annotations

from collections import defaultdict
from typing import Any

from .dataio import iter_questions

METRICS = ("YN_acc", "FR_em", "FR_jaccard", "FB_em", "FB_jaccard", "CO_acc")
PRIMARY = ("YN_acc", "FR_em", "FB_em", "CO_acc")


def _norm(t: str, a: Any) -> Any:
    if not isinstance(a, list):
        return None
    if t in ("FR", "FB"):
        return frozenset(a)
    return tuple(a)


def jaccard(p: frozenset, g: frozenset) -> float:
    if not p and not g:
        return 1.0
    return len(p & g) / len(p | g)


def score_pairs(pairs: list[tuple[str, Any, Any]]) -> dict[str, Any]:
    acc: dict[str, list[float]] = defaultdict(list)
    for t, pred, gold in pairs:
        p, g = _norm(t, pred), _norm(t, gold)
        if t in ("YN", "CO"):
            acc[f"{t}_acc"].append(float(p is not None and p == g))
        else:
            acc[f"{t}_em"].append(float(p is not None and p == g))
            acc[f"{t}_jaccard"].append(jaccard(p, g) if p is not None else 0.0)
    out: dict[str, Any] = {m: (sum(v) / len(v) if v else None) for m, v in ((m, acc.get(m, [])) for m in METRICS)}
    out["n"] = {t: sum(1 for x in pairs if x[0] == t) for t in ("YN", "FR", "FB", "CO")}
    prim = [out[m] for m in PRIMARY if out[m] is not None]
    out["primary_mean"] = sum(prim) / len(prim) if prim else None
    return out


def score_files(gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    g = list(iter_questions(gold))
    p = list(iter_questions(pred))
    if len(g) != len(p):
        raise ValueError(f"{len(p)} predicted questions vs {len(g)} gold")
    pairs = []
    for gq, pq in zip(g, p):
        if (gq.story_index, gq.question_index) != (pq.story_index, pq.question_index) or gq.q_type != pq.q_type:
            raise ValueError(f"misaligned question at story {gq.story_index} q {gq.question_index}")
        pairs.append((gq.q_type, pq.q.get("answer"), gq.q["answer"]))
    return score_pairs(pairs)


def combine(human: dict[str, Any], auto: dict[str, Any]) -> dict[str, Any]:
    out = {m: (human[m] + auto[m]) / 2 for m in (*METRICS, "primary_mean") if human.get(m) is not None and auto.get(m) is not None}
    return out
