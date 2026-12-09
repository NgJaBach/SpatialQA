from __future__ import annotations

from collections import Counter
from typing import Any

from .dataio import iter_questions


class Majority:
    def __init__(self) -> None:
        self.counts: dict[str, Counter] = {}

    def fit(self, obj: dict[str, Any]) -> "Majority":
        self.counts = {}
        for r in iter_questions(obj):
            a = r.q["answer"]
            key = tuple(sorted(a, key=str)) if r.q_type in ("FR", "FB") else tuple(a)
            self.counts.setdefault(r.q_type, Counter())[key] += 1
        return self

    def predict(self, q: dict[str, Any]) -> list:
        t = q["q_type"]
        cands = set(q.get("candidate_answers") or [])
        for key, _ in self.counts[t].most_common():
            if t != "FB" or set(key) <= cands:
                return list(key)
        return []
