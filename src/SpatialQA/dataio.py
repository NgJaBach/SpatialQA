from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Q_TYPES = ("YN", "FR", "FB", "CO")
YN_LABELS = ("Yes", "No", "DK")
FR_LABELS = ("bên trái", "bên phải", "bên trên", "bên dưới", "gần", "xa", "chạm vào", "DK")
CO_CHOICES = (0, 1, 2, 3)


@dataclass(frozen=True)
class QRef:
    story_index: int
    question_index: int
    story: str
    q: dict[str, Any]

    @property
    def q_type(self) -> str:
        return self.q["q_type"]


def load(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(obj: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    tmp.replace(path)


def iter_questions(obj: dict[str, Any]) -> Iterator[QRef]:
    for si, s in enumerate(obj["data"]):
        story = " ".join(s["story"])
        for qi, q in enumerate(s["questions"]):
            yield QRef(si, qi, story, q)


def fill_answers(test: dict[str, Any], answers: dict[tuple[int, int], list]) -> dict[str, Any]:
    out = copy.deepcopy(test)
    missing = []
    for si, s in enumerate(out["data"]):
        for qi, q in enumerate(s["questions"]):
            if (si, qi) not in answers:
                missing.append((si, qi))
                continue
            q["answer"] = answers[(si, qi)]
    if missing:
        raise ValueError(f"{len(missing)} questions have no answer, first {missing[:3]}")
    return out


def answer_problems(q: dict[str, Any], answer: Any, dataset: str) -> list[str]:
    t = q["q_type"]
    if not isinstance(answer, list):
        return [f"answer must be a list, got {type(answer).__name__}"]
    if t == "YN":
        if len(answer) != 1 or answer[0] not in YN_LABELS:
            return [f"YN answer must be one of {YN_LABELS} in a 1-element list, got {answer!r}"]
    elif t == "CO":
        if len(answer) != 1 or not isinstance(answer[0], int) or isinstance(answer[0], bool) or answer[0] not in CO_CHOICES:
            return [f"CO answer must be one int in {CO_CHOICES}, got {answer!r}"]
    elif t == "FR":
        if not answer or any(not isinstance(a, int) or isinstance(a, bool) or not 0 <= a < len(FR_LABELS) for a in answer):
            return [f"FR answer must be a non-empty list of ints 0..7, got {answer!r}"]
        if len(set(answer)) != len(answer):
            return [f"FR answer has duplicates: {answer!r}"]
    elif t == "FB":
        cands = q.get("candidate_answers") or []
        if any(a not in cands for a in answer):
            return [f"FB answer {answer!r} not within candidate blocks {cands!r}"]
        if len(set(answer)) != len(answer):
            return [f"FB answer has duplicates: {answer!r}"]
    else:
        return [f"unknown q_type {t!r}"]
    return []


def validate_prediction(test: dict[str, Any], pred: dict[str, Any], dataset: str) -> list[str]:
    errs: list[str] = []
    if set(pred) != set(test) or pred.get("name") != test.get("name"):
        errs.append(f"top level differs: {sorted(pred)} vs {sorted(test)}")
    if len(pred.get("data", [])) != len(test["data"]):
        return errs + [f"{len(pred.get('data', []))} stories vs {len(test['data'])} in the test file"]
    for si, (ps, ts) in enumerate(zip(pred["data"], test["data"])):
        if ps.get("story") != ts["story"]:
            errs.append(f"story {si}: text differs")
        if len(ps.get("questions", [])) != len(ts["questions"]):
            errs.append(f"story {si}: {len(ps.get('questions', []))} questions vs {len(ts['questions'])}")
            continue
        for qi, (pq, tq) in enumerate(zip(ps["questions"], ts["questions"])):
            extra = set(pq) - set(tq) - {"answer"}
            lost = set(tq) - set(pq)
            if extra or lost:
                errs.append(f"story {si} q {qi}: keys added {sorted(extra)} lost {sorted(lost)}")
            for k in tq:
                if k != "answer" and pq.get(k) != tq[k]:
                    errs.append(f"story {si} q {qi}: field {k!r} changed")
            if "answer" not in pq:
                errs.append(f"story {si} q {qi}: no answer")
            else:
                errs += [f"story {si} q {qi} ({tq['q_type']}): {e}" for e in answer_problems(tq, pq["answer"], dataset)]
    return errs
