from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any, Callable

from .dataio import FR_LABELS, iter_questions
from .llm import FR_GLOSS, format_question
from .metrics import _norm
from .splits import cv_folds, subset

log = logging.getLogger("SpatialQA.conventions")

INNER_SEED = 20260929

INDUCE_SYSTEM = """You study the mistakes a model made on training questions of ViSPARTQA-{dataset}, a Vietnamese spatial reasoning benchmark adapted from SpartQA (stories about blocks A, B, C and the shapes inside them; question types YN, FR, FB, CO). Your goal is to recover the conventions the dataset's annotators followed, so that the model's future answers match theirs.

For each mistake you see the story, the question, the gold answer and the model's answer. The model already knows the task rules and saw annotated examples; it answered these questions wrongly anyway. Write general rules that would turn its answers into the gold ones: how a question type or phrasing is read, when an answer is DK, which relations an FR answer lists, how relations between blocks carry over to their objects, how FB and CO candidates are judged.

- A rule must be general (no story-specific objects) and apply to future stories.
- Prefer rules that explain several mistakes. Some gold answers are noise (annotators may have looked at the picture behind the story): do not write a rule for one odd answer that a sensible reader could not predict.
- Say what to do, concretely, in one or two sentences; tag each rule with the question types it applies to.
- At most {max_rules} rules, most important first. An empty list is fine if the mistakes show no pattern."""

RULES_SCHEMA = {
    "type": "object",
    "properties": {"rules": {"type": "array", "items": {
        "type": "object",
        "properties": {"types": {"type": "array", "items": {"type": "string", "enum": ["YN", "FR", "FB", "CO"]}},
                       "rule": {"type": "string"}},
        "required": ["types", "rule"], "additionalProperties": False}}},
    "required": ["rules"], "additionalProperties": False,
}


def answer_words(q: dict[str, Any], ans: list | None) -> str:
    if ans is None:
        return "(none)"
    t = q["q_type"]
    if t == "YN":
        return str(ans[0])
    if t == "FR":
        return ", ".join(FR_GLOSS[i] for i in ans) or "(empty)"
    if t == "FB":
        return ", ".join(str(b) for b in ans) or "(no block)"
    cands = q.get("candidate_answers") or []
    names = {0: f"the first ({cands[0] if cands else '?'})", 1: f"the second ({cands[1] if len(cands) > 1 else '?'})",
             2: "both", 3: "neither"}
    return names.get(ans[0], str(ans[0]))


def mistakes_text(view: dict[str, Any], pred: dict[tuple[int, int], list], version: str = "v1") -> tuple[str, Counter]:
    by_story: dict[int, list[str]] = {}
    count: Counter = Counter()
    for r in iter_questions(view):
        got = pred.get((r.story_index, r.question_index))
        if got is not None and _norm(r.q_type, got) == _norm(r.q_type, r.q["answer"]):
            continue
        count[r.q_type] += 1
        by_story.setdefault(r.story_index, []).append(
            f"{format_question(r.q, version)}\nGold: {answer_words(r.q, r.q['answer'])}\nModel: {answer_words(r.q, got)}")
    parts = []
    for n, (si, items) in enumerate(sorted(by_story.items()), 1):
        story = " ".join(view["data"][si]["story"])
        parts.append(f"<story {n}>\n{story}\n</story {n}>\n" + "\n\n".join(items))
    return "\n\n".join(parts), count


def rules_text(rules: list[dict[str, Any]]) -> str:
    return "\n".join(f"- [{', '.join(r['types'])}] {r['rule'].strip()}" for r in rules if r.get("rule", "").strip())


def predictions_for(view: dict[str, Any], pred_file: dict[str, Any]) -> dict[tuple[int, int], list]:
    by_text = {" ".join(s["story"]): s for s in pred_file["data"]}
    out: dict[tuple[int, int], list] = {}
    for si, s in enumerate(view["data"]):
        p = by_text.get(" ".join(s["story"]))
        if p is None or len(p["questions"]) != len(s["questions"]):
            raise ValueError(f"story {si} of the view is not in the prediction file")
        for qi, (q, pq) in enumerate(zip(s["questions"], p["questions"])):
            if q["question"] != pq["question"]:
                raise ValueError(f"question {si}/{qi} differs from the prediction file")
            out[(si, qi)] = pq.get("answer")
    return out


def induce(dataset: str, view: dict[str, Any], make_predictor: Callable[[dict[str, Any]], Any] | None, caller: Any, *,
           k: int = 2, max_rules: int = 10, version: str = "v1",
           pred_file: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    if pred_file is not None:
        pred = predictions_for(view, pred_file)
    else:
        folds = cv_folds(view, dataset, k, seed=INNER_SEED)
        pred = {}
        for fold in folds:
            others = sorted(set(range(len(view["data"]))) - set(fold))
            part = subset(view, fold)
            got = make_predictor(subset(view, others)).predict_many(list(iter_questions(part)))
            pred.update({(fold[si], qi): v for (si, qi), v in got.items()})
    text, count = mistakes_text(view, pred, version)
    n = sum(1 for _ in iter_questions(view))
    rep: dict[str, Any] = {"inner_k": None if pred_file is not None else k, "from_pred_file": pred_file is not None,
                           "inner_questions": n, "inner_wrong": dict(count),
                           "inner_primary_right": n - sum(count.values())}
    if not text:
        rep["rules"] = []
        return "", rep
    fr = ", ".join(f"{i} {lab} ({gl})" for i, (lab, gl) in enumerate(zip(FR_LABELS, FR_GLOSS)))
    system = INDUCE_SYSTEM.format(dataset=dataset.capitalize(), max_rules=max_rules)
    user = (f"FR answers are sets of relation labels: {fr}. CO answers: the first candidate, the second, both, or neither.\n\n"
            f"The model's mistakes ({sum(count.values())} of {n} questions):\n\n{text}")
    reply = caller.run([("induce", system, user, RULES_SCHEMA)]).get("induce")
    rules = (reply or {}).get("rules") or []
    rules = rules[:max_rules]
    rep["rules"] = rules
    rep["induce_reply_ok"] = reply is not None
    log.info("induced %d rules from %d mistakes", len(rules), sum(count.values()))
    return rules_text(rules), rep


def dump(rep: dict[str, Any]) -> str:
    return json.dumps(rep, ensure_ascii=False, indent=1)


def type_accuracy(view: dict[str, Any], pred: dict[tuple[int, int], list]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for r in iter_questions(view):
        got = pred.get((r.story_index, r.question_index))
        acc = out.setdefault(r.q_type, [0, 0])
        acc[0] += int(got is not None and _norm(r.q_type, got) == _norm(r.q_type, r.q["answer"]))
        acc[1] += 1
    return out


def induce_gated(dataset: str, view: dict[str, Any], make_predictor: Callable[..., Any], caller: Any, *,
                 max_rules: int = 10, version: str = "v1") -> tuple[str, dict[str, bool], dict[str, Any]]:
    halves = cv_folds(view, dataset, 2, seed=INNER_SEED)
    parts = [subset(view, h) for h in halves]
    plain: list[dict] = []
    for i in (0, 1):
        plain.append(make_predictor(parts[1 - i], None).predict_many(list(iter_questions(parts[i]))))
    rules_i, texts = [], []
    fr = ", ".join(f"{i} {lab} ({gl})" for i, (lab, gl) in enumerate(zip(FR_LABELS, FR_GLOSS)))
    system = INDUCE_SYSTEM.format(dataset=dataset.capitalize(), max_rules=max_rules)
    counts = []
    for i in (0, 1):
        text, count = mistakes_text(parts[i], plain[i], version)
        texts.append(text)
        counts.append(count)
    jobs = []
    for i in (0, 1):
        n = sum(1 for _ in iter_questions(parts[i]))
        if texts[i]:
            jobs.append((f"half{i}", system, f"FR answers are sets of relation labels: {fr}. CO answers: the first candidate, "
                         f"the second, both, or neither.\n\nThe model's mistakes ({sum(counts[i].values())} of {n} questions):\n\n{texts[i]}",
                         RULES_SCHEMA))
    both_text = "\n\n".join(t for t in texts if t)
    n_all = sum(1 for _ in iter_questions(view))
    if both_text:
        jobs.append(("all", system, f"FR answers are sets of relation labels: {fr}. CO answers: the first candidate, the second, "
                     f"both, or neither.\n\nThe model's mistakes ({sum(sum(c.values()) for c in counts)} of {n_all} questions):\n\n{both_text}",
                     RULES_SCHEMA))
    replies = caller.run(jobs) if jobs else {}
    for i in (0, 1):
        rules_i.append(((replies.get(f"half{i}") or {}).get("rules") or [])[:max_rules])
    held: list[dict] = []
    for i in (0, 1):
        other = 1 - i
        held.append(make_predictor(parts[i], rules_text(rules_i[i]) or None).predict_many(list(iter_questions(parts[other])))
                    if rules_i[i] else plain[other])
    acc_plain, acc_rules = {}, {}
    for other, i in ((1, 0), (0, 1)):
        for t, (right, n) in type_accuracy(parts[other], plain[other]).items():
            acc_plain.setdefault(t, [0, 0])
            acc_plain[t][0] += right
            acc_plain[t][1] += n
        for t, (right, n) in type_accuracy(parts[other], held[i]).items():
            acc_rules.setdefault(t, [0, 0])
            acc_rules[t][0] += right
            acc_rules[t][1] += n
    gate = {t: acc_rules.get(t, [0, 1])[0] > acc_plain[t][0] for t in acc_plain}
    final = ((replies.get("all") or {}).get("rules") or [])[:max_rules]
    rep = {"halves": [len(h) for h in halves], "inner_wrong": [dict(c) for c in counts],
           "held_out_plain": acc_plain, "held_out_rules": acc_rules, "gate": gate,
           "half_rules": [len(r) for r in rules_i], "rules": final,
           "replies_ok": {k: v is not None for k, v in replies.items()}}
    log.info("gated conventions: %s (plain %s, rules %s)", gate, acc_plain, acc_rules)
    return rules_text(final), gate, rep
