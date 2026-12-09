from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Sequence

from . import telemetry
from .dataio import QRef, answer_problems
from .symbolic.question import Desc, ParseError, Query, evaluate
from .symbolic.scene import RELATIONS, Scene

log = logging.getLogger("SpatialQA.neuro")

REL_ENUM = list(RELATIONS)
EDGE_ENUM = ["top", "bottom", "left", "right"]
QUANT = {"the": "def", "a": "any", "all": "all"}
QUANT_BACK = {v: k for k, v in QUANT.items()}


def _nullable(t: dict) -> dict:
    return {"anyOf": [t, {"type": "null"}]}


def _desc_schema(depth: int) -> dict:
    props: dict[str, Any] = {
        "quantifier": {"type": "string", "enum": list(QUANT)},
        "shape": _nullable({"type": "string"}),
        "size": _nullable({"type": "string", "enum": ["small", "medium", "large"]}),
        "color": _nullable({"type": "string"}),
        "ordinal": _nullable({"type": "integer"}),
        "block": _nullable({"type": "string"}),
        "edge": _nullable({"type": "string", "enum": EDGE_ENUM}),
    }
    if depth > 0:
        props["relations"] = {"type": "array", "items": {
            "type": "object", "properties": {"relation": {"type": "string", "enum": REL_ENUM}, "of": _desc_schema(depth - 1)},
            "required": ["relation", "of"], "additionalProperties": False}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


DESC_SCHEMA = _desc_schema(2)

SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "blocks": {"type": "array", "items": {"type": "string"}},
        "block_relations": {"type": "array", "items": {
            "type": "object", "properties": {"a": {"type": "string"}, "relation": {"type": "string", "enum": REL_ENUM},
                                             "b": {"type": "string"}},
            "required": ["a", "relation", "b"], "additionalProperties": False}},
        "objects": {"type": "array", "items": {
            "type": "object", "properties": {
                "id": {"type": "integer"}, "block": {"type": "string"}, "shape": {"type": "string"},
                "size": _nullable({"type": "string", "enum": ["small", "medium", "large"]}),
                "color": _nullable({"type": "string"}),
                "edges": {"type": "array", "items": {"type": "string", "enum": EDGE_ENUM}}},
            "required": ["id", "block", "shape", "size", "color", "edges"], "additionalProperties": False}},
        "object_relations": {"type": "array", "items": {
            "type": "object", "properties": {"a": {"type": "integer"}, "relation": {"type": "string", "enum": REL_ENUM},
                                             "b": {"type": "integer"}},
            "required": ["a", "relation", "b"], "additionalProperties": False}},
    },
    "required": ["blocks", "block_relations", "objects", "object_relations"],
    "additionalProperties": False,
}

FRAMES = {"YN": ["relation", "in_block", "unsupported"], "FR": ["relation", "unsupported"],
          "FB": ["contains", "contains_all", "unsupported"], "CO": ["relation", "unsupported"]}


def query_schema(q_type: str) -> dict:
    d = _nullable(DESC_SCHEMA)
    rels = {"type": "array", "items": {"type": "string", "enum": REL_ENUM}}
    props: dict[str, Any] = {"frame": {"type": "string", "enum": FRAMES[q_type]}}
    if q_type == "YN":
        props.update({"x": d, "relations": rels, "y": d, "block": _nullable({"type": "string"})})
    elif q_type == "FR":
        props.update({"x": d, "y": d})
    elif q_type == "FB":
        props.update({"negated": {"type": "boolean"}, "x": d})
    elif q_type == "CO":
        props.update({"relations": rels, "landmark": d, "c0": d, "c1": d})
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _canon(s: Any) -> str | None:
    if s is None:
        return None
    s = str(s).strip().lower()
    return s or None


def scene_from_json(obj: dict[str, Any], cross_block_far: bool = False) -> Scene:
    sc = Scene(cross_block_far=cross_block_far)
    for b in obj["blocks"]:
        sc.block_index(str(b))
    ids: dict[int, int] = {}
    for o in obj["objects"]:
        shape = _canon(o["shape"]) or "object"
        ob = sc.add_object(sc.block_index(str(o["block"])), shape, _canon(o.get("size")), _canon(o.get("color")))
        ob.edges = {e for e in (o.get("edges") or []) if e in EDGE_ENUM}
        if int(o["id"]) in ids:
            raise ParseError(f"duplicate object id {o['id']}")
        ids[int(o["id"])] = ob.oid
    for r in obj["block_relations"]:
        sc.add_block_rel(sc.block_index(str(r["a"])), sc.block_index(str(r["b"])), r["relation"])
    for r in obj["object_relations"]:
        if int(r["a"]) not in ids or int(r["b"]) not in ids:
            raise ParseError(f"relation on unknown object {r}")
        sc.add_obj_rel(ids[int(r["a"])], ids[int(r["b"])], r["relation"])
    return sc


def scene_to_json(sc: Scene) -> dict[str, Any]:
    return {
        "blocks": list(sc.blocks),
        "block_relations": [{"a": sc.blocks[a], "relation": r, "b": sc.blocks[b]} for a, b, r in sc.block_rels],
        "objects": [{"id": o.oid + 1, "block": sc.blocks[o.block] if o.block < len(sc.blocks) else "A",
                     "shape": o.head or "object", "size": o.size, "color": o.color, "edges": sorted(o.edges)}
                    for o in sc.objects],
        "object_relations": [{"a": a + 1, "relation": r, "b": b + 1} for a, b, r in sc.obj_rels],
    }


def desc_from_json(obj: dict[str, Any] | None) -> Desc:
    if obj is None:
        raise ParseError("missing description")
    shape = _canon(obj.get("shape"))
    d = Desc(quant=QUANT.get(obj.get("quantifier") or "the", "def"),
             head=None if shape in (None, "object", "objects", "thing") else shape,
             size=_canon(obj.get("size")), color=_canon(obj.get("color")),
             block=(_canon(obj.get("block")) or "").upper() or None, edge=obj.get("edge"),
             ordinal=int(obj["ordinal"]) if obj.get("ordinal") else None)
    for r in obj.get("relations") or []:
        d.nested.append((r["relation"], desc_from_json(r["of"])))
    return d


def desc_to_json(d: Desc, depth: int = 2) -> dict[str, Any]:
    if d.num is not None:
        raise ParseError("numbered description")
    out: dict[str, Any] = {"quantifier": QUANT_BACK.get(d.quant, "the"), "shape": d.head or "object", "size": d.size,
                           "color": d.color, "ordinal": d.ordinal, "block": d.block, "edge": d.edge}
    if depth > 0:
        out["relations"] = [{"relation": r, "of": desc_to_json(inner, depth - 1)} for r, inner in d.nested]
    elif d.nested:
        raise ParseError("nesting deeper than the schema")
    return out


def query_from_json(q_type: str, obj: dict[str, Any]) -> Query:
    frame = obj.get("frame")
    if frame == "unsupported" or frame not in FRAMES[q_type]:
        raise ParseError("unsupported question frame")
    if q_type == "YN":
        if frame == "in_block":
            return Query("yn_in_block", x=desc_from_json(obj.get("x")), block=obj.get("block"))
        if not obj.get("relations"):
            raise ParseError("YN without relation")
        return Query("yn", x=desc_from_json(obj.get("x")), rels=list(obj["relations"]), y=desc_from_json(obj.get("y")))
    if q_type == "FR":
        return Query("fr", x=desc_from_json(obj.get("x")), y=desc_from_json(obj.get("y")))
    if q_type == "FB":
        return Query("fb_all" if frame == "contains_all" else "fb", x=desc_from_json(obj.get("x")), negated=bool(obj.get("negated")))
    if not obj.get("relations"):
        raise ParseError("CO without relation")
    return Query("co", rels=list(obj["relations"]), y=desc_from_json(obj.get("landmark")),
                 c0=desc_from_json(obj.get("c0")), c1=desc_from_json(obj.get("c1")))


def ordinals_as_numbers(qy: Query) -> Query:
    def fix(d: Desc | None) -> None:
        if d is None:
            return
        if d.ordinal is not None:
            d.num, d.ordinal = d.ordinal, None
        for _, inner in d.nested:
            fix(inner)
    for d in (qy.x, qy.y, qy.c0, qy.c1):
        fix(d)
    return qy


def query_to_json(q_type: str, qy: Query) -> dict[str, Any]:
    none = None
    if q_type == "YN":
        if qy.kind == "yn_in_block":
            return {"frame": "in_block", "x": desc_to_json(qy.x), "relations": [], "y": none, "block": qy.block}
        return {"frame": "relation", "x": desc_to_json(qy.x), "relations": list(qy.rels), "y": desc_to_json(qy.y), "block": none}
    if q_type == "FR":
        return {"frame": "relation", "x": desc_to_json(qy.x), "y": desc_to_json(qy.y)}
    if q_type == "FB":
        return {"frame": "contains_all" if qy.kind == "fb_all" else "contains", "negated": qy.negated, "x": desc_to_json(qy.x)}
    return {"frame": "relation", "relations": list(qy.rels), "landmark": desc_to_json(qy.y),
            "c0": desc_to_json(qy.c0), "c1": desc_to_json(qy.c1)}


SCENE_RULES = """You convert a Vietnamese spatial story (ViSPARTQA, adapted from SpartQA) into a scene graph in JSON. Do not answer questions and do not infer anything: record only what the story states.

- blocks: the block names as written (A, B, C); a story with one unnamed block has one block "A".
- objects: every distinct object, in order of first mention, with an integer id (1, 2, ...), its block, and its attributes in English: shape (circle, square, triangle, rectangle, or object when the story names no shape), size (small, medium, large, or null), color (an English colour word such as yellow, black, blue, red, green, white, or null), and edges: the edges of its block that it touches (top, bottom, left, right).
- A new object is introduced by a quantity ("một", "hai", "có ... ", "thêm"); definite mentions, "nó", "cái này" and repeated descriptions refer to objects already introduced: never duplicate an object. "hai hình tròn" introduces two objects.
- block_relations: stated relations between blocks, "a is RELATION b".
- object_relations: stated relations between objects, "a is RELATION b" (a and b are object ids). A phrase with several relations ("gần và ở phía trên", near and above) gives one entry per relation. "X ở bên trái Y" is {a: X, relation: left, b: Y}; an inverted sentence ("Ở bên dưới Y có X") still states X below Y.
- Relations: left, right, above, below, near, far, touching (two objects touching each other). Touching an edge of the block goes in edges, not in relations."""

QUERY_RULES = """You convert a Vietnamese spatial question (ViSPARTQA, adapted from SpartQA) into a formal query in JSON. Do not answer it: only translate its meaning.

A description denotes objects: quantifier ("the" for a definite description, "a" for an indefinite one such as "một", "bất kỳ", "nào", "all" for "tất cả", "mọi", "các", "những"), shape (circle, square, triangle, rectangle, or object when no shape is named), size (small, medium, large), color (an English colour word), ordinal ("thứ hai" = 2: the rank among the objects with those attributes), block (the block it is in), edge (the block edge it touches), and relations: nested descriptions it stands in a relation to ("the circle above a triangle": relations [{relation: above, of: a triangle}]). Use null for what the question does not say.

Frames:
- YN "relation": is x RELATION y (several relations when joined, "gần và phía trên" = [near, above]); YN "in_block": is x in block B.
- FR "relation": the relations of x with respect to y.
- FB "contains": which blocks contain an object of x (negated: which blocks contain none; "không có ... nào"); FB "contains_all": which block contains all objects of x.
- CO "relation": which of the two candidate objects c0, c1 is RELATION the landmark.
- "unsupported": the question fits none of these."""


def scene_prompt(demos: Sequence[tuple[str, dict]]) -> str:
    parts = [SCENE_RULES]
    for i, (story, js) in enumerate(demos, 1):
        parts.append(f"<example {i}>\n<story>\n{story}\n</story>\nScene: {json.dumps(js, ensure_ascii=False)}\n</example {i}>")
    return "\n\n".join(parts)


def query_text(q: dict[str, Any]) -> str:
    s = f"[{q['q_type']}] {q['question']}"
    cands = q.get("candidate_answers") or []
    if q["q_type"] == "CO":
        s += "\nCandidates: c0 = " + str(cands[0]) + "; c1 = " + str(cands[1])
    elif q["q_type"] == "FB":
        s += "\nCandidate blocks: " + ", ".join(str(c) for c in cands)
    return s


def query_prompt(demos: Sequence[tuple[dict, dict]]) -> str:
    parts = [QUERY_RULES]
    for i, (q, js) in enumerate(demos, 1):
        parts.append(f"<example {i}>\n{query_text(q)}\nQuery: {json.dumps(js, ensure_ascii=False)}\n</example {i}>")
    return "\n\n".join(parts)


def story_verified(sc: Scene, queries: Sequence[Query | None], questions: Sequence[dict]) -> bool:
    from .metrics import _norm

    for qy, q in zip(queries, questions):
        if qy is None:
            return False
        try:
            got = evaluate(sc, qy, q.get("candidate_answers"))
        except (ParseError, KeyError, IndexError, TypeError, ValueError):
            return False
        if _norm(q["q_type"], got) != _norm(q["q_type"], q["answer"]):
            return False
    return True


def regex_demos(train: dict[str, Any], n_stories: int, n_queries_per_type: int, parser: str = "v1") -> tuple[list, list]:
    from .symbolic import question as Q
    from .symbolic.question import parse_question
    from .symbolic.story import PARSER_V1, parse_story

    opts = PARSER_V1 if parser == "v1" else {}
    twin = Q.NUM_NEEDS_TWIN
    scene_demos: list[tuple[str, dict]] = []
    query_demos: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for s in train["data"]:
        text = " ".join(s["story"])
        try:
            sc = parse_story(text, **opts)[0]
            qs = [parse_question(q) for q in s["questions"]]
        except Exception:
            continue
        Q.NUM_NEEDS_TWIN = twin if parser != "v1" else False
        try:
            ok = story_verified(sc, qs, s["questions"])
        finally:
            Q.NUM_NEEDS_TWIN = twin
        if not ok:
            continue
        try:
            sj = scene_to_json(sc)
            qjs = [(q, query_to_json(q["q_type"], qy)) for q, qy in zip(s["questions"], qs)]
        except ParseError:
            continue
        if len(scene_demos) < n_stories:
            scene_demos.append((text, sj))
        for q, qj in qjs:
            if len(query_demos[q["q_type"]]) < n_queries_per_type:
                query_demos[q["q_type"]].append((q, qj))
        if len(scene_demos) >= n_stories and all(len(query_demos[t]) >= n_queries_per_type for t in FRAMES):
            break
    return scene_demos, [d for t in FRAMES for d in query_demos[t]]


class Caller:

    def __init__(self, *, client: Any = None, backend: str = "cli", model: str = "claude-opus-5-5", effort: str = "high",
                 cache_dir: Path | None = None, workers: int = 8, cli_workdir: Path | None = None,
                 env_file: Path | None = None, timeout: float = 900.0) -> None:
        from .llm import ClaudeCLIClient, make_client

        if client is None:
            client = ClaudeCLIClient(cli_workdir or Path("/tmp/spatialqa_coldcall"), timeout=timeout) if backend == "cli" \
                else make_client(env_file or Path(".env"))
        self.client, self.backend, self.model, self.effort = client, backend, model, effort
        self.cache_dir, self.workers = cache_dir, workers
        self.kind = "structured"
        self.salt: str | None = None
        self.stats: Counter = Counter()
        self.usage: Counter = Counter()
        self._lock = threading.Lock()

    def key(self, system: str, user: str, schema: dict) -> str:
        body = {"backend": self.backend, "model": self.model, "effort": self.effort, "system": hashlib.sha256(system.encode()).hexdigest(),
                "user": user, "schema": schema, **({"salt": self.salt} if self.salt else {})}
        return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def _path(self, key: str) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / key[:2] / f"{key}.json"

    def _one(self, system: str, user: str, schema: dict) -> dict[str, Any]:
        kw = {"model": self.model, "max_tokens": 32000,
              "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
              "messages": [{"role": "user", "content": [{"type": "text", "text": user}]}],
              "thinking": {"type": "adaptive"},
              "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
              "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        t0 = time.monotonic()
        resp = self.client.beta.messages.create(**kw)
        wall = time.monotonic() - t0
        u = getattr(resp, "usage", None)
        usage = {k: int(getattr(u, k, 0) or 0) for k in
                 ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        if getattr(resp, "cost_usd", None) is not None:
            usage["cli_cost_micro_usd"] = int(round(float(resp.cost_usd) * 1e6))
        tele = telemetry.record(resp, usage, wall_s=wall, backend=self.backend, model=self.model, effort=self.effort,
                                kind=self.kind, system_sha=hashlib.sha256(system.encode()).hexdigest(),
                                key=self.key(system, user, schema))
        reply = None
        if resp.stop_reason == "end_turn":
            text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
            try:
                reply = json.loads(text) if text else None
            except json.JSONDecodeError:
                reply = None
        return {"stop_reason": resp.stop_reason, "model": getattr(resp, "model", None), "usage": usage, "reply": reply,
                "telemetry": tele,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}

    def run(self, jobs: Sequence[tuple[str, str, str, dict]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        todo = []
        for jid, system, user, schema in jobs:
            k = self.key(system, user, schema)
            p = self._path(k)
            if p is not None and p.is_file():
                out[jid] = json.loads(p.read_text(encoding="utf-8"))["reply"]
                self.stats["cache_hits"] += 1
            else:
                todo.append((jid, system, user, schema, k))

        def finish(item, getter: Callable[[], dict]) -> None:
            jid, *_, k = item
            try:
                rec = getter()
            except Exception as exc:
                log.warning("job %s failed: %s", jid, type(exc).__name__)
                with self._lock:
                    self.stats[f"error_{type(exc).__name__}"] += 1
                out[jid] = None
                return
            with self._lock:
                self.stats["calls"] += 1
                self.stats[f"stop_{rec['stop_reason']}"] += 1
                self.usage.update(rec["usage"])
            p = self._path(k)
            if p is not None and rec["stop_reason"] in ("end_turn", "refusal"):
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                tmp.replace(p)
            out[jid] = rec["reply"]

        if todo:
            first = todo[0]
            finish(first, lambda: self._one(first[1], first[2], first[3]))
            with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
                futs = {pool.submit(self._one, it[1], it[2], it[3]): it for it in todo[1:]}
                for n, fut in enumerate(as_completed(futs), 2):
                    finish(futs[fut], fut.result)
                    if n % 50 == 0:
                        log.info("%d/%d calls done", n, len(todo))
        return out

    def report(self) -> dict[str, Any]:
        cost = self.usage["cli_cost_micro_usd"] / 1e6 if self.backend == "cli" else None
        return {"backend": self.backend, "model": self.model, "effort": self.effort, "stats": dict(self.stats),
                "usage": dict(self.usage), "cost_usd": cost}


class NeuroSymbolicPredictor:

    def __init__(self, dataset: str, caller: Caller, scene_demos: Sequence[tuple[str, dict]],
                 query_demos: Sequence[tuple[dict, dict]], fallback: Any, *, cross_block_far: bool = False) -> None:
        self.dataset, self.caller, self.fallback = dataset, caller, fallback
        self.cross_block_far = cross_block_far
        self.ordinal_as_number = dataset == "auto"
        self._seed_scene_demos, self._seed_query_demos = list(scene_demos), list(query_demos)
        self.scene_system = scene_prompt(scene_demos)
        self.query_system = query_prompt(query_demos)
        self.n_scene_demos, self.n_query_demos = len(scene_demos), len(query_demos)
        self.fit_report: dict[str, Any] | None = None
        self.stats: Counter = Counter()
        self.scenes: dict[str, Any] = {}
        self.queries: dict[tuple[int, int], Any] = {}

    def parse(self, refs: Sequence[QRef]) -> None:
        stories = sorted({r.story for r in refs})
        jobs = [(f"s{i}", self.scene_system, f"<story>\n{s}\n</story>", SCENE_SCHEMA) for i, s in enumerate(stories)]
        jobs += [(f"q{r.story_index}_{r.question_index}", self.query_system, query_text(r.q), query_schema(r.q_type)) for r in refs]
        replies = self.caller.run(jobs)
        self.scenes = {s: replies.get(f"s{i}") for i, s in enumerate(stories)}
        self.queries = {(r.story_index, r.question_index): replies.get(f"q{r.story_index}_{r.question_index}") for r in refs}

    def fit(self, train: dict[str, Any], *, calibrate: bool = True, verified_demos: bool = True,
            max_demo_stories: int = 8, max_query_demos_per_type: int = 8, keep_seed_demos: int = 2) -> dict[str, Any]:
        from .dataio import iter_questions
        from .metrics import _norm

        refs = list(iter_questions(train))
        self.parse(refs)
        scenes, queries = dict(self.scenes), dict(self.queries)

        def right(r: QRef, far: bool) -> bool:
            self.cross_block_far = far
            ans, _ = self.engine_answer(r)
            return ans is not None and _norm(r.q_type, ans) == _norm(r.q_type, r.q["answer"])

        tried = {}
        for far in ([False, True] if calibrate else [self.cross_block_far]):
            tried[str(far)] = sum(right(r, far) for r in refs)
        best = max(tried, key=lambda k: (tried[k], k == str(self.cross_block_far)))
        self.cross_block_far = best == "True"
        by_story: dict[int, list[QRef]] = defaultdict(list)
        for r in refs:
            by_story[r.story_index].append(r)
        verified = [si for si, rs in sorted(by_story.items()) if all(right(r, self.cross_block_far) for r in rs)]
        rep = {"train_stories": len(by_story), "train_questions": len(refs), "engine_right": tried,
               "cross_block_far": self.cross_block_far, "verified_stories": len(verified)}
        if verified_demos and verified:
            seed_s = self._seed_scene_demos[:keep_seed_demos]
            seed_q = [d for t_ in FRAMES for d in [x for x in self._seed_query_demos if x[0]["q_type"] == t_][:keep_seed_demos]]
            sdemos = [(by_story[si][0].story, scenes[by_story[si][0].story]) for si in verified[:max_demo_stories]]
            qdemos: dict[str, list] = defaultdict(list)
            for si in verified:
                for r in by_story[si]:
                    if len(qdemos[r.q_type]) < max_query_demos_per_type:
                        qdemos[r.q_type].append((r.q, queries[(r.story_index, r.question_index)]))
            self.scene_system = scene_prompt(seed_s + sdemos)
            self.query_system = query_prompt(seed_q + [d for t_ in FRAMES for d in qdemos[t_]])
            self.n_scene_demos, self.n_query_demos = len(seed_s) + len(sdemos), len(seed_q) + sum(map(len, qdemos.values()))
            rep["demos"] = {"scene": self.n_scene_demos, "query": self.n_query_demos}
        self.fit_report = rep
        self.scenes, self.queries = {}, {}
        return rep

    def engine_answer(self, r: QRef) -> tuple[list | None, str]:
        sj, qj = self.scenes.get(r.story), self.queries.get((r.story_index, r.question_index))
        if sj is None:
            return None, "no_scene"
        if qj is None:
            return None, "no_query"
        try:
            sc = scene_from_json(sj, self.cross_block_far)
            qy = query_from_json(r.q_type, qj)
            if self.ordinal_as_number:
                qy = ordinals_as_numbers(qy)
            ans = evaluate(sc, qy, r.q.get("candidate_answers"))
        except ParseError as exc:
            return None, "unsupported" if "unsupported" in str(exc) else "engine_parse_error"
        except (KeyError, IndexError, TypeError, ValueError):
            return None, "bad_json"
        if answer_problems(r.q, ans, self.dataset):
            return None, "invalid_answer"
        return ans, "engine"

    def predict_many(self, refs: Sequence[QRef]) -> dict[tuple[int, int], list]:
        self.parse(refs)
        out: dict[tuple[int, int], list] = {}
        rest: list[QRef] = []
        for r in refs:
            ans, why = self.engine_answer(r)
            self.stats[f"{why}_{r.q_type}"] += 1
            if ans is None:
                rest.append(r)
            else:
                out[(r.story_index, r.question_index)] = ans
        if rest:
            if hasattr(self.fallback, "predict_many"):
                out.update(self.fallback.predict_many(rest))
            else:
                out.update({(r.story_index, r.question_index): self.fallback.predict(r.q) for r in rest})
        return out

    def report(self) -> dict[str, Any]:
        rep = {"route": dict(sorted(self.stats.items())), "fit": self.fit_report, "scene_demos": self.n_scene_demos,
               "query_demos": self.n_query_demos, "cross_block_far": self.cross_block_far, "caller": self.caller.report()}
        fb = getattr(self.fallback, "report", None)
        if callable(fb):
            rep["fallback"] = fb()
        return rep
