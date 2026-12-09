from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from . import telemetry
from .dataio import FR_LABELS, QRef, answer_problems

log = logging.getLogger("SpatialQA.llm")

MODEL_DEFAULT = "claude-opus-5"
EFFORT_DEFAULT = "high"
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
from .telemetry import PRICES
FR_GLOSS = ("left of", "right of", "above", "below", "near to", "far from", "touching", "DK")

RULES = """You answer questions about short Vietnamese stories from ViSPARTQA-{dataset}, a Vietnamese spatial reasoning benchmark adapted from SpartQA. A story describes up to three blocks (khối A, B, C), the objects inside them (shapes with a size and a colour) and spatial relations between blocks and between objects. Answer from the story alone, reasoning about the scene it describes: relations have inverses (left and right, above and below), directional relations chain transitively, and a relation between two blocks holds between any object of one and any object of the other.

Question types and answer formats:
- YN: "Yes", "No", or "DK" when the story does not determine the answer.
- FR: every relation that holds from the first entity to the second, as indices: {fr}.
- FB: the blocks, among the question's candidates, that the question asks for; an empty list if none.
- CO: 0 the first candidate, 1 the second, 2 both, 3 neither.

The annotated stories below come from the training data. Follow their conventions exactly, in particular when an answer is DK, which relations an FR answer lists, and how FB and CO questions are read."""


PROMPT_VERSIONS = ("v1", "v2", "v3")
FLAGS_RULE = """

Each question also shows two annotations that come with the dataset (test files included): "indefinite" marks a question the dataset flags as using an indefinite description (a, any), and "reasoning" lists the dataset's labels for the reasoning it needs."""
FR_CONVENTION_RULE = """

FR convention of this dataset's annotators: when the relation between the two entities follows only through a chain of stated relations (one entity is related to a third, and the third to the other), the answer also lists far from (5), unless the story places the two entities near each other or touching."""


def format_question(q: dict[str, Any], version: str = "v1") -> str:
    t = q["q_type"]
    s = f"[{t}] {q['question']}"
    if version in ("v2", "v3"):
        rt = ", ".join(q.get("reasoning_type") or []) or "none"
        s += f"\n(indefinite: {'yes' if q.get('indifinite') else 'no'}; reasoning: {rt})"
    cands = q.get("candidate_answers") or []
    if t == "FB":
        s += "\nCandidate blocks: " + ", ".join(str(c) for c in cands)
    elif t == "CO":
        s += "\nCandidates: " + "; ".join(f"{i} = {c}" for i, c in enumerate(cands))
    return s


def answer_json(q: dict[str, Any], answer: list) -> dict[str, Any]:
    t = q["q_type"]
    if t == "YN":
        return {"answer": answer[0]}
    if t == "FR":
        return {"relations": list(answer)}
    if t == "FB":
        return {"blocks": list(answer)}
    return {"choice": answer[0]}


def schema_for(q: dict[str, Any]) -> dict[str, Any]:
    t = q["q_type"]
    if t == "YN":
        prop = {"answer": {"type": "string", "enum": ["Yes", "No", "DK"]}}
    elif t == "FR":
        prop = {"relations": {"type": "array", "items": {"type": "integer", "enum": list(range(len(FR_LABELS)))}}}
    elif t == "FB":
        prop = {"blocks": {"type": "array", "items": {"type": "string",
                                                        "enum": [str(c) for c in q.get("candidate_answers") or []]}}}
    elif t == "CO":
        prop = {"choice": {"type": "integer", "enum": [0, 1, 2, 3]}}
    else:
        raise ValueError(f"unknown q_type {t!r}")
    return {"type": "object", "properties": prop, "required": list(prop), "additionalProperties": False}


def to_answer(q: dict[str, Any], obj: dict[str, Any]) -> list:
    t = q["q_type"]
    if t == "YN":
        return [obj["answer"]]
    if t == "FR":
        rel = sorted({int(x) for x in obj["relations"]})
        return rel or [FR_LABELS.index("DK")]
    if t == "FB":
        cands = [str(c) for c in q.get("candidate_answers") or []]
        got = {str(x) for x in obj["blocks"]}
        return [c for c in cands if c in got]
    return [int(obj["choice"])]


CONVENTIONS_HEAD = """

Conventions of this dataset's annotators, induced from the training data (they override your default reading when they apply):
"""


def system_prompt(dataset: str, fewshot: dict[str, Any], max_stories: int | None = None, version: str = "v1",
                  conventions: str | None = None) -> str:
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"prompt version {version!r} not in {PROMPT_VERSIONS}")
    fr = ", ".join(f"{i} {lab} ({gl})" for i, (lab, gl) in enumerate(zip(FR_LABELS, FR_GLOSS)))
    parts = [RULES.format(dataset=dataset.capitalize(), fr=fr) + (FLAGS_RULE if version in ("v2", "v3") else "")
             + (FR_CONVENTION_RULE if version == "v3" else "")
             + (CONVENTIONS_HEAD + conventions.strip() if conventions else "")]
    stories = fewshot["data"] if max_stories is None else fewshot["data"][:max_stories]
    for n, s in enumerate(stories, 1):
        lines = [f"<example {n}>", "<story>", " ".join(s["story"]), "</story>"]
        for q in s["questions"]:
            lines.append(format_question(q, version))
            lines.append("Answer: " + json.dumps(answer_json(q, q["answer"]), ensure_ascii=False))
        lines.append(f"</example {n}>")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def request_kwargs(system: str, story: str, q: dict[str, Any], model: str, effort: str, version: str = "v1") -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": f"<story>\n{story}\n</story>", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Question:\n" + format_question(q, version) + "\n\nReply with the JSON answer."},
        ]}],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema_for(q)}},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }


def load_env_file(path: Path) -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY") and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):]
            if line.startswith("ANTHROPIC_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    os.environ["ANTHROPIC_API_KEY"] = val
                break
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def make_client(env_file: Path) -> Any:
    if not load_env_file(env_file):
        raise SystemExit(f"no Anthropic API key: set ANTHROPIC_API_KEY or put ANTHROPIC_API_KEY=... in {env_file}")
    import anthropic

    return anthropic.Anthropic(max_retries=6)


class ClaudeCLIClient:

    LIMIT_MARKERS = ("hit your", "usage limit", "limit reached", "resets", "rate limit", "rate_limit", "overloaded",
                     "api error: 429", "api error: 500", "api error: 502", "api error: 503", "api error: 529")

    def __init__(self, workdir: Path, timeout: float = 900.0, claude_bin: str = "claude",
                 limit_wait: float = 300.0, max_limit_wait: float = 8 * 3600.0, transient_retries: int = 5) -> None:
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.timeout, self.claude_bin = timeout, claude_bin
        self.limit_wait, self.max_limit_wait, self.transient_retries = limit_wait, max_limit_wait, transient_retries
        self.limit_waits = 0
        self._sys_lock = threading.Lock()
        self.beta = type("_Beta", (), {})()
        self.beta.messages = type("_Messages", (), {})()
        self.beta.messages.create = self.create

    def _system_file(self, text: str) -> Path:
        path = self.workdir / f"system_{hashlib.sha256(text.encode()).hexdigest()[:16]}.txt"
        with self._sys_lock:
            if not path.is_file():
                tmp = path.with_suffix(".tmp")
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(path)
        return path

    def command(self, **kw: Any) -> list[str]:
        system = "".join(b["text"] for b in kw["system"])
        schema = kw["output_config"]["format"]["schema"]
        return [self.claude_bin, "-p", "--output-format", "json", "--tools", "",
                "--system-prompt-file", str(self._system_file(system)),
                "--json-schema", json.dumps(schema, ensure_ascii=False),
                "--model", kw["model"], "--effort", kw["output_config"]["effort"],
                "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
                "--disable-slash-commands"]

    @staticmethod
    def prompt(**kw: Any) -> str:
        return "\n\n".join(b["text"] for b in kw["messages"][0]["content"])

    def _limited(self, proc: Any, j: dict[str, Any] | None) -> bool:
        if j is not None and not j.get("is_error"):
            return False
        return any(m in self._error_text(proc, j) for m in self.LIMIT_MARKERS)

    @staticmethod
    def _error_text(proc: Any, j: dict[str, Any] | None) -> str:
        body = str(j.get("result") or "") if j is not None else proc.stdout[-2000:]
        return (body + " " + proc.stderr[-2000:]).lower()

    def _run(self, **kw: Any) -> dict[str, Any]:
        import subprocess

        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
        waited, attempt = 0.0, 0
        while True:
            proc = subprocess.run(self.command(**kw), input=self.prompt(**kw), capture_output=True, text=True,
                                  cwd=self.workdir, env=env, timeout=self.timeout)
            try:
                j = json.loads(proc.stdout)
            except json.JSONDecodeError:
                j = None
            if not self._limited(proc, j):
                if j is None:
                    raise RuntimeError(f"claude -p exit {proc.returncode}: no JSON result")
                j["_waited_s"], j["_limit_waits"] = waited, attempt
                return j
            attempt += 1
            usage_limit = any(m in self._error_text(proc, j) for m in ("hit your", "usage limit", "limit reached", "resets"))
            if usage_limit:
                if waited >= self.max_limit_wait:
                    raise RuntimeError("claude -p: usage limit, gave up waiting")
                pause = self.limit_wait
            else:
                if attempt > self.transient_retries:
                    raise RuntimeError("claude -p: rate limited or overloaded, retries exhausted")
                pause = min(30.0 * attempt, 300.0)
            with self._sys_lock:
                self.limit_waits += 1
            log.warning("claude -p %s (%s); waiting %.0f s (waited %.0f s)", "usage limit" if usage_limit else "transient error",
                        self._error_text(proc, j)[:120].strip(), pause, waited)
            time.sleep(pause)
            waited += pause

    def create(self, **kw: Any) -> Any:
        from types import SimpleNamespace

        j = self._run(**kw)
        u = j.get("usage") or {}
        tools = u.get("server_tool_use") or {}
        used_web = int(tools.get("web_search_requests") or 0) + int(tools.get("web_fetch_requests") or 0)
        ok = (not j.get("is_error") and j.get("subtype") == "success" and j.get("structured_output") is not None
              and not used_web and not j.get("permission_denials"))
        stop = "end_turn" if ok else ("tool_violation" if used_web else ("refusal" if j.get("stop_reason") == "refusal" else "cli_error"))
        usage = SimpleNamespace(input_tokens=u.get("input_tokens", 0), output_tokens=u.get("output_tokens", 0),
                                cache_creation_input_tokens=u.get("cache_creation_input_tokens", 0),
                                cache_read_input_tokens=u.get("cache_read_input_tokens", 0))
        text = json.dumps(j["structured_output"], ensure_ascii=False) if ok else ""
        mu = j.get("modelUsage") or {}
        models = list(mu.keys())
        keep = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens", "thinkingTokens",
                "costUSD", "costBasis", "webSearchRequests")
        thinking = [v.get("thinkingTokens") for v in mu.values() if isinstance(v, dict) and v.get("thinkingTokens") is not None]
        tele = {"duration_ms": j.get("duration_ms"), "duration_api_ms": j.get("duration_api_ms"), "num_turns": j.get("num_turns"),
                "waited_s": j.get("_waited_s", 0.0), "limit_waits": j.get("_limit_waits", 0),
                "thinking_tokens": sum(thinking) if thinking else None,
                "cost_basis": next((v.get("costBasis") for v in mu.values() if isinstance(v, dict) and v.get("costBasis")), None),
                "model_usage": {m: {k: v.get(k) for k in keep if k in v} for m, v in mu.items() if isinstance(v, dict)}}
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)], usage=usage,
                               model=",".join(models) or kw["model"], _request_id=j.get("session_id"),
                               cost_usd=j.get("total_cost_usd"), telemetry=tele)


def answer_key(q_type: str, ans: list) -> tuple:
    return tuple(sorted(ans, key=str)) if q_type in ("FR", "FB") else tuple(ans)


def vote(q_type: str, answers: Sequence[list]) -> tuple[list, int]:
    keys = [answer_key(q_type, a) for a in answers]
    counts = Counter(keys)
    top = max(counts.values())
    first = next(i for i, k in enumerate(keys) if counts[k] == top)
    return answers[first], top


class LLMPredictor:

    def __init__(self, dataset: str, fewshot: dict[str, Any], fallback: Any, *, client: Any = None,
                 env_file: Path | None = None, model: str = MODEL_DEFAULT, effort: str = EFFORT_DEFAULT,
                 cache_dir: Path | None = None, workers: int = 8, max_fewshot_stories: int | None = None,
                 backend: str = "api", cli_workdir: Path | None = None, prompt: str = "v1",
                 samples: int = 1, conventions: str | None = None, cli_timeout: float = 900.0,
                 sample_offset: int = 0) -> None:
        self.dataset, self.fallback = dataset, fallback
        self.model, self.effort, self.workers, self.backend = model, effort, workers, backend
        if client is None and backend == "cli":
            client = ClaudeCLIClient(cli_workdir or Path("/tmp/spatialqa_coldcall"), timeout=cli_timeout)
        self.prompt, self.samples, self.conventions = prompt, max(1, int(samples)), conventions
        self.sample_offset = int(sample_offset)
        self.system = system_prompt(dataset, fewshot, max_fewshot_stories, prompt, conventions)
        self.system_sha = hashlib.sha256(self.system.encode()).hexdigest()
        self.fewshot_stories = len(fewshot["data"]) if max_fewshot_stories is None else min(max_fewshot_stories, len(fewshot["data"]))
        self.cache_dir = cache_dir
        self._client, self._env_file = client, env_file
        self._lock = threading.Lock()
        self.stats: Counter = Counter()
        self.usage: Counter = Counter()
        self.served_by: Counter = Counter()
        self.sample_answers: dict[tuple[int, int], list] = {}
        self.fell_back: set[tuple[int, int]] = set()
        self.agreement: Counter = Counter()


    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = make_client(self._env_file or Path(".env"))
        return self._client

    def cache_key(self, story: str, q: dict[str, Any], sample: int = 0) -> str:
        body = {"backend": self.backend, "model": self.model, "effort": self.effort, "system": self.system_sha,
                **({"prompt": self.prompt} if self.prompt != "v1" else {}), **({"sample": sample} if sample else {}),
                "story": story, "q": {k: v for k, v in q.items() if k != "answer"}}
        return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def _cache_path(self, key: str) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / key[:2] / f"{key}.json"

    def _read_cache(self, key: str) -> dict[str, Any] | None:
        p = self._cache_path(key)
        if p is not None and p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _write_cache(self, key: str, rec: dict[str, Any]) -> None:
        p = self._cache_path(key)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def _call(self, story: str, q: dict[str, Any], sample: int = 0) -> dict[str, Any]:
        t0 = time.monotonic()
        resp = self.client.beta.messages.create(**request_kwargs(self.system, story, q, self.model, self.effort, self.prompt))
        wall = time.monotonic() - t0
        u = getattr(resp, "usage", None)
        usage = {k: int(getattr(u, k, 0) or 0) for k in
                 ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        rec: dict[str, Any] = {"stop_reason": resp.stop_reason, "model": getattr(resp, "model", None),
                               "request_id": getattr(resp, "_request_id", None), "usage": usage,
                               "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "reply": None}
        if getattr(resp, "cost_usd", None) is not None:
            usage["cli_cost_micro_usd"] = int(round(float(resp.cost_usd) * 1e6))
        rec["telemetry"] = telemetry.record(resp, usage, wall_s=wall, backend=self.backend, model=self.model,
                                            effort=self.effort, kind="question", prompt=self.prompt,
                                            system_sha=self.system_sha, sample=sample, key=self.cache_key(story, q, sample))
        if resp.stop_reason == "end_turn":
            text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
            if text is not None:
                try:
                    rec["reply"] = json.loads(text)
                except json.JSONDecodeError:
                    rec["reply"] = None
        return rec

    def _valid(self, q: dict[str, Any], rec: dict[str, Any] | None, why: str | None) -> tuple[list | None, str | None]:
        if rec is not None and rec.get("reply") is not None:
            try:
                ans = to_answer(q, rec["reply"])
                if not answer_problems(q, ans, self.dataset):
                    return ans, None
                return None, "invalid_answer"
            except (KeyError, TypeError, ValueError):
                return None, "bad_reply_shape"
        if rec is not None:
            return None, f"stop_{rec.get('stop_reason')}" if rec.get("stop_reason") != "end_turn" else "unparsable_reply"
        return None, why

    def _resolve(self, r: QRef, results: Sequence[tuple[list | None, str | None]]) -> list:
        q, t = r.q, r.q["q_type"]
        valid = [a for a, _ in results if a is not None]
        with self._lock:
            for a, why in results:
                if a is None and self.samples > 1:
                    self.stats[f"sample_{why}"] += 1
            if not valid:
                self.stats[f"fallback_{results[-1][1]}"] += 1
                self.stats[f"fallback_{t}"] += 1
                self.fell_back.add((r.story_index, r.question_index))
                return self.fallback.predict(q)
            self.stats[f"answered_{t}"] += 1
            ans, top = vote(t, valid)
            if self.samples > 1:
                self.sample_answers[(r.story_index, r.question_index)] = valid
                self.agreement[f"{t}_{'unanimous' if top == len(valid) else 'split'}"] += 1
        return ans


    def predict_many(self, refs: Sequence[QRef]) -> dict[tuple[int, int], list]:
        results: dict[tuple[int, int], list] = {(r.story_index, r.question_index): [None] * self.samples for r in refs}
        todo: list[tuple[QRef, int, str]] = []
        for r in refs:
            for s in range(self.samples):
                key = self.cache_key(r.story, r.q, self.sample_offset + s)
                rec = self._read_cache(key)
                if rec is not None:
                    self.stats["cache_hits"] += 1
                    results[(r.story_index, r.question_index)][s] = self._valid(r.q, rec, None)
                else:
                    todo.append((r, s, key))

        def finish(r: QRef, s: int, key: str, fut_or_rec: Any) -> None:
            try:
                rec = fut_or_rec.result() if hasattr(fut_or_rec, "result") else fut_or_rec()
            except Exception as exc:
                log.warning("question %s/%s failed: %s", r.story_index, r.question_index, type(exc).__name__)
                results[(r.story_index, r.question_index)][s] = (None, f"error_{type(exc).__name__}")
                return
            with self._lock:
                self.stats["api_calls"] += 1
                self.usage.update(rec["usage"])
                self.served_by[rec.get("model") or "?"] += 1
            if rec["stop_reason"] in ("end_turn", "refusal"):
                self._write_cache(key, rec)
            results[(r.story_index, r.question_index)][s] = self._valid(r.q, rec, None)

        if todo:
            r0, s0, k0 = todo[0]
            finish(r0, s0, k0, lambda: self._call(r0.story, r0.q, self.sample_offset + s0))
            done = 1
            with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
                futs = {pool.submit(self._call, r.story, r.q, self.sample_offset + s): (r, s, key) for r, s, key in todo[1:]}
                for fut in as_completed(futs):
                    r, s, key = futs[fut]
                    finish(r, s, key, fut)
                    done += 1
                    if done % 25 == 0 or done == len(todo):
                        log.info("%d/%d calls done (%s)", done, len(todo), self.dataset)
        return {(r.story_index, r.question_index): self._resolve(r, results[(r.story_index, r.question_index)]) for r in refs}

    def predict(self, story: str, q: dict[str, Any]) -> list:
        return self.predict_many([QRef(0, 0, story, q)])[(0, 0)]

    def cost_usd(self) -> float | None:
        if self.backend == "cli":
            return round(self.usage["cli_cost_micro_usd"] / 1e6, 4)
        price = PRICES.get(self.model)
        if price is None:
            return None
        pin, pout = price
        u = self.usage
        return round((u["input_tokens"] * pin + u["cache_creation_input_tokens"] * pin * 1.25
                      + u["cache_read_input_tokens"] * pin * 0.1 + u["output_tokens"] * pout) / 1e6, 4)

    def report(self) -> dict[str, Any]:
        rep = {"backend": self.backend, "model": self.model, "effort": self.effort, "prompt": self.prompt,
               "fewshot_stories": self.fewshot_stories,
               "system_sha256": self.system_sha, "stats": dict(sorted(self.stats.items())),
               "usage": dict(self.usage), "served_by": dict(self.served_by), "cost_usd_estimate": self.cost_usd()}
        if self.samples > 1:
            rep.update({"samples": self.samples, "agreement": dict(sorted(self.agreement.items())),
                        "sample_answers": {f"{si}:{qi}": v for (si, qi), v in sorted(self.sample_answers.items())}})
        if self.conventions:
            rep["conventions"] = self.conventions
        return rep


STORY_RULE = """

You will be given one story and ALL of its questions, numbered. Answer every question; each answer uses only the field of its type (yn for YN, relations for FR, blocks for FB, choice for CO) and null in the others."""


def story_schema(qs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    blocks = sorted({str(c) for q in qs if q["q_type"] == "FB" for c in (q.get("candidate_answers") or [])})
    item = {"type": "object", "properties": {
        "q": {"type": "integer"},
        "yn": {"anyOf": [{"type": "string", "enum": ["Yes", "No", "DK"]}, {"type": "null"}]},
        "relations": {"anyOf": [{"type": "array", "items": {"type": "integer", "enum": list(range(len(FR_LABELS)))}}, {"type": "null"}]},
        "blocks": {"anyOf": [{"type": "array", "items": {"type": "string", "enum": blocks or ["A"]}}, {"type": "null"}]},
        "choice": {"anyOf": [{"type": "integer", "enum": [0, 1, 2, 3]}, {"type": "null"}]}},
        "required": ["q", "yn", "relations", "blocks", "choice"], "additionalProperties": False}
    return {"type": "object", "properties": {"answers": {"type": "array", "items": item}}, "required": ["answers"],
            "additionalProperties": False}


def story_item_reply(q: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    t = q["q_type"]
    key = {"YN": "yn", "FR": "relations", "FB": "blocks", "CO": "choice"}[t]
    if item.get(key) is None:
        raise ValueError("no answer of this type")
    return {"YN": {"answer": item.get("yn")}, "FR": {"relations": item.get("relations")},
            "FB": {"blocks": item.get("blocks")}, "CO": {"choice": item.get("choice")}}[t]


MAX_STORY_QUESTIONS = 30


def story_chunks(rs: Sequence[Any], cap: int = MAX_STORY_QUESTIONS) -> list[list[Any]]:
    rs = list(rs)
    if len(rs) <= cap:
        return [rs]
    k = -(-len(rs) // cap)
    size = -(-len(rs) // k)
    return [rs[i:i + size] for i in range(0, len(rs), size)]


class StoryLLMPredictor(LLMPredictor):

    def __init__(self, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.system = self.system + STORY_RULE
        self.system_sha = hashlib.sha256(self.system.encode()).hexdigest()

    def story_key(self, story: str, qs: Sequence[dict[str, Any]], sample: int = 0) -> str:
        body = {"backend": self.backend, "model": self.model, "effort": self.effort, "system": self.system_sha,
                "mode": "story", "prompt": self.prompt, **({"sample": sample} if sample else {}), "story": story,
                "qs": [{k: v for k, v in q.items() if k != "answer"} for q in qs]}
        return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def _call_story(self, story: str, qs: Sequence[dict[str, Any]], sample: int = 0) -> dict[str, Any]:
        text = "Questions:\n" + "\n\n".join(f"Q{n}. {format_question(q, self.prompt)}" for n, q in enumerate(qs, 1))
        kw = {"model": self.model, "max_tokens": 32000,
              "system": [{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
              "messages": [{"role": "user", "content": [
                  {"type": "text", "text": f"<story>\n{story}\n</story>", "cache_control": {"type": "ephemeral"}},
                  {"type": "text", "text": text + "\n\nReply with the JSON answers, one per question."}]}],
              "thinking": {"type": "adaptive"},
              "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": story_schema(qs)}},
              "betas": [FALLBACK_BETA], "fallbacks": "default"}
        t0 = time.monotonic()
        resp = self.client.beta.messages.create(**kw)
        wall = time.monotonic() - t0
        u = getattr(resp, "usage", None)
        usage = {k: int(getattr(u, k, 0) or 0) for k in
                 ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        rec: dict[str, Any] = {"stop_reason": resp.stop_reason, "model": getattr(resp, "model", None), "usage": usage,
                               "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "reply": None}
        if getattr(resp, "cost_usd", None) is not None:
            usage["cli_cost_micro_usd"] = int(round(float(resp.cost_usd) * 1e6))
        rec["telemetry"] = telemetry.record(resp, usage, wall_s=wall, backend=self.backend, model=self.model,
                                            effort=self.effort, kind="story", prompt=self.prompt, system_sha=self.system_sha,
                                            sample=sample, key=self.story_key(story, qs, sample))
        if resp.stop_reason == "end_turn":
            text_out = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
            try:
                rec["reply"] = json.loads(text_out) if text_out else None
            except json.JSONDecodeError:
                rec["reply"] = None
        return rec

    def predict_many(self, refs: Sequence[QRef]) -> dict[tuple[int, int], list]:
        stories: dict[int, list[QRef]] = {}
        for r in refs:
            stories.setdefault(r.story_index, []).append(r)
        groups = [ch for rs in stories.values() for ch in story_chunks(rs)]
        recs: dict[tuple[int, int], dict | None] = {}
        todo: list[tuple[int, int, str]] = []
        for gi, rs in enumerate(groups):
            for s in range(self.samples):
                key = self.story_key(rs[0].story, [r.q for r in rs], self.sample_offset + s)
                rec = self._read_cache(key)
                if rec is not None:
                    self.stats["cache_hits"] += 1
                    recs[(gi, s)] = rec
                else:
                    todo.append((gi, s, key))

        def run(gi: int, s: int, key: str) -> None:
            rs = groups[gi]
            try:
                rec = self._call_story(rs[0].story, [r.q for r in rs], self.sample_offset + s)
            except Exception as exc:
                log.warning("story %s failed: %s", rs[0].story_index, type(exc).__name__)
                recs[(gi, s)] = None
                with self._lock:
                    self.stats[f"story_error_{type(exc).__name__}"] += 1
                return
            with self._lock:
                self.stats["api_calls"] += 1
                self.usage.update(rec["usage"])
                self.served_by[rec.get("model") or "?"] += 1
            if rec["stop_reason"] in ("end_turn", "refusal"):
                self._write_cache(key, rec)
            recs[(gi, s)] = rec

        if todo:
            run(*todo[0])
            with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
                list(pool.map(lambda job: run(*job), todo[1:]))
        out: dict[tuple[int, int], list] = {}
        for gi, rs in enumerate(groups):
            for n, r in enumerate(rs, 1):
                results = []
                for s in range(self.samples):
                    rec = recs.get((gi, s))
                    items = {int(it.get("q", -1)): it for it in ((rec or {}).get("reply") or {}).get("answers", [])
                             if isinstance(it, dict)}
                    if rec is None:
                        results.append((None, "story_call_failed"))
                    elif rec.get("reply") is None:
                        results.append(self._valid(r.q, rec, None))
                    elif n not in items:
                        results.append((None, "missing_in_story_reply"))
                    else:
                        try:
                            results.append(self._valid(r.q, dict(rec, reply=story_item_reply(r.q, items[n])), None))
                        except ValueError:
                            results.append((None, "wrong_field_in_story_reply"))
                out[(r.story_index, r.question_index)] = self._resolve(r, results)
        return out


def fewshot_subset(obj: dict[str, Any], n: int, seed: str = "fewshot") -> dict[str, Any]:
    order = sorted(range(len(obj["data"])), key=lambda i: hashlib.sha256(f"{seed}|{i}".encode()).digest())
    return {**{k: v for k, v in obj.items() if k != "data"}, "data": [obj["data"][i] for i in sorted(order[:n])]}
