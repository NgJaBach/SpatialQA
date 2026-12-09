from __future__ import annotations

from typing import Any, Callable

from .baseline import Majority

REGISTRY: dict[str, Callable[[str, dict[str, Any]], Any]] = {}


def register(name: str):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


class _MajorityPredictor:
    def __init__(self, train_fit: dict[str, Any]) -> None:
        self.m = Majority().fit(train_fit)

    def predict(self, story: str, q: dict[str, Any]) -> list:
        return self.m.predict(q)


@register("b0")
def _b0(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _MajorityPredictor(train_fit)


def build(name: str, dataset: str, train_fit: dict[str, Any]) -> Any:
    if name not in REGISTRY:
        raise KeyError(f"unknown system {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](dataset, train_fit)


class _SymbolicPredictor:

    def __init__(self, train_fit: dict[str, Any], pronoun: str = "last_subject", relclause: str = "nosep") -> None:
        from collections import Counter

        self.b0 = Majority().fit(train_fit)
        self.pronoun, self.relclause = pronoun, relclause
        self._cache: dict[str, Any] = {}
        self.fallbacks: Counter = Counter()
        self.answered: Counter = Counter()

    def try_answer(self, story: str, q: dict[str, Any]) -> list | None:
        from .dataio import answer_problems
        from .symbolic.question import answer
        from .symbolic.story import parse_story

        if story not in self._cache:
            self._cache = {story: parse_story(story, self.pronoun, self.relclause)[0]}
        try:
            pred = answer(self._cache[story], q)
            if not answer_problems(q, pred, ""):
                return pred
        except Exception:
            pass
        return None

    def predict(self, story: str, q: dict[str, Any]) -> list:
        pred = self.try_answer(story, q)
        if pred is not None:
            self.answered[q["q_type"]] += 1
            return pred
        self.fallbacks[q["q_type"]] += 1
        return self.b0.predict(q)


@register("symbolic")
def _symbolic(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _SymbolicPredictor(train_fit)


LLM_OPTIONS: dict[str, Any] = {}
REPLICATE: dict[str, int] = {"r": 0}


def _offset(default: int = 0) -> int:
    return 100 * REPLICATE["r"] if REPLICATE["r"] else default


def configure_llm(backend: str = "cli", model: str | None = None, effort: str | None = None, workers: int = 8,
                  prompt: str = "v1", samples: int = 1) -> None:
    from . import paths

    LLM_OPTIONS.clear()
    LLM_OPTIONS.update({"cache_dir": paths.artifacts("llm_cache"), "env_file": paths.REPO_ROOT / ".env",
                        "workers": workers, "backend": backend, "cli_workdir": paths.artifacts("coldcall"),
                        "prompt": prompt, "samples": samples})
    if model or backend == "cli":
        LLM_OPTIONS["model"] = model or "claude-opus-5-5"
    if effort:
        LLM_OPTIONS["effort"] = effort
AUTO_FEWSHOT_STORIES = 8


@register("llm")
def _llm(dataset: str, train_fit: dict[str, Any]) -> Any:
    from .llm import LLMPredictor, fewshot_subset

    shots = train_fit if dataset == "human" else fewshot_subset(train_fit, AUTO_FEWSHOT_STORIES)
    return LLMPredictor(dataset, shots, Majority().fit(train_fit), sample_offset=_offset(), **LLM_OPTIONS)


@register("llm_story")
def _llm_story(dataset: str, train_fit: dict[str, Any]) -> Any:
    from .llm import StoryLLMPredictor, fewshot_subset

    shots = train_fit if dataset == "human" else fewshot_subset(train_fit, AUTO_FEWSHOT_STORIES)
    return StoryLLMPredictor(dataset, shots, Majority().fit(train_fit), sample_offset=_offset(), **LLM_OPTIONS)


CONV_OPTIONS: dict[str, Any] = {"k": 2, "max_rules": 10, "induce_effort": "high", "pred_file": None}


class _ConventionPredictor:

    def __init__(self, dataset: str, train_fit: dict[str, Any], story: bool = False) -> None:
        from .conventions import induce
        from .llm import LLMPredictor, StoryLLMPredictor, fewshot_subset
        from .neuro import Caller

        cls = StoryLLMPredictor if story else LLMPredictor

        def shots(view):
            return view if dataset == "human" else fewshot_subset(view, AUTO_FEWSHOT_STORIES)

        inner = {k: v for k, v in LLM_OPTIONS.items() if k != "samples"}
        b0 = Majority().fit(train_fit)
        caller_opts = {k: v for k, v in LLM_OPTIONS.items() if k in ("backend", "model", "cache_dir", "workers", "cli_workdir", "env_file")}
        caller_opts.setdefault("model", "claude-opus-5-5")
        caller_opts["effort"] = CONV_OPTIONS["induce_effort"]
        caller = Caller(timeout=3600.0, **caller_opts)
        caller.kind = "induction"
        from . import dataio

        pf = CONV_OPTIONS["pred_file"]
        self.rules, self.induction = induce(dataset, train_fit, lambda v: cls(dataset, shots(v), b0, **inner), caller,
                                            k=CONV_OPTIONS["k"], max_rules=CONV_OPTIONS["max_rules"],
                                            version=LLM_OPTIONS.get("prompt", "v1"),
                                            pred_file=dataio.load(pf) if pf else None)
        if pf:
            self.induction["pred_file"] = str(pf)
        self.induction["caller"] = caller.report()
        self.llm = cls(dataset, shots(train_fit), b0, conventions=self.rules or None, **LLM_OPTIONS)

    def predict_many(self, refs: list) -> dict[tuple[int, int], list]:
        return self.llm.predict_many(refs)

    def predict(self, story: str, q: dict[str, Any]) -> list:
        return self.llm.predict(story, q)

    def report(self) -> dict[str, Any]:
        return {"induction": self.induction, "llm": self.llm.report()}


@register("llm_conv")
def _llm_conv(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _ConventionPredictor(dataset, train_fit)


@register("llm_story_conv")
def _llm_story_conv(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _ConventionPredictor(dataset, train_fit, story=True)


class _GatedConventionPredictor:

    def __init__(self, dataset: str, train_fit: dict[str, Any], sample_offset: int | None = None) -> None:
        from .conventions import induce_gated
        from .llm import StoryLLMPredictor, fewshot_subset
        from .neuro import Caller

        def shots(view):
            return view if dataset == "human" else fewshot_subset(view, AUTO_FEWSHOT_STORIES)

        b0 = Majority().fit(train_fit)
        inner = {k: v for k, v in LLM_OPTIONS.items() if k != "samples"}
        caller_opts = {k: v for k, v in LLM_OPTIONS.items() if k in ("backend", "model", "cache_dir", "workers", "cli_workdir", "env_file")}
        caller_opts.setdefault("model", "claude-opus-5-5")
        caller_opts["effort"] = CONV_OPTIONS["induce_effort"]
        caller = Caller(timeout=3600.0, **caller_opts)
        caller.kind = "induction"
        if REPLICATE["r"]:
            caller.salt = f"replicate{REPLICATE['r']}"
        if sample_offset is None:
            sample_offset = _offset()
        self.rules, self.gate, self.induction = induce_gated(
            dataset, train_fit, lambda view, conv: StoryLLMPredictor(dataset, shots(view), b0, conventions=conv,
                                                                     sample_offset=_offset(), **inner), caller,
            max_rules=CONV_OPTIONS["max_rules"], version=LLM_OPTIONS.get("prompt", "v1"))
        self.induction["caller"] = caller.report()
        self.plain = StoryLLMPredictor(dataset, shots(train_fit), b0, sample_offset=sample_offset, **LLM_OPTIONS)
        self.ruled = StoryLLMPredictor(dataset, shots(train_fit), b0, conventions=self.rules or None,
                                       sample_offset=sample_offset, **LLM_OPTIONS) \
            if self.rules and any(self.gate.values()) else None

    def predict_many(self, refs: list) -> dict[tuple[int, int], list]:
        out = self.plain.predict_many(refs)
        if self.ruled is not None:
            on = [r for r in refs if self.gate.get(r.q_type)]
            if on:
                ruled = self.ruled.predict_many([r for r in refs if r.story_index in {x.story_index for x in on}])
                out.update({(r.story_index, r.question_index): ruled[(r.story_index, r.question_index)] for r in on})
        return out

    def report(self) -> dict[str, Any]:
        return {"induction": self.induction, "gate": self.gate, "plain": self.plain.report(),
                "ruled": self.ruled.report() if self.ruled is not None else None}


@register("llm_story_gated")
def _llm_story_gated(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _GatedConventionPredictor(dataset, train_fit)


ESCALATE_OPTIONS: dict[str, Any] = {"samples": 5, "effort": "high"}


class _EscalatePredictor:
    def __init__(self, dataset: str, train_fit: dict[str, Any], sample_offset: int | None = None) -> None:
        from .llm import LLMPredictor, StoryLLMPredictor, fewshot_subset

        if sample_offset is None:
            sample_offset = _offset()

        shots = train_fit if dataset == "human" else fewshot_subset(train_fit, AUTO_FEWSHOT_STORIES)
        b0 = Majority().fit(train_fit)
        base = {k: v for k, v in LLM_OPTIONS.items() if k not in ("samples", "effort")}
        self.story = StoryLLMPredictor(dataset, shots, b0, samples=ESCALATE_OPTIONS["samples"], sample_offset=sample_offset,
                                       **({"effort": LLM_OPTIONS["effort"]} if LLM_OPTIONS.get("effort") else {}), **base)
        self.expert = LLMPredictor(dataset, shots, b0, effort=ESCALATE_OPTIONS["effort"], cli_timeout=3600.0,
                                   sample_offset=sample_offset, **base)
        self.escalated: dict[str, int] = {}
        self.expert_failed = 0

    def predict_many(self, refs: list) -> dict[tuple[int, int], list]:
        from .llm import vote

        out = self.story.predict_many(refs)
        split = []
        for r in refs:
            samples = self.story.sample_answers.get((r.story_index, r.question_index))
            if samples and vote(r.q_type, samples)[1] < len(samples):
                split.append(r)
        if split:
            expert = self.expert.predict_many(split)
            out.update({k: v for k, v in expert.items() if k not in self.expert.fell_back})
            self.expert_failed += sum(1 for k in expert if k in self.expert.fell_back)
        for r in split:
            self.escalated[r.q_type] = self.escalated.get(r.q_type, 0) + 1
        return out

    def report(self) -> dict[str, Any]:
        return {"escalated": self.escalated, "expert_failed_kept_vote": self.expert_failed, "story": self.story.report(),
                "expert": self.expert.report()}


class _EscalateGatedPredictor:

    def __init__(self, dataset: str, train_fit: dict[str, Any]) -> None:
        off = _offset(COMBO_OPTIONS["sample_offset"])
        self.gated = _GatedConventionPredictor(dataset, train_fit, sample_offset=off)
        self.escalate = _EscalatePredictor(dataset, train_fit, sample_offset=off)

    def predict_many(self, refs: list) -> dict[tuple[int, int], list]:
        out = self.escalate.predict_many(refs)
        g = self.gated
        if g.ruled is not None:
            on = [r for r in refs if g.gate.get(r.q_type)]
            if on:
                ruled = g.ruled.predict_many([r for r in refs if r.story_index in {x.story_index for x in on}])
                out.update({(r.story_index, r.question_index): ruled[(r.story_index, r.question_index)] for r in on})
        return out

    def report(self) -> dict[str, Any]:
        return {"gate": self.gated.gate, "induction": self.gated.induction, "escalate": self.escalate.report(),
                "ruled": self.gated.ruled.report() if self.gated.ruled is not None else None}


COMBO_OPTIONS: dict[str, Any] = {"sample_offset": 0}


@register("llm_escalate_gated")
def _llm_escalate_gated(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _EscalateGatedPredictor(dataset, train_fit)


@register("llm_escalate")
def _llm_escalate(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _EscalatePredictor(dataset, train_fit)


class _SymbolicLLMPredictor:

    def __init__(self, dataset: str, train_fit: dict[str, Any]) -> None:
        from .llm import LLMPredictor, fewshot_subset

        self.sym = _SymbolicPredictor(train_fit)
        self.llm = LLMPredictor(dataset, fewshot_subset(train_fit, AUTO_FEWSHOT_STORIES), self.sym.b0, **LLM_OPTIONS)

    def predict_many(self, refs: list) -> dict[tuple[int, int], list]:
        out, rest = {}, []
        for r in refs:
            pred = self.sym.try_answer(r.story, r.q)
            if pred is None:
                rest.append(r)
            else:
                self.sym.answered[r.q_type] += 1
                out[(r.story_index, r.question_index)] = pred
        out.update(self.llm.predict_many(rest))
        return out

    def predict(self, story: str, q: dict[str, Any]) -> list:
        from .dataio import QRef

        return self.predict_many([QRef(0, 0, story, q)])[(0, 0)]

    def report(self) -> dict[str, Any]:
        return {"symbolic_answered": dict(self.sym.answered), "llm": self.llm.report()}


@register("symbolic_llm")
def _symbolic_llm(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _SymbolicLLMPredictor(dataset, train_fit)


ROUTE_ANSWERS: dict[str, list] = {"FB": [], "CO": [3], "FR": [7]}


class _SymbolicLLMRoutePredictor(_SymbolicLLMPredictor):

    def predict_many(self, refs: list) -> dict[tuple[int, int], list]:
        out, rest = {}, []
        for r in refs:
            pred = self.sym.try_answer(r.story, r.q)
            if pred is None or (r.q_type in ROUTE_ANSWERS and pred == ROUTE_ANSWERS[r.q_type]):
                rest.append(r)
                if pred is not None:
                    self.sym.answered[f"{r.q_type}_routed"] += 1
            else:
                self.sym.answered[r.q_type] += 1
                out[(r.story_index, r.question_index)] = pred
        out.update(self.llm.predict_many(rest))
        return out


@register("symbolic_llm_route")
def _symbolic_llm_route(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _SymbolicLLMRoutePredictor(dataset, train_fit)


ARBITRATE_TYPES: tuple[str, ...] = ("FB", "CO")


class _SymbolicLLMArbitratePredictor(_SymbolicLLMRoutePredictor):

    def predict_many(self, refs: list) -> dict[tuple[int, int], list]:
        llm_refs = [r for r in refs if r.q_type in ARBITRATE_TYPES]
        out = super().predict_many([r for r in refs if r.q_type not in ARBITRATE_TYPES])
        out.update(self.llm.predict_many(llm_refs))
        self.sym.answered["llm_arbitrated"] += len(llm_refs)
        return out


@register("symbolic_llm_arbitrate")
def _symbolic_llm_arbitrate(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _SymbolicLLMArbitratePredictor(dataset, train_fit)


NS_OPTIONS: dict[str, Any] = {"scene_demos": 6, "query_demos_per_type": 6, "cross_block_far": None,
                              "fit": None, "calibrate": True, "verified_demos": True}


def _ns(dataset: str, train_fit: dict[str, Any], hybrid: bool) -> Any:
    from . import dataio, paths, splits
    from .neuro import Caller, NeuroSymbolicPredictor, regex_demos

    opts = {k: v for k, v in LLM_OPTIONS.items() if k in ("backend", "model", "effort", "cache_dir", "workers", "cli_workdir", "env_file")}
    opts.setdefault("model", "claude-opus-5-5")
    if opts.get("cache_dir") is not None:
        opts["cache_dir"] = opts["cache_dir"].parent / "ns_cache"
    caller = Caller(**opts)
    auto_fit = train_fit if dataset == "auto" else splits.split_train(dataio.load(paths.data_file("auto", "train")), "auto")[0]
    sdemos, qdemos = regex_demos(auto_fit, NS_OPTIONS["scene_demos"], NS_OPTIONS["query_demos_per_type"])
    far = NS_OPTIONS["cross_block_far"]
    far = (dataset == "human") if far is None else bool(far)
    fallback = _llm(dataset, train_fit) if hybrid else Majority().fit(train_fit)
    pred = NeuroSymbolicPredictor(dataset, caller, sdemos, qdemos, fallback, cross_block_far=far)
    fit = NS_OPTIONS["fit"]
    if fit if fit is not None else dataset == "human":
        pred.fit(train_fit, calibrate=NS_OPTIONS["calibrate"], verified_demos=NS_OPTIONS["verified_demos"])
    return pred


@register("ns")
def _ns_b0(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _ns(dataset, train_fit, hybrid=False)


@register("ns_hybrid")
def _ns_hybrid(dataset: str, train_fit: dict[str, Any]) -> Any:
    return _ns(dataset, train_fit, hybrid=True)
