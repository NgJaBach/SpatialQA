from __future__ import annotations

import json
import statistics
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

PRICES: dict[str, tuple[float, float]] = {"claude-opus-5": (5.0, 25.0), "claude-opus-5-5": (4.0, 20.0),
                                          "claude-fable-5-1": (10.0, 50.0), "claude-sonnet-5": (2.0, 10.0),
                                          "claude-sonnet-5-5": (2.0, 10.0)}
PRICE_SOURCE = {"claude-sonnet-5-5": "cli_list_cost"}
CACHE_WRITE_X = {"cli": 2.0, "api": 1.25}
CACHE_READ_X = 0.1

_LOCK = threading.Lock()
CALLS: list[dict[str, Any]] = []


def table_cost(model: str | None, usage: dict[str, int], backend: str) -> float | None:
    price = PRICES.get((model or "").split(",")[0])
    if price is None:
        return None
    pin, pout = price
    return round((usage.get("input_tokens", 0) * pin
                  + usage.get("cache_creation_input_tokens", 0) * pin * CACHE_WRITE_X.get(backend, 1.25)
                  + usage.get("cache_read_input_tokens", 0) * pin * CACHE_READ_X
                  + usage.get("output_tokens", 0) * pout) / 1e6, 6)


def record(resp: Any, usage: dict[str, int], *, wall_s: float, backend: str, model: str, effort: str, kind: str,
           prompt: str | None = None, system_sha: str | None = None, sample: int | None = None,
           key: str | None = None) -> dict[str, Any]:
    cli = getattr(resp, "telemetry", None) or {}
    served = getattr(resp, "model", None)
    waited = float(cli.get("waited_s") or 0.0)
    out_tok = int(usage.get("output_tokens", 0))
    api_ms = cli.get("duration_api_ms")
    rec = {
        "kind": kind, "backend": backend, "model": model, "served": served, "effort": effort, "prompt": prompt,
        "system": (system_sha or "")[:12] or None, "sample": sample, "key": key, "stop": getattr(resp, "stop_reason", None),
        "wall_s": round(max(wall_s - waited, 0.0), 3), "waited_s": round(waited, 1), "limit_waits": cli.get("limit_waits", 0),
        "cli_ms": cli.get("duration_ms"), "api_ms": api_ms, "turns": cli.get("num_turns"),
        "tokens": {**{k: int(usage.get(k, 0)) for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                                                         "cache_read_input_tokens")},
                   "thinking_tokens": cli.get("thinking_tokens")},
        "out_tok_per_api_s": round(out_tok / (api_ms / 1000), 1) if api_ms else None,
        "cost_usd_cli": getattr(resp, "cost_usd", None), "cost_basis": cli.get("cost_basis"),
        "cost_usd_table": table_cost(served or model, usage, backend),
        "price_source": PRICE_SOURCE.get((served or model or "").split(",")[0], "list_price"),
        "model_usage": cli.get("model_usage"),
    }
    with _LOCK:
        CALLS.append(rec)
    return rec


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))], 2)


def summarize(calls: Iterable[dict[str, Any]]) -> dict[str, Any]:
    calls = list(calls)

    def block(cs: list[dict[str, Any]]) -> dict[str, Any]:
        tok = defaultdict(int)
        for c in cs:
            for k, v in (c.get("tokens") or {}).items():
                tok[k] += int(v or 0)
        cli = [c["cost_usd_cli"] for c in cs if c.get("cost_usd_cli") is not None]
        tab = [c["cost_usd_table"] for c in cs if c.get("cost_usd_table") is not None]
        wall = [c["wall_s"] for c in cs if c.get("wall_s") is not None]
        api = [c["api_ms"] / 1000 for c in cs if c.get("api_ms")]
        tps = [c["out_tok_per_api_s"] for c in cs if c.get("out_tok_per_api_s")]
        return {"calls": len(cs), "tokens": dict(tok),
                "cost_usd_cli": round(sum(cli), 4) if cli else None,
                "cost_usd_table": round(sum(tab), 4) if tab else None,
                "cost_usd_per_call_cli": round(sum(cli) / len(cli), 5) if cli else None,
                "wall_s": {"sum": round(sum(wall), 1), "p50": _pct(wall, 0.5), "p90": _pct(wall, 0.9), "max": _pct(wall, 1.0)},
                "api_s": {"p50": _pct(api, 0.5), "p90": _pct(api, 0.9), "max": _pct(api, 1.0)},
                "out_tok_per_api_s": {"p50": _pct(tps, 0.5), "p90": _pct(tps, 0.9)},
                "waited_s": round(sum(c.get("waited_s") or 0 for c in cs), 1),
                "stops": dict(sorted({s: sum(1 for c in cs if c.get("stop") == s) for s in {c.get("stop") for c in cs}}.items(),
                                     key=lambda kv: str(kv[0])))}

    groups: dict[str, list] = defaultdict(list)
    for c in calls:
        groups[f"{c.get('served') or c.get('model')}|{c.get('effort')}|{c.get('kind')}"].append(c)
    return {"all": block(calls), "by_model_effort_kind": {k: block(v) for k, v in sorted(groups.items())}}


def write_run(out_dir: Path, wall_seconds: float | None = None) -> dict[str, Any]:
    with _LOCK:
        calls = list(CALLS)
    summ = summarize(calls)
    if wall_seconds:
        summ["run_wall_s"] = round(wall_seconds, 1)
        o = summ["all"]["tokens"].get("output_tokens", 0)
        summ["run_out_tok_per_s"] = round(o / wall_seconds, 1) if wall_seconds else None
    (out_dir / "usage.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    with (out_dir / "calls.jsonl").open("w", encoding="utf-8") as f:
        for c in calls:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return summ


def one_line(summ: dict[str, Any]) -> str:
    a = summ["all"]
    t = a["tokens"]
    usd = a["cost_usd_cli"] if a["cost_usd_cli"] is not None else a["cost_usd_table"]
    return (f"{a['calls']} calls, {t.get('output_tokens', 0):,} output tokens ({t.get('thinking_tokens', 0) or 0:,} thinking), "
            f"{t.get('cache_read_input_tokens', 0):,} cache-read, ${usd if usd is not None else '?'} (list prices), "
            f"call wall p50 {a['wall_s']['p50']} s / p90 {a['wall_s']['p90']} s, limit waits {a['waited_s']} s")
