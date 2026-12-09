from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import paths

SPLIT_FILE = paths.REPO_ROOT / "configs" / "SpatialQA" / "split_v0.json"


def make_split(n_stories: dict[str, int], dev_stories: dict[str, int], seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"version": "v0", "seed": seed, "dev_stories": dict(dev_stories), "datasets": {}}
    for ds, n in n_stories.items():
        order = sorted(range(n), key=lambda i: hashlib.sha256(f"{seed}|{ds}|{i}".encode()).digest())
        out["datasets"][ds] = {"n_stories": n, "dev": sorted(order[: dev_stories[ds]])}
    return out


def load_split(path: Path = SPLIT_FILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def subset(obj: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    keep = set(indices)
    return {**{k: v for k, v in obj.items() if k != "data"}, "data": [s for i, s in enumerate(obj["data"]) if i in keep]}


def split_train(obj: dict[str, Any], dataset: str, split: dict[str, Any] | None = None) -> tuple[dict, dict]:
    split = split or load_split()
    spec = split["datasets"][dataset]
    if spec["n_stories"] != len(obj["data"]):
        raise ValueError(f"{dataset}: split was made for {spec['n_stories']} stories, file has {len(obj['data'])}")
    dev = set(spec["dev"])
    fit = [i for i in range(len(obj["data"])) if i not in dev]
    return subset(obj, fit), subset(obj, sorted(dev))


def cv_folds(obj: dict[str, Any], dataset: str, k: int, seed: int = 20260928) -> list[list[int]]:
    order = sorted(range(len(obj["data"])), key=lambda i: hashlib.sha256(f"cv|{seed}|{dataset}|{i}".encode()).digest())
    return [sorted(order[j::k]) for j in range(k)]
