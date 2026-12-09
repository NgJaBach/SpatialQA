from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = REPO_ROOT / "data" / "raw"
ARTIFACTS_ROOT = Path(os.environ.get("SPATIALQA_ARTIFACTS_ROOT", REPO_ROOT / "artifacts"))

FILES = {
    ("human", "train"): DATA_RAW / "Traning" / "human_train.json",
    ("auto", "train"): DATA_RAW / "Traning" / "auto_train.json",
    ("human", "public"): DATA_RAW / "PublicTest" / "human_public_test.json",
    ("auto", "public"): DATA_RAW / "PublicTest" / "auto_public_test.json",
}


def data_file(dataset: str, part: str) -> Path:
    return FILES[(dataset, part)]


def artifacts(*parts: str) -> Path:
    return ARTIFACTS_ROOT.joinpath(*parts)
