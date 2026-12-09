# A Training-Free Hybrid of Rule-Based Reasoning and Language Models for Vietnamese Spatial Question Answering

This is the released code for the paper above, a system for the VLSP 2026 shared task on spatial reasoning
in textual question answering (ViSPARTQA).

- Shared task: [VLSP 2026 Spatial Reasoning on Textual Question Answering](https://vlsp.org.vn/vlsp2026/eval/spartqa)
- Team: Hibiscus Company
- Result: second of three teams in the official results, 0.9469 overall

## Authors

Gia-Bach Nguyen, Anh-Tu Dao, Le-Nam Nguyen, Thien Van Luong

- Business AI Lab, College of Technology, National Economics University, Hanoi, Vietnam
- Hanoi University of Science and Technology, Hanoi, Vietnam (Anh-Tu Dao)

## Directory

```
.
├── configs/SpatialQA/split_v0.json   development split
├── scripts/SpatialQA/                running systems, predicting files, comparing runs, submission files
├── src/SpatialQA/
│   ├── symbolic/                     rule-based parser and reasoning engine
│   ├── systems.py                    system registry
│   ├── llm.py, conventions.py        language model prompting and rule induction
│   ├── neuro.py                      neuro-symbolic baseline
│   └── dataio.py, metrics.py, compare.py, splits.py, paths.py, telemetry.py, baseline.py
├── pyproject.toml
└── uv.lock
```

## Usage

Place the shared-task data at `data/raw/Traning/{human,auto}_train.json` and
`data/raw/PublicTest/{human,auto}_public_test.json`. Outputs go to `artifacts/`.
Language model calls use the `claude` command line tool, or the Anthropic API with `--backend api`
(`uv sync --group api` and `ANTHROPIC_API_KEY`).

```bash
uv sync

uv run python scripts/SpatialQA/run_system.py --system symbolic_llm_arbitrate --datasets auto
uv run python scripts/SpatialQA/run_system.py --system llm_story --datasets human --cv 3 --prompt v2

uv run python scripts/SpatialQA/predict_file.py --system symbolic_llm_arbitrate --dataset auto --input <file> --out pred_auto.json
uv run python scripts/SpatialQA/predict_file.py --system llm_story --prompt v2 --dataset human --input <file> --out pred_human.json
```

Systems of the paper: `llm` (direct answering), `symbolic` (parser and engine), `symbolic_llm` (fallback),
`symbolic_llm_route` (routing), `symbolic_llm_arbitrate` (delegation), `ns` (neuro-symbolic baseline),
`llm_story` (story-level prompting, `--samples 5` for self-consistency), `llm_escalate` (escalation),
`llm_story_gated` (gated rule induction), `llm_escalate_gated` (the combination).
