<h1 align="center">
  SPLICE: Agentic Knowledge-Model Co-Evolution<br>
  via Consistency Regularization
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2610.30790"><img src="https://img.shields.io/badge/Paper-B31B1B?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://splice-evolution.github.io/splice.github.io/"><img src="https://img.shields.io/badge/Website-2F4A3E?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48cGF0aCBkPSJNMiAxMmgyME0xMiAyYTE1LjMgMTUuMyAwIDAgMSA0IDEwIDE1LjMgMTUuMyAwIDAgMS00IDEwIDE1LjMgMTUuMyAwIDAgMS00LTEwIDE1LjMgMTUuMyAwIDAgMSA0LTEweiIvPjwvc3ZnPg%3D%3D" alt="Website"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/MIT%20License-2F4A3E" alt="MIT License"></a>
</p>

SPLICE evolves reusable knowledge from agent experience and trains a model to
internalize it. It supports standalone knowledge evolution and synchronous or
asynchronous knowledge-model co-evolution.

## Overview

<p align="center"><img src="https://splice-evolution.github.io/splice.github.io/assets/img/overview-2600.png" width="100%" alt="SPLICE: knowledge evolution across multiple analysis views, followed by model evolution with contrastive self-distillation."></p>

- **Knowledge evolution** — analyze experience from multiple views, replay candidate knowledge, and consolidate improvements supported across views before validation.
- **Model evolution** — train the policy with GRPO and contrastive self-distillation using positive and noisy knowledge as guidance.

## Installation

Use Linux, Python 3.11+, and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/SPLICE-Evolution/SPLICE.git
cd SPLICE
uv sync --locked
cp .env.example .env
```

Set your task-model and knowledge-model endpoints, model names and API keys in
`.env`, then load it:

```bash
set -a
. ./.env
set +a
```

Both endpoints use the OpenAI-compatible API; the knowledge model must support
structured JSON and function tools. Use non-thinking mode for Qwen task models.

For **co-evolution**, prepare a GPU environment following the setup instructions
for [Slime revision `4c193f1`](https://github.com/THUDM/slime/tree/4c193f1f37509cca70f0e88807a9305b70f63f4e#readme).
Install SGLang, then install SPLICE in that environment:

```bash
python -m pip install -e '.[training]'
export SPLICE_TRAIN_PYTHON="$(command -v python)"
```

## Prepare Data

Download the source data for your benchmark. The [split manifests](src/splice/resources/splits)
record the task splits and available upstream revisions.

| Benchmark | Input |
|:--|:--|
| [LiveMathematicianBench](https://huggingface.co/datasets/LiveMathematicianBench/LiveMathematicianBench) | `qa_202603_final.json` through `qa_202606_final.json` |
| [LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite) | `test5.jsonl`, `test6.jsonl` |
| [SpreadsheetBench](https://huggingface.co/datasets/KAKA22/SpreadsheetBench) | `spreadsheetbench_verified_400.tar.gz` |
| [WebShop](https://github.com/princeton-nlp/WebShop) | Upstream text environment, 1K-product catalog and search index |

Run the preparation command for your chosen benchmark:

```bash
uv run splice prepare --benchmark livemathematicianbench \
  --source-root data/source/math --output-root data/livemathematicianbench
uv run splice prepare --benchmark livecodebench \
  --source-root data/source/code --output-root data/livecodebench
uv run splice prepare --benchmark spreadsheetbench \
  --source-archive data/source/spreadsheetbench_verified_400.tar.gz \
  --output-root data/spreadsheetbench
uv run splice prepare --benchmark webshop --output-root data/webshop
```

WebShop needs its upstream environment installed separately; preparation copies
session IDs. LiveCodeBench needs the [official evaluator](https://github.com/LiveCodeBench/LiveCodeBench)
at `benchmark.official_evaluator_root`. Code and spreadsheet execution also need
Docker or Podman and the execution image:

```bash
docker build -t splice-execution:local examples/execution
```

For Podman, set `benchmark.execution.runtime: podman`.

## Knowledge Evolution

Try one evolution round on synthetic arithmetic questions; this example creates
its own data:

```bash
uv run python examples/quickstart/make_data.py
uv run splice evolve --config examples/quickstart/config.yaml
```

For a benchmark run, set the benchmark and data paths in
[examples/evolve.yaml](examples/evolve.yaml):

```bash
uv run splice evolve --config examples/evolve.yaml
uv run splice evaluate --run-dir runs/math-evolution --split test
```

Use a fresh `--run-dir` for each new or restarted knowledge-evolution run.

## Co-Evolution

Use the same base model and tokenizer for the trainer and the SGLang task server.
The examples use GPUs 0–1 for training and GPUs 2–3 for serving at port 30000.

Set the model paths and checkpoint directory in the training environment:

```bash
export SPLICE_TRAIN_MODEL_PATH=/path/to/base-model
export SPLICE_TOKENIZER_REVISION=your-tokenizer-version
export SPLICE_SOURCE_VERSION=your-installed-splice-version
export SPLICE_CHECKPOINT_ROOT=/path/to/checkpoints
```

Start the task server through `"$SPLICE_TRAIN_PYTHON" -m splice.runtime.inference.sglang_server`,
passing `--model-path "$SPLICE_TRAIN_MODEL_PATH"` and your serving GPU/port arguments
(`--tp-size 2 --base-gpu-id 2 --port 30000` for the examples, with all four GPUs visible).
The server must support token log probabilities and weight updates.

Set the benchmark and data paths in the chosen YAML, then run either schedule:

```bash
# Synchronous co-evolution
"$SPLICE_TRAIN_PYTHON" -m splice train --config examples/train.yaml

# Asynchronous co-evolution
"$SPLICE_TRAIN_PYTHON" -m splice train --config examples/async_train.yaml
```

Final models are saved under `SPLICE_CHECKPOINT_ROOT/<run_id>/final/`.
Keep `SPLICE_CHECKPOINT_ROOT` outside `run_dir`.

## Citation

```bibtex
@article{chen2026splice,
  title   = {Agentic Knowledge-Model Co-Evolution via Consistency Regularization},
  author  = {Chen, Sirui and Liu, Zhining and Zhang, Chao and He, Jingrui and Li, Zheng},
  journal = {arXiv:2610.30790},
  year    = {2026}
}
```

## License

SPLICE original code is licensed under [MIT](LICENSE).
Slime-derived training components retain their [Apache-2.0 license and attribution](src/splice/runtime/training/slime/LICENSE).
