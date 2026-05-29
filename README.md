# ridiculously-small-bert

Pushing the boundaries of BERT distillation — starting with **BERT-base** and **BERT-large** teachers on **GLUE**, with hooks for FLOPs and throughput benchmarking.

## Project layout

```
src/rsb/
  models/          # BERT base/large registry, download, load weights + config
  data/            # GLUE download and preprocessing stubs
  benchmarks/      # GLUE eval/test + performance (FLOPs, train, inference)
  cli/             # Command-line entry points
configs/           # YAML task and model metadata
artifacts/         # Local caches (gitignored): models, glue, performance
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[benchmark]"
```

## Quick start

**Download pretrained BERT-base and BERT-large** (weights + tokenizer + `BertConfig`):

```bash
rsb-download-models
# or: python -m rsb.cli.download_models
```

**GLUE benchmark** (validation metrics or test predictions):

```bash
rsb-benchmark-glue --variant bert-base-uncased --task sst2 --mode eval
rsb-benchmark-glue --variant bert-large-uncased --task sst2 --mode test
```

**Performance benchmark** (FLOPs when `fvcore` is installed; train/inference stubs):

```bash
rsb-benchmark-performance --variant bert-base-uncased --device cuda
```

## What is implemented vs. stubbed

| Area | Status |
|------|--------|
| Model download / load via HuggingFace | Working |
| Architecture introspection (`BertConfig`, registry specs) | Working |
| GLUE dataset download | Working |
| GLUE tokenization, metrics, eval/test loops | Stub (`NotImplementedError`) |
| Training / inference speed timing | Stub |
| FLOP counting | Works with optional `fvcore` |

Next steps for your research: implement `preprocess_glue_batch`, `_run_eval_loop`, `_run_test_loop`, and `measure_*_speed` in the benchmark modules, then plug in distillation training.

## Models

| Variant | Hub ID | Layers | Hidden |
|---------|--------|--------|--------|
| Base | `bert-base-uncased` | 12 | 768 |
| Large | `bert-large-uncased` | 24 | 1024 |

Weights and architecture code come from [HuggingFace Transformers](https://github.com/huggingface/transformers) (`BertModel`, `BertConfig`).
