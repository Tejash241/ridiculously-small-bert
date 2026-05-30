# ridiculously-small-bert

Distillation research toolkit: **from-scratch PyTorch BERT** (base + large), pretrained teacher weight loading, GLUE train/eval data, and a student + distillation skeleton.

## Project layout

```
src/rsb/
  models/bert/
    config.py            # BertConfig presets (base, large, tiny)
    modeling.py          # All layers + BertModel + classifiers (TinyBERT layout)
    weights.py           # Load HuggingFace pretrained weights into our modules
  models/student/        # Student interface — copy modeling.py and modify
    base.py              # TinyBertStudent wrapper
  data/glue.py           # GLUE train / validation / test DataLoaders
  training/distillation.py
  benchmarks/glue.py
  cli/
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## 1. Inspect BERT architecture (from scratch)

Print the full layer tree without loading weights:

```bash
rsb-inspect-model --variant bert-base-uncased
rsb-inspect-model --variant bert-large-uncased
```

Load **pretrained HuggingFace weights** into the from-scratch modules:

```bash
rsb-inspect-model --variant bert-base-uncased --load-weights
```

Key file — read and edit layers here:

| File | Contents |
|------|----------|
| `models/bert/modeling.py` | Full stack: `BertEmbeddings` → `BertLayer` → `BertModel` → `TinyBertForSequenceClassification` |
| `models/bert/config.py` | `BertConfig.base()` / `.large()` / `.tiny()` |
| `models/bert/weights.py` | `load_pretrained_teacher()` |

Module names match HuggingFace so pretrained weights load via `load_pretrained_teacher()`.

## 2. Teacher models (base + large)

```python
from rsb.models.bert import load_pretrained_teacher, BertVariant

# Raw pretrained encoder + random head
teacher = load_pretrained_teacher(BertVariant.BASE, num_labels=2)

# Fine-tuned SST-2 teacher (recommended for distillation)
teacher = load_pretrained_teacher(
    BertVariant.BASE,
    num_labels=2,
    checkpoint="textattack/bert-base-uncased-SST-2",
)
```

## 3. Training data (GLUE)

```python
from rsb.data.glue import GlueTask, GlueSplit, build_glue_dataloader
from rsb.models.loader import load_tokenizer

tokenizer = load_tokenizer("bert-base-uncased")
train_loader = build_glue_dataloader(GlueTask.SST2, GlueSplit.TRAIN, tokenizer)
eval_loader = build_glue_dataloader(GlueTask.SST2, GlueSplit.VALIDATION, tokenizer, shuffle=False)
```

## 4. Student model (you modify this)

Copy `models/bert/modeling.py` and modify layers, depth, width, attention, etc.

Implement `StudentModel` so `forward()` returns logits **and** `hidden_states` for distillation:

```python
from rsb.models.student import StudentModel, StudentOutput, TinyBertStudent

student = TinyBertStudent(num_labels=2)  # example 4-layer / 256-dim student
```

Replace `build_student()` in `training/distillation.py` with your custom class.

## 5. Evaluation data

```bash
rsb-benchmark-glue --variant bert-base-uncased --task sst2 --mode eval \
  --checkpoint textattack/bert-base-uncased-SST-2 --device cuda
```

## Distillation training

```bash
rsb-train-distill \
  --task sst2 \
  --teacher-variant bert-base-uncased \
  --teacher-checkpoint textattack/bert-base-uncased-SST-2 \
  --epochs 3 --device cuda
```

Losses in `training/distillation.py`:

- **Task loss** — cross-entropy on gold labels
- **KD loss** — KL divergence on teacher vs student logits (temperature-scaled)
- **Hidden loss** — MSE on mapped intermediate layers (add projection layers when shapes differ)

## Architecture sizes

| Preset | Layers | Hidden | Heads | FFN |
|--------|--------|--------|-------|-----|
| `BertConfig.base()` | 12 | 768 | 12 | 3072 |
| `BertConfig.large()` | 24 | 1024 | 16 | 4096 |
| `BertConfig.tiny()` (student example) | 4 | 256 | 4 | 1024 |

## Research workflow

1. Read `models/bert/layers.py` — understand each block
2. Load pretrained teacher with `--load-weights`
3. Copy bert code → build your smaller student
4. Train with `rsb-train-distill` (teacher frozen, student learns from logits + hiddens)
5. Eval with `rsb-benchmark-glue`
