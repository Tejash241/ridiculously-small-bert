"""GLUE evaluation and test-set benchmarking."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from rsb.data.glue import (
    GLUE_TEST_HAS_LABELS,
    GlueSplit,
    GlueTask,
    get_glue_metadata,
    load_glue_dataset,
    tokenize_glue_dataset,
)
from rsb.models.loader import load_bert, load_tokenizer
from rsb.models.registry import BertVariant

BenchmarkMode = Literal["eval", "test"]


@dataclass
class GlueBenchmarkConfig:
    variant: BertVariant | str = BertVariant.BASE
    task: GlueTask | str = GlueTask.SST2
    mode: BenchmarkMode = "eval"
    max_length: int = 128
    batch_size: int = 32
    cache_dir: str | Path = "artifacts/models"
    data_cache_dir: str | None = None
    output_dir: Path = Path("artifacts/glue")
    device: str = "cuda"
    # Fine-tuned checkpoint; if None, uses randomly initialized classification head.
    checkpoint: str | Path | None = None


@dataclass
class GlueBenchmarkResult:
    task: str
    variant: str
    mode: BenchmarkMode
    metrics: dict[str, float] = field(default_factory=dict)
    num_examples: int = 0
    predictions_path: Path | None = None


def _resolve_split(mode: BenchmarkMode) -> GlueSplit:
    return GlueSplit.VALIDATION if mode == "eval" else GlueSplit.TEST


def _resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _load_model(config: GlueBenchmarkConfig, task: GlueTask, num_labels: int) -> PreTrainedModel:
    if config.checkpoint is not None:
        from transformers import BertForSequenceClassification

        model = BertForSequenceClassification.from_pretrained(config.checkpoint, num_labels=num_labels)
        return model.to(_resolve_device(config.device))

    return load_bert(
        config.variant,
        num_labels=num_labels,
        cache_dir=config.cache_dir,
        device=_resolve_device(config.device),
    )


def compute_glue_metrics(
    task: GlueTask,
    predictions: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute GLUE leaderboard metrics for a task."""
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

    _, is_regression = get_glue_metadata(task)

    if is_regression:
        from scipy.stats import pearsonr, spearmanr

        pearson = float(pearsonr(predictions, labels)[0])
        spearman = float(spearmanr(predictions, labels)[0])
        return {
            "pearson": pearson,
            "spearman": spearman,
            "combined": (pearson + spearman) / 2,
        }

    preds = predictions.astype(int)
    refs = labels.astype(int)

    if task == GlueTask.COLA:
        return {"matthews_correlation": float(matthews_corrcoef(refs, preds))}

    if task in {GlueTask.MRPC, GlueTask.QQP}:
        return {"f1": float(f1_score(refs, preds))}

    return {"accuracy": float(accuracy_score(refs, preds))}


def run_glue_benchmark(config: GlueBenchmarkConfig) -> GlueBenchmarkResult:
    """
    Benchmark a BERT variant on a GLUE task.

    - ``eval``: score on the public validation split (metrics when labels exist).
    - ``test``: run inference on the test split; write predictions for submission.
    """
    task = GlueTask(config.task) if isinstance(config.task, str) else config.task
    variant = BertVariant(config.variant) if isinstance(config.variant, str) else config.variant
    split = _resolve_split(config.mode)

    dataset = load_glue_dataset(task, split, cache_dir=config.data_cache_dir)
    tokenizer = load_tokenizer(variant, cache_dir=config.cache_dir)
    num_labels, is_regression = get_glue_metadata(task)
    model = _load_model(config, task, num_labels)

    config.output_dir.mkdir(parents=True, exist_ok=True)

    if config.mode == "eval":
        metrics = _run_eval_loop(model, dataset, tokenizer, task, config, is_regression)
        return GlueBenchmarkResult(
            task=task.value,
            variant=variant.value,
            mode=config.mode,
            metrics=metrics,
            num_examples=len(dataset),
        )

    if not GLUE_TEST_HAS_LABELS.get(task.value, False):
        predictions_path = config.output_dir / f"{task.value}_test_predictions.tsv"
        _run_test_loop(model, dataset, tokenizer, task, config, predictions_path, is_regression)
        return GlueBenchmarkResult(
            task=task.value,
            variant=variant.value,
            mode=config.mode,
            num_examples=len(dataset),
            predictions_path=predictions_path,
        )

    raise NotImplementedError(f"Test split for {task.value} has no public labels.")


def _build_dataloader(
    dataset: Any,
    tokenizer: PreTrainedTokenizerBase,
    task: GlueTask,
    config: GlueBenchmarkConfig,
    *,
    include_labels: bool,
) -> DataLoader:
    tokenized = tokenize_glue_dataset(
        dataset,
        task=task,
        tokenizer=tokenizer,
        max_length=config.max_length,
    )
    columns = ["input_ids", "attention_mask"]
    if include_labels and "labels" in tokenized.column_names:
        columns.append("labels")
    tokenized.set_format(type="torch", columns=columns)
    return DataLoader(tokenized, batch_size=config.batch_size)


def _run_inference(
    model: PreTrainedModel,
    dataloader: DataLoader,
    device: torch.device,
    *,
    is_regression: bool,
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Inference"):
            labels = batch.pop("labels", None)
            _ = labels
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits
            if is_regression:
                preds = logits.squeeze(-1)
            else:
                preds = logits.argmax(dim=-1)
            predictions.append(preds.detach().cpu().numpy())

    return np.concatenate(predictions)


def _run_eval_loop(
    model: PreTrainedModel,
    dataset: Any,
    tokenizer: PreTrainedTokenizerBase,
    task: GlueTask,
    config: GlueBenchmarkConfig,
    is_regression: bool,
) -> dict[str, float]:
    """Forward pass + metric computation on validation data."""
    device = _resolve_device(config.device)
    dataloader = _build_dataloader(
        dataset,
        tokenizer,
        task,
        config,
        include_labels=True,
    )
    labels = np.array(dataset["label"])
    predictions = _run_inference(model, dataloader, device, is_regression=is_regression)
    return compute_glue_metrics(task, predictions, labels)


def _run_test_loop(
    model: PreTrainedModel,
    dataset: Any,
    tokenizer: PreTrainedTokenizerBase,
    task: GlueTask,
    config: GlueBenchmarkConfig,
    output_path: Path,
    is_regression: bool,
) -> None:
    """Inference-only on test split; export TSV for GLUE leaderboard."""
    device = _resolve_device(config.device)
    dataloader = _build_dataloader(
        dataset,
        tokenizer,
        task,
        config,
        include_labels=False,
    )
    predictions = _run_inference(model, dataloader, device, is_regression=is_regression)

    lines = ["index\tprediction"]
    for idx, pred in enumerate(predictions):
        if is_regression:
            value = f"{float(pred):.3f}"
        else:
            value = str(int(pred))
        lines.append(f"{idx}\t{value}")
    output_path.write_text("\n".join(lines) + "\n")
