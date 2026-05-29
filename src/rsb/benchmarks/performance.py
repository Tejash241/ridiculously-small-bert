"""FLOPs, training throughput, and inference latency benchmarking skeleton."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel

from rsb.models.loader import load_bert, load_tokenizer
from rsb.models.registry import BertVariant


@dataclass
class PerformanceBenchmarkConfig:
    variant: BertVariant | str = BertVariant.BASE
    seq_length: int = 128
    batch_size: int = 8
    warmup_steps: int = 10
    measure_steps: int = 50
    cache_dir: str | Path = "artifacts/models"
    device: str = "cuda"
    dtype: torch.dtype = torch.float32
    output_dir: Path = Path("artifacts/performance")


@dataclass
class PerformanceBenchmarkResult:
    variant: str
    seq_length: int
    batch_size: int
    flops: int | None = None
    flops_human: str | None = None
    train_samples_per_sec: float | None = None
    train_steps_per_sec: float | None = None
    inference_latency_ms: float | None = None
    inference_throughput_samples_per_sec: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def count_flops(
    model: PreTrainedModel,
    *,
    batch_size: int,
    seq_length: int,
    device: str,
) -> tuple[int, str]:
    """
    Estimate forward-pass FLOPs for one batch.

    Uses fvcore when installed; otherwise returns a placeholder.
    """
    try:
        from fvcore.nn import FlopCountAnalysis

        model.eval()
        input_ids = torch.randint(
            0,
            model.config.vocab_size,
            (batch_size, seq_length),
            device=device,
        )
        attention_mask = torch.ones(batch_size, seq_length, device=device, dtype=torch.long)
        flops = FlopCountAnalysis(model, (input_ids, attention_mask)).total()
        human = f"{flops / 1e9:.2f} GFLOPs"
        return int(flops), human
    except ImportError:
        return -1, "install [benchmark] extra for fvcore-based FLOP counting"


def measure_training_speed(
    model: PreTrainedModel,
    *,
    batch_size: int,
    seq_length: int,
    device: str,
    warmup_steps: int,
    measure_steps: int,
) -> tuple[float, float]:
    """Synthetic training step timing (forward + backward). Returns (samples/s, steps/s)."""
    raise NotImplementedError(
        "Implement timed train loop with dummy labels and optimizer.step()."
    )


def measure_inference_speed(
    model: PreTrainedModel,
    *,
    batch_size: int,
    seq_length: int,
    device: str,
    warmup_steps: int,
    measure_steps: int,
) -> tuple[float, float]:
    """Returns (mean_latency_ms_per_batch, throughput_samples_per_sec)."""
    raise NotImplementedError(
        "Implement timed inference loop with torch.cuda.synchronize() between steps."
    )


def run_performance_benchmark(
    config: PerformanceBenchmarkConfig,
) -> PerformanceBenchmarkResult:
    variant = BertVariant(config.variant) if isinstance(config.variant, str) else config.variant
    device = config.device if torch.cuda.is_available() or config.device == "cpu" else "cpu"

    load_tokenizer(variant, cache_dir=config.cache_dir)
    model = load_bert(
        variant,
        cache_dir=config.cache_dir,
        device=device,
        dtype=config.dtype,
    )
    model.train()

    flops, flops_human = count_flops(
        model,
        batch_size=config.batch_size,
        seq_length=config.seq_length,
        device=device,
    )

    result = PerformanceBenchmarkResult(
        variant=variant.value,
        seq_length=config.seq_length,
        batch_size=config.batch_size,
        flops=flops if flops >= 0 else None,
        flops_human=flops_human,
    )

    try:
        samples_per_sec, steps_per_sec = measure_training_speed(
            model,
            batch_size=config.batch_size,
            seq_length=config.seq_length,
            device=device,
            warmup_steps=config.warmup_steps,
            measure_steps=config.measure_steps,
        )
        result.train_samples_per_sec = samples_per_sec
        result.train_steps_per_sec = steps_per_sec
    except NotImplementedError:
        pass

    model.eval()
    try:
        latency_ms, throughput = measure_inference_speed(
            model,
            batch_size=config.batch_size,
            seq_length=config.seq_length,
            device=device,
            warmup_steps=config.warmup_steps,
            measure_steps=config.measure_steps,
        )
        result.inference_latency_ms = latency_ms
        result.inference_throughput_samples_per_sec = throughput
    except NotImplementedError:
        pass

    config.output_dir.mkdir(parents=True, exist_ok=True)
    _write_result(config.output_dir / f"{variant.value}_performance.json", result)
    return result


def _write_result(path: Path, result: PerformanceBenchmarkResult) -> None:
    import json

    payload = {
        "variant": result.variant,
        "seq_length": result.seq_length,
        "batch_size": result.batch_size,
        "flops": result.flops,
        "flops_human": result.flops_human,
        "train_samples_per_sec": result.train_samples_per_sec,
        "train_steps_per_sec": result.train_steps_per_sec,
        "inference_latency_ms": result.inference_latency_ms,
        "inference_throughput_samples_per_sec": result.inference_throughput_samples_per_sec,
        "extra": result.extra,
    }
    path.write_text(json.dumps(payload, indent=2))
