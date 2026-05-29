"""Benchmark FLOPs, training speed, and inference speed."""

import argparse
import json

from rsb.benchmarks.performance import PerformanceBenchmarkConfig, run_performance_benchmark
from rsb.models.registry import BertVariant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark BERT performance.")
    parser.add_argument("--variant", choices=[v.value for v in BertVariant], required=True)
    parser.add_argument("--seq-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=50)
    parser.add_argument("--cache-dir", default="artifacts/models")
    parser.add_argument("--output-dir", default="artifacts/performance")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PerformanceBenchmarkConfig(
        variant=args.variant,
        seq_length=args.seq_length,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        device=args.device,
    )
    result = run_performance_benchmark(config)
    print(json.dumps(result.__dict__, default=str, indent=2))


if __name__ == "__main__":
    main()
