"""Run GLUE eval or test benchmarks."""

import argparse
import json
from pathlib import Path

from rsb.benchmarks.glue import GlueBenchmarkConfig, run_glue_benchmark
from rsb.data.glue import GlueTask
from rsb.models.registry import BertVariant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark BERT on a GLUE task.")
    parser.add_argument("--variant", choices=[v.value for v in BertVariant], required=True)
    parser.add_argument("--task", choices=[t.value for t in GlueTask], required=True)
    parser.add_argument(
        "--mode",
        choices=["eval", "test"],
        default="eval",
        help="eval = validation metrics; test = export predictions.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--cache-dir", default="artifacts/models")
    parser.add_argument("--data-cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/glue"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", default=None, help="Fine-tuned model path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = GlueBenchmarkConfig(
        variant=args.variant,
        task=args.task,
        mode=args.mode,
        batch_size=args.batch_size,
        max_length=args.max_length,
        cache_dir=args.cache_dir,
        data_cache_dir=args.data_cache_dir,
        output_dir=args.output_dir,
        device=args.device,
        checkpoint=args.checkpoint,
    )
    result = run_glue_benchmark(config)
    print(json.dumps(result.__dict__, default=str, indent=2))


if __name__ == "__main__":
    main()
