"""Run knowledge distillation training on a GLUE task."""

import argparse
import json
from pathlib import Path

from rsb.data.glue import GlueSplit, GlueTask, build_glue_dataloader
from rsb.models.loader import load_tokenizer
from rsb.models.registry import BertVariant
from rsb.training.distillation import DistillationConfig, train_distillation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill a teacher BERT into a student model.")
    parser.add_argument("--task", choices=[t.value for t in GlueTask], default=GlueTask.SST2.value)
    parser.add_argument(
        "--teacher-variant",
        choices=[v.value for v in BertVariant],
        default=BertVariant.BASE.value,
    )
    parser.add_argument(
        "--teacher-checkpoint",
        default=None,
        help="Fine-tuned HF checkpoint (e.g. textattack/bert-base-uncased-SST-2).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--cache-dir", default="artifacts/models")
    parser.add_argument("--data-cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/distill"))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = load_tokenizer(args.teacher_variant, cache_dir=args.cache_dir)

    train_loader = build_glue_dataloader(
        args.task,
        GlueSplit.TRAIN,
        tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        cache_dir=args.data_cache_dir,
    )
    eval_loader = build_glue_dataloader(
        args.task,
        GlueSplit.VALIDATION,
        tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        cache_dir=args.data_cache_dir,
        shuffle=False,
    )

    config = DistillationConfig(
        task=args.task,
        teacher_variant=args.teacher_variant,
        teacher_checkpoint=args.teacher_checkpoint,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        cache_dir=args.cache_dir,
        data_cache_dir=args.data_cache_dir,
        output_dir=args.output_dir,
        device=args.device,
    )

    summary = train_distillation(config, train_loader, eval_dataloader=eval_loader)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
