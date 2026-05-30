"""Inspect from-scratch BERT architecture and load pretrained teacher weights."""

import argparse

from rsb.models.bert.weights import (
    build_teacher_model,
    load_pretrained_teacher,
    print_model_summary,
)
from rsb.models.registry import BertVariant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print BERT layer tree and param counts.")
    parser.add_argument(
        "--variant",
        choices=[v.value for v in BertVariant],
        default=BertVariant.BASE.value,
    )
    parser.add_argument(
        "--load-weights",
        action="store_true",
        help="Load HuggingFace pretrained weights into the from-scratch model.",
    )
    parser.add_argument("--cache-dir", default="artifacts/models")
    parser.add_argument("--num-labels", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variant = BertVariant(args.variant)

    if args.load_weights:
        model, report = load_pretrained_teacher(
            variant,
            num_labels=args.num_labels,
            cache_dir=args.cache_dir,
        )
        print(f"Loaded pretrained weights for {args.variant}")
        print(f"  loaded {report.loaded_param_count:,} / {report.total_param_count:,} params")
        if report.missing_keys:
            print(f"  missing (expected for random classifier head): {report.missing_keys}")
        print()
    else:
        model = build_teacher_model(variant, num_labels=args.num_labels)
        print(f"Random-init from-scratch {args.variant}\n")

    print_model_summary(model)


if __name__ == "__main__":
    main()
