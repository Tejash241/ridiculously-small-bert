"""Download BERT base and large weights into the local cache."""

import argparse

from rsb.models.loader import download_pretrained
from rsb.models.registry import BertVariant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download pretrained BERT checkpoints.")
    parser.add_argument(
        "--variant",
        choices=[v.value for v in BertVariant],
        action="append",
        help="Model to download (default: both base and large).",
    )
    parser.add_argument(
        "--cache-dir",
        default="artifacts/models",
        help="HuggingFace cache directory.",
    )
    parser.add_argument(
        "--no-tokenizer",
        action="store_true",
        help="Skip downloading tokenizers.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = args.variant or [v.value for v in BertVariant]
    for name in variants:
        spec = download_pretrained(
            name,
            cache_dir=args.cache_dir,
            include_tokenizer=not args.no_tokenizer,
        )
        print(f"Cached {spec.hub_id} ({spec.num_layers} layers, hidden={spec.hidden_size})")


if __name__ == "__main__":
    main()
