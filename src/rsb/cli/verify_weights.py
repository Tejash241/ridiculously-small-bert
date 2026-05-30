"""Verify HF pretrained weights load correctly into our from-scratch BERT."""

import argparse
import json

from rsb.models.bert.weights import verify_pretrained_weights
from rsb.models.registry import BertVariant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load BERT-base/large HF weights into our model and compare outputs."
    )
    parser.add_argument(
        "--variant",
        choices=[v.value for v in BertVariant],
        action="append",
        help="Model variant(s) to verify (default: both base and large).",
    )
    parser.add_argument("--cache-dir", default="artifacts/models")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = args.variant or [v.value for v in BertVariant]

    results = []
    all_passed = True

    for name in variants:
        print(f"\n=== Verifying {name} ===")
        report = verify_pretrained_weights(
            name,
            cache_dir=args.cache_dir,
            device=args.device,
        )
        passed = report.passed
        all_passed = all_passed and passed

        payload = {
            "variant": report.variant,
            "encoder_loaded": report.load.encoder_loaded,
            "missing_keys": report.load.missing_keys,
            "unexpected_keys": report.load.unexpected_keys,
            "loaded_params": report.load.loaded_param_count,
            "total_params": report.load.total_param_count,
            "max_hidden_diff": report.max_hidden_diff,
            "mean_hidden_diff": report.mean_hidden_diff,
            "max_pooled_diff": report.max_pooled_diff,
            "mean_pooled_diff": report.mean_pooled_diff,
            "passed": passed,
        }
        results.append(payload)
        print(json.dumps(payload, indent=2))

    print("\n=== Summary ===")
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"{r['variant']}: {status}  "
            f"(hidden max diff={r['max_hidden_diff']:.2e}, pooled max diff={r['max_pooled_diff']:.2e})"
        )

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
