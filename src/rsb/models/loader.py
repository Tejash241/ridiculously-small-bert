"""Download and load BERT weights plus architecture from HuggingFace."""

from pathlib import Path
from typing import Any

import torch
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    BertTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from rsb.models.registry import BertModelSpec, BertVariant, get_model_config

DEFAULT_CACHE_DIR = Path("artifacts/models")


def resolve_cache_dir(cache_dir: str | Path | None) -> Path:
    return Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR


def load_tokenizer(
    variant: BertVariant | str,
    *,
    cache_dir: str | Path | None = None,
    **tokenizer_kwargs: Any,
) -> PreTrainedTokenizerBase:
    spec = get_model_config(variant)
    return BertTokenizer.from_pretrained(
        spec.hub_id,
        cache_dir=str(resolve_cache_dir(cache_dir)),
        **tokenizer_kwargs,
    )


def load_bert_config(
    variant: BertVariant | str,
    *,
    cache_dir: str | Path | None = None,
    **config_kwargs: Any,
) -> BertConfig:
    """Load the architecture config (layer sizes, heads, etc.)."""
    spec = get_model_config(variant)
    return BertConfig.from_pretrained(
        spec.hub_id,
        cache_dir=str(resolve_cache_dir(cache_dir)),
        **config_kwargs,
    )


def load_bert(
    variant: BertVariant | str,
    *,
    num_labels: int | None = None,
    cache_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    **model_kwargs: Any,
) -> PreTrainedModel:
    """
    Download (if needed) and return a BERT backbone or classification head.

    When ``num_labels`` is set, returns ``BertForSequenceClassification`` for GLUE-style
    fine-tuning; otherwise returns the bare ``BertModel`` encoder.
    """
    spec = get_model_config(variant)
    cache = str(resolve_cache_dir(cache_dir))

    if num_labels is not None:
        model = BertForSequenceClassification.from_pretrained(
            spec.hub_id,
            num_labels=num_labels,
            cache_dir=cache,
            **model_kwargs,
        )
    else:
        model = BertModel.from_pretrained(spec.hub_id, cache_dir=cache, **model_kwargs)

    if dtype is not None:
        model = model.to(dtype=dtype)
    if device is not None:
        model = model.to(device)
    return model


def download_pretrained(
    variant: BertVariant | str,
    *,
    cache_dir: str | Path | None = None,
    include_tokenizer: bool = True,
) -> BertModelSpec:
    """Eagerly fetch weights and config into the local cache."""
    spec = get_model_config(variant)
    load_bert_config(variant, cache_dir=cache_dir)
    load_bert(variant, cache_dir=cache_dir)
    if include_tokenizer:
        load_tokenizer(variant, cache_dir=cache_dir)
    return spec
