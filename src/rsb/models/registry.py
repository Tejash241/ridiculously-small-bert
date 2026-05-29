"""BERT base / large identifiers and HuggingFace hub mappings."""

from dataclasses import dataclass
from enum import Enum


class BertVariant(str, Enum):
    BASE = "bert-base-uncased"
    LARGE = "bert-large-uncased"


@dataclass(frozen=True)
class BertModelSpec:
    """Static architecture summary for a pretrained BERT checkpoint."""

    variant: BertVariant
    hub_id: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    intermediate_size: int
    max_position_embeddings: int = 512
    vocab_size: int = 30522


_REGISTRY: dict[BertVariant, BertModelSpec] = {
    BertVariant.BASE: BertModelSpec(
        variant=BertVariant.BASE,
        hub_id="bert-base-uncased",
        num_layers=12,
        hidden_size=768,
        num_attention_heads=12,
        intermediate_size=3072,
    ),
    BertVariant.LARGE: BertModelSpec(
        variant=BertVariant.LARGE,
        hub_id="bert-large-uncased",
        num_layers=24,
        hidden_size=1024,
        num_attention_heads=16,
        intermediate_size=4096,
    ),
}


def get_model_config(variant: BertVariant | str) -> BertModelSpec:
    if isinstance(variant, str):
        variant = BertVariant(variant)
    return _REGISTRY[variant]
