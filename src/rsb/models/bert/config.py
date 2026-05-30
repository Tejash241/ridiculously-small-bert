"""BERT architecture configuration — base, large, and custom student sizes."""

from dataclasses import dataclass


@dataclass
class BertConfig:
    """
    Configuration for our from-scratch BERT.

    Field names follow the original BERT / TinyBERT ``modeling.py`` convention.
    """

    vocab_size: int = 30522
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 0
    num_labels: int = 2
    classifier_dropout: float | None = None

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )

    @classmethod
    def base(cls, *, num_labels: int = 2) -> "BertConfig":
        return cls(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            num_labels=num_labels,
        )

    @classmethod
    def large(cls, *, num_labels: int = 2) -> "BertConfig":
        return cls(
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            num_labels=num_labels,
        )

    @classmethod
    def tiny(cls, *, num_labels: int = 2) -> "BertConfig":
        """Example student config — edit or copy for your own architectures."""
        return cls(
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=1024,
            num_labels=num_labels,
        )

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict) -> "BertConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


TEACHER_CONFIGS: dict[str, BertConfig] = {
    "bert-base-uncased": BertConfig.base(),
    "bert-large-uncased": BertConfig.large(),
}
