"""Load HuggingFace pretrained weights into our from-scratch BERT modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from transformers import BertForSequenceClassification as HFBertForSequenceClassification
from transformers import BertModel as HFBertModel

from rsb.models.bert.config import TEACHER_CONFIGS, BertConfig
from rsb.models.bert.modeling import BertForSequenceClassification, BertModel
from rsb.models.registry import BertVariant

TeacherHubId = Literal["bert-base-uncased", "bert-large-uncased"]


@dataclass
class WeightLoadReport:
    variant: str
    hub_id: str
    missing_keys: list[str] = field(default_factory=list)
    unexpected_keys: list[str] = field(default_factory=list)
    loaded_param_count: int = 0
    total_param_count: int = 0

    @property
    def encoder_loaded(self) -> bool:
        non_classifier_missing = [k for k in self.missing_keys if not k.startswith("classifier.")]
        return len(non_classifier_missing) == 0 and len(self.unexpected_keys) == 0


@dataclass
class WeightVerifyReport:
    variant: str
    hub_id: str
    load: WeightLoadReport
    max_hidden_diff: float
    mean_hidden_diff: float
    max_pooled_diff: float
    mean_pooled_diff: float

    @property
    def passed(self) -> bool:
        # Tight tolerance — weights and numerics should closely match HF.
        return self.load.encoder_loaded and self.max_hidden_diff < 1e-4 and self.max_pooled_diff < 1e-4


def _hub_id(variant: BertVariant | str) -> str:
    if isinstance(variant, str):
        return BertVariant(variant).value
    return variant.value


def build_teacher_model(
    variant: BertVariant | str,
    *,
    num_labels: int = 2,
) -> BertForSequenceClassification:
    """Create an empty from-scratch teacher with the correct base/large architecture."""
    hub = _hub_id(variant)
    config = TEACHER_CONFIGS[hub]
    config = BertConfig.from_dict({**config.to_dict(), "num_labels": num_labels})
    return BertForSequenceClassification(config)


def build_teacher_encoder(variant: BertVariant | str) -> BertModel:
    hub = _hub_id(variant)
    config = TEACHER_CONFIGS[hub]
    return BertModel(config)


def _load_state_dict(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    *,
    strict: bool = False,
) -> WeightLoadReport:
    missing, unexpected = model.load_state_dict(state, strict=strict)
    total = sum(p.numel() for p in model.parameters())
    loaded = total
    for key in missing:
        param = dict(model.named_parameters()).get(key)
        if param is not None:
            loaded -= param.numel()
    return WeightLoadReport(
        variant="",
        hub_id="",
        missing_keys=list(missing),
        unexpected_keys=list(unexpected),
        loaded_param_count=loaded,
        total_param_count=total,
    )


def load_pretrained_encoder(
    variant: BertVariant | str,
    *,
    cache_dir: str | Path | None = "artifacts/models",
    device: str | torch.device | None = None,
) -> tuple[BertModel, WeightLoadReport]:
    """Load BERT encoder weights from HuggingFace into our from-scratch ``BertModel``."""
    hub = _hub_id(variant)
    model = build_teacher_encoder(variant)
    hf_model = HFBertModel.from_pretrained(hub, cache_dir=str(cache_dir) if cache_dir else None)

    report = _load_state_dict(model, hf_model.state_dict(), strict=True)
    report.variant = hub
    report.hub_id = hub

    if not report.encoder_loaded:
        raise RuntimeError(
            f"Encoder weight load failed for {hub}: "
            f"missing={report.missing_keys[:5]}, unexpected={report.unexpected_keys[:5]}"
        )

    if device is not None:
        model = model.to(device)
    return model, report


def load_pretrained_teacher(
    variant: BertVariant | str,
    *,
    num_labels: int = 2,
    cache_dir: str | Path | None = "artifacts/models",
    device: str | torch.device | None = None,
    load_classifier: bool = True,
    checkpoint: str | None = None,
) -> tuple[BertForSequenceClassification, WeightLoadReport]:
    """
    Build our from-scratch BERT and copy pretrained HuggingFace weights into it.

    Downloads HF weights only as a checkpoint source — inference uses our ``modeling.py``.
    """
    hub = checkpoint or _hub_id(variant)
    model = build_teacher_model(variant, num_labels=num_labels)

    hf_model = HFBertForSequenceClassification.from_pretrained(
        hub,
        num_labels=num_labels,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    state = hf_model.state_dict()
    if not load_classifier:
        state = {k: v for k, v in state.items() if not k.startswith("classifier.")}

    report = _load_state_dict(model, state, strict=False)
    report.variant = _hub_id(variant)
    report.hub_id = hub

    if report.unexpected_keys:
        raise RuntimeError(f"Unexpected keys when loading teacher: {report.unexpected_keys[:5]}")

    non_classifier_missing = [k for k in report.missing_keys if not k.startswith("classifier.")]
    if non_classifier_missing:
        raise RuntimeError(f"Missing encoder keys when loading teacher: {non_classifier_missing[:5]}")

    if device is not None:
        model = model.to(device)
    return model, report


def verify_pretrained_weights(
    variant: BertVariant | str,
    *,
    cache_dir: str | Path | None = "artifacts/models",
    device: str | torch.device = "cpu",
) -> WeightVerifyReport:
    """
    Load encoder weights into our model and compare forward pass vs HuggingFace.

    Returns a report with max/mean absolute diffs on last hidden state and pooler output.
    """
    hub = _hub_id(variant)
    dev = torch.device(device)

    our_model, load_report = load_pretrained_encoder(variant, cache_dir=cache_dir, device=dev)
    hf_model = HFBertModel.from_pretrained(hub, cache_dir=str(cache_dir) if cache_dir else None).to(dev)

    # Fixed BERT input: [CLS] a small test sentence [SEP]
    input_ids = torch.tensor([[101, 7592, 2088, 102, 0, 0]], device=dev)
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], device=dev)
    token_type_ids = torch.zeros_like(input_ids)

    our_model.eval()
    hf_model.eval()

    with torch.no_grad():
        our_layers, our_pooled = our_model(
            input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
            output_all_encoded_layers=True,
            output_att=False,
        )
        hf_out = hf_model(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        )

    our_hidden = our_layers[-1]
    hf_hidden = hf_out.last_hidden_state
    hf_pooled = hf_out.pooler_output
    assert our_pooled is not None and hf_pooled is not None

    hidden_diff = (our_hidden - hf_hidden).abs()
    pooled_diff = (our_pooled - hf_pooled).abs()

    return WeightVerifyReport(
        variant=hub,
        hub_id=hub,
        load=load_report,
        max_hidden_diff=float(hidden_diff.max()),
        mean_hidden_diff=float(hidden_diff.mean()),
        max_pooled_diff=float(pooled_diff.max()),
        mean_pooled_diff=float(pooled_diff.mean()),
    )


def print_model_summary(model: BertForSequenceClassification | BertModel) -> None:
    """Print layer tree and parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model)
    print(f"\nTotal params: {total:,}  Trainable: {trainable:,}")

    if isinstance(model, BertForSequenceClassification):
        n_layers = len(model.bert.encoder.layer)
        print(f"Encoder layers: {n_layers}, hidden_size: {model.config.hidden_size}")
    elif isinstance(model, BertModel):
        n_layers = len(model.encoder.layer)
        print(f"Encoder layers: {n_layers}, hidden_size: {model.config.hidden_size}")
