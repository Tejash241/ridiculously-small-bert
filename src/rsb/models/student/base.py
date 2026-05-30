"""
Student model interface for distillation.

Copy ``rsb/models/bert/modeling.py`` and modify layers for your research.
The default student follows TinyBERT's ``TinyBertForSequenceClassification``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn

from rsb.models.bert.config import BertConfig
from rsb.models.bert.modeling import TinyBertForSequenceClassification


@dataclass
class StudentOutput:
    """Required forward outputs for knowledge distillation."""

    logits: torch.Tensor
    hidden_states: list[torch.Tensor]
    attentions: list[torch.Tensor] | None = None
    pooler_output: torch.Tensor | None = None


class StudentModel(ABC, nn.Module):
    """Base class for custom student architectures."""

    config: BertConfig

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        is_student: bool = True,
    ) -> StudentOutput:
        raise NotImplementedError


class TinyBertStudent(TinyBertForSequenceClassification):
    """
    Example student: smaller ``BertConfig`` + ``fit_dense`` projections.

    Replace this class (or subclass ``StudentModel``) as you experiment.
    """

    def __init__(
        self,
        config: BertConfig | None = None,
        *,
        num_labels: int = 2,
        fit_size: int = 768,
    ) -> None:
        cfg = config or BertConfig.tiny(num_labels=num_labels)
        super().__init__(cfg, num_labels=num_labels, fit_size=fit_size)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        is_student: bool = True,
    ) -> StudentOutput:
        logits, att_output, sequence_output = super().forward(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
            is_student=is_student,
        )
        return StudentOutput(
            logits=logits,
            hidden_states=sequence_output,
            attentions=att_output,
        )
