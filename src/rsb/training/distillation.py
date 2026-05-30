"""Knowledge distillation training — TinyBERT-style teacher/student outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from rsb.data.glue import GlueTask, get_glue_metadata
from rsb.models.bert.modeling import BertForSequenceClassification
from rsb.models.bert.weights import load_pretrained_teacher
from rsb.models.registry import BertVariant
from rsb.models.student.base import StudentModel, StudentOutput, TinyBertStudent


@dataclass
class DistillationConfig:
    task: GlueTask | str = GlueTask.SST2
    teacher_variant: BertVariant | str = BertVariant.BASE
    teacher_checkpoint: str | None = None
    cache_dir: str | Path = "artifacts/models"
    data_cache_dir: str | None = None
    output_dir: Path = Path("artifacts/distill")
    device: str = "cuda"
    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 5e-5
    num_epochs: int = 3
    temperature: float = 2.0
    alpha_task: float = 0.5
    alpha_kd: float = 0.3
    alpha_hidden: float = 0.2
    teacher_fit_size: int = 768  # teacher hidden dim for fit_dense alignment
    layer_mapping: dict[int, int] = field(default_factory=lambda: {4: 12})
    warmup_steps: int = 0


@dataclass
class DistillationStepOutput:
    loss: torch.Tensor
    task_loss: torch.Tensor
    kd_loss: torch.Tensor
    hidden_loss: torch.Tensor


def build_student(num_labels: int, *, fit_size: int = 768) -> StudentModel:
    return TinyBertStudent(num_labels=num_labels, fit_size=fit_size)


def _forward_teacher(
    teacher: BertForSequenceClassification,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    logits, layer_atts, encoded_layers, _pooled = teacher(
        batch["input_ids"],
        token_type_ids=batch.get("token_type_ids"),
        attention_mask=batch["attention_mask"],
        output_all_encoded_layers=True,
        output_att=True,
    )
    _ = layer_atts
    return logits, encoded_layers


def compute_task_loss(logits: torch.Tensor, labels: torch.Tensor, is_regression: bool) -> torch.Tensor:
    if is_regression:
        return F.mse_loss(logits.squeeze(-1), labels.float())
    return F.cross_entropy(logits, labels.long())


def compute_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature**2)


def compute_hidden_loss(
    student_hidden: list[torch.Tensor],
    teacher_hidden: list[torch.Tensor],
    layer_mapping: dict[int, int],
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for student_idx, teacher_idx in layer_mapping.items():
        s = student_hidden[student_idx]
        t = teacher_hidden[teacher_idx]
        if s.shape != t.shape:
            raise ValueError(
                f"Hidden shape mismatch at student layer {student_idx} vs teacher {teacher_idx}: "
                f"{s.shape} vs {t.shape}. Adjust fit_dense or layer_mapping."
            )
        losses.append(F.mse_loss(s, t))
    if not losses:
        return torch.tensor(0.0, device=student_hidden[0].device)
    return torch.stack(losses).mean()


def distillation_step(
    teacher: BertForSequenceClassification,
    student: StudentModel,
    batch: dict[str, torch.Tensor],
    config: DistillationConfig,
    *,
    is_regression: bool,
) -> DistillationStepOutput:
    labels = batch.pop("labels")
    batch = {k: v.to(config.device) for k, v in batch.items()}
    labels = labels.to(config.device)

    teacher.eval()
    with torch.no_grad():
        teacher_logits, teacher_hidden = _forward_teacher(teacher, batch)

    student_out: StudentOutput = student(
        input_ids=batch["input_ids"],
        attention_mask=batch.get("attention_mask"),
        token_type_ids=batch.get("token_type_ids"),
        is_student=True,
    )

    task_loss = compute_task_loss(student_out.logits, labels, is_regression)
    kd_loss = compute_kd_loss(student_out.logits, teacher_logits, config.temperature)
    hidden_loss = compute_hidden_loss(
        student_out.hidden_states,
        teacher_hidden,
        config.layer_mapping,
    )

    loss = (
        config.alpha_task * task_loss
        + config.alpha_kd * kd_loss
        + config.alpha_hidden * hidden_loss
    )

    return DistillationStepOutput(
        loss=loss,
        task_loss=task_loss,
        kd_loss=kd_loss,
        hidden_loss=hidden_loss,
    )


def train_distillation(
    config: DistillationConfig,
    train_dataloader: DataLoader,
    *,
    eval_dataloader: DataLoader | None = None,
) -> dict[str, Any]:
    task = GlueTask(config.task) if isinstance(config.task, str) else config.task
    num_labels, is_regression = get_glue_metadata(task)

    device = torch.device(
        config.device if config.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    config.device = str(device)

    teacher, _report = load_pretrained_teacher(
        config.teacher_variant,
        num_labels=num_labels,
        cache_dir=config.cache_dir,
        device=device,
        checkpoint=config.teacher_checkpoint,
    )
    student = build_student(num_labels, fit_size=config.teacher_fit_size).to(device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float]] = []
    global_step = 0
    _ = eval_dataloader

    for epoch in range(config.num_epochs):
        student.train()
        epoch_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{config.num_epochs}")
        for batch in epoch_bar:
            optimizer.zero_grad()
            step = distillation_step(
                teacher, student, dict(batch), config, is_regression=is_regression
            )
            step.loss.backward()
            optimizer.step()
            global_step += 1
            history.append(
                {
                    "loss": step.loss.item(),
                    "task_loss": step.task_loss.item(),
                    "kd_loss": step.kd_loss.item(),
                    "hidden_loss": step.hidden_loss.item(),
                }
            )
            epoch_bar.set_postfix(loss=f"{step.loss.item():.4f}")

        ckpt_path = config.output_dir / f"student_epoch{epoch + 1}.pt"
        torch.save({"model": student.state_dict(), "config": student.config.to_dict()}, ckpt_path)

    return {"epochs": config.num_epochs, "steps": global_step, "history": history}
