"""DisCo LoRA routing report helpers (training / eval)."""
from __future__ import annotations

import json
import os
from typing import Any


def lora_expert_name(expert_id: int) -> str:
    return f"lora_{int(expert_id)}"


def build_hard_lora_weights(expert_id: int, task_num: int) -> dict[str, float]:
    eid = int(expert_id)
    return {lora_expert_name(i): (1.0 if i == eid else 0.0) for i in range(int(task_num))}


def build_soft_lora_weights(weights: list[float], task_num: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for i in range(min(len(weights), int(task_num))):
        out[lora_expert_name(i)] = round(float(weights[i]), 6)
    return out


def build_hard_mask_signal(expert_id: int, task_num: int) -> list[float]:
    eid = int(expert_id)
    return [1.0 if i == eid else 0.0 for i in range(int(task_num))]


def normalize_mask_signal(weights: list[float] | None, task_num: int) -> list[float]:
    values = [float(v) for v in (weights or [])]
    n = int(task_num)
    if len(values) < n:
        values.extend([0.0] * (n - len(values)))
    return values[:n]


def build_training_lora_report(
    *,
    task_id: int,
    task_num: int,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    lora_id = int(task_id)
    weights = {lora_expert_name(lora_id): 1.0}
    return {
        "dataset": dataset_name,
        "task_id": lora_id,
        "task_num": int(task_num),
        "training_lora": {
            "mode": "training_single_expert",
            "active_lora": lora_expert_name(lora_id),
            "lora_weights": weights,
        },
    }


def build_eval_lora_metadata(
    *,
    task_num: int,
    cos_sim_list: list[float] | None,
    hard_expert_id: int | None,
    predicted_task_id: int,
    eval_task_id: int | None,
) -> dict[str, Any]:
    if hard_expert_id is not None:
        mask_signal = build_hard_mask_signal(hard_expert_id, task_num)
        weights = build_hard_lora_weights(hard_expert_id, task_num)
        mode = "eval_hard_routing"
        predicted = int(predicted_task_id)
        primary = lora_expert_name(predicted)
    else:
        mask_signal = normalize_mask_signal(cos_sim_list, task_num)
        weights = build_soft_lora_weights(mask_signal, task_num)
        mode = "eval_soft_routing"
        predicted = int(predicted_task_id)
        primary = lora_expert_name(predicted)

    training_lora = None
    if eval_task_id is not None:
        training_lora = {lora_expert_name(int(eval_task_id)): 1.0}

    return {
        "mode": mode,
        "mask_signal": mask_signal,
        "lora_weights": weights,
        "primary_lora": primary,
        "predicted_expert_id": predicted,
        "eval_task_id": eval_task_id,
        "routing_match": (
            predicted == int(eval_task_id) if eval_task_id is not None else None
        ),
        "training_lora": training_lora,
    }


def format_training_lora_log_line(
    *,
    dataset_name: str | None,
    task_id: int,
) -> str:
    lora_id = int(task_id)
    ds = dataset_name or "unknown"
    return (
        f"[DisCo-LoRA-train] dataset={ds} task_id={lora_id} "
        f"active_lora=lora_{lora_id} weights={{lora_{lora_id}: 1.0}}"
    )


def format_expected_eval_lora_log_line(
    *,
    dataset_name: str | None,
    eval_task_id: int,
) -> str:
    """Expected (ground-truth) LoRA for the dataset under eval — for routing comparison."""
    eid = int(eval_task_id)
    ds = dataset_name or "unknown"
    return (
        f"[DisCo-LoRA-eval] dataset={ds} eval_task_id={eid} "
        f"expected_lora=lora_{eid} weights={{lora_{eid}: 1.0}}"
    )


def write_json_report(path: str, report: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def append_routing_summary_to_result_text(
    result_text_path: str,
    *,
    dataset_name: str,
    eval_task_id: int,
    route_stats: dict[str, Any] | None,
) -> None:
    lines = [
        "",
        "--- DisCo LoRA Routing ---",
        f"Dataset: {dataset_name}",
        f"Training LoRA (this dataset): lora_{int(eval_task_id)} (weight=1.0)",
    ]
    if route_stats and int(route_stats.get("total") or 0) > 0:
        correct = int(route_stats["correct"])
        total = int(route_stats["total"])
        acc = float(route_stats.get("accuracy") or (correct / total))
        lines.append(f"Eval routing match: {correct}/{total} ({acc:.2%})")
    else:
        lines.append("Eval routing match: n/a (no routing stats collected)")

    with open(result_text_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
