"""PRAS: prototype-guided routing scorer for PureLoRA stage-1."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from ._utils import features_to_2d


class PRASRoutingScorer:
    """Dual-modality task prototypes with optional confidence gate."""

    def __init__(
        self,
        *,
        task_num: int,
        feature_dim: int,
        image_weight: float = 0.5,
        text_weight: float = 0.5,
        temperature: float = 1.0 / 28.0,
        logit_scale: float = 28.0,
        confidence_threshold: float = 0.0,
        normalize_features: bool = True,
    ) -> None:
        self.task_num = int(task_num)
        self.feature_dim = int(feature_dim)
        self.image_weight = float(image_weight)
        self.text_weight = float(text_weight)
        self.logit_scale = float(logit_scale)
        self.temperature = float(temperature)
        self.confidence_threshold = float(confidence_threshold)
        self.normalize_features = bool(normalize_features)
        self.image_sums = torch.zeros(self.task_num, self.feature_dim)
        self.text_sums = torch.zeros(self.task_num, self.feature_dim)
        self.image_counts = torch.zeros(self.task_num, dtype=torch.long)
        self.text_counts = torch.zeros(self.task_num, dtype=torch.long)

    def update_image(self, features: Optional[torch.Tensor], task_id: int) -> None:
        self._update(self.image_sums, self.image_counts, features, task_id)

    def update_text(self, features: Optional[torch.Tensor], task_id: int) -> None:
        self._update(self.text_sums, self.text_counts, features, task_id)

    def _update(
        self,
        sums: torch.Tensor,
        counts: torch.Tensor,
        features: Optional[torch.Tensor],
        task_id: int,
    ) -> None:
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num:
            return
        x = features_to_2d(features, normalize=self.normalize_features)
        if x is None:
            return
        sums[tid] += x.sum(dim=0)
        counts[tid] += int(x.shape[0])

    def finalize_all(self) -> None:
        return

    def _proto(self, sums: torch.Tensor, counts: torch.Tensor, tid: int) -> Optional[torch.Tensor]:
        if int(counts[tid]) <= 0:
            return None
        p = sums[tid] / float(max(int(counts[tid]), 1))
        if self.normalize_features:
            p = F.normalize(p, dim=-1, eps=1e-8)
        return p

    @torch.no_grad()
    def logits(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        scores = torch.full((self.task_num,), -1e9, dtype=torch.float32)
        img = features_to_2d(image_feat, normalize=self.normalize_features)
        txt = features_to_2d(text_feat, normalize=self.normalize_features)
        if img is not None:
            img = img.mean(dim=0)
        if txt is not None:
            txt = txt.mean(dim=0)

        for tid in range(self.task_num):
            weighted = 0.0
            active = 0.0
            ip = self._proto(self.image_sums, self.image_counts, tid)
            tp = self._proto(self.text_sums, self.text_counts, tid)
            if img is not None and ip is not None and self.image_weight > 0:
                weighted += self.image_weight * float(F.cosine_similarity(img, ip, dim=0))
                active += self.image_weight
            if txt is not None and tp is not None and self.text_weight > 0:
                weighted += self.text_weight * float(F.cosine_similarity(txt, tp, dim=0))
                active += self.text_weight
            if active > 0:
                scores[tid] = weighted / active
        return scores

    def mixture(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        logits = self.logits(image_feat, text_feat)
        # Align with base prototype routing: softmax(cos * logit_scale)
        mix = F.softmax(logits.float() * self.logit_scale, dim=-1)
        if self.confidence_threshold > 0:
            conf = float(mix.max())
            if conf < self.confidence_threshold:
                # flatten toward uniform when uncertain
                mix = 0.5 * mix + 0.5 / float(self.task_num)
                mix = mix / mix.sum().clamp_min(1e-8)
        return mix

    def state_dict(self) -> Dict[str, Any]:
        return {
            "type": "pras",
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "image_weight": self.image_weight,
            "text_weight": self.text_weight,
            "temperature": self.temperature,
            "logit_scale": self.logit_scale,
            "confidence_threshold": self.confidence_threshold,
            "normalize_features": self.normalize_features,
            "image_sums": self.image_sums.clone(),
            "text_sums": self.text_sums.clone(),
            "image_counts": self.image_counts.clone(),
            "text_counts": self.text_counts.clone(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        for name in (
            "image_sums",
            "text_sums",
            "image_counts",
            "text_counts",
        ):
            value = state.get(name)
            if isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(
                getattr(self, name).shape
            ):
                getattr(self, name).copy_(value)
        for name in (
            "image_weight",
            "text_weight",
            "temperature",
            "logit_scale",
            "confidence_threshold",
        ):
            if name in state:
                setattr(self, name, float(state[name]))

    def seed_from_anchors(
        self,
        image_anchors: Optional[List[torch.Tensor]],
        text_anchors: Optional[List[torch.Tensor]],
    ) -> int:
        """Seed running sums from existing NCM anchors (e.g. source purelora_state)."""
        seeded = 0
        for tid in range(self.task_num):
            if image_anchors is not None and tid < len(image_anchors):
                anchor = image_anchors[tid]
                if isinstance(anchor, torch.Tensor) and anchor.numel() > 0:
                    v = anchor.detach().float().reshape(-1)
                    if v.numel() == self.feature_dim:
                        self.image_sums[tid] = v
                        self.image_counts[tid] = 1
                        seeded += 1
            if text_anchors is not None and tid < len(text_anchors):
                anchor = text_anchors[tid]
                if isinstance(anchor, torch.Tensor) and anchor.numel() > 0:
                    v = anchor.detach().float().reshape(-1)
                    if v.numel() == self.feature_dim:
                        self.text_sums[tid] = v
                        self.text_counts[tid] = 1
        return seeded
