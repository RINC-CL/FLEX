"""TPPT-inspired textual prototype anchors + per-task visual offsets."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._utils import features_to_2d


class TPPTRoutingClassifier(nn.Module):
    """
    Task-level TPPT (strict CIL):
    - frozen task text prototypes (accumulated per task)
    - per-task visual offset vectors (no shared MLP across tasks)
    - logits = scale * cos(normalize(img + offset_t), text_proto_t)
    """

    def __init__(
        self,
        *,
        task_num: int,
        feature_dim: int,
        prompt_dim: int | None = None,
        normalize_features: bool = True,
        logit_scale: float = 20.0,
    ) -> None:
        super().__init__()
        self.task_num = int(task_num)
        self.feature_dim = int(feature_dim)
        self.prompt_dim = int(prompt_dim or feature_dim)
        self.normalize_features = bool(normalize_features)
        self.logit_scale = float(logit_scale)

        self.visual_offsets = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(self.feature_dim))
                for _ in range(self.task_num)
            ]
        )
        self.register_buffer(
            "text_prototypes",
            torch.zeros(self.task_num, self.feature_dim),
        )
        self.register_buffer(
            "text_counts",
            torch.zeros(self.task_num, dtype=torch.long),
        )
        self.register_buffer(
            "image_counts",
            torch.zeros(self.task_num, dtype=torch.long),
        )
        self._img_buffers: Dict[int, List[torch.Tensor]] = {}
        self._txt_buffers: Dict[int, List[torch.Tensor]] = {}

    def _prep(self, features: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return features_to_2d(features, normalize=self.normalize_features)

    def update_text(self, features: Optional[torch.Tensor], task_id: int) -> None:
        tid = int(task_id)
        x = self._prep(features)
        if x is None or tid < 0 or tid >= self.task_num:
            return
        self._txt_buffers.setdefault(tid, []).append(x.contiguous())
        self.text_counts[tid] += int(x.shape[0])

    def update_image(self, features: Optional[torch.Tensor], task_id: int) -> None:
        tid = int(task_id)
        x = self._prep(features)
        if x is None or tid < 0 or tid >= self.task_num:
            return
        self._img_buffers.setdefault(tid, []).append(x.contiguous())
        self.image_counts[tid] += int(x.shape[0])

    def set_task_text_prototype(self, task_id: int, proto: torch.Tensor) -> None:
        tid = int(task_id)
        p = proto.detach().float().reshape(-1)
        if p.numel() != self.feature_dim:
            raise ValueError("TPPT text prototype dim mismatch")
        if self.normalize_features:
            p = F.normalize(p, dim=-1, eps=1e-8)
        self.text_prototypes[tid] = p
        self.text_counts[tid] = max(int(self.text_counts[tid]), 1)

    def _forward_logits(
        self,
        img: torch.Tensor,
        *,
        seen: List[int],
    ) -> torch.Tensor:
        """Differentiable logits for seen tasks only, shape [batch, len(seen)]."""
        cols = []
        for tid in seen:
            prompted = img + self.visual_offsets[tid].unsqueeze(0)
            if self.normalize_features:
                prompted = F.normalize(prompted, dim=-1, eps=1e-8)
            proto = self.text_prototypes[tid]
            if self.normalize_features:
                proto = F.normalize(proto, dim=-1, eps=1e-8)
            cols.append(self.logit_scale * (prompted * proto.unsqueeze(0)).sum(dim=-1))
        return torch.stack(cols, dim=-1)

    def _task_logits(
        self,
        img: torch.Tensor,
        *,
        seen: List[int],
        device: torch.device,
    ) -> torch.Tensor:
        out = torch.full((self.task_num,), -1e9, dtype=torch.float32, device=device)
        if not seen:
            return out.cpu()
        scores = self._forward_logits(img.to(device), seen=seen)
        for local_idx, tid in enumerate(seen):
            out[tid] = scores[0, local_idx]
        return out.cpu()

    def fit_task(
        self,
        task_id: int,
        *,
        steps: int = 400,
        lr: float = 1e-3,
        batch_size: int = 64,
        device: str | torch.device = "cpu",
    ) -> Dict[str, float]:
        """Strict CIL: fit text proto for task t, train offset[t] on task t only."""
        tid = int(task_id)
        txt_chunks = self._txt_buffers.get(tid, [])
        if txt_chunks:
            proto = torch.cat(txt_chunks, dim=0).mean(dim=0)
            if self.normalize_features:
                proto = F.normalize(proto, dim=-1, eps=1e-8)
            self.text_prototypes[tid] = proto
            self.text_counts[tid] = max(int(self.text_counts[tid]), 1)
        self._txt_buffers.pop(tid, None)

        img_chunks = self._img_buffers.get(tid, [])
        self._img_buffers.pop(tid, None)
        if not img_chunks:
            return {"loss": float("nan"), "n": 0.0, "mode": "cil"}

        data = torch.cat(img_chunks, dim=0)
        n = int(data.shape[0])
        seen = [
            i
            for i in range(tid + 1)
            if int(self.text_counts[i]) > 0
            and float(self.text_prototypes[i].abs().sum()) > 0
        ]
        if not seen:
            return {"loss": float("nan"), "n": float(n), "mode": "cil"}

        self.to(device)
        self.train()
        for i, p in enumerate(self.visual_offsets):
            p.requires_grad = i == tid
        opt = torch.optim.Adam([self.visual_offsets[tid]], lr=float(lr), weight_decay=1e-3)
        label_map = {task: idx for idx, task in enumerate(seen)}
        bs = max(1, min(int(batch_size), n))
        last_loss = 0.0
        for _ in range(max(1, int(steps))):
            idx = torch.randint(0, n, (bs,))
            batch = data[idx].to(device)
            target = torch.tensor(
                [label_map[tid] for _ in range(bs)],
                dtype=torch.long,
                device=device,
            )
            logits = self._forward_logits(batch, seen=seen)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                self.visual_offsets[tid].clamp_(-0.5, 0.5)
            last_loss = float(loss.detach().cpu())
        self.cpu()
        self.eval()
        return {
            "loss": last_loss,
            "n": float(n),
            "mode": "cil",
            "seen": float(len(seen)),
        }

    def fit(
        self,
        *,
        steps: int = 400,
        lr: float = 1e-3,
        batch_size: int = 64,
        device: str | torch.device = "cpu",
    ) -> Dict[str, float]:
        for tid in range(self.task_num):
            chunks = self._txt_buffers.get(tid, [])
            if chunks:
                proto = torch.cat(chunks, dim=0).mean(dim=0)
                if self.normalize_features:
                    proto = F.normalize(proto, dim=-1, eps=1e-8)
                self.text_prototypes[tid] = proto

        imgs: List[torch.Tensor] = []
        labels: List[torch.Tensor] = []
        for tid in range(self.task_num):
            chunks = self._img_buffers.get(tid, [])
            if not chunks or int(self.text_counts[tid]) <= 0:
                continue
            x = torch.cat(chunks, dim=0)
            imgs.append(x)
            labels.append(torch.full((x.shape[0],), tid, dtype=torch.long))
        if not imgs:
            return {"loss": float("nan"), "n": 0.0}

        data = torch.cat(imgs, dim=0)
        y = torch.cat(labels, dim=0)
        n = int(data.shape[0])
        self.to(device)
        self.train()
        for p in self.visual_offsets.parameters():
            p.requires_grad = True
        opt = torch.optim.Adam(self.visual_offsets.parameters(), lr=float(lr))
        seen = [
            i
            for i in range(self.task_num)
            if int(self.text_counts[i]) > 0
            and float(self.text_prototypes[i].abs().sum()) > 0
        ]
        label_map = {task: idx for idx, task in enumerate(seen)}
        bs = max(1, min(int(batch_size), n))
        last_loss = 0.0
        for _ in range(max(1, int(steps))):
            idx = torch.randint(0, n, (bs,))
            batch = data[idx].to(device)
            target = torch.tensor(
                [label_map[int(y[i])] for i in idx],
                dtype=torch.long,
                device=device,
            )
            logits = self._forward_logits(batch, seen=seen)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().cpu())
        self.cpu()
        self._img_buffers = {}
        self._txt_buffers = {}
        return {"loss": last_loss, "n": float(n)}

    def finalize_task(self, task_id: int) -> None:
        if (
            int(task_id) in self._img_buffers
            and self._img_buffers[int(task_id)]
        ) or (
            int(task_id) in self._txt_buffers
            and self._txt_buffers[int(task_id)]
        ):
            self.fit_task(int(task_id))

    def finalize_all(self) -> None:
        for tid in range(self.task_num):
            self.finalize_task(tid)

    @torch.no_grad()
    def logits(self, image_feat: Optional[torch.Tensor]) -> torch.Tensor:
        out = torch.full((self.task_num,), -1e9, dtype=torch.float32)
        img = self._prep(image_feat)
        if img is None:
            return out
        img = img.mean(dim=0, keepdim=True)
        self.eval()
        seen = [
            i
            for i in range(self.task_num)
            if int(self.text_counts[i]) > 0
            and float(self.text_prototypes[i].abs().sum()) > 0
        ]
        if not seen:
            return out
        scores = self._forward_logits(img, seen=seen)[0]
        for local_idx, tid in enumerate(seen):
            out[tid] = float(scores[local_idx])
        return out

    def mixture(self, image_feat: Optional[torch.Tensor]) -> torch.Tensor:
        """Align with NCM/PRAS: softmax(cosine_logits * logit_scale)."""
        logits = self.logits(image_feat).float()
        valid = logits > -1e8
        if not bool(valid.any()):
            return torch.zeros(self.task_num)
        masked = logits.clone()
        masked[~valid] = -torch.inf
        return F.softmax(masked * self.logit_scale, dim=-1)

    def state_dict(self) -> Dict[str, Any]:  # type: ignore[override]
        return {
            "type": "tppt",
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "prompt_dim": self.prompt_dim,
            "normalize_features": self.normalize_features,
            "logit_scale": self.logit_scale,
            "text_prototypes": self.text_prototypes.detach().cpu().clone(),
            "text_counts": self.text_counts.detach().cpu().clone(),
            "image_counts": self.image_counts.detach().cpu().clone(),
            "visual_offsets": torch.stack(
                [p.detach().cpu() for p in self.visual_offsets],
                dim=0,
            ),
        }

    def load_state_dict(self, state: Dict[str, Any], strict: bool = True):  # type: ignore[override]
        if not isinstance(state, dict):
            return
        for name in (
            "text_prototypes",
            "text_counts",
            "image_counts",
        ):
            value = state.get(name)
            buf = getattr(self, name)
            if isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(
                buf.shape
            ):
                buf.copy_(value)
        offsets = state.get("visual_offsets")
        if isinstance(offsets, torch.Tensor) and offsets.shape == (
            self.task_num,
            self.feature_dim,
        ):
            for tid in range(self.task_num):
                self.visual_offsets[tid].data.copy_(offsets[tid])
        if "logit_scale" in state:
            self.logit_scale = float(state["logit_scale"])
        # Backward compat: old checkpoints stored shared visual_prompt under "module".
        module = state.get("module")
        if isinstance(module, dict) and "visual_offsets" not in state:
            legacy = module.get("visual_prompt.0.weight")
            if isinstance(legacy, torch.Tensor):
                pass
        self._img_buffers = {}
        self._txt_buffers = {}
