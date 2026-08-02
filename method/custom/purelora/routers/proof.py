"""PROOF-inspired expandable projections + fusion for task routing.

Strict class-/task-incremental protocol:
- fit_task(t) only uses current-task features (no replay of old buffers)
- freeze older task projections; shared fusion trains only on task 0
- seed current prototype before CE so logits are not stuck at -1000
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._utils import features_to_2d


class ProofRoutingClassifier(nn.Module):
    """
    Task-level adaptation of PROOF under strict CIL:
    frozen CLIP feats -> per-task projections (expandable) + shared fusion
    -> cosine to task prototypes -> logits.
    """

    def __init__(
        self,
        *,
        task_num: int,
        feature_dim: int,
        proj_dim: int = 256,
        normalize_features: bool = True,
        logit_scale: float = 40.0,
    ) -> None:
        super().__init__()
        self.task_num = int(task_num)
        self.feature_dim = int(feature_dim)
        self.proj_dim = max(1, int(proj_dim))
        self.normalize_features = bool(normalize_features)
        self.logit_scale = float(logit_scale)

        self.img_projs = nn.ModuleList(
            [
                nn.Linear(self.feature_dim, self.proj_dim, bias=False)
                for _ in range(self.task_num)
            ]
        )
        self.txt_projs = nn.ModuleList(
            [
                nn.Linear(self.feature_dim, self.proj_dim, bias=False)
                for _ in range(self.task_num)
            ]
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.proj_dim * 2, self.proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.proj_dim, self.proj_dim),
        )
        self.register_buffer(
            "img_prototypes",
            torch.zeros(self.task_num, self.proj_dim),
        )
        self.register_buffer(
            "txt_prototypes",
            torch.zeros(self.task_num, self.proj_dim),
        )
        self.register_buffer(
            "fused_prototypes",
            torch.zeros(self.task_num, self.proj_dim),
        )
        self.register_buffer(
            "counts",
            torch.zeros(self.task_num, dtype=torch.long),
        )
        # Only the *current* task buffer may be non-empty during CIL fit.
        self._feat_buffers: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self._seen_tasks = 0

    def _prep(self, features: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return features_to_2d(features, normalize=self.normalize_features)

    def update(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
        task_id: int,
    ) -> None:
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num:
            return
        img = self._prep(image_feat)
        txt = self._prep(text_feat)
        if img is None and txt is None:
            return
        if img is None:
            img = torch.zeros(txt.shape[0], self.feature_dim)
        if txt is None:
            txt = torch.zeros(img.shape[0], self.feature_dim)
        n = min(int(img.shape[0]), int(txt.shape[0]))
        self._feat_buffers.setdefault(tid, []).append(
            (img[:n].contiguous(), txt[:n].contiguous())
        )
        self.counts[tid] += n

    def _gather_task(
        self, tid: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        pairs = self._feat_buffers.get(tid, [])
        if not pairs:
            return None
        imgs = torch.cat([p[0] for p in pairs], dim=0)
        txts = torch.cat([p[1] for p in pairs], dim=0)
        return imgs, txts

    def _fuse_batch(
        self, img: torch.Tensor, txt: torch.Tensor, tid: int
    ) -> torch.Tensor:
        pi = F.normalize(self.img_projs[tid](img), dim=-1)
        pt = F.normalize(self.txt_projs[tid](txt), dim=-1)
        return F.normalize(self.fusion(torch.cat([pi, pt], dim=-1)), dim=-1)

    def _set_trainable(self, tid: int, *, freeze_old: bool) -> None:
        """Train only current-task projections; fusion only on task 0."""
        for i in range(self.task_num):
            train_i = (i == tid) if freeze_old else True
            for p in self.img_projs[i].parameters():
                p.requires_grad = train_i
            for p in self.txt_projs[i].parameters():
                p.requires_grad = train_i
        # Shared fusion: train once on task0, then freeze to avoid recency bias.
        train_fusion = (tid == 0) or (not freeze_old)
        for p in self.fusion.parameters():
            p.requires_grad = train_fusion

    @torch.no_grad()
    def _refresh_prototype_one(
        self,
        tid: int,
        device: str | torch.device,
        *,
        batch_size: int = 128,
    ) -> None:
        """Refresh prototypes for *one* task from its current buffer only."""
        gathered = self._gather_task(tid)
        if gathered is None:
            return
        imgs, txts = gathered
        n = int(imgs.shape[0])
        bs = max(1, min(int(batch_size), n))
        fused_all: List[torch.Tensor] = []
        img_all: List[torch.Tensor] = []
        txt_all: List[torch.Tensor] = []
        for s in range(0, n, bs):
            e = min(n, s + bs)
            img = imgs[s:e].to(device)
            txt = txts[s:e].to(device)
            fused_all.append(self._fuse_batch(img, txt, tid).detach())
            img_all.append(F.normalize(self.img_projs[tid](img), dim=-1).detach())
            txt_all.append(F.normalize(self.txt_projs[tid](txt), dim=-1).detach())
        self.fused_prototypes[tid] = F.normalize(
            torch.cat(fused_all, dim=0).mean(0), dim=-1
        )
        self.img_prototypes[tid] = F.normalize(
            torch.cat(img_all, dim=0).mean(0), dim=-1
        )
        self.txt_prototypes[tid] = F.normalize(
            torch.cat(txt_all, dim=0).mean(0), dim=-1
        )

    def _forward_logits(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        *,
        proto: Optional[torch.Tensor] = None,
        scale: Optional[float] = None,
        max_task: Optional[int] = None,
    ) -> torch.Tensor:
        """Return [B, T] logits = scale * cosine(fused_t, proto_t)."""
        if proto is None:
            proto = self.fused_prototypes
        proto = F.normalize(proto, dim=-1)
        scale_v = float(self.logit_scale if scale is None else scale)
        last = self.task_num - 1 if max_task is None else int(max_task)
        scores = []
        for tid in range(self.task_num):
            if tid > last or float(self.counts[tid]) <= 0 or proto[tid].abs().sum() <= 0:
                scores.append(
                    torch.full(
                        (img.shape[0],),
                        -1e3,
                        device=img.device,
                        dtype=img.dtype,
                    )
                )
                continue
            fused = self._fuse_batch(img, txt, tid)
            scores.append(
                scale_v
                * F.cosine_similarity(fused, proto[tid].unsqueeze(0), dim=-1)
            )
        return torch.stack(scores, dim=-1)

    def fit_task(
        self,
        task_id: int,
        *,
        steps: int = 800,
        lr: float = 2e-3,
        batch_size: int = 64,
        device: str | torch.device = "cpu",
        freeze_old: bool = True,
        proto_pull: float = 0.05,
        margin: float = 0.5,
        refresh_every: int = 40,
    ) -> Dict[str, float]:
        """Incremental fit on current task only; drop its buffer afterward (no replay)."""
        tid = int(task_id)
        gathered = self._gather_task(tid)
        if gathered is None:
            return {"loss": float("nan"), "n": 0.0, "mode": "cil", "seen": float(self._seen_tasks)}

        imgs, txts = gathered
        n = int(imgs.shape[0])
        self.to(device)
        self.train()
        self._set_trainable(tid, freeze_old=bool(freeze_old))

        # Seed current prototype BEFORE any CE (fixes zero-proto / loss≈1000 bug).
        self._refresh_prototype_one(tid, device, batch_size=batch_size)

        params = [p for p in self.parameters() if p.requires_grad]
        if not params:
            self._feat_buffers.pop(tid, None)
            self.cpu()
            self.eval()
            return {"loss": float("nan"), "n": float(n), "mode": "cil", "trainable": 0.0}

        opt = torch.optim.Adam(params, lr=float(lr))
        bs = max(1, min(int(batch_size), n))
        last_loss = 0.0
        refresh_every = max(1, int(refresh_every))
        max_task = tid  # only route among tasks seen so far (0..tid)
        margin_v = float(margin)

        for step in range(max(1, int(steps))):
            idx = torch.randint(0, n, (bs,))
            img = imgs[idx].to(device)
            txt = txts[idx].to(device)
            proto = self.fused_prototypes.detach()

            if tid == 0:
                # Single-task: no multi-class CE; pull features to current prototype.
                fused = self._fuse_batch(img, txt, 0)
                loss = 1.0 - F.cosine_similarity(
                    fused, proto[0].unsqueeze(0), dim=-1
                ).mean()
            else:
                target = torch.full((bs,), tid, dtype=torch.long, device=device)
                logits = self._forward_logits(
                    img, txt, proto=proto, max_task=max_task
                )
                loss = F.cross_entropy(logits, target)
                # Harder separation: push correct logit above runner-up by margin.
                if margin_v > 0:
                    correct = logits[:, tid]
                    rivals = logits.clone()
                    rivals[:, tid] = -1e4
                    runner_up = rivals[:, : max_task + 1].max(dim=-1).values
                    loss = loss + F.relu(margin_v - (correct - runner_up)).mean()
                if proto_pull > 0:
                    fused = self._fuse_batch(img, txt, tid)
                    loss = loss + float(proto_pull) * (
                        1.0
                        - F.cosine_similarity(
                            fused, proto[tid].unsqueeze(0), dim=-1
                        ).mean()
                    )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().cpu())

            if (step + 1) % refresh_every == 0:
                self._refresh_prototype_one(tid, device, batch_size=batch_size)

        self._refresh_prototype_one(tid, device, batch_size=batch_size)
        # Strict CIL: discard current-task raw features (no replay).
        self._feat_buffers.pop(tid, None)
        # Sanity: no other task buffers should remain.
        leaked = [k for k, v in self._feat_buffers.items() if v]
        if leaked:
            for k in leaked:
                self._feat_buffers.pop(k, None)

        self._seen_tasks = max(int(self._seen_tasks), tid + 1)
        self.cpu()
        self.eval()
        return {
            "loss": last_loss,
            "n": float(n),
            "mode": "cil",
            "seen": float(self._seen_tasks),
            "train_fusion": 1.0 if tid == 0 else 0.0,
            "freeze_old": 1.0 if freeze_old else 0.0,
            "logit_scale": float(self.logit_scale),
            "margin": margin_v,
        }

    def fit(
        self,
        *,
        steps: int = 300,
        lr: float = 1e-3,
        batch_size: int = 64,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> Dict[str, float]:
        """Sequential CIL fit over whatever task buffers are present (in order)."""
        infos = []
        for tid in range(self.task_num):
            if tid not in self._feat_buffers or not self._feat_buffers[tid]:
                continue
            infos.append(
                self.fit_task(
                    tid,
                    steps=steps,
                    lr=lr,
                    batch_size=batch_size,
                    device=device,
                    freeze_old=True,
                )
            )
        if not infos:
            return {"loss": float("nan"), "n": 0.0, "mode": "cil"}
        return {
            "loss": float(infos[-1].get("loss", float("nan"))),
            "n": float(sum(float(x.get("n", 0.0)) for x in infos)),
            "mode": "cil",
            "tasks_fit": float(len(infos)),
        }

    def finalize_task(self, task_id: int) -> None:
        if int(task_id) in self._feat_buffers and self._feat_buffers[int(task_id)]:
            self.fit_task(int(task_id))

    def finalize_all(self) -> None:
        self.fit()

    @torch.no_grad()
    def logits(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        img = self._prep(image_feat)
        txt = self._prep(text_feat)
        out = torch.full((self.task_num,), -1e9, dtype=torch.float32)
        if img is None and txt is None:
            return out
        if img is None:
            img = torch.zeros(1, self.feature_dim)
        if txt is None:
            txt = torch.zeros(1, self.feature_dim)
        img = img.mean(dim=0, keepdim=True)
        txt = txt.mean(dim=0, keepdim=True)
        self.eval()
        scores = self._forward_logits(img, txt)[0].float().cpu()
        for tid in range(self.task_num):
            if int(self.counts[tid]) > 0:
                out[tid] = scores[tid]
        return out

    def state_dict(self) -> Dict[str, Any]:  # type: ignore[override]
        return {
            "type": "proof",
            "training_mode": "cil_incremental",
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "proj_dim": self.proj_dim,
            "normalize_features": self.normalize_features,
            "logit_scale": self.logit_scale,
            "seen_tasks": int(self._seen_tasks),
            "counts": self.counts.detach().cpu().clone(),
            "img_prototypes": self.img_prototypes.detach().cpu().clone(),
            "txt_prototypes": self.txt_prototypes.detach().cpu().clone(),
            "fused_prototypes": self.fused_prototypes.detach().cpu().clone(),
            "module": super().state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any], strict: bool = True):  # type: ignore[override]
        if not isinstance(state, dict):
            return
        counts = state.get("counts")
        if isinstance(counts, torch.Tensor):
            n = min(int(counts.numel()), self.task_num)
            self.counts[:n] = counts[:n].to(dtype=self.counts.dtype)
        for name in ("img_prototypes", "txt_prototypes", "fused_prototypes"):
            value = state.get(name)
            buf = getattr(self, name)
            if isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(buf.shape):
                buf.copy_(value)
        if "logit_scale" in state:
            self.logit_scale = float(state["logit_scale"])
        if "seen_tasks" in state:
            self._seen_tasks = int(state["seen_tasks"])
        module = state.get("module")
        if isinstance(module, dict):
            super().load_state_dict(module, strict=False)
        self._feat_buffers = {}
