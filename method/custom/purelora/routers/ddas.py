"""DDAS-style per-task autoencoders for PureLoRA routing."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._utils import features_to_2d


class _TaskAutoEncoder(nn.Module):
    def __init__(self, feature_dim: int, code_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, code_dim),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Linear(code_dim, feature_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(value))


class DDASRoutingClassifier:
    """One autoencoder per task; routing logits are negative reconstruction MSE."""

    def __init__(
        self,
        *,
        task_num: int,
        feature_dim: int,
        code_dim: int = 128,
        normalize_features: bool = True,
        use_text: bool = False,
        score_scale: float = 1e5,
        recon_margin: float = 0.0,
    ) -> None:
        self.task_num = int(task_num)
        self.feature_dim = int(feature_dim)
        self.code_dim = max(1, int(code_dim))
        self.normalize_features = bool(normalize_features)
        self.use_text = bool(use_text)
        self.score_scale = float(score_scale)
        self.recon_margin = float(recon_margin)
        self.aes = nn.ModuleList(
            [_TaskAutoEncoder(self.feature_dim, self.code_dim) for _ in range(self.task_num)]
        )
        self.counts = torch.zeros(self.task_num, dtype=torch.long)
        self.register_err_mean = torch.zeros(self.task_num)
        self.register_err_std = torch.ones(self.task_num)
        self._buffers: Dict[int, List[torch.Tensor]] = {}

    def _prep(self, features: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return features_to_2d(features, normalize=self.normalize_features)

    def update(self, features: Optional[torch.Tensor], task_id: int) -> None:
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num:
            return
        x = self._prep(features)
        if x is None:
            return
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"DDAS expected feature dim {self.feature_dim}, got {x.shape[-1]}"
            )
        self._buffers.setdefault(tid, []).append(x.contiguous())
        self.counts[tid] += int(x.shape[0])

    @staticmethod
    def _recon_neg_mse(ae: _TaskAutoEncoder, batch: torch.Tensor) -> torch.Tensor:
        ae.eval()
        with torch.no_grad():
            recon = ae(batch)
            mse = ((recon - batch) ** 2).mean(dim=-1)
        return -mse

    def _calibrate_task(
        self,
        tid: int,
        data: torch.Tensor,
        ae: _TaskAutoEncoder,
        *,
        device: str | torch.device,
        batch_size: int,
    ) -> None:
        n = int(data.shape[0])
        bs = max(1, min(int(batch_size), n))
        scores: List[torch.Tensor] = []
        ae = ae.to(device)
        for s in range(0, n, bs):
            batch = data[s : s + bs].to(device)
            scores.append(self._recon_neg_mse(ae, batch).cpu())
        prec = torch.cat(scores, dim=0)
        self.register_err_mean[tid] = float(prec.mean())
        self.register_err_std[tid] = float(prec.std().clamp_min(1e-4))
        self.aes[tid] = ae.cpu()

    def fit_task(
        self,
        task_id: int,
        *,
        steps: int = 400,
        lr: float = 1e-3,
        batch_size: int = 64,
        device: str | torch.device = "cpu",
        freeze_old: bool = True,
        recon_margin: float | None = None,
    ) -> Dict[str, float]:
        tid = int(task_id)
        chunks = self._buffers.get(tid, [])
        if not chunks:
            return {"loss": float("nan"), "n": 0.0}
        data = torch.cat(chunks, dim=0)
        ae = self.aes[tid].to(device)
        if freeze_old:
            for i in range(self.task_num):
                train_i = i == tid
                for p in self.aes[i].parameters():
                    p.requires_grad = train_i
        ae.train()
        opt = torch.optim.Adam(ae.parameters(), lr=float(lr), weight_decay=1e-4)
        n = int(data.shape[0])
        bs = max(1, min(int(batch_size), n))
        margin_v = float(self.recon_margin if recon_margin is None else recon_margin)
        last_loss = 0.0
        for _ in range(max(1, int(steps))):
            idx = torch.randint(0, n, (bs,))
            batch = data[idx].to(device)
            recon = ae(batch)
            mse_self = F.mse_loss(recon, batch)
            loss = mse_self
            if margin_v > 0:
                best_other: Optional[torch.Tensor] = None
                for i in range(self.task_num):
                    if i == tid or int(self.counts[i]) <= 0:
                        continue
                    other_ae = self.aes[i].to(device)
                    other_ae.eval()
                    with torch.no_grad():
                        other_mse = F.mse_loss(other_ae(batch), batch)
                    if best_other is None or other_mse < best_other:
                        best_other = other_mse
                if best_other is not None:
                    loss = loss + F.relu(mse_self - best_other + margin_v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().cpu())

        self._calibrate_task(tid, data, ae, device=device, batch_size=bs)
        self._buffers.pop(tid, None)
        return {
            "loss": last_loss,
            "n": float(n),
            "err_mean": float(self.register_err_mean[tid]),
            "err_std": float(self.register_err_std[tid]),
        }

    def finalize_task(self, task_id: int) -> None:
        if int(task_id) in self._buffers and self._buffers[int(task_id)]:
            self.fit_task(int(task_id))

    def finalize_all(self) -> None:
        for tid in range(self.task_num):
            self.finalize_task(tid)

    @torch.no_grad()
    def logits(self, features: Optional[torch.Tensor]) -> torch.Tensor:
        x = self._prep(features)
        out = torch.full((self.task_num,), -1e9, dtype=torch.float32)
        if x is None:
            return out
        x = x.mean(dim=0, keepdim=True)
        for tid in range(self.task_num):
            if int(self.counts[tid]) <= 0:
                continue
            ae = self.aes[tid]
            # Raw -MSE only: per-task z-score blows up when train err_std ~ 1e-4.
            out[tid] = float(self._recon_neg_mse(ae, x).item()) * self.score_scale
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "type": "ddas",
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "code_dim": self.code_dim,
            "normalize_features": self.normalize_features,
            "use_text": self.use_text,
            "score_scale": self.score_scale,
            "counts": self.counts.clone(),
            "err_mean": self.register_err_mean.clone(),
            "err_std": self.register_err_std.clone(),
            "aes": {index: self.aes[index].state_dict() for index in range(self.task_num)},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        counts = state.get("counts")
        if isinstance(counts, torch.Tensor):
            count = min(int(counts.numel()), self.task_num)
            self.counts[:count] = counts[:count].long()
        for source, target in (("err_mean", "register_err_mean"), ("err_std", "register_err_std")):
            value = state.get(source)
            buffer = getattr(self, target)
            if isinstance(value, torch.Tensor):
                count = min(int(value.numel()), int(buffer.numel()))
                buffer[:count] = value[:count].float()
        autoencoders = state.get("aes")
        if isinstance(autoencoders, dict):
            for key, value in autoencoders.items():
                task_id = int(key)
                if 0 <= task_id < self.task_num and isinstance(value, dict):
                    if "decoder.0.weight" in value and "decoder.weight" not in value:
                        value = dict(value)
                        value["decoder.weight"] = value.pop("decoder.0.weight")
                        value["decoder.bias"] = value.pop("decoder.0.bias")
                    self.aes[task_id].load_state_dict(value)
        if "score_scale" in state:
            self.score_scale = float(state["score_scale"])
        self._buffers = {}
