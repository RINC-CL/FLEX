"""LLaVA-CMoE-style Probabilistic Task Locator (VAE) for PureLoRA stage-1."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._utils import features_to_2d


class _TaskVAE(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int) -> None:
        super().__init__()
        hidden = max(latent_dim * 2, feature_dim // 2)
        self.enc = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(inplace=True),
        )
        self.mu = nn.Linear(hidden, latent_dim)
        self.logvar = nn.Linear(hidden, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, feature_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def reparam(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(x)
        return self.dec(mu)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        recon = self.dec(z)
        return recon, mu, logvar


class PTLRoutingClassifier:
    """Per-task VAE on concat(image, text); logits from z-scored -recon error."""

    def __init__(
        self,
        *,
        task_num: int,
        feature_dim: int,
        latent_dim: int = 64,
        normalize_features: bool = True,
        kl_weight: float = 0.01,
        score_scale: float = 1e5,
        recon_margin: float = 0.01,
    ) -> None:
        self.task_num = int(task_num)
        self.feature_dim = int(feature_dim)  # concat dim expected
        self.latent_dim = max(1, int(latent_dim))
        self.normalize_features = bool(normalize_features)
        self.kl_weight = float(kl_weight)
        self.score_scale = float(score_scale)
        self.recon_margin = float(recon_margin)
        self.vaes = nn.ModuleList(
            [_TaskVAE(self.feature_dim, self.latent_dim) for _ in range(self.task_num)]
        )
        self.counts = torch.zeros(self.task_num, dtype=torch.long)
        self.register_prec_mean = torch.zeros(self.task_num)
        self.register_prec_std = torch.ones(self.task_num)
        self._buffers: Dict[int, List[torch.Tensor]] = {}

    def _prep(self, features: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return features_to_2d(features, normalize=self.normalize_features)

    def update(self, features: Optional[torch.Tensor], task_id: int) -> None:
        tid = int(task_id)
        x = self._prep(features)
        if x is None or tid < 0 or tid >= self.task_num:
            return
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"PTL expected feature dim {self.feature_dim}, got {x.shape[-1]}"
            )
        self._buffers.setdefault(tid, []).append(x.contiguous())
        self.counts[tid] += int(x.shape[0])

    @staticmethod
    def _neg_mse(recon: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        return -((recon - batch) ** 2).mean(dim=-1)

    def fit_task(
        self,
        task_id: int,
        *,
        steps: int = 300,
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
        n = int(data.shape[0])
        vae = self.vaes[tid].to(device)
        if freeze_old:
            for i in range(self.task_num):
                train_i = i == tid
                for p in self.vaes[i].parameters():
                    p.requires_grad = train_i
        vae.train()
        opt = torch.optim.Adam(vae.parameters(), lr=float(lr))
        bs = max(1, min(int(batch_size), n))
        margin_v = float(self.recon_margin if recon_margin is None else recon_margin)
        last_loss = 0.0
        for _ in range(max(1, int(steps))):
            idx = torch.randint(0, n, (bs,))
            batch = data[idx].to(device)
            recon, mu, logvar = vae(batch)
            recon_loss = F.mse_loss(recon, batch)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + self.kl_weight * kl
            if margin_v > 0:
                best_other: Optional[torch.Tensor] = None
                for i in range(self.task_num):
                    if i == tid or int(self.counts[i]) <= 0:
                        continue
                    other_vae = self.vaes[i].to(device)
                    other_vae.eval()
                    with torch.no_grad():
                        other_recon = other_vae.decode_deterministic(batch)
                        other_mse = F.mse_loss(other_recon, batch)
                    if best_other is None or other_mse < best_other:
                        best_other = other_mse
                if best_other is not None:
                    loss = loss + F.relu(recon_loss - best_other + margin_v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().cpu())

        vae.eval()
        with torch.no_grad():
            errs = []
            for s in range(0, n, bs):
                batch = data[s : s + bs].to(device)
                recon = vae.decode_deterministic(batch)
                mse = self._neg_mse(recon, batch)
                errs.append(mse.cpu())
            prec = torch.cat(errs, dim=0)
            self.register_prec_mean[tid] = float(prec.mean())
            self.register_prec_std[tid] = float(prec.std().clamp_min(1e-4))

        self.vaes[tid] = vae.cpu()
        self._buffers.pop(tid, None)
        return {"loss": last_loss, "n": float(n)}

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
            vae = self.vaes[tid]
            vae.eval()
            recon = vae.decode_deterministic(x)
            out[tid] = float(self._neg_mse(recon, x).item()) * self.score_scale
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "type": "ptl",
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "latent_dim": self.latent_dim,
            "normalize_features": self.normalize_features,
            "kl_weight": self.kl_weight,
            "score_scale": self.score_scale,
            "counts": self.counts.clone(),
            "prec_mean": self.register_prec_mean.clone(),
            "prec_std": self.register_prec_std.clone(),
            "vaes": {i: self.vaes[i].state_dict() for i in range(self.task_num)},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        counts = state.get("counts")
        if isinstance(counts, torch.Tensor):
            n = min(int(counts.numel()), self.task_num)
            self.counts[:n] = counts[:n].to(dtype=torch.long)
        for name, attr in (
            ("prec_mean", "register_prec_mean"),
            ("prec_std", "register_prec_std"),
        ):
            value = state.get(name)
            buf = getattr(self, attr)
            if isinstance(value, torch.Tensor):
                n = min(int(value.numel()), int(buf.numel()))
                buf[:n] = value[:n].float()
        vaes = state.get("vaes")
        if isinstance(vaes, dict):
            for k, v in vaes.items():
                tid = int(k)
                if 0 <= tid < self.task_num and isinstance(v, dict):
                    self.vaes[tid].load_state_dict(v)
        if "score_scale" in state:
            self.score_scale = float(state["score_scale"])
        self._buffers = {}
