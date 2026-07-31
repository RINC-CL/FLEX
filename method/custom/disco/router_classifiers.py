from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _features_to_cpu(features: Optional[torch.Tensor], *, normalize: bool) -> Optional[torch.Tensor]:
    if features is None:
        return None
    x = features.detach().to(device="cpu", dtype=torch.float32)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if x.numel() == 0:
        return None
    if normalize:
        x = F.normalize(x, dim=1, eps=1e-8)
    return x.contiguous()


def _l2_normalize_np(x: np.ndarray, *, axis: Optional[int] = None) -> np.ndarray:
    values = np.asarray(x, dtype=np.float32)
    if axis is None:
        denom = float(np.linalg.norm(values))
        if denom <= 1e-8:
            return values.astype(np.float32, copy=True)
        return (values / denom).astype(np.float32, copy=True)
    denom = np.linalg.norm(values, axis=axis, keepdims=True)
    return (values / np.maximum(denom, 1e-8)).astype(np.float32, copy=True)


def _cosine_distance_np(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - float(np.dot(_l2_normalize_np(a), _l2_normalize_np(b)))


@dataclass
class _HCSOINNNode:
    center: np.ndarray
    center_raw: np.ndarray
    count: int


class HCSOINNRoutingClassifier:
    """HC-SOINN topology classifier for task/expert routing.

    Each continual-learning task is treated as one class.  Features are first
    compressed into Kinit hierarchical clusters, then optionally refined with
    the lightweight SOINN graph maintenance used in the reference coda-prompt
    implementation.  Inference combines a global NCM distance with the nearest
    local node distance.
    """

    def __init__(
        self,
        *,
        task_num: int,
        feature_dim: int,
        max_prototypes_per_class: int = 300,
        alpha: float = 0.5,
        max_samples_per_task: int = 10000,
        agglomerative_limit: int = 4000,
        microclusters: int = 3000,
        linkage_method: str = "average",
        distance_metric: str = "cosine",
        use_soinn_refinement: bool = True,
        soinn_ad: int = 20,
        soinn_lam: int = 20,
        soinn_threshold_scale: float = 0.5,
        soinn_max_iter: int = 1,
        soinn_max_degree_for_removal: int = 1,
        normalize_features: bool = False,
        seed: int = 20260713,
    ) -> None:
        self.task_num = int(task_num)
        self.feature_dim = int(feature_dim)
        self.max_prototypes_per_class = max(1, int(max_prototypes_per_class))
        self.alpha = float(alpha)
        self.max_samples_per_task = max(
            self.max_prototypes_per_class,
            int(max_samples_per_task),
        )
        self.agglomerative_limit = max(
            self.max_prototypes_per_class,
            int(agglomerative_limit),
        )
        self.microclusters = max(
            self.max_prototypes_per_class,
            int(microclusters),
        )
        self.linkage_method = str(linkage_method or "average")
        self.distance_metric = str(distance_metric or "cosine")
        self.use_soinn_refinement = bool(use_soinn_refinement)
        self.soinn_ad = int(soinn_ad)
        self.soinn_lam = int(soinn_lam)
        self.soinn_threshold_scale = float(soinn_threshold_scale)
        self.soinn_max_iter = max(0, int(soinn_max_iter))
        self.soinn_max_degree_for_removal = int(soinn_max_degree_for_removal)
        self.normalize_features = bool(normalize_features)
        self.seed = int(seed)

        self.counts = torch.zeros(self.task_num, dtype=torch.long)
        self._sums: Dict[int, torch.Tensor] = {}
        self._buffers: Dict[int, List[torch.Tensor]] = {}
        self._means_raw: Dict[int, torch.Tensor] = {}
        self._means_norm: Dict[int, torch.Tensor] = {}
        self._prototypes_raw: Dict[int, torch.Tensor] = {}
        self._prototypes_norm: Dict[int, torch.Tensor] = {}
        self._prototype_counts: Dict[int, torch.Tensor] = {}
        self._edges: Dict[int, Dict[int, List[int]]] = {}

    def update(self, features: Optional[torch.Tensor], task_id: int) -> None:
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num:
            return
        x = _features_to_cpu(features, normalize=self.normalize_features)
        if x is None:
            return
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"HC-SOINN expected feature dim {self.feature_dim}, got {x.shape[-1]}"
            )
        if tid not in self._sums:
            self._sums[tid] = torch.zeros(self.feature_dim, dtype=torch.float32)
        self._sums[tid] += x.sum(dim=0)
        self.counts[tid] += int(x.shape[0])
        self._means_raw[tid] = (self._sums[tid] / max(int(self.counts[tid]), 1)).contiguous()
        self._means_norm[tid] = F.normalize(
            self._means_raw[tid].unsqueeze(0), dim=1, eps=1e-8
        ).squeeze(0).contiguous()

        stored = sum(int(v.shape[0]) for v in self._buffers.get(tid, []))
        remaining = int(self.max_samples_per_task) - stored
        if remaining <= 0:
            return
        if int(x.shape[0]) > remaining:
            x = x[:remaining]
        self._buffers.setdefault(tid, []).append(x.contiguous())

    def finalize_task(self, task_id: int) -> None:
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num:
            return
        chunks = self._buffers.pop(tid, None)
        if not chunks and tid in self._prototypes_raw:
            return
        if chunks:
            feats = torch.cat(chunks, dim=0)
            if tid in self._prototypes_raw and self._prototypes_raw[tid].numel() > 0:
                feats = torch.cat([feats, self._prototypes_raw[tid]], dim=0)
        elif tid in self._prototypes_raw:
            feats = self._prototypes_raw[tid]
        else:
            return
        if feats.numel() == 0:
            return

        nodes, edges = self._compress_features(feats)
        if not nodes:
            return
        proto_raw = torch.from_numpy(
            np.stack([n.center_raw for n in nodes], axis=0).astype(np.float32, copy=False)
        )
        proto_norm = torch.from_numpy(
            np.stack([n.center for n in nodes], axis=0).astype(np.float32, copy=False)
        )
        proto_counts = torch.tensor([int(n.count) for n in nodes], dtype=torch.long)
        self._prototypes_raw[tid] = proto_raw.contiguous()
        self._prototypes_norm[tid] = proto_norm.contiguous()
        self._prototype_counts[tid] = proto_counts.contiguous()
        self._edges[tid] = {
            int(k): sorted(int(vv) for vv in v)
            for k, v in edges.items()
        }

    def finalize_all(self) -> None:
        for tid in range(self.task_num):
            self.finalize_task(tid)

    def _compress_features(
        self,
        features: torch.Tensor,
    ) -> Tuple[List[_HCSOINNNode], Dict[int, List[int]]]:
        feats_raw = features.detach().cpu().to(dtype=torch.float32).numpy()
        if feats_raw.ndim == 1:
            feats_raw = feats_raw.reshape(1, -1)
        if feats_raw.shape[0] == 0:
            return [], {}
        feats_norm = _l2_normalize_np(feats_raw, axis=1)
        kinit = min(self.max_prototypes_per_class, int(feats_norm.shape[0]))
        nodes = self._hierarchical_nodes(feats_raw, feats_norm, kinit)
        edges: Dict[int, List[int]] = {}
        if self.use_soinn_refinement and len(nodes) > 1 and self.soinn_max_iter > 0:
            nodes, edges = self._soinn_refine(nodes)
        else:
            edges = self._nearest_neighbor_edges([n.center for n in nodes])
        return nodes, edges

    def _hierarchical_nodes(
        self,
        feats_raw: np.ndarray,
        feats_norm: np.ndarray,
        target_k: int,
    ) -> List[_HCSOINNNode]:
        n = int(feats_norm.shape[0])
        if n <= target_k:
            return [
                _HCSOINNNode(
                    center=feats_norm[i].astype(np.float32, copy=True),
                    center_raw=feats_raw[i].astype(np.float32, copy=True),
                    count=1,
                )
                for i in range(n)
            ]

        try:
            if n <= int(self.agglomerative_limit):
                labels = self._agglomerative_labels(feats_norm, target_k)
                return self._nodes_from_labels(feats_raw, labels, target_k)

            from sklearn.cluster import MiniBatchKMeans

            micro_k = min(n, max(target_k, int(self.microclusters)))
            km = MiniBatchKMeans(
                n_clusters=micro_k,
                batch_size=min(2048, n),
                n_init=3,
                random_state=self.seed,
                reassignment_ratio=0.0,
            )
            micro_labels = np.asarray(km.fit_predict(feats_norm), dtype=np.int64)
            raw_nodes = self._nodes_from_labels(feats_raw, micro_labels, micro_k)
            if len(raw_nodes) <= target_k:
                return raw_nodes

            micro_norm = np.stack([node.center for node in raw_nodes], axis=0)
            labels = self._agglomerative_labels(micro_norm, target_k)
            out: List[_HCSOINNNode] = []
            for cid in range(int(labels.max()) + 1):
                mask = labels == cid
                if not np.any(mask):
                    continue
                members = [raw_nodes[i] for i in np.nonzero(mask)[0].tolist()]
                total = max(sum(int(m.count) for m in members), 1)
                raw = sum(m.center_raw * float(m.count) for m in members) / float(total)
                out.append(_HCSOINNNode(center=_l2_normalize_np(raw), center_raw=raw, count=total))
            return out or raw_nodes[:target_k]
        except Exception:
            step = max(1, math.floor(n / max(target_k, 1)))
            idx = np.arange(0, n, step, dtype=np.int64)[:target_k]
            return [
                _HCSOINNNode(
                    center=feats_norm[i].astype(np.float32, copy=True),
                    center_raw=feats_raw[i].astype(np.float32, copy=True),
                    count=1,
                )
                for i in idx.tolist()
            ]

    def _agglomerative_labels(self, x_np: np.ndarray, n_clusters: int) -> np.ndarray:
        from sklearn.cluster import AgglomerativeClustering

        try:
            clusterer = AgglomerativeClustering(
                n_clusters=int(n_clusters),
                metric=self.distance_metric,
                linkage=self.linkage_method,
            )
        except TypeError:
            clusterer = AgglomerativeClustering(
                n_clusters=int(n_clusters),
                affinity=self.distance_metric,
                linkage=self.linkage_method,
            )
        return np.asarray(clusterer.fit_predict(x_np), dtype=np.int64)

    @staticmethod
    def _nodes_from_labels(
        feats_raw: np.ndarray,
        labels: np.ndarray,
        k: int,
    ) -> List[_HCSOINNNode]:
        out: List[_HCSOINNNode] = []
        labels = np.asarray(labels, dtype=np.int64)
        for cid in range(int(k)):
            mask = labels == cid
            if not np.any(mask):
                continue
            raw = feats_raw[mask].mean(axis=0).astype(np.float32, copy=False)
            out.append(
                _HCSOINNNode(
                    center=_l2_normalize_np(raw),
                    center_raw=raw.astype(np.float32, copy=True),
                    count=int(mask.sum()),
                )
            )
        return out

    @staticmethod
    def _nearest_neighbor_edges(centers: List[np.ndarray]) -> Dict[int, List[int]]:
        edges: Dict[int, set[int]] = {i: set() for i in range(len(centers))}
        if len(centers) < 2:
            return {i: [] for i in range(len(centers))}
        for i, center in enumerate(centers):
            dists = [
                _cosine_distance_np(center, other) if i != j else float("inf")
                for j, other in enumerate(centers)
            ]
            j = int(np.argmin(dists))
            edges[i].add(j)
            edges[j].add(i)
        return {i: sorted(v) for i, v in edges.items()}

    @staticmethod
    def _spherical_interpolate(v1: np.ndarray, v2: np.ndarray, t: float) -> np.ndarray:
        a = _l2_normalize_np(v1)
        b = _l2_normalize_np(v2)
        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        if abs(dot) > 0.9995:
            return _l2_normalize_np((1.0 - t) * a + t * b)
        theta = float(np.arccos(dot))
        sin_theta = float(np.sin(theta))
        if abs(sin_theta) <= 1e-8:
            return _l2_normalize_np((1.0 - t) * a + t * b)
        w1 = float(np.sin((1.0 - t) * theta) / sin_theta)
        w2 = float(np.sin(t * theta) / sin_theta)
        return _l2_normalize_np(w1 * a + w2 * b)

    def _soinn_refine(
        self,
        initial_nodes: List[_HCSOINNNode],
    ) -> Tuple[List[_HCSOINNNode], Dict[int, List[int]]]:
        nodes = [n.center.copy() for n in initial_nodes]
        nodes_raw = [n.center_raw.copy() for n in initial_nodes]
        win_counts = [int(n.count) for n in initial_nodes]
        edge_age: Dict[int, Dict[int, int]] = {i: {} for i in range(len(nodes))}

        if len(nodes) >= 2:
            initial_edges = self._nearest_neighbor_edges(nodes)
            for i, nbrs in initial_edges.items():
                for j in nbrs:
                    edge_age.setdefault(i, {})[int(j)] = 0
                    edge_age.setdefault(int(j), {})[i] = 0

        input_signals = list(zip([n.center for n in initial_nodes], [n.center_raw for n in initial_nodes]))
        rng = np.random.RandomState(self.seed)

        for iteration in range(int(self.soinn_max_iter)):
            order = np.arange(len(input_signals), dtype=np.int64)
            if order.size > 1:
                rng.shuffle(order)
            for local_t, signal_idx in enumerate(order.tolist(), start=1):
                x_norm, x_raw = input_signals[signal_idx]
                if len(nodes) < 2:
                    break
                dists = np.asarray([_cosine_distance_np(x_norm, node) for node in nodes])
                sorted_idx = np.argsort(dists)
                s1 = int(sorted_idx[0])
                s2 = int(sorted_idx[1])

                edge_age.setdefault(s1, {})[s2] = 0
                edge_age.setdefault(s2, {})[s1] = 0

                for nbr in list(edge_age.get(s1, {}).keys()):
                    edge_age[s1][nbr] += 1
                    if s1 in edge_age.get(nbr, {}):
                        edge_age[nbr][s1] = edge_age[s1][nbr]
                    if edge_age[s1][nbr] > int(self.soinn_ad):
                        del edge_age[s1][nbr]
                        if s1 in edge_age.get(nbr, {}):
                            del edge_age[nbr][s1]

                denom = float(local_t + iteration * len(input_signals) + 1)
                eta1 = 1.0 / denom
                eta2 = 1.0 / (100.0 * denom)
                nodes[s1] = self._spherical_interpolate(nodes[s1], x_norm, eta1)
                nodes_raw[s1] = nodes_raw[s1] + eta1 * (x_raw - nodes_raw[s1])

                for nbr in list(edge_age.get(s1, {}).keys()):
                    nodes[nbr] = self._spherical_interpolate(nodes[nbr], x_norm, eta2)
                    nodes_raw[nbr] = nodes_raw[nbr] + eta2 * (x_raw - nodes_raw[nbr])
                win_counts[s1] += 1

            to_remove = [
                i
                for i in range(len(nodes))
                if len(edge_age.get(i, {})) <= int(self.soinn_max_degree_for_removal)
            ]
            if to_remove and len(nodes) - len(to_remove) >= 2:
                remove_set = set(to_remove)
                old_to_new: Dict[int, int] = {}
                new_nodes: List[np.ndarray] = []
                new_nodes_raw: List[np.ndarray] = []
                new_counts: List[int] = []
                for old_idx in range(len(nodes)):
                    if old_idx in remove_set:
                        continue
                    old_to_new[old_idx] = len(new_nodes)
                    new_nodes.append(nodes[old_idx])
                    new_nodes_raw.append(nodes_raw[old_idx])
                    new_counts.append(win_counts[old_idx])

                new_edges: Dict[int, Dict[int, int]] = {i: {} for i in range(len(new_nodes))}
                for old_i, nbrs in edge_age.items():
                    if old_i not in old_to_new:
                        continue
                    new_i = old_to_new[old_i]
                    for old_j, age in nbrs.items():
                        if old_j in old_to_new:
                            new_edges[new_i][old_to_new[old_j]] = int(age)
                nodes, nodes_raw, win_counts, edge_age = (
                    new_nodes,
                    new_nodes_raw,
                    new_counts,
                    new_edges,
                )

                for i in range(len(nodes)):
                    if len(edge_age.get(i, {})) == 0 and len(nodes) > 1:
                        dists = [
                            _cosine_distance_np(nodes[i], nodes[j]) if i != j else float("inf")
                            for j in range(len(nodes))
                        ]
                        j = int(np.argmin(dists))
                        edge_age.setdefault(i, {})[j] = 0
                        edge_age.setdefault(j, {})[i] = 0

        keep = [i for i in range(len(nodes)) if len(edge_age.get(i, {})) > 0]
        if not keep:
            keep = list(range(len(nodes)))
        old_to_new = {old: new for new, old in enumerate(keep)}
        out_nodes = [
            _HCSOINNNode(
                center=_l2_normalize_np(nodes[old]),
                center_raw=nodes_raw[old].astype(np.float32, copy=True),
                count=int(win_counts[old]),
            )
            for old in keep
        ]
        out_edges: Dict[int, List[int]] = {}
        for old in keep:
            new_i = old_to_new[old]
            nbrs = [
                old_to_new[nbr]
                for nbr in edge_age.get(old, {})
                if nbr in old_to_new
            ]
            out_edges[new_i] = sorted(set(int(n) for n in nbrs))
        return out_nodes, out_edges

    def logits(self, features: Optional[torch.Tensor]) -> torch.Tensor:
        x = _features_to_cpu(features, normalize=False)
        out = torch.full((self.task_num,), -1e9, dtype=torch.float32)
        if x is None:
            return out
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"HC-SOINN expected feature dim {self.feature_dim}, got {x.shape[-1]}"
            )
        q = F.normalize(x, dim=1, eps=1e-8)
        valid_tasks = [
            tid
            for tid in range(self.task_num)
            if int(self.counts[tid]) > 0 and tid in self._means_norm
        ]
        if not valid_tasks:
            return out

        means = torch.stack([self._means_norm[tid] for tid in valid_tasks], dim=0).float()
        dist_ncm = 1.0 - (q @ means.T)

        all_protos: List[torch.Tensor] = []
        proto_class_idx: List[int] = []
        for class_idx, tid in enumerate(valid_tasks):
            proto = self._prototypes_norm.get(tid)
            if proto is None or proto.numel() == 0:
                proto = self._means_norm[tid].reshape(1, -1)
            all_protos.append(proto.float())
            proto_class_idx.extend([class_idx] * int(proto.shape[0]))
        protos = torch.cat(all_protos, dim=0)
        dist_proto = 1.0 - (q @ protos.T)
        dist_sub = torch.full(
            (int(q.shape[0]), len(valid_tasks)),
            float("inf"),
            dtype=torch.float32,
        )
        idx = torch.tensor(proto_class_idx, dtype=torch.long).view(1, -1).expand(q.shape[0], -1)
        if hasattr(dist_sub, "scatter_reduce_"):
            dist_sub.scatter_reduce_(1, idx, dist_proto, reduce="amin", include_self=True)
        else:
            for class_idx in range(len(valid_tasks)):
                mask = idx[0] == class_idx
                if bool(mask.any()):
                    dist_sub[:, class_idx] = dist_proto[:, mask].min(dim=1).values

        final_dist = self.alpha * dist_ncm + (1.0 - self.alpha) * dist_sub
        scores = -final_dist.mean(dim=0).float()
        for class_idx, tid in enumerate(valid_tasks):
            out[tid] = scores[class_idx]
        return out

    def prototypes_per_task(self) -> Dict[int, int]:
        return {
            int(tid): int(proto.shape[0])
            for tid, proto in self._prototypes_norm.items()
            if isinstance(proto, torch.Tensor) and proto.numel() > 0
        }

    def state_dict(self) -> Dict[str, Any]:
        self.finalize_all()
        return {
            "type": "hcsoinn",
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "max_prototypes_per_class": self.max_prototypes_per_class,
            "alpha": self.alpha,
            "max_samples_per_task": self.max_samples_per_task,
            "agglomerative_limit": self.agglomerative_limit,
            "microclusters": self.microclusters,
            "linkage_method": self.linkage_method,
            "distance_metric": self.distance_metric,
            "use_soinn_refinement": self.use_soinn_refinement,
            "soinn_ad": self.soinn_ad,
            "soinn_lam": self.soinn_lam,
            "soinn_threshold_scale": self.soinn_threshold_scale,
            "soinn_max_iter": self.soinn_max_iter,
            "soinn_max_degree_for_removal": self.soinn_max_degree_for_removal,
            "normalize_features": self.normalize_features,
            "seed": self.seed,
            "counts": self.counts.clone(),
            "sums": {int(k): v.clone() for k, v in self._sums.items()},
            "means_raw": {int(k): v.clone() for k, v in self._means_raw.items()},
            "means_norm": {int(k): v.clone() for k, v in self._means_norm.items()},
            "prototypes_raw": {int(k): v.clone() for k, v in self._prototypes_raw.items()},
            "prototypes_norm": {int(k): v.clone() for k, v in self._prototypes_norm.items()},
            "prototype_counts": {int(k): v.clone() for k, v in self._prototype_counts.items()},
            "edges": {
                int(k): {int(kk): list(vv) for kk, vv in v.items()}
                for k, v in self._edges.items()
            },
            "node_counts": self.prototypes_per_task(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        counts = state.get("counts")
        if isinstance(counts, torch.Tensor):
            n = min(int(counts.numel()), self.task_num)
            self.counts[:n] = counts[:n].to(dtype=torch.long)

        for attr, key in (
            ("_sums", "sums"),
            ("_means_raw", "means_raw"),
            ("_means_norm", "means_norm"),
            ("_prototypes_raw", "prototypes_raw"),
            ("_prototypes_norm", "prototypes_norm"),
            ("_prototype_counts", "prototype_counts"),
        ):
            raw = state.get(key)
            if isinstance(raw, dict):
                converted = {}
                for k, v in raw.items():
                    try:
                        tid = int(k)
                    except (TypeError, ValueError):
                        continue
                    if 0 <= tid < self.task_num and isinstance(v, torch.Tensor):
                        dtype = torch.long if key == "prototype_counts" else torch.float32
                        converted[tid] = v.detach().cpu().to(dtype=dtype).contiguous()
                setattr(self, attr, converted)

        raw_edges = state.get("edges")
        self._edges = {}
        if isinstance(raw_edges, dict):
            for k, v in raw_edges.items():
                try:
                    tid = int(k)
                except (TypeError, ValueError):
                    continue
                if not isinstance(v, dict):
                    continue
                self._edges[tid] = {
                    int(kk): [int(x) for x in vv]
                    for kk, vv in v.items()
                    if isinstance(vv, (list, tuple, set))
                }
        self._buffers = {}


class FeCAMRoutingClassifier:
    """Feature-covariance-aware classifier for one modality.

    Each continual-learning task is treated as one class/expert.  Training only
    accumulates frozen feature statistics; inference converts negative
    Mahalanobis distances into expert logits.
    """

    def __init__(
        self,
        *,
        task_num: int,
        feature_dim: int,
        covariance_mode: str = "full",
        shrink_alpha1: float = 1.0,
        shrink_alpha2: float = 1.0,
        normalize_covariance: bool = True,
        normalize_features: bool = True,
        eps: float = 1e-5,
    ) -> None:
        self.task_num = int(task_num)
        self.feature_dim = int(feature_dim)
        mode = str(covariance_mode or "full").strip().lower()
        self.covariance_mode = "diag" if mode in {"diag", "diagonal"} else "full"
        self.shrink_alpha1 = float(shrink_alpha1)
        self.shrink_alpha2 = float(shrink_alpha2)
        self.normalize_covariance = bool(normalize_covariance)
        self.normalize_features = bool(normalize_features)
        self.eps = float(eps)

        self.counts = torch.zeros(self.task_num, dtype=torch.long)
        self._sums: Dict[int, torch.Tensor] = {}
        self._outers: Dict[int, torch.Tensor] = {}
        self._means: Dict[int, torch.Tensor] = {}
        self._precisions: Dict[int, torch.Tensor] = {}
        self._dirty_tasks: set[int] = set()

    def update(self, features: Optional[torch.Tensor], task_id: int) -> None:
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num:
            return
        x = _features_to_cpu(features, normalize=self.normalize_features)
        if x is None:
            return
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"FeCAM expected feature dim {self.feature_dim}, got {x.shape[-1]}"
            )
        if tid not in self._sums:
            self._sums[tid] = torch.zeros(self.feature_dim, dtype=torch.float32)
            if self.covariance_mode == "diag":
                self._outers[tid] = torch.zeros(self.feature_dim, dtype=torch.float32)
            else:
                self._outers[tid] = torch.zeros(
                    self.feature_dim, self.feature_dim, dtype=torch.float32
                )

        self._sums[tid] += x.sum(dim=0)
        if self.covariance_mode == "diag":
            self._outers[tid] += (x * x).sum(dim=0)
        else:
            self._outers[tid] += x.T @ x
        self.counts[tid] += int(x.shape[0])
        self._dirty_tasks.add(tid)

    def finalize_task(self, task_id: int) -> None:
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num or int(self.counts[tid]) <= 0:
            return
        if tid not in self._sums or tid not in self._outers:
            return

        n = int(self.counts[tid].item())
        total = self._sums[tid].float()
        mean = total / max(n, 1)
        self._means[tid] = mean.contiguous()

        if self.covariance_mode == "diag":
            ex2 = self._outers[tid].float() / max(n, 1)
            var = (ex2 - mean.pow(2)).clamp_min(self.eps)
            var = var + self.shrink_alpha1 * var.mean().clamp_min(self.eps)
            self._precisions[tid] = (1.0 / var.clamp_min(self.eps)).contiguous()
            self._dirty_tasks.discard(tid)
            return

        if n <= 1:
            cov = torch.eye(self.feature_dim, dtype=torch.float32)
        else:
            outer = self._outers[tid].float()
            cov = (outer - torch.outer(total, total) / float(n)) / float(n - 1)
            cov = 0.5 * (cov + cov.T)

        diag_mean = torch.diagonal(cov).mean().clamp_min(self.eps)
        eye = torch.eye(self.feature_dim, dtype=torch.float32)
        off_diag = cov.clone()
        off_diag.fill_diagonal_(0.0)
        off_mask = off_diag != 0.0
        off_mean = (
            off_diag[off_mask].mean()
            if bool(off_mask.any())
            else torch.tensor(0.0, dtype=torch.float32)
        )
        cov = cov + self.shrink_alpha1 * diag_mean * eye
        cov = cov + self.shrink_alpha2 * off_mean * (1.0 - eye)

        if self.normalize_covariance:
            sd = torch.sqrt(torch.diagonal(cov).clamp_min(self.eps))
            cov = cov / (sd[:, None] * sd[None, :]).clamp_min(self.eps)

        cov = 0.5 * (cov + cov.T) + self.eps * eye
        try:
            precision = torch.linalg.pinv(cov, hermitian=True).float()
        except TypeError:
            precision = torch.linalg.pinv(cov).float()
        self._precisions[tid] = precision.contiguous()
        self._dirty_tasks.discard(tid)

    def finalize_all(self) -> None:
        for tid in range(self.task_num):
            self.finalize_task(tid)

    def logits(self, features: Optional[torch.Tensor]) -> torch.Tensor:
        x = _features_to_cpu(features, normalize=self.normalize_features)
        out = torch.full((self.task_num,), -1e9, dtype=torch.float32)
        if x is None:
            return out
        for tid in list(self._dirty_tasks):
            self.finalize_task(tid)
        for tid in range(self.task_num):
            if int(self.counts[tid]) <= 0 or tid not in self._means or tid not in self._precisions:
                continue
            diff = x - self._means[tid].unsqueeze(0)
            precision = self._precisions[tid]
            if precision.dim() == 1:
                dist = (diff.pow(2) * precision.unsqueeze(0)).sum(dim=1).mean()
            else:
                dist = ((diff @ precision) * diff).sum(dim=1).mean()
            out[tid] = -dist.float()
        return out

    def state_dict(self) -> Dict[str, Any]:
        self.finalize_all()
        return {
            "type": "fecam",
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "covariance_mode": self.covariance_mode,
            "shrink_alpha1": self.shrink_alpha1,
            "shrink_alpha2": self.shrink_alpha2,
            "normalize_covariance": self.normalize_covariance,
            "normalize_features": self.normalize_features,
            "eps": self.eps,
            "counts": self.counts.clone(),
            "sums": {int(k): v.clone() for k, v in self._sums.items()},
            "outers": {int(k): v.clone() for k, v in self._outers.items()},
            "means": {int(k): v.clone() for k, v in self._means.items()},
            "precisions": {int(k): v.clone() for k, v in self._precisions.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        counts = state.get("counts")
        if isinstance(counts, torch.Tensor):
            n = min(int(counts.numel()), self.task_num)
            self.counts[:n] = counts[:n].to(dtype=torch.long)
        for attr, key in (
            ("_sums", "sums"),
            ("_outers", "outers"),
            ("_means", "means"),
            ("_precisions", "precisions"),
        ):
            raw = state.get(key)
            if isinstance(raw, dict):
                setattr(
                    self,
                    attr,
                    {
                        int(k): v.detach().cpu().float().contiguous()
                        for k, v in raw.items()
                        if isinstance(v, torch.Tensor) and 0 <= int(k) < self.task_num
                    },
                )
        self._dirty_tasks = set()


class RanPACRoutingClassifier:
    """RanPAC-style random projection plus ridge CP classifier for one modality."""

    def __init__(
        self,
        *,
        task_num: int,
        feature_dim: int,
        projection_dim: int = 1024,
        ridge_lambda: float = 1.0,
        seed: int = 20260710,
        normalize_features: bool = True,
        projection_scale: str = "sqrt_dim",
        use_relu: bool = True,
    ) -> None:
        self.task_num = int(task_num)
        self.feature_dim = int(feature_dim)
        self.projection_dim = max(1, int(projection_dim))
        self.ridge_lambda = float(ridge_lambda)
        self.seed = int(seed)
        self.normalize_features = bool(normalize_features)
        self.projection_scale = str(projection_scale or "sqrt_dim").strip().lower()
        self.use_relu = bool(use_relu)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)
        w = torch.randn(self.feature_dim, self.projection_dim, generator=gen)
        if self.projection_scale in {"sqrt_dim", "sqrt_in", "in"}:
            w = w / math.sqrt(float(max(self.feature_dim, 1)))
        elif self.projection_scale in {"sqrt_out", "out"}:
            w = w / math.sqrt(float(max(self.projection_dim, 1)))
        self.W_rand = w.float().contiguous()
        self.G = torch.zeros(self.projection_dim, self.projection_dim, dtype=torch.float32)
        self.Q = torch.zeros(self.projection_dim, self.task_num, dtype=torch.float32)
        self.counts = torch.zeros(self.task_num, dtype=torch.long)
        self._weights: Optional[torch.Tensor] = None
        self._dirty = True

    def _project(self, features: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        x = _features_to_cpu(features, normalize=self.normalize_features)
        if x is None:
            return None
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"RanPAC expected feature dim {self.feature_dim}, got {x.shape[-1]}"
            )
        h = x @ self.W_rand
        if self.use_relu:
            h = F.relu(h)
        return h.contiguous()

    def update(self, features: Optional[torch.Tensor], task_id: int) -> None:
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num:
            return
        h = self._project(features)
        if h is None:
            return
        self.G += h.T @ h
        self.Q[:, tid] += h.sum(dim=0)
        self.counts[tid] += int(h.shape[0])
        self._dirty = True

    def _solve_weights(self) -> torch.Tensor:
        if self._weights is not None and not self._dirty:
            return self._weights
        eye = torch.eye(self.projection_dim, dtype=torch.float32)
        lhs = self.G + self.ridge_lambda * eye
        try:
            weights = torch.linalg.solve(lhs, self.Q).float()
        except RuntimeError:
            weights = (torch.linalg.pinv(lhs) @ self.Q).float()
        self._weights = weights.contiguous()
        self._dirty = False
        return self._weights

    def finalize_task(self, task_id: int) -> None:
        self._solve_weights()

    def finalize_all(self) -> None:
        self._solve_weights()

    def logits(self, features: Optional[torch.Tensor]) -> torch.Tensor:
        h = self._project(features)
        out = torch.full((self.task_num,), -1e9, dtype=torch.float32)
        if h is None:
            return out
        weights = self._solve_weights()
        scores = (h @ weights).mean(dim=0).float()
        valid = self.counts > 0
        out[valid] = scores[valid]
        return out

    def state_dict(self) -> Dict[str, Any]:
        self.finalize_all()
        return {
            "type": "ranpac",
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "projection_dim": self.projection_dim,
            "ridge_lambda": self.ridge_lambda,
            "seed": self.seed,
            "normalize_features": self.normalize_features,
            "projection_scale": self.projection_scale,
            "use_relu": self.use_relu,
            "W_rand": self.W_rand.clone(),
            "G": self.G.clone(),
            "Q": self.Q.clone(),
            "counts": self.counts.clone(),
            "weights": self._weights.clone() if self._weights is not None else None,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        for name in ("W_rand", "G", "Q", "counts"):
            value = state.get(name)
            if not isinstance(value, torch.Tensor):
                continue
            target = getattr(self, name)
            if tuple(value.shape) == tuple(target.shape):
                setattr(self, name, value.detach().cpu().to(dtype=target.dtype).contiguous())
        weights = state.get("weights")
        if isinstance(weights, torch.Tensor) and tuple(weights.shape) == tuple(self.Q.shape):
            self._weights = weights.detach().cpu().float().contiguous()
            self._dirty = False
        else:
            self._weights = None
            self._dirty = True
