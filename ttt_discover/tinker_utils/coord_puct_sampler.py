"""Coordinate-aware PUCT state sampler with sparse inverted-index similarity."""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
import os
import threading
from typing import Any

import numpy as np

from ttt_discover.tinker_utils.best_sequence_utils import (
    _atomic_write_json,
    _file_lock,
    _read_json_or_default,
)
from ttt_discover.tinker_utils.sampler import (
    StateSampler,
    _sampler_file_for_step,
    create_initial_state,
)
from ttt_discover.tinker_utils.state import State, state_from_dict


def _to_hashable_key(obj: Any) -> Any:
    """Recursively convert nested lists/arrays/dicts into hashable tuples."""
    if isinstance(obj, np.ndarray):
        return _to_hashable_key(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return tuple(_to_hashable_key(x) for x in obj)
    if isinstance(obj, dict):
        return tuple(sorted((str(k), _to_hashable_key(v)) for k, v in obj.items()))
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    return obj


def _safe_float_value(state: State) -> float | None:
    """Return finite float value of a state, or None if missing/NaN/Inf."""
    val = getattr(state, "value", None)
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(fval) or math.isinf(fval):
        return None
    return fval


def _extract_numeric_arrays(construction: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract a finite 1D float64 array and optional 2D (N, 3) geometric array."""
    if construction is None:
        return np.empty(0, dtype=np.float64), None

    geo_arr: np.ndarray | None = None
    flat_arr: np.ndarray

    try:
        raw = np.asarray(construction, dtype=np.float64)
        if raw.ndim == 2 and raw.shape[1] == 3 and raw.shape[0] > 0:
            finite_rows = np.all(np.isfinite(raw), axis=1)
            if np.any(finite_rows):
                geo_arr = raw[finite_rows]
        flat_raw = raw.ravel()
        flat_arr = flat_raw[np.isfinite(flat_raw)]
        return flat_arr, geo_arr
    except (TypeError, ValueError):
        pass

    # Fallback recursive flattening for ragged or mixed nested structures.
    collected: list[float] = []
    stack: list[Any] = [construction]
    while stack:
        item = stack.pop()
        if isinstance(item, bool) or item is None:
            continue
        if isinstance(item, (int, float, np.integer, np.floating)):
            fval = float(item)
            if math.isfinite(fval):
                collected.append(fval)
        elif isinstance(item, (list, tuple, np.ndarray)):
            # Preserve left-to-right order when pushing onto LIFO stack.
            for elem in reversed(item):
                stack.append(elem)
        elif isinstance(item, dict):
            for k in sorted(item.keys(), reverse=True):
                stack.append(item[k])

    return np.asarray(collected, dtype=np.float64), None


def _normalize_1d(arr: np.ndarray) -> np.ndarray:
    """Robustly normalize a 1D finite array into [0, 1] using percentile bounds."""
    if arr.size == 0:
        return arr
    if arr.size >= 16:
        lo = float(np.percentile(arr, 2.0))
        hi = float(np.percentile(arr, 98.0))
    else:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
    span = hi - lo
    if span <= 1e-12:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        span = hi - lo
    if span <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip((arr - lo) / span, 0.0, 1.0)


def _extract_geometric_tokens(geo_arr: np.ndarray) -> list[str]:
    """Extract permutation- and rotation-invariant features for (N, 3) circle packings."""
    tokens: list[str] = []
    n_items = geo_arr.shape[0]
    if n_items == 0:
        return tokens

    centers = geo_arr[:, :2]
    radii = geo_arr[:, 2]

    # Sorted radii quantiles (permutation and rotation invariant).
    sorted_r = np.sort(radii)
    q_grid = np.linspace(0.0, 1.0, 16)
    r_quantiles = np.quantile(sorted_r, q_grid)
    for idx, qv in enumerate(r_quantiles):
        tokens.append(f"geo:rq:{idx}:{round(float(qv), 2):.2f}")
        tokens.append(f"geo:rq3:{idx}:{round(float(qv), 3):.3f}")

    # Summary statistics of radii distribution.
    r_mean = float(np.mean(radii))
    r_std = float(np.std(radii))
    tokens.append(f"geo:rsum:{round(float(np.sum(radii)), 2):.2f}")
    tokens.append(f"geo:rmean:{round(r_mean, 3):.3f}")
    tokens.append(f"geo:rstd:{round(r_std, 3):.3f}")

    # Nearest-neighbor and pairwise center distance distributions (rotation/permutation invariant).
    if n_items >= 2:
        diffs = centers[:, None, :] - centers[None, :, :]
        dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
        tri_u = dists[np.triu_indices(n_items, k=1)]
        pair_q = np.quantile(tri_u, np.linspace(0.0, 1.0, 16))
        for idx, qv in enumerate(pair_q):
            tokens.append(f"geo:pq:{idx}:{round(float(qv), 2):.2f}")
            tokens.append(f"geo:pq1:{idx}:{round(float(qv), 1):.1f}")

        np.fill_diagonal(dists, np.inf)
        nn_dists = np.min(dists, axis=1)

        nn_quantiles = np.quantile(nn_dists, q_grid)
        for idx, qv in enumerate(nn_quantiles):
            tokens.append(f"geo:nnq:{idx}:{round(float(qv), 2):.2f}")
            tokens.append(f"geo:nnq1:{idx}:{round(float(qv), 1):.1f}")

        # Fixed-bin histogram over [0, 0.5] + overflow bin.
        bin_edges = np.linspace(0.0, 0.5, 17)
        hist_counts, _ = np.histogram(np.clip(nn_dists, 0.0, 0.5), bins=bin_edges)
        for b_idx, cnt in enumerate(hist_counts):
            if cnt > 0:
                tokens.append(f"geo:nnhist:{b_idx}:{int(cnt)}")

        # Clearance ratios: nn_dist - (r_i + r_nn), capturing contact graph tightness.
        nn_idx = np.argmin(dists, axis=1)
        clearances = nn_dists - (radii + radii[nn_idx])
        clr_q = np.quantile(clearances, np.linspace(0.0, 1.0, 12))
        for idx, qv in enumerate(clr_q):
            tokens.append(f"geo:clrq:{idx}:{round(float(qv), 2):.2f}")

    # Distance from each center to the nearest unit-square boundary (dihedral/permutation invariant).
    edge_dists = np.minimum(
        np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
        np.minimum(centers[:, 1], 1.0 - centers[:, 1]),
    )
    edge_q = np.quantile(edge_dists, np.linspace(0.0, 1.0, 12))
    for idx, qv in enumerate(edge_q):
        tokens.append(f"geo:edgeq:{idx}:{round(float(qv), 2):.2f}")
        tokens.append(f"geo:edgeq1:{idx}:{round(float(qv), 1):.1f}")

    return tokens


def _extract_construction_tokens(construction: Any) -> list[str]:
    """Extract deterministic numerical and structural tokens from state.construction."""
    arr, geo_arr = _extract_numeric_arrays(construction)
    tokens: list[str] = []

    if geo_arr is not None:
        # For 2D (N, 3) geometric packings, rely on permutation- and rotation-invariant features.
        tokens.extend(_extract_geometric_tokens(geo_arr))
        return tokens

    if arr.size == 0:
        return tokens

    norm = _normalize_1d(arr)
    length = norm.size

    # Coarse scale-invariant contrast descriptor (coefficient of variation).
    abs_mean = float(np.mean(np.abs(arr)))
    std_val = float(np.std(arr))
    cv = std_val / (abs_mean + 1e-12)
    tokens.append(f"stat:cv:{round(min(cv, 10.0), 1):.1f}")
    tokens.append(f"stat:cv2:{round(min(cv, 10.0), 2):.2f}")

    # Positional quantized features.
    if length > 256:
        n_bins = 64
        edges = np.linspace(0, length, n_bins + 1, dtype=np.int64)
        bin_means = np.empty(n_bins, dtype=np.float64)
        for b in range(n_bins):
            seg = norm[edges[b] : edges[b + 1]]
            b_mean = float(np.mean(seg))
            b_std = float(np.std(seg))
            b_max = float(np.max(seg))
            b_min = float(np.min(seg))
            bin_means[b] = b_mean
            tokens.append(f"bin:{b}:mean:{round(b_mean, 2):.2f}")
            tokens.append(f"bin:{b}:std:{round(b_std, 2):.2f}")
            tokens.append(f"bin:{b}:max:{round(b_max, 2):.2f}")
            tokens.append(f"bin:{b}:min:{round(b_min, 2):.2f}")
            # Coarse scale tokens preserve neighborhood overlap under mild mutations.
            tokens.append(f"cbin:{b}:mean:{round(b_mean, 1):.1f}")
            tokens.append(f"cbin:{b}:std:{round(b_std, 1):.1f}")
        profile = bin_means
    else:
        for i, val in enumerate(norm):
            tokens.append(f"pos:{i}:{round(float(val), 2):.2f}")
        # Add resolution-invariant coarse profile for same-basin sensitivity.
        n_coarse = min(32, length)
        edges = np.linspace(0, length, n_coarse + 1, dtype=np.int64)
        profile = np.empty(n_coarse, dtype=np.float64)
        for b in range(n_coarse):
            seg = norm[edges[b] : edges[b + 1]]
            b_mean = float(np.mean(seg))
            b_std = float(np.std(seg))
            profile[b] = b_mean
            tokens.append(f"cbin:{b}:mean:{round(b_mean, 1):.1f}")
            tokens.append(f"cbin:{b}:mean2:{round(b_mean, 2):.2f}")
            tokens.append(f"cbin:{b}:std:{round(b_std, 1):.1f}")

    # Permutation-invariant distribution quantiles (32 quantiles over 0%..100%).
    sorted_norm = np.sort(norm)
    quantiles = np.quantile(sorted_norm, np.linspace(0.0, 1.0, 32))
    for idx, qv in enumerate(quantiles):
        tokens.append(f"q:{idx}:{round(float(qv), 2):.2f}")
    coarse_q = np.quantile(sorted_norm, np.linspace(0.0, 1.0, 16))
    for idx, qv in enumerate(coarse_q):
        tokens.append(f"cq:{idx}:{round(float(qv), 1):.1f}")

    # Macro morphological features: first-difference sign turns and local peaks on profile.
    if profile.size >= 3:
        diffs = np.diff(profile)
        # Ignore tiny jitter below 0.02 in normalized [0, 1] scale.
        signs = np.where(np.abs(diffs) > 0.02, np.sign(diffs), 0.0)
        nz_signs = signs[signs != 0.0]
        if nz_signs.size >= 2:
            n_turns = int(np.sum(nz_signs[1:] != nz_signs[:-1]))
        else:
            n_turns = 0
        peaks = int(
            np.sum(
                (profile[1:-1] > profile[:-2] + 0.02)
                & (profile[1:-1] >= profile[2:] + 0.02)
            )
        )
    else:
        n_turns = 0
        peaks = 0

    tokens.append(f"shape:turns:{n_turns}")
    tokens.append(f"shape:turns_bin:{n_turns // 2}")
    tokens.append(f"shape:peaks:{peaks}")

    return tokens


def _strip_code_fence(code: str) -> str:
    """Strip outer markdown code fences using plain string operations (no regex)."""
    stripped = code.strip()
    if not stripped:
        return ""
    lines = stripped.splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_code_tokens(code: Any) -> list[str]:
    """Extract AST structural 2-gram and 3-gram tokens from state.code without regex."""
    if not isinstance(code, str):
        return []
    cleaned = _strip_code_fence(code)
    if not cleaned:
        return []

    try:
        tree = ast.parse(cleaned)
    except (SyntaxError, ValueError, TypeError):
        # Fallback to whitespace token 2-grams without regex.
        words = cleaned.split()
        if not words:
            return []
        if len(words) == 1:
            return [f"tok1:{words[0]}"]
        return [f"tok2:{words[i]}>{words[i + 1]}" for i in range(len(words) - 1)]

    # Deterministic pre-order DFS traversal over AST nodes.
    node_types: list[str] = []
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        node_types.append(type(node).__name__)
        children = list(ast.iter_child_nodes(node))
        for child in reversed(children):
            stack.append(child)

    tokens: list[str] = []
    n_nodes = len(node_types)
    if n_nodes == 1:
        tokens.append(f"ast1:{node_types[0]}")
    for i in range(n_nodes - 1):
        tokens.append(f"ast2:{node_types[i]}>{node_types[i + 1]}")
    for i in range(n_nodes - 2):
        tokens.append(f"ast3:{node_types[i]}>{node_types[i + 1]}>{node_types[i + 2]}")
    return tokens


def _hash_token(token: str, dim: int) -> int:
    """Deterministically map a string token into [0, dim) using 32-bit BLAKE2b."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % dim


def project_state_coords(state: State, dim: int = 16384, k: int = 128) -> np.ndarray:
    """Project a State into a sorted, unique np.int32 coordinate vector in [0, dim).

    Numerical/structural features from ``state.construction`` take priority over
    AST n-gram features from ``state.code``. When ``state.construction`` is absent
    or empty, coordinates are derived purely from ``state.code``.
    """
    if dim <= 0 or k <= 0:
        return np.empty(0, dtype=np.int32)

    construction = getattr(state, "construction", None)
    code = getattr(state, "code", None)

    constr_tokens = _extract_construction_tokens(construction)
    code_tokens = _extract_code_tokens(code)

    coord_counts: Counter[int] = Counter()

    if constr_tokens:
        # Prioritize construction structure so boilerplate code cannot drown out geometry.
        for tok in constr_tokens:
            coord_counts[_hash_token(tok, dim)] += 2
        if code_tokens:
            # Include deduplicated AST tokens at lower weight as secondary signal.
            for tok in set(code_tokens):
                coord_counts[_hash_token(tok, dim)] += 1
    elif code_tokens:
        for tok in code_tokens:
            coord_counts[_hash_token(tok, dim)] += 1

    if not coord_counts:
        return np.empty(0, dtype=np.int32)

    # Deterministic tie-breaking by (-count, coord_idx).
    ranked = sorted(coord_counts.items(), key=lambda item: (-item[1], item[0]))
    selected = [coord_idx for coord_idx, _ in ranked[:k]]
    selected.sort()
    return np.asarray(selected, dtype=np.int32)


class CoordPUCTSampler(StateSampler):
    """Coordinate-aware PUCT sampler with neighborhood visit coupling and archive dedup.

    Extends rank-prior PUCT with deterministic tie-breaking, sparse coordinate
    similarity coupling in effective visit counts, and similarity-aware eviction:

        n_eff[i] = n[i] + lam * sum_{j != i} max(0, sim(i, j) - sim_tau) * (1 + n[j])
        score[i] = Q[i] + puct_c * scale * P[i] * sqrt(1 + T) / (1 + n_eff[i])
    """

    def __init__(
        self,
        file_path: str | None = None,
        env_type: type | None = None,
        problem_type: str = "",
        max_buffer_size: int = 1000,
        batch_size: int = 1,
        resume_step: int | None = None,
        puct_c: float = 1.0,
        topk_children: int = 2,
        dim: int = 16384,
        k_active: int = 128,
        lam: float = 0.5,
        sim_tau: float = 0.25,
        dup_tau: float = 0.85,
        include_initial_in_scale: bool = True,
    ):
        self.file_path = file_path
        self.env_type = env_type
        self.problem_type = problem_type
        self.max_buffer_size = int(max_buffer_size)
        self.batch_size = int(batch_size)
        self.topk_children = int(topk_children)
        self.puct_c = float(puct_c)

        self.dim = int(dim)
        self.k_active = int(k_active)
        self.lam = float(lam)
        self.sim_tau = float(sim_tau)
        self.dup_tau = float(dup_tau)
        self.include_initial_in_scale = bool(include_initial_in_scale)

        self._states: list[State] = []
        self._initial_states: list[State] = []
        self._coords: list[np.ndarray] = []
        self._coord_lens: list[int] = []
        self._inv_index: dict[int, list[int]] = {}
        self._inv_np_buf: dict[int, np.ndarray] = {}
        self._inv_np_len: dict[int, int] = {}
        # Dense exact overlap (int16) and thresholded excess similarity (float64) matrices.
        self._overlap_matrix: np.ndarray = np.zeros((0, 0), dtype=np.int16)
        self._excess_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._excess_sim_tau: float = self.sim_tau
        self._overlap_cap: int = 0
        self._dense_limit: int = 4096

        self._last_sampled_states: list[State] = []
        self._last_sampled_indices: list[int] = []
        self._lock = threading.Lock()
        self._current_step = resume_step if resume_step is not None else 0

        # PUCT statistics
        self._n: dict[str, int] = {}
        self._m: dict[str, float] = {}
        self._T: int = 0
        self._last_scale: float = 1.0
        self._last_puct_stats: list[tuple[int, float, float, float, float]] = []
        self._last_n_eff_mean: float = 0.0

        if resume_step is not None:
            self._load(resume_step)
        if not self._states and self.env_type is not None and self.batch_size > 0:
            for _ in range(self.batch_size):
                state = create_initial_state(self.env_type, self.problem_type)
                self._initial_states.append(state)
                self._append_state_indexed(state)
            self._save(self._current_step)

    # ------------------------------------------------------------------
    # Index and similarity management
    # ------------------------------------------------------------------
    def _inv_push(self, coord: int, slot: int) -> None:
        """Append slot to coord's posting list and its O(1) int32 view buffer."""
        posting = self._inv_index.get(coord)
        if posting is None:
            self._inv_index[coord] = [slot]
            buf = np.empty(8, dtype=np.int32)
            buf[0] = slot
            self._inv_np_buf[coord] = buf
            self._inv_np_len[coord] = 1
        else:
            posting.append(slot)
            cur_len = self._inv_np_len[coord]
            buf = self._inv_np_buf[coord]
            if cur_len >= buf.size:
                new_buf = np.empty(buf.size * 2, dtype=np.int32)
                new_buf[:cur_len] = buf
                buf = new_buf
                self._inv_np_buf[coord] = buf
            buf[cur_len] = slot
            self._inv_np_len[coord] = cur_len + 1

    def _raw_overlap_counts(self, coords: np.ndarray, n: int, self_slot: int | None = None) -> np.ndarray:
        """Compute exact intersection counts with slots 0..n-1 via inverted index."""
        if n == 0 or coords.size == 0:
            return np.zeros(n, dtype=np.int32)
        parts: list[np.ndarray] = []
        bufs = self._inv_np_buf
        lens = self._inv_np_len
        for c in coords.tolist():
            cur_len = lens.get(c, 0)
            if cur_len > 0:
                parts.append(bufs[c][:cur_len])
        if not parts:
            return np.zeros(n, dtype=np.int32)
        hits = parts[0] if len(parts) == 1 else np.concatenate(parts)
        counts = np.bincount(hits, minlength=n)
        if counts.size > n:
            counts = counts[:n]
        if self_slot is not None and 0 <= self_slot < n:
            counts[self_slot] = 0
        return counts.astype(np.int32, copy=False)

    def _recompute_excess_from_overlap(self) -> None:
        """Recompute _excess_matrix from _overlap_matrix for current sim_tau."""
        n = len(self._states)
        if n == 0 or n > self._dense_limit or self._overlap_cap < n:
            self._excess_matrix = np.zeros((0, 0), dtype=np.float64)
            self._excess_sim_tau = self.sim_tau
            return
        cap = self._overlap_cap
        buf = np.zeros((cap, cap), dtype=np.float64)
        lens = np.asarray(self._coord_lens, dtype=np.float64)[:, None]
        sims = self._overlap_matrix[:n, :n].astype(np.float64) / lens
        np.subtract(sims, self.sim_tau, out=sims)
        np.maximum(sims, 0.0, out=sims)
        buf[:n, :n] = sims
        self._excess_matrix = buf
        self._excess_sim_tau = self.sim_tau

    def _append_state_indexed(self, state: State) -> int:
        """Append a state and incrementally update _coords, _inv_index, and similarity matrices."""
        slot = len(self._states)
        coords = project_state_coords(state, dim=self.dim, k=self.k_active)
        coord_len = max(1, int(coords.size))

        # Query existing inverted index before inserting the new slot.
        prev_n = slot
        counts = self._raw_overlap_counts(coords, prev_n, self_slot=None) if prev_n > 0 else None

        self._states.append(state)
        self._coords.append(coords)
        self._coord_lens.append(coord_len)

        for c in coords.tolist():
            self._inv_push(c, slot)

        new_n = slot + 1
        if new_n <= self._dense_limit:
            if new_n > self._overlap_cap:
                new_cap = min(self._dense_limit, max(64, self._overlap_cap * 2, new_n))
                new_ov = np.zeros((new_cap, new_cap), dtype=np.int16)
                new_ex = np.zeros((new_cap, new_cap), dtype=np.float64)
                if prev_n > 0 and self._overlap_cap >= prev_n:
                    new_ov[:prev_n, :prev_n] = self._overlap_matrix[:prev_n, :prev_n]
                    new_ex[:prev_n, :prev_n] = self._excess_matrix[:prev_n, :prev_n]
                self._overlap_matrix = new_ov
                self._excess_matrix = new_ex
                self._overlap_cap = new_cap
            if counts is not None and prev_n > 0:
                c16 = counts.astype(np.int16, copy=False)
                self._overlap_matrix[slot, :prev_n] = c16
                self._overlap_matrix[:prev_n, slot] = c16

                cf = counts.astype(np.float64, copy=False)
                row_ex = np.maximum(0.0, cf / float(coord_len) - self.sim_tau)
                prev_lens = np.asarray(self._coord_lens[:prev_n], dtype=np.float64)
                col_ex = np.maximum(0.0, cf / prev_lens - self.sim_tau)
                self._excess_matrix[slot, :prev_n] = row_ex
                self._excess_matrix[:prev_n, slot] = col_ex
            self._overlap_matrix[slot, slot] = 0
            self._excess_matrix[slot, slot] = 0.0
        else:
            self._overlap_matrix = np.zeros((0, 0), dtype=np.int16)
            self._excess_matrix = np.zeros((0, 0), dtype=np.float64)
            self._overlap_cap = 0

        return slot

    def _rebuild_inv_index(self) -> None:
        """Rebuild the inverted index from self._coords to guarantee zero slot drift."""
        inv: dict[int, list[int]] = {}
        for slot, coords in enumerate(self._coords):
            for c in coords.tolist():
                posting = inv.get(c)
                if posting is None:
                    inv[c] = [slot]
                else:
                    posting.append(slot)
        self._inv_index = inv
        self._inv_np_buf = {c: np.asarray(p, dtype=np.int32) for c, p in inv.items()}
        self._inv_np_len = {c: len(p) for c, p in inv.items()}

    def _rebuild_all_indices(self) -> None:
        """Recompute _coords, _coord_lens, _inv_index, and dense similarity matrices."""
        n = len(self._states)
        self._coords = [
            project_state_coords(s, dim=self.dim, k=self.k_active) for s in self._states
        ]
        self._coord_lens = [max(1, int(c.size)) for c in self._coords]
        self._rebuild_inv_index()

        if n == 0 or n > self._dense_limit:
            self._overlap_matrix = np.zeros((0, 0), dtype=np.int16)
            self._excess_matrix = np.zeros((0, 0), dtype=np.float64)
            self._overlap_cap = 0
            return

        cap = min(self._dense_limit, max(64, n))
        mat = np.zeros((cap, cap), dtype=np.int16)
        for slot in range(n):
            counts = self._raw_overlap_counts(self._coords[slot], n, self_slot=slot)
            mat[slot, :n] = counts.astype(np.int16, copy=False)
        self._overlap_matrix = mat
        self._overlap_cap = cap
        self._recompute_excess_from_overlap()

    def _update_slot_coords(self, slot: int) -> None:
        """Re-project and re-index a single slot whose construction/code changed in place."""
        old_coords = self._coords[slot]
        inv = self._inv_index
        for c in old_coords.tolist():
            posting = inv.get(c)
            if posting is not None:
                try:
                    posting.remove(slot)
                except ValueError:
                    pass
                if not posting:
                    del inv[c]
                    self._inv_np_buf.pop(c, None)
                    self._inv_np_len.pop(c, None)
                else:
                    self._inv_np_buf[c] = np.asarray(posting, dtype=np.int32)
                    self._inv_np_len[c] = len(posting)

        new_coords = project_state_coords(self._states[slot], dim=self.dim, k=self.k_active)
        new_len = max(1, int(new_coords.size))
        self._coords[slot] = new_coords
        self._coord_lens[slot] = new_len

        for c in new_coords.tolist():
            self._inv_push(c, slot)

        n = len(self._states)
        if n <= self._dense_limit and self._overlap_cap >= n:
            counts = self._raw_overlap_counts(new_coords, n, self_slot=slot)
            c16 = counts.astype(np.int16, copy=False)
            self._overlap_matrix[slot, :n] = c16
            self._overlap_matrix[:n, slot] = c16
            self._overlap_matrix[slot, slot] = 0

            cf = counts.astype(np.float64, copy=False)
            all_lens = np.asarray(self._coord_lens[:n], dtype=np.float64)
            self._excess_matrix[slot, :n] = np.maximum(0.0, cf / float(new_len) - self.sim_tau)
            self._excess_matrix[:n, slot] = np.maximum(0.0, cf / all_lens - self.sim_tau)
            self._excess_matrix[slot, slot] = 0.0

    def _similarities(self, slot: int) -> np.ndarray:
        """Compute O(k) exact intersection-coverage similarities from slot to all states."""
        n = len(self._states)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        coords = self._coords[slot]
        if coords.size == 0:
            return np.zeros(n, dtype=np.float64)
        counts = self._raw_overlap_counts(coords, n, self_slot=slot)
        return counts.astype(np.float64) / float(max(1, coords.size))

    # ------------------------------------------------------------------
    # Persistence (compatible with PUCTSampler)
    # ------------------------------------------------------------------
    def _load(self, step: int) -> None:
        if not self.file_path:
            raise ValueError("file_path is required to load sampler checkpoint")
        file_path = _sampler_file_for_step(self.file_path, step)
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Cannot resume from step {step}: sampler file not found: {file_path}"
            )
        with _file_lock(f"{file_path}.lock"):
            store = _read_json_or_default(file_path, default=None)
        if store is None:
            raise ValueError(f"Failed to load sampler state from {file_path}")
        state_cls = getattr(self.env_type, "state_type", None) if self.env_type is not None else None
        self._states = [
            state_from_dict(s, state_type=state_cls) for s in store.get("states", [])
        ]
        self._initial_states = [
            state_from_dict(s, state_type=state_cls) for s in store.get("initial_states", [])
        ]
        self._n = store.get("puct_n", {}) or {}
        self._m = store.get("puct_m", {}) or {}
        self._T = int(store.get("puct_T", 0) or 0)
        self._rebuild_all_indices()

    def _save(self, step: int) -> None:
        if not self.file_path:
            return
        save_path = _sampler_file_for_step(self.file_path, step)
        store = {
            "step": step,
            "states": [s.to_dict() for s in self._states],
            "initial_states": [s.to_dict() for s in self._initial_states],
            "puct_n": self._n,
            "puct_m": self._m,
            "puct_T": self._T,
            "coord_puct_config": {
                "dim": self.dim,
                "k_active": self.k_active,
                "lam": self.lam,
                "sim_tau": self.sim_tau,
                "dup_tau": self.dup_tau,
                "include_initial_in_scale": self.include_initial_in_scale,
            },
        }
        with _file_lock(f"{save_path}.lock"):
            _atomic_write_json(save_path, store)

    # ------------------------------------------------------------------
    # Helper methods aligned with PUCTSampler
    # ------------------------------------------------------------------
    def _refresh_random_construction(self, state: State) -> bool:
        """Regenerate construction for initial states when env expects random init (e.g. AC)."""
        if self.env_type is None or not getattr(self.env_type, "construction_length_limits", None):
            return False
        rng = np.random.default_rng()
        state.construction = [float(rng.random())] * int(rng.integers(1000, 8000))
        if self.problem_type == "ac1":
            from ttt_discover.tinker_utils.ac_helpers import evaluate_sequence_ac1
            state.value = -evaluate_sequence_ac1(state.construction)
        else:
            from ttt_discover.tinker_utils.ac_helpers import evaluate_sequence_ac2
            state.value = evaluate_sequence_ac2(state.construction)
        return True

    def _get_construction_key(self, state: State) -> Any:
        if hasattr(state, "construction") and state.construction:
            return _to_hashable_key(state.construction)
        if hasattr(state, "code") and state.code:
            return state.code
        return None

    def _compute_scale(self, values: np.ndarray, mask: np.ndarray | None = None) -> float:
        if values.size == 0:
            return 1.0
        v = values[mask] if mask is not None else values
        if v.size == 0:
            return 1.0
        return float(max(float(np.max(v) - np.min(v)), 1e-6))

    def _compute_prior_deterministic(self, states: list[State], values: np.ndarray) -> np.ndarray:
        """Compute rank-based prior identical to PUCTSampler with deterministic tie-breaking."""
        n = len(states)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        order = sorted(
            range(n),
            key=lambda i: (-float(values[i]), int(states[i].timestep), str(states[i].id)),
        )
        ranks = np.empty(n, dtype=np.float64)
        for rank, idx in enumerate(order):
            ranks[idx] = float(rank)
        weights = (n - ranks).astype(np.float64)
        return weights / float(weights.sum())

    def _get_lineage(self, state: State) -> set[str]:
        lineage = {state.id}
        for p in (state.parents or []):
            if p.get("id"):
                lineage.add(str(p["id"]))
        return lineage

    def _build_children_map(self) -> dict[str, set[str]]:
        children: dict[str, set[str]] = {}
        for s in self._states:
            for p in (s.parents or []):
                pid = p.get("id")
                if pid:
                    children.setdefault(str(pid), set()).add(s.id)
        return children

    def _get_full_lineage(self, state: State, children_map: dict[str, set[str]]) -> set[str]:
        lineage = self._get_lineage(state)
        queue = [state.id]
        visited = {state.id}
        while queue:
            sid = queue.pop(0)
            for child_id in children_map.get(sid, []):
                if child_id not in visited:
                    visited.add(child_id)
                    lineage.add(child_id)
                    queue.append(child_id)
        return lineage

    # ------------------------------------------------------------------
    # Scoring & Sampling
    # ------------------------------------------------------------------
    def compute_state_scores(self) -> list[dict[str, Any]]:
        """Compute deterministic PUCT scores and diagnostics for every valid archive state."""
        n_total = len(self._states)
        if n_total == 0:
            return []

        valid_slots: list[int] = []
        valid_states: list[State] = []
        valid_vals_list: list[float] = []
        for slot, s in enumerate(self._states):
            v = _safe_float_value(s)
            if v is not None:
                valid_slots.append(slot)
                valid_states.append(s)
                valid_vals_list.append(v)

        if not valid_states:
            # All states have None/NaN values: assign a constant finite floor so sampling never crashes.
            valid_slots = list(range(n_total))
            valid_states = list(self._states)
            valid_vals_list = [0.0] * n_total

        m = len(valid_states)
        vals = np.asarray(valid_vals_list, dtype=np.float64)
        initial_ids = {s.id for s in self._initial_states}

        if self.include_initial_in_scale:
            scale = self._compute_scale(vals, mask=None)
        else:
            non_initial_mask = np.asarray([s.id not in initial_ids for s in valid_states], dtype=bool)
            scale = self._compute_scale(vals, non_initial_mask if non_initial_mask.any() else None)
        self._last_scale = scale

        priors = self._compute_prior_deterministic(valid_states, vals)
        sqrt_t = math.sqrt(1.0 + self._T)

        visits_arr = np.asarray([float(self._n.get(s.id, 0)) for s in valid_states], dtype=np.float64)
        q_arr = np.empty(m, dtype=np.float64)
        for i, s in enumerate(valid_states):
            n_i = self._n.get(s.id, 0)
            if n_i > 0 and s.id in self._m:
                m_val = float(self._m[s.id])
                q_arr[i] = m_val if math.isfinite(m_val) else vals[i]
            else:
                q_arr[i] = vals[i]

        if self.lam == 0.0 or m <= 1:
            n_eff = visits_arr.copy()
        else:
            visit_weights_all = np.asarray(
                [1.0 + float(self._n.get(s.id, 0)) for s in self._states],
                dtype=np.float64,
            )
            if n_total <= self._dense_limit and self._overlap_cap >= n_total:
                if self._excess_sim_tau != self.sim_tau:
                    self._recompute_excess_from_overlap()
                if m == n_total:
                    coupling = self._excess_matrix[:n_total, :n_total] @ visit_weights_all
                else:
                    slot_idx = np.asarray(valid_slots, dtype=np.int64)
                    coupling = self._excess_matrix[slot_idx, :n_total] @ visit_weights_all
                n_eff = visits_arr + self.lam * coupling
            else:
                n_eff = np.empty(m, dtype=np.float64)
                for i, slot in enumerate(valid_slots):
                    sims_i = self._similarities(slot)
                    coupling_i = float(np.dot(np.maximum(0.0, sims_i - self.sim_tau), visit_weights_all))
                    n_eff[i] = visits_arr[i] + self.lam * coupling_i

        self._last_n_eff_mean = float(np.mean(n_eff)) if n_eff.size > 0 else 0.0
        bonuses = self.puct_c * scale * priors * sqrt_t / (1.0 + n_eff)
        scores = q_arr + bonuses

        entries: list[dict[str, Any]] = []
        for i, (slot, s) in enumerate(zip(valid_slots, valid_states)):
            entries.append(
                {
                    "slot": slot,
                    "state": s,
                    "value": float(vals[i]),
                    "n": int(visits_arr[i]),
                    "n_eff": float(n_eff[i]),
                    "Q": float(q_arr[i]),
                    "P": float(priors[i]),
                    "bonus": float(bonuses[i]),
                    "score": float(scores[i]),
                }
            )
        return entries

    def sample_states(self, num_states: int) -> list[State]:
        """Sample up to num_states states using coordinate-coupled PUCT."""
        if num_states <= 0 or not self._states:
            self._last_sampled_states = []
            self._last_sampled_indices = []
            self._last_puct_stats = []
            return []

        entries = self.compute_state_scores()
        if not entries:
            self._last_sampled_states = []
            self._last_sampled_indices = []
            self._last_puct_stats = []
            return []

        # Strict deterministic tie-breaking independent of buffer insertion order.
        entries.sort(
            key=lambda e: (
                -e["score"],
                -e["value"],
                int(e["state"].timestep),
                str(e["state"].id),
            )
        )

        if num_states > 1:
            children_map = self._build_children_map()
            picked_entries: list[dict[str, Any]] = []
            blocked_ids: set[str] = set()
            for entry in entries:
                s = entry["state"]
                if s.id in blocked_ids:
                    continue
                picked_entries.append(entry)
                blocked_ids.update(self._get_full_lineage(s, children_map))
                if len(picked_entries) >= num_states:
                    break
        else:
            picked_entries = entries[:num_states]

        picked = [e["state"] for e in picked_entries]
        self._last_sampled_states = picked
        self._last_sampled_indices = [e["slot"] for e in picked_entries]
        self._last_puct_stats = [
            (e["n"], e["Q"], e["P"], e["bonus"], e["score"]) for e in picked_entries
        ]

        initial_ids = {s.id for s in self._initial_states}
        for e in picked_entries:
            s = e["state"]
            if s.id in initial_ids:
                if self._refresh_random_construction(s):
                    self._update_slot_coords(e["slot"])

        return picked

    # ------------------------------------------------------------------
    # Archive Updates & Coordinate-Aware Eviction
    # ------------------------------------------------------------------
    def add_states(self, states: list[State], is_initial: bool = False) -> None:
        """Directly add seed/standalone states to the archive and maintain indices."""
        if not states:
            return
        with self._lock:
            for s in states:
                if is_initial:
                    self._initial_states.append(s)
                self._append_state_indexed(s)
            if not is_initial:
                self._evict_if_needed()

    def update_states(
        self,
        states: list[State],
        parent_states: list[State],
        save: bool = True,
        step: int | None = None,
    ) -> None:
        """Update PUCT statistics and archive with new rollout states."""
        if not states:
            return
        assert len(states) == len(parent_states)

        # Update PUCT statistics for all valid children.
        parent_max: dict[str, float] = {}
        parent_obj: dict[str, State] = {}
        for child, parent in zip(states, parent_states):
            cval = _safe_float_value(child)
            if cval is None:
                continue
            pid = parent.id
            parent_obj[pid] = parent
            parent_max[pid] = max(parent_max.get(pid, float("-inf")), cval)

        for pid, y in parent_max.items():
            self._m[pid] = max(self._m.get(pid, y), y)
            parent = parent_obj[pid]
            anc_ids = [pid] + [str(p["id"]) for p in (parent.parents or []) if p.get("id")]
            for aid in anc_ids:
                self._n[aid] = self._n.get(aid, 0) + 1
            self._T += 1

        # Filter top-k per parent and apply length / exact-duplicate checks.
        states, parent_states = self._filter_topk_per_parent(
            states, parent_states, self.topk_children
        )
        existing = {self._get_construction_key(s) for s in self._states}
        existing.discard(None)

        limits = (
            getattr(self.env_type, "construction_length_limits", None)
            if self.env_type is not None
            else None
        )
        max_len = (
            getattr(self.env_type, "max_construction_len", None)
            if self.env_type is not None
            else None
        )

        new_states: list[State] = []
        for child, parent in zip(states, parent_states):
            if _safe_float_value(child) is None:
                continue
            if limits and child.construction:
                lo, hi = limits
                if not (lo <= len(child.construction) <= hi):
                    continue
            if max_len is not None and child.construction and len(child.construction) > max_len:
                continue
            key = self._get_construction_key(child)
            if key is not None and key in existing:
                continue
            self._set_parent_info(child, parent)
            new_states.append(child)
            if key is not None:
                existing.add(key)

        if not new_states:
            return

        with self._lock:
            for child in new_states:
                self._append_state_indexed(child)
            if save:
                self._finalize_and_save(step)

    def _evict_if_needed(self) -> None:
        """Evict excess states prioritizing redundant clones over unique stepping stones."""
        if len(self._states) <= self.max_buffer_size:
            return

        initial_ids = {s.id for s in self._initial_states}
        use_dense = (
            len(self._states) <= self._dense_limit
            and self._overlap_cap >= len(self._states)
        )

        # Work on a compact dense submatrix during the eviction loop so each single
        # eviction immediately updates max-neighbor similarities for the survivors.
        if use_dense:
            cur_n = len(self._states)
            mat = self._overlap_matrix[:cur_n, :cur_n].copy()
            ex_mat = (
                self._excess_matrix[:cur_n, :cur_n].copy()
                if self._excess_sim_tau == self.sim_tau
                else None
            )
        else:
            mat = None
            ex_mat = None

        while len(self._states) > self.max_buffer_size:
            n = len(self._states)
            evictable = [i for i, s in enumerate(self._states) if s.id not in initial_ids]
            if not evictable:
                evictable = list(range(n))

            redundant: list[int] = []
            if self.dup_tau <= 1.0 and n > 1:
                if mat is not None:
                    max_overlaps = np.max(mat, axis=1)
                    lens = np.asarray(self._coord_lens, dtype=np.float64)
                    max_sims = max_overlaps.astype(np.float64) / lens
                    redundant = [i for i in evictable if max_sims[i] >= self.dup_tau]
                else:
                    self._rebuild_inv_index()
                    for i in evictable:
                        sims_i = self._similarities(i)
                        if sims_i.size > 0 and float(np.max(sims_i)) >= self.dup_tau:
                            redundant.append(i)

            pool = redundant if redundant else evictable

            def _evict_key(slot: int) -> tuple[float, int, str]:
                s = self._states[slot]
                v = _safe_float_value(s)
                val_key = v if v is not None else float("-inf")
                return (val_key, -int(s.timestep), str(s.id))

            victim = min(pool, key=_evict_key)

            self._states.pop(victim)
            self._coords.pop(victim)
            self._coord_lens.pop(victim)
            if mat is not None:
                keep_mask = np.ones(n, dtype=bool)
                keep_mask[victim] = False
                mat = mat[keep_mask][:, keep_mask]
                if ex_mat is not None:
                    ex_mat = ex_mat[keep_mask][:, keep_mask]

        # Re-synchronize inverted index and dense similarity buffers after all evictions.
        self._rebuild_inv_index()
        final_n = len(self._states)
        if mat is not None and final_n <= self._dense_limit:
            cap = min(self._dense_limit, max(64, final_n))
            buf = np.zeros((cap, cap), dtype=np.int16)
            buf[:final_n, :final_n] = mat
            self._overlap_matrix = buf
            self._overlap_cap = cap
            if ex_mat is not None:
                ex_buf = np.zeros((cap, cap), dtype=np.float64)
                ex_buf[:final_n, :final_n] = ex_mat
                self._excess_matrix = ex_buf
                self._excess_sim_tau = self.sim_tau
            else:
                self._recompute_excess_from_overlap()
        else:
            self._rebuild_all_indices()

    def _finalize_and_save(self, step: int | None = None) -> None:
        self._evict_if_needed()
        if step is not None:
            self._current_step = step
        self._save(self._current_step)

    def flush(self, step: int | None = None) -> None:
        """Filter per-parent top-k children, evict overflow, and persist checkpoint."""
        with self._lock:
            if self.topk_children > 0 and self._states:
                by_parent: dict[str, list[int]] = {}
                no_parent_idx: list[int] = []
                for idx, s in enumerate(self._states):
                    pid = s.parents[0]["id"] if s.parents else None
                    if pid:
                        by_parent.setdefault(pid, []).append(idx)
                    else:
                        no_parent_idx.append(idx)
                filtered_idx: list[int] = []
                for child_indices in by_parent.values():
                    child_indices.sort(
                        key=lambda i: (
                            -(
                                _safe_float_value(self._states[i])
                                if _safe_float_value(self._states[i]) is not None
                                else float("-inf")
                            ),
                            int(self._states[i].timestep),
                            str(self._states[i].id),
                        )
                    )
                    filtered_idx.extend(child_indices[: self.topk_children])
                keep_idx = no_parent_idx + filtered_idx
                if len(keep_idx) != len(self._states):
                    old_n = len(self._states)
                    use_dense = old_n <= self._dense_limit and self._overlap_cap >= old_n
                    keep_arr = np.asarray(keep_idx, dtype=np.int64)
                    self._states = [self._states[i] for i in keep_idx]
                    self._coords = [self._coords[i] for i in keep_idx]
                    self._coord_lens = [self._coord_lens[i] for i in keep_idx]
                    self._rebuild_inv_index()
                    new_n = len(self._states)
                    if use_dense and new_n <= self._dense_limit:
                        cap = min(self._dense_limit, max(64, new_n))
                        ov_buf = np.zeros((cap, cap), dtype=np.int16)
                        ov_buf[:new_n, :new_n] = self._overlap_matrix[np.ix_(keep_arr, keep_arr)]
                        self._overlap_matrix = ov_buf
                        self._overlap_cap = cap
                        if self._excess_sim_tau == self.sim_tau:
                            ex_buf = np.zeros((cap, cap), dtype=np.float64)
                            ex_buf[:new_n, :new_n] = self._excess_matrix[np.ix_(keep_arr, keep_arr)]
                            self._excess_matrix = ex_buf
                        else:
                            self._recompute_excess_from_overlap()
                    else:
                        self._rebuild_all_indices()
            self._finalize_and_save(step)

    def record_failed_rollout(self, parent: State) -> None:
        """Increment visit counts along parent lineage on a failed rollout."""
        anc_ids = [parent.id] + [str(p["id"]) for p in (parent.parents or []) if p.get("id")]
        for aid in anc_ids:
            self._n[aid] = self._n.get(aid, 0) + 1
        self._T += 1

    def reload_from_step(self, step: int) -> None:
        """Reload sampler state and rebuild coordinate indices from a saved step."""
        with self._lock:
            self._states = []
            self._initial_states = []
            self._current_step = step
            self._load(step)
            if not self._states and self.env_type is not None and self.batch_size > 0:
                for _ in range(self.batch_size):
                    state = create_initial_state(self.env_type, self.problem_type)
                    self._initial_states.append(state)
                    self._append_state_indexed(state)

    # ------------------------------------------------------------------
    # Diagnostics and diversity metrics
    # ------------------------------------------------------------------
    def compute_diversity_metrics(self, basin_sim_threshold: float = 0.7, top_k: int = 50) -> dict[str, float | int]:
        """Compute archive basin count and top-k mean pairwise coordinate similarity."""
        n = len(self._states)
        if n == 0:
            return {
                "unique_basins_07": 0,
                "mean_top50_pairwise_sim": 0.0,
            }

        # Deterministic order by descending value for greedy maximal independent set.
        order = sorted(
            range(n),
            key=lambda i: (
                -(_safe_float_value(self._states[i]) if _safe_float_value(self._states[i]) is not None else float("-inf")),
                int(self._states[i].timestep),
                str(self._states[i].id),
            ),
        )

        use_dense = n <= self._dense_limit and self._overlap_cap >= n

        # Greedy maximal independent set where pairwise symmetric similarity < basin_sim_threshold.
        selected: list[int] = []
        for idx in order:
            is_distinct = True
            if use_dense:
                len_i = float(self._coord_lens[idx])
                for s_idx in selected:
                    ov = float(self._overlap_matrix[idx, s_idx])
                    sim_sym = max(ov / len_i, ov / float(self._coord_lens[s_idx]))
                    if sim_sym >= basin_sim_threshold:
                        is_distinct = False
                        break
            else:
                sims_i = self._similarities(idx)
                for s_idx in selected:
                    if float(sims_i[s_idx]) >= basin_sim_threshold:
                        is_distinct = False
                        break
            if is_distinct:
                selected.append(idx)

        # Mean pairwise similarity among the top-k highest-scoring states.
        top_slots = order[: min(top_k, n)]
        m = len(top_slots)
        if m <= 1:
            mean_top_sim = 0.0
        elif use_dense:
            idx_arr = np.asarray(top_slots, dtype=np.int64)
            sub_ov = self._overlap_matrix[np.ix_(idx_arr, idx_arr)].astype(np.float64)
            sub_lens = np.asarray([float(self._coord_lens[i]) for i in top_slots], dtype=np.float64)
            sub_sim = sub_ov / sub_lens[:, None]
            # Average over all ordered off-diagonal pairs (i != j).
            total_sum = float(np.sum(sub_sim) - np.trace(sub_sim))
            mean_top_sim = total_sum / float(m * (m - 1))
        else:
            sim_sum = 0.0
            for i_slot in top_slots:
                sims_i = self._similarities(i_slot)
                for j_slot in top_slots:
                    if i_slot != j_slot:
                        sim_sum += float(sims_i[j_slot])
            mean_top_sim = sim_sum / float(m * (m - 1))

        return {
            "unique_basins_07": int(len(selected)),
            "mean_top50_pairwise_sim": float(mean_top_sim),
        }

    def get_sample_stats(self) -> dict[str, Any]:
        """Return summary statistics compatible with PUCTSampler.get_sample_stats()."""
        def _stats(values: list[Any], prefix: str) -> dict[str, float]:
            arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
            if arr.size == 0:
                return {}
            return {
                f"{prefix}/mean": float(np.mean(arr)),
                f"{prefix}/std": float(np.std(arr)),
                f"{prefix}/min": float(np.min(arr)),
                f"{prefix}/max": float(np.max(arr)),
            }

        buffer_values = [_safe_float_value(s) for s in self._states]
        buffer_timesteps = [s.timestep for s in self._states]
        buffer_constr_lens = [
            len(s.construction) if hasattr(s, "construction") and s.construction else 0
            for s in self._states
        ]
        sampled_values = [_safe_float_value(s) for s in self._last_sampled_states]
        sampled_timesteps = [s.timestep for s in self._last_sampled_states]
        sampled_constr_lens = [
            len(s.construction) if hasattr(s, "construction") and s.construction else 0
            for s in self._last_sampled_states
        ]
        stats: dict[str, Any] = {
            "puct/buffer_size": len(self._states),
            "puct/sampled_size": len(self._last_sampled_states),
            "puct/T": self._T,
            "puct/scale_last": float(self._last_scale),
            "coord_puct/lam": self.lam,
            "coord_puct/sim_tau": self.sim_tau,
            "coord_puct/dup_tau": self.dup_tau,
            "coord_puct/n_eff_mean": float(self._last_n_eff_mean),
        }
        stats.update(_stats(buffer_values, "puct/buffer_value"))
        stats.update(_stats(buffer_timesteps, "puct/buffer_timestep"))
        stats.update(_stats(buffer_constr_lens, "puct/buffer_construction_len"))
        stats.update(_stats(sampled_values, "puct/sampled_value"))
        stats.update(_stats(sampled_timesteps, "puct/sampled_timestep"))
        stats.update(_stats(sampled_constr_lens, "puct/sampled_construction_len"))
        return stats

    def get_sample_table(self) -> tuple[list[str], list[tuple[Any, ...]]]:
        """Return tabular diagnostics compatible with PUCTSampler.get_sample_table()."""
        columns = [
            "buffer_idx",
            "timestep",
            "value",
            "terminal_value",
            "parent_value",
            "construction_len",
            "observation_len",
            "n",
            "Q",
            "P",
            "bonus",
            "score",
        ]
        rows: list[tuple[Any, ...]] = []
        if not self._last_sampled_states:
            return columns, rows
        indices = (
            self._last_sampled_indices
            if len(self._last_sampled_indices) == len(self._last_sampled_states)
            else [-1] * len(self._last_sampled_states)
        )
        stats = (
            self._last_puct_stats
            if len(self._last_puct_stats) == len(self._last_sampled_states)
            else [(0, 0.0, 0.0, 0.0, 0.0)] * len(self._last_sampled_states)
        )
        for idx, state, (n, q_val, p_val, bonus, score) in zip(
            indices, self._last_sampled_states, stats
        ):
            parent_val = state.parent_values[0] if state.parent_values else None
            constr = getattr(state, "construction", None)
            constr_len = len(constr) if constr is not None else 0
            obs_len = len(state.observation) if state.observation else 0
            rows.append(
                (
                    idx,
                    state.timestep,
                    state.value,
                    0,
                    parent_val,
                    constr_len,
                    obs_len,
                    n,
                    q_val,
                    p_val,
                    bonus,
                    score,
                )
            )
        return columns, rows
