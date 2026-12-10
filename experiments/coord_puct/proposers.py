"""Dual-mode candidate proposers (CPU evolutionary + OpenAI-compatible LLM) using official verifiers."""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from typing import Any, Callable
import urllib.error
import urllib.request
import uuid

import numpy as np

from ttt_discover.tinker_utils.ac_helpers import evaluate_sequence_ac1, evaluate_sequence_ac2
from ttt_discover.tinker_utils.state import State


REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Official verifier loader (direct import with Tinker-free AST fallback)
# ---------------------------------------------------------------------------
def _load_functions_from_source(
    rel_path: str,
    func_names: list[str],
    extra_globals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load exact verbatim function definitions from an official repository source file via AST."""
    src_path = REPO_ROOT / rel_path
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))

    wanted = set(func_names)
    selected_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    selected_nodes.append(node)
                    break

    module_ast = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module_ast)
    ns: dict[str, Any] = {"np": np, "numpy": np}
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(module_ast, str(src_path), "exec"), ns)
    return ns


def load_official_verifiers() -> dict[str, Any]:
    """Load official verifier callables from examples/ without requiring Tinker."""
    verifiers: dict[str, Any] = {}

    # 1. Circle packing verifier from examples/circle_packing/env.py
    try:
        from examples.circle_packing.env import check_packing_correctness, validate_packing
        verifiers["validate_packing"] = validate_packing
        verifiers["check_packing_correctness"] = check_packing_correctness
    except Exception:
        ns = _load_functions_from_source(
            "examples/circle_packing/env.py",
            ["validate_packing", "check_packing_correctness"],
        )
        verifiers["validate_packing"] = ns["validate_packing"]
        verifiers["check_packing_correctness"] = ns["check_packing_correctness"]

    # 2. Erdos minimum overlap verifier from examples/erdos_min_overlap/env.py
    try:
        from examples.erdos_min_overlap.env import (
            evaluate_erdos_solution,
            verify_c5_solution,
            verify_erdos_solution,
        )
        verifiers["verify_c5_solution"] = verify_c5_solution
        verifiers["evaluate_erdos_solution"] = evaluate_erdos_solution
        verifiers["verify_erdos_solution"] = verify_erdos_solution
    except Exception:
        ns = _load_functions_from_source(
            "examples/erdos_min_overlap/env.py",
            ["verify_c5_solution", "evaluate_erdos_solution", "verify_erdos_solution"],
        )
        verifiers["verify_c5_solution"] = ns["verify_c5_solution"]
        verifiers["evaluate_erdos_solution"] = ns["evaluate_erdos_solution"]
        verifiers["verify_erdos_solution"] = ns["verify_erdos_solution"]

    # 3. Autocorrelation inequalities verifier from examples/ac_inequalities/env.py
    try:
        from examples.ac_inequalities.env import (
            evaluate_sequence_ac1 as env_ac1,
            evaluate_sequence_ac2 as env_ac2,
            verify_ac1_solution,
            verify_ac2_solution,
        )
        verifiers["evaluate_sequence_ac1"] = env_ac1
        verifiers["evaluate_sequence_ac2"] = env_ac2
        verifiers["verify_ac1_solution"] = verify_ac1_solution
        verifiers["verify_ac2_solution"] = verify_ac2_solution
    except Exception:
        ns = _load_functions_from_source(
            "examples/ac_inequalities/env.py",
            ["verify_ac1_solution", "verify_ac2_solution"],
            extra_globals={
                "evaluate_sequence_ac1": evaluate_sequence_ac1,
                "evaluate_sequence_ac2": evaluate_sequence_ac2,
            },
        )
        verifiers["evaluate_sequence_ac1"] = evaluate_sequence_ac1
        verifiers["evaluate_sequence_ac2"] = evaluate_sequence_ac2
        verifiers["verify_ac1_solution"] = ns["verify_ac1_solution"]
        verifiers["verify_ac2_solution"] = ns["verify_ac2_solution"]

    return verifiers


VERIFIERS = load_official_verifiers()


# ---------------------------------------------------------------------------
# Lightweight environment shims mirroring official constraints
# ---------------------------------------------------------------------------
class CirclePackingShim:
    env_name = "CirclePackingEnv"
    state_type = State
    max_construction_len = None
    construction_length_limits = None


class ErdosMinOverlapShim:
    env_name = "ErdosMinOverlapEnv"
    state_type = State
    max_construction_len = 1000
    construction_length_limits = None


class AC1Shim:
    env_name = "AutoCorrInequalityEnv"
    state_type = State
    max_construction_len = None
    construction_length_limits = (1000, 100000)


TASK_ENV_SHIMS: dict[str, type] = {
    "circle_packing": CirclePackingShim,
    "erdos_min_overlap": ErdosMinOverlapShim,
    "ac1": AC1Shim,
}


# ---------------------------------------------------------------------------
# Domain helpers: exact projections, fast inner polish, and official scoring
# ---------------------------------------------------------------------------
def _project_erdos_h(h: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {h in [0, 1]^n : sum(h) = n / 2}."""
    arr = np.asarray(h, dtype=np.float64)
    n = arr.size
    target = n / 2.0
    lo = float(np.min(arr)) - 1.0
    hi = float(np.max(arr))
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(arr - mid, 0.0, 1.0)))
        if s > target:
            lo = mid
        else:
            hi = mid
    proj = np.clip(arr - 0.5 * (lo + hi), 0.0, 1.0)
    # Exact final sum adjustment within [0, 1] box to prevent verifier rescaling overflow.
    diff = target - float(np.sum(proj))
    if abs(diff) > 1e-13:
        if diff > 0:
            slack = 1.0 - proj
            total_slack = float(np.sum(slack))
            if total_slack > 1e-12:
                proj = np.clip(proj + diff * (slack / total_slack), 0.0, 1.0)
        else:
            slack = proj
            total_slack = float(np.sum(slack))
            if total_slack > 1e-12:
                proj = np.clip(proj + diff * (slack / total_slack), 0.0, 1.0)
    return proj


def _erdos_c5_fast(h: np.ndarray) -> tuple[float, int]:
    """Compute exact Erdos C5 and maximizing correlation index."""
    n = h.size
    dx = 2.0 / n
    corr = np.correlate(h, 1.0 - h, mode="full") * dx
    k_star = int(np.argmax(corr))
    return float(corr[k_star]), k_star


def _erdos_polish(h: np.ndarray, steps: int, lr: float, rng: np.random.Generator) -> np.ndarray:
    """Short projected subgradient refinement on C5 = max_k (h * (1 - h))[k] * (2 / n)."""
    cur = _project_erdos_h(h)
    best = cur.copy()
    best_c5, _ = _erdos_c5_fast(cur)
    n = cur.size
    dx = 2.0 / n

    for t in range(steps):
        corr = np.correlate(cur, 1.0 - cur, mode="full") * dx
        max_val = float(np.max(corr))
        # Average subgradient over near-active peaks for smoother descent.
        active = np.flatnonzero(corr >= max_val - 2e-4)
        grad = np.zeros(n, dtype=np.float64)
        for k_star in active[:6]:
            shift = int(k_star) - (n - 1)
            # corr[k] = dx * sum_i h[i] * (1 - h[i - shift])
            # d/dh[i] = dx * ((1 - h[i - shift]) - h[i + shift])
            if shift >= 0:
                if shift < n:
                    grad[shift:] += 1.0 - cur[: n - shift]
                    grad[: n - shift] -= cur[shift:]
            else:
                s = -shift
                if s < n:
                    grad[: n - s] += 1.0 - cur[s:]
                    grad[s:] -= cur[: n - s]
        grad *= dx / max(1, min(6, active.size))
        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-12:
            break
        step_size = lr / math.sqrt(1.0 + 0.15 * t)
        cur = _project_erdos_h(cur - step_size * (grad / gnorm))
        c5_cur, _ = _erdos_c5_fast(cur)
        if c5_cur < best_c5:
            best_c5 = c5_cur
            best = cur.copy()
    return best


def score_erdos_construction(h_arr: np.ndarray) -> tuple[bool, float, float, list[float]]:
    """Verify and score an Erdos construction using the official verify_c5_solution."""
    h = _project_erdos_h(h_arr)
    n = int(h.size)
    if n < 10 or n > 1000:
        return False, float("-inf"), float("inf"), []
    c5, _ = _erdos_c5_fast(h)
    if not VERIFIERS["verify_erdos_solution"]((h, c5, n)):
        return False, float("-inf"), float("inf"), []
    verified_c5 = float(VERIFIERS["verify_c5_solution"](h, c5, n))
    # Sampler value is -C5 (higher = better), raw_score is C5 (lower = better).
    return True, -verified_c5, verified_c5, h.tolist()


def _ac1_conv_fft(a: np.ndarray) -> np.ndarray:
    """Fast exact discrete auto-convolution via FFT for inner proposer polish."""
    n = a.size
    out_len = 2 * n - 1
    fft_n = 1 << (out_len - 1).bit_length()
    spec = np.fft.rfft(a, n=fft_n)
    conv = np.fft.irfft(spec * spec, n=fft_n)[:out_len]
    return np.maximum(conv, 0.0)


def _ac1_polish(a: np.ndarray, steps: int, lr: float) -> np.ndarray:
    """Short projected subgradient descent on AC1 upper bound 2*n*max(a*a)/(sum(a)^2)."""
    cur = np.clip(np.asarray(a, dtype=np.float64), 0.0, 1000.0)
    s_init = float(np.sum(cur))
    if s_init < 0.01:
        cur = np.ones_like(cur)
    else:
        cur = cur * (cur.size / s_init)
    cur = np.clip(cur, 0.0, 1000.0)

    n = cur.size
    conv = _ac1_conv_fft(cur)
    best = cur.copy()
    best_val = float(2.0 * n * float(np.max(conv)) / max(float(np.sum(cur)) ** 2, 1e-12))

    for t in range(steps):
        sum_a = float(np.sum(cur))
        if sum_a < 1e-6:
            break
        conv = _ac1_conv_fft(cur)
        max_b = float(np.max(conv))
        active = np.flatnonzero(conv >= max_b * 0.996)
        grad = np.zeros(n, dtype=np.float64)
        scale = 2.0 * n / (sum_a * sum_a)
        for k_star in active[:8]:
            k = int(k_star)
            i_lo = max(0, k - (n - 1))
            i_hi = min(n - 1, k)
            # For i in [i_lo, i_hi], j = k - i runs from (k - i_lo) down to (k - i_hi).
            j_hi = k - i_lo
            j_lo = k - i_hi
            if j_lo == 0:
                grad[i_lo : i_hi + 1] += 2.0 * cur[j_hi::-1]
            else:
                grad[i_lo : i_hi + 1] += 2.0 * cur[j_hi : j_lo - 1 : -1]
        grad /= float(max(1, min(8, active.size)))
        grad -= 2.0 * max_b / sum_a
        grad *= scale
        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-12:
            break
        step_size = lr / math.sqrt(1.0 + 0.2 * t)
        cur = np.clip(cur - step_size * (grad / gnorm), 0.0, 1000.0)
        s_cur = float(np.sum(cur))
        if s_cur < 0.05:
            break
        cur = np.clip(cur * (n / s_cur), 0.0, 1000.0)
        conv_new = _ac1_conv_fft(cur)
        val_new = float(2.0 * n * float(np.max(conv_new)) / max(float(np.sum(cur)) ** 2, 1e-12))
        if val_new < best_val:
            best_val = val_new
            best = cur.copy()
    return best


def score_ac1_construction(seq_arr: np.ndarray) -> tuple[bool, float, float, list[float]]:
    """Verify and score an AC1 construction using the official evaluate_sequence_ac1."""
    arr = np.clip(np.asarray(seq_arr, dtype=np.float64), 0.0, 1000.0)
    n = int(arr.size)
    # Respect AutoCorrInequalityEnv.construction_length_limits = (1000, 100000) (Issue #21).
    if not (1000 <= n <= 100000):
        return False, float("-inf"), float("inf"), []
    if float(np.sum(arr)) < 0.01:
        return False, float("-inf"), float("inf"), []
    # Normalize mean to 1.0 (AC1 is scale-invariant; keeps numbers well-conditioned).
    arr = np.clip(arr * (n / float(np.sum(arr))), 0.0, 1000.0)
    seq_list = arr.tolist()
    if not VERIFIERS["verify_ac1_solution"](seq_list):
        return False, float("-inf"), float("inf"), []
    raw_c1 = float(VERIFIERS["evaluate_sequence_ac1"](seq_list))
    if not math.isfinite(raw_c1):
        return False, float("-inf"), float("inf"), []
    return True, -raw_c1, raw_c1, seq_list


def _inflate_packing(
    centers: np.ndarray,
    radii: np.ndarray | None = None,
    relax_steps: int = 8,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Relax centers inside [0, 1]^2 and greedily inflate non-overlapping radii."""
    c = np.clip(np.asarray(centers, dtype=np.float64).copy(), 0.015, 0.985)
    n = c.shape[0]

    # Mild pairwise repulsion so circles spread out cleanly before radius assignment.
    for _ in range(relax_steps):
        diffs = c[:, None, :] - c[None, :, :]
        dist2 = np.sum(diffs * diffs, axis=-1)
        np.fill_diagonal(dist2, np.inf)
        dists = np.sqrt(dist2)
        nn_idx = np.argmin(dists, axis=1)
        nn_d = dists[np.arange(n), nn_idx]
        push = np.zeros_like(c)
        close = nn_d < 0.19
        if np.any(close):
            vec = c[close] - c[nn_idx[close]]
            norms = np.maximum(nn_d[close][:, None], 1e-6)
            push[close] = 0.025 * (0.19 - nn_d[close])[:, None] * (vec / norms)
        c = np.clip(c + push, 0.015, 0.985)

    # Compute exact pairwise distances and boundary clearances.
    diffs = c[:, None, :] - c[None, :, :]
    dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
    np.fill_diagonal(dists, np.inf)
    wall = np.minimum(np.minimum(c[:, 0], 1.0 - c[:, 0]), np.minimum(c[:, 1], 1.0 - c[:, 1]))

    # Start from half nearest-neighbor safe radii, then greedily expand in random/value order.
    r = np.minimum(wall, 0.5 * np.min(dists, axis=1))
    r = np.maximum(0.0, r - 1e-9)

    order = (
        rng.permutation(n)
        if rng is not None
        else np.argsort(-wall)
    )
    for _ in range(2):
        for i in order:
            max_r = min(float(wall[i]), float(np.min(dists[i] - r)))
            r[i] = max(0.0, max_r - 1e-9)

    # Final safety shrink to stay strictly inside verifier tolerance.
    r = np.maximum(0.0, r - 1e-8)
    return c, r


def score_circle_packing(centers: np.ndarray, radii: np.ndarray, num_circles: int = 26) -> tuple[bool, float, float, list[list[float]]]:
    """Verify and score a circle packing via the official check_packing_correctness."""
    c = np.asarray(centers, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    if not VERIFIERS["check_packing_correctness"](c, r, num_circles):
        return False, float("-inf"), float("-inf"), []
    total_r = float(np.sum(r))
    constr = np.column_stack([c, r]).tolist()
    return True, total_r, total_r, constr


# ---------------------------------------------------------------------------
# Initial state builders (seeded for paired-seed fairness across configs)
# ---------------------------------------------------------------------------
def make_initial_states(task: str, batch_size: int, seed: int) -> list[State]:
    """Create deterministic initial states matching each official environment's format."""
    rng = np.random.default_rng(seed * 1009 + 17)
    states: list[State] = []

    if task == "erdos_min_overlap":
        for i in range(batch_size):
            n_points = int(rng.integers(80, 160))
            base = np.ones(n_points, dtype=np.float64) * 0.5
            pert = rng.uniform(-0.4, 0.4, size=n_points)
            pert -= float(np.mean(pert))
            h = _project_erdos_h(base + pert)
            ok, val, _, constr = score_erdos_construction(h)
            assert ok, "Initial Erdos state must be valid"
            states.append(
                State(
                    timestep=-1,
                    construction=constr,
                    code="",
                    value=val,
                    id=f"init_erdos_s{seed}_{i}",
                )
            )
    elif task == "ac1":
        for i in range(batch_size):
            # Official length limit is [1000, 100000]; start at 1000..1200 for fast CPU sweeps.
            n_points = int(rng.integers(1000, 1201))
            x = np.linspace(0.0, 1.0, n_points)
            # Mild random smooth initialization so seeds start from distinct non-degenerate profiles.
            freq = float(rng.uniform(1.0, 4.0))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            seq = np.clip(1.0 + 0.35 * np.sin(2.0 * np.pi * freq * x + phase) + rng.uniform(-0.15, 0.15, n_points), 0.05, 10.0)
            ok, val, _, constr = score_ac1_construction(seq)
            assert ok, "Initial AC1 state must be valid"
            states.append(
                State(
                    timestep=-1,
                    construction=constr,
                    code="",
                    value=val,
                    id=f"init_ac1_s{seed}_{i}",
                )
            )
    elif task == "circle_packing":
        num_circles = 26
        for i in range(batch_size):
            gx, gy = np.meshgrid(np.linspace(0.10, 0.90, 5), np.linspace(0.10, 0.90, 5))
            pts = np.vstack([np.column_stack([gx.ravel(), gy.ravel()]), [[0.5, 0.5]]])
            pts = np.clip(pts + rng.normal(0.0, 0.03, size=pts.shape), 0.03, 0.97)
            c, r = _inflate_packing(pts, relax_steps=6, rng=rng)
            ok, val, _, constr = score_circle_packing(c, r, num_circles=num_circles)
            assert ok, "Initial CirclePacking state must be valid"
            states.append(
                State(
                    timestep=-1,
                    construction=constr,
                    code="",
                    value=val,
                    id=f"init_cp_s{seed}_{i}",
                )
            )
    else:
        raise ValueError(f"Unsupported task: {task}")

    return states


# ---------------------------------------------------------------------------
# Mode A: Pure-CPU Evolutionary Proposer
# ---------------------------------------------------------------------------
class EvolutionaryProposer:
    """Pure-CPU structured evolutionary proposer simulating local fine-tuning and basin jumps."""

    def __init__(self, task: str, seed: int = 0):
        if task not in TASK_ENV_SHIMS:
            raise ValueError(f"Unsupported task: {task}")
        self.task = task
        self.rng = np.random.default_rng(seed * 7919 + 31)
        self._counter = 0

    def _next_id(self, step: int) -> str:
        self._counter += 1
        return f"{self.task}_t{step:04d}_{self._counter:06d}"

    def _propose_erdos_one(self, parent: State, step: int) -> State | None:
        arr = np.asarray(parent.construction, dtype=np.float64)
        n = arr.size
        rng = self.rng
        u = float(rng.random())

        if u < 0.45:
            # Local fine-tuning: small jitter + short subgradient polish in current basin.
            sigma = float(rng.choice([0.004, 0.01, 0.025]))
            cand = arr + rng.normal(0.0, sigma, size=n)
            cand = _erdos_polish(cand, steps=int(rng.integers(4, 12)), lr=float(rng.uniform(0.04, 0.15)), rng=rng)
        elif u < 0.65:
            # Contiguous block perturbation or segment swap.
            cand = arr.copy()
            w = max(2, int(n * rng.uniform(0.04, 0.20)))
            a = int(rng.integers(0, max(1, n - w)))
            if rng.random() < 0.5:
                cand[a : a + w] += rng.uniform(-0.25, 0.25)
            else:
                b = int(rng.integers(0, max(1, n - w)))
                seg_a = cand[a : a + w].copy()
                cand[a : a + w] = cand[b : b + w]
                cand[b : b + w] = seg_a
            cand = _erdos_polish(cand, steps=6, lr=0.10, rng=rng)
        elif u < 0.80:
            # Local smoothing or contrast sharpening around 0.5.
            if rng.random() < 0.5:
                k = int(rng.choice([3, 5, 7]))
                kernel = np.ones(k, dtype=np.float64) / k
                cand = np.convolve(np.pad(arr, k // 2, mode="edge"), kernel, mode="valid")
            else:
                gain = float(rng.uniform(1.15, 2.2))
                cand = 0.5 + np.tanh(gain * (arr - 0.5)) * 0.5
            cand = _erdos_polish(cand, steps=6, lr=0.08, rng=rng)
        elif u < 0.92:
            # Multi-segment recombination & asymmetric re-binning (with optional resolution change).
            n_segs = int(rng.integers(3, 8))
            cuts = np.sort(rng.choice(np.arange(1, n), size=min(n_segs - 1, n - 1), replace=False))
            segs = np.split(arr, cuts)
            perm = rng.permutation(len(segs))
            rebuilt = []
            for idx in perm:
                seg = segs[int(idx)]
                if rng.random() < 0.4:
                    seg = seg[::-1]
                rebuilt.append(seg)
            cand = np.concatenate(rebuilt)
            # Asymmetric warp or resolution resample inside [80, 320].
            new_n = int(np.clip(n + int(rng.integers(-24, 32)), 80, 320))
            alpha = float(rng.uniform(0.75, 1.35))
            x_old = np.linspace(0.0, 1.0, cand.size)
            x_new = np.linspace(0.0, 1.0, new_n) ** alpha
            cand = np.interp(x_new, x_old, cand)
            cand = _erdos_polish(cand, steps=8, lr=0.12, rng=rng)
        else:
            # Basin-hopping structural jump: new multi-block / harmonic step template.
            new_n = int(rng.choice([100, 128, 160, 200, 256]))
            x = np.linspace(0.0, 1.0, new_n)
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Asymmetric multi-interval step pattern.
                n_blocks = int(rng.integers(3, 9))
                edges = np.sort(rng.uniform(0.05, 0.95, size=n_blocks - 1))
                levels = rng.uniform(0.0, 1.0, size=n_blocks)
                cand = np.empty(new_n, dtype=np.float64)
                idx_bins = np.searchsorted(edges, x)
                cand = levels[idx_bins]
            elif mode == 1:
                # Symmetric/asymmetric boundary-heavy step function inspired by overlap structure.
                c1 = float(rng.uniform(0.15, 0.35))
                c2 = float(rng.uniform(0.60, 0.85))
                cand = np.where((x < c1) | (x > c2), rng.uniform(0.7, 1.0), rng.uniform(0.0, 0.35))
                cand += 0.15 * np.sin(2.0 * np.pi * rng.uniform(1.0, 5.0) * x + rng.uniform(0.0, 2.0 * np.pi))
            else:
                # Blend fresh harmonic basis with resampled parent.
                parent_res = np.interp(x, np.linspace(0.0, 1.0, n), arr)
                harm = 0.5 + 0.35 * np.cos(2.0 * np.pi * rng.uniform(1.0, 6.0) * x + rng.uniform(0.0, 2.0 * np.pi))
                w_blend = float(rng.uniform(0.35, 0.75))
                cand = w_blend * harm + (1.0 - w_blend) * parent_res
            cand = _erdos_polish(cand, steps=12, lr=0.15, rng=rng)

        ok, val, raw_c5, constr = score_erdos_construction(cand)
        if not ok:
            return None
        return State(
            timestep=step,
            construction=constr,
            code="",
            value=val,
            id=self._next_id(step),
            observation=f"C5={raw_c5:.6f}",
        )

    def _propose_ac1_one(self, parent: State, step: int) -> State | None:
        arr = np.asarray(parent.construction, dtype=np.float64)
        n = arr.size
        rng = self.rng
        u = float(rng.random())

        if u < 0.45:
            # Local fine-tuning: mild perturbation + fast FFT subgradient polish.
            sigma = float(rng.choice([0.008, 0.025, 0.06]))
            cand = np.maximum(0.0, arr * (1.0 + rng.normal(0.0, sigma, size=n)) + rng.normal(0.0, sigma * 0.25, size=n))
            cand = _ac1_polish(cand, steps=int(rng.integers(5, 14)), lr=float(rng.uniform(0.15, 0.55)))
        elif u < 0.65:
            # Contiguous block scaling / support sparsification (zeroing or boosting a band).
            cand = arr.copy()
            w = max(8, int(n * rng.uniform(0.02, 0.14)))
            a = int(rng.integers(0, max(1, n - w)))
            if rng.random() < 0.45:
                cand[a : a + w] *= float(rng.uniform(0.0, 0.35))
            elif rng.random() < 0.75:
                cand[a : a + w] = cand[a : a + w] * float(rng.uniform(1.2, 2.2)) + float(rng.uniform(0.05, 0.4))
            else:
                b = int(rng.integers(0, max(1, n - w)))
                seg = cand[a : a + w].copy()
                cand[a : a + w] = cand[b : b + w]
                cand[b : b + w] = seg
            cand = _ac1_polish(cand, steps=8, lr=0.35)
        elif u < 0.80:
            # Smoothing or power-law sharpening.
            if rng.random() < 0.5:
                k = int(rng.choice([5, 9, 15]))
                kernel = np.ones(k, dtype=np.float64) / k
                cand = np.convolve(np.pad(arr, k // 2, mode="edge"), kernel, mode="valid")
            else:
                gamma = float(rng.uniform(0.65, 1.65))
                cand = np.power(np.maximum(arr, 0.0), gamma)
            cand = _ac1_polish(cand, steps=7, lr=0.30)
        elif u < 0.92:
            # Multi-segment recombination & asymmetric re-binning while preserving n in [1000, 1400].
            n_segs = int(rng.integers(4, 10))
            cuts = np.sort(rng.choice(np.arange(1, n), size=n_segs - 1, replace=False))
            segs = np.split(arr, cuts)
            perm = rng.permutation(len(segs))
            rebuilt = [segs[int(i)][::-1] if rng.random() < 0.4 else segs[int(i)] for i in perm]
            cand = np.concatenate(rebuilt)
            new_n = int(np.clip(n + int(rng.integers(-100, 120)), 1000, 1400))
            alpha = float(rng.uniform(0.75, 1.35))
            x_old = np.linspace(0.0, 1.0, cand.size)
            x_new = np.linspace(0.0, 1.0, new_n) ** alpha
            cand = np.interp(x_new, x_old, cand)
            cand = _ac1_polish(cand, steps=10, lr=0.40)
        else:
            # Basin-hopping structural jump: sparse multi-peak / asymmetric step template.
            new_n = int(rng.choice([1000, 1024, 1100, 1200]))
            x = np.linspace(0.0, 1.0, new_n)
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Multi-band sparse step function (strong basins for AC1 have strategic zero gaps).
                n_blocks = int(rng.integers(5, 14))
                edges = np.sort(rng.uniform(0.04, 0.96, size=n_blocks - 1))
                levels = np.where(rng.random(n_blocks) < 0.35, 0.0, rng.uniform(0.2, 2.5, size=n_blocks))
                if float(np.sum(levels)) < 0.1:
                    levels[0] = 1.0
                cand = levels[np.searchsorted(edges, x)]
            elif mode == 1:
                # Edge-weighted asymmetric profile with oscillatory modulation.
                tilt = float(rng.uniform(-1.5, 1.5))
                freq = float(rng.uniform(1.5, 6.5))
                phase = float(rng.uniform(0.0, 2.0 * np.pi))
                cand = np.maximum(0.0, np.exp(tilt * (x - 0.5)) * (0.6 + 0.6 * np.cos(2.0 * np.pi * freq * x + phase)))
            else:
                # Convex blend of parent and a fresh multi-Gaussian mixture.
                parent_res = np.interp(x, np.linspace(0.0, 1.0, n), arr)
                fresh = np.zeros(new_n, dtype=np.float64)
                for _ in range(int(rng.integers(3, 8))):
                    mu = float(rng.uniform(0.02, 0.98))
                    sig = float(rng.uniform(0.02, 0.12))
                    amp = float(rng.uniform(0.4, 2.0))
                    fresh += amp * np.exp(-0.5 * ((x - mu) / sig) ** 2)
                w_blend = float(rng.uniform(0.4, 0.8))
                cand = w_blend * fresh + (1.0 - w_blend) * parent_res
            cand = _ac1_polish(cand, steps=14, lr=0.45)

        ok, val, raw_c1, constr = score_ac1_construction(cand)
        if not ok:
            return None
        return State(
            timestep=step,
            construction=constr,
            code="",
            value=val,
            id=self._next_id(step),
            observation=f"AC1={raw_c1:.6f}",
        )

    def _propose_circle_packing_one(self, parent: State, step: int) -> State | None:
        arr = np.asarray(parent.construction, dtype=np.float64)
        centers = arr[:, :2].copy()
        n = centers.shape[0]
        rng = self.rng
        u = float(rng.random())

        if u < 0.55:
            # Local micro-jitter of 1..5 circles + inflation.
            k = int(rng.integers(1, 6))
            idx = rng.choice(n, size=k, replace=False)
            sigma = float(rng.choice([0.004, 0.012, 0.028]))
            centers[idx] += rng.normal(0.0, sigma, size=(k, 2))
            c, r = _inflate_packing(centers, relax_steps=int(rng.integers(2, 8)), rng=rng)
        elif u < 0.82:
            # Boundary-hugging / gap-filling relocation of smallest circles.
            radii = arr[:, 2]
            smallest = np.argsort(radii)[: int(rng.integers(2, 6))]
            for i in smallest:
                if rng.random() < 0.5:
                    centers[i] = rng.uniform(0.05, 0.95, size=2)
                else:
                    # Push toward a random corner/edge.
                    centers[i] = np.clip(centers[i] + rng.normal(0.0, 0.08, size=2), 0.03, 0.97)
            c, r = _inflate_packing(centers, relax_steps=8, rng=rng)
        else:
            # Structural basin jump: hexagonal or staggered lattice + jitter.
            rows = int(rng.choice([5, 6]))
            pts = []
            for row in range(rows):
                y = 0.08 + 0.84 * (row / max(1, rows - 1))
                offset = 0.07 if (row % 2 == 1) else 0.0
                cols = 5 if rows == 5 else (5 if row % 2 == 0 else 4)
                xs = np.linspace(0.08 + offset, 0.92 - offset, cols)
                for x in xs:
                    pts.append([x, y])
            pts_arr = np.asarray(pts, dtype=np.float64)
            if pts_arr.shape[0] > n:
                pts_arr = pts_arr[:n]
            while pts_arr.shape[0] < n:
                pts_arr = np.vstack([pts_arr, rng.uniform(0.08, 0.92, size=(1, 2))])
            pts_arr += rng.normal(0.0, 0.025, size=pts_arr.shape)
            c, r = _inflate_packing(pts_arr, relax_steps=10, rng=rng)

        ok, val, raw_sum, constr = score_circle_packing(c, r, num_circles=n)
        if not ok:
            return None
        return State(
            timestep=step,
            construction=constr,
            code="",
            value=val,
            id=self._next_id(step),
            observation=f"sum_radii={raw_sum:.6f}",
        )

    def propose(self, parent: State, num_rollouts: int, step: int) -> list[State]:
        """Generate up to num_rollouts verified child states from parent."""
        children: list[State] = []
        for _ in range(num_rollouts):
            if self.task == "erdos_min_overlap":
                child = self._propose_erdos_one(parent, step)
            elif self.task == "ac1":
                child = self._propose_ac1_one(parent, step)
            elif self.task == "circle_packing":
                child = self._propose_circle_packing_one(parent, step)
            else:
                raise ValueError(f"Unsupported task: {self.task}")
            if child is not None:
                children.append(child)
        return children


# ---------------------------------------------------------------------------
# Mode B: OpenAI-Compatible LLM Proposer (Issue #17)
# ---------------------------------------------------------------------------
def extract_last_python_codeblock(text: str) -> str:
    """Extract the last fenced Python code block using plain string ops (zero regex)."""
    if not text:
        return ""
    fence_open = "```python"
    pos = text.rfind(fence_open)
    if pos == -1:
        fence_open = "```"
        pos = text.rfind(fence_open)
        if pos == -1:
            return ""
    start = text.find("\n", pos)
    if start == -1:
        return ""
    body = text[start + 1 :]
    end = body.find("```")
    if end != -1:
        body = body[:end]
    return body.strip()


def build_official_prompt(task: str, parent: State) -> str:
    """Build task prompt reusing the official repository prompt templates."""
    if task == "erdos_min_overlap":
        state_ctx = parent.to_prompt(0.3808, metric_name="C5 bound", maximize=False)
        constr_len = len(parent.construction) if parent.construction else 0
        return (
            "You are an expert in harmonic analysis, numerical optimization, and mathematical discovery.\n"
            "Your task is to find an improved upper bound for the Erdos minimum overlap problem constant C5.\n"
            "Find a step function h: [0, 2] -> [0, 1] with sum(h) == n_points / 2 minimizing "
            "C5 = max(np.correlate(h, 1 - h, mode='full') * (2.0 / n_points)).\n"
            "Define `run(seed=42, budget_s=30, **kwargs)` returning `(h_values, c5_bound, n_points)` "
            "with n_points <= 1000. `initial_h_values` and `verify_c5_solution` are pre-imported.\n"
            f"Current construction length: {constr_len}.\n"
            f"{state_ctx}\n"
            "Return only the final Python program inside ```python ... ```."
        )
    if task == "ac1":
        from examples.ac_inequalities.prompt import AC1_EVAL_FUNCTION, AC1_LITERATURE
        state_ctx = parent.to_prompt(1.5030, metric_name="upper bound", maximize=False)
        constr_len = len(parent.construction) if parent.construction else 0
        return (
            "Act as an expert software developer and inequality specialist specializing in creating step functions.\n"
            "Generate a sequence of non-negative heights (length in [1000, 100000]) minimizing:\n"
            f"{AC1_EVAL_FUNCTION}\n\n{AC1_LITERATURE}\n\n"
            f"{state_ctx}\nLength of the construction: {constr_len}\n"
            "Define `propose_candidate(seed=42, budget_s=30, **kwargs)` returning a list[float]. "
            "`evaluate_sequence` and `height_sequence_1` are pre-imported.\n"
            "Return the final Python program inside ```python ... ```."
        )
    if task == "circle_packing":
        state_ctx = parent.to_prompt(2.636, metric_name="sum of radii", maximize=True)
        return (
            "You are an expert mathematician specializing in circle packing problems and computational geometry.\n"
            "Pack 26 circles in a unit square [0,1]x[0,1] to maximize the sum of radii.\n"
            f"{state_ctx}\n"
            "Define `run_packing() -> tuple[np.ndarray, np.ndarray, float]` returning `(centers, radii, sum_radii)`.\n"
            "Return the final Python program inside ```python ... ```."
        )
    raise ValueError(f"Unsupported task: {task}")


class OpenAICompatibleLLMProposer:
    """OpenAI-compatible HTTP LLM proposer supporting vLLM, Ollama, or commercial endpoints."""

    def __init__(
        self,
        task: str,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float = 0.8,
        max_tokens: int = 2048,
        eval_timeout: float = 30.0,
        request_fn: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]] | None = None,
    ):
        if task not in TASK_ENV_SHIMS:
            raise ValueError(f"Unsupported task: {task}")
        self.task = task
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.model_name = model_name or os.environ.get("MODEL_NAME") or "gpt-4o-mini"
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.eval_timeout = float(eval_timeout)
        self._request_fn = request_fn or self._default_http_post
        self._counter = 0

    @classmethod
    def is_configured(cls, api_key: str | None = None, base_url: str | None = None) -> bool:
        """Check whether an API key or explicit local OpenAI-compatible URL is configured."""
        key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        url = base_url if base_url is not None else os.environ.get("OPENAI_BASE_URL", "")
        return bool(key.strip()) or bool(url.strip())

    def _default_http_post(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _generate_code(self, prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        data = self._request_fn(url, payload, headers)
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        return extract_last_python_codeblock(content)

    def _execute_and_verify(self, code: str, parent: State, step: int) -> State | None:
        if not code.strip():
            return None

        entrypoint = {
            "erdos_min_overlap": "run",
            "ac1": "propose_candidate",
            "circle_packing": "run_packing",
        }[self.task]

        with tempfile.TemporaryDirectory() as tmpdir:
            code_path = Path(tmpdir) / "candidate.py"
            out_path = Path(tmpdir) / "result.pkl"
            in_path = Path(tmpdir) / "parent_constr.pkl"
            with open(in_path, "wb") as f:
                pickle.dump(parent.construction, f)

            preamble_lines = [
                "import numpy as np",
                "import pickle",
                f"with open({str(in_path)!r}, 'rb') as _f:\n    _parent_constr = pickle.load(_f)",
            ]
            if self.task == "erdos_min_overlap":
                preamble_lines.append("initial_h_values = np.array(_parent_constr, dtype=np.float64) if _parent_constr is not None else np.ones(100)*0.5")
                preamble_lines.append("from experiments.coord_puct.proposers import VERIFIERS")
                preamble_lines.append("verify_c5_solution = VERIFIERS['verify_c5_solution']")
                preamble_lines.append("evaluate_erdos_solution = VERIFIERS['evaluate_erdos_solution']")
            elif self.task == "ac1":
                preamble_lines.append("height_sequence_1 = list(_parent_constr) if _parent_constr is not None else [1.0]*1000")
                preamble_lines.append("from ttt_discover.tinker_utils.ac_helpers import evaluate_sequence_ac1 as evaluate_sequence")

            runner = (
                "\n".join(preamble_lines)
                + "\n\n"
                + code
                + "\n\n"
                + f"_res = {entrypoint}()\n"
                + f"with open({str(out_path)!r}, 'wb') as _of:\n    pickle.dump(_res, _of)\n"
            )
            code_path.write_text(runner, encoding="utf-8")

            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            try:
                proc = subprocess.run(
                    [sys.executable, str(code_path)],
                    capture_output=True,
                    text=True,
                    timeout=self.eval_timeout,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return None
            if proc.returncode != 0 or not out_path.exists():
                return None
            try:
                with open(out_path, "rb") as f:
                    output = pickle.load(f)
            except Exception:
                return None

        self._counter += 1
        sid = f"llm_{self.task}_t{step:04d}_{self._counter:06d}_{uuid.uuid4().hex[:6]}"
        if self.task == "erdos_min_overlap":
            if not VERIFIERS["verify_erdos_solution"](output):
                return None
            h_vals, c5_bound, n_pts = output
            c5_verified = float(VERIFIERS["verify_c5_solution"](h_vals, c5_bound, n_pts))
            return State(
                timestep=step,
                construction=np.asarray(h_vals, dtype=np.float64).tolist(),
                code=f"```python\n{code}\n```",
                value=-c5_verified,
                id=sid,
                observation=f"C5={c5_verified:.6f}",
            )
        if self.task == "ac1":
            if not isinstance(output, list) or not (1000 <= len(output) <= 100000):
                return None
            if not VERIFIERS["verify_ac1_solution"](output):
                return None
            c1 = float(VERIFIERS["evaluate_sequence_ac1"](output))
            if not math.isfinite(c1):
                return None
            return State(
                timestep=step,
                construction=[float(x) for x in output],
                code=f"```python\n{code}\n```",
                value=-c1,
                id=sid,
                observation=f"AC1={c1:.6f}",
            )
        if self.task == "circle_packing":
            try:
                centers, radii, _ = output
                centers = np.asarray(centers, dtype=np.float64)
                radii = np.asarray(radii, dtype=np.float64)
            except Exception:
                return None
            ok, val, raw_sum, constr = score_circle_packing(centers, radii, num_circles=26)
            if not ok:
                return None
            return State(
                timestep=step,
                construction=constr,
                code=f"```python\n{code}\n```",
                value=val,
                id=sid,
                observation=f"sum_radii={raw_sum:.6f}",
            )
        return None

    def propose(self, parent: State, num_rollouts: int, step: int) -> list[State]:
        """Request num_rollouts completions from the OpenAI-compatible backend and verify them."""
        prompt = build_official_prompt(self.task, parent)
        children: list[State] = []
        for _ in range(num_rollouts):
            try:
                code = self._generate_code(prompt)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
                continue
            child = self._execute_and_verify(code, parent, step)
            if child is not None:
                children.append(child)
        return children
