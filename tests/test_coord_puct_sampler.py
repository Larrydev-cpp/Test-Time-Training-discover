"""Unit tests for CoordPUCTSampler and project_state_coords."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from ttt_discover.tinker_utils.coord_puct_sampler import (
    CoordPUCTSampler,
    project_state_coords,
)
from ttt_discover.tinker_utils.sampler import PUCTSampler
from ttt_discover.tinker_utils.state import State


def _make_wave_construction(freq: float, phase: float, n: int = 120, noise_std: float = 0.0, rng: np.random.Generator | None = None) -> list[float]:
    """Generate a smooth bounded 1D step-function construction in [0, 1]."""
    x = np.linspace(0.0, 1.0, n)
    arr = 0.5 + 0.35 * np.sin(2.0 * np.pi * freq * x + phase)
    if noise_std > 0.0 and rng is not None:
        arr = arr + rng.normal(0.0, noise_std, size=n)
    return np.clip(arr, 0.0, 1.0).tolist()


def test_deterministic_rank_prior_issue22() -> None:
    """Inserting equal-value states in 5 random orders yields identical P(i) and sampling."""
    rng = np.random.default_rng(42)
    base_states = [
        State(
            timestep=i % 4,
            construction=_make_wave_construction(1.0 + 0.5 * i, 0.2 * i),
            code="",
            value=[0.5, 0.5, 0.5, 0.8, 0.8, 0.2, 0.2, 0.9, 0.9, 0.5, 0.8, 0.1][i],
            id=f"state_{i:02d}",
        )
        for i in range(12)
    ]

    ref_priors: dict[str, float] | None = None
    ref_sampled_ids: list[str] | None = None

    for perm_idx in range(5):
        order = rng.permutation(len(base_states))
        sampler = CoordPUCTSampler(
            max_buffer_size=100,
            lam=0.5,
            sim_tau=0.25,
            dup_tau=0.85,
            topk_children=0,
        )
        shuffled = [
            State(
                timestep=base_states[k].timestep,
                construction=list(base_states[k].construction),
                code=base_states[k].code,
                value=base_states[k].value,
                id=base_states[k].id,
            )
            for k in order
        ]
        sampler.add_states(shuffled)

        entries = sampler.compute_state_scores()
        prior_map = {e["state"].id: e["P"] for e in entries}
        sampled_ids = [s.id for s in sampler.sample_states(4)]

        if ref_priors is None:
            ref_priors = prior_map
            ref_sampled_ids = sampled_ids
        else:
            assert set(prior_map.keys()) == set(ref_priors.keys())
            for sid, p_val in ref_priors.items():
                assert math.isclose(prior_map[sid], p_val, rel_tol=0.0, abs_tol=1e-15), (
                    f"Permutation {perm_idx} changed prior for {sid}: {prior_map[sid]} vs {p_val}"
                )
            assert sampled_ids == ref_sampled_ids, (
                f"Permutation {perm_idx} changed sampled order: {sampled_ids} vs {ref_sampled_ids}"
            )


def test_zero_lambda_matches_puct(tmp_path) -> None:
    """With lam=0.0 and dup_tau=1.01, scores match deterministic PUCT within < 1e-9."""
    states = [
        State(
            timestep=i,
            construction=_make_wave_construction(1.0 + 0.7 * i, 0.3 * i),
            code="",
            value=0.10 + 0.09 * i,
            id=f"s_{i:02d}",
        )
        for i in range(10)
    ]

    puct_c = 1.35
    sampler = CoordPUCTSampler(
        max_buffer_size=50,
        puct_c=puct_c,
        lam=0.0,
        sim_tau=0.25,
        dup_tau=1.01,
        include_initial_in_scale=True,
        topk_children=0,
    )
    sampler.add_states(states)

    # Simulate realistic visit counts and backed-up max values.
    sampler._n = {"s_09": 5, "s_08": 2, "s_03": 1}
    sampler._m = {"s_09": 0.99, "s_08": 0.87, "s_03": 0.42}
    sampler._T = 8

    entries = sampler.compute_state_scores()
    vals = np.array([s.value for s in states], dtype=np.float64)
    scale = max(float(vals.max() - vals.min()), 1e-6)
    n_total = len(states)
    order = sorted(
        range(n_total),
        key=lambda i: (-vals[i], int(states[i].timestep), str(states[i].id)),
    )
    ranks = np.empty(n_total, dtype=np.float64)
    for r, idx in enumerate(order):
        ranks[idx] = float(r)
    weights = n_total - ranks
    priors = weights / weights.sum()
    sqrt_t = math.sqrt(1.0 + sampler._T)

    entry_by_id = {e["state"].id: e for e in entries}
    for i, s in enumerate(states):
        n_i = sampler._n.get(s.id, 0)
        q_i = sampler._m.get(s.id, vals[i]) if n_i > 0 else vals[i]
        expected_score = q_i + puct_c * scale * priors[i] * sqrt_t / (1.0 + n_i)
        actual_score = entry_by_id[s.id]["score"]
        assert abs(actual_score - expected_score) < 1e-9

    # Also cross-check against upstream PUCTSampler on distinct values (include_initial_in_scale=False).
    class _DummyEnv:
        state_type = State

        @classmethod
        def create_initial_state(cls, problem_type: str = "") -> State:
            return states[0]

    puct = PUCTSampler(
        file_path=str(tmp_path / "puct.json"),
        env_type=_DummyEnv,
        max_buffer_size=50,
        batch_size=1,
        puct_c=puct_c,
        topk_children=0,
    )
    puct._states = list(states)
    puct._initial_states = [states[0]]
    puct._n = dict(sampler._n)
    puct._m = dict(sampler._m)
    puct._T = sampler._T

    coord_match = CoordPUCTSampler(
        max_buffer_size=50,
        puct_c=puct_c,
        lam=0.0,
        dup_tau=1.01,
        include_initial_in_scale=False,
        topk_children=0,
    )
    coord_match.add_states([states[0]], is_initial=True)
    coord_match.add_states(states[1:], is_initial=False)
    coord_match._n = dict(sampler._n)
    coord_match._m = dict(sampler._m)
    coord_match._T = sampler._T

    picked_puct = puct.sample_states(1)[0]
    picked_coord = coord_match.sample_states(1)[0]
    assert picked_coord.id == picked_puct.id
    assert abs(coord_match._last_puct_stats[0][4] - puct._last_puct_stats[0][4]) < 1e-9


def test_clone_suppression_shifts_exploration() -> None:
    """lam=0.5 raises n_eff across a 20-clone cluster and samples a distinct state much faster."""
    rng = np.random.default_rng(7)
    base_constr = _make_wave_construction(freq=2.0, phase=0.1, n=120)

    def _build_sampler(lam: float) -> tuple[CoordPUCTSampler, str, set[str]]:
        sampler = CoordPUCTSampler(
            max_buffer_size=100,
            puct_c=1.0,
            lam=lam,
            sim_tau=0.25,
            dup_tau=1.01,
            topk_children=0,
        )
        # Low-value seed provides realistic reward scale in the archive.
        seed_state = State(
            timestep=0,
            construction=_make_wave_construction(freq=13.0, phase=0.5, n=120),
            code="",
            value=0.10,
            id="seed_low",
        )
        root = State(timestep=1, construction=list(base_constr), code="", value=0.90, id="clone_root")
        clones = [
            State(
                timestep=i + 2,
                construction=np.clip(
                    np.asarray(base_constr) + rng.normal(0.0, 0.001, size=len(base_constr)),
                    0.0,
                    1.0,
                ).tolist(),
                code="",
                value=0.885 + 0.0005 * i,
                id=f"clone_{i:02d}",
            )
            for i in range(20)
        ]
        # Distinct basin with moderate competitive reward (low similarity to clone cluster).
        distinct = State(
            timestep=25,
            construction=_make_wave_construction(freq=7.0, phase=2.1, n=120),
            code="",
            value=0.86,
            id="distinct_basin",
        )
        sampler.add_states([seed_state, root] + clones + [distinct])
        clone_ids = {root.id} | {c.id for c in clones}
        return sampler, distinct.id, clone_ids

    base_sampler, distinct_id, clone_ids = _build_sampler(lam=0.0)
    coord_sampler, _, _ = _build_sampler(lam=0.5)

    # Check that clone cluster similarities are high while distinct basin similarity is low.
    sims_from_root = coord_sampler._similarities(1)
    assert float(np.mean(sims_from_root[2:22])) > 0.80
    assert float(sims_from_root[22]) < 0.25

    # Verify n_eff is markedly higher on clones under lam=0.5 than lam=0.0.
    base_entries = {e["state"].id: e for e in base_sampler.compute_state_scores()}
    coord_entries = {e["state"].id: e for e in coord_sampler.compute_state_scores()}
    assert base_entries["clone_root"]["n_eff"] == 0.0
    assert coord_entries["clone_root"]["n_eff"] > 5.0
    assert coord_entries[distinct_id]["n_eff"] < 0.5

    # Simulate rollouts that fail to improve (incrementing visit counts on sampled states).
    def _steps_until_distinct(sampler: CoordPUCTSampler, max_steps: int = 500) -> int:
        for step in range(1, max_steps + 1):
            picked = sampler.sample_states(1)[0]
            if picked.id == distinct_id:
                return step
            sampler.record_failed_rollout(picked)
        return max_steps + 1

    steps_base = _steps_until_distinct(base_sampler, max_steps=500)
    steps_coord = _steps_until_distinct(coord_sampler, max_steps=500)
    print(f"\n[Clone Suppression] steps_to_distinct: baseline={steps_base}, coord(lam=0.5)={steps_coord}")

    assert steps_coord < steps_base, (
        f"Expected lam=0.5 to reach distinct state faster: coord={steps_coord}, base={steps_base}"
    )
    assert steps_base > 2 * steps_coord, (
        f"Expected >2x speedup over clone-trapped baseline: coord={steps_coord}, base={steps_base}"
    )


def test_coord_aware_eviction_preserves_stepping_stone() -> None:
    """Under archive overflow, dup_tau=0.85 evicts redundant high-score clones and preserves unique stepping stone."""
    rng = np.random.default_rng(11)
    base_constr = _make_wave_construction(freq=2.0, phase=0.0, n=120)

    sampler = CoordPUCTSampler(
        max_buffer_size=5,
        lam=0.5,
        sim_tau=0.25,
        dup_tau=0.85,
        topk_children=0,
    )

    # 1 unique low-scoring stepping stone + 3 distinct medium states + 6 high-scoring near-clones.
    stepping_stone = State(
        timestep=0,
        construction=_make_wave_construction(freq=9.0, phase=1.7, n=120),
        code="",
        value=0.15,
        id="stepping_stone",
    )
    distinct_others = [
        State(
            timestep=1,
            construction=_make_wave_construction(freq=4.5, phase=0.8, n=120),
            code="",
            value=0.50,
            id="basin_a",
        ),
        State(
            timestep=2,
            construction=_make_wave_construction(freq=6.3, phase=2.4, n=120),
            code="",
            value=0.55,
            id="basin_b",
        ),
        State(
            timestep=3,
            construction=_make_wave_construction(freq=11.0, phase=0.2, n=120),
            code="",
            value=0.60,
            id="basin_c",
        ),
    ]
    clones = [
        State(
            timestep=10 + i,
            construction=np.clip(
                np.asarray(base_constr) + rng.normal(0.0, 0.0008, size=len(base_constr)),
                0.0,
                1.0,
            ).tolist(),
            code="",
            value=0.90 + 0.01 * i,
            id=f"high_clone_{i}",
        )
        for i in range(6)
    ]

    sampler.add_states([stepping_stone] + distinct_others + clones)

    assert len(sampler._states) == 5
    remaining_ids = {s.id for s in sampler._states}
    # The unique low-scoring stepping stone must survive.
    assert "stepping_stone" in remaining_ids
    # The highest-scoring representative of the clone cluster must survive, while redundant clones are evicted.
    assert "high_clone_5" in remaining_ids
    assert len(remaining_ids & {c.id for c in clones}) == 1

    # Verify inverted index and dense overlap matrix have zero slot drift after eviction.
    for slot in range(len(sampler._states)):
        sim_inv = sampler._similarities(slot)
        sim_mat = sampler._overlap_matrix[slot, : len(sampler._states)].astype(np.float64) / float(
            sampler._coord_lens[slot]
        )
        assert np.allclose(sim_inv, sim_mat, atol=1e-12)


def test_edge_cases(tmp_path) -> None:
    """Empty buffer, single element, equal rewards, None/NaN values, code-only AST, bad syntax, and flush/reload."""
    # 1. Empty buffer returns empty list without crashing.
    empty_sampler = CoordPUCTSampler(max_buffer_size=10, lam=0.5)
    assert empty_sampler.sample_states(3) == []
    assert empty_sampler.compute_state_scores() == []

    # 2. Single-element buffer works cleanly.
    single = State(timestep=0, construction=[0.1, 0.5, 0.9], code="", value=1.0, id="only")
    empty_sampler.add_states([single])
    picked = empty_sampler.sample_states(1)
    assert len(picked) == 1 and picked[0].id == "only"

    # 3. All-equal rewards (scale == 0 -> clamped to 1e-6).
    eq_sampler = CoordPUCTSampler(max_buffer_size=10, lam=0.5, topk_children=0)
    eq_states = [
        State(timestep=i, construction=_make_wave_construction(1.0 + i, 0.0), code="", value=0.42, id=f"eq_{i}")
        for i in range(4)
    ]
    eq_sampler.add_states(eq_states)
    picked_eq = eq_sampler.sample_states(2)
    assert len(picked_eq) == 2
    assert math.isclose(eq_sampler._last_scale, 1e-6, rel_tol=0.0, abs_tol=1e-15)

    # 4. construction=None relying only on valid Python code (including markdown fence).
    code_valid_1 = "```python\ndef solve(x):\n    total = 0\n    for i in range(x):\n        if i % 2 == 0:\n            total += i\n    return total\n```"
    code_valid_2 = "def compute(arr):\n    return [v * v for v in arr if v > 0]\n"
    s_code_1 = State(timestep=0, construction=None, code=code_valid_1, value=0.5, id="code_1")
    s_code_2 = State(timestep=1, construction=None, code=code_valid_2, value=0.6, id="code_2")
    c1 = project_state_coords(s_code_1)
    c2 = project_state_coords(s_code_2)
    assert c1.dtype == np.int32 and c1.size > 0 and np.all(np.diff(c1) > 0)
    assert c2.dtype == np.int32 and c2.size > 0 and np.all(np.diff(c2) > 0)

    # 5. Invalid Python syntax falls back cleanly without regex or crash.
    s_bad_syntax = State(
        timestep=2,
        construction=None,
        code="def broken(:\n    return [[[ invalid syntax ???",
        value=0.4,
        id="bad_syntax",
    )
    c_bad = project_state_coords(s_bad_syntax)
    assert c_bad.dtype == np.int32 and c_bad.size > 0 and np.all(np.diff(c_bad) > 0)

    # 6. None / NaN values and completely empty state do not crash scoring or sampling.
    s_none_val = State(timestep=3, construction=None, code="", value=None, id="none_val")
    s_nan_val = State(timestep=4, construction=[float("nan"), float("inf")], code="", value=float("nan"), id="nan_val")
    mixed_sampler = CoordPUCTSampler(
        file_path=str(tmp_path / "coord_sampler.json"),
        max_buffer_size=20,
        lam=0.5,
        topk_children=0,
    )
    mixed_sampler.add_states([s_code_1, s_code_2, s_bad_syntax, s_none_val, s_nan_val])
    sampled = mixed_sampler.sample_states(2)
    assert len(sampled) == 2
    assert all(s.id not in {"none_val", "nan_val"} for s in sampled)

    # 7. flush() and reload_from_step() round-trip compatibility.
    mixed_sampler.flush(step=3)
    reloaded = CoordPUCTSampler(
        file_path=str(tmp_path / "coord_sampler.json"),
        max_buffer_size=20,
        resume_step=3,
        lam=0.5,
        topk_children=0,
    )
    assert len(reloaded._states) == len(mixed_sampler._states)
    assert [s.id for s in reloaded.sample_states(2)] == [s.id for s in sampled]


def test_latency_benchmark() -> None:
    """At 1,000 states, _similarities() < 1.0 ms and sample_states() < 50 ms on CPU."""
    rng = np.random.default_rng(123)
    sampler = CoordPUCTSampler(
        max_buffer_size=1000,
        lam=0.5,
        sim_tau=0.25,
        dup_tau=0.85,
        topk_children=0,
    )
    x = np.linspace(0.0, 1.0, 100)
    states = [
        State(
            timestep=i,
            construction=np.clip(
                0.5 + 0.35 * np.sin(rng.uniform(1.0, 12.0) * x + rng.uniform(0.0, 2.0 * np.pi)),
                0.0,
                1.0,
            ).tolist(),
            code="",
            value=float(rng.random()),
            id=f"bench_{i:04d}",
        )
        for i in range(1000)
    ]
    sampler.add_states(states)

    # Measure single-slot O(k) inverted-index similarity query latency.
    t0 = time.perf_counter()
    sims = sampler._similarities(0)
    sim_ms = (time.perf_counter() - t0) * 1000.0
    assert sims.shape == (1000,)
    assert sims[0] == 0.0

    # Measure full sample_states() latency across 1,000 archive states.
    t0 = time.perf_counter()
    picked = sampler.sample_states(4)
    sample_ms = (time.perf_counter() - t0) * 1000.0
    assert len(picked) == 4

    print(
        f"\n[Latency Benchmark N=1000] _similarities={sim_ms:.3f} ms, sample_states={sample_ms:.3f} ms"
    )
    assert sim_ms < 1.0, f"_similarities() took {sim_ms:.3f} ms (limit: 1.0 ms)"
    assert sample_ms < 50.0, f"sample_states() took {sample_ms:.3f} ms (limit: 50.0 ms)"
