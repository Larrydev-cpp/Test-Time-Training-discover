"""Unified CLI runner for Tinker-free CoordPUCTSampler ablation experiments."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

from ttt_discover.tinker_utils.coord_puct_sampler import CoordPUCTSampler
from ttt_discover.tinker_utils.state import State

from experiments.coord_puct.proposers import (
    EvolutionaryProposer,
    OpenAICompatibleLLMProposer,
    TASK_ENV_SHIMS,
    make_initial_states,
)


@dataclass(frozen=True)
class SamplerConfig:
    name: str
    lam: float
    sim_tau: float
    dup_tau: float
    puct_c: float = 1.0
    include_initial_in_scale: bool = True


DEFAULT_CONFIGS: dict[str, SamplerConfig] = {
    "baseline_puct": SamplerConfig(name="baseline_puct", lam=0.0, sim_tau=0.25, dup_tau=1.01),
    "coord_coupling": SamplerConfig(name="coord_coupling", lam=0.5, sim_tau=0.25, dup_tau=1.01),
    "coord_full": SamplerConfig(name="coord_full", lam=0.5, sim_tau=0.25, dup_tau=0.85),
}


def build_grid_configs(
    lams: list[float],
    sim_taus: list[float],
    dup_taus: list[float],
    puct_c: float = 1.0,
) -> list[SamplerConfig]:
    """Build hyperparameter grid configurations for diagnostic sweeps."""
    configs: list[SamplerConfig] = []
    for lam in lams:
        for sim_tau in sim_taus:
            for dup_tau in dup_taus:
                dup_tag = "nodup" if dup_tau > 1.0 else f"dup{dup_tau:.2f}".replace(".", "")
                name = (
                    f"grid_lam{lam:.2f}_sim{sim_tau:.2f}_{dup_tag}".replace(".", "")
                )
                configs.append(
                    SamplerConfig(
                        name=name,
                        lam=lam,
                        sim_tau=sim_tau,
                        dup_tau=dup_tau,
                        puct_c=puct_c,
                    )
                )
    return configs


def _raw_score_from_value(task: str, best_value: float) -> float:
    """Convert higher-is-better sampler value to task-native raw metric."""
    if task in {"erdos_min_overlap", "ac1"}:
        return -best_value
    return best_value


def run_single_experiment(
    task: str,
    cfg: SamplerConfig,
    seed: int,
    steps: int,
    batch_size: int,
    group_size: int,
    topk_children: int,
    max_buffer_size: int,
    proposer_mode: str,
    output_dir: str,
    dim: int = 16384,
    k_active: int = 128,
) -> dict[str, Any]:
    """Run one (task, config, seed) trajectory and write per-step metrics to a JSONL file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{task}__{cfg.name}__seed{seed}.jsonl"

    env_shim = TASK_ENV_SHIMS[task]
    sampler = CoordPUCTSampler(
        file_path=None,
        env_type=env_shim,
        problem_type="ac1" if task == "ac1" else ("26" if task == "circle_packing" else ""),
        max_buffer_size=max_buffer_size,
        batch_size=0,  # Initial states are seeded explicitly for paired-seed fairness.
        puct_c=cfg.puct_c,
        topk_children=topk_children,
        dim=dim,
        k_active=k_active,
        lam=cfg.lam,
        sim_tau=cfg.sim_tau,
        dup_tau=cfg.dup_tau,
        include_initial_in_scale=cfg.include_initial_in_scale,
    )

    init_states = make_initial_states(task=task, batch_size=batch_size, seed=seed)
    sampler.add_states(init_states, is_initial=True)

    if proposer_mode == "llm":
        proposer: Any = OpenAICompatibleLLMProposer(task=task)
    else:
        proposer = EvolutionaryProposer(task=task, seed=seed)

    best_reward = max(float(s.value) for s in init_states if s.value is not None)
    total_rollouts = 0
    sampler_ms_history: list[float] = []

    t_run_start = time.perf_counter()
    records: list[dict[str, Any]] = []

    # Log step 0 initial archive snapshot before rollouts begin.
    div0 = sampler.compute_diversity_metrics(basin_sim_threshold=0.7, top_k=50)
    records.append(
        {
            "task": task,
            "config": cfg.name,
            "seed": seed,
            "step": 0,
            "total_rollouts": 0,
            "best_reward": best_reward,
            "best_raw_score": _raw_score_from_value(task, best_reward),
            "archive_size": len(sampler._states),
            "unique_basins_07": div0["unique_basins_07"],
            "mean_top50_pairwise_sim": div0["mean_top50_pairwise_sim"],
            "sampler_ms": 0.0,
            "lam": cfg.lam,
            "sim_tau": cfg.sim_tau,
            "dup_tau": cfg.dup_tau,
            "max_buffer_size": max_buffer_size,
            "proposer": proposer_mode,
        }
    )

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        parents = sampler.sample_states(batch_size)
        sampler_ms = (time.perf_counter() - t0) * 1000.0
        sampler_ms_history.append(sampler_ms)

        batch_children: list[State] = []
        batch_parents: list[State] = []

        for parent in parents:
            children = proposer.propose(parent, num_rollouts=group_size, step=step)
            total_rollouts += group_size
            if children:
                for child in children:
                    if child.value is not None and float(child.value) > best_reward:
                        best_reward = float(child.value)
                    batch_children.append(child)
                    batch_parents.append(parent)
            else:
                sampler.record_failed_rollout(parent)

        if batch_children:
            sampler.update_states(batch_children, batch_parents, save=False, step=step)
        sampler.flush(step=step)

        div = sampler.compute_diversity_metrics(basin_sim_threshold=0.7, top_k=50)
        records.append(
            {
                "task": task,
                "config": cfg.name,
                "seed": seed,
                "step": step,
                "total_rollouts": total_rollouts,
                "best_reward": best_reward,
                "best_raw_score": _raw_score_from_value(task, best_reward),
                "archive_size": len(sampler._states),
                "unique_basins_07": div["unique_basins_07"],
                "mean_top50_pairwise_sim": div["mean_top50_pairwise_sim"],
                "sampler_ms": sampler_ms,
                "lam": cfg.lam,
                "sim_tau": cfg.sim_tau,
                "dup_tau": cfg.dup_tau,
                "max_buffer_size": max_buffer_size,
                "proposer": proposer_mode,
            }
        )

    # Atomic write of full JSONL trajectory.
    tmp_path = log_path.with_suffix(".jsonl.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    tmp_path.replace(log_path)

    elapsed_s = time.perf_counter() - t_run_start
    last = records[-1]
    mean_ms = sum(sampler_ms_history) / max(1, len(sampler_ms_history))
    return {
        "task": task,
        "config": cfg.name,
        "seed": seed,
        "log_path": str(log_path),
        "best_reward": last["best_reward"],
        "best_raw_score": last["best_raw_score"],
        "unique_basins_07": last["unique_basins_07"],
        "mean_top50_pairwise_sim": last["mean_top50_pairwise_sim"],
        "mean_sampler_ms": mean_ms,
        "elapsed_s": elapsed_s,
    }


def _run_job_unpack(kwargs: dict[str, Any]) -> dict[str, Any]:
    return run_single_experiment(**kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Tinker-free CoordPUCTSampler ablation benchmarks on TTT-Discover math tasks."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["erdos_min_overlap", "ac1"],
        choices=list(TASK_ENV_SHIMS.keys()),
        help="Tasks to benchmark.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["baseline_puct", "coord_coupling", "coord_full"],
        help="Named sampler configs from DEFAULT_CONFIGS (or use --grid).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="Random seeds for paired multi-seed evaluation.",
    )
    parser.add_argument("--steps", type=int, default=120, help="Number of search steps per run.")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of parents sampled per step.")
    parser.add_argument("--group-size", type=int, default=6, help="Rollouts generated per sampled parent.")
    parser.add_argument("--topk-children", type=int, default=4, help="Top-k children retained per parent.")
    parser.add_argument("--max-buffer-size", type=int, default=160, help="Archive maximum capacity.")
    parser.add_argument("--puct-c", type=float, default=1.0, help="PUCT exploration constant.")
    parser.add_argument(
        "--proposer",
        choices=["evolutionary", "llm"],
        default="evolutionary",
        help="Candidate proposer backend.",
    )
    parser.add_argument(
        "--strict-llm",
        action="store_true",
        help="Error out instead of falling back to evolutionary mode when LLM credentials are missing.",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run hyperparameter sensitivity grid over --grid-lams, --grid-sim-taus, and --grid-dup-taus.",
    )
    parser.add_argument("--grid-lams", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--grid-sim-taus", nargs="+", type=float, default=[0.2, 0.35, 0.5])
    parser.add_argument("--grid-dup-taus", nargs="+", type=float, default=[0.85])
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results"),
        help="Output directory for JSONL logs.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip (task, config, seed) jobs whose JSONL log already exists.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    proposer_mode = args.proposer
    if proposer_mode == "llm" and not OpenAICompatibleLLMProposer.is_configured():
        msg = (
            "[CoordPUCT Ablation] OPENAI_API_KEY / OPENAI_BASE_URL not configured. "
            "Set OPENAI_API_KEY (or OPENAI_BASE_URL for local vLLM/Ollama) to use --proposer llm."
        )
        if args.strict_llm:
            print(msg + " Exiting due to --strict-llm.")
            return 1
        print(msg + " Gracefully falling back to --proposer evolutionary.")
        proposer_mode = "evolutionary"

    configs: list[SamplerConfig] = []
    if args.grid:
        configs.extend(
            build_grid_configs(
                lams=args.grid_lams,
                sim_taus=args.grid_sim_taus,
                dup_taus=args.grid_dup_taus,
                puct_c=args.puct_c,
            )
        )
    else:
        for name in args.configs:
            if name not in DEFAULT_CONFIGS:
                raise ValueError(f"Unknown config: {name}. Choices: {list(DEFAULT_CONFIGS.keys())}")
            base = DEFAULT_CONFIGS[name]
            configs.append(
                SamplerConfig(
                    name=base.name,
                    lam=base.lam,
                    sim_tau=base.sim_tau,
                    dup_tau=base.dup_tau,
                    puct_c=args.puct_c,
                    include_initial_in_scale=base.include_initial_in_scale,
                )
            )

    jobs: list[dict[str, Any]] = []
    out_dir = Path(args.output_dir)
    for task in args.tasks:
        for cfg in configs:
            for seed in args.seeds:
                log_path = out_dir / f"{task}__{cfg.name}__seed{seed}.jsonl"
                if args.skip_existing and log_path.exists():
                    continue
                jobs.append(
                    {
                        "task": task,
                        "cfg": cfg,
                        "seed": seed,
                        "steps": args.steps,
                        "batch_size": args.batch_size,
                        "group_size": args.group_size,
                        "topk_children": args.topk_children,
                        "max_buffer_size": args.max_buffer_size,
                        "proposer_mode": proposer_mode,
                        "output_dir": args.output_dir,
                    }
                )

    if not jobs:
        print("All requested ablation jobs already exist (--skip-existing).")
        return 0

    print(
        f"Running {len(jobs)} ablation jobs "
        f"(tasks={args.tasks}, configs={[c.name for c in configs]}, seeds={args.seeds}, "
        f"steps={args.steps}, rollouts/step={args.batch_size * args.group_size}, "
        f"max_buffer={args.max_buffer_size}, proposer={proposer_mode})"
    )

    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    if args.workers <= 1 or len(jobs) == 1:
        for job in jobs:
            res = _run_job_unpack(job)
            results.append(res)
            print(
                f"  [DONE] {res['task']} | {res['config']} | seed={res['seed']} | "
                f"best_raw={res['best_raw_score']:.6f} | basins={res['unique_basins_07']} | "
                f"top50_sim={res['mean_top50_pairwise_sim']:.3f} | "
                f"sampler={res['mean_sampler_ms']:.2f}ms | wall={res['elapsed_s']:.1f}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_job_unpack, job) for job in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                print(
                    f"  [DONE] {res['task']} | {res['config']} | seed={res['seed']} | "
                    f"best_raw={res['best_raw_score']:.6f} | basins={res['unique_basins_07']} | "
                    f"top50_sim={res['mean_top50_pairwise_sim']:.3f} | "
                    f"sampler={res['mean_sampler_ms']:.2f}ms | wall={res['elapsed_s']:.1f}s",
                    flush=True,
                )

    print(f"Completed {len(results)} jobs in {time.perf_counter() - t_all:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
