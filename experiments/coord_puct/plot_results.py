"""Generate 300 DPI plots, CSV summaries, and Markdown tables from real JSONL ablation logs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CORE_CONFIG_ORDER = ["baseline_puct", "coord_coupling", "coord_full"]

CONFIG_STYLE: dict[str, dict[str, Any]] = {
    "baseline_puct": {
        "label": "Baseline PUCT (lam=0.0, no dedup)",
        "color": "#5B6770",
        "linestyle": "--",
    },
    "coord_coupling": {
        "label": "CoordPUCT Coupling (lam=0.5, no dedup)",
        "color": "#1F77B4",
        "linestyle": "-.",
    },
    "coord_full": {
        "label": "CoordPUCT Full (lam=0.5, dup_tau=0.85)",
        "color": "#D62728",
        "linestyle": "-",
    },
}

TASK_META: dict[str, dict[str, str]] = {
    "erdos_min_overlap": {
        "prefix": "erdos",
        "title": "Erdos Minimum Overlap (C5)",
        "reward_ylabel": "Best Reward (-C5, higher is better)",
        "raw_label": "Best C5 (lower is better)",
    },
    "ac1": {
        "prefix": "ac1",
        "title": "Autocorrelation Inequality (AC1)",
        "reward_ylabel": "Best Reward (-AC1, higher is better)",
        "raw_label": "Best AC1 (lower is better)",
    },
    "circle_packing": {
        "prefix": "circle_packing",
        "title": "Circle Packing (N=26)",
        "reward_ylabel": "Best Reward (Sum of Radii, higher is better)",
        "raw_label": "Best Sum of Radii (higher is better)",
    },
}


def load_jsonl_logs(results_dir: Path) -> dict[str, dict[str, dict[int, list[dict[str, Any]]]]]:
    """Load all JSONL trajectories grouped by task -> config -> seed -> sorted step records."""
    grouped: dict[str, dict[str, dict[int, list[dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for path in sorted(results_dir.glob("*.jsonl")):
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        if not rows:
            continue
        rows.sort(key=lambda r: int(r["step"]))
        task = str(rows[0]["task"])
        config = str(rows[0]["config"])
        seed = int(rows[0]["seed"])
        grouped[task][config][seed] = rows
    return grouped


def _stack_metric(
    seed_runs: dict[int, list[dict[str, Any]]],
    key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align multi-seed runs by step index and return (x_rollouts, mean, std)."""
    min_len = min(len(rows) for rows in seed_runs.values())
    x = np.asarray(
        [rows[i]["total_rollouts"] for i in range(min_len)]
        if (rows := next(iter(seed_runs.values())))
        else [],
        dtype=np.float64,
    )
    mat = np.asarray(
        [[float(run[i][key]) for i in range(min_len)] for run in seed_runs.values()],
        dtype=np.float64,
    )
    mean = np.mean(mat, axis=0)
    std = np.std(mat, axis=0, ddof=0)
    return x, mean, std


def _style_for_config(cfg_name: str, idx: int) -> dict[str, Any]:
    if cfg_name in CONFIG_STYLE:
        return CONFIG_STYLE[cfg_name]
    palette = ["#2CA02C", "#9467BD", "#FF7F0E", "#8C564B", "#E377C2", "#17BECF"]
    return {
        "label": cfg_name,
        "color": palette[idx % len(palette)],
        "linestyle": "-",
    }


def _ordered_configs(config_names: list[str], core_only: bool = True) -> list[str]:
    if core_only:
        ordered = [c for c in CORE_CONFIG_ORDER if c in config_names]
        if ordered:
            return ordered
    head = [c for c in CORE_CONFIG_ORDER if c in config_names]
    tail = sorted(c for c in config_names if c not in CORE_CONFIG_ORDER)
    return head + tail


def plot_task_figures(
    task: str,
    task_data: dict[str, dict[int, list[dict[str, Any]]]],
    out_dir: Path,
    core_only: bool = True,
) -> list[Path]:
    """Generate best_reward and diversity PNGs (300 DPI) for a single task."""
    meta = TASK_META.get(
        task,
        {
            "prefix": task,
            "title": task,
            "reward_ylabel": "Best Reward",
            "raw_label": "Best Raw Score",
        },
    )
    configs = _ordered_configs(list(task_data.keys()), core_only=core_only)
    if not configs:
        return []

    saved_paths: list[Path] = []

    # Figure 1: Best Reward vs Total Rollouts
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=300)
    plotted_series: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
    for idx, cfg_name in enumerate(configs):
        style = _style_for_config(cfg_name, idx)
        x, mean, std = _stack_metric(task_data[cfg_name], "best_reward")
        plotted_series.append((x, mean, std, style))
        ax.plot(
            x,
            mean,
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
        )
        ax.fill_between(x, mean - std, mean + std, color=style["color"], alpha=0.18)

    ax.set_title(f"{meta['title']}: Best Reward vs. Total Rollouts", fontsize=11, fontweight="bold")
    ax.set_xlabel("Total Rollouts", fontsize=10)
    ax.set_ylabel(meta["reward_ylabel"], fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")

    # Add a zoomed inset automatically when early gains compress the convergence plateau.
    if plotted_series and plotted_series[0][0].size >= 20:
        n_pts = plotted_series[0][0].size
        tail_start = max(1, int(n_pts * 0.20))
        all_lo = min(float(np.min(m - s)) for _, m, s, _ in plotted_series)
        all_hi = max(float(np.max(m + s)) for _, m, s, _ in plotted_series)
        tail_lo = min(float(np.min(m[tail_start:] - s[tail_start:])) for _, m, s, _ in plotted_series)
        tail_hi = max(float(np.max(m[tail_start:] + s[tail_start:])) for _, m, s, _ in plotted_series)
        if (all_hi - all_lo) > 8.0 * max(tail_hi - tail_lo, 1e-12):
            axins = ax.inset_axes([0.36, 0.34, 0.59, 0.44])
            for x, mean, std, style in plotted_series:
                axins.plot(
                    x[tail_start:],
                    mean[tail_start:],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=1.6,
                )
                axins.fill_between(
                    x[tail_start:],
                    mean[tail_start:] - std[tail_start:],
                    mean[tail_start:] + std[tail_start:],
                    color=style["color"],
                    alpha=0.16,
                )
            pad = 0.08 * max(tail_hi - tail_lo, 1e-6)
            axins.set_ylim(tail_lo - pad, tail_hi + pad)
            axins.set_title("Zoomed Convergence (Last 80% Rollouts)", fontsize=8.0)
            axins.tick_params(labelsize=7.5)
            axins.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    reward_path = out_dir / f"{meta['prefix']}_best_reward.png"
    fig.savefig(reward_path, dpi=300)
    plt.close(fig)
    saved_paths.append(reward_path)

    # Figure 2: Dual-panel Diversity (Unique Basins + Top-50 Pairwise Similarity)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=300)
    for idx, cfg_name in enumerate(configs):
        style = _style_for_config(cfg_name, idx)
        x_b, mean_b, std_b = _stack_metric(task_data[cfg_name], "unique_basins_07")
        ax_left.plot(
            x_b,
            mean_b,
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
        )
        ax_left.fill_between(x_b, mean_b - std_b, mean_b + std_b, color=style["color"], alpha=0.18)

        x_s, mean_s, std_s = _stack_metric(task_data[cfg_name], "mean_top50_pairwise_sim")
        ax_right.plot(
            x_s,
            mean_s,
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
        )
        ax_right.fill_between(
            x_s,
            np.clip(mean_s - std_s, 0.0, 1.0),
            np.clip(mean_s + std_s, 0.0, 1.0),
            color=style["color"],
            alpha=0.18,
        )

    ax_left.set_title(f"{meta['title']}: Unique Basins (sim < 0.7)", fontsize=10.5, fontweight="bold")
    ax_left.set_xlabel("Total Rollouts", fontsize=9.5)
    ax_left.set_ylabel("Unique Basins in Archive", fontsize=9.5)
    ax_left.grid(True, linestyle=":", alpha=0.5)
    ax_left.legend(frameon=True, fontsize=8.0, loc="best")

    ax_right.set_title(f"{meta['title']}: Top-50 Pairwise Similarity", fontsize=10.5, fontweight="bold")
    ax_right.set_xlabel("Total Rollouts", fontsize=9.5)
    ax_right.set_ylabel("Mean Pairwise Coordinate Similarity", fontsize=9.5)
    ax_right.set_ylim(0.0, 1.02)
    ax_right.grid(True, linestyle=":", alpha=0.5)
    ax_right.legend(frameon=True, fontsize=8.0, loc="best")

    fig.tight_layout()
    div_path = out_dir / f"{meta['prefix']}_diversity.png"
    fig.savefig(div_path, dpi=300)
    plt.close(fig)
    saved_paths.append(div_path)

    return saved_paths


def build_summary_rows(
    grouped: dict[str, dict[str, dict[int, list[dict[str, Any]]]]],
) -> list[dict[str, Any]]:
    """Aggregate final-step metrics and mean sampler latency across seeds."""
    rows: list[dict[str, Any]] = []
    task_order = [t for t in ["erdos_min_overlap", "ac1", "circle_packing"] if t in grouped]
    task_order += sorted(t for t in grouped if t not in task_order)

    for task in task_order:
        configs = _ordered_configs(list(grouped[task].keys()), core_only=False)
        for cfg in configs:
            seed_runs = grouped[task][cfg]
            final_rewards = np.asarray([run[-1]["best_reward"] for run in seed_runs.values()], dtype=np.float64)
            final_raws = np.asarray([run[-1]["best_raw_score"] for run in seed_runs.values()], dtype=np.float64)
            final_basins = np.asarray([run[-1]["unique_basins_07"] for run in seed_runs.values()], dtype=np.float64)
            final_sim = np.asarray([run[-1]["mean_top50_pairwise_sim"] for run in seed_runs.values()], dtype=np.float64)
            # Exclude step 0 (which has sampler_ms == 0.0) when computing per-step sampling latency.
            per_seed_ms = [
                float(np.mean([r["sampler_ms"] for r in run[1:]])) if len(run) > 1 else 0.0
                for run in seed_runs.values()
            ]
            ms_arr = np.asarray(per_seed_ms, dtype=np.float64)
            sample_last = next(iter(seed_runs.values()))[-1]
            rows.append(
                {
                    "task": task,
                    "config": cfg,
                    "num_seeds": len(seed_runs),
                    "total_rollouts": int(sample_last["total_rollouts"]),
                    "lam": float(sample_last.get("lam", 0.0)),
                    "sim_tau": float(sample_last.get("sim_tau", 0.25)),
                    "dup_tau": float(sample_last.get("dup_tau", 1.01)),
                    "best_reward_mean": float(np.mean(final_rewards)),
                    "best_reward_std": float(np.std(final_rewards, ddof=0)),
                    "best_raw_mean": float(np.mean(final_raws)),
                    "best_raw_std": float(np.std(final_raws, ddof=0)),
                    "unique_basins_mean": float(np.mean(final_basins)),
                    "unique_basins_std": float(np.std(final_basins, ddof=0)),
                    "top50_sim_mean": float(np.mean(final_sim)),
                    "top50_sim_std": float(np.std(final_sim, ddof=0)),
                    "sampler_ms_mean": float(np.mean(ms_arr)),
                    "sampler_ms_std": float(np.std(ms_arr, ddof=0)),
                }
            )
    return rows


def write_summary_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Format aggregated summary rows into a clean Markdown table."""
    lines = [
        "| Task | Config | Seeds | Rollouts | Best Raw Score (Mean ± Std) | Unique Basins (`sim < 0.7`) | Top-50 Pairwise Sim | Sampler Latency (ms) |",
        "|------|--------|------:|---------:|----------------------------:|----------------------------:|--------------------:|---------------------:|",
    ]
    for r in rows:
        direction = "↓" if r["task"] in {"erdos_min_overlap", "ac1"} else "↑"
        lines.append(
            f"| `{r['task']}` | `{r['config']}` | {r['num_seeds']} | {r['total_rollouts']} | "
            f"{r['best_raw_mean']:.5f} ± {r['best_raw_std']:.5f} ({direction}) | "
            f"{r['unique_basins_mean']:.1f} ± {r['unique_basins_std']:.1f} | "
            f"{r['top50_sim_mean']:.3f} ± {r['top50_sim_std']:.3f} | "
            f"{r['sampler_ms_mean']:.2f} ± {r['sampler_ms_std']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot ablation results from JSONL logs.")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results"),
        help="Directory containing JSONL logs and output artifacts.",
    )
    parser.add_argument(
        "--include-grid-in-plots",
        action="store_true",
        help="Plot grid configs alongside core configs (default plots only core configs).",
    )
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    grouped = load_jsonl_logs(results_dir)
    if not grouped:
        print(f"No JSONL logs found in {results_dir}")
        return 1

    all_plots: list[Path] = []
    for task, task_data in grouped.items():
        plots = plot_task_figures(
            task=task,
            task_data=task_data,
            out_dir=results_dir,
            core_only=not args.include_grid_in_plots,
        )
        all_plots.extend(plots)

    summary_rows = build_summary_rows(grouped)
    csv_path = results_dir / "summary.csv"
    write_summary_csv(summary_rows, csv_path)

    md_table = format_markdown_table(summary_rows)
    md_path = results_dir / "summary_table.md"
    md_path.write_text(md_table + "\n", encoding="utf-8")

    print("Generated plots:")
    for p in all_plots:
        print(f"  - {p}")
    print(f"Wrote {csv_path} and {md_path}\n")
    print(md_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
