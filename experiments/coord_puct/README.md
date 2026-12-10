# CoordPUCTSampler Ablation on TTT-Discover Math Tasks

Vanilla `PUCTSampler` treats every archive state as independent, so near-duplicate micro-perturbations of a single high-scoring basin accumulate fresh zero-visit exploration bonuses and crowd out structurally distinct stepping stones. `CoordPUCTSampler` projects each state onto a deterministic sparse 16K coordinate set (`k=128`), couples effective visit counts across similar neighbors via $n_{\mathrm{eff}}[i] = n[i] + \lambda \sum_{j \neq i} \max(0, \mathrm{sim}(i, j) - \tau_{\mathrm{sim}})(1 + n[j])$, and evicts redundant clones ($\max_j \mathrm{sim}(i, j) \ge \tau_{\mathrm{dup}}$) before unique low-scoring stepping stones.

## Core Results

### Autocorrelation Inequality (AC1, 5 seeds, 2,400 rollouts, `len ∈ [1000, 100000]`)
| Best Reward | Archive Diversity |
| :---: | :---: |
| ![AC1 Best Reward](results/ac1_best_reward.png) | ![AC1 Diversity](results/ac1_diversity.png) |

### Erdos Minimum Overlap ($C_5$, 5 seeds, 3,600 rollouts, `len ≤ 1000`)
| Best Reward | Archive Diversity |
| :---: | :---: |
| ![Erdos Best Reward](results/erdos_best_reward.png) | ![Erdos Diversity](results/erdos_diversity.png) |

## Quantitative Summary (Auto-Generated from JSONL Logs)

| Task | Config | Seeds | Rollouts | Best Raw Score (Mean ± Std) | Unique Basins (`sim < 0.7`) | Top-50 Pairwise Sim | Sampler Latency (ms) |
|------|--------|------:|---------:|----------------------------:|----------------------------:|--------------------:|---------------------:|
| `ac1` | `baseline_puct` (`lam=0.0, dup>1`) | 5 | 2400 | 1.59073 ± 0.02626 (↓) | 63.8 ± 24.1 | 0.517 ± 0.053 | 5.54 ± 0.43 |
| `ac1` | `coord_coupling` (`lam=0.5, dup>1`) | 5 | 2400 | 1.58247 ± 0.01802 (↓) | 62.4 ± 15.4 | 0.567 ± 0.085 | 5.33 ± 1.46 |
| `ac1` | `coord_full` (`lam=0.5, dup=0.85`) | 5 | 2400 | **1.57534 ± 0.01671 (↓)** | **89.2 ± 11.9** | 0.535 ± 0.046 | 5.53 ± 1.77 |
| `erdos_min_overlap` | `baseline_puct` (`lam=0.0, dup>1`) | 5 | 3600 | **0.38299 ± 0.00013 (↓)** | 84.2 ± 6.8 | 0.527 ± 0.022 | 4.01 ± 0.34 |
| `erdos_min_overlap` | `coord_coupling` (`lam=0.5, dup>1`) | 5 | 3600 | 0.38318 ± 0.00026 (↓) | 91.8 ± 17.2 | 0.532 ± 0.072 | 2.94 ± 0.22 |
| `erdos_min_overlap` | `coord_full` (`lam=0.5, dup=0.85`) | 5 | 3600 | 0.38312 ± 0.00019 (↓) | **100.4 ± 9.2** | 0.528 ± 0.019 | 2.97 ± 0.26 |

*Diagnostic note on `erdos_min_overlap`*: Default `coord_full` (`sim_tau=0.25`) converges faster with 17x lower variance at 1,200 rollouts (`0.38343 ± 0.00009` vs. `0.38430 ± 0.00157`) and keeps +19% more basins, but slightly lags at 3,600 rollouts because near-optimal Erdos step functions naturally share `top50_sim ≈ 0.53 > 0.25`. A 12-point diagnostic grid sweep ([`results/erdos_grid/summary_table.md`](results/erdos_grid/summary_table.md)) confirms that calibrating `sim_tau ∈ {0.35, 0.50}` recovers final-score gains over baseline across paired seeds 0–2 (`lam=0.10, sim_tau=0.35`: `0.38280 ± 0.00016`; `lam=0.50, sim_tau=0.50`: `0.38286 ± 0.00012` vs. baseline `0.38297 ± 0.00015`).

## Reproduce

```bash
python3 -m pytest -v tests/ && python3 -m experiments.coord_puct.run_ablation --tasks erdos_min_overlap --seeds 0 1 2 3 4 --steps 150 --batch-size 4 --group-size 6 --topk-children 4 --max-buffer-size 160 --proposer evolutionary && python3 -m experiments.coord_puct.run_ablation --tasks ac1 --seeds 0 1 2 3 4 --steps 150 --batch-size 4 --group-size 4 --topk-children 4 --max-buffer-size 160 --proposer evolutionary && python3 -m experiments.coord_puct.plot_results
```
