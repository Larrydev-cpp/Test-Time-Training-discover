| Task | Config | Seeds | Rollouts | Best Raw Score (Mean ± Std) | Unique Basins (`sim < 0.7`) | Top-50 Pairwise Sim | Sampler Latency (ms) |
|------|--------|------:|---------:|----------------------------:|----------------------------:|--------------------:|---------------------:|
| `circle_packing` | `baseline_puct` | 2 | 1600 | 2.38410 ± 0.03051 (↑) | 10.0 ± 1.0 | 0.724 ± 0.015 | 2.00 ± 0.16 |
| `circle_packing` | `coord_coupling` | 2 | 1600 | 2.36483 ± 0.00347 (↑) | 11.5 ± 1.5 | 0.743 ± 0.018 | 1.52 ± 0.07 |
| `circle_packing` | `coord_full` | 2 | 1600 | 2.39066 ± 0.01919 (↑) | 28.0 ± 1.0 | 0.674 ± 0.005 | 1.42 ± 0.05 |
