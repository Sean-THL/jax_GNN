# Complete retained experiment inventory

Rows are saved method results, not independent trials. Physical overlap metrics are undefined when no body radius or no trajectory was recorded. Legacy coordinate units must not be compared with metres. No hard robot-pair-filter result is included.

## saved planner comparisons

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E001 | [cuda_20261031_123219.json](../../filtered_results/10-31/cuda_20261031_123219.json) | simple | 10 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 5 | — | 0.017 | 4.432 |
| E002 | [cuda_20261031_123219.json](../../filtered_results/10-31/cuda_20261031_123219.json) | soft_degree | 10 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 5 | — | 0.017 | 2.008 |
| E003 | [cuda_20261031_123219.json](../../filtered_results/10-31/cuda_20261031_123219.json) | gnn_cp_spsa | 10 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 5 | — | 0.017 | 4.580 |
| E004 | [cuda_20261031_123306.json](../../filtered_results/10-31/cuda_20261031_123306.json) | simple | 50 | 5 | 16 | 50 | 0.200 | 5 | 10 | feasible | 7 | — | 0.021 | 5.542 |
| E005 | [cuda_20261031_123306.json](../../filtered_results/10-31/cuda_20261031_123306.json) | soft_degree | 50 | 5 | 16 | 50 | 0.200 | 5 | 10 | feasible | 9 | — | 0.028 | 3.522 |
| E006 | [cuda_20261031_123306.json](../../filtered_results/10-31/cuda_20261031_123306.json) | gnn_cp_spsa | 50 | 5 | 16 | 50 | 0.200 | 5 | 10 | feasible | 9 | — | 0.028 | 14.177 |
| E007 | [cuda_20261031_123306.json](../../filtered_results/10-31/cuda_20261031_123306.json) | gnn_cp_autodiff | 50 | 5 | 16 | 50 | 0.200 | 5 | 10 | feasible | 9 | — | 0.025 | 10.044 |
| E008 | [cuda_robots_10_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_robots_10_steps_10_iterations_5_seed_42.json) | simple | 10 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 5 | — | 0.017 | 4.828 |
| E009 | [cuda_robots_10_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_robots_10_steps_10_iterations_5_seed_42.json) | soft_degree | 10 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 5 | — | 0.017 | 2.070 |
| E010 | [cuda_robots_10_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_robots_10_steps_10_iterations_5_seed_42.json) | gnn_cp_spsa | 10 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 5 | — | 0.017 | 8.530 |
| E011 | [cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json) | simple | 50 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 9 | — | 0.022 | 6.034 |
| E012 | [cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json) | soft_degree | 50 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 11 | — | 0.026 | 2.150 |
| E013 | [cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json) | gnn_cp_spsa | 50 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 11 | — | 0.025 | 6.143 |
| E014 | [cuda_autodiff_50robots_10steps_seed42.json](../../filtered_results/11-01/cuda_autodiff_50robots_10steps_seed42.json) | gnn_cp_autodiff | 50 | 5 | 16 | 10 | 0.200 | 5 | 10 | feasible | 11 | — | 0.025 | 7.872 |
| E015 | [double_integrator_10robots_10m.json](../../filtered_results/11-02/double_integrator_10robots_10m.json) | simple | 10 | 5 | 4 | 200 | 0.050 | 3 | 10 | feasible | 5 | — | 5.15e-06 | 4.683 |
| E016 | [double_integrator_10robots_10m.json](../../filtered_results/11-02/double_integrator_10robots_10m.json) | soft_degree | 10 | 5 | 4 | 200 | 0.050 | 3 | 10 | feasible | 5 | — | 0.045 | 2.602 |
| E017 | [double_integrator_10robots_10m.json](../../filtered_results/11-02/double_integrator_10robots_10m.json) | gnn_cp_spsa | 10 | 5 | 4 | 200 | 0.050 | 3 | 10 | feasible | 5 | — | 0.045 | 8.134 |
| E018 | [double_integrator_10robots_10m.json](../../filtered_results/11-02/double_integrator_10robots_10m.json) | gnn_cp_autodiff | 10 | 5 | 4 | 200 | 0.050 | 3 | 10 | feasible | 5 | — | 0.073 | 5.327 |
| E019 | [100robots_r21_four_methods.json](../../filtered_results/11-09/100robots_r21_four_methods.json) | simple | 50 | 21 | 15 | 320 | 0.050 | 5 | 10 | feasible | 22 | — | 0.048 | 32.576 |
| E020 | [100robots_r21_four_methods.json](../../filtered_results/11-09/100robots_r21_four_methods.json) | soft_degree | 50 | 21 | 15 | 320 | 0.050 | 5 | 10 | feasible | 22 | — | 0.246 | 30.441 |
| E021 | [100robots_r21_four_methods.json](../../filtered_results/11-09/100robots_r21_four_methods.json) | gnn_cp_spsa | 50 | 21 | 15 | 320 | 0.050 | 5 | 10 | feasible | 22 | — | 8.72e-06 | 99.552 |
| E022 | [100robots_r21_four_methods.json](../../filtered_results/11-09/100robots_r21_four_methods.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 10 | feasible | 22 | — | 8.72e-06 | 43.343 |
| E023 | [100robots_smoke.json](../../filtered_results/11-09/100robots_smoke.json) | gnn_cp_autodiff | 100 | 5 | 8 | 320 | 0.050 | 5 | 10 | feasible | 12 | — | 0.185 | 44.646 |

## DI 15-particle weight sweep

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E024 | [weight_0.json](../../trials/11-09/collision_weights_r21/weight_0.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 0 | feasible | 22 | 287 | 8.72e-06 | 47.834 |
| E025 | [weight_10.json](../../trials/11-09/collision_weights_r21/weight_10.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 10 | feasible | 22 | 287 | 8.72e-06 | 43.343 |
| E026 | [weight_100.json](../../trials/11-09/collision_weights_r21/weight_100.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 100 | feasible | 22 | 287 | 8.72e-06 | 43.719 |
| E027 | [weight_1000.json](../../trials/11-09/collision_weights_r21/weight_1000.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 283 | 1.04e-05 | 41.118 |
| E028 | [weight_10000.json](../../trials/11-09/collision_weights_r21/weight_10000.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 10000 | feasible | 22 | 270 | 1.19e-05 | 42.793 |
| E029 | [weight_100000.json](../../trials/11-09/collision_weights_r21/weight_100000.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 100000 | feasible | 22 | 279 | 1.17e-05 | 38.069 |
| E030 | [weight_15000.json](../../trials/11-09/collision_weights_r21/weight_15000.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 15000 | feasible | 22 | 270 | 1.19e-05 | 36.589 |
| E031 | [weight_1e+06.json](../../trials/11-09/collision_weights_r21/weight_1e+06.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 1000000 | feasible | 22 | 279 | 1.17e-05 | 33.960 |
| E032 | [weight_2000.json](../../trials/11-09/collision_weights_r21/weight_2000.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 2000 | feasible | 22 | 283 | 1.04e-05 | 44.427 |
| E033 | [weight_3.json](../../trials/11-09/collision_weights_r21/weight_3.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 3 | feasible | 22 | 287 | 8.72e-06 | 47.193 |
| E034 | [weight_30.json](../../trials/11-09/collision_weights_r21/weight_30.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 30 | feasible | 22 | 287 | 8.72e-06 | 44.006 |
| E035 | [weight_300.json](../../trials/11-09/collision_weights_r21/weight_300.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 300 | feasible | 22 | 283 | 1.04e-05 | 42.358 |
| E036 | [weight_3000.json](../../trials/11-09/collision_weights_r21/weight_3000.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 3000 | feasible | 22 | 283 | 1.04e-05 | 39.100 |
| E037 | [weight_30000.json](../../trials/11-09/collision_weights_r21/weight_30000.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 30000 | feasible | 22 | 270 | 1.19e-05 | 35.058 |
| E038 | [weight_31200.json](../../trials/11-09/collision_weights_r21/weight_31200.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 31200 | feasible | 22 | 279 | 1.17e-05 | 38.632 |
| E039 | [weight_5000.json](../../trials/11-09/collision_weights_r21/weight_5000.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 5000 | feasible | 22 | 283 | 1.04e-05 | 38.643 |
| E040 | [weight_6900.json](../../trials/11-09/collision_weights_r21/weight_6900.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 6900 | feasible | 22 | 270 | 1.19e-05 | 42.145 |
| E041 | [weight_7500.json](../../trials/11-09/collision_weights_r21/weight_7500.json) | gnn_cp_autodiff | 50 | 21 | 15 | 320 | 0.050 | 5 | 7500 | feasible | 22 | 270 | 1.19e-05 | 45.275 |

## DI particle/weight sweep

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E042 | [weight_10.json](../../trials/11-11/large_particle_collision_trials/particles_100/cp_only/weight_10.json) | gnn_cp_autodiff | 50 | 21 | 100 | 320 | 0.050 | 5 | 10 | feasible | 22 | 328 | 0.365 | 290.617 |
| E043 | [weight_1000.json](../../trials/11-11/large_particle_collision_trials/particles_100/cp_only/weight_1000.json) | gnn_cp_autodiff | 50 | 21 | 100 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 262 | 0.518 | 284.699 |
| E044 | [weight_10000.json](../../trials/11-11/large_particle_collision_trials/particles_100/cp_only/weight_10000.json) | gnn_cp_autodiff | 50 | 21 | 100 | 320 | 0.050 | 5 | 10000 | feasible | 22 | 290 | 9.44e-06 | 258.833 |
| E045 | [weight_100000.json](../../trials/11-11/large_particle_collision_trials/particles_100/cp_only/weight_100000.json) | gnn_cp_autodiff | 50 | 21 | 100 | 320 | 0.050 | 5 | 100000 | feasible | 22 | 280 | 1.16e-05 | 237.649 |
| E046 | [weight_10.json](../../trials/11-11/large_particle_collision_trials/particles_50/cp_only/weight_10.json) | gnn_cp_autodiff | 50 | 21 | 50 | 320 | 0.050 | 5 | 10 | feasible | 22 | 287 | 8.72e-06 | 199.483 |
| E047 | [weight_1000.json](../../trials/11-11/large_particle_collision_trials/particles_50/cp_only/weight_1000.json) | gnn_cp_autodiff | 50 | 21 | 50 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 289 | 1.14e-05 | 174.587 |
| E048 | [weight_100000.json](../../trials/11-11/large_particle_collision_trials/particles_50/cp_only/weight_100000.json) | gnn_cp_autodiff | 50 | 21 | 50 | 320 | 0.050 | 5 | 100000 | feasible | 22 | 282 | 1.02e-05 | 117.523 |
| E049 | [weight_30000.json](../../trials/11-11/large_particle_collision_trials/particles_50/cp_only/weight_30000.json) | gnn_cp_autodiff | 50 | 21 | 50 | 320 | 0.050 | 5 | 30000 | feasible | 22 | 289 | 1.14e-05 | 156.217 |
| E050 | [weight_6900.json](../../trials/11-11/large_particle_collision_trials/particles_50/cp_only/weight_6900.json) | gnn_cp_autodiff | 50 | 21 | 50 | 320 | 0.050 | 5 | 6900 | feasible | 22 | 289 | 1.14e-05 | 174.520 |

## DI target/team-size sweep

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E051 | [weight_10.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_100/cp_only/weight_10.json) | gnn_cp_autodiff | 25 | 10 | 100 | 320 | 0.050 | 5 | 10 | feasible | 13 | 67 | 0.054 | 178.357 |
| E052 | [weight_100.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_100/cp_only/weight_100.json) | gnn_cp_autodiff | 25 | 10 | 100 | 320 | 0.050 | 5 | 100 | feasible | 13 | 70 | 0.127 | 178.896 |
| E053 | [weight_1000.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_100/cp_only/weight_1000.json) | gnn_cp_autodiff | 25 | 10 | 100 | 320 | 0.050 | 5 | 1000 | feasible | 10 | 46 | 0.837 | 178.459 |
| E054 | [weight_10000.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_100/cp_only/weight_10000.json) | gnn_cp_autodiff | 25 | 10 | 100 | 320 | 0.050 | 5 | 10000 | feasible | 13 | 64 | 1.03e-05 | 177.899 |
| E055 | [weight_100000.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_100/cp_only/weight_100000.json) | gnn_cp_autodiff | 25 | 10 | 100 | 320 | 0.050 | 5 | 100000 | feasible | 13 | 64 | 1.03e-05 | 175.225 |
| E056 | [weight_10.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_50/cp_only/weight_10.json) | gnn_cp_autodiff | 25 | 10 | 50 | 320 | 0.050 | 5 | 10 | feasible | 13 | 71 | 0.108 | 93.680 |
| E057 | [weight_100.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_50/cp_only/weight_100.json) | gnn_cp_autodiff | 25 | 10 | 50 | 320 | 0.050 | 5 | 100 | feasible | 13 | 58 | 0.224 | 91.273 |
| E058 | [weight_1000.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_50/cp_only/weight_1000.json) | gnn_cp_autodiff | 25 | 10 | 50 | 320 | 0.050 | 5 | 1000 | feasible | 13 | 64 | 1.03e-05 | 92.694 |
| E059 | [weight_10000.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_50/cp_only/weight_10000.json) | gnn_cp_autodiff | 25 | 10 | 50 | 320 | 0.050 | 5 | 10000 | feasible | 13 | 64 | 1.03e-05 | 89.781 |
| E060 | [weight_100000.json](../../trials/11-12/robustness_collision_trials/robots_25_r10/particles_50/cp_only/weight_100000.json) | gnn_cp_autodiff | 25 | 10 | 50 | 320 | 0.050 | 5 | 100000 | feasible | 13 | 64 | 1.03e-05 | 88.101 |
| E061 | [weight_10.json](../../trials/11-12/robustness_collision_trials/robots_50_r20/particles_100/cp_only/weight_10.json) | gnn_cp_autodiff | 50 | 20 | 100 | 320 | 0.050 | 5 | 10 | feasible | 22 | 317 | 0.354 | 312.089 |
| E062 | [weight_1000.json](../../trials/11-12/robustness_collision_trials/robots_50_r20/particles_100/cp_only/weight_1000.json) | gnn_cp_autodiff | 50 | 20 | 100 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 262 | 0.580 | 278.617 |
| E063 | [weight_10000.json](../../trials/11-12/robustness_collision_trials/robots_50_r20/particles_100/cp_only/weight_10000.json) | gnn_cp_autodiff | 50 | 20 | 100 | 320 | 0.050 | 5 | 10000 | feasible | 22 | 290 | 9.44e-06 | 254.323 |
| E064 | [weight_100000.json](../../trials/11-12/robustness_collision_trials/robots_50_r20/particles_100/cp_only/weight_100000.json) | gnn_cp_autodiff | 50 | 20 | 100 | 320 | 0.050 | 5 | 100000 | feasible | 22 | 280 | 1.16e-05 | 229.098 |
| E065 | [weight_10.json](../../trials/11-12/robustness_collision_trials/robots_50_r20/particles_50/cp_only/weight_10.json) | gnn_cp_autodiff | 50 | 20 | 50 | 320 | 0.050 | 5 | 10 | feasible | 22 | 287 | 8.72e-06 | 161.783 |
| E066 | [weight_1000.json](../../trials/11-12/robustness_collision_trials/robots_50_r20/particles_50/cp_only/weight_1000.json) | gnn_cp_autodiff | 50 | 20 | 50 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 289 | 1.14e-05 | 135.957 |
| E067 | [weight_10000.json](../../trials/11-12/robustness_collision_trials/robots_50_r20/particles_50/cp_only/weight_10000.json) | gnn_cp_autodiff | 50 | 20 | 50 | 320 | 0.050 | 5 | 10000 | feasible | 22 | 289 | 1.14e-05 | 128.002 |
| E068 | [weight_100000.json](../../trials/11-12/robustness_collision_trials/robots_50_r20/particles_50/cp_only/weight_100000.json) | gnn_cp_autodiff | 50 | 20 | 50 | 320 | 0.050 | 5 | 100000 | feasible | 22 | 282 | 1.02e-05 | 115.635 |

## SI waiting, smaller robots

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E096 | [r10_obstacle.json](../../trials/11-15/r10_staggered_small_robots/r10_obstacle.json) | gnn_cp_autodiff | 50 | 10 | 100 | 320 | 0.050 | 10 | 1000 | feasible | 18 | 258 | 0.048 | 486.288 |

## SI obstacle radius 5

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E097 | [r10_obstacle.json](../../trials/11-15/single_integrator_obstacle_radius5_soft_collision/r10_obstacle.json) | gnn_cp_autodiff | 50 | 10 | 100 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 463 | 0.011 | 262.118 |
| E098 | [r20_obstacle.json](../../trials/11-15/single_integrator_obstacle_radius5_soft_collision/r20_obstacle.json) | gnn_cp_autodiff | 50 | 20 | 100 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 464 | 0.012 | 235.630 |
| E099 | [r25_obstacle.json](../../trials/11-15/single_integrator_obstacle_radius5_soft_collision/r25_obstacle.json) | gnn_cp_autodiff | 50 | 25 | 100 | 320 | 0.050 | 5 | 1000 | no_feasible_trajectory | 22 | 464 | 0.012 | 229.102 |

## SI obstacle radius 3

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E100 | [r10_obstacle.json](../../trials/11-15/single_integrator_obstacle_soft_collision/r10_obstacle.json) | gnn_cp_autodiff | 50 | 10 | 100 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 427 | 0.002 | 301.523 |
| E101 | [r20_obstacle.json](../../trials/11-15/single_integrator_obstacle_soft_collision/r20_obstacle.json) | gnn_cp_autodiff | 50 | 20 | 100 | 320 | 0.050 | 5 | 1000 | feasible | 22 | 423 | 0.040 | 295.601 |
| E102 | [r25_obstacle.json](../../trials/11-15/single_integrator_obstacle_soft_collision/r25_obstacle.json) | gnn_cp_autodiff | 50 | 25 | 100 | 320 | 0.050 | 5 | 1000 | no_feasible_trajectory | 22 | 421 | 0.042 | 278.692 |

## legacy waypoint trials

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E103 | [hard_robots_10_final.json](../../trials/hard_robots_10_final.json) | simple | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.009 | 0.477 |
| E104 | [hard_robots_10_final.json](../../trials/hard_robots_10_final.json) | soft_degree | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.009 | 0.442 |
| E105 | [hard_robots_10_final.json](../../trials/hard_robots_10_final.json) | gnn_cp_spsa | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.009 | 5.857 |
| E106 | [hard_robots_10_steps_10_dt_0p1.json](../../trials/hard_robots_10_steps_10_dt_0p1.json) | simple | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.012 | 0.410 |
| E107 | [hard_robots_10_steps_10_dt_0p1.json](../../trials/hard_robots_10_steps_10_dt_0p1.json) | soft_degree | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.012 | 0.372 |
| E108 | [hard_robots_10_steps_10_dt_0p1.json](../../trials/hard_robots_10_steps_10_dt_0p1.json) | gnn_cp_spsa | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 1 | — | 0.130 | 6.598 |
| E109 | [hard_robots_10_steps_10_dt_0p1_best_seen.json](../../trials/hard_robots_10_steps_10_dt_0p1_best_seen.json) | simple | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.009 | 0.472 |
| E110 | [hard_robots_10_steps_10_dt_0p1_best_seen.json](../../trials/hard_robots_10_steps_10_dt_0p1_best_seen.json) | soft_degree | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.009 | 0.376 |
| E111 | [hard_robots_10_steps_10_dt_0p1_best_seen.json](../../trials/hard_robots_10_steps_10_dt_0p1_best_seen.json) | gnn_cp_spsa | 10 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.009 | 5.837 |
| E112 | [hard_robots_15_final.json](../../trials/hard_robots_15_final.json) | simple | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 7 | — | 0.013 | 0.553 |
| E113 | [hard_robots_15_final.json](../../trials/hard_robots_15_final.json) | soft_degree | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 7 | — | 0.013 | 0.442 |
| E114 | [hard_robots_15_final.json](../../trials/hard_robots_15_final.json) | gnn_cp_spsa | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 7 | — | 0.013 | 8.008 |
| E115 | [hard_robots_15_steps_10_dt_0p1.json](../../trials/hard_robots_15_steps_10_dt_0p1.json) | simple | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 3 | — | 0.015 | 0.503 |
| E116 | [hard_robots_15_steps_10_dt_0p1.json](../../trials/hard_robots_15_steps_10_dt_0p1.json) | soft_degree | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 3 | — | 0.014 | 0.437 |
| E117 | [hard_robots_15_steps_10_dt_0p1.json](../../trials/hard_robots_15_steps_10_dt_0p1.json) | gnn_cp_spsa | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 2 | — | 0.090 | 7.802 |
| E118 | [hard_robots_15_steps_10_dt_0p1_best_seen.json](../../trials/hard_robots_15_steps_10_dt_0p1_best_seen.json) | simple | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 3 | — | 0.013 | 0.522 |
| E119 | [hard_robots_15_steps_10_dt_0p1_best_seen.json](../../trials/hard_robots_15_steps_10_dt_0p1_best_seen.json) | soft_degree | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 3 | — | 0.013 | 0.438 |
| E120 | [hard_robots_15_steps_10_dt_0p1_best_seen.json](../../trials/hard_robots_15_steps_10_dt_0p1_best_seen.json) | gnn_cp_spsa | 15 | 5 | 16 | 10 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.014 | 7.235 |
| E121 | [smooth_robots_10_steps_20_dt_0p1_cp_fixed.json](../../trials/smooth_robots_10_steps_20_dt_0p1_cp_fixed.json) | simple | 10 | 5 | 16 | 20 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.013 | 0.255 |
| E122 | [smooth_robots_10_steps_20_dt_0p1_cp_fixed.json](../../trials/smooth_robots_10_steps_20_dt_0p1_cp_fixed.json) | soft_degree | 10 | 5 | 16 | 20 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.013 | 0.204 |
| E123 | [smooth_robots_10_steps_20_dt_0p1_cp_fixed.json](../../trials/smooth_robots_10_steps_20_dt_0p1_cp_fixed.json) | gnn_cp_spsa | 10 | 5 | 16 | 20 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 5 | — | 0.011 | 4.952 |
| E124 | [smooth_robots_10_steps_3_dt_0p1.json](../../trials/smooth_robots_10_steps_3_dt_0p1.json) | simple | 10 | 5 | 16 | 3 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 3 | — | 0.009 | 0.249 |
| E125 | [smooth_robots_10_steps_3_dt_0p1.json](../../trials/smooth_robots_10_steps_3_dt_0p1.json) | soft_degree | 10 | 5 | 16 | 3 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 4 | — | 0.034 | 0.202 |
| E126 | [smooth_robots_10_steps_3_dt_0p1.json](../../trials/smooth_robots_10_steps_3_dt_0p1.json) | gnn_cp_spsa | 10 | 5 | 16 | 3 | 0.100 | 5 | 10 | legacy returned trajectory; no status field | 4 | — | 0.029 | 3.240 |

## motion/horizon visualizations

| ID | Source | Method | N | r | P | T | dt | Updates | Collision weight | Status | CP | Overlap pairs | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E127 | [metrics.json](../../visualizations/11-02/10robots_10steps/metrics.json) | simple | 10 | 5 | 16 | 10 | 0.200 | 10 | 10 | feasible | 5 | — | 0.017 | 3.402 |
| E128 | [metrics.json](../../visualizations/11-02/10robots_10steps/metrics.json) | soft_degree | 10 | 5 | 16 | 10 | 0.200 | 10 | 10 | feasible | 5 | — | 0.027 | 1.500 |
| E129 | [metrics.json](../../visualizations/11-02/10robots_10steps/metrics.json) | gnn_cp_spsa | 10 | 5 | 16 | 10 | 0.200 | 10 | 10 | feasible | 5 | — | 0.022 | 6.565 |
| E130 | [metrics.json](../../visualizations/11-02/10robots_10steps/metrics.json) | gnn_cp_autodiff | 10 | 5 | 16 | 10 | 0.200 | 10 | 10 | feasible | 5 | — | 0.049 | 4.320 |
| E131 | [metrics.json](../../visualizations/11-02/10robots_50steps_fixed_goal/metrics.json) | gnn_cp_autodiff | 10 | 5 | 16 | 50 | 0.200 | 10 | 10 | feasible | 5 | — | 0 | 10.848 |
| E132 | [metrics.json](../../visualizations/11-02/10robots_50steps_soft_goal/metrics.json) | gnn_cp_autodiff | 10 | 5 | 16 | 50 | 0.200 | 10 | 10 | feasible | 5 | — | 0.022 | 11.410 |
| E133 | [metrics.json](../../visualizations/11-02/10robots_5steps_soft_goal/metrics.json) | gnn_cp_autodiff | 10 | 5 | 16 | 5 | 0.200 | 10 | 10 | feasible | 5 | — | 0.091 | 6.728 |
| E134 | [metrics.json](../../visualizations/11-09/50robots_r21/metrics.json) | gnn_cp_autodiff | 50 | 21 | 8 | 320 | 0.050 | 5 | 10 | feasible | 22 | — | 8.72e-06 | 28.071 |
| E135 | [metrics.json](../../visualizations/11-09/double_integrator_10m/metrics.json) | gnn_cp_autodiff | 10 | 5 | 8 | 200 | 0.050 | 5 | 10 | feasible | 5 | — | 0.062 | 12.825 |
| E136 | [metrics.json](../../visualizations/11-09/double_integrator_50m/metrics.json) | gnn_cp_autodiff | 10 | 5 | 8 | 640 | 0.050 | 5 | 10 | feasible | 5 | — | 2.90e-05 | 29.778 |
| E137 | [metrics.json](../../visualizations/11-09/double_integrator_random_goals/metrics.json) | gnn_cp_autodiff | 10 | 5 | 8 | 800 | 0.050 | 5 | 10 | feasible | 5 | — | 5.70e-05 | 39.739 |
| E138 | [metrics.json](../../visualizations/11-09/random_goals_20m_clear/metrics.json) | gnn_cp_autodiff | 10 | 5 | 8 | 320 | 0.050 | 5 | 10 | feasible | 5 | — | 1.18e-05 | 20.798 |

