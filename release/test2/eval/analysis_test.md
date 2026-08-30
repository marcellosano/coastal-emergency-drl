# Reward-v2 results — set `test` (18 windows)

baselines: `runs/baselines_v2_B`; sweep: `runs/v2-B`; reference = `static_reference`; PPO variants analysed: default, nomsg; bootstrap n_boot=20,000, seed=0; seed std ddof=1; P = 15,763; generated 2026-08-29T11:20:27.

Severity bins (windows): low=5, medium=5, high=5, severe=3.

## Results block (paste-ready)

| policy | exposure person-h | needless displacement person-h | peak exposed | zero-exposure success | evac lead h |
|---|---:|---:|---:|---:|---:|
| all_monitor | 3,409 | 24,171 | 1,169 | 0.389 | — [0] |
| evacuate_asap | 16 | 122,794 | 16 | 0.989 | 9.00 [1] |
| pce_strict | 3,409 | 24,171 | 1,169 | 0.389 | — [0] |
| pce_extended | 2,241 | 27,821 | 1,061 | 0.389 | -1.14 [7] |
| static_reference | 645 | 24,519 | 486 | 0.822 | — [0] |
| PPO default (w_d=0.2, 5 seeds) | 673 ± 38 | 24,513 ± 10 | 511 ± 35 | 0.789 ± 0.047 | — [0–0] |
| PPO nomsg (5 seeds) | 1,198 ± 1,236 | 24,449 ± 156 | 623 ± 305 | 0.736 ± 0.194 | — [0–0] |

Window means over the 18 test windows (P = 15,763). PPO rows: mean ± std across seeds (n seeds in parentheses). success = 1 iff zero modelled exposure at every hour; evac lead h = first flood − first evacuation, averaged over the windows where both occurred (n in brackets).

**PPO `default`** (seed-mean over 5 seeds) vs `static_reference` on the 18 test windows: exposure +28 person-h per window (95% window-bootstrap CI [+9, +53]; severity-stratified [+12, +52]; won/lost/tied 0/7/11 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement -6 person-h per window (95% window-bootstrap CI [-15, +0]; severity-stratified [-11, +0]; won/lost/tied 2/0/16 windows; 0/5 seeds meet the pre-registered criterion — no majority).

**PPO `nomsg`** (seed-mean over 5 seeds) vs `static_reference` on the 18 test windows: exposure +553 person-h per window (95% window-bootstrap CI [+289, +849]; severity-stratified [+382, +739]; won/lost/tied 0/11/7 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement -70 person-h per window (95% window-bootstrap CI [-175, +0]; severity-stratified [-108, +0]; won/lost/tied 2/0/16 windows; 0/5 seeds meet the pre-registered criterion — no majority).

## 1. Per-policy window means

| policy | kind | harm person-h | displaced person-h | peak exposed | success | return | evac lead h (n) | n_act_monitor | n_act_issue_alert | n_act_deploy_sandbags | n_act_close_road | n_act_open_shelter | n_act_assisted_evacuation | n_act_full_evacuation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_reference | reference | 645 | 24,519 | 486 | 0.822 | -0.362 | — (0) | 22.97 | 0.00 | 1.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| all_monitor | baseline | 3,409 | 24,171 | 1,169 | 0.389 | -0.523 | — (0) | 24.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| evacuate_asap | baseline | 16 | 122,794 | 16 | 0.989 | -1.609 | 9.00 (1) | 19.00 | 0.00 | 0.00 | 0.00 | 0.00 | 5.00 | 0.00 |
| pce_extended | baseline | 2,241 | 27,821 | 1,061 | 0.389 | -0.518 | -1.14 (7) | 21.21 | 0.00 | 0.10 | 0.50 | 1.64 | 0.54 | 0.00 |
| pce_strict | baseline | 3,409 | 24,171 | 1,169 | 0.389 | -0.523 | — (0) | 24.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t100_100_e130_q1_h12 | baseline | 634 | 30,730 | 475 | 0.822 | -0.449 | 5.75 (4) | 22.09 | 0.00 | 1.56 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t100_100_e130_q2_h12 | baseline | 634 | 32,064 | 475 | 0.822 | -0.470 | 5.75 (4) | 21.73 | 0.00 | 1.56 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t100_100_e140_q1_h12 | baseline | 634 | 27,447 | 475 | 0.822 | -0.406 | 5.40 (4) | 22.23 | 0.00 | 1.56 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t100_100_e140_q2_h12 | baseline | 634 | 28,031 | 475 | 0.822 | -0.416 | 5.40 (4) | 22.03 | 0.00 | 1.56 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t100_100_e150_q1_h12 | baseline | 645 | 25,194 | 486 | 0.822 | -0.377 | 5.00 (2) | 22.34 | 0.00 | 1.56 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t100_100_e150_q2_h12 | baseline | 645 | 25,324 | 486 | 0.822 | -0.380 | 5.00 (2) | 22.24 | 0.00 | 1.56 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t100_100_einf_q1_h12 | baseline | 645 | 24,519 | 486 | 0.822 | -0.368 | — (0) | 22.44 | 0.00 | 1.56 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t100_110_e130_q1_h12 | baseline | 634 | 30,730 | 475 | 0.822 | -0.448 | 5.75 (4) | 22.19 | 0.00 | 1.46 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t100_110_e130_q2_h12 | baseline | 634 | 32,064 | 475 | 0.822 | -0.469 | 5.75 (4) | 21.83 | 0.00 | 1.46 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t100_110_e140_q1_h12 | baseline | 634 | 27,447 | 475 | 0.822 | -0.405 | 5.40 (4) | 22.33 | 0.00 | 1.46 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t100_110_e140_q2_h12 | baseline | 634 | 28,031 | 475 | 0.822 | -0.415 | 5.40 (4) | 22.13 | 0.00 | 1.46 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t100_110_e150_q1_h12 | baseline | 645 | 25,194 | 486 | 0.822 | -0.376 | 5.00 (2) | 22.44 | 0.00 | 1.46 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t100_110_e150_q2_h12 | baseline | 645 | 25,324 | 486 | 0.822 | -0.379 | 5.00 (2) | 22.34 | 0.00 | 1.46 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t100_110_einf_q1_h12 | baseline | 645 | 24,519 | 486 | 0.822 | -0.367 | — (0) | 22.54 | 0.00 | 1.46 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t100_120_e130_q1_h12 | baseline | 634 | 30,730 | 475 | 0.822 | -0.446 | 5.75 (4) | 22.38 | 0.00 | 1.27 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t100_120_e130_q2_h12 | baseline | 634 | 32,064 | 475 | 0.822 | -0.467 | 5.75 (4) | 22.02 | 0.00 | 1.27 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t100_120_e140_q1_h12 | baseline | 634 | 27,447 | 475 | 0.822 | -0.403 | 5.40 (4) | 22.52 | 0.00 | 1.27 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t100_120_e140_q2_h12 | baseline | 634 | 28,031 | 475 | 0.822 | -0.413 | 5.40 (4) | 22.32 | 0.00 | 1.27 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t100_120_e150_q1_h12 | baseline | 645 | 25,194 | 486 | 0.822 | -0.374 | 5.00 (2) | 22.63 | 0.00 | 1.27 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t100_120_e150_q2_h12 | baseline | 645 | 25,324 | 486 | 0.822 | -0.377 | 5.00 (2) | 22.53 | 0.00 | 1.27 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t100_120_einf_q1_h12 | baseline | 645 | 24,519 | 486 | 0.822 | -0.365 | — (0) | 22.73 | 0.00 | 1.27 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t100_130_e130_q1_h12 | baseline | 634 | 30,719 | 475 | 0.822 | -0.445 | 5.75 (4) | 22.51 | 0.00 | 1.13 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t100_130_e130_q2_h12 | baseline | 634 | 32,014 | 475 | 0.822 | -0.465 | 5.75 (4) | 22.17 | 0.00 | 1.13 | 0.00 | 0.00 | 0.70 | 0.00 |
| static_tiered_t100_130_e140_q1_h12 | baseline | 634 | 27,447 | 475 | 0.822 | -0.402 | 5.40 (4) | 22.66 | 0.00 | 1.13 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t100_130_e140_q2_h12 | baseline | 634 | 28,031 | 475 | 0.822 | -0.411 | 5.40 (4) | 22.46 | 0.00 | 1.13 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t100_130_e150_q1_h12 | baseline | 645 | 25,194 | 486 | 0.822 | -0.373 | 5.00 (2) | 22.77 | 0.00 | 1.13 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t100_130_e150_q2_h12 | baseline | 645 | 25,324 | 486 | 0.822 | -0.376 | 5.00 (2) | 22.67 | 0.00 | 1.13 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t100_130_einf_q1_h12 | baseline | 645 | 24,519 | 486 | 0.822 | -0.363 | — (0) | 22.87 | 0.00 | 1.13 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t100_140_e130_q1_h12 | baseline | 663 | 30,879 | 493 | 0.789 | -0.447 | 6.36 (5) | 22.66 | 0.00 | 0.99 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t100_140_e130_q2_h12 | baseline | 634 | 32,218 | 475 | 0.822 | -0.466 | 5.95 (4) | 22.30 | 0.00 | 0.99 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t100_140_e140_q1_h12 | baseline | 663 | 27,276 | 493 | 0.789 | -0.400 | 5.75 (4) | 22.81 | 0.00 | 0.99 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t100_140_e140_q2_h12 | baseline | 663 | 27,859 | 493 | 0.789 | -0.409 | 5.75 (4) | 22.61 | 0.00 | 0.99 | 0.00 | 0.00 | 0.40 | 0.00 |
| static_tiered_t100_140_e150_q1_h12 | baseline | 674 | 25,194 | 504 | 0.789 | -0.373 | 5.00 (2) | 22.91 | 0.00 | 0.99 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t100_140_e150_q2_h12 | baseline | 674 | 25,324 | 504 | 0.789 | -0.376 | 5.00 (2) | 22.81 | 0.00 | 0.99 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t100_140_einf_q1_h12 | baseline | 674 | 24,519 | 504 | 0.789 | -0.364 | — (0) | 23.01 | 0.00 | 0.99 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t100_150_e130_q1_h12 | baseline | 715 | 30,988 | 516 | 0.756 | -0.451 | 6.56 (5) | 22.76 | 0.00 | 0.89 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t100_150_e130_q2_h12 | baseline | 634 | 32,304 | 475 | 0.822 | -0.466 | 6.45 (4) | 22.40 | 0.00 | 0.89 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t100_150_e140_q1_h12 | baseline | 715 | 27,557 | 516 | 0.756 | -0.406 | 6.24 (5) | 22.90 | 0.00 | 0.89 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t100_150_e140_q2_h12 | baseline | 665 | 28,119 | 493 | 0.789 | -0.412 | 6.05 (4) | 22.70 | 0.00 | 0.89 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t100_150_e150_q1_h12 | baseline | 726 | 25,177 | 528 | 0.756 | -0.375 | 5.00 (2) | 23.01 | 0.00 | 0.89 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t100_150_e150_q2_h12 | baseline | 726 | 25,305 | 528 | 0.756 | -0.378 | 5.00 (2) | 22.91 | 0.00 | 0.89 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t100_150_einf_q1_h12 | baseline | 726 | 24,514 | 528 | 0.756 | -0.366 | — (0) | 23.11 | 0.00 | 0.89 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t100_inf_e130_q1_h12 | baseline | 743 | 30,989 | 540 | 0.722 | -0.452 | 6.80 (5) | 22.87 | 0.00 | 0.78 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t100_inf_e130_q2_h12 | baseline | 634 | 32,317 | 475 | 0.822 | -0.465 | 6.75 (4) | 22.51 | 0.00 | 0.78 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t100_inf_e140_q1_h12 | baseline | 743 | 27,557 | 540 | 0.722 | -0.407 | 6.48 (5) | 23.01 | 0.00 | 0.78 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t100_inf_e140_q2_h12 | baseline | 665 | 28,133 | 493 | 0.789 | -0.411 | 6.35 (4) | 22.81 | 0.00 | 0.78 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t100_inf_e150_q1_h12 | baseline | 755 | 25,189 | 551 | 0.722 | -0.376 | 6.11 (3) | 23.12 | 0.00 | 0.78 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t100_inf_e150_q2_h12 | baseline | 726 | 25,332 | 528 | 0.756 | -0.377 | 6.00 (2) | 23.02 | 0.00 | 0.78 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t100_inf_einf_q1_h12 | baseline | 755 | 24,423 | 551 | 0.722 | -0.366 | — (0) | 23.22 | 0.00 | 0.78 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t110_110_e130_q1_h12 | baseline | 634 | 30,730 | 475 | 0.822 | -0.447 | 5.75 (4) | 22.29 | 0.00 | 1.36 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t110_110_e130_q2_h12 | baseline | 634 | 32,064 | 475 | 0.822 | -0.468 | 5.75 (4) | 21.93 | 0.00 | 1.36 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t110_110_e140_q1_h12 | baseline | 634 | 27,447 | 475 | 0.822 | -0.404 | 5.40 (4) | 22.43 | 0.00 | 1.36 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t110_110_e140_q2_h12 | baseline | 634 | 28,031 | 475 | 0.822 | -0.414 | 5.40 (4) | 22.23 | 0.00 | 1.36 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t110_110_e150_q1_h12 | baseline | 645 | 25,194 | 486 | 0.822 | -0.375 | 5.00 (2) | 22.54 | 0.00 | 1.36 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t110_110_e150_q2_h12 | baseline | 645 | 25,324 | 486 | 0.822 | -0.378 | 5.00 (2) | 22.44 | 0.00 | 1.36 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t110_110_einf_q1_h12 | baseline | 645 | 24,519 | 486 | 0.822 | -0.366 | — (0) | 22.64 | 0.00 | 1.36 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t110_120_e130_q1_h12 | baseline | 634 | 30,730 | 475 | 0.822 | -0.445 | 5.75 (4) | 22.48 | 0.00 | 1.17 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t110_120_e130_q2_h12 | baseline | 634 | 32,064 | 475 | 0.822 | -0.466 | 5.75 (4) | 22.12 | 0.00 | 1.17 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t110_120_e140_q1_h12 | baseline | 634 | 27,447 | 475 | 0.822 | -0.402 | 5.40 (4) | 22.62 | 0.00 | 1.17 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t110_120_e140_q2_h12 | baseline | 634 | 28,031 | 475 | 0.822 | -0.412 | 5.40 (4) | 22.42 | 0.00 | 1.17 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t110_120_e150_q1_h12 | baseline | 645 | 25,194 | 486 | 0.822 | -0.373 | 5.00 (2) | 22.73 | 0.00 | 1.17 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t110_120_e150_q2_h12 | baseline | 645 | 25,324 | 486 | 0.822 | -0.376 | 5.00 (2) | 22.63 | 0.00 | 1.17 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t110_120_einf_q1_h12 | baseline | 645 | 24,519 | 486 | 0.822 | -0.364 | — (0) | 22.83 | 0.00 | 1.17 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t110_130_e130_q1_h12 | baseline | 634 | 30,719 | 475 | 0.822 | -0.444 | 5.75 (4) | 22.61 | 0.00 | 1.03 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t110_130_e130_q2_h12 | baseline | 634 | 32,014 | 475 | 0.822 | -0.464 | 5.75 (4) | 22.27 | 0.00 | 1.03 | 0.00 | 0.00 | 0.70 | 0.00 |
| static_tiered_t110_130_e140_q1_h12 | baseline | 634 | 27,447 | 475 | 0.822 | -0.401 | 5.40 (4) | 22.76 | 0.00 | 1.03 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t110_130_e140_q2_h12 | baseline | 634 | 28,031 | 475 | 0.822 | -0.410 | 5.40 (4) | 22.56 | 0.00 | 1.03 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t110_130_e150_q1_h12 | baseline | 645 | 25,194 | 486 | 0.822 | -0.372 | 5.00 (2) | 22.87 | 0.00 | 1.03 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t110_130_e150_q2_h12 | baseline | 645 | 25,324 | 486 | 0.822 | -0.375 | 5.00 (2) | 22.77 | 0.00 | 1.03 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t110_130_einf_q1_h12 | baseline | 645 | 24,519 | 486 | 0.822 | -0.362 | — (0) | 22.97 | 0.00 | 1.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t110_140_e130_q1_h12 | baseline | 663 | 30,879 | 493 | 0.789 | -0.446 | 6.36 (5) | 22.76 | 0.00 | 0.89 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t110_140_e130_q2_h12 | baseline | 634 | 32,218 | 475 | 0.822 | -0.465 | 5.95 (4) | 22.40 | 0.00 | 0.89 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t110_140_e140_q1_h12 | baseline | 663 | 27,276 | 493 | 0.789 | -0.399 | 5.75 (4) | 22.91 | 0.00 | 0.89 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t110_140_e140_q2_h12 | baseline | 663 | 27,859 | 493 | 0.789 | -0.408 | 5.75 (4) | 22.71 | 0.00 | 0.89 | 0.00 | 0.00 | 0.40 | 0.00 |
| static_tiered_t110_140_e150_q1_h12 | baseline | 674 | 25,194 | 504 | 0.789 | -0.372 | 5.00 (2) | 23.01 | 0.00 | 0.89 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t110_140_e150_q2_h12 | baseline | 674 | 25,324 | 504 | 0.789 | -0.375 | 5.00 (2) | 22.91 | 0.00 | 0.89 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t110_140_einf_q1_h12 | baseline | 674 | 24,519 | 504 | 0.789 | -0.363 | — (0) | 23.11 | 0.00 | 0.89 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t110_150_e130_q1_h12 | baseline | 715 | 30,988 | 516 | 0.756 | -0.450 | 6.56 (5) | 22.86 | 0.00 | 0.79 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t110_150_e130_q2_h12 | baseline | 634 | 32,304 | 475 | 0.822 | -0.465 | 6.45 (4) | 22.50 | 0.00 | 0.79 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t110_150_e140_q1_h12 | baseline | 715 | 27,557 | 516 | 0.756 | -0.405 | 6.24 (5) | 23.00 | 0.00 | 0.79 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t110_150_e140_q2_h12 | baseline | 665 | 28,119 | 493 | 0.789 | -0.411 | 6.05 (4) | 22.80 | 0.00 | 0.79 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t110_150_e150_q1_h12 | baseline | 726 | 25,177 | 528 | 0.756 | -0.374 | 5.00 (2) | 23.11 | 0.00 | 0.79 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t110_150_e150_q2_h12 | baseline | 726 | 25,305 | 528 | 0.756 | -0.377 | 5.00 (2) | 23.01 | 0.00 | 0.79 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t110_150_einf_q1_h12 | baseline | 726 | 24,514 | 528 | 0.756 | -0.365 | — (0) | 23.21 | 0.00 | 0.79 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t110_inf_e130_q1_h12 | baseline | 743 | 30,989 | 540 | 0.722 | -0.451 | 6.80 (5) | 22.97 | 0.00 | 0.68 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t110_inf_e130_q2_h12 | baseline | 634 | 32,317 | 475 | 0.822 | -0.464 | 6.75 (4) | 22.61 | 0.00 | 0.68 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t110_inf_e140_q1_h12 | baseline | 743 | 27,557 | 540 | 0.722 | -0.406 | 6.48 (5) | 23.11 | 0.00 | 0.68 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t110_inf_e140_q2_h12 | baseline | 665 | 28,133 | 493 | 0.789 | -0.410 | 6.35 (4) | 22.91 | 0.00 | 0.68 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t110_inf_e150_q1_h12 | baseline | 755 | 25,189 | 551 | 0.722 | -0.375 | 6.11 (3) | 23.22 | 0.00 | 0.68 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t110_inf_e150_q2_h12 | baseline | 726 | 25,332 | 528 | 0.756 | -0.376 | 6.00 (2) | 23.12 | 0.00 | 0.68 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t110_inf_einf_q1_h12 | baseline | 755 | 24,423 | 551 | 0.722 | -0.365 | — (0) | 23.32 | 0.00 | 0.68 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t120_120_e130_q1_h12 | baseline | 920 | 30,730 | 601 | 0.700 | -0.462 | 5.75 (4) | 22.67 | 0.00 | 0.98 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t120_120_e130_q2_h12 | baseline | 920 | 32,064 | 601 | 0.700 | -0.482 | 5.75 (4) | 22.31 | 0.00 | 0.98 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t120_120_e140_q1_h12 | baseline | 920 | 27,447 | 601 | 0.700 | -0.418 | 5.40 (4) | 22.81 | 0.00 | 0.98 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t120_120_e140_q2_h12 | baseline | 920 | 28,031 | 601 | 0.700 | -0.428 | 5.40 (4) | 22.61 | 0.00 | 0.98 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t120_120_e150_q1_h12 | baseline | 931 | 25,194 | 612 | 0.700 | -0.390 | 5.00 (2) | 22.92 | 0.00 | 0.98 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t120_120_e150_q2_h12 | baseline | 931 | 25,324 | 612 | 0.700 | -0.392 | 5.00 (2) | 22.82 | 0.00 | 0.98 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t120_120_einf_q1_h12 | baseline | 931 | 24,519 | 612 | 0.700 | -0.380 | — (0) | 23.02 | 0.00 | 0.98 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t120_130_e130_q1_h12 | baseline | 920 | 30,719 | 601 | 0.700 | -0.460 | 5.75 (4) | 22.80 | 0.00 | 0.84 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t120_130_e130_q2_h12 | baseline | 920 | 32,014 | 601 | 0.700 | -0.480 | 5.75 (4) | 22.46 | 0.00 | 0.84 | 0.00 | 0.00 | 0.70 | 0.00 |
| static_tiered_t120_130_e140_q1_h12 | baseline | 920 | 27,447 | 601 | 0.700 | -0.417 | 5.40 (4) | 22.94 | 0.00 | 0.84 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t120_130_e140_q2_h12 | baseline | 920 | 28,031 | 601 | 0.700 | -0.427 | 5.40 (4) | 22.74 | 0.00 | 0.84 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t120_130_e150_q1_h12 | baseline | 931 | 25,194 | 612 | 0.700 | -0.388 | 5.00 (2) | 23.06 | 0.00 | 0.84 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t120_130_e150_q2_h12 | baseline | 931 | 25,324 | 612 | 0.700 | -0.391 | 5.00 (2) | 22.96 | 0.00 | 0.84 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t120_130_einf_q1_h12 | baseline | 931 | 24,519 | 612 | 0.700 | -0.379 | — (0) | 23.16 | 0.00 | 0.84 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t120_140_e130_q1_h12 | baseline | 949 | 30,879 | 619 | 0.667 | -0.463 | 6.36 (5) | 22.94 | 0.00 | 0.70 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t120_140_e130_q2_h12 | baseline | 920 | 32,218 | 601 | 0.700 | -0.481 | 5.95 (4) | 22.59 | 0.00 | 0.70 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t120_140_e140_q1_h12 | baseline | 949 | 27,276 | 619 | 0.667 | -0.415 | 5.75 (4) | 23.10 | 0.00 | 0.70 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t120_140_e140_q2_h12 | baseline | 949 | 27,859 | 619 | 0.667 | -0.425 | 5.75 (4) | 22.90 | 0.00 | 0.70 | 0.00 | 0.00 | 0.40 | 0.00 |
| static_tiered_t120_140_e150_q1_h12 | baseline | 960 | 25,194 | 630 | 0.667 | -0.389 | 5.00 (2) | 23.20 | 0.00 | 0.70 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t120_140_e150_q2_h12 | baseline | 960 | 25,324 | 630 | 0.667 | -0.391 | 5.00 (2) | 23.10 | 0.00 | 0.70 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t120_140_einf_q1_h12 | baseline | 960 | 24,519 | 630 | 0.667 | -0.379 | — (0) | 23.30 | 0.00 | 0.70 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t120_150_e130_q1_h12 | baseline | 1,001 | 30,988 | 642 | 0.633 | -0.466 | 6.56 (5) | 23.04 | 0.00 | 0.60 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t120_150_e130_q2_h12 | baseline | 920 | 32,304 | 601 | 0.700 | -0.481 | 6.45 (4) | 22.69 | 0.00 | 0.60 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t120_150_e140_q1_h12 | baseline | 1,001 | 27,557 | 642 | 0.633 | -0.421 | 6.24 (5) | 23.19 | 0.00 | 0.60 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t120_150_e140_q2_h12 | baseline | 951 | 28,119 | 619 | 0.667 | -0.427 | 6.05 (4) | 22.99 | 0.00 | 0.60 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t120_150_e150_q1_h12 | baseline | 1,012 | 25,177 | 654 | 0.633 | -0.391 | 5.00 (2) | 23.30 | 0.00 | 0.60 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t120_150_e150_q2_h12 | baseline | 1,012 | 25,305 | 654 | 0.633 | -0.393 | 5.00 (2) | 23.20 | 0.00 | 0.60 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t120_150_einf_q1_h12 | baseline | 1,012 | 24,514 | 654 | 0.633 | -0.381 | — (0) | 23.40 | 0.00 | 0.60 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t120_inf_e130_q1_h12 | baseline | 1,029 | 30,989 | 666 | 0.600 | -0.467 | 6.80 (5) | 23.16 | 0.00 | 0.49 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t120_inf_e130_q2_h12 | baseline | 920 | 32,317 | 601 | 0.700 | -0.480 | 6.75 (4) | 22.80 | 0.00 | 0.49 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t120_inf_e140_q1_h12 | baseline | 1,029 | 27,557 | 666 | 0.600 | -0.422 | 6.48 (5) | 23.30 | 0.00 | 0.49 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t120_inf_e140_q2_h12 | baseline | 951 | 28,133 | 619 | 0.667 | -0.426 | 6.35 (4) | 23.10 | 0.00 | 0.49 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t120_inf_e150_q1_h12 | baseline | 1,041 | 25,189 | 677 | 0.600 | -0.392 | 6.11 (3) | 23.41 | 0.00 | 0.49 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t120_inf_e150_q2_h12 | baseline | 1,012 | 25,332 | 654 | 0.633 | -0.393 | 6.00 (2) | 23.31 | 0.00 | 0.49 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t120_inf_einf_q1_h12 | baseline | 1,041 | 24,423 | 677 | 0.600 | -0.381 | — (0) | 23.51 | 0.00 | 0.49 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t130_130_e130_q1_h12 | baseline | 1,355 | 30,547 | 749 | 0.556 | -0.484 | 5.75 (4) | 22.94 | 0.00 | 0.71 | 0.00 | 0.00 | 0.34 | 0.00 |
| static_tiered_t130_130_e130_q2_h12 | baseline | 1,355 | 31,842 | 749 | 0.556 | -0.504 | 5.75 (4) | 22.60 | 0.00 | 0.71 | 0.00 | 0.00 | 0.69 | 0.00 |
| static_tiered_t130_130_e140_q1_h12 | baseline | 1,355 | 27,447 | 749 | 0.556 | -0.443 | 5.40 (4) | 23.08 | 0.00 | 0.71 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t130_130_e140_q2_h12 | baseline | 1,355 | 28,031 | 749 | 0.556 | -0.453 | 5.40 (4) | 22.88 | 0.00 | 0.71 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t130_130_e150_q1_h12 | baseline | 1,366 | 25,194 | 761 | 0.556 | -0.414 | 5.00 (2) | 23.19 | 0.00 | 0.71 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t130_130_e150_q2_h12 | baseline | 1,366 | 25,324 | 761 | 0.556 | -0.417 | 5.00 (2) | 23.09 | 0.00 | 0.71 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t130_130_einf_q1_h12 | baseline | 1,366 | 24,519 | 761 | 0.556 | -0.405 | — (0) | 23.29 | 0.00 | 0.71 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t130_140_e130_q1_h12 | baseline | 1,383 | 30,868 | 768 | 0.522 | -0.489 | 5.13 (6) | 23.08 | 0.00 | 0.57 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t130_140_e130_q2_h12 | baseline | 1,355 | 32,168 | 749 | 0.556 | -0.507 | 4.56 (5) | 22.73 | 0.00 | 0.57 | 0.00 | 0.00 | 0.70 | 0.00 |
| static_tiered_t130_140_e140_q1_h12 | baseline | 1,383 | 27,276 | 768 | 0.522 | -0.441 | 5.75 (4) | 23.23 | 0.00 | 0.57 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t130_140_e140_q2_h12 | baseline | 1,383 | 27,859 | 768 | 0.522 | -0.451 | 5.75 (4) | 23.03 | 0.00 | 0.57 | 0.00 | 0.00 | 0.40 | 0.00 |
| static_tiered_t130_140_e150_q1_h12 | baseline | 1,395 | 25,194 | 779 | 0.522 | -0.415 | 5.00 (2) | 23.33 | 0.00 | 0.57 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t130_140_e150_q2_h12 | baseline | 1,395 | 25,324 | 779 | 0.522 | -0.417 | 5.00 (2) | 23.23 | 0.00 | 0.57 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t130_140_einf_q1_h12 | baseline | 1,395 | 24,519 | 779 | 0.522 | -0.405 | — (0) | 23.43 | 0.00 | 0.57 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t130_150_e130_q1_h12 | baseline | 1,435 | 30,977 | 791 | 0.489 | -0.492 | 5.30 (6) | 23.18 | 0.00 | 0.47 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t130_150_e130_q2_h12 | baseline | 1,355 | 32,254 | 749 | 0.556 | -0.507 | 4.96 (5) | 22.83 | 0.00 | 0.47 | 0.00 | 0.00 | 0.70 | 0.00 |
| static_tiered_t130_150_e140_q1_h12 | baseline | 1,435 | 27,557 | 791 | 0.489 | -0.447 | 6.24 (5) | 23.32 | 0.00 | 0.47 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t130_150_e140_q2_h12 | baseline | 1,386 | 28,119 | 768 | 0.522 | -0.453 | 6.05 (4) | 23.12 | 0.00 | 0.47 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t130_150_e150_q1_h12 | baseline | 1,447 | 25,177 | 802 | 0.489 | -0.417 | 5.00 (2) | 23.43 | 0.00 | 0.47 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t130_150_e150_q2_h12 | baseline | 1,447 | 25,305 | 802 | 0.489 | -0.420 | 5.00 (2) | 23.33 | 0.00 | 0.47 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t130_150_einf_q1_h12 | baseline | 1,447 | 24,514 | 802 | 0.489 | -0.407 | — (0) | 23.53 | 0.00 | 0.47 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t130_inf_e130_q1_h12 | baseline | 1,464 | 30,977 | 814 | 0.456 | -0.493 | 5.50 (6) | 23.29 | 0.00 | 0.36 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t130_inf_e130_q2_h12 | baseline | 1,355 | 32,267 | 749 | 0.556 | -0.506 | 5.20 (5) | 22.94 | 0.00 | 0.36 | 0.00 | 0.00 | 0.70 | 0.00 |
| static_tiered_t130_inf_e140_q1_h12 | baseline | 1,464 | 27,557 | 814 | 0.456 | -0.448 | 6.48 (5) | 23.43 | 0.00 | 0.36 | 0.00 | 0.00 | 0.21 | 0.00 |
| static_tiered_t130_inf_e140_q2_h12 | baseline | 1,386 | 28,133 | 768 | 0.522 | -0.453 | 6.35 (4) | 23.23 | 0.00 | 0.36 | 0.00 | 0.00 | 0.41 | 0.00 |
| static_tiered_t130_inf_e150_q1_h12 | baseline | 1,475 | 25,189 | 826 | 0.456 | -0.418 | 6.11 (3) | 23.54 | 0.00 | 0.36 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t130_inf_e150_q2_h12 | baseline | 1,447 | 25,332 | 802 | 0.489 | -0.419 | 6.00 (2) | 23.44 | 0.00 | 0.36 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t130_inf_einf_q1_h12 | baseline | 1,475 | 24,423 | 826 | 0.456 | -0.407 | — (0) | 23.64 | 0.00 | 0.36 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t140_140_e130_q1_h12 | baseline | 1,386 | 30,135 | 768 | 0.522 | -0.478 | 5.60 (6) | 23.23 | 0.00 | 0.41 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t140_140_e130_q2_h12 | baseline | 1,355 | 31,506 | 749 | 0.556 | -0.497 | 4.92 (5) | 22.88 | 0.00 | 0.41 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t140_140_e140_q1_h12 | baseline | 2,267 | 27,276 | 916 | 0.456 | -0.496 | 5.75 (4) | 23.39 | 0.00 | 0.41 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t140_140_e140_q2_h12 | baseline | 2,267 | 27,859 | 916 | 0.456 | -0.505 | 5.75 (4) | 23.19 | 0.00 | 0.41 | 0.00 | 0.00 | 0.40 | 0.00 |
| static_tiered_t140_140_e150_q1_h12 | baseline | 2,278 | 25,194 | 928 | 0.456 | -0.469 | 5.00 (2) | 23.49 | 0.00 | 0.41 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t140_140_e150_q2_h12 | baseline | 2,278 | 25,324 | 928 | 0.456 | -0.472 | 5.00 (2) | 23.39 | 0.00 | 0.41 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t140_140_einf_q1_h12 | baseline | 2,278 | 24,519 | 928 | 0.456 | -0.460 | — (0) | 23.59 | 0.00 | 0.41 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t140_150_e130_q1_h12 | baseline | 1,435 | 30,245 | 791 | 0.489 | -0.482 | 5.70 (6) | 23.32 | 0.00 | 0.32 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t140_150_e130_q2_h12 | baseline | 1,355 | 31,594 | 749 | 0.556 | -0.497 | 5.32 (5) | 22.97 | 0.00 | 0.32 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t140_150_e140_q1_h12 | baseline | 2,316 | 27,385 | 940 | 0.422 | -0.500 | 6.55 (5) | 23.48 | 0.00 | 0.32 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t140_150_e140_q2_h12 | baseline | 2,267 | 27,948 | 916 | 0.456 | -0.506 | 6.44 (4) | 23.28 | 0.00 | 0.32 | 0.00 | 0.00 | 0.40 | 0.00 |
| static_tiered_t140_150_e150_q1_h12 | baseline | 2,328 | 25,177 | 951 | 0.422 | -0.471 | 5.00 (2) | 23.58 | 0.00 | 0.32 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t140_150_e150_q2_h12 | baseline | 2,328 | 25,305 | 951 | 0.422 | -0.474 | 5.00 (2) | 23.48 | 0.00 | 0.32 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t140_150_einf_q1_h12 | baseline | 2,328 | 24,514 | 951 | 0.422 | -0.462 | — (0) | 23.68 | 0.00 | 0.32 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_t140_inf_e130_q1_h12 | baseline | 1,464 | 30,245 | 814 | 0.456 | -0.482 | 5.90 (6) | 23.43 | 0.00 | 0.21 | 0.00 | 0.00 | 0.36 | 0.00 |
| static_tiered_t140_inf_e130_q2_h12 | baseline | 1,355 | 31,608 | 749 | 0.556 | -0.496 | 5.56 (5) | 23.08 | 0.00 | 0.21 | 0.00 | 0.00 | 0.71 | 0.00 |
| static_tiered_t140_inf_e140_q1_h12 | baseline | 2,345 | 27,385 | 963 | 0.389 | -0.500 | 6.80 (5) | 23.59 | 0.00 | 0.21 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t140_inf_e140_q2_h12 | baseline | 2,267 | 27,961 | 916 | 0.456 | -0.505 | 6.75 (4) | 23.39 | 0.00 | 0.21 | 0.00 | 0.00 | 0.40 | 0.00 |
| static_tiered_t140_inf_e150_q1_h12 | baseline | 2,356 | 25,189 | 975 | 0.389 | -0.472 | 6.11 (3) | 23.69 | 0.00 | 0.21 | 0.00 | 0.00 | 0.10 | 0.00 |
| static_tiered_t140_inf_e150_q2_h12 | baseline | 2,328 | 25,332 | 951 | 0.422 | -0.473 | 6.00 (2) | 23.59 | 0.00 | 0.21 | 0.00 | 0.00 | 0.20 | 0.00 |
| static_tiered_t140_inf_einf_q1_h12 | baseline | 2,356 | 24,423 | 975 | 0.389 | -0.461 | — (0) | 23.79 | 0.00 | 0.21 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_tiered_tuned | baseline | 645 | 24,519 | 486 | 0.822 | -0.362 | — (0) | 22.97 | 0.00 | 1.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| static_trigger_tuned | baseline | 645 | 24,519 | 486 | 0.822 | -0.366 | — (0) | 22.64 | 0.00 | 1.36 | 0.00 | 0.00 | 0.00 | 0.00 |
| default (seed-mean, 5 seeds) | ppo | 673 | 24,513 | 511 | 0.789 | -0.378 | — (0) | 21.38 | 0.00 | 1.72 | 0.22 | 0.68 | 0.00 | 0.00 |
| nomsg (seed-mean, 5 seeds) | ppo | 1,198 | 24,449 | 623 | 0.736 | -0.402 | — (0) | 22.10 | 0.00 | 1.60 | 0.30 | 0.00 | 0.00 | 0.00 |

PPO rows here are the per-window seed-mean policy (each window's value averaged over seeds first); its evac lead n counts windows with a lead in ≥ 1 seed, so it differs from the across-seed mean of per-seed leads in 1b / the results block.

### 1b. PPO variants — per seed, and mean ± std across seeds

| variant | seed | harm person-h | displaced person-h | peak exposed | success | return | evac lead h (n) | n_act_monitor | n_act_issue_alert | n_act_deploy_sandbags | n_act_close_road | n_act_open_shelter | n_act_assisted_evacuation | n_act_full_evacuation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 0 | 645 | 24,519 | 486 | 0.822 | -0.375 | — (0) | 21.70 | 0.00 | 2.00 | 0.00 | 0.30 | 0.00 | 0.00 |
| default | 1 | 719 | 24,514 | 560 | 0.756 | -0.372 | — (0) | 22.47 | 0.00 | 1.44 | 0.00 | 0.09 | 0.00 | 0.00 |
| default | 2 | 645 | 24,519 | 486 | 0.822 | -0.372 | — (0) | 21.78 | 0.00 | 2.00 | 0.22 | 0.00 | 0.00 | 0.00 |
| default | 3 | 645 | 24,519 | 486 | 0.822 | -0.401 | — (0) | 18.69 | 0.00 | 2.00 | 0.40 | 2.91 | 0.00 | 0.00 |
| default | 4 | 711 | 24,496 | 536 | 0.722 | -0.368 | — (0) | 22.27 | 0.00 | 1.14 | 0.50 | 0.09 | 0.00 | 0.00 |
| **default** | mean ± std (n=5) | 673 ± 38 | 24,513 ± 10 | 511 ± 35 | 0.789 ± 0.047 | -0.378 ± 0.013 | — | 21.38 ± 1.54 | 0.00 ± 0.00 | 1.72 ± 0.40 | 0.22 ± 0.23 | 0.68 ± 1.25 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| nomsg | 0 | 645 | 24,519 | 486 | 0.822 | -0.372 | — (0) | 21.89 | 0.00 | 2.00 | 0.11 | 0.00 | 0.00 | 0.00 |
| nomsg | 1 | 3,409 | 24,171 | 1,169 | 0.389 | -0.523 | — (0) | 23.63 | 0.00 | 0.00 | 0.37 | 0.00 | 0.00 | 0.00 |
| nomsg | 2 | 645 | 24,519 | 486 | 0.822 | -0.372 | — (0) | 22.00 | 0.00 | 2.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| nomsg | 3 | 645 | 24,519 | 486 | 0.822 | -0.372 | — (0) | 21.50 | 0.00 | 2.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| nomsg | 4 | 645 | 24,519 | 486 | 0.822 | -0.372 | — (0) | 21.50 | 0.00 | 2.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| **nomsg** | mean ± std (n=5) | 1,198 ± 1,236 | 24,449 ± 156 | 623 ± 305 | 0.736 ± 0.194 | -0.402 ± 0.067 | — | 22.10 ± 0.88 | 0.00 ± 0.00 | 1.60 ± 0.89 | 0.30 ± 0.23 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## 2. Paired comparison vs `static_reference` (per-window differences, PPO − reference)

### default

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 18 | 0.000 | no | no |
| 1 | +74 | +0 | [+0, +199] | [+0, +193] | 0 / 3 / 15 | 0.000 | no | no |
| 2 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 18 | 0.000 | no | no |
| 3 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 18 | 0.000 | no | no |
| 4 | +65 | +0 | [+26, +117] | [+39, +91] | 0 / 5 / 13 | 0.000 | no | no |
| seed-mean (5 seeds) | +28 | +0 | [+9, +53] | [+12, +52] | 0 / 7 / 11 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -0 | +0 | [-0, +0] | [-0, +0] | 2 / 0 / 16 | 0.880 | no | no |
| 1 | -5 | +0 | [-16, +0] | [-16, +0] | 2 / 0 / 16 | 0.880 | no | no |
| 2 | -0 | +0 | [-0, +0] | [-0, +0] | 2 / 0 / 16 | 0.880 | no | no |
| 3 | -0 | +0 | [-0, +0] | [-0, +0] | 2 / 0 / 16 | 0.880 | no | no |
| 4 | -23 | +0 | [-60, +0] | [-39, +0] | 2 / 0 / 16 | 0.880 | no | no |
| seed-mean (5 seeds) | -6 | +0 | [-15, +0] | [-11, +0] | 2 / 0 / 16 | 0.880 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

### nomsg

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 18 | 0.000 | no | no |
| 1 | +2,763 | +2,546 | [+1,443, +4,245] | [+1,908, +3,697] | 0 / 11 / 7 | 0.000 | no | no |
| 2 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 18 | 0.000 | no | no |
| 3 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 18 | 0.000 | no | no |
| 4 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 18 | 0.000 | no | no |
| seed-mean (5 seeds) | +553 | +509 | [+289, +849] | [+382, +739] | 0 / 11 / 7 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -0 | +0 | [-0, +0] | [-0, +0] | 2 / 0 / 16 | 0.880 | no | no |
| 1 | -348 | +0 | [-876, +0] | [-539, +0] | 2 / 0 / 16 | 0.880 | no | no |
| 2 | -0 | +0 | [-0, +0] | [-0, +0] | 2 / 0 / 16 | 0.880 | no | no |
| 3 | -0 | +0 | [-0, +0] | [-0, +0] | 2 / 0 / 16 | 0.880 | no | no |
| 4 | -0 | +0 | [-0, +0] | [-0, +0] | 2 / 0 / 16 | 0.880 | no | no |
| seed-mean (5 seeds) | -70 | +0 | [-175, +0] | [-108, +0] | 2 / 0 / 16 | 0.880 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

Bootstrap: 20,000 resamples of the 18 windows with replacement, percentile 95% CI of the mean paired difference; the stratified variant resamples within each severity bin (bin sizes preserved). Tied = |diff| ≤ 1e-06 person-h. The same resample indices are used for every comparison.

## 3. Per-severity-bin breakdown (window means within bin)

| policy | low harm | medium harm | high harm | severe harm | low displaced | medium displaced | high displaced | severe displaced | low success | medium success | high success | severe success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_reference | 0 | 0 | 445 | 3,130 | 0 | 0 | 0 | 147,114 | 1.00 | 1.00 | 0.80 | 0.27 |
| all_monitor | 0 | 1,441 | 5,939 | 8,151 | 0 | 0 | 0 | 145,026 | 1.00 | 0.40 | 0.00 | 0.00 |
| evacuate_asap | 0 | 0 | 0 | 94 | 110,374 | 108,933 | 104,435 | 197,195 | 1.00 | 1.00 | 1.00 | 0.93 |
| pce_strict | 0 | 1,441 | 5,939 | 8,151 | 0 | 0 | 0 | 145,026 | 1.00 | 0.40 | 0.00 | 0.00 |
| pce_extended | 0 | 1,441 | 3,358 | 5,449 | 0 | 0 | 10,265 | 149,814 | 1.00 | 0.40 | 0.00 | 0.00 |
| PPO default | 0 | 41 | 472 | 3,184 | 0 | 0 | 0 | 147,080 | 1.00 | 0.96 | 0.75 | 0.21 |
| PPO nomsg | 0 | 288 | 1,544 | 4,135 | 0 | 0 | 0 | 146,697 | 1.00 | 0.88 | 0.64 | 0.21 |

Bins (n windows): low=5, medium=5, high=5, severe=3. PPO rows are the seed-mean policy.

## 4. Exposure-vs-displacement Pareto: static-trigger grid vs PPO w_d variants

Static grid: 30 points (trigger=10, sandbag=10, both=10); combined non-dominated front: 8 points (minimising both harm and displaced person-h). trigger-only front: 5; sandbag-only front: 7; both-only front: 5.

| policy | w_d / (τ,q,h[,action]) | harm person-h | displaced person-h | status vs static front (all) | vs trigger-only | vs sandbag-only | vs both-only | dominated by | best static displaced at ≤ this harm | best static harm at ≤ this displaced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO default (seed-mean) | 0.20 | 673 | 24,513 | on front (gap) | beyond | on | beyond |  | 24,519 | 3,094 |
|   seed 0 |  | 645 | 24,519 | beyond front | beyond | beyond | beyond |  |  |  |
|   seed 1 |  | 719 | 24,514 | on front (gap) | beyond | on | beyond |  |  |  |
|   seed 2 |  | 645 | 24,519 | beyond front | beyond | beyond | beyond |  |  |  |
|   seed 3 |  | 645 | 24,519 | beyond front | beyond | beyond | beyond |  |  |  |
|   seed 4 |  | 711 | 24,496 | beyond front | beyond | beyond | beyond |  |  |  |
| static_reference |  | 645 | 24,519 | on front (= static_sandbag_t100_q2_h12) | beyond | on | beyond |  |  |  |
| all_monitor |  | 3,409 | 24,171 | on front (gap) | on | on | on |  |  |  |
| evacuate_asap |  | 16 | 122,794 | on front (gap) | on | on | on |  |  |  |
| pce_strict |  | 3,409 | 24,171 | on front (gap) | on | on | on |  |  |  |
| pce_extended |  | 2,241 | 27,821 | dominated (outside front) | on | dominated | beyond | static_sandbag_t100_q2_h12, static_sandbag_t110_q2_h12, static_sandbag_t60_q2_h12, static_sandbag_t70_q2_h12 … |  |  |

Combined static front (all families, sorted by harm):

| grid point | family | τ cm | q | h | harm person-h | displaced person-h | on own-family front |
|---|---:|---:|---:|---:|---:|---:|---:|
| static_trigger_t110_q2_h12 | trigger | 110 | 2 | 12 | 634 | 39,720 | yes |
| static_sandbag_t100_q2_h12 | sandbag | 100 | 2 | 12 | 645 | 24,519 | yes |
| static_sandbag_t110_q2_h12 | sandbag | 110 | 2 | 12 | 645 | 24,519 | yes |
| static_sandbag_t60_q2_h12 | sandbag | 60 | 2 | 12 | 645 | 24,519 | yes |
| static_sandbag_t70_q2_h12 | sandbag | 70 | 2 | 12 | 645 | 24,519 | yes |
| static_sandbag_t80_q2_h12 | sandbag | 80 | 2 | 12 | 645 | 24,519 | yes |
| static_sandbag_t90_q2_h12 | sandbag | 90 | 2 | 12 | 645 | 24,519 | yes |
| static_sandbag_t150_q2_h12 | sandbag | 150 | 2 | 12 | 3,094 | 24,500 | yes |

Per-family fronts: **trigger** = static_trigger_t110_q2_h12, static_trigger_t120_q2_h12, static_trigger_t130_q2_h12, static_trigger_t140_q2_h12, static_trigger_t150_q2_h12; **sandbag** = static_sandbag_t100_q2_h12, static_sandbag_t110_q2_h12, static_sandbag_t60_q2_h12, static_sandbag_t70_q2_h12, static_sandbag_t80_q2_h12, static_sandbag_t90_q2_h12, static_sandbag_t150_q2_h12; **both** = static_both_t110_q2_h12, static_both_t120_q2_h12, static_both_t130_q2_h12, static_both_t140_q2_h12, static_both_t150_q2_h12

`dominated` = some static grid point has ≤ harm and ≤ displaced (strictly better in one) → PPO sits outside (above) the static front; `beyond front` = non-dominated AND strictly dominates at least one FRONT point (pushes the front inward); `on front` = non-dominated but dominates no front point (coincides with a grid point, or fills a gap of the front). The `vs <family>-only` columns apply the same test against that action family's grid alone.
