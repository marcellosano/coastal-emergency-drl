# Reward-v2 results — set `test` (18 windows)

baselines: `runs/baselines_v2_final`; sweep: `runs/v2-main`; reference = `static_trigger_tuned`; PPO variants analysed: default, wd0.1, wd0.4, nomsg; bootstrap n_boot=20,000, seed=0; seed std ddof=1; P = 15,763; generated 2026-08-29T00:24:34.

Severity bins (windows): low=5, medium=5, high=5, severe=3.

## Results block (paste-ready)

| policy | exposure person-h | needless displacement person-h | peak exposed | zero-exposure success | evac lead h |
|---|---:|---:|---:|---:|---:|
| all_monitor | 2,424 | 40,920 | 805 | 0.389 | — [0] |
| evacuate_asap | 0 | 134,787 | 0 | 1.000 | — [0] |
| pce_strict | 2,424 | 40,920 | 805 | 0.389 | -1.67 [3] |
| pce_extended | 1,439 | 47,269 | 722 | 0.389 | -0.88 [8] |
| static_trigger_tuned (τ=120, q=1, h=12, action=deploy_sandbags) | 308 | 41,721 | 233 | 0.722 | -1.00 [2] |
| PPO default (w_d=0.2, 5 seeds) | 262 ± 26 | 42,007 ± 0 | 187 ± 26 | 0.767 ± 0.025 | -1.00 [0–2] |
| PPO wd0.1 (w_d=0.1, 5 seeds) | 525 ± 351 | 41,904 ± 153 | 362 ± 233 | 0.622 ± 0.190 | — [0–0] |
| PPO wd0.4 (w_d=0.4, 5 seeds) | 251 ± 0 | 42,007 ± 0 | 176 ± 0 | 0.778 ± 0.000 | — [0–0] |
| PPO nomsg (5 seeds) | 285 ± 77 | 42,007 ± 0 | 210 ± 77 | 0.744 ± 0.075 | — [0–0] |

Window means over the 18 test windows (P = 15,763). PPO rows: mean ± std across seeds (n seeds in parentheses). success = 1 iff zero modelled exposure at every hour; evac lead h = first flood − first evacuation, averaged over the windows where both occurred (n in brackets).

**PPO `default`** (seed-mean over 5 seeds) vs `static_trigger_tuned` on the 18 test windows: exposure -46 person-h per window (95% window-bootstrap CI [-172, +34]; severity-stratified [-172, +34]; won/lost/tied 1/1/16 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement +286 person-h per window (95% window-bootstrap CI [-0, +801]; severity-stratified [-0, +686]; won/lost/tied 1/2/15 windows; 0/5 seeds meet the pre-registered criterion — no majority).

**PPO `wd0.1`** (seed-mean over 5 seeds) vs `static_trigger_tuned` on the 18 test windows: exposure +217 person-h per window (95% window-bootstrap CI [+57, +389]; severity-stratified [+69, +366]; won/lost/tied 1/9/8 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement +183 person-h per window (95% window-bootstrap CI [-0, +503]; severity-stratified [-0, +412]; won/lost/tied 1/2/15 windows; 0/5 seeds meet the pre-registered criterion — no majority).

**PPO `wd0.4`** (seed-mean over 5 seeds) vs `static_trigger_tuned` on the 18 test windows: exposure -57 person-h per window (95% window-bootstrap CI [-172, +0]; severity-stratified [-172, +0]; won/lost/tied 1/0/17 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement +286 person-h per window (95% window-bootstrap CI [-0, +801]; severity-stratified [-0, +686]; won/lost/tied 1/2/15 windows; 0/5 seeds meet the pre-registered criterion — no majority).

**PPO `nomsg`** (seed-mean over 5 seeds) vs `static_trigger_tuned` on the 18 test windows: exposure -23 person-h per window (95% window-bootstrap CI [-160, +69]; severity-stratified [-149, +57]; won/lost/tied 1/3/14 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement +286 person-h per window (95% window-bootstrap CI [-0, +801]; severity-stratified [-0, +686]; won/lost/tied 1/2/15 windows; 0/5 seeds meet the pre-registered criterion — no majority).

## 1. Per-policy window means

| policy | kind | harm person-h | displaced person-h | peak exposed | success | return | evac lead h (n) | n_act_monitor | n_act_issue_alert | n_act_deploy_sandbags | n_act_close_road | n_act_open_shelter | n_act_assisted_evacuation | n_act_full_evacuation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_trigger_tuned | reference | 308 | 41,721 | 233 | 0.722 | -0.559 | -1.00 (2) | 23.28 | 0.00 | 0.56 | 0.00 | 0.00 | 0.00 | 0.17 |
| all_monitor | baseline | 2,424 | 40,920 | 805 | 0.389 | -0.673 | — (0) | 24.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| evacuate_asap | baseline | 0 | 134,787 | 0 | 1.000 | -1.760 | — (0) | 19.00 | 0.00 | 0.00 | 0.00 | 0.00 | 5.00 | 0.00 |
| pce_extended | baseline | 1,439 | 47,269 | 722 | 0.389 | -0.718 | -0.88 (8) | 20.89 | 0.00 | 0.11 | 0.50 | 1.67 | 0.72 | 0.11 |
| pce_strict | baseline | 2,424 | 40,920 | 805 | 0.389 | -0.678 | -1.67 (3) | 23.83 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.17 |
| default (seed-mean, 5 seeds) | ppo | 262 | 42,007 | 187 | 0.767 | -0.593 | -1.00 (2) | 19.24 | 0.00 | 3.68 | 0.28 | 0.77 | 0.00 | 0.03 |
| wd0.1 (seed-mean, 5 seeds) | ppo | 525 | 41,904 | 362 | 0.622 | -0.340 | — (0) | 19.44 | 0.00 | 2.79 | 0.12 | 1.64 | 0.00 | 0.00 |
| wd0.4 (seed-mean, 5 seeds) | ppo | 251 | 42,007 | 176 | 0.778 | -1.131 | — (0) | 18.28 | 0.00 | 3.19 | 0.39 | 2.14 | 0.00 | 0.00 |
| nomsg (seed-mean, 5 seeds) | ppo | 285 | 42,007 | 210 | 0.744 | -0.600 | — (0) | 18.79 | 0.00 | 4.39 | 0.20 | 0.62 | 0.00 | 0.00 |

PPO rows here are the per-window seed-mean policy (each window's value averaged over seeds first); its evac lead n counts windows with a lead in ≥ 1 seed, so it differs from the across-seed mean of per-seed leads in 1b / the results block.

### 1b. PPO variants — per seed, and mean ± std across seeds

| variant | seed | harm person-h | displaced person-h | peak exposed | success | return | evac lead h (n) | n_act_monitor | n_act_issue_alert | n_act_deploy_sandbags | n_act_close_road | n_act_open_shelter | n_act_assisted_evacuation | n_act_full_evacuation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 0 | 251 | 42,007 | 176 | 0.778 | -0.598 | — (0) | 18.67 | 0.00 | 4.94 | 0.39 | 0.00 | 0.00 | 0.00 |
| default | 1 | 251 | 42,007 | 176 | 0.778 | -0.599 | — (0) | 18.56 | 0.00 | 5.00 | 0.44 | 0.00 | 0.00 | 0.00 |
| default | 2 | 251 | 42,007 | 176 | 0.778 | -0.599 | — (0) | 17.61 | 0.00 | 2.06 | 0.50 | 3.83 | 0.00 | 0.00 |
| default | 3 | 251 | 42,007 | 176 | 0.778 | -0.598 | — (0) | 19.00 | 0.00 | 4.94 | 0.06 | 0.00 | 0.00 | 0.00 |
| default | 4 | 308 | 42,007 | 233 | 0.722 | -0.572 | -1.00 (2) | 22.39 | 0.00 | 1.44 | 0.00 | 0.00 | 0.00 | 0.17 |
| **default** | mean ± std (n=5) | 262 ± 26 | 42,007 ± 0 | 187 ± 26 | 0.767 ± 0.025 | -0.593 ± 0.012 | -1.00 | 19.24 ± 1.83 | 0.00 ± 0.00 | 3.68 ± 1.77 | 0.28 ± 0.23 | 0.77 ± 1.71 | 0.00 ± 0.00 | 0.03 ± 0.07 |
| wd0.1 | 0 | 251 | 42,007 | 176 | 0.778 | -0.332 | — (0) | 19.00 | 0.00 | 5.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| wd0.1 | 1 | 251 | 42,007 | 176 | 0.778 | -0.332 | — (0) | 19.00 | 0.00 | 4.22 | 0.00 | 0.78 | 0.00 | 0.00 |
| wd0.1 | 2 | 880 | 41,835 | 664 | 0.389 | -0.364 | — (0) | 18.33 | 0.00 | 1.28 | 0.44 | 3.94 | 0.00 | 0.00 |
| wd0.1 | 3 | 937 | 41,664 | 563 | 0.444 | -0.357 | — (0) | 20.00 | 0.00 | 0.50 | 0.00 | 3.50 | 0.00 | 0.00 |
| wd0.1 | 4 | 308 | 42,007 | 233 | 0.722 | -0.315 | — (0) | 20.89 | 0.00 | 2.94 | 0.17 | 0.00 | 0.00 | 0.00 |
| **wd0.1** | mean ± std (n=5) | 525 ± 351 | 41,904 ± 153 | 362 ± 233 | 0.622 ± 0.190 | -0.340 ± 0.020 | — | 19.44 ± 1.00 | 0.00 ± 0.00 | 2.79 ± 1.90 | 0.12 ± 0.19 | 1.64 ± 1.93 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| wd0.4 | 0 | 251 | 42,007 | 176 | 0.778 | -1.132 | — (0) | 18.50 | 0.00 | 4.44 | 0.50 | 0.56 | 0.00 | 0.00 |
| wd0.4 | 1 | 251 | 42,007 | 176 | 0.778 | -1.132 | — (0) | 18.61 | 0.00 | 3.06 | 0.00 | 2.33 | 0.00 | 0.00 |
| wd0.4 | 2 | 251 | 42,007 | 176 | 0.778 | -1.132 | — (0) | 17.61 | 0.00 | 2.00 | 0.44 | 3.94 | 0.00 | 0.00 |
| wd0.4 | 3 | 251 | 42,007 | 176 | 0.778 | -1.132 | — (0) | 17.61 | 0.00 | 2.00 | 0.50 | 3.89 | 0.00 | 0.00 |
| wd0.4 | 4 | 251 | 42,007 | 176 | 0.778 | -1.126 | — (0) | 19.06 | 0.00 | 4.44 | 0.50 | 0.00 | 0.00 | 0.00 |
| **wd0.4** | mean ± std (n=5) | 251 ± 0 | 42,007 ± 0 | 176 ± 0 | 0.778 ± 0.000 | -1.131 ± 0.002 | — | 18.28 ± 0.64 | 0.00 ± 0.00 | 3.19 ± 1.22 | 0.39 ± 0.22 | 2.14 ± 1.83 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| nomsg | 0 | 422 | 42,007 | 347 | 0.611 | -0.605 | — (0) | 18.89 | 0.00 | 2.67 | 0.00 | 2.44 | 0.00 | 0.00 |
| nomsg | 1 | 251 | 42,007 | 176 | 0.778 | -0.599 | — (0) | 18.50 | 0.00 | 5.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| nomsg | 2 | 251 | 42,007 | 176 | 0.778 | -0.597 | — (0) | 19.06 | 0.00 | 4.28 | 0.00 | 0.67 | 0.00 | 0.00 |
| nomsg | 3 | 251 | 42,007 | 176 | 0.778 | -0.599 | — (0) | 19.00 | 0.00 | 5.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| nomsg | 4 | 251 | 42,007 | 176 | 0.778 | -0.599 | — (0) | 18.50 | 0.00 | 5.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| **nomsg** | mean ± std (n=5) | 285 ± 77 | 42,007 ± 0 | 210 ± 77 | 0.744 ± 0.075 | -0.600 ± 0.003 | — | 18.79 ± 0.27 | 0.00 ± 0.00 | 4.39 ± 1.01 | 0.20 ± 0.27 | 0.62 ± 1.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## 2. Paired comparison vs `static_trigger_tuned` (per-window differences, PPO − reference)

### default

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 1 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 2 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 3 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 4 | +0 | +0 | [-172, +172] | [-172, +172] | 1 / 1 / 16 | 0.352 | no | no |
| seed-mean (5 seeds) | -46 | +0 | [-172, +34] | [-172, +34] | 1 / 1 / 16 | 0.637 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 1 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 2 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 3 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 4 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| seed-mean (5 seeds) | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

### wd0.1

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 1 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 2 | +572 | +515 | [+286, +858] | [+343, +801] | 0 / 9 / 9 | 0.000 | no | no |
| 3 | +629 | +0 | [+229, +1,144] | [+229, +1,029] | 0 / 7 / 11 | 0.000 | no | no |
| 4 | +0 | +0 | [-172, +172] | [-172, +172] | 1 / 1 / 16 | 0.352 | no | no |
| seed-mean (5 seeds) | +217 | +103 | [+57, +389] | [+69, +366] | 1 / 9 / 8 | 0.005 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 1 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 2 | +114 | +0 | [-0, +286] | [-0, +172] | 1 / 2 / 15 | 0.082 | no | no |
| 3 | -57 | +0 | [-172, +0] | [-172, -0] | 3 / 0 / 15 | 0.962 | no | yes |
| 4 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| seed-mean (5 seeds) | +183 | +0 | [-0, +503] | [-0, +412] | 1 / 2 / 15 | 0.082 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 1/5 seeds, seed-mean fails.

### wd0.4

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 1 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 2 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 3 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 4 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| seed-mean (5 seeds) | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 1 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 2 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 3 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 4 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| seed-mean (5 seeds) | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

### nomsg

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +114 | +0 | [-114, +343] | [-57, +286] | 1 / 3 / 14 | 0.093 | no | no |
| 1 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 2 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 3 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| 4 | -57 | +0 | [-172, +0] | [-172, +0] | 1 / 0 / 17 | 0.638 | no | no |
| seed-mean (5 seeds) | -23 | +0 | [-160, +69] | [-149, +57] | 1 / 3 / 14 | 0.582 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 1 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 2 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 3 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| 4 | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |
| seed-mean (5 seeds) | +286 | +0 | [-0, +801] | [-0, +686] | 1 / 2 / 15 | 0.082 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

Bootstrap: 20,000 resamples of the 18 windows with replacement, percentile 95% CI of the mean paired difference; the stratified variant resamples within each severity bin (bin sizes preserved). Tied = |diff| ≤ 1e-06 person-h. The same resample indices are used for every comparison.

## 3. Per-severity-bin breakdown (window means within bin)

| policy | low harm | medium harm | high harm | severe harm | low displaced | medium displaced | high displaced | severe displaced | low success | medium success | high success | severe success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_trigger_tuned | 0 | 206 | 586 | 527 | 0 | 0 | 0 | 250,327 | 1.00 | 0.80 | 0.60 | 0.33 |
| all_monitor | 0 | 1,441 | 5,939 | 2,243 | 0 | 0 | 0 | 245,522 | 1.00 | 0.40 | 0.00 | 0.00 |
| evacuate_asap | 0 | 0 | 0 | 0 | 110,374 | 108,933 | 104,435 | 269,152 | 1.00 | 1.00 | 1.00 | 1.00 |
| pce_strict | 0 | 1,441 | 5,939 | 2,243 | 0 | 0 | 0 | 245,522 | 1.00 | 0.40 | 0.00 | 0.00 |
| pce_extended | 0 | 1,441 | 2,598 | 1,900 | 0 | 0 | 22,854 | 245,522 | 1.00 | 0.40 | 0.00 | 0.00 |
| PPO default | 0 | 41 | 586 | 527 | 0 | 0 | 0 | 252,042 | 1.00 | 0.96 | 0.60 | 0.33 |
| PPO wd0.1 | 0 | 412 | 956 | 870 | 0 | 0 | 0 | 251,425 | 1.00 | 0.72 | 0.40 | 0.20 |
| PPO wd0.4 | 0 | 0 | 586 | 527 | 0 | 0 | 0 | 252,042 | 1.00 | 1.00 | 0.60 | 0.33 |
| PPO nomsg | 0 | 41 | 668 | 527 | 0 | 0 | 0 | 252,042 | 1.00 | 0.96 | 0.52 | 0.33 |

Bins (n windows): low=5, medium=5, high=5, severe=3. PPO rows are the seed-mean policy.

## 4. Exposure-vs-displacement Pareto: static-trigger grid vs PPO w_d variants

Static grid: 300 points (trigger=100, sandbag=100, both=100); combined non-dominated front: 24 points (minimising both harm and displaced person-h). trigger-only front: 20; sandbag-only front: 13; both-only front: 21.

| policy | w_d / (τ,q,h[,action]) | harm person-h | displaced person-h | status vs static front (all) | vs trigger-only | vs sandbag-only | vs both-only | dominated by | best static displaced at ≤ this harm | best static harm at ≤ this displaced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO default (seed-mean) | 0.20 | 262 | 42,007 | dominated (outside front) | beyond | dominated | on | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t60_q1_h1, static_sandbag_t60_q1_h12 … | 41,721 | 251 |
|   seed 0 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 1 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 2 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 3 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 4 |  | 308 | 42,007 | dominated (outside front) | beyond | dominated | dominated | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
| PPO wd0.1 (seed-mean) | 0.10 | 525 | 41,904 | dominated (outside front) | beyond | dominated | dominated | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t60_q1_h1, static_sandbag_t60_q1_h12 … | 41,664 | 251 |
|   seed 0 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 1 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 2 |  | 880 | 41,835 | dominated (outside front) | beyond | dominated | on | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 3 |  | 937 | 41,664 | on front (gap) | beyond | on | beyond |  |  |  |
|   seed 4 |  | 308 | 42,007 | dominated (outside front) | beyond | dominated | dominated | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
| PPO wd0.4 (seed-mean) | 0.40 | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t60_q1_h1, static_sandbag_t60_q1_h12 … | 41,721 | 251 |
|   seed 0 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 1 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 2 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 3 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 4 |  | 251 | 42,007 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
| static_trigger_tuned | (120,1,12,deploy_sandbags) | 308 | 41,721 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t60_q1_h1, static_sandbag_t60_q1_h12 … |  |  |
| all_monitor |  | 2,424 | 40,920 | on front (= static_trigger_t150_q1_h1) | on | beyond | beyond |  |  |  |
| evacuate_asap |  | 0 | 134,787 | dominated (outside front) | dominated | on | on | static_trigger_t70_q3_h1, static_trigger_t110_q3_h12, static_trigger_t100_q3_h12, static_trigger_t60_q3_h1 … |  |  |
| pce_strict |  | 2,424 | 40,920 | on front (= static_trigger_t150_q1_h1) | on | beyond | beyond |  |  |  |
| pce_extended |  | 1,439 | 47,269 | dominated (outside front) | dominated | dominated | dominated | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t60_q1_h1, static_sandbag_t60_q1_h12 … |  |  |

Combined static front (all families, sorted by harm):

| grid point | family | τ cm | q | h | harm person-h | displaced person-h | on own-family front |
|---|---:|---:|---:|---:|---:|---:|---:|
| static_trigger_t70_q3_h1 | trigger | 70 | 3 | 1 | 0 | 67,766 | yes |
| static_trigger_t120_q3_h12 | trigger | 120 | 3 | 12 | 57 | 62,401 | yes |
| static_trigger_t80_q2_h1 | trigger | 80 | 2 | 1 | 185 | 55,105 | yes |
| static_both_t80_q2_h1 | both | 80 | 2 | 1 | 198 | 53,749 | yes |
| static_both_t70_q3_h1 | both | 70 | 3 | 1 | 211 | 53,679 | yes |
| static_both_t80_q3_h1 | both | 80 | 3 | 1 | 225 | 52,920 | yes |
| static_trigger_t120_q2_h12 | trigger | 120 | 2 | 12 | 243 | 52,078 | yes |
| static_sandbag_t100_q1_h12 | sandbag | 100 | 1 | 12 | 251 | 41,721 | yes |
| static_sandbag_t110_q1_h12 | sandbag | 110 | 1 | 12 | 251 | 41,721 | yes |
| static_sandbag_t60_q1_h1 | sandbag | 60 | 1 | 1 | 251 | 41,721 | yes |
| static_sandbag_t60_q1_h12 | sandbag | 60 | 1 | 12 | 251 | 41,721 | yes |
| static_sandbag_t70_q1_h1 | sandbag | 70 | 1 | 1 | 251 | 41,721 | yes |
| static_sandbag_t70_q1_h12 | sandbag | 70 | 1 | 12 | 251 | 41,721 | yes |
| static_sandbag_t80_q1_h1 | sandbag | 80 | 1 | 1 | 251 | 41,721 | yes |
| static_sandbag_t80_q1_h12 | sandbag | 80 | 1 | 12 | 251 | 41,721 | yes |
| static_sandbag_t90_q1_h12 | sandbag | 90 | 1 | 12 | 251 | 41,721 | yes |
| static_sandbag_t90_q1_h1 | sandbag | 90 | 1 | 1 | 308 | 41,664 | yes |
| static_sandbag_t130_q1_h1 | sandbag | 130 | 1 | 1 | 1,452 | 41,550 | yes |
| static_sandbag_t140_q1_h1 | sandbag | 140 | 1 | 1 | 2,024 | 41,492 | yes |
| static_trigger_t150_q1_h1 | trigger | 150 | 1 | 1 | 2,424 | 40,920 | yes |
| static_trigger_t150_q2_h1 | trigger | 150 | 2 | 1 | 2,424 | 40,920 | yes |
| static_trigger_t150_q3_h1 | trigger | 150 | 3 | 1 | 2,424 | 40,920 | yes |
| static_trigger_t150_q4_h1 | trigger | 150 | 4 | 1 | 2,424 | 40,920 | yes |
| static_trigger_t150_q5_h1 | trigger | 150 | 5 | 1 | 2,424 | 40,920 | yes |

Per-family fronts: **trigger** = static_trigger_t70_q3_h1, static_trigger_t120_q3_h12, static_trigger_t80_q2_h1, static_trigger_t120_q2_h12, static_trigger_t120_q1_h12, static_trigger_t100_q1_h1, static_trigger_t130_q2_h12, static_trigger_t110_q1_h1, static_trigger_t130_q1_h12, static_trigger_t120_q2_h1, static_trigger_t120_q1_h1, static_trigger_t140_q2_h12, static_trigger_t140_q1_h12, static_trigger_t140_q1_h1, static_trigger_t150_q1_h12, static_trigger_t150_q1_h1, static_trigger_t150_q2_h1, static_trigger_t150_q3_h1, static_trigger_t150_q4_h1, static_trigger_t150_q5_h1; **sandbag** = static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t60_q1_h1, static_sandbag_t60_q1_h12, static_sandbag_t70_q1_h1, static_sandbag_t70_q1_h12, static_sandbag_t80_q1_h1, static_sandbag_t80_q1_h12, static_sandbag_t90_q1_h12, static_sandbag_t90_q1_h1, static_sandbag_t130_q1_h1, static_sandbag_t140_q1_h1, static_sandbag_t150_q1_h1; **both** = static_both_t110_q3_h12, static_both_t80_q2_h1, static_both_t70_q3_h1, static_both_t80_q3_h1, static_both_t100_q5_h12, static_both_t110_q5_h12, static_both_t60_q5_h1, static_both_t60_q5_h12, static_both_t70_q5_h1, static_both_t70_q5_h12, static_both_t80_q5_h1, static_both_t80_q5_h12, static_both_t90_q5_h12, static_both_t90_q5_h1, static_both_t130_q4_h1, static_both_t130_q5_h1, static_both_t140_q2_h1, static_both_t140_q3_h1, static_both_t140_q4_h1, static_both_t140_q5_h1, static_both_t150_q1_h1

`dominated` = some static grid point has ≤ harm and ≤ displaced (strictly better in one) → PPO sits outside (above) the static front; `beyond front` = non-dominated AND strictly dominates at least one FRONT point (pushes the front inward); `on front` = non-dominated but dominates no front point (coincides with a grid point, or fills a gap of the front). The `vs <family>-only` columns apply the same test against that action family's grid alone.
