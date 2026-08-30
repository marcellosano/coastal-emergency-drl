# Reward-v2 results — set `tune` (16 windows)

baselines: `runs/baselines_v2_final`; sweep: `runs/v2-main`; reference = `static_trigger_tuned`; PPO variants analysed: default, wd0.1, wd0.4, nomsg; bootstrap n_boot=20,000, seed=0; seed std ddof=1; P = 15,763; generated 2026-08-29T00:24:34.

Severity bins (windows): low=5, medium=5, high=5, severe=1.

## Results block (paste-ready)

| policy | exposure person-h | needless displacement person-h | peak exposed | zero-exposure success | evac lead h |
|---|---:|---:|---:|---:|---:|
| all_monitor | 3,267 | 15,215 | 832 | 0.438 | — [0] |
| evacuate_asap | 0 | 116,692 | 0 | 1.000 | — [0] |
| pce_strict | 3,267 | 15,215 | 832 | 0.438 | -1.00 [1] |
| pce_extended | 1,535 | 24,041 | 624 | 0.438 | -1.00 [6] |
| static_trigger_tuned (τ=120, q=1, h=12, action=deploy_sandbags) | 436 | 15,408 | 253 | 0.812 | — [0] |
| PPO default (w_d=0.2, 5 seeds) | 461 ± 58 | 15,640 ± 58 | 265 ± 29 | 0.800 ± 0.028 | — [0–0] |
| PPO wd0.1 (w_d=0.1, 5 seeds) | 693 ± 302 | 15,653 ± 29 | 368 ± 173 | 0.700 ± 0.168 | — [0–0] |
| PPO wd0.4 (w_d=0.4, 5 seeds) | 436 ± 0 | 15,666 ± 0 | 253 ± 0 | 0.812 ± 0.000 | — [0–0] |
| PPO nomsg (5 seeds) | 461 ± 58 | 15,666 ± 0 | 265 ± 29 | 0.800 ± 0.028 | — [0–0] |

Window means over the 16 tune windows (P = 15,763). PPO rows: mean ± std across seeds (n seeds in parentheses). success = 1 iff zero modelled exposure at every hour; evac lead h = first flood − first evacuation, averaged over the windows where both occurred (n in brackets).

**PPO `default`** (seed-mean over 5 seeds) vs `static_trigger_tuned` on the 16 tune windows: exposure +26 person-h per window (95% window-bootstrap CI [+0, +64]; severity-stratified [+0, +51]; won/lost/tied 0/2/14 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement +232 person-h per window (95% window-bootstrap CI [+0, +695]; severity-stratified [+232, +232]; won/lost/tied 0/1/15 windows; 0/5 seeds meet the pre-registered criterion — no majority).

**PPO `wd0.1`** (seed-mean over 5 seeds) vs `static_trigger_tuned` on the 16 tune windows: exposure +257 person-h per window (95% window-bootstrap CI [+116, +412]; severity-stratified [+154, +373]; won/lost/tied 0/9/7 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement +245 person-h per window (95% window-bootstrap CI [+0, +734]; severity-stratified [+245, +245]; won/lost/tied 0/1/15 windows; 0/5 seeds meet the pre-registered criterion — no majority).

**PPO `wd0.4`** (seed-mean over 5 seeds) vs `static_trigger_tuned` on the 16 tune windows: exposure +0 person-h per window (95% window-bootstrap CI [+0, +0]; severity-stratified [+0, +0]; won/lost/tied 0/0/16 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement +257 person-h per window (95% window-bootstrap CI [+0, +772]; severity-stratified [+257, +257]; won/lost/tied 0/1/15 windows; 0/5 seeds meet the pre-registered criterion — no majority).

**PPO `nomsg`** (seed-mean over 5 seeds) vs `static_trigger_tuned` on the 16 tune windows: exposure +26 person-h per window (95% window-bootstrap CI [+0, +64]; severity-stratified [+0, +51]; won/lost/tied 0/2/14 windows; 0/5 seeds meet the pre-registered criterion — no majority); needless displacement +257 person-h per window (95% window-bootstrap CI [+0, +772]; severity-stratified [+257, +257]; won/lost/tied 0/1/15 windows; 0/5 seeds meet the pre-registered criterion — no majority).

## 1. Per-policy window means

| policy | kind | harm person-h | displaced person-h | peak exposed | success | return | evac lead h (n) | n_act_monitor | n_act_issue_alert | n_act_deploy_sandbags | n_act_close_road | n_act_open_shelter | n_act_assisted_evacuation | n_act_full_evacuation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_trigger_tuned | reference | 436 | 15,408 | 253 | 0.812 | -0.231 | — (0) | 23.38 | 0.00 | 0.56 | 0.00 | 0.00 | 0.00 | 0.06 |
| all_monitor | baseline | 3,267 | 15,215 | 832 | 0.438 | -0.400 | — (0) | 24.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| evacuate_asap | baseline | 0 | 116,692 | 0 | 1.000 | -1.531 | — (0) | 19.00 | 0.00 | 0.00 | 0.00 | 0.00 | 5.00 | 0.00 |
| pce_extended | baseline | 1,535 | 24,041 | 624 | 0.438 | -0.428 | -1.00 (6) | 21.06 | 0.00 | 0.06 | 0.50 | 1.50 | 0.81 | 0.06 |
| pce_strict | baseline | 3,267 | 15,215 | 832 | 0.438 | -0.402 | -1.00 (1) | 23.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 |
| default (seed-mean, 5 seeds) | ppo | 461 | 15,640 | 265 | 0.800 | -0.271 | — (0) | 19.29 | 0.00 | 3.67 | 0.23 | 0.80 | 0.00 | 0.01 |
| wd0.1 (seed-mean, 5 seeds) | ppo | 693 | 15,653 | 368 | 0.700 | -0.184 | — (0) | 19.51 | 0.00 | 2.75 | 0.14 | 1.60 | 0.00 | 0.00 |
| wd0.4 (seed-mean, 5 seeds) | ppo | 436 | 15,666 | 253 | 0.812 | -0.474 | — (0) | 18.20 | 0.00 | 3.15 | 0.38 | 2.27 | 0.00 | 0.00 |
| nomsg (seed-mean, 5 seeds) | ppo | 461 | 15,666 | 265 | 0.800 | -0.277 | — (0) | 18.79 | 0.00 | 4.28 | 0.20 | 0.74 | 0.00 | 0.00 |

PPO rows here are the per-window seed-mean policy (each window's value averaged over seeds first); its evac lead n counts windows with a lead in ≥ 1 seed, so it differs from the across-seed mean of per-seed leads in 1b / the results block.

### 1b. PPO variants — per seed, and mean ± std across seeds

| variant | seed | harm person-h | displaced person-h | peak exposed | success | return | evac lead h (n) | n_act_monitor | n_act_issue_alert | n_act_deploy_sandbags | n_act_close_road | n_act_open_shelter | n_act_assisted_evacuation | n_act_full_evacuation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 0 | 436 | 15,666 | 253 | 0.812 | -0.276 | — (0) | 18.69 | 0.00 | 5.00 | 0.31 | 0.00 | 0.00 | 0.00 |
| default | 1 | 436 | 15,666 | 253 | 0.812 | -0.276 | — (0) | 18.69 | 0.00 | 5.00 | 0.31 | 0.00 | 0.00 | 0.00 |
| default | 2 | 436 | 15,666 | 253 | 0.812 | -0.276 | — (0) | 17.56 | 0.00 | 2.00 | 0.44 | 4.00 | 0.00 | 0.00 |
| default | 3 | 436 | 15,666 | 253 | 0.812 | -0.276 | — (0) | 19.00 | 0.00 | 4.94 | 0.06 | 0.00 | 0.00 | 0.00 |
| default | 4 | 564 | 15,537 | 317 | 0.750 | -0.249 | — (0) | 22.50 | 0.00 | 1.44 | 0.00 | 0.00 | 0.00 | 0.06 |
| **default** | mean ± std (n=5) | 461 ± 58 | 15,640 ± 58 | 265 ± 29 | 0.800 ± 0.028 | -0.271 ± 0.012 | — | 19.29 ± 1.88 | 0.00 ± 0.00 | 3.67 ± 1.80 | 0.23 ± 0.19 | 0.80 ± 1.79 | 0.00 ± 0.00 | 0.01 ± 0.03 |
| wd0.1 | 0 | 436 | 15,666 | 253 | 0.812 | -0.177 | — (0) | 19.00 | 0.00 | 5.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| wd0.1 | 1 | 436 | 15,666 | 253 | 0.812 | -0.177 | — (0) | 19.00 | 0.00 | 4.25 | 0.00 | 0.75 | 0.00 | 0.00 |
| wd0.1 | 2 | 1,079 | 15,601 | 639 | 0.438 | -0.209 | — (0) | 18.38 | 0.00 | 1.12 | 0.50 | 4.00 | 0.00 | 0.00 |
| wd0.1 | 3 | 950 | 15,666 | 446 | 0.625 | -0.192 | — (0) | 20.25 | 0.00 | 0.50 | 0.00 | 3.25 | 0.00 | 0.00 |
| wd0.1 | 4 | 564 | 15,666 | 253 | 0.812 | -0.164 | — (0) | 20.94 | 0.00 | 2.88 | 0.19 | 0.00 | 0.00 | 0.00 |
| **wd0.1** | mean ± std (n=5) | 693 ± 302 | 15,653 ± 29 | 368 ± 173 | 0.700 ± 0.168 | -0.184 ± 0.017 | — | 19.51 ± 1.05 | 0.00 ± 0.00 | 2.75 ± 1.94 | 0.14 ± 0.22 | 1.60 ± 1.89 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| wd0.4 | 0 | 436 | 15,666 | 253 | 0.812 | -0.475 | — (0) | 18.50 | 0.00 | 4.50 | 0.50 | 0.50 | 0.00 | 0.00 |
| wd0.4 | 1 | 436 | 15,666 | 253 | 0.812 | -0.475 | — (0) | 18.50 | 0.00 | 2.62 | 0.00 | 2.88 | 0.00 | 0.00 |
| wd0.4 | 2 | 436 | 15,666 | 253 | 0.812 | -0.475 | — (0) | 17.62 | 0.00 | 2.00 | 0.38 | 4.00 | 0.00 | 0.00 |
| wd0.4 | 3 | 436 | 15,666 | 253 | 0.812 | -0.475 | — (0) | 17.50 | 0.00 | 2.00 | 0.50 | 4.00 | 0.00 | 0.00 |
| wd0.4 | 4 | 436 | 15,666 | 253 | 0.812 | -0.471 | — (0) | 18.88 | 0.00 | 4.62 | 0.50 | 0.00 | 0.00 | 0.00 |
| **wd0.4** | mean ± std (n=5) | 436 ± 0 | 15,666 ± 0 | 253 ± 0 | 0.812 ± 0.000 | -0.474 ± 0.002 | — | 18.20 ± 0.60 | 0.00 ± 0.00 | 3.15 ± 1.32 | 0.38 ± 0.22 | 2.27 ± 1.91 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| nomsg | 0 | 564 | 15,666 | 317 | 0.750 | -0.278 | — (0) | 18.88 | 0.00 | 2.12 | 0.00 | 3.00 | 0.00 | 0.00 |
| nomsg | 1 | 436 | 15,666 | 253 | 0.812 | -0.276 | — (0) | 18.50 | 0.00 | 5.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| nomsg | 2 | 436 | 15,666 | 253 | 0.812 | -0.275 | — (0) | 19.06 | 0.00 | 4.25 | 0.00 | 0.69 | 0.00 | 0.00 |
| nomsg | 3 | 436 | 15,666 | 253 | 0.812 | -0.276 | — (0) | 19.00 | 0.00 | 5.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| nomsg | 4 | 436 | 15,666 | 253 | 0.812 | -0.276 | — (0) | 18.50 | 0.00 | 5.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| **nomsg** | mean ± std (n=5) | 461 ± 58 | 15,666 ± 0 | 265 ± 29 | 0.800 ± 0.028 | -0.277 ± 0.001 | — | 18.79 ± 0.27 | 0.00 ± 0.00 | 4.28 ± 1.24 | 0.20 ± 0.27 | 0.74 ± 1.30 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## 2. Paired comparison vs `static_trigger_tuned` (per-window differences, PPO − reference)

### default

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 1 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 2 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 3 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 4 | +129 | +0 | [+0, +322] | [+0, +257] | 0 / 2 / 14 | 0.000 | no | no |
| seed-mean (5 seeds) | +26 | +0 | [+0, +64] | [+0, +51] | 0 / 2 / 14 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 1 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 2 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 3 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 4 | +129 | +0 | [+0, +386] | [+129, +129] | 0 / 1 / 15 | 0.000 | no | no |
| seed-mean (5 seeds) | +232 | +0 | [+0, +695] | [+232, +232] | 0 / 1 / 15 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

### wd0.1

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 1 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 2 | +643 | +1,029 | [+322, +965] | [+450, +836] | 0 / 9 / 7 | 0.000 | no | no |
| 3 | +515 | +0 | [+129, +1,029] | [+129, +901] | 0 / 5 / 11 | 0.000 | no | no |
| 4 | +129 | +0 | [+0, +322] | [+0, +257] | 0 / 2 / 14 | 0.000 | no | no |
| seed-mean (5 seeds) | +257 | +206 | [+116, +412] | [+154, +373] | 0 / 9 / 7 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 1 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 2 | +193 | +0 | [+0, +579] | [+193, +193] | 0 / 1 / 15 | 0.000 | no | no |
| 3 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 4 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| seed-mean (5 seeds) | +245 | +0 | [+0, +734] | [+245, +245] | 0 / 1 / 15 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

### wd0.4

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 1 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 2 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 3 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 4 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| seed-mean (5 seeds) | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 1 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 2 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 3 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 4 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| seed-mean (5 seeds) | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

### nomsg

**exposure person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +129 | +0 | [+0, +322] | [+0, +257] | 0 / 2 / 14 | 0.000 | no | no |
| 1 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 2 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 3 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| 4 | +0 | +0 | [+0, +0] | [+0, +0] | 0 / 0 / 16 | 0.000 | no | no |
| seed-mean (5 seeds) | +26 | +0 | [+0, +64] | [+0, +51] | 0 / 2 / 14 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

**needless displacement person-h** — negative = PPO better

| seed | mean diff | median diff | 95% CI (iid windows) | 95% CI (stratified by bin) | won / lost / tied | P(boot mean<0) | beats (iid) | beats (strat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 1 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 2 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 3 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| 4 | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |
| seed-mean (5 seeds) | +257 | +0 | [+0, +772] | [+257, +257] | 0 / 1 / 15 | 0.000 | no | no |

Pre-registered criterion (mean diff < 0 and CI upper < 0, iid CI): 0/5 seeds pass → majority FAIL; seed-mean fails. Stratified CI: 0/5 seeds, seed-mean fails.

Bootstrap: 20,000 resamples of the 16 windows with replacement, percentile 95% CI of the mean paired difference; the stratified variant resamples within each severity bin (bin sizes preserved). Tied = |diff| ≤ 1e-06 person-h. The same resample indices are used for every comparison.

## 3. Per-severity-bin breakdown (window means within bin)

| policy | low harm | medium harm | high harm | severe harm | low displaced | medium displaced | high displaced | severe displaced | low success | medium success | high success | severe success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_trigger_tuned | 0 | 0 | 1,394 | 0 | 0 | 0 | 0 | 246,533 | 1.00 | 1.00 | 0.40 | 1.00 |
| all_monitor | 0 | 1,441 | 8,806 | 1,029 | 0 | 0 | 0 | 243,445 | 1.00 | 0.40 | 0.00 | 0.00 |
| evacuate_asap | 0 | 0 | 0 | 0 | 110,374 | 108,933 | 101,568 | 262,699 | 1.00 | 1.00 | 1.00 | 1.00 |
| pce_strict | 0 | 1,441 | 8,806 | 1,029 | 0 | 0 | 0 | 243,445 | 1.00 | 0.40 | 0.00 | 0.00 |
| pce_extended | 0 | 1,441 | 3,265 | 1,029 | 0 | 0 | 28,241 | 243,445 | 1.00 | 0.40 | 0.00 | 0.00 |
| PPO default | 0 | 0 | 1,476 | 0 | 0 | 0 | 0 | 250,239 | 1.00 | 1.00 | 0.36 | 1.00 |
| PPO wd0.1 | 0 | 329 | 1,847 | 206 | 0 | 0 | 0 | 250,445 | 1.00 | 0.80 | 0.28 | 0.80 |
| PPO wd0.4 | 0 | 0 | 1,394 | 0 | 0 | 0 | 0 | 250,651 | 1.00 | 1.00 | 0.40 | 1.00 |
| PPO nomsg | 0 | 0 | 1,476 | 0 | 0 | 0 | 0 | 250,651 | 1.00 | 1.00 | 0.36 | 1.00 |

Bins (n windows): low=5, medium=5, high=5, severe=1. PPO rows are the seed-mean policy.

## 4. Exposure-vs-displacement Pareto: static-trigger grid vs PPO w_d variants

Static grid: 300 points (trigger=100, sandbag=100, both=100); combined non-dominated front: 22 points (minimising both harm and displaced person-h). trigger-only front: 20; sandbag-only front: 13; both-only front: 19.

| policy | w_d / (τ,q,h[,action]) | harm person-h | displaced person-h | status vs static front (all) | vs trigger-only | vs sandbag-only | vs both-only | dominated by | best static displaced at ≤ this harm | best static harm at ≤ this displaced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO default (seed-mean) | 0.20 | 461 | 15,640 | dominated (outside front) | beyond | dominated | on | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t120_q1_h12, static_sandbag_t60_q1_h1 … | 15,408 | 436 |
|   seed 0 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 1 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 2 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 3 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 4 |  | 564 | 15,537 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
| PPO wd0.1 (seed-mean) | 0.10 | 693 | 15,653 | dominated (outside front) | beyond | dominated | on | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t120_q1_h12, static_sandbag_t60_q1_h1 … | 15,408 | 436 |
|   seed 0 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 1 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 2 |  | 1,079 | 15,601 | dominated (outside front) | beyond | dominated | dominated | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 3 |  | 950 | 15,666 | dominated (outside front) | beyond | dominated | dominated | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 4 |  | 564 | 15,666 | dominated (outside front) | beyond | dominated | on | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
| PPO wd0.4 (seed-mean) | 0.40 | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t120_q1_h12, static_sandbag_t60_q1_h1 … | 15,408 | 436 |
|   seed 0 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 1 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 2 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 3 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
|   seed 4 |  | 436 | 15,666 | dominated (outside front) | beyond | dominated | beyond | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12 … |  |  |
| static_trigger_tuned | (120,1,12,deploy_sandbags) | 436 | 15,408 | on front (= static_sandbag_t100_q1_h12) | beyond | on | beyond |  |  |  |
| all_monitor |  | 3,267 | 15,215 | on front (= static_trigger_t150_q1_h1) | on | on | beyond |  |  |  |
| evacuate_asap |  | 0 | 116,692 | dominated (outside front) | dominated | on | on | static_trigger_t90_q3_h1, static_trigger_t80_q3_h1, static_trigger_t120_q3_h12, static_trigger_t70_q3_h1 … |  |  |
| pce_strict |  | 3,267 | 15,215 | on front (= static_trigger_t150_q1_h1) | on | on | beyond |  |  |  |
| pce_extended |  | 1,535 | 24,041 | dominated (outside front) | dominated | dominated | dominated | static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t120_q1_h12, static_sandbag_t60_q1_h1 … |  |  |

Combined static front (all families, sorted by harm):

| grid point | family | τ cm | q | h | harm person-h | displaced person-h | on own-family front |
|---|---:|---:|---:|---:|---:|---:|---:|
| static_trigger_t90_q3_h1 | trigger | 90 | 3 | 1 | 0 | 37,861 | yes |
| static_trigger_t100_q3_h1 | trigger | 100 | 3 | 1 | 134 | 36,381 | yes |
| static_trigger_t90_q2_h1 | trigger | 90 | 2 | 1 | 348 | 26,943 | yes |
| static_trigger_t100_q2_h1 | trigger | 100 | 2 | 1 | 412 | 26,089 | yes |
| static_sandbag_t100_q1_h12 | sandbag | 100 | 1 | 12 | 436 | 15,408 | yes |
| static_sandbag_t110_q1_h12 | sandbag | 110 | 1 | 12 | 436 | 15,408 | yes |
| static_sandbag_t120_q1_h12 | sandbag | 120 | 1 | 12 | 436 | 15,408 | yes |
| static_sandbag_t60_q1_h1 | sandbag | 60 | 1 | 1 | 436 | 15,408 | yes |
| static_sandbag_t60_q1_h12 | sandbag | 60 | 1 | 12 | 436 | 15,408 | yes |
| static_sandbag_t70_q1_h1 | sandbag | 70 | 1 | 1 | 436 | 15,408 | yes |
| static_sandbag_t70_q1_h12 | sandbag | 70 | 1 | 12 | 436 | 15,408 | yes |
| static_sandbag_t80_q1_h1 | sandbag | 80 | 1 | 1 | 436 | 15,408 | yes |
| static_sandbag_t80_q1_h12 | sandbag | 80 | 1 | 12 | 436 | 15,408 | yes |
| static_sandbag_t90_q1_h1 | sandbag | 90 | 1 | 1 | 436 | 15,408 | yes |
| static_sandbag_t90_q1_h12 | sandbag | 90 | 1 | 12 | 436 | 15,408 | yes |
| static_sandbag_t110_q1_h1 | sandbag | 110 | 1 | 1 | 757 | 15,344 | yes |
| static_sandbag_t130_q1_h1 | sandbag | 130 | 1 | 1 | 1,594 | 15,280 | yes |
| static_trigger_t150_q1_h1 | trigger | 150 | 1 | 1 | 3,267 | 15,215 | yes |
| static_trigger_t150_q2_h1 | trigger | 150 | 2 | 1 | 3,267 | 15,215 | yes |
| static_trigger_t150_q3_h1 | trigger | 150 | 3 | 1 | 3,267 | 15,215 | yes |
| static_trigger_t150_q4_h1 | trigger | 150 | 4 | 1 | 3,267 | 15,215 | yes |
| static_trigger_t150_q5_h1 | trigger | 150 | 5 | 1 | 3,267 | 15,215 | yes |

Per-family fronts: **trigger** = static_trigger_t90_q3_h1, static_trigger_t100_q3_h1, static_trigger_t90_q2_h1, static_trigger_t100_q2_h1, static_trigger_t90_q1_h1, static_trigger_t100_q1_h1, static_trigger_t110_q1_h1, static_trigger_t130_q2_h12, static_trigger_t130_q1_h12, static_trigger_t120_q1_h1, static_trigger_t140_q2_h12, static_trigger_t130_q2_h1, static_trigger_t130_q1_h1, static_trigger_t140_q1_h1, static_trigger_t150_q1_h12, static_trigger_t150_q1_h1, static_trigger_t150_q2_h1, static_trigger_t150_q3_h1, static_trigger_t150_q4_h1, static_trigger_t150_q5_h1; **sandbag** = static_sandbag_t100_q1_h12, static_sandbag_t110_q1_h12, static_sandbag_t120_q1_h12, static_sandbag_t60_q1_h1, static_sandbag_t60_q1_h12, static_sandbag_t70_q1_h1, static_sandbag_t70_q1_h12, static_sandbag_t80_q1_h1, static_sandbag_t80_q1_h12, static_sandbag_t90_q1_h1, static_sandbag_t90_q1_h12, static_sandbag_t110_q1_h1, static_sandbag_t130_q1_h1; **both** = static_both_t120_q3_h12, static_both_t80_q2_h1, static_both_t90_q2_h1, static_both_t80_q3_h1, static_both_t90_q3_h1, static_both_t100_q5_h12, static_both_t110_q5_h12, static_both_t120_q5_h12, static_both_t60_q5_h1, static_both_t60_q5_h12, static_both_t70_q5_h1, static_both_t70_q5_h12, static_both_t80_q5_h1, static_both_t80_q5_h12, static_both_t90_q5_h1, static_both_t90_q5_h12, static_both_t110_q5_h1, static_both_t130_q5_h1, static_both_t150_q1_h1

`dominated` = some static grid point has ≤ harm and ≤ displaced (strictly better in one) → PPO sits outside (above) the static front; `beyond front` = non-dominated AND strictly dominates at least one FRONT point (pushes the front inward); `on front` = non-dominated but dominates no front point (coincides with a grid point, or fills a gap of the front). The `vs <family>-only` columns apply the same test against that action family's grid alone.
