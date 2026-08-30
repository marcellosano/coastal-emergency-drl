# Sweep v2-main — variant × set, mean ± std across seeds

total_timesteps per seed = 500,000

| variant | set | seeds | return | success | harm_person_h | displaced_person_h | peak_unsafe_pop | evac_lead_h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| default | tune | 5 | -0.271 ± 0.011 | 0.800 ± 0.025 | 461 ± 51 | 15,640 ± 51 | 265 ± 26 | — |
| default | test | 5 | -0.593 ± 0.011 | 0.767 ± 0.022 | 262 ± 23 | 42,007 ± 0 | 187 ± 23 | -1.00 ± 0.00 |
| wd0.1 | tune | 5 | -0.184 ± 0.015 | 0.700 ± 0.150 | 693 ± 270 | 15,653 ± 26 | 368 ± 154 | — |
| wd0.1 | test | 5 | -0.340 ± 0.018 | 0.622 ± 0.170 | 525 ± 314 | 41,904 ± 137 | 362 ± 209 | — |
| wd0.4 | tune | 5 | -0.474 ± 0.002 | 0.812 ± 0.000 | 436 ± 0 | 15,666 ± 0 | 253 ± 0 | — |
| wd0.4 | test | 5 | -1.131 ± 0.002 | 0.778 ± 0.000 | 251 ± 0 | 42,007 ± 0 | 176 ± 0 | — |
| nomsg | tune | 5 | -0.277 ± 0.001 | 0.800 ± 0.025 | 461 ± 51 | 15,666 ± 0 | 265 ± 26 | — |
| nomsg | test | 5 | -0.600 ± 0.003 | 0.744 ± 0.067 | 285 ± 69 | 42,007 ± 0 | 210 ± 69 | — |

Each cell: mean ± std (population std, ddof=0) of the per-seed window-mean across the seeds that produced a checkpoint. harm_person_h / displaced_person_h = person-hours (normalised × P); peak_unsafe_pop = persons exposed at the worst hour; evac_lead_h averaged over episodes where both a flood and an evacuation occurred. Eval is deterministic (named_event, k_seeds=1).
