# Sweep v2-B — variant × set, mean ± std across seeds

total_timesteps per seed = 500,000

| variant | set | seeds | return | success | harm_person_h | displaced_person_h | peak_unsafe_pop | evac_lead_h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| default | tune | 5 | -0.243 ± 0.012 | 0.750 ± 0.000 | 569 ± 27 | 14,493 ± 6 | 417 ± 18 | — |
| default | test | 5 | -0.378 ± 0.012 | 0.789 ± 0.042 | 673 ± 34 | 24,513 ± 9 | 511 ± 31 | — |

Each cell: mean ± std (population std, ddof=0) of the per-seed window-mean across the seeds that produced a checkpoint. harm_person_h / displaced_person_h = person-hours (normalised × P); peak_unsafe_pop = persons exposed at the worst hour; evac_lead_h averaged over episodes where both a flood and an evacuation occurred. Eval is deterministic (named_event, k_seeds=1).
