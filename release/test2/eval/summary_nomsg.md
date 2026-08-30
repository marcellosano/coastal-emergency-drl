# Sweep v2-B — variant × set, mean ± std across seeds

total_timesteps per seed = 500,000

| variant | set | seeds | return | success | harm_person_h | displaced_person_h | peak_unsafe_pop | evac_lead_h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nomsg | tune | 5 | -0.272 ± 0.067 | 0.688 ± 0.125 | 1,147 ± 1,199 | 14,456 ± 81 | 536 ± 255 | — |
| nomsg | test | 5 | -0.402 ± 0.060 | 0.736 ± 0.173 | 1,198 ± 1,105 | 24,449 ± 139 | 623 ± 273 | — |

Each cell: mean ± std (population std, ddof=0) of the per-seed window-mean across the seeds that produced a checkpoint. harm_person_h / displaced_person_h = person-hours (normalised × P); peak_unsafe_pop = persons exposed at the worst hour; evac_lead_h averaged over episodes where both a flood and an evacuation occurred. Eval is deterministic (named_event, k_seeds=1).
