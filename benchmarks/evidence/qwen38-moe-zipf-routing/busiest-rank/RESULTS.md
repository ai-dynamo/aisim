# Busiest-rank routing of the served H200 TP2/EP2 window

Source: the expert-distribution recorder (`per_pass`, `global_physical_count` [48 layers, 512 experts]) of the serving window of
job 6710387 (AgentX c12, seed 42, 300 s recorded from 60 s into the profiling phase, SGLang v0.5.23, MTP NEXTN 3 steps / 4 draft
tokens): 13 830 records, of which the target forwards (at least 40 active layers) are used. A forward's token count is a layer's
pair total / 10 (padded rows are not recorded). Unit: one (forward, layer) sample, 48 per forward. All figures are "mean" or
"median" over those samples. The window is the calibration seed, not the held-out one.

Per sample and per partition: *distinct* = experts with at least one pair on a rank; *max over ranks* = the distinct count of the
rank with the most distinct experts (ties: more pairs); *max per expert* = the largest pair count of one expert on that rank
(= tokens routed to it). The last two columns repeat it for the rank with the most pairs. Rank 0 and the mean over ranks are
there to compare with the earlier rank-0 fit. EP4 is the served routing re-partitioned into contiguous quarters (the collector's
expert-to-rank map); the served run was EP2.

Script: `busiest_rank_stats.py` (reads `counts.npy` built by `../fit/load_dump.py`; `python busiest_rank_stats.py counts.npy busiest_rank`).
Numbers: `busiest_rank.json` (all statistics, mean and median), `busiest_rank.md` (the table below). Checked against `serving_stats.json`:
rank-0 distinct 65.9 / 71.8 / 75.9 / 80.1 at 28 / 32 / 36 / 40 tokens and the any-rank per-expert peak 10.49 / 12.06 / 13.70 /
15.22 are the same numbers as before.

Reading: at 32 tokens the busiest EP2 rank holds 75.0 distinct experts (median 75), 3.2 more than rank 0 (71.8); the largest
per-expert load on it is 10.7 tokens (mean; median 10), and the largest on any rank is 12.06. Rows at 28 and 32 tokens rest on
91 and 113 forwards (4 368 and 5 424 samples), the rows at 4, 8, 16 on 1 000 to 4 300.

| tokens | forwards | samples | partition | distinct rank 0 | distinct mean over ranks | distinct max over ranks (mean / median) | max per expert on that rank (mean / median) | busiest by pairs: distinct (mean) | busiest by pairs: max per expert (mean / median) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 3780 | 181440 | EP2 | 14.5 | 14.3 | 16.4 / 16.0 | 2.97 / 3.0 | 16.3 | 3.02 / 3.0 |
| 4 | 3780 | 181440 | EP4 | 7.3 | 7.2 | 9.9 / 10.0 | 2.74 / 3.0 | 9.7 | 2.88 / 3.0 |
| 8 | 4346 | 208608 | EP2 | 27.0 | 26.7 | 29.5 / 30.0 | 3.95 / 4.0 | 29.2 | 4.05 / 4.0 |
| 8 | 4346 | 208608 | EP4 | 13.6 | 13.4 | 16.9 / 17.0 | 3.58 / 3.0 | 16.5 | 3.82 / 4.0 |
| 16 | 1077 | 51696 | EP2 | 45.2 | 44.7 | 48.0 / 48.0 | 6.35 / 6.0 | 47.4 | 6.61 / 6.0 |
| 16 | 1077 | 51696 | EP4 | 22.9 | 22.3 | 26.7 / 27.0 | 5.55 / 5.0 | 25.8 | 6.07 / 6.0 |
| 28 | 91 | 4368 | EP2 | 65.9 | 64.9 | 68.7 / 68.0 | 9.33 / 9.0 | 67.7 | 9.86 / 9.0 |
| 28 | 91 | 4368 | EP4 | 33.4 | 32.4 | 37.5 / 37.0 | 8.13 / 7.0 | 36.2 | 9.02 / 8.0 |
| 32 | 113 | 5424 | EP2 | 71.8 | 70.9 | 75.0 / 75.0 | 10.69 / 10.0 | 73.8 | 11.32 / 10.5 |
| 32 | 113 | 5424 | EP4 | 36.4 | 35.5 | 40.6 / 40.0 | 9.32 / 8.0 | 39.1 | 10.24 / 9.0 |
| 36 | 316 | 15168 | EP2 | 75.9 | 75.0 | 79.0 / 78.0 | 12.05 / 11.0 | 77.6 | 12.85 / 12.0 |
| 36 | 316 | 15168 | EP4 | 38.5 | 37.5 | 42.8 / 42.0 | 10.46 / 9.0 | 41.1 | 11.59 / 11.0 |
| 40 | 331 | 15888 | EP2 | 80.1 | 79.0 | 83.2 / 83.0 | 13.34 / 12.0 | 81.8 | 14.23 / 13.0 |
| 40 | 331 | 15888 | EP4 | 40.6 | 39.5 | 44.9 / 45.0 | 11.53 / 10.0 | 43.2 | 12.84 / 12.0 |
| 48 | 281 | 13488 | EP2 | 86.2 | 85.2 | 89.4 / 90.0 | 15.93 / 15.0 | 87.8 | 17.07 / 16.0 |
| 48 | 281 | 13488 | EP4 | 43.8 | 42.6 | 48.1 / 48.0 | 13.64 / 12.0 | 46.2 | 15.30 / 14.0 |
| 56 | 120 | 5760 | EP2 | 98.3 | 97.1 | 101.5 / 101.0 | 16.65 / 16.0 | 99.7 | 17.89 / 17.0 |
| 56 | 120 | 5760 | EP4 | 49.7 | 48.5 | 54.2 / 54.0 | 14.30 / 13.0 | 52.1 | 16.06 / 15.0 |
