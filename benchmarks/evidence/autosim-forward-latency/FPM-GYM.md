# Forward latency on FPM Gym

## Online candidate versus Gym regression

| Population | Configurations | Common predictions | Candidate MAPE | Gym regression MAPE |
| --- | ---: | ---: | ---: | ---: |
| All eligible configurations | 16 | 2,763,236 | 5.28% | 20.21% |
| Timestamped traces | 3 | 1,000,474 | 9.05% | 5.82% |
| All except MiniMax M2.7/B200 TEP4 | 15 | 2,565,327 | 5.31% | 2.95% |

The candidate won 6 of 16 configurations. Gym regression won all three timestamped traces. The two predictors overlapped on 99.14% of the 2,787,144 eligible observations. The MiniMax M2.7/B200 TEP4 trace explains the change in the pooled ranking. Its 197,909 paired observations had 4.91% candidate MAPE and 244.00% regression MAPE. Regression exceeded 1,000% absolute error on 14,275 of those observations. Its median absolute error was 1.63%. The headline row includes every one of these errors.

## FPM interpolation and learned FPM

| Native method | Candidate fit | Common predictions | Candidate MAPE | Native MAPE | Configurations won by candidate |
| --- | --- | ---: | ---: | ---: | ---: |
| Warmup FPM interpolation | Online | 1,135,064 | 1.72% | 2.81% | 4 of 10 |
| No-warmup FPM interpolation | Online | 748,358 | 1.53% | 10.50% | 4 of 8 |
| Learned FPM (GBDT) | Alternating training half | 1,381,759 | 3.15% | 1.71% | 1 of 16 |

Each row has its own matched population and training regime. The candidate benefits from measured feedback when compared with static FPM interpolation. With the same offline split, the learned FPM won on 15 of 16 configurations.

## Hybrid with strict online feedback

Only three configurations had the event timestamps required by scenario C. Both predictors started cold and received the same five-second feedback opportunities.

| Configuration | Common predictions | Candidate MAPE | Native Hybrid MAPE |
| --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash, B200 TEP4 | 619,698 | 4.17% | 10.56% |
| Kimi K3, GB300 TEP8 | 272,338 | 3.93% | 3.91% |
| GLM-5.2 NVFP4, GB200 DEP16 | 84,533 | 5.97% | 4.45% |
| **Pooled** | **976,569** | **4.26%** | **8.18%** |

The DeepSeek trace accounts for the pooled advantage. Across 1,007,605 eligible timestamped observations, the candidate returned 994,459 predictions and Hybrid returned 979,459. The online overview's per-observation feedback and scenario C's sparse feedback produce different fitted models.

## Scope and scoring

This is a CPU replay of public measured inference traces. Each eligible target is Gym's maximum positive rank wall time for a forward iteration, in milliseconds. The source is the [pinned FPM catalog](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/f3a67509673fafa379ccbda4192fc6085ea51d15). The native runtime is the same NVIDIA wheel as the [calibration-grid pilot](README.md), version `0.15.0.dev202612010000000115`. Gym source came from [AISim at the pilot branch revision](https://github.com/ai-dynamo/aisim/tree/7e9519f0c19ecb2343afbc8e5335abdcf8656f0a/scripts/fpm_accuracy). The wheel used its [pinned operation tables](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/f8fa028b6baab37fa6e427ab9cf8d9769f4a57e9). The experiment uses the repository's Gym overview evaluator and v14 scenario evaluator.

Of 93 catalog entries, 16 supplied eligible measurements, 46 loaded with no eligible observations and 31 used manifests outside this Gym reader’s schema. Gym records exclusions including unsynchronized attention-DP streams and incomplete synchronized iterations. The stock loader stops before scoring when an envelope omits its required `legacy-configuration-manifest` artifact. The driver checks every catalog ID against its checksum-verified envelope. It runs the stock evaluators one configuration at a time for compatible entries and records the roles of the remaining entries. Gym controls measurement eligibility, iteration grouping, ordering, splits, native predictors and metrics. Configurations without eligible observations remain in the inventory.

The candidate uses the pilot's frozen tiled equation and robust fit. In a pure prefill or decode iteration it takes the scheduled batch, query tokens and past KV tokens from Gym's representative rank. That rank is selected by scheduled load. The equation has no mixed-workload term. The replay fits coefficients independently per configuration, worker and phase.

- **Online overview.** The candidate fits after five eligible observations. It predicts the next block of up to 16, then refits using the latest 64 prior observations. Gym's own online regression predicts each observation before updating. Both consume the order supplied by Gym. Only cases marked chronological support event-time claims.
- **Offline overview.** Gym assigns alternating observations within each workload type to training and testing. The candidate fits on the training half and requires five training observations per worker and phase. Gym's learned FPM uses its own trainer on that same assignment. This split tests interpolation within a trace and can train on observations later than a test observation.
- **Paired scores.** MAPE is the observation-weighted mean of `100 * abs(predicted_ms - actual_ms) / actual_ms`. Each overview comparison intersects valid predictions by observation ID and checks Gym's order hash and published point counts. A missing prediction affects coverage. Per-configuration wins compare mean errors on that configuration's common observations.
- **Scenario matrix.** The native suite evaluates self-benchmark A, distributed holdout B, strict online C, A+C and temporal B+C with its own admission rules. B and B+C use all nine training shares from 10% through 90%. Gym requires event timestamps for its online scenarios. In the separate strict-C comparison, the candidate and native Hybrid start cold. Each may see only the first observation at or after each five-second tick, after scoring. The candidate fits after five admitted labels per worker and phase, then refits every 16 admissions on the latest 64. Native Hybrid uses Gym's own update logic. The recorder verifies the observation order, number of updates and native scores against the scenario matrix.
- **Ops.** The optional native operation-level estimator receives the published worker configuration and its SDK defaults without deployment-specific overrides. All 16 measured configurations specified a backend version outside the wheel’s default queryable versions. Repeating model construction with the documented historical-version option found 15 missing performance-data directories and one missing collective-operation table. No Ops prediction qualified for an error score.

## Evidence files

The [summary](gym-summary.json) records matched scores, prediction coverage, the default split of each native scenario and per-trace strict-C Hybrid results. Compressed JSON files preserve the [overview and matched error sums](gym-overview.json.gz), the [complete scenario matrix](gym-scenarios.json.gz) and the [operator outcomes](gym-ops.json.gz). The full matrix includes all 87 applicable method/scenario/training-share cells for each compatible configuration, including cells marked unavailable.

## Reproduce

Run from this AISim repository with Python 3.12 and the pinned pilot wheel. Install Gym's dependencies in that environment. The first run downloads checksum-verified FPM evaluation artifacts. The wheel can also populate its separate pinned operation-table cache. Use a separate result directory for each suite. Rerun an interrupted suite with the same inputs to resume completed case files.

```bash
bench=benchmarks/evidence/autosim-forward-latency
work=/tmp/aisim-full-gym
rev=f3a67509673fafa379ccbda4192fc6085ea51d15
root="$work/cache/ai-dynamo__aisim-data/$rev"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
python "$bench/gym_run.py" --suite overview --fetch-cache "$work/cache" --output "$work/cases"
python "$bench/gym_run.py" --suite scenarios --root "$root" --output "$work/scenarios"
python "$bench/gym_run.py" --suite ops --root "$root" --output "$work/ops"
python "$bench/gym_hybrid.py" --root "$root" --overview "$work/cases" --output "$work/hybrid.json"
python "$bench/gym_report.py" --root "$root" --overview "$work/cases" --scenarios "$work/scenarios" --ops "$work/ops" --hybrid "$work/hybrid.json" --output "$work/report"
```
