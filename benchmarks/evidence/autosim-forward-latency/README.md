# Predicting DeepSeek-V4.1-Flash forward latency with AutoSim

The candidate had lower mean absolute percentage error than FPM and both operator modes on two B300 holdouts. On independent TP4 runs, it beat FPM on GB200 and B200. FPM had slightly lower error on H200.

The candidate predicted the time for a full SGLang forward pass using batch size, total new prefill tokens, and total past KV tokens, all available before dispatch. It received no AISim predictions, request IDs, measured latency, or previous frame at inference. It runs as a one-step AutoSim program with a zero input frame and the three workload coordinates as scalars.

## Results

Mean absolute percentage error (MAPE) gives every test geometry equal weight. Lower is better. Every listed predictor returned a prediction for every test geometry.

| Hardware and split | Test geometries | AutoSim | AISim FPM | AISim Ops | AISim Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| B300 TP2, calibration-grid holdout | 26 | 0.78% | 8.09% | 6.48% | 6.48% |
| B300 TP4, calibration-grid holdout | 26 | 5.48% | 6.21% | 16.68% | 16.68% |
| GB200 TP4, independent run | 38 | 0.67% | 1.18% | — | — |
| H200 TP4, independent run | 38 | 1.57% | 1.51% | — | — |
| B200 TP4, independent run | 38 | 0.75% | 8.49% | — | — |

B300 used native whole-forward interpolation and the two op-level database modes SILICON and HYBRID. Online correction was disabled for all three. The two operator modes returned identical predictions on this grid and used the packaged operator measurements for each system and TP width. The additional three profiles have published FPM validation and were scored against FPM only.

On B300 TP4 the candidate had smaller absolute error than FPM on 11 of 26 shapes. Its largest error was 69.1% on a single-request prefill with 127 new tokens and 256 past KV tokens, measuring 427.70 ms versus 132.13 ms predicted. The B300 results measure interpolation within a recorded grid. The independent experiments use observations from separate archived runs at prospectively reserved geometries. All five profiles use the same model and full-forward execution scope. The results concern GPU forward timing. Serving includes additional scheduling and queueing costs.

## Experiment

For each B300 profile the 145 calibration shapes were split by a deterministic hash within each batch size and phase into 93 training, 26 validation, and 26 test shapes. Each source label is the first geometry-qualified fixed attempt by index after a separate grid warmup. Two rows used for SDK smoke checks were reserved for training. FPM received a private copy of the calibration table containing only the 93 training rows. The operator models retained their complete separately collected operation tables. The source Parquet and metadata are downloaded with SHA-256 verification.

The benchmark evaluates three hand-written candidate formulas with Sakana AutoSim’s Python evaluator. AISim’s native SDK supplies the baselines. The subsequent FPM Gym replay and its measurement coverage are documented in [FPM-GYM.md](FPM-GYM.md). The trusted parent saves its per-shape predictions for MAPE. The evaluator passes labeled training samples to the program's fit function and workload coordinates to its rollout function. The search in this pilot is a three-program validation sweep driven by the benchmark script. Both profiles selected the same formula. Separate robust fits for decode and prefill include a 128-token block count, piecewise token costs, and a query-by-context term. The fits downweight large training residuals. Scoring retains every test observation.

For GB200, H200, and B200 the formula was frozen before replaying the independent test data. Its coefficients were refit separately on each profile's full set of 145 calibration shapes. AISim's published CPU reducers regenerated each calibration Parquet byte for byte and verified disjoint calibration and test requests and geometries. Each of the 38 held-out targets is the median of ten qualified fixed attempts measured at TP0/DP0. Recomputed native FPM scores matched the AISim publication. These runs reuse archived measurements and consumed no GPU allocation.

The per-shape timings, validation results, coverage and 90th-percentile absolute percentage errors are in [results.json](results.json) and [independent-results.json](independent-results.json). The immutable dataset is [ai-dynamo/aisim-data](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/d52be03b2c3b986921674122d5402eed6a2b8af2). Original effective settings, rank timing, warmup/selection policy and provenance are in each profile sidecar and [AISim's profile documentation](../../../python/aisim/src/aisim_core/systems/profiles/dsv41_fpm/README.md).

## Reproduce

Run the commands below from the AISim repository root. The AISim checkout supplying manifests and op tables was `331322f99f4b670dd73952dbe142b4b3e98a6271`. The actual native runtime was NVIDIA's published `0.15.0.dev202612010000000115` Linux x86-64 wheel. The AutoSim evaluator was `9a42de1e4b2bc01355af549d571223bf89abae02`. The CPU runs used Python 3.12.3 and NumPy 2.5.5. The raw-evidence reductions require PyArrow 24.0.0 to reproduce the original Parquet writer bytes.

```bash
git clone https://github.com/SakanaAI/AutoSim.git /tmp/autosim-pilot
git -C /tmp/autosim-pilot checkout 9a42de1e4b2bc01355af549d571223bf89abae02
python3.12 -m venv /tmp/aisim-pilot-venv
source /tmp/aisim-pilot-venv/bin/activate
pip install -r /tmp/autosim-pilot/py/requirements.txt numpy==2.5.5 pyarrow==24.0.0 pandas pydantic 'pyyaml<6.0.4' munch prettytable tqdm huggingface_hub jinja2 psutil scikit-learn
pip install --no-deps 'https://pypi.nvidia.com/aisim/aisim-0.15.0.dev202612010000000115-cp311-abi3-manylinux_2_28_x86_64.whl#sha256=84a5d8de8797f91b48a403e6b9eebfe345bb25f81fc5a0e364a036656218edd3'
export OPENBLAS_NUM_THREADS=1
python benchmarks/evidence/autosim-forward-latency/benchmark.py --autosim /tmp/autosim-pilot --cache /tmp/aisim-pilot-data --test --output /tmp/b300-results.json
```

The independent check uses a fresh reduction directory. The pinned archived reducers refuse an existing per-profile work directory. Their outputs can be reused for repeated scoring.

```bash
for gpu in gb200 h200 b200; do
  python benchmarks/evidence/autosim-forward-latency/reduce.py "$gpu" --output /tmp/aisim-pilot-reductions || exit 1
done
python benchmarks/evidence/autosim-forward-latency/independent.py --autosim /tmp/autosim-pilot --cache /tmp/aisim-pilot-data --reductions /tmp/aisim-pilot-reductions --output /tmp/independent-results.json
```
