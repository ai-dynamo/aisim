# Destination KV pool size and BF16 cache writes on Ascend 910C

An AISim timing model for a KV write can use both the destination tensor shape
and the update shape as lookup coordinates. In this trace, the update shape,
index dtype, KV dtype, and call count stay constant while the larger destination
pool takes about 3.8 times as long.

| Case | Destination shape | Update shape | Observed dies | Calls per die | Median of die totals |
| --- | --- | --- | ---: | ---: | ---: |
| Calibration, small pool | `[131712, 1, 128]` | `[49152, 1, 128]` | 32 | 188 | 107.142 ms |
| Calibration, large pool | `[526464, 1, 128]` | `[49152, 1, 128]` | 64 | 188 | 405.261 ms |
| Verification, large pool | `[526464, 1, 128]` | `[49152, 1, 128]` | 64 | 188 | 404.676 ms |

The index tensor is `[49152, 1]` with INT64 indices. Both the destination and
updates use BF16. Each sum contains 94 K and 94 V kernel calls on one die in
one Prefill step. Rank totals are reduced by the median.

## Modeling proposal

Use backend/kernel, dtype, layout, destination shape and update shape to
identify a KV-write timing sample. Sum the writes performed by the current
forward step. For the fixed shape and call count above, the reference
calculation interpolates linearly between the two observed destination sizes.
It rejects sizes outside that interval. The second large-pool trace checks
the 526,464-row workpoint on a different run. It gives a prediction of
405.261 ms and a measured result of 404.676 ms, a difference of 0.585 ms.
The original token-count-only estimate for that trace was 106.901 ms.

The evidence covers a single Ascend kernel and a single 48K update shape.
Other kernels, intermediate pool sizes, and different update shapes need
their own evidence. This draft proposes the timing key and demonstrates the
reference calculation. Its integration point is the future Ascend
per-operator timing path.

## Measurement provenance

- Hardware is Ascend 910C 9362. The small-pool capture allocated two nodes
  with eight boards each, and the large-pool captures each allocated four.
  This environment exposes two dies per board.
- The workload is one cold 49,152-token Prefill in Intern-S1, with a full
  49,152-token chunk. SGLang 0.5.23, BF16 model, attention TP4/PCP8/attention
  DP1/EP1 were observed in the small-pool capture. The BF16 verification
  capture used SGLang 0.5.23, attention TP4/PCP16/attention DP1/EP1 and
  MoE DP4. The larger calibration point supplies matching BF16 operator
  inputs. Its complete framework, model-quantization and serving
  configuration is unavailable in this evidence.
- Start/end are each selected device kernel event in Ascend Profiler
  `kernel_details.csv`. Select `Type=ScatterNdUpdate` and the exact input
  shapes shown above. Graph-window rows with a different update shape are
  excluded. Setup, host scheduling, and unrelated kernels are outside
  this measured interval. Warmup count and dataset seed are unavailable.
- Allocated wall times from Slurm were 368, 1,030 and 887 seconds in table
  order. Board-seconds were 5,888, 32,960 and 28,384. Phase-level accounting
  is unavailable. Request metrics such as TTFT and TPOT were outside this
  operator measurement.
- `measurements.json` contains the measured totals and call counts with
  SHA-256 fingerprints of the original profiler CSVs for each observed
  die. The published extraction omits host identifiers and timestamps.
  The raw profiler files remain with the experiment artifacts.

Run the evidence validation from the repository root.

```bash
python3 benchmarks/evidence/ascend910c-kv-cache-write/validate.py
```
