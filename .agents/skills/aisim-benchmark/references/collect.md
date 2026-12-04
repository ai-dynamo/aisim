<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stage 2: collect and record GPU time

Stage 2 of [`aisim-benchmark`](../SKILL.md). Only for cells the plan
marked `collect` or `recollect_or_reevaluate`, or explicitly approved `not_in_catalog`
cells (for example FPM/E2E for `Brand/New-Model`), within the user's GPU authorization
and approved budget. An unknown cell is not authorization to collect it.

## Job contract

Every AISim skill that needs a GPU job uses this contract. Run the job through the
collection skill or instructions the user names; ask if none was named. Do not improvise
cluster access, accounts, partitions, namespaces or storage.

Whatever the launcher (Slurm, Kubernetes or another scheduler), it must:

1. **Submit** a command with explicit resources: image, GPU type and count, nodes, CPU,
   memory and wall time.
2. **Return** the job ID, the logs, the terminal exit status, and the GPU-hours from the
   scheduler's own record of the job (not a wall clock around the submit command, and never
   a typed number).

A launcher that cannot return the scheduler's record leaves `gpu_time` `declared` (values the
user stated) or unknown; say so in the plan.

Slurm, for example:

```bash
JOB=$(sbatch --parsable --job-name=<run> --nodes=1 --gpus-per-node=<N> --time=<hh:mm:ss> run.sh)
sacct -j "$JOB" --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES   # after the job ends
sacct -D -j "$JOB" --parsable2 \
  -o JobID,JobName,State,Submit,Start,End,ElapsedRaw,Elapsed,NNodes,AllocTRES > sacct.txt
```

Kubernetes, for example (a `batch/v1` Job whose container sets `resources.limits["nvidia.com/gpu"]`):

```bash
kubectl apply -f job.yaml
kubectl get job <name> -o jsonpath='{.status.conditions[*].type}'   # wait for Complete or Failed
kubectl logs job/<name> > job.log
kubectl get job <name> -o json > job.json
kubectl get pods -l job-name=<name> -o json > pods.json
```

## Collect

| Layer | How |
| --- | --- |
| op | The `aisim-op-collect` skill and the collector under `python/aisim/collector/`; read its README and the collector rules in `AGENTS.md` first |
| FPM | `aisim onboard` flow and [FPM self-service](../../../../docs/perf-model/fpm-self-service/README.md) |
| E2E | [Public measurement lookup](scoring.md#reuse-existing-end-to-end-measurements), then its recipe; `aisim-agentx-collect` for AgentX bundles |
| Host CPU overhead | The `aisim-cpu-overhead-collect` skill |

Smoke first (small shape and one client request; check that rank, step, token-count and timing
fields exist and that exported client metrics are complete), then the sweep. Save the job ID
immediately; every job feeds GPU time. Do not invent instrumentation flags, and do not reuse one
framework's log parser for another without checking its schema.

Before the sweep, answer each [guidelines](../../../../docs/perf-model/collector/README.md#benchmark-guidelines)
row in the run's manifest: observed (not requested) settings, workload, warmup count and cache state,
timed region, timed ranks. Keep raw tool output unmodified with its hash, command and image digest.
Pin the image by digest for each platform; check CPU-architecture support (for example aarch64
hosts) separately from x86 hosts instead of assuming one tag runs on both.

Plan enough independent runs or seeds per cell to show run-to-run noise, and report the spread
beside each value: one run cannot separate a model error from measurement variation.

Prefer one instrumented serving campaign that yields both step observations and client TTFT/TPOT
when its overhead and trace contract are understood; otherwise run matched separate campaigns.
FPM-table collection is calibration data unless a declared independent split makes it validation
evidence.

## Monitor to completion

- Track every job to a terminal state. A finished batch script can still hold failed benchmark
  cells: reconcile scheduled, completed and failed cells against the frozen matrix.
- An unreachable scheduler or a monitoring timeout is unknown, not failed. Recheck the same job
  before any retry, and never queue a duplicate.
- When a pipeline dispatches child pipelines or scheduler jobs, track each level to its own
  terminal state. A green parent means dispatch only, and a pending manual publish step does not
  mean collection is still running.
- Launch long collections from an immutable tag or full commit SHA, not a moving branch: CI that
  cancels on new pushes can cancel queued collection jobs.
- On a repeated identical failure, keep the evidence and fix the cause before retrying. Routine
  in-scope retries stay within the existing authorization; more GPU time does not.
- If compute is unavailable, finish the resolved configs and commands and report which cells
  remain pending, with their resume locations. Never claim GPU validation from CPU fixture tests.
- Collection and local scoring do not authorize uploads, data PRs or dashboards. Check reused
  pipelines for automatic publication switches before launching them.

## Record GPU time (automatic, from the job record)

After the job reaches a terminal state, save the scheduler output and run the helper; it calls
`gpu_time_from_sacct` or `gpu_time_from_kubernetes` and prints the `GpuTime` plus findings at
archival and qualification level:

```bash
S=.agents/skills/aisim-benchmark/scripts/record_gpu_time.py
python/aisim/.venv/bin/python $S slurm --sacct sacct.txt --gpu-type <observed type>
python/aisim/.venv/bin/python $S k8s --job job.json --pods pods.json --gpu-type <observed type>
```

- Include every job of the campaign (failed and requeued ones become `failed` / `retried`
  attempts, not part of the result). Queue wait is excluded by construction.
- A parser error (unfinished job, unknown state, GPU-count mismatch) means the time is not final;
  fix the cause or leave `gpu_time` unknown. Never type seconds by hand to fill a gap.
- `--gpu-type` comes from node inventory or `nvidia-smi` in the job log. Without it the type stays null.
- If no job record exists (laptop, a scheduler without such a record), `GpuTime(authority="declared", ...)`
  is allowed only with values the user stated, and it warns at qualification. Otherwise `GpuTime.unknown()`.
- Phase split (setup, warmup, measure, teardown) is optional; record it only from timestamps in the logs.

Store the output beside the run's manifest. Handoff: run directory, job IDs, `gpu_time`, findings,
failed cells against the frozen matrix. Collection success does not mean coverage or accuracy.
