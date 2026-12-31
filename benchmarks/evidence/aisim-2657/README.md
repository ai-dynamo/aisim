# H200 cap qualification reproduction

The [aggregate results](h200-cap-qualification-summary.json) and
[provenance manifest](qualification-provenance.json) identify the staged
profiles, original GPU runs, and CPU evaluators. The measured profile,
per-query traces and scripts that require the held data are in the private
qualification bundle. Publication still requires Kai’s approval and merge
of PRs [#1409](https://github.com/ai-dynamo/aisim/pull/1409) and
[#1414](https://github.com/ai-dynamo/aisim/pull/1414).

## Rerun after merging main

The recorded results were measured at `8bdf54d27da933eb555d527860d3bb1e2c8f8c28`.
The CPU evaluators were rerun at `6c79f112f3518091920bc52556e929644f161060`,
which includes [#1427](https://github.com/ai-dynamo/aisim/pull/1427):

- The 85 uncapped lookups, the 512 W holdouts, the 551 to 699 W windows and
  the frozen queries are identical to the recorded results.
- Direct Replay passes 5 of the 15 cases, all at concurrency 1. The ten cases
  at concurrency 4 and 8 stop on an unsupported prefill lookup. #1427 looks a
  mixed step up at its prefill tokens plus one per decode request, for example
  4,104 tokens at batch 2 with no cached tokens, where this profile measures
  only 4,096. Uncapped direct Replay stops in the same way.
- With only the source changes of #1427 undone, all 15 cases pass and their
  predictions match the recorded run.

`replay_coverage` in the aggregate results therefore describes the recorded
revision only. This profile needs prefill measurements around these totals
before direct Replay supports concurrency 4 and 8 again.

## Verify the inputs

Use the authorized validation workspace as `EVIDENCE_ROOT` and its sibling
#1409 checkout as `LOADER_ROOT`. The bundle retains the paths listed in the
manifest. Its working manifests refer to profile pairs and folds in that
workspace. When relocating the bundle, preserve the original directory
layout or rebase a local copy of those path references after verifying hashes.

From this PR's checkout, verify the held files before running the evaluators.

```bash
export EVIDENCE_ROOT=/mnt/c/Dev/aisim-2658
export LOADER_ROOT=/mnt/c/Dev/aisim-2656
python3 - <<'PY'
import hashlib, json, os
from pathlib import Path

folder = Path("benchmarks/evidence/aisim-2657")
manifest = json.loads((folder / "qualification-provenance.json").read_text())
roots = {"evaluation": Path(os.environ["EVIDENCE_ROOT"]),
         "loader_checkout": Path(os.environ["LOADER_ROOT"])}
def check(root, record):
    path = root / record["path"]
    assert path.stat().st_size == record["bytes"], path
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], path

check(folder, manifest["summary"])
for group in manifest["held_inputs"]:
    for record in group["files"]:
        check(roots[group["root"]], record)
print("Qualification evidence hashes match.")
PY
```

## Run the CPU evaluators

Use the schema-34 Python environment from the validation bundle and native
builds of the exact revisions below. No collection or GPU run is needed.
The Rust invocations used temporary test-only includes inside the
`tests` module of `crates/core/src/perfmodel/operators/fpm_forward.rs`.
Use disposable worktrees for those includes. The test sources are named
and hashed in the provenance manifest.

On each worktree at `6dfbb649d381d1f6f7083174f336a61587573b37` and
`8bdf54d27da933eb555d527860d3bb1e2c8f8c28`, include
`benchmarks/evidence/aisim-2658-uncapped-parity/compare-uncapped.rs` from
`EVIDENCE_ROOT`. Then run this command in each worktree.

```bash
export AISIM_UNCAPPED_EVIDENCE="$EVIDENCE_ROOT/benchmarks/evidence/aisim-2658-uncapped-parity"
export AISIM_UNCAPPED_REVISION="$(git rev-parse HEAD)"
cargo test --offline -p aisim-core --lib aisim_2658_uncapped_h200_comparison -- --nocapture
```

From the validation workspace, check latency and support parity and independently
check each energy value against the measured endpoint draw.

```bash
cd "$EVIDENCE_ROOT"
python mean-prefill/summarize_uncapped_parity.py \
  6dfbb649d381d1f6f7083174f336a61587573b37 \
  8bdf54d27da933eb555d527860d3bb1e2c8f8c28
```

For the measured qualification on the lookup worktree, include
`mean-prefill/score-512.rs`, `mean-prefill/enforced-default-tests.rs`, and
`mean-prefill/default-continuous-test.rs` from `EVIDENCE_ROOT`. The first
selects the held 512 W profile before promoting those observations. The
other two select the 442-row profile, its frozen and archived validation
windows, and the whole-watt support sweep.

```bash
export AISIM_2658_ROOT="$EVIDENCE_ROOT"
export EVIDENCE_512="$EVIDENCE_ROOT/benchmarks/evidence/aisim-2658-mean-prefill"
export EVIDENCE_FINAL="$EVIDENCE_ROOT/benchmarks/evidence/aisim-2658-enforced-default"
export AICONFIGURATOR_SYSTEMS_PATH="$EVIDENCE_512/systems"
cargo test --offline -p aisim-core --lib aisim_2658_mean_512_holdouts -- --nocapture
export AICONFIGURATOR_SYSTEMS_PATH="$EVIDENCE_FINAL/systems"
cargo test --offline -p aisim-core --lib aisim_2658_enforced_default -- --nocapture
cd "$EVIDENCE_ROOT"
python mean-prefill/summarize-512.py
python mean-prefill/summarize-enforced-default.py
AISIM_2658_REPLAY_PROFILE_DIR="$EVIDENCE_FINAL" python mean-prefill/replay-enforced-default.py
```

Replay uses the pinned traces and direct mode with fallback denied. The
held Replay summary records the trace and generated configuration hashes
for each of the fifteen cases. The raw CPU results stay with the bundle.
