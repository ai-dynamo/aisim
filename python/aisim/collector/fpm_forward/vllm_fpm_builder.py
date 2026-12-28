# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cell builder of AISim's vLLM self-benchmark: the Dynamo vLLM FPM render of a cell, rewritten for the launcher.

The Generator owns the resource Pod and the hardware facts of a cell, and its FPM target renders the cell of
Dynamo's vLLM worker. A cell of AISim's vLLM producer (plan option ``vllm_producer`` ``aisim``) adapts three files
of that render, as ``sglang_fpm_builder.py`` does for an SGLang cell:

- ``run.sh``: the one ``engine_command=(...)`` line becomes the command of ``runtime/vllmbench_launcher.py``.
  The launcher hands every flag that is not its own to vLLM's engine argument parser, which is the parser the
  Dynamo worker hands them to, so the flags of vLLM and the benchmark flags stay as they are. The one flag that
  only Dynamo's worker has (``--dump-config-to``) is dropped, ``--benchmark-timing-source`` with the clock of the
  plan is added, and an observer of Dynamo's scheduler (``--scheduler-cls``) becomes its counterpart for the
  launcher's scheduler. Every other line stays.
- ``k8s_deploy.yaml``: the container's ``workingDir`` is removed. It names the examples folder of the Dynamo
  vLLM image, which a stock vLLM image does not have. On the Slurm executor the container's ``image`` becomes
  the image of the transport (``--fpm-slurm-container-image``), which is the image the cell runs in: the
  manifest is not applied there, and without a ``K8sConfig.k8s_image`` it would name the Generator's default,
  a Dynamo vLLM image, in the archived launch.
- ``collector-runtime-env.sh``: two more lines switch the gate (``runtime/fpm_exec.sh``) to its mode without
  etcd for this launcher and give it the clock for ``runtime/vllmbench_preflight.py``.

``generator-request.json`` records the request made to the Generator, and ``fpm_env.sh`` stays as rendered.

Why a rewrite and not a second render of the Generator's FPM target
    The Generator's FPM target lowers the worker of its Dynamo deployment (``build_dgd``) and knows nothing of
    the collector's staged files. A launcher render there would need the staged path of a collector runtime
    file, a new deployment input and a second command template, for a command that differs from the Dynamo one
    in its first tokens, one dropped flag, one added flag and the name of an observer class. The SGLang cell is
    already derived from the vLLM render in this way, and it keeps deriving from the Dynamo render, unchanged.

Whatever cannot be rewritten refuses the cell with a ``ValueError`` that names what was found; nothing is passed
on unseen. A cell that is refused after the render keeps the Dynamo files in its directory; the runner fails the
cell before it stages anything.

What the launcher does not run
    One node only: the gate's mode without etcd has no multinode form, and the launcher builds one engine in
    its own process. The planner refuses a plan with a cell of more GPUs than one node of its system holds
    (planner.py ``_require_aisim_vllm_one_node``). The node count itself is a fact of the Generator's render, so
    a cell that the Generator spreads over several nodes is refused here as well, when it is rendered.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shlex
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from aisim.fpm_contract import FPM_ENV_FILENAME, FPM_MANIFEST_FILENAME, FPM_POWER_WINDOW_FLAG, FPM_RUN_SCRIPT_FILENAME

from .config import DYNAMO_PRODUCER_NEEDS, TIMING_SOURCE_OPTION, TIMING_SOURCES, USE_DYNAMO_PRODUCER
from .planner import FPMCell, FPMCollectionPlan

# The same values as runner.py ``RUNTIME_ENV_FILENAME`` and ``REMOTE_WORKDIR``. The runner imports this module,
# so the two are repeated here; a test compares them.
_RUNTIME_ENV_FILENAME = "collector-runtime-env.sh"
_REMOTE_WORKDIR = "/tmp/fpm-bench"

# The gate reads these from collector-runtime-env.sh (runtime/fpm_exec.sh). They are no FPM_* names: fpm_env.sh
# exports exactly the names of aisim.fpm_contract.FPM_ENV_EXPORTED_VARS.
GATE_SWITCH_ENV = "AISIMULATE_VLLMBENCH_GATE"
GATE_TIMING_SOURCE_ENV = "AISIMULATE_VLLMBENCH_TIMING_SOURCE"

_DYNAMO_COMMAND = ("python3", "-m", "dynamo.vllm")
# The launcher is started by path: Python then puts the directory of the staged files on ``sys.path``, where
# the launcher finds its sibling modules (runtime/vllmbench_launcher.py, "Where it runs").
LAUNCHER_COMMAND = ("python3", f"{_REMOTE_WORKDIR}/vllmbench_launcher.py")
# The launcher's flag for the clock of a run (runtime/vllmbench_launcher.py; a test compares the name and the
# values with the launcher's own parser).
TIMING_SOURCE_FLAG = "--benchmark-timing-source"

_COMMAND_LINE_START = "engine_command=("
# The last line of the Generator's run.sh (src/aisim/generator/builders/fpm_builder.py ``_render_run_script``).
# It starts the command in a session of its own, so the gate can signal the launcher's process group, and it
# runs the command's own first token with the rest, so the launcher is started by path.
_EXEC_LINE = (
    "exec python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \"${engine_command[@]}\""
)


def _refused(reason: str) -> ValueError:
    """The refusal of a cell. A reason that sends its reader to the Dynamo producer also says what that needs."""
    if USE_DYNAMO_PRODUCER in reason:
        reason = f"{reason}. {DYNAMO_PRODUCER_NEEDS}"
    return ValueError(f"vLLM self-benchmark cell refused: {reason}")


@dataclasses.dataclass(frozen=True)
class _Flag:
    """What one flag of the Dynamo worker command becomes in the launcher's command."""

    # Whether a value follows the flag.
    takes_value: bool = True
    # False: the flag is left out of the launcher's command.
    keep: bool = True
    # Set: the flag refuses the cell with this reason.
    refusal: str | None = None
    # Set: the only values the flag may have, each with its value in the launcher's command.
    values: Mapping[str, str] | None = None


_VALUE = _Flag()
_SWITCH = _Flag(takes_value=False)

# Every flag the Dynamo worker command of a cell may hold. A flag that is not here refuses the cell, so a new
# flag of the runner or of the Generator never reaches the launcher unseen: the launcher would hand it to vLLM's
# parser, which ends the pod with a usage error when the flag is Dynamo's own.
#
# The first block are flags of vLLM's engine arguments (``vllm.engine.arg_utils.AsyncEngineArgs.add_cli_args``),
# which Dynamo's worker and the launcher both hand to that parser. The second block are the benchmark flags, with
# the same names, defaults and ``DYN_*`` variables in Dynamo's worker and in the launcher
# (runtime/vllmbench_launcher.py ``_build_parser``). A test reads a rendered command with the launcher's own flag
# reader. vLLM 0.35.0 spells two of the switches --disable-log-requests and --disable-prefix-caching and still
# takes the --no-enable-* forms the Generator writes; its parser has no --dump-config-to.
_FLAGS: dict[str, _Flag] = {
    "--model": _VALUE,
    "--served-model-name": _VALUE,
    "--tensor-parallel-size": _VALUE,
    "--pipeline-parallel-size": _VALUE,
    "--data-parallel-size": _VALUE,
    # The Generator adds it with the value mp to every command with more than one data-parallel rank.
    "--data-parallel-backend": _VALUE,
    "--enable-expert-parallel": _SWITCH,
    "--kv-cache-dtype": _VALUE,
    "--gpu-memory-utilization": _VALUE,
    "--distributed-executor-backend": _VALUE,
    "--distributed-timeout-seconds": _VALUE,
    "--no-enable-log-requests": _SWITCH,
    "--no-async-scheduling": _SWITCH,
    "--no-enable-prefix-caching": _SWITCH,
    "--max-model-len": _VALUE,
    "--max-num-batched-tokens": _VALUE,
    "--max-num-seqs": _VALUE,
    "--compilation-config": _VALUE,
    "--enforce-eager": _SWITCH,
    "--trust-remote-code": _SWITCH,
    "--reasoning-parser": _VALUE,
    # Model defaults of the Generator (src/aisim/generator/facts/models.yaml, DeepSeek-V4 and MiniMax-M3).
    "--block-size": _VALUE,
    "--moe-backend": _VALUE,
    "--no-enable-flashinfer-autotune": _SWITCH,
    "--benchmark-mode": _VALUE,
    "--benchmark-warmup-iterations": _VALUE,
    "--benchmark-points-file": _VALUE,
    "--benchmark-output-path": _VALUE,
    "--benchmark-timeout": _VALUE,
    "--prefill-max-new-token-samples": _VALUE,
    "--prefill-max-kv-read-token-samples": _VALUE,
    "--prefix-max-batch-size-samples": _VALUE,
    "--decode-max-kv-read-token-samples": _VALUE,
    "--decode-max-batch-size-samples": _VALUE,
    # Dynamo's worker dumps its resolved configuration there. The launcher has no such flag, and the collector
    # reads the dump only for a pinned backend identity, which planning refuses for this producer (planner.py
    # ``_require_aisim_vllm_policies``).
    "--dump-config-to": _Flag(keep=False),
    # What planning refuses for this producer and a backend policy could still bring.
    FPM_POWER_WINDOW_FLAG: _Flag(
        refusal=f"the launcher has no power window and refuses the flag; collect power with {USE_DYNAMO_PRODUCER}"
    ),
    # The memory and execution observers of the runner (runner.py ``_observe_runtime_memory`` and
    # ``_observe_runtime_execution``). The worker observers subclass vLLM's own worker and serve both producers. Each
    # scheduler observer of Dynamo's scheduler has a counterpart that subclasses the launcher's.
    "--worker-cls": _Flag(
        values={name: name for name in ("fpm_memory_worker.FpmExecutionWorker", "fpm_memory_worker.FpmResourceWorker")}
    ),
    "--scheduler-cls": _Flag(
        values={
            "fpm_memory_scheduler.FpmExecutionInstrumentedScheduler": (
                "fpm_memory_vllmbench_scheduler.FpmExecutionVllmBenchScheduler"
            ),
            "fpm_memory_scheduler.FpmResourceInstrumentedScheduler": (
                "fpm_memory_vllmbench_scheduler.FpmResourceVllmBenchScheduler"
            ),
        }
    ),
    # The clock of a cell is the plan's, and the launcher decides what it asks vLLM for.
    TIMING_SOURCE_FLAG: _Flag(refusal=f"the clock of a cell comes from the plan ({TIMING_SOURCE_OPTION})"),
    "--enable-logging-iteration-details": _Flag(
        takes_value=False, refusal="the launcher switches vLLM's iteration details on and off with the clock of the run"
    ),
    "--no-enable-logging-iteration-details": _Flag(
        takes_value=False, refusal="the launcher switches vLLM's iteration details on and off with the clock of the run"
    ),
}


# The Generator writes this flag for a model default (DeepSeek-V4 on gb200), and the runner adds one with the capture
# list of the plan. vLLM's parser takes the last one whole, in Dynamo's worker as in the launcher, so the launcher's
# command holds the last one alone.
_LAST_ONE_COUNTS = "--compilation-config"


def _launcher_command(tokens: list[str], timing_source: str) -> list[str]:
    """The launcher's command for the Dynamo worker command of the same cell, the kept flags in their order.

    A flag may carry its value as the next token or after ``=``. A flag that is given twice is refused, but for
    ``_LAST_ONE_COUNTS``: vLLM's parser and the launcher's each read the last one, and this module would have to
    guess the same.
    """
    if tuple(tokens[: len(_DYNAMO_COMMAND)]) != _DYNAMO_COMMAND:
        raise _refused(
            f"the command starts with {shlex.join(tokens[: len(_DYNAMO_COMMAND)])!r}, not with "
            f"{shlex.join(_DYNAMO_COMMAND)!r}"
        )
    if timing_source not in TIMING_SOURCES:
        raise _refused(f"the plan names the clock {timing_source!r}, which is none of {', '.join(TIMING_SOURCES)}")
    written_flags: list[tuple[str, list[str]]] = []
    given: set[str] = set()
    position = len(_DYNAMO_COMMAND)
    while position < len(tokens):
        token = tokens[position]
        flag, joined, value = token.partition("=")
        position += 1
        row = _FLAGS.get(flag)
        if row is None:
            raise _refused(
                f"the engine command holds {flag}, which this builder does not know (vllm_fpm_builder.py, _FLAGS), "
                f"so it cannot say whether vLLM's own parser takes it; collect with {USE_DYNAMO_PRODUCER}"
            )
        if row.refusal is not None:
            raise _refused(f"{flag}: {row.refusal}")
        if flag in given:
            if flag != _LAST_ONE_COUNTS:
                raise _refused(f"{flag} is given twice")
            written_flags = [(name, written) for name, written in written_flags if name != flag]
        given.add(flag)
        written = [token]
        if not row.takes_value:
            if joined:
                raise _refused(f"{flag} takes no value, got {token!r}")
        elif not joined:
            if position == len(tokens) or tokens[position].startswith("--"):
                raise _refused(f"{flag} has no value")
            value = tokens[position]
            written.append(value)
            position += 1
        if row.values is not None:
            if value not in row.values:
                raise _refused(
                    f"{flag} {value}: the launcher takes the memory and execution observers of the collector alone "
                    f"({', '.join(row.values)}); collect with {USE_DYNAMO_PRODUCER}"
                )
            written = [flag, row.values[value]]
        if row.keep:
            written_flags.append((flag, written))
    if "--benchmark-mode" not in given:
        raise _refused("the command has no --benchmark-mode")
    return [
        *LAUNCHER_COMMAND,
        *(token for _flag, written in written_flags for token in written),
        *(TIMING_SOURCE_FLAG, timing_source),
    ]


def _check_overrides(plan: FPMCollectionPlan, cell: FPMCell, generator_overrides: dict[str, Any]) -> None:
    """Refuse, before anything is rendered, what the deployment inputs of the cell already show."""
    # The backend policy of a cell is merged over the inputs of the campaign (runner.py
    # ``_cell_generator_overrides``).
    deployments = [
        source.get("K8sConfig") or {} for source in (cell.backend_policy.generator_overrides, generator_overrides)
    ]
    # On Slurm the image is --fpm-slurm-container-image and the manifest's is not used.
    if getattr(plan.options, "executor", "kubernetes") != "slurm" and not any(
        deployment.get("k8s_image") for deployment in deployments
    ):
        raise _refused(
            "K8sConfig.k8s_image must name the vLLM image of the cell (for example --generator-set "
            "K8sConfig.k8s_image=vllm/vllm-openai:v0.35.0); the Generator's default is a Dynamo vLLM image, which "
            f"is the image of {USE_DYNAMO_PRODUCER}"
        )


def _require_one_node(env_script: str) -> None:
    # The gate's mode without etcd has no multinode form and exits 2 for any other count
    # (runtime/fpm_exec.sh), after every node was scheduled. The planner refuses such a plan from the node size
    # of its system (planner.py ``_require_aisim_vllm_one_node``); this holds the node count that was rendered.
    counts = re.findall(r"^export FPM_NODE_COUNT=(.*)$", env_script, flags=re.MULTILINE)
    if counts != ["1"]:
        raise _refused(
            f"the launcher runs on one node, and {FPM_ENV_FILENAME} exports {', '.join(counts) or 'nothing'} as "
            f"FPM_NODE_COUNT; collect a cell of several nodes with {USE_DYNAMO_PRODUCER}"
        )


def _launcher_run_script(run_script: str, timing_source: str) -> str:
    """``run.sh`` with its one command line rewritten for the launcher, every other line as it was."""
    lines = run_script.split("\n")
    found = [index for index, line in enumerate(lines) if line.startswith(_COMMAND_LINE_START)]
    if len(found) != 1:
        raise _refused(
            f"{FPM_RUN_SCRIPT_FILENAME} has {len(found)} lines that start with {_COMMAND_LINE_START}, expected one"
        )
    line = lines[found[0]]
    try:
        tokens = shlex.split(line[len(_COMMAND_LINE_START) : -1]) if line.endswith(")") else None
    except ValueError:
        tokens = None
    # Only the Generator's own form is read: a plain list of quoted words. Anything the shell would expand is
    # not a token list.
    if tokens is None or f"{_COMMAND_LINE_START}{shlex.join(tokens)})" != line:
        raise _refused(f"the command line of {FPM_RUN_SCRIPT_FILENAME} is not a plain list of quoted words: {line}")
    last_line = run_script.rstrip("\n").rsplit("\n", 1)[-1]
    if last_line != _EXEC_LINE:
        raise _refused(
            f"the last line of {FPM_RUN_SCRIPT_FILENAME} does not start the command in its own process group: "
            f"{last_line}"
        )
    lines[found[0]] = f"{_COMMAND_LINE_START}{shlex.join(_launcher_command(tokens, timing_source))})"
    return "\n".join(lines)


def _without_working_dir(manifest: str) -> str:
    """The resource Pod without its container's ``workingDir``, every other line as it was."""
    lines = manifest.splitlines(keepends=True)
    found = [index for index, line in enumerate(lines) if re.match(r" +workingDir: \S", line)]
    if len(found) != 1:
        raise _refused(f"{FPM_MANIFEST_FILENAME} has {len(found)} workingDir lines, expected one")
    del lines[found[0]]
    return "".join(lines)


def _with_image(manifest: str, image: str) -> str:
    """The resource Pod with ``image`` as the image of its one container, every other line as it was.

    The Generator's resource Pod has one container. A manifest with another number of image lines (a container
    that a deployment input added) is returned as it is: the manifest of a Slurm cell is not applied, so nothing
    is refused for it.
    """
    lines = manifest.splitlines(keepends=True)
    found = [index for index, line in enumerate(lines) if re.match(r" *(- )?image: \S", line)]
    if len(found) != 1:
        return manifest
    line = lines[found[0]]
    try:
        plain = yaml.safe_load(image) == image and image == image.strip()
    except yaml.YAMLError:
        plain = False
    # A plain scalar where YAML reads the name back as it is, else a quoted one.
    lines[found[0]] = f"{line[: line.index('image: ')]}image: {image if plain else json.dumps(image)}\n"
    return "".join(lines)


def render_cell(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    cell_dir: Path,
    generator_overrides: dict[str, Any],
    *,
    smoke: bool = False,
    render_dynamo_cell: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Render one cell of AISim's vLLM producer into ``cell_dir`` and return the artifacts.

    ``render_dynamo_cell`` is ``runner._render_cell`` with its launcher rewrite switched off: it renders the
    Dynamo worker form of the same cell of the same plan, so the labels of the resource Pod carry the hash of
    the plan.
    """
    timing_source = getattr(plan.options, "timing_source", None)
    if timing_source is None:
        raise _refused(f"the plan names no clock; plan again, or give {TIMING_SOURCE_OPTION}")
    _check_overrides(plan, cell, generator_overrides)
    artifacts = render_dynamo_cell(plan, cell, cell_dir, generator_overrides, smoke=smoke)
    run_path = cell_dir / FPM_RUN_SCRIPT_FILENAME
    manifest_path = cell_dir / FPM_MANIFEST_FILENAME
    runtime_env_path = cell_dir / _RUNTIME_ENV_FILENAME

    # Every check passes before the first file is written, so the directory never holds a mix of the two.
    _require_one_node((cell_dir / FPM_ENV_FILENAME).read_text())
    run_script = _launcher_run_script(run_path.read_text(), timing_source)
    manifest = _without_working_dir(manifest_path.read_text())
    slurm_image = getattr(plan.options, "slurm_container_image", "")
    if getattr(plan.options, "executor", "kubernetes") == "slurm" and slurm_image:
        # The image of a Slurm cell is the transport's (runner.py ``_cell_runner``).
        manifest = _with_image(manifest, slurm_image)
    runtime_env = runtime_env_path.read_text()
    if not runtime_env.endswith("\n"):
        runtime_env += "\n"
    runtime_env += f"export {GATE_SWITCH_ENV}=1\nexport {GATE_TIMING_SOURCE_ENV}={shlex.quote(timing_source)}\n"

    run_path.write_text(run_script)
    manifest_path.write_text(manifest)
    runtime_env_path.write_text(runtime_env)
    return {**artifacts, FPM_RUN_SCRIPT_FILENAME: run_script, FPM_MANIFEST_FILENAME: manifest}
