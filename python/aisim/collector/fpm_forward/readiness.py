# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The readiness check of a collected campaign, from the collector's command.

``assess_campaign`` reads a campaign folder and its checkpoint and says for every cell of the saved plan
whether it is ready: the checkpoint holds a passed attempt, the result files of that attempt validate against
the plan, the rows a publication would write can be built from them, not every one of those rows is a decode
row whose context no engine computed, and the execution evidence of the cell is qualified. Nothing is
launched, fetched or written.

The check reads the campaign of a backend of the self-benchmark registry (selfbench_registry.py). The backend
says whether this reader reads its campaigns (``Backend.check_campaign_reader``) and gives the execution
evidence of a cell (``Backend.execution_evidence``): where that evidence comes from, what it states in the
place of an observation the runs do not write, and which missing observation holds a cell back. The report
states the first two for the operator, for every cell and once at its top, from what the backend says before
a file of a cell is read (``Backend.execution_evidence_basis``): a cell whose files cannot be read states
them too.

The campaign of vLLM is checked by the guided route, ``aisim onboard collect-fpm --check-readiness``, which
also holds the campaign to its onboarding request and to the runtime memory. This check takes no request, so
it says nothing of either.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .selfbench_api import READER_READINESS

if TYPE_CHECKING:
    from .planner import FPMCell, FPMCollectionPlan
    from .selfbench_api import Backend

# The files of a cell folder that say how the cell was launched.
_LAUNCH_FILES = (
    "generator-request.json",
    "run.sh",
    "fpm_env.sh",
    "collector-runtime-env.sh",
    "request.json",
    "launch.json",
)

_SCOPE = (
    "sampled native timing readiness of the collected cells; not complete query coverage, repeatability, "
    "runtime memory or serving accuracy"
)


def cell_report(
    plan: FPMCollectionPlan,
    backend: Backend,
    cell: FPMCell,
    campaign: Path,
    entry: Any,
    *,
    statements: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Whether one collected cell of ``plan`` is ready, with what was read to say so.

    ``campaign`` is the campaign folder and ``entry`` the record of the cell in the checkpoint. A cell is
    ``ready`` without a blocker, ``blocked`` with one, and ``incomplete`` when its files could not be read or
    validated, in which case the error is its blocker. ``statements`` are the warnings of the execution
    evidence of every cell of the plan; the cell states them whatever its files hold.
    """
    from .database import aggregate_cell
    from .execution_evidence import file_evidence
    from .native_artifact import plan_is_moe, plan_points_source, validate_native_collection

    directory = campaign / "cells" / cell.cell_id
    raw = directory / "raw"
    entry = entry if isinstance(entry, dict) else {}
    result: dict[str, Any] = {
        "cell": cell.to_dict(),
        "checkpoint_status": entry.get("status", "missing"),
        "attempt_id": entry.get("attempt_id"),
        "status": "incomplete",
        "blockers": [],
        "warnings": list(statements),
        "raw_artifact_root": str(raw),
        "native_regime_counts": {},
        "formal_regime_counts": {},
        "direct_eligible_points": 0,
        "coverage": "unverified",
        "launch_evidence": [],
    }
    try:
        result["launch_evidence"] = [
            file_evidence(directory / name) for name in _LAUNCH_FILES if (directory / name).is_file()
        ]
        attempt = entry.get("attempt_id")
        if not isinstance(attempt, str) or not attempt:
            raise ValueError("checkpoint has no current attempt identity; inspect existing artifacts before retrying")
        collection = validate_native_collection(
            cell,
            raw,
            expected_plan_sha256=plan.sha256,
            expected_attempt_id=attempt,
            expected_backend=plan.backend,
            expected_moe=plan_is_moe(plan),
            expected_points=plan_points_source(plan),
        )
        result.update(
            native_regime_counts=dict(Counter(item.kv_seed_regime or "unreported" for item in collection.points)),
            kvwarm=collection.kvwarm_meta,
            observed_backend_version=collection.backend_version,
            runtime_run_id=collection.runtime_run_id,
            runtime_grid_digest=collection.runtime_grid_digest,
            measurement_metric=collection.measurement_metric,
        )
        rows = aggregate_cell(plan, cell, directory, expected_attempt_id=attempt)
        formal_counts = Counter(row["kv_seed_regime"] for row in rows)
        eligible = len(rows) - formal_counts["fake_fallback"]
        execution = backend.execution_evidence(plan, cell, raw, collection)
        result.update(
            formal_regime_counts=dict(formal_counts),
            direct_eligible_points=eligible,
            coverage="partial" if formal_counts["fake_fallback"] else "sampled_points_only",
            execution=execution,
        )
        result["warnings"].extend(text for text in execution.get("warnings", []) if text not in result["warnings"])
        if not eligible:
            result["blockers"].append(
                "no direct-eligible timing points; inspect how the cached state of the points was made; "
                "an unchanged full collection is not justified"
            )
        # What the backend holds a cell back for: evidence that contradicts the plan, and an observation
        # it requires and the cell lacks.
        held = [*execution["failures"], *execution["missing_evidence"]]
        if execution["status"] != "qualified" and not held:
            held.append(
                f"the execution evidence of the cell is {execution['status']} and gives no reason; inspect "
                "the result files of the cell before an unchanged full collection"
            )
        result["blockers"].extend(held)
        if entry.get("cleanup_error"):
            result["blockers"].append(
                "current attempt has unresolved resource cleanup; retain its cleanup error and inspect"
            )
        if entry.get("status") != "passed":
            result["blockers"].append(
                "current attempt is not passed; inspect or resume saved evidence before collection"
            )
        result["status"] = "blocked" if result["blockers"] else "ready"
    except (OSError, TypeError, ValueError, KeyError) as error:
        result["blockers"].append(str(error))
    result["next_action"] = (
        "full collection may proceed; repeatability, query coverage, memory and serving accuracy remain separate"
        if result["status"] == "ready"
        else "inspect preserved evidence and resolve the blocker before an unchanged full collection"
    )
    return result


def _read_backends() -> list[str]:
    """The backends whose campaigns this check reads, by what each says itself. A backend of the registry can
    leave the check to another reader."""
    from .selfbench_registry import BACKENDS

    names = []
    for name, backend in sorted(BACKENDS.items()):
        try:
            backend.check_campaign_reader(READER_READINESS)
        except ValueError:
            continue
        names.append(name)
    return names


def assess_campaign(source_campaign_dir: str | Path, source_checkpoint_path: str | Path) -> dict[str, Any]:
    """The readiness report of a collected campaign: one report per cell of its saved plan, and ``ready``
    when every cell is.

    Raises ``ValueError`` for a campaign this check does not read (the backend's refusal, or that of a
    backend outside the registry) and for a checkpoint of another campaign.
    """
    from .execution_evidence import file_evidence
    from .repeatability import load_repeatability_source
    from .runner import CHECKPOINT_SCHEMA
    from .selfbench_registry import plan_backend, saved_plan_backend

    root = Path(source_campaign_dir).expanduser().resolve()
    checkpoint_path = Path(source_checkpoint_path).expanduser().resolve()
    saved = json.loads((root / "collection-plan.json").read_text())
    named = saved.get("backend") if isinstance(saved, dict) else None
    selfbench = saved_plan_backend(saved)
    if isinstance(named, str) and selfbench is None:
        # Said here and not by the loader, whose refusal of a backend it does not read speaks of the
        # repeatability comparison.
        raise ValueError(
            f"the readiness check of python -m collector.fpm_forward reads no campaign of --backend {named}: it "
            f"reads a campaign of --backend {', '.join(_read_backends())}; a campaign of --backend vllm is "
            "checked with aisim onboard collect-fpm --check-readiness, which holds the campaign to its "
            "onboarding request and to the runtime memory"
        )
    plan = load_repeatability_source(root, saved_plan=saved, reader=READER_READINESS)
    selfbench = plan_backend(plan)
    basis = selfbench.execution_evidence_basis(plan)
    checkpoint = json.loads(checkpoint_path.read_text())
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema") != CHECKPOINT_SCHEMA
        or checkpoint.get("plan_sha256") != plan.sha256
        or not isinstance(checkpoint.get("cells"), dict)
    ):
        raise ValueError("readiness source checkpoint does not match its campaign")
    cells = [
        cell_report(
            plan, selfbench, cell, root, checkpoint["cells"].get(cell.cell_id), statements=tuple(basis["warnings"])
        )
        for cell in plan.cells
    ]
    blockers = [
        f"{item['cell']['workload_kind']} {item['cell']['cell_id']}: {reason}"
        for item in cells
        for reason in item["blockers"]
    ]
    ready = bool(cells) and all(item["status"] == "ready" for item in cells)
    return {
        "status": "ready" if ready else "blocked",
        "ready_for_full_collection": ready,
        "scope": _SCOPE,
        "backend": plan.backend,
        "plan_sha256": plan.sha256,
        "source_plan": file_evidence(root / "collection-plan.json"),
        "source_checkpoint": file_evidence(checkpoint_path),
        # Where the execution evidence of the cells comes from, and what it states in the place of an
        # observation that holds no cell back.
        "execution_evidence": {"sources": [basis["source"]], "statements": list(basis["warnings"])},
        "blockers": blockers,
        "selected_cells": cells,
    }
