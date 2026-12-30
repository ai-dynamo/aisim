# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The flags and the variables of the self-benchmark, and the words they take, follow ai-dynamo/dynamo
# (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/backend_args.py, args.py and
# instrumented_scheduler.py at b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""The map from the flags and the variables of a vLLM cell to the shared request, held on stored and built cells.

A vLLM cell is a pod specification and a few shell files. ``run.sh`` holds the command line of the engine as
one array, and it and the files beside it export variables. ``FLAGS`` and ``VARIABLES`` say, name by name,
what each flag of that command and each exported variable is in a request of
``runtime/selfbench_contract.py``: a request field with the way its value is read (``FIELD``), an item of the
launch that is no request field (``LAUNCH``), or a listed gap (``GAP``). The tables are written to be read as
the description of the render of a vLLM adapter, seen from its output: the render writes what the rows read.
``read_cell`` reads the texts of a cell and runs nothing, ``request_from_cell`` applies the rows, and
``contract.read_request`` and ``contract.request_refusals`` are asked whether the document it makes is a
request.

What the tests show. Every flag of the engine line and every exported name of two stored cells has a row: the
cell of ``tests/unit/generator/test_fpm_stored_cells.py`` and the cell of ``test_fpm_vllm_stored_cell.py``.
The request that each gives is the one typed here, the reader of the contract accepts it, and a capability
table of the option keys refuses nothing in it. The names of kind ``GAP`` that each stored cell meets are
pinned, and so are the variables of a ``FIELD`` row that it exports without a literal value. Every row of both
tables, of every kind, is met by a stored cell or by a cell this file builds, and each built cell states the
whole request it gives. Every name of ``contract.RETIRED_ENV_NAMES`` has a row. A name outside the tables is
reported, and the reader refuses a text it cannot take as written.

What they do not show. That the tables are complete for the producer: a flag or a variable without a row is
found when a cell that holds it is read, and no earlier. The other form of a boolean flag (``--x`` beside
``--no-x``) has no row. The reader goes by the first word of a line and does not run the shell: a quoted text
that runs over several lines is read line by line, so a backslash that ends a line inside single quotes joins
it with the next; a ``.`` behind another word is not seen; and neither is a name that is set without
``export`` (an assignment, ``read``, ``unset``), so an export that is followed by a plain assignment or by an
``unset`` of its name still gives its literal. Where one name is exported with a literal value and with a
value computed in the pod, the literal is taken, whichever the shell runs last. The words that switch the
environment form of a boolean flag on and off are taken to be those of ``DYN_FPM_BENCH_COLLECT_IMBALANCED``.
A word outside ``PREFIX_SWITCH_WORDS``, ``STATE_SWITCH_WORDS``, ``GC_WORDS`` or ``CONTENT_WORDS`` is refused
here, while the producer takes every word: another word is off for ``DYN_BENCH_PREFILL_REAL_SEED`` and
``DYN_FPM_GC_POLICY``, on for ``DYN_BENCH_KV_WARMUP`` and ``random`` for ``DYN_BENCH_PREFILL_CONTENT``. The
two dataset words of ``DYN_BENCH_PREFILL_CONTENT``, ``sharegpt`` and ``sharegpt_chain``, give one
``content.source``, and no field of the request keeps the word: the request of a cell does not say which
construction of the prompts the cell asks for (``DATASET_WORDS_WITH_ONE_SOURCE`` in the test of the result). The
producer refuses a granularity name beside a cap that was given, and beside a cap that is not the default. A
cell gives a cap by its flag or by its variable only, so the cells show the first of the two and none can
show the second. The refusal here goes by the names that the cell holds: where the pod computes the value of
a granularity variable or of the variable of a cap, the producer goes by what the pod sets. Beside a points
file the value of a granularity name is not read here, while the producer declares the argument a whole
number. A cell with a points file and a sample cap gives a request with the points source ``manifest`` and
the cap as the cell states it, while the producer ignores the cap beside a points file.

What a cell leaves unsaid. Two fields are stated for a cell that says nothing of them, because the producer
does not run with the default of the contract there. No flag and no variable states
``measurement.on_point_failure``: the producer goes on after a point it could not measure when it made the
grid itself and ends the run when the points come from a file, so a request made from a cell says ``skip``,
and ``stop`` where its points source is ``manifest`` (``ON_POINT_FAILURE``). The two words say what the
producer does at such a point. They do not say that a collection takes a result with a skipped point: the
reader of vLLM result files rejects a rank file that holds one
(``collector/fpm_forward/native_artifact.py``, ``validate_native_collection``), and this file does not settle
whether such a result is published. A cell with neither ``--benchmark-timeout`` nor its variable runs with
the producer's own time budget, which the request then states (``PRODUCER_TIME_BUDGET_SECONDS``). The output
path has no such rule: every cell that the Generator writes states it.

The names are this file's own. The keys under ``engine.options.vllm`` are those of ``OPTION_KEYS`` in
``test_fpm_selfbench_vllm_result.py``; they are names of these two test files, and nothing here says what a
vLLM adapter must call them. The same holds for the five reason words of the ``LAUNCH`` rows and for the
translation words.

What is bound. A cell does not hold every required field of a request. ``CELL_BOUND_FIELDS`` names the ones a
caller binds, and a bound field is required only where no row of the cell gives it. Three more are bound
where a cell needs them: ``engine.graphs.policy`` for a cell whose ``--compilation-config`` carries capture
sizes without ``--enforce-eager``, because the command line does not say who chose the sizes, and
``workload.points.manifest`` with ``workload.points.sha256`` for a cell with a points file, whose flag names
a file of the launch and not its text.

Every cell text in this file is built by the file, and every value in it is FAKE: no recorded engine output
is held in the repository. The two stored cells are test files of the repository. The tables of this file
were held against the result files and the cell files of a vLLM collection of 19 November 2026 by a check
outside CI, last on 2026-12-20. The cell files of that collection are those of one decode cell: a row that
this cell does not hold was met by the stored and the built cells only.

That check uses some of the functions and tables without a leading underscore, among them ``read_cell``,
``request_from_cell``, ``rows_met``, ``held_copies`` and ``flat``. No other file of the repository uses a name
of this file.
"""

from __future__ import annotations

import copy
import json
import math
import re
import shlex
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from collector.fpm_forward.runtime import selfbench_contract as contract

from .test_fpm_selfbench_vllm_result import (
    CLOCK_WORDS,
    CONTENT_WORDS,
    DATASET_WORDS_WITH_ONE_SOURCE,
    OPTION_KEYS,
    OPTIONS_TABLE,
    PHASE_WORDS,
)

pytestmark = pytest.mark.unit

AISIM_ROOT = Path(__file__).resolve().parents[3]
BACKEND = OPTIONS_TABLE["backend"]

# ---------------------------------------------------------------------------------------------------------------
# The reader of a cell
# ---------------------------------------------------------------------------------------------------------------

POD_FILE = "k8s_deploy.yaml"
# The source that ``read_cell`` names for a variable of the ``env`` list of a container.
POD_SOURCE = "pod"
# The words of the engine line in front of its flags; the last names the module that the rows describe.
PROGRAM = ["python3", "-m", "dynamo.vllm"]
# The words that ``run.sh`` replaces in the engine line inside the pod, each with the variable it puts there.
PLACEHOLDERS = {"__FPM_NODE_RANK__": "FPM_NODE_RANK"}

_ARRAY = "engine_command"
_RUN_WORD = '"${engine_command[@]}"'
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BARE_VALUE = re.compile(r"[A-Za-z0-9_@%+=:,./-]*")
_FUNCTION_HEAD = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*\s*\(\)")
_LOOP_HEAD = re.compile(r'for ([A-Za-z_][A-Za-z0-9_]*) in "\$\{!engine_command\[@\]\}"; do')
_LOOP_BODY = re.compile(
    r'engine_command\[\$([A-Za-z_][A-Za-z0-9_]*)\]="\$\{engine_command\[\$([A-Za-z_][A-Za-z0-9_]*)\]'
    r'//([A-Za-z0-9_]+)/\$([A-Za-z_][A-Za-z0-9_]*)\}"'
)
_OPENERS = ("if", "for", "while", "until", "select", "case", "function", "{")
_CLOSERS = ("fi", "done", "esac", "}")
# The start of a line that opens a subshell: one parenthesis, which the arithmetic ``((`` is not.
_SUBSHELL = re.compile(r"\((?!\()")
# A word of a command line as the text writes it, with its quotes.
_WRITTEN_WORD = re.compile(r"""(?:[^\s'"]|'[^']*'|"[^"]*")+""")
_NEGATIVE_NUMBER = re.compile(r"-[0-9]+(?:\.[0-9]+)?")
# ``env`` with an option behind it, called by its name or by a path.
_ENV_OPTION = re.compile(r"(?<![\w-])env\s+-")
_ENDS_IN_OPERATOR = ("||", "&&", "|")
# A comment behind such an operator: the line ends in the operator all the same.
_COMMENT_BEHIND_OPERATOR = re.compile(r"(?<=[|&])\s*#.*")


def _word(word: str) -> str:
    return rf"(?<![\w./-]){word}(?![\w-])"


# What no line of a shell file may hold, wherever it stands on the line: each can give the engine a variable
# or a flag that the reader would not see.
_REFUSED_ANYWHERE = (
    ("a here-document", re.compile(r"<<")),
    ("a backtick", re.compile(r"`")),
    ("eval", re.compile(_word("eval"))),
    ("a declaration that exports", re.compile(_word("(?:declare|typeset|local)") + r"\s+(?:-\w+\s+)*-\w*x")),
    # ``env`` by its name or by a path, as in ``_ENV_OPTION``.
    ("a command behind env with a variable", re.compile(r"(?<![\w-])env\s+(?:-\S+\s+)*[A-Za-z_][A-Za-z0-9_]*=")),
    (
        "a set that exports every variable",
        re.compile(_word("set") + r"(?:\s+[^\s;|&#]+)*?\s+(?:-\w*a\w*|allexport)(?![\w-])"),
    ),
)
# What must be the first word of its line to be read.
_FIRST_WORD_ONLY = (("export", re.compile(_word("export"))), ("source", re.compile(_word("source"))))


def _joined_lines(text: str) -> Iterator[tuple[int, str]]:
    """The lines of a shell text, a line that ends in a backslash joined with the next; a comment is not joined."""
    number, pending = 0, ""
    for index, line in enumerate(text.split("\n"), start=1):
        if not pending:
            number = index
        if line.endswith("\\") and not (not pending and line.lstrip().startswith("#")):
            pending += line[:-1]
            continue
        yield number, pending + line
        pending = ""
    if pending:
        yield number, pending


def _depth_change(stripped: str) -> int:
    """What a line does to the block depth, by its first word; a block that closes on its line leaves it."""
    words = stripped.split()
    first, last = words[0].rstrip(";"), words[-1].rstrip(";")
    if _SUBSHELL.match(stripped):
        return 0 if len(stripped) > 1 and last.endswith(")") else 1
    if first in _OPENERS or _FUNCTION_HEAD.match(stripped):
        return 0 if len(words) > 1 and last in _CLOSERS else 1
    return -1 if first in _CLOSERS or first == ")" else 0


def _split(where: str, text: str, what: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        raise ValueError(f"{where}: {what} cannot be split into words") from None


def _written_plainly(written: str, value: str) -> bool:
    """Whether a text writes ``value`` as a bare word or as one text in one pair of quotes.

    The bare signs are those that ``shlex.quote`` leaves without quotes: the shell expands none of them.
    """
    spellings = [value] if _BARE_VALUE.fullmatch(value) else []
    if "'" not in value:
        spellings.append(f"'{value}'")
    if not set(value) & set('"\\`$'):
        spellings.append(f'"{value}"')
    return written in spellings


def _engine_line(where: str, stripped: str) -> tuple[list[str], list[tuple[str, str | None]]]:
    if not stripped.endswith(")"):
        raise ValueError(f"{where}: the engine line does not close on its line")
    inner = stripped[len(f"{_ARRAY}=(") : -1]
    if "$" in inner or "{{" in inner:
        raise ValueError(f"{where}: the engine line holds an expansion")
    words = _split(where, inner, "the engine line")
    written = _WRITTEN_WORD.findall(inner)
    if len(written) != len(words):
        raise ValueError(f"{where}: a word of the engine line is not written plainly")
    for index, word in enumerate(words):
        if not _written_plainly(written[index], word):
            raise ValueError(f"{where}: word {index + 1} of the engine line is not written plainly")
    if len(words) < len(PROGRAM) or any(word.startswith("--") for word in words[: len(PROGRAM)]):
        raise ValueError(f"{where}: the engine line does not start with {len(PROGRAM)} program words")
    program, rest = words[: len(PROGRAM)], words[len(PROGRAM) :]
    flags: list[tuple[str, str | None]] = []
    index = 0
    while index < len(rest):
        if not rest[index].startswith("--"):
            raise ValueError(f"{where}: word {index + 1} behind the program is neither a flag nor the value of one")
        flag, equals, given = rest[index].partition("=")
        value: str | None = given if equals else None
        if not equals and index + 1 < len(rest) and not rest[index + 1].startswith("--"):
            index += 1
            value = rest[index]
            if value.startswith("-") and not _NEGATIVE_NUMBER.fullmatch(value):
                raise ValueError(f"{where}: word {index + 1} behind the program starts with one dash and is no number")
        if any(flag == seen for seen, _ in flags):
            raise ValueError(f"{where}: the flag {flag} is given twice")
        flags.append((flag, value))
        index += 1
    return program, flags


def _appended_flags(where: str, stripped: str) -> list[str]:
    if not stripped.endswith(")"):
        raise ValueError(f"{where}: the appended flags do not close on their line")
    words = _split(where, stripped[len(f"{_ARRAY}+=(") : -1], "the line of appended flags")
    if not words or not words[0].startswith("--"):
        raise ValueError(f"{where}: what is appended to the command does not start with a flag")
    return [word.partition("=")[0] for word in words if word.startswith("--")]


def _export_line(where: str, stripped: str, depth: int) -> tuple[str, str | None]:
    """The name of an export line, and its value where the text gives one as written."""
    rest = stripped[len("export") :].strip()
    words = _split(where, rest, "an export")
    if any(word.startswith("-") for word in words):
        raise ValueError(f"{where}: an export with an option")
    if len(words) != 1:
        raise ValueError(f"{where}: an export of {len(words)} words")
    name, equals, value = words[0].partition("=")
    if not _NAME.fullmatch(name):
        raise ValueError(f"{where}: an export of something that is not a name")
    # The shell expands nothing inside single quotes, so a ``$`` there is a sign of the value.
    quoted = rest == f"{name}='{value}'"
    if not equals or depth or ("$" in stripped and not quoted):
        return name, None
    if not (rest.startswith(f"{name}=") and _written_plainly(rest[len(name) + 1 :], value)):
        raise ValueError(f"{where}: the value of {name} is neither a bare word nor one text in one pair of quotes")
    return name, value


def pod_env(text: str) -> list[tuple[str, str | None]]:
    """The ``env`` entries of the first container of a pod specification: each name, and its value where it is literal.

    A value is literal when the entry gives it as a text without ``$(``; an entry with ``valueFrom`` gives
    None. Raises ``ValueError`` for a text that is no YAML mapping, for ``envFrom`` on a container (it gives
    names that the text does not show), for an ``env`` that is no list, for an entry that is no mapping, has
    no name or has a value that is no text, and for ``env`` entries on a container behind the first: the text
    does not say which container runs the engine.
    """
    try:
        documents = list(yaml.safe_load_all(text))
    except yaml.YAMLError:
        raise ValueError(f"{POD_FILE}: not a YAML text") from None
    if not documents or not all(isinstance(document, dict) for document in documents):
        raise ValueError(f"{POD_FILE}: not a mapping")
    found: list[tuple[str, str | None]] = []
    for index, container in enumerate(_containers(documents)):
        if "envFrom" in container:
            raise ValueError(f"{POD_FILE}: envFrom gives a container names that the text does not show")
        entries = container.get("env")
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"{POD_FILE}: an env that is not a list")
        if index and entries:
            raise ValueError(f"{POD_FILE}: a second container with env")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"{POD_FILE}: an env entry that is not a mapping")
            name, value = entry.get("name"), entry.get("value", "")
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise ValueError(f"{POD_FILE}: an env entry without a name")
            if "valueFrom" in entry:
                found.append((name, None))
            elif not isinstance(value, str):
                raise ValueError(f"{POD_FILE}: the value of {name} is not a text")
            else:
                found.append((name, None if "$(" in value else value))
    return found


def _containers(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if isinstance(node.get("containers"), list):
            yield from (item for item in node["containers"] if isinstance(item, dict))
        for value in node.values():
            yield from _containers(value)
    elif isinstance(node, list):
        for item in node:
            yield from _containers(item)


def read_cell(texts: Mapping[str, str]) -> dict[str, Any]:
    """Read the files of a cell without running anything.

    ``texts`` maps a file name to its text: shell files (a name that ends in ``.sh``) and, where the caller has
    it, the pod specification under ``k8s_deploy.yaml``. Returns::

        {"program": [word, word, word],                 # the words of the engine line before the first flag
         "flags": [(flag, value or None), ...],         # the flags of the engine line, in its order
         "appended": [flag, ...],                       # the flags of the lines ``engine_command+=( ... )``
         "exports": {name: {"value": text or None,      # the literal value, None where the pod computes it
                            "files": [file name, ...]}}}  # where the name is exported; ``pod`` for an env entry

    A shell file is read line by line. A line that ends in a backslash is joined with the next, and a comment
    line is not read. The depth of blocks is kept by the first word: ``if``, ``for``, ``while``, ``until``,
    ``select``, ``case``, ``function``, ``{``, a function head and the parenthesis of a subshell open one;
    ``fi``, ``done``, ``esac``, ``}`` and ``)`` close one; a block that closes on the line that opens it
    leaves the depth. The one line ``engine_command=( ... )`` is split as a POSIX shell splits words: the
    program words, then flags. A word that starts with ``--`` is a flag, ``--x=v`` carries its value, and
    otherwise the next word is the value unless it starts with ``--``, so ``-1`` is a value.
    ``export NAME=VALUE`` gives a literal value when the line stands outside every block and holds no ``$``,
    but for one inside a value that is one text in single quotes; any other export gives the name alone. A
    literal wins over an export of the same name that gives none.

    Raises ``ValueError``, which names the file and the line and never a value, for: a carriage return in a
    shell file; a here-document, a backtick, ``eval``, a declaration with ``-x``, ``env NAME=...``, ``set -a``
    or ``set -o allexport`` anywhere on a line; ``export`` or ``source`` that is not the first word of its
    line; an export behind a line that ends in ``||``, ``&&`` or ``|``, with a comment behind the operator or
    without, or inside a subshell that runs over several lines; an export with an option, of more or fewer
    words than one, of something that is no name, or with a literal value that is neither a bare word nor one
    text in one pair of quotes; ``source`` of a file that is not among the texts; no engine line, or two; an
    engine line that does not close on its line, stands inside a block, holds ``$`` or ``{{``, holds a word
    that is not written plainly (a bare word, or one text in one pair of quotes), has fewer program words than
    three, holds a word that is neither a flag nor a value or a value that starts with one dash and is no
    number, or gives a flag twice; appended flags that do not close on their line or do not start with a flag,
    and a flag that is on the engine line and appended to it; an engine line, appended flags or an export with
    an open quote; any other line that names ``engine_command``, but for the loop that replaces a word of
    ``PLACEHOLDERS`` and the line that runs the command (``exec`` first, the array last, so a variable in front
    of it is refused); ``env``, called by its name or by a path, with an option on the line that runs the
    command, and any line behind that line but a comment; one name with two different literal values, within a
    file or across files; a block that is closed and was not opened, and a file that ends inside a block; a
    file name the reader does not know; and, in the pod specification, what ``pod_env`` refuses.
    """
    engine: tuple[list[str], list[tuple[str, str | None]]] | None = None
    appended: list[str] = []
    exports: dict[str, dict[str, Any]] = {}

    def export(name: str, value: str | None, source: str) -> None:
        entry = exports.setdefault(name, {"value": None, "files": []})
        if source not in entry["files"]:
            entry["files"].append(source)
        if value is not None:
            if entry["value"] not in (None, value):
                raise ValueError(f"{source}: {name} is exported with two different literal values")
            entry["value"] = value

    for file_name, text in texts.items():
        if file_name == POD_FILE:
            for name, value in pod_env(text):
                export(name, value, POD_SOURCE)
            continue
        if not file_name.endswith(".sh"):
            raise ValueError(f"{file_name}: not a file the reader knows")
        if "\r" in text:
            raise ValueError(f"{file_name}: a carriage return")
        depth = subshells = 0
        # Whether the line before ends in an operator that makes this one conditional, and whether the
        # command has run: a line behind it gives the engine nothing.
        conditional = ran = False
        for number, line in _joined_lines(text):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            where = f"{file_name}, line {number}"
            if ran:
                raise ValueError(f"{where}: a line behind the line that runs the command")
            first = stripped.split()[0]
            for what, pattern in _REFUSED_ANYWHERE:
                if pattern.search(stripped):
                    raise ValueError(f"{where}: {what}")
            for word, pattern in _FIRST_WORD_ONLY:
                if first != word and pattern.search(stripped):
                    raise ValueError(f"{where}: {word} is not the first word of its line")
            if stripped.startswith(f"{_ARRAY}=("):
                if engine is not None:
                    raise ValueError(f"{where}: a second engine line")
                if depth:
                    raise ValueError(f"{where}: the engine line stands inside a block")
                engine = _engine_line(where, stripped)
            elif stripped.startswith(f"{_ARRAY}+=("):
                appended.extend(flag for flag in _appended_flags(where, stripped) if flag not in appended)
            elif _ARRAY in stripped:
                loop = _LOOP_BODY.fullmatch(stripped)
                replaced = loop is not None and loop[1] == loop[2] and PLACEHOLDERS.get(loop[3]) == loop[4]
                runs = stripped.count(_ARRAY) == 1 and (
                    stripped == _RUN_WORD or (first == "exec" and stripped.endswith(f" {_RUN_WORD}"))
                )
                if not (replaced or runs or _LOOP_HEAD.fullmatch(stripped)):
                    raise ValueError(f"{where}: names {_ARRAY} in a form the reader does not know")
                if runs and _ENV_OPTION.search(stripped):
                    raise ValueError(f"{where}: env with an option on the line that runs the command")
                ran = runs
            elif first == "export":
                if conditional:
                    raise ValueError(f"{where}: an export behind a line that ends in ||, && or |")
                if subshells:
                    raise ValueError(f"{where}: an export inside a subshell")
                export(*_export_line(where, stripped, depth), file_name)
            elif first in ("source", "."):
                sourced = re.search(r"([A-Za-z0-9_.-]+)[\"']?$", stripped)
                if sourced is None or sourced[1] not in texts:
                    raise ValueError(f"{where}: sources a file that is not among the texts")
            change = _depth_change(stripped)
            depth += change
            if depth < 0:
                raise ValueError(f"{where}: closes a block that was not opened")
            if _SUBSHELL.match(stripped):
                subshells += change
            elif first.rstrip(";") == ")":
                subshells = max(0, subshells - 1)
            without_comment = _COMMENT_BEHIND_OPERATOR.sub("", stripped)
            conditional = stripped.endswith(_ENDS_IN_OPERATOR) or without_comment.endswith(_ENDS_IN_OPERATOR)
        if depth:
            raise ValueError(f"{file_name}: ends inside a block")
    if engine is None:
        raise ValueError("no engine line")
    program, flags = engine
    for flag in appended:
        if any(flag == seen for seen, _ in flags):
            raise ValueError(f"the flag {flag} is on the engine line and is appended to it")
    return {"program": program, "flags": flags, "appended": appended, "exports": exports}


# ---------------------------------------------------------------------------------------------------------------
# The words of the translations
# ---------------------------------------------------------------------------------------------------------------

# The words that switch a variable on and off, read without regard to case: those the producer takes for
# ``DYN_FPM_BENCH_COLLECT_IMBALANCED``, as ``collector/fpm_forward/sglang_backend.py`` has them for the
# switches of an operator.
SWITCH_WORDS = {
    "1": True,
    "true": True,
    "yes": True,
    "on": True,
    "0": False,
    "false": False,
    "no": False,
    "off": False,
}
# The words of ``DYN_BENCH_PREFILL_REAL_SEED`` and of ``DYN_BENCH_KV_WARMUP``: the six that
# ``with_kv_warmup_defaults`` of ``collector/fpm_forward/config.py`` lets through, here in lower case only,
# and the producer's ``auto``. The two switches do not read them alike.
#
# ``DYN_BENCH_PREFILL_REAL_SEED``, and the prefix of a prefill point that a request asks for. With ``on``,
# ``1`` or ``true`` the producer computes the prefix by a pass of its own and skips a point whose prefix it
# does not find again: it never measures a fabricated prefix in its place, which is ``real``. With ``auto`` it
# does so only for a layout with a recurrent state on one rank and fabricates the prefix otherwise, which is
# ``auto``. With any other word it fabricates the prefix.
PREFIX_SWITCH_WORDS = {
    "on": "real",
    "1": "real",
    "true": "real",
    "auto": "auto",
    "off": "synthetic",
    "0": "synthetic",
    "false": "synthetic",
}
# ``DYN_BENCH_KV_WARMUP``, and the context of a decode point that a request asks for. The producer is on for
# every word but ``off``, ``0`` and ``false``; switched on, it builds the real context where it can and falls
# back to a fabricated one, which is ``auto``.
STATE_SWITCH_WORDS = {
    "on": "auto",
    "1": "auto",
    "true": "auto",
    "auto": "auto",
    "off": "synthetic",
    "0": "synthetic",
    "false": "synthetic",
}
# ``DYN_FPM_GC_POLICY``, read without regard to case, and the policy of the request.
GC_WORDS = {"default": "default", "freeze": "freeze"}
# A translation word that stands for one value. A flag gives it by standing on the engine line, and takes no
# value. A variable gives it for a word of ``SWITCH_WORDS`` that is on; for one that is off it gives the
# other of true and false, and nothing where the value is a word.
CONSTANTS = {"true": True, "false": False, "disabled": "disabled", "random": "random", "hybrid_live": "hybrid_live"}


def _text(name: str, value: str) -> str:
    return value


def _whole(name: str, value: str) -> int:
    if not re.fullmatch(r"-?[0-9]+", value):
        raise ValueError(f"{name}: its value is not a whole number")
    return int(value)


def _number(name: str, value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{name}: its value is not a number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name}: its value is not a finite number")
    return number


def _one_of(table: str, words: Mapping[str, Any], fold: bool = False) -> Callable[[str, str], Any]:
    def read(name: str, value: str) -> Any:
        word = value.lower() if fold else value
        if word not in words:
            raise ValueError(f"{name}: its value is not a word of {table}")
        return copy.deepcopy(words[word])

    return read


_switch = _one_of("SWITCH_WORDS", SWITCH_WORDS, fold=True)

# A translation word that reads a value: of a flag, the word behind it; of a variable, its literal value.
VALUE_READERS: dict[str, Callable[[str, str], Any]] = {
    "text": _text,
    "int": _whole,
    "float": _number,
    "phases": _one_of("PHASE_WORDS", PHASE_WORDS),
    "clock": _one_of("CLOCK_WORDS", CLOCK_WORDS),
    "content": _one_of("CONTENT_WORDS", CONTENT_WORDS),
    "prefix": _one_of("PREFIX_SWITCH_WORDS", PREFIX_SWITCH_WORDS),
    "state": _one_of("STATE_SWITCH_WORDS", STATE_SWITCH_WORDS),
    "gc": _one_of("GC_WORDS", GC_WORDS, fold=True),
}
# The translation word of a points file: the value names a file of the launch, so the row gives the points
# source ``manifest`` and nothing of the value; the text of the file and its digest are bound.
POINTS_FILE_WORD = "points_file"
# The translation words of a granularity name, which is the older name of a sample cap, each with the
# smallest cap it gives: the cap is the larger of that number and n, so n itself for the second word.
# ``_resolve_legacy_benchmark_sampling`` of the producer takes a whole number n from 1 to 1024 and sets the
# cap to the larger of 2 and n, which keeps both ends of an axis, and to n itself for the batch sizes of a
# prefill point. It refuses the name beside its cap, which a cell gives by the flag or by the variable of
# the cap, whatever the value of the cap. Beside a points file it does nothing with the name, so the name
# gives nothing there and its value is not read here. The flag and the variable of a name are one argument
# of the producer, and its rule reads the one value.
GRANULARITY_WORDS = {"granularity": 2, "granularity_exact": 1}


def _granularity(name: str, word: str, value: str) -> int:
    count = _whole(name, value)
    if not 1 <= count <= 1024:
        raise ValueError(f"{name}: its value is not from 1 to 1024")
    return max(GRANULARITY_WORDS[word], count)


# The translation words that only a flag has.
#   held           the flag gives no value; it stands exactly when the bound value of its field is above 1
#   json           the value is a JSON object, and every key of it is read by the row ``<flag>:<key>``; a key
#                  without such a row is the gap ``<flag>:<key>``, by the row ``<flag>:*``
#   capture_sizes  a key of the JSON: a list of sizes, which goes to ``prefill_token_sizes`` for a prefill
#                  phase and to ``decode_batch_sizes`` for a decode phase
#   largest_size   a key of the JSON: held equal to the largest size of the list beside it, and then gives
#                  nothing more; alone, or with another number, it is the gap of its key
FLAG_ONLY_WORDS = ("held", "json", "capture_sizes", "largest_size")
TRANSLATIONS = (*VALUE_READERS, *CONSTANTS, POINTS_FILE_WORD, *GRANULARITY_WORDS, *FLAG_ONLY_WORDS)

# ---------------------------------------------------------------------------------------------------------------
# The two tables
# ---------------------------------------------------------------------------------------------------------------

FIELD, LAUNCH, GAP = "field", "launch", "gap"
KINDS = (FIELD, LAUNCH, GAP)
# Why a name of kind ``LAUNCH`` is no request field.
#   adapter_constant  the same in every cell, or fixed by the layout
#   launch_file       names a file that the launch writes
#   per_node          says where one pod sits among the nodes
#   infrastructure    of the machine and the image, not of the measurement
#   gate              the gate's copy of a request field or of the launch
LAUNCH_WORDS = ("adapter_constant", "launch_file", "per_node", "infrastructure", "gate")

_OPTIONS = f"engine.options.{BACKEND}"
_CAPS = "workload.points.caps"
_JSON_FLAG = "--compilation-config"
# The pass configuration that is of the launch: what ``_force_disable_allreduce_fusion`` of
# ``aisim/generator/builders/fpm_builder.py`` gives every cell of several nodes whose machines lack the fabric
# that the fused all-reduce needs. A pass configuration with any other content is the gap of its key.
NO_FUSION = {"fuse_allreduce_rms": False}
# The one value of ``--prefill-context-parallel-size``: ``collector/fpm_forward/execution_evidence.py`` holds
# the prefill size of every vLLM cell at 1 and the decode size at the ``cp`` of the cell.
PREFILL_CP = "1"

# A flag of the engine line: its kind, its request field or None, and a word. The word of a ``FIELD`` row is
# a translation word, of a ``LAUNCH`` row a reason word, and of a ``GAP`` row what the request lacks. A name
# with a space is the row of one value of a flag, and a name with a colon the row of one key of a JSON value;
# ``<flag>:*`` stands for every key without a row of its own.
#
# The flags and the variables of the self-benchmark are the flags that start with ``--benchmark``, the flags
# of the sample caps and the variables that start with ``DYN_``. Three of those names are not in the files
# that the head of this file names. The flag ``--benchmark-timing-source``, its variable
# ``DYN_BENCHMARK_TIMING_SOURCE`` and the words ``auto``, ``cuda-event`` and ``host`` are those of the vLLM
# launcher of the draft pull request ai-dynamo/aisim#1303 as read on 2026-12-13; the producer source that the
# header of this file cites does not hold them. The other two are ``--benchmark-power-window-s`` with its
# variable and ``DYN_FPM_GC_FREEZE_INTERVAL_S``.
FLAGS: dict[str, tuple[str, str | None, str]] = {
    # The model.
    "--model": (FIELD, "target.model.path", "text"),
    "--served-model-name": (FIELD, "target.model.served_name", "text"),
    "--revision": (FIELD, "target.model.revision", "text"),
    "--trust-remote-code": (FIELD, f"{_OPTIONS}.trust_remote_code", "true"),
    # The layout.
    "--tensor-parallel-size": (FIELD, "target.layout.tp", "int"),
    "--pipeline-parallel-size": (FIELD, "target.layout.pp", "int"),
    "--data-parallel-size": (FIELD, "target.layout.dp", "int"),
    "--decode-context-parallel-size": (FIELD, "target.layout.cp", "int"),
    "--enable-expert-parallel": (FIELD, "target.layout.moe_ep", "held"),
    # The engine.
    "--gpu-memory-utilization": (FIELD, "engine.memory_fraction", "float"),
    "--kv-cache-dtype": (FIELD, "engine.kv_cache_dtype", "text"),
    "--max-model-len": (FIELD, "engine.limits.context_length", "int"),
    "--max-model-len -1": (
        GAP,
        "engine.limits.context_length",
        "a word that asks the engine to fit the length to its memory; null says the engine's default",
    ),
    "--max-num-batched-tokens": (FIELD, "engine.limits.max_num_batched_tokens", "int"),
    "--max-num-seqs": (FIELD, "engine.limits.max_num_seqs", "int"),
    "--block-size": (GAP, None, "a field for the tokens of one block of the KV cache"),
    "--no-enable-prefix-caching": (FIELD, "engine.prefix_cache", "false"),
    "--enforce-eager": (FIELD, "engine.graphs.policy", "disabled"),
    _JSON_FLAG: (FIELD, "engine.graphs", "json"),
    f"{_JSON_FLAG}:cudagraph_capture_sizes": (FIELD, "engine.graphs", "capture_sizes"),
    f"{_JSON_FLAG}:max_cudagraph_capture_size": (FIELD, "engine.graphs", "largest_size"),
    f"{_JSON_FLAG}:cudagraph_mode": (FIELD, f"{_OPTIONS}.cudagraph_mode", "text"),
    # Of the launch where the key holds ``NO_FUSION`` and nothing else, and otherwise a gap by the next row.
    f"{_JSON_FLAG}:pass_config": (LAUNCH, None, "adapter_constant"),
    f"{_JSON_FLAG}:*": (GAP, None, "a field or an option key for this key of the compilation configuration"),
    "--no-async-scheduling": (FIELD, f"{_OPTIONS}.async_scheduling", "false"),
    "--worker-cls": (FIELD, f"{_OPTIONS}.worker_cls", "text"),
    "--scheduler-cls": (FIELD, f"{_OPTIONS}.scheduler_cls", "text"),
    # The workload.
    "--benchmark-mode": (FIELD, "workload.phases", "phases"),
    "--benchmark-points-file": (FIELD, "workload.points.source", POINTS_FILE_WORD),
    "--prefill-max-new-token-samples": (FIELD, f"{_CAPS}.prefill_new_token_samples", "int"),
    "--prefill-max-kv-read-token-samples": (FIELD, f"{_CAPS}.prefill_cached_token_samples", "int"),
    "--prefix-max-batch-size-samples": (FIELD, f"{_CAPS}.prefill_batch_size_samples", "int"),
    "--decode-max-kv-read-token-samples": (FIELD, f"{_CAPS}.decode_context_token_samples", "int"),
    "--decode-max-batch-size-samples": (FIELD, f"{_CAPS}.decode_batch_size_samples", "int"),
    "--benchmark-max-batch-size": (FIELD, f"{_CAPS}.decode_max_batch_size", "int"),
    "--benchmark-collect-imbalanced": (FIELD, "workload.imbalanced", "true"),
    "--benchmark-randomize-kda-state": (FIELD, f"{_OPTIONS}.recurrent_state", "random"),
    "--benchmark-hybrid-live-state": (FIELD, f"{_OPTIONS}.recurrent_state", "hybrid_live"),
    # The measurement and the run.
    "--benchmark-warmup-iterations": (FIELD, "measurement.warmup_iterations", "int"),
    "--benchmark-power-window-s": (FIELD, "measurement.power_window_seconds", "float"),
    "--benchmark-timing-source": (FIELD, "measurement.clock", "clock"),
    "--benchmark-timeout": (FIELD, "run.time_budget_seconds", "int"),
    "--benchmark-output-path": (FIELD, "run.output_path", "text"),
    # The granularity names: each has the field of the sample cap that the producer sets from it.
    "--benchmark-prefill-granularity": (FIELD, f"{_CAPS}.prefill_new_token_samples", "granularity"),
    "--benchmark-prefill-kv-read-granularity": (FIELD, f"{_CAPS}.prefill_cached_token_samples", "granularity"),
    "--benchmark-prefill-batch-granularity": (FIELD, f"{_CAPS}.prefill_batch_size_samples", "granularity_exact"),
    "--benchmark-decode-length-granularity": (FIELD, f"{_CAPS}.decode_context_token_samples", "granularity"),
    "--benchmark-decode-batch-granularity": (FIELD, f"{_CAPS}.decode_batch_size_samples", "granularity"),
    # Of the launch.
    "--distributed-executor-backend": (LAUNCH, None, "adapter_constant"),
    "--distributed-timeout-seconds": (LAUNCH, None, "adapter_constant"),
    "--no-enable-log-requests": (LAUNCH, None, "adapter_constant"),
    "--data-parallel-backend": (LAUNCH, None, "adapter_constant"),
    # Held at ``PREFILL_CP``: a cell that gives it another value is refused.
    "--prefill-context-parallel-size": (LAUNCH, None, "adapter_constant"),
    "--dump-config-to": (LAUNCH, None, "launch_file"),
    "--data-parallel-size-local": (LAUNCH, None, "per_node"),
    "--data-parallel-start-rank": (LAUNCH, None, "per_node"),
    "--data-parallel-address": (LAUNCH, None, "per_node"),
    "--data-parallel-rpc-port": (LAUNCH, None, "per_node"),
    "--data-parallel-hybrid-lb": (LAUNCH, None, "per_node"),
    "--nnodes": (LAUNCH, None, "per_node"),
    "--node-rank": (LAUNCH, None, "per_node"),
    "--master-addr": (LAUNCH, None, "per_node"),
    "--master-port": (LAUNCH, None, "per_node"),
    "--headless": (LAUNCH, None, "per_node"),
}

# A variable that is the environment form of a flag: it has the row of the flag.
ENV_FORMS = {
    "DYN_BENCHMARK_MODE": "--benchmark-mode",
    "DYN_BENCHMARK_POINTS_FILE": "--benchmark-points-file",
    "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES": "--prefill-max-new-token-samples",
    "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES": "--prefill-max-kv-read-token-samples",
    "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES": "--prefix-max-batch-size-samples",
    "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES": "--decode-max-kv-read-token-samples",
    "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES": "--decode-max-batch-size-samples",
    "DYN_BENCHMARK_MAX_BATCH_SIZE": "--benchmark-max-batch-size",
    "DYN_BENCHMARK_PREFILL_GRANULARITY": "--benchmark-prefill-granularity",
    "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY": "--benchmark-prefill-kv-read-granularity",
    "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY": "--benchmark-prefill-batch-granularity",
    "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY": "--benchmark-decode-length-granularity",
    "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY": "--benchmark-decode-batch-granularity",
    "DYN_BENCHMARK_COLLECT_IMBALANCED": "--benchmark-collect-imbalanced",
    "DYN_FPM_BENCH_COLLECT_IMBALANCED": "--benchmark-collect-imbalanced",
    "DYN_BENCHMARK_RANDOMIZE_KDA_STATE": "--benchmark-randomize-kda-state",
    "DYN_BENCHMARK_HYBRID_LIVE_STATE": "--benchmark-hybrid-live-state",
    "DYN_BENCHMARK_WARMUP_ITERATIONS": "--benchmark-warmup-iterations",
    "DYN_BENCHMARK_OUTPUT_PATH": "--benchmark-output-path",
    "DYN_FPM_BENCHMARK_OUTPUT_PATH": "--benchmark-output-path",
    "DYN_BENCHMARK_TIMEOUT": "--benchmark-timeout",
    "DYN_BENCHMARK_POWER_WINDOW_S": "--benchmark-power-window-s",
    "DYN_BENCHMARK_TIMING_SOURCE": "--benchmark-timing-source",
}

# An exported variable: a row as in ``FLAGS``. A variable whose value the pod computes is named by its row
# and gives no value: the field keeps what the cell binds, or its default, and ``computed_variables`` names
# the variable. The row of a points file reads nothing of the value and is applied to such a variable too.
VARIABLES: dict[str, tuple[str, str | None, str]] = {
    **{name: FLAGS[flag] for name, flag in ENV_FORMS.items()},
    # The content of the prompts and the cached state.
    "DYN_BENCH_CONTENT_SEED": (FIELD, "content.seed", "text"),
    "DYN_BENCH_PREFILL_CONTENT": (FIELD, "content.source", "content"),
    "DYN_BENCH_POOL_TAG": (FIELD, f"{_OPTIONS}.content_pool_tag", "text"),
    "DYN_BENCH_PREFILL_REAL_SEED": (FIELD, "state.prefill_prefix", "prefix"),
    "DYN_BENCH_KV_WARMUP": (FIELD, "state.decode_context", "state"),
    "DYN_BENCH_KV_WARMUP_DATASET": (FIELD, "content.dataset.uri", "text"),
    "DYN_BENCH_KV_WARMUP_SHA256": (FIELD, "content.dataset.sha256", "text"),
    "DYN_BENCH_KV_WARMUP_CACHE_DIR": (FIELD, "content.dataset.cache_dir", "text"),
    # The measurement and the run.
    "DYN_BENCH_GIANT_KV_REPEATS": (FIELD, "measurement.decode_repeats", "int"),
    "DYN_BENCH_GIANT_KV_THRESHOLD": (FIELD, f"{_OPTIONS}.repeat_threshold_tokens", "int"),
    "DYN_FPM_GC_POLICY": (FIELD, "measurement.gc_policy", "gc"),
    "DYN_FPM_GC_FREEZE_INTERVAL_S": (
        GAP,
        "measurement.gc_policy",
        "a field for the seconds between two freezes; the policy is a word and holds no number",
    ),
    "DYN_FPM_WORKER_ID": (FIELD, "run.label", "text"),
    "DYN_FORWARDPASS_METRIC_PORT": (FIELD, f"{_OPTIONS}.sync_port_base", "int"),
    "FPM_RUN_ID": (FIELD, "run.cell_id", "text"),
    "FPM_NODE_COUNT": (FIELD, "target.layout.nodes", "int"),
    # Of the launch.
    "FPM_NODE_RANK": (LAUNCH, None, "per_node"),
    "FPM_MASTER_ADDR": (LAUNCH, None, "per_node"),
    "HF_HOME": (LAUNCH, None, "infrastructure"),
    "HF_HUB_OFFLINE": (LAUNCH, None, "infrastructure"),
    "NCCL_CUMEM_ENABLE": (LAUNCH, None, "infrastructure"),
    "NCCL_DEBUG": (LAUNCH, None, "infrastructure"),
    "FLASHINFER_CUBIN_DIR": (LAUNCH, None, "infrastructure"),
    "FPM_STAGE": (LAUNCH, None, "infrastructure"),
    "FPM_DATA_PARALLEL_SIZE": (LAUNCH, None, "gate"),
    "FPM_LOCAL_DATA_PARALLEL_SIZE": (LAUNCH, None, "gate"),
    "FPM_BENCHMARK_MODE": (LAUNCH, None, "gate"),
    "FPM_BENCHMARK_OUTPUT_PATH": (LAUNCH, None, "gate"),
    "FPM_WAIT_TIMEOUT_SECONDS": (LAUNCH, None, "gate"),
    "FPM_RESULT_SCHEMA_VERSION": (LAUNCH, None, "gate"),
    "FPM_READINESS_TIMEOUT_SECONDS": (LAUNCH, None, "gate"),
    "FPM_POWER_WINDOW_REQUIRED": (LAUNCH, None, "gate"),
}

# The names of kind ``GAP`` of both tables, in their order.
GAP_NAMES = ("--max-model-len -1", "--block-size", f"{_JSON_FLAG}:*", "DYN_FPM_GC_FREEZE_INTERVAL_S")

# ---------------------------------------------------------------------------------------------------------------
# From a cell to a request
# ---------------------------------------------------------------------------------------------------------------

# The required fields of a request that no flag and no variable of a default cell gives.
CELL_BOUND_FIELDS = (
    "run.plan_sha256",
    "run.attempt_id",
    "target.backend_version",
    "target.model.revision",
    "target.model.has_expert_layers",
    "target.layout.cp",
    "target.layout.moe_tp",
    "target.layout.moe_ep",
)
# What ``request_from_cell`` states where the cell says nothing, because the producer does not run with the
# default of the contract there.
#   measurement.on_point_failure  no flag and no variable states it. The producer goes on after a point it
#                                 could not measure when it made the grid itself, and ends the run when the
#                                 points come from a file: the word goes by the points source.
#   run.time_budget_seconds       the producer's own default, for a cell that has neither
#                                 ``--benchmark-timeout`` nor a variable of that flag.
ON_POINT_FAILURE = {contract.POINTS_GENERATED: "skip", contract.POINTS_MANIFEST: "stop"}
PRODUCER_TIME_BUDGET_SECONDS = 900
_POLICY = "engine.graphs.policy"
_POINTS_TEXT = ("workload.points.manifest", "workload.points.sha256")
_POINTS_SOURCE = "workload.points.source"
_PHASES = "workload.phases"
_EXPERT_FLAG = "--enable-expert-parallel"
_BUDGET_FLAG = "--benchmark-timeout"
_PREFILL_CP_FLAG = "--prefill-context-parallel-size"
_PASS_CONFIG = f"{_JSON_FLAG}:pass_config"
# What a binding may name: a field of a request that is no block, and one key of the options of this backend.
_BINDABLE = {
    name
    for name in contract.REQUEST_FIELDS
    if name != "engine.options" and not any(other.startswith(f"{name}.") for other in contract.REQUEST_FIELDS)
} | {f"{_OPTIONS}.{key}" for key in OPTION_KEYS}


def _same(first: Any, second: Any) -> bool:
    """Equal, and of one type: true is not 1, and 2 is not 2.0."""
    return type(first) is type(second) and first == second


def _is_sizes(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(type(item) is int and item >= 1 for item in value)


class _Applied:
    """The rows of the two tables applied to one cell: the document, and what the cell met on the way."""

    def __init__(self, cell: Mapping[str, Any], bound: Mapping[str, Any]) -> None:
        self.document: dict[str, Any] = {
            "schema": contract.REQUEST_SCHEMA,
            "schema_version": contract.REQUEST_SCHEMA_VERSION,
        }
        self.sources: dict[str, str] = {}
        self.gaps: list[str] = []
        self.left: list[str] = []
        self.used: set[str] = set()
        self.sizes: list[int] | None = None
        self.points_file = False
        # The granularity names of the cell: the name, the field of its cap, its word and its literal value.
        self.granular: list[tuple[str, str, str, str | None]] = []
        if cell["program"][1:] != PROGRAM[1:]:
            raise ValueError(f"program: the rows are those of {' '.join(PROGRAM[1:])}")
        self.put("target.backend", BACKEND, "the constant")
        for name, value in bound.items():
            if name not in _BINDABLE:
                raise ValueError(f"bound: {name} is not a field that a binding can give")
            self.put(name, copy.deepcopy(value), "bound")
        flags = dict(cell["flags"])
        for flag, value in cell["flags"]:
            self.flag(flag, value)
        for flag in cell["appended"]:
            if flag not in FLAGS:
                self.left.append(flag)
            elif FLAGS[flag][0] != LAUNCH:
                raise ValueError(f"{flag}: appended to the command inside the pod, and its row is not of the launch")
            else:
                self.used.add(flag)
        for name, entry in cell["exports"].items():
            self.variable(name, entry["value"])
        self.granularity([*flags, *cell["exports"]])
        if not any(name == _BUDGET_FLAG or ENV_FORMS.get(name) == _BUDGET_FLAG for name in (*flags, *cell["exports"])):
            self.put("run.time_budget_seconds", PRODUCER_TIME_BUDGET_SECONDS, "PRODUCER_TIME_BUDGET_SECONDS")
        source = flat(self.document).get(_POINTS_SOURCE, contract.POINTS_GENERATED)
        if isinstance(source, str) and source in ON_POINT_FAILURE:
            self.put("measurement.on_point_failure", ON_POINT_FAILURE[source], "ON_POINT_FAILURE")
        needed = list(CELL_BOUND_FIELDS)
        if self.sizes is not None:
            needed.append(_POLICY)
        if self.points_file:
            needed.extend(_POINTS_TEXT)
        lacks = [name for name in needed if name not in self.sources]
        if lacks:
            raise ValueError(f"bound: lacks {lacks}")
        if self.sizes is not None:
            if _PHASES not in self.sources:
                raise ValueError(f"{_JSON_FLAG}: the capture sizes go by the phases, and nothing gives {_PHASES}")
            for phase in self.document["workload"]["phases"]:
                key = "prefill_token_sizes" if phase == "prefill" else "decode_batch_sizes"
                self.put(f"engine.graphs.{key}", list(self.sizes), _JSON_FLAG)
        if (_EXPERT_FLAG in flags) != (self.document["target"]["layout"]["moe_ep"] != 1):
            raise ValueError(f"{_EXPERT_FLAG}: stands exactly when the bound target.layout.moe_ep is above 1")

    def put(self, field: str, value: Any, source: str) -> None:
        """Give ``field`` its value; a second source of a field must give the same one."""
        *blocks, key = field.split(".")
        node = self.document
        for block in blocks:
            node = node.setdefault(block, {})
        if field in self.sources and not _same(node[key], value):
            raise ValueError(f"{field}: {self.sources[field]} and {source} do not agree")
        node[key] = value
        self.sources.setdefault(field, source)

    def flag(self, flag: str, value: str | None) -> None:
        valued = f"{flag} {value}"
        key = valued if valued in FLAGS else flag
        if key not in FLAGS:
            self.left.append(flag)
            return
        kind, field, word = FLAGS[key]
        self.used.add(key)
        if kind == GAP:
            self.gaps.append(key)
        if flag == _PREFILL_CP_FLAG and value != PREFILL_CP:
            raise ValueError(f"{flag}: its value is not PREFILL_CP")
        if kind != FIELD or field is None:
            return
        if value is not None and any(mark in value for mark in PLACEHOLDERS):
            raise ValueError(f"{flag}: its value holds a word that the pod replaces")
        if word in CONSTANTS or word == "held":
            if value is not None:
                raise ValueError(f"{flag}: takes no value, and a word that is no flag follows it")
            if word in CONSTANTS:
                self.put(field, CONSTANTS[word], flag)
        elif value is None:
            raise ValueError(f"{flag}: stands without a value")
        elif word == POINTS_FILE_WORD:
            self.points_file = True
            self.put(field, contract.POINTS_MANIFEST, flag)
        elif word == "json":
            self.json(flag, value)
        elif word in GRANULARITY_WORDS:
            self.granular.append((flag, field, word, value))
        else:
            self.put(field, VALUE_READERS[word](flag, value), flag)

    def json(self, flag: str, value: str) -> None:
        try:
            config = json.loads(value)
        except ValueError:
            raise ValueError(f"{flag}: its value is not JSON") from None
        if not isinstance(config, dict):
            raise ValueError(f"{flag}: its value is not a JSON object")
        sizes = config.get("cudagraph_capture_sizes")
        for key, item in config.items():
            name = f"{flag}:{key}"
            kind, field, word = FLAGS.get(name, (GAP, None, ""))
            if word == "largest_size" and not (_is_sizes(sizes) and _same(item, max(sizes))):
                kind = GAP
            # The two JSON texts are compared, in which false is not 0.
            if name == _PASS_CONFIG and json.dumps(item) == json.dumps(NO_FUSION):
                self.used.add(name)
                continue
            if kind != FIELD or field is None:
                self.used.add(f"{flag}:*")
                self.gaps.append(name)
                continue
            self.used.add(name)
            if word == "capture_sizes":
                if not _is_sizes(item):
                    raise ValueError(f"{name}: not a list of whole numbers of 1 or more")
                self.sizes = item
            elif word == "text":
                if not isinstance(item, str):
                    raise ValueError(f"{name}: not a text")
                self.put(field, item, name)

    def variable(self, name: str, value: str | None) -> None:
        if name not in VARIABLES:
            self.left.append(name)
            return
        kind, field, word = VARIABLES[name]
        if kind == GAP:
            self.gaps.append(name)
        if kind != FIELD or field is None:
            self.used.add(name)
            return
        if word == POINTS_FILE_WORD:
            # The row reads nothing of the value, so it holds for a value that the pod computes too.
            self.used.add(name)
            self.points_file = True
            self.put(field, contract.POINTS_MANIFEST, name)
            return
        if word in GRANULARITY_WORDS:
            self.granular.append((name, field, word, value))
        if value is None:
            return
        self.used.add(name)
        if word in CONSTANTS:
            constant = CONSTANTS[word]
            if _switch(name, value):
                self.put(field, constant, name)
            elif isinstance(constant, bool):
                self.put(field, not constant, name)
        elif word not in GRANULARITY_WORDS:
            self.put(field, VALUE_READERS[word](name, value), name)

    def granularity(self, names: Sequence[str]) -> None:
        """Give each granularity name its cap, as ``GRANULARITY_WORDS`` says; ``names`` are the names of the cell."""
        if self.points_file:
            return
        rows = {**FLAGS, **VARIABLES}
        caps = {
            rows[name][1]: name
            for name in names
            if name in rows and rows[name][0] == FIELD and rows[name][2] not in GRANULARITY_WORDS
        }
        for name, field, word, value in self.granular:
            cap = None if value is None else _granularity(name, word, value)
            if field in caps:
                raise ValueError(f"{name}: stands beside {caps[field]}, its sample cap")
            if cap is not None:
                self.put(field, cap, name)


def request_from_cell(cell: Mapping[str, Any], bound: Mapping[str, Any]) -> tuple[dict[str, Any], list[str], list[str]]:
    """The request document that a cell and a binding give, the gaps the cell meets, and the names without a row.

    ``cell`` is what ``read_cell`` returns. ``bound`` maps a request field (a dotted path below the document,
    such as ``run.attempt_id``, or one key under ``engine.options.vllm``) to its value. It must give every
    name of ``CELL_BOUND_FIELDS`` that no row of the cell gives, ``engine.graphs.policy`` where
    ``--compilation-config`` carries capture sizes and ``--enforce-eager`` is absent, and
    ``workload.points.manifest`` and ``workload.points.sha256`` where the cell names a points file. It may
    give any other field too; a field that a row of the cell also gives must then hold the same value.

    Returns ``(document, gaps, left)``. ``document`` holds the schema lines, ``target.backend``, the fields
    that the binding and the rows give, ``measurement.on_point_failure`` by ``ON_POINT_FAILURE`` and, for a
    cell that states no time budget, ``run.time_budget_seconds`` of ``PRODUCER_TIME_BUDGET_SECONDS``; it
    holds no default of the contract and is not checked here (``contract.read_request`` does that). ``gaps``
    lists the names of kind ``GAP`` that the cell meets, in the order of the engine line and then of the
    exports: the name of a row, or ``--compilation-config:<key>`` for a key of the JSON without a row.
    ``left`` lists the flags and the exported names that have no row.

    Every flag of the engine line, every appended flag and every exported name is looked up once. A variable
    whose value the pod computes is named by its row and gives no value; ``computed_variables`` names those
    of a ``FIELD`` row.

    Raises ``ValueError``, which names the flag, the variable or the field and never a value, for: a program
    other than ``dynamo.vllm``; a binding of a name that is no bindable field; ``bound: lacks [...]``; two
    sources of one field that do not agree, the two rules above among them; a flag of a ``FIELD`` row
    without the value its translation reads, or with a value where it takes none; a value that its
    translation cannot read (not a number, not a word of its table, not JSON, not a list of sizes); a value
    of a ``FIELD`` flag that holds a word of ``PLACEHOLDERS``; ``--prefill-context-parallel-size`` with
    another value than ``PREFILL_CP``; in a cell without a points file, a granularity name whose value is
    outside 1 to 1024 or that stands beside the flag or the variable of the sample cap it sets; an appended
    flag whose row is not of kind ``LAUNCH``; capture sizes where nothing gives the phases; and
    ``--enable-expert-parallel`` that does not stand exactly when the bound ``target.layout.moe_ep`` is above
    1.
    """
    applied = _Applied(cell, bound)
    return applied.document, applied.gaps, applied.left


def rows_met(cell: Mapping[str, Any], bound: Mapping[str, Any]) -> set[str]:
    """The names of the rows that ``request_from_cell`` applies to a cell.

    A ``FIELD`` row of a variable is met only where the cell gives the variable a literal value, but for the
    row of a points file, which reads nothing of the value.
    """
    return _Applied(cell, bound).used


def computed_variables(cell: Mapping[str, Any]) -> list[str]:
    """The variables of a ``FIELD`` row that a cell exports without a literal value, in the order of its exports.

    ``cell`` is what ``read_cell`` returns. The row of such a variable reads the value, so it gives nothing:
    the pod sets the variable, and the request of the cell says nothing of its field. The variable of a
    points file is not among them, because its row reads nothing of the value.
    """
    computed = [name for name, entry in cell["exports"].items() if entry["value"] is None and name in VARIABLES]
    return [name for name in computed if VARIABLES[name][0] == FIELD and VARIABLES[name][2] != POINTS_FILE_WORD]


# The seconds that the gate waits beyond the time budget of a run, and the seconds it waits for a cell
# without ``--benchmark-timeout``, as ``_benchmark_wait_timeout_seconds`` of
# ``aisim/generator/builders/fpm_builder.py`` has them.
WAIT_MARGIN_SECONDS = 600
WAIT_WITHOUT_BUDGET_SECONDS = 7800
# The copies that ``held_copies`` holds.
HELD_COPIES = (
    "FPM_BENCHMARK_MODE",
    "FPM_BENCHMARK_OUTPUT_PATH",
    "FPM_DATA_PARALLEL_SIZE",
    "FPM_LOCAL_DATA_PARALLEL_SIZE",
    "FPM_WAIT_TIMEOUT_SECONDS",
    "FPM_POWER_WINDOW_REQUIRED",
)


def held_copies(cell: Mapping[str, Any], request: Mapping[str, Any]) -> list[str]:
    """The names of the gate's copies in a cell that do not say what the request says, in the order of ``HELD_COPIES``.

    ``cell`` is what ``read_cell`` returns and ``request`` what ``contract.read_request`` returns for the
    document of that cell. ``FPM_BENCHMARK_MODE`` is the producer's word for the phases,
    ``FPM_BENCHMARK_OUTPUT_PATH`` the output path, ``FPM_DATA_PARALLEL_SIZE`` the ``dp`` of the layout and
    ``FPM_LOCAL_DATA_PARALLEL_SIZE`` the ``dp`` over the nodes, and 1 where ``dp`` is 1; each is held where
    the cell exports it. ``FPM_WAIT_TIMEOUT_SECONDS`` is the time budget plus ``WAIT_MARGIN_SECONDS`` in a
    cell with ``--benchmark-timeout``, which must export it, and ``WAIT_WITHOUT_BUDGET_SECONDS`` where a
    cell without the flag exports it. ``FPM_POWER_WINDOW_REQUIRED`` is ``1``, the one value that
    ``runtime/preflight.py`` reads as set, exactly when the request has a power window. A copy whose value
    the pod computes cannot be held and is named. Raises nothing for a cell and a request of those two
    functions.
    """
    exports = {name: entry["value"] for name, entry in cell["exports"].items()}
    run, layout = request["run"], request["target"]["layout"]
    wait, flagged = "FPM_WAIT_TIMEOUT_SECONDS", _BUDGET_FLAG in dict(cell["flags"])
    seconds = run["time_budget_seconds"] + WAIT_MARGIN_SECONDS if flagged else WAIT_WITHOUT_BUDGET_SECONDS
    expected = {
        "FPM_BENCHMARK_MODE": [word for word, phases in PHASE_WORDS.items() if phases == request["workload"]["phases"]],
        "FPM_BENCHMARK_OUTPUT_PATH": [run["output_path"]],
        "FPM_DATA_PARALLEL_SIZE": [str(layout["dp"])],
        "FPM_LOCAL_DATA_PARALLEL_SIZE": [str(max(1, layout["dp"] // layout["nodes"]))],
        wait: [str(seconds)],
    }
    wrong = [
        name
        for name, values in expected.items()
        if exports.get(name) not in values and (name in exports or (flagged and name == wait))
    ]
    power, required = "FPM_POWER_WINDOW_REQUIRED", request["measurement"]["power_window_seconds"] is not None
    if (power in exports and exports[power] is None) or (exports.get(power) == "1") != required:
        wrong.append(power)
    return wrong


def flat(document: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """The leaves of a document by their dotted paths; a mapping is followed and anything else is a leaf."""
    leaves: dict[str, Any] = {}
    for key, value in document.items():
        if isinstance(value, dict):
            leaves.update(flat(value, f"{prefix}{key}."))
        else:
            leaves[f"{prefix}{key}"] = value
    return leaves


# ---------------------------------------------------------------------------------------------------------------
# The stored cells
# ---------------------------------------------------------------------------------------------------------------

# The stored cell of the Generator's own tests, and the stored cell of a default collection.
STORED_CELLS = {
    "generator": AISIM_ROOT / "tests/golden/generator/fpm/vllm/0.20.1/single-node.yaml",
    "collection": AISIM_ROOT / "tests/unit/collector/fixtures/vllm_collection_cell.yaml",
}
_SCHEMA_LINES = {"schema": contract.REQUEST_SCHEMA, "schema_version": contract.REQUEST_SCHEMA_VERSION}
# What no cell says, with FAKE values: the digest and the attempt of the run, the version of the engine, the
# checkpoint as it is stored, and a layout without expert layers.
_BOUND = {
    "run.plan_sha256": "fa" * 32,
    "run.attempt_id": "fake-attempt",
    "target.backend_version": "0.0.0+fake",
    "target.model.revision": None,
    "target.model.has_expert_layers": False,
    "target.layout.cp": 1,
    "target.layout.moe_tp": 1,
    "target.layout.moe_ep": 1,
}
# The binding of each stored cell.
STORED_BOUND = {
    # The command of this cell has no ``--kv-cache-dtype``, and a request must name one: the binding gives
    # the word that leaves the choice to the engine.
    "generator": {**_BOUND, "engine.kv_cache_dtype": "auto"},
    # The model of this cell has expert layers, spread over its two ranks, and the collector chose the
    # capture sizes of its command.
    "collection": {
        **_BOUND,
        "target.model.has_expert_layers": True,
        "target.layout.moe_ep": 2,
        _POLICY: contract.GRAPHS_EXPLICIT,
    },
}
# The names of kind ``GAP`` that each stored cell meets, in the order ``request_from_cell`` gives them.
PINNED_GAPS = {
    "generator": ("--block-size", f"{_JSON_FLAG}:max_capture_size", f"{_JSON_FLAG}:compile_sizes"),
    "collection": ("--max-model-len -1",),
}
_RESULT_FILE = "/results/benchmark.json"
# The capture sizes in the command of the stored collection cell: 1, 2 and 4, then every 8th size up to 256,
# every 16th up to 512 and every 32nd up to 2048.
_COLLECTION_SIZES = [1, 2, 4, *range(8, 257, 8), *range(272, 513, 16), *range(544, 2049, 32)]
# The request of each stored cell: every leaf of the document that the cell and its binding give.
STORED_FIELDS = {
    "generator": {
        **_SCHEMA_LINES,
        **STORED_BOUND["generator"],
        "run.cell_id": "glm52-fpm-a3-example",
        "run.output_path": _RESULT_FILE,
        # The command of this cell has no ``--benchmark-timeout``: the producer's own default.
        "run.time_budget_seconds": 900,
        "target.backend": BACKEND,
        "target.model.path": "/workspace/model_cache/GLM-5",
        "target.model.served_name": "glm52-fpm",
        "target.layout.tp": 4,
        "target.layout.pp": 1,
        "target.layout.dp": 1,
        "target.layout.nodes": 1,
        "engine.limits.context_length": 2780,
        "engine.limits.max_num_seqs": 512,
        "engine.limits.max_num_batched_tokens": 3072,
        f"{_OPTIONS}.trust_remote_code": True,
        f"{_OPTIONS}.scheduler_cls": "fpm.scheduler.InstrumentedScheduler",
        f"{_OPTIONS}.cudagraph_mode": "FULL",
        _PHASES: ["prefill", "decode"],
        "measurement.on_point_failure": "skip",
    },
    "collection": {
        **_SCHEMA_LINES,
        **STORED_BOUND["collection"],
        "run.cell_id": "fpm-1c424a0fb2938c1f",
        "run.output_path": _RESULT_FILE,
        "run.time_budget_seconds": 10800,
        "target.backend": BACKEND,
        "target.model.path": "example-org/fake-moe-model",
        "target.model.served_name": "example-org/fake-moe-model",
        "target.layout.tp": 1,
        "target.layout.pp": 1,
        "target.layout.dp": 2,
        "target.layout.nodes": 1,
        "engine.kv_cache_dtype": "bfloat16",
        "engine.limits.max_num_batched_tokens": 8192,
        "engine.graphs.prefill_token_sizes": _COLLECTION_SIZES,
        f"{_OPTIONS}.async_scheduling": False,
        f"{_OPTIONS}.worker_cls": "fpm_memory_worker.FpmExecutionWorker",
        f"{_OPTIONS}.scheduler_cls": "fpm_memory_scheduler.FpmExecutionInstrumentedScheduler",
        _PHASES: ["prefill"],
        f"{_CAPS}.prefill_new_token_samples": 199,
        f"{_CAPS}.prefill_cached_token_samples": 29,
        # The plan of a model with expert layers exports dataset text for the cell.
        "content.source": "dataset_text",
        # The cell exports ``on`` for both switches, which the producer does not read alike.
        "state.prefill_prefix": "real",
        "state.decode_context": "auto",
        "measurement.warmup_iterations": 5,
        "measurement.power_window_seconds": 2.0,
        "measurement.on_point_failure": "skip",
    },
}


def stored_texts(name: str) -> dict[str, str]:
    """The files of a stored cell by their names, as ``read_cell`` takes them."""
    return yaml.safe_load(STORED_CELLS[name].read_bytes().decode("utf-8"))


@pytest.mark.parametrize("name", list(STORED_CELLS))
def test_the_stored_cells_give_a_request_and_leave_nothing_over(name: str) -> None:
    texts = stored_texts(name)
    cell = read_cell(texts)
    assert cell["program"] == PROGRAM
    # The pod specification of a stored cell gives its container no variable: every name that the engine is
    # given stands in a shell file.
    assert pod_env(texts[POD_FILE]) == []
    document, gaps, left = request_from_cell(cell, STORED_BOUND[name])
    assert left == []
    assert tuple(gaps) == PINNED_GAPS[name]
    # Each stored cell exports two variables of a ``FIELD`` row without a literal value, so its request says
    # nothing of the folder of the dataset cache and of the label.
    assert computed_variables(cell) == ["DYN_BENCH_KV_WARMUP_CACHE_DIR", "DYN_FPM_WORKER_ID"]
    assert flat(document) == STORED_FIELDS[name]
    request = contract.read_request(document)
    assert contract.request_refusals(OPTIONS_TABLE, request) == []
    assert held_copies(cell, request) == []


# ---------------------------------------------------------------------------------------------------------------
# Built cells
# ---------------------------------------------------------------------------------------------------------------

_PROGRAM_TEXT = " ".join(PROGRAM)
_RUN_LINE = f"exec {_RUN_WORD}"
# The flags on the engine line of every built cell. With the two exports of ``built_cell`` and the binding
# ``_BOUND`` they make a whole request.
_BUILT_FLAGS = {
    "--model": "example-org/fake-model",
    "--served-model-name": "fake-served-name",
    "--tensor-parallel-size": "1",
    "--pipeline-parallel-size": "1",
    "--data-parallel-size": "3",
    "--kv-cache-dtype": "fake-dtype",
    "--benchmark-mode": "decode",
}
# The request of a built cell without further flags, exports and bindings.
BUILT_FIELDS = {
    **_SCHEMA_LINES,
    **_BOUND,
    "run.cell_id": "fake-cell-id",
    "target.backend": BACKEND,
    "target.model.path": "example-org/fake-model",
    "target.model.served_name": "fake-served-name",
    "target.layout.tp": 1,
    "target.layout.pp": 1,
    "target.layout.dp": 3,
    "target.layout.nodes": 1,
    "engine.kv_cache_dtype": "fake-dtype",
    _PHASES: ["decode"],
    "run.time_budget_seconds": 900,
    "measurement.on_point_failure": "skip",
}


def _shell(*lines: str) -> str:
    return "".join(f"{line}\n" for line in lines)


def built_cell(
    flags: str = "",
    exports: Sequence[str] = (),
    without: Sequence[str] = (),
    lines: Sequence[str] = (),
    nodes: int = 1,
) -> dict[str, str]:
    """The texts of a built cell: one file, ``run.sh``, and every value in it is FAKE.

    The engine line holds the flags of ``_BUILT_FLAGS`` but for those that ``without`` names, and then
    ``flags``. Each text of ``exports`` is the rest of one export line, ``lines`` are further lines in front
    of the line that runs the command, and ``nodes`` is the node count that the cell exports.
    """
    words = [f"{flag} {value}" for flag, value in _BUILT_FLAGS.items() if flag not in without]
    return {
        "run.sh": _shell(
            "set -Eeuo pipefail",
            "export FPM_RUN_ID=fake-cell-id",
            f"export FPM_NODE_COUNT={nodes}",
            f"{_ARRAY}=({' '.join([_PROGRAM_TEXT, *words, *([flags] if flags else [])])})",
            *(f"export {export}" for export in exports),
            *lines,
            _RUN_LINE,
        )
    }


def _built(
    name: str,
    flags: str = "",
    exports: Sequence[str] = (),
    without: Sequence[str] = (),
    bound: Mapping[str, Any] | None = None,
    unbound: Sequence[str] = (),
    fields: Mapping[str, Any] | None = None,
    gaps: Sequence[str] = (),
    nowhere: Sequence[str] = (),
    lines: Sequence[str] = (),
    nodes: int = 1,
) -> dict[str, Any]:
    """A built cell with its binding, the fields its request has beyond ``BUILT_FIELDS``, and the gaps it meets."""
    binding = {key: value for key, value in {**_BOUND, **(bound or {})}.items() if key not in unbound}
    return {
        "name": name,
        "texts": built_cell(flags, exports, without, lines, nodes),
        "bound": binding,
        "fields": {**BUILT_FIELDS, **(fields or {})},
        "gaps": list(gaps),
        "nowhere": tuple(nowhere),
    }


_SIZES = '\'{"cudagraph_capture_sizes": [3, 5, 9], "max_cudagraph_capture_size": 9}\''
_POINTS_PATH = "/fake-launch/fake-points.json"
_POINTS = {
    "workload.points.manifest": '{"fake": "points"}\n',
    "workload.points.sha256": contract.sha256_hex(b'{"fake": "points"}\n'),
}
_MANIFEST = {_POINTS_SOURCE: "manifest", "measurement.on_point_failure": "stop", **_POINTS}
_RECURRENT = f"{_OPTIONS}.recurrent_state"
# The flags that the pod of a cell of several nodes appends to the command, as ``fpm_builder.py`` writes them
# for a cell with more than one data-parallel rank.
_NODE_LINES = (
    "if (( FPM_NODE_COUNT > 1 )); then",
    f'  {_ARRAY}+=(--data-parallel-size-local "$FPM_LOCAL_DATA_PARALLEL_SIZE")',
    f'  {_ARRAY}+=(--data-parallel-start-rank "$((FPM_NODE_RANK * FPM_LOCAL_DATA_PARALLEL_SIZE))")',
    f'  {_ARRAY}+=(--data-parallel-address "$FPM_MASTER_ADDR" --data-parallel-rpc-port 31313)',
    f"  {_ARRAY}+=(--data-parallel-hybrid-lb)",
    "fi",
)

# One cell for the rows that the stored cells do not meet. Each states every field of its request.
BUILT_CASES = (
    _built(
        "a revision",
        flags="--revision fake-revision",
        unbound=("target.model.revision",),
        fields={"target.model.revision": "fake-revision"},
    ),
    _built(
        "a pipeline-parallel size above one",
        flags="--pipeline-parallel-size 2",
        without=("--pipeline-parallel-size",),
        fields={"target.layout.pp": 2},
    ),
    # The decode size is the ``cp`` of the request, so no binding gives it; the prefill size is of the launch.
    _built(
        "a context-parallel size",
        flags="--decode-context-parallel-size 2 --prefill-context-parallel-size 1",
        unbound=("target.layout.cp",),
        fields={"target.layout.cp": 2},
    ),
    # A cell of two nodes as the Generator writes it for machines without the fabric of the fused all-reduce.
    _built(
        "two nodes",
        flags=f'--data-parallel-size 4 {_JSON_FLAG} \'{{"pass_config":{{"fuse_allreduce_rms":false}}}}\'',
        without=("--data-parallel-size",),
        lines=_NODE_LINES,
        nodes=2,
        fields={"target.layout.dp": 4, "target.layout.nodes": 2},
    ),
    _built(
        "a pass configuration with other content",
        flags=f'{_JSON_FLAG} \'{{"pass_config": {{"fuse_allreduce_rms": true}}}}\'',
        gaps=(_PASS_CONFIG,),
    ),
    # The number 0 is not the ``false`` of ``NO_FUSION``.
    _built(
        "a pass configuration with 0 for false",
        flags=f'{_JSON_FLAG} \'{{"pass_config": {{"fuse_allreduce_rms": 0}}}}\'',
        gaps=(_PASS_CONFIG,),
    ),
    _built("a memory share", flags="--gpu-memory-utilization 0.75", fields={"engine.memory_fraction": 0.75}),
    _built("the prefix cache off", flags="--no-enable-prefix-caching", fields={"engine.prefix_cache": False}),
    _built("no graphs", flags="--enforce-eager", fields={_POLICY: "disabled"}),
    # One command line, two policies: the sizes of an operator belong to a request with the policy
    # ``engine``, and the sizes that the collector computes to one with ``explicit``.
    _built(
        "capture sizes that the engine takes as they are",
        flags=f"{_JSON_FLAG} {_SIZES}",
        bound={_POLICY: "engine"},
        fields={_POLICY: "engine", "engine.graphs.decode_batch_sizes": [3, 5, 9]},
    ),
    _built(
        "capture sizes that the request names",
        flags=f"{_JSON_FLAG} {_SIZES}",
        bound={_POLICY: "explicit"},
        fields={_POLICY: "explicit", "engine.graphs.decode_batch_sizes": [3, 5, 9]},
    ),
    _built(
        "capture sizes of both phases, the mode by its variable",
        flags=f"{_JSON_FLAG} {_SIZES}",
        exports=("DYN_BENCHMARK_MODE=agg",),
        without=("--benchmark-mode",),
        bound={_POLICY: "explicit"},
        fields={
            _PHASES: ["prefill", "decode"],
            _POLICY: "explicit",
            "engine.graphs.prefill_token_sizes": [3, 5, 9],
            "engine.graphs.decode_batch_sizes": [3, 5, 9],
        },
    ),
    _built(
        "a largest size without its list",
        flags=f"{_JSON_FLAG} '{{\"max_cudagraph_capture_size\": 9}}'",
        gaps=(f"{_JSON_FLAG}:max_cudagraph_capture_size",),
    ),
    _built(
        "a largest size that is not the largest of its list",
        flags=f'{_JSON_FLAG} \'{{"cudagraph_capture_sizes": [3, 5, 9], "max_cudagraph_capture_size": 7}}\'',
        bound={_POLICY: "engine"},
        fields={_POLICY: "engine", "engine.graphs.decode_batch_sizes": [3, 5, 9]},
        gaps=(f"{_JSON_FLAG}:max_cudagraph_capture_size",),
    ),
    # The flag names a file of the launch. The request holds the text of that file and its digest, which
    # are bound, and no word of the path.
    _built(
        "a points file",
        flags=f"--benchmark-points-file {_POINTS_PATH}",
        bound=_POINTS,
        fields=_MANIFEST,
        nowhere=(_POINTS_PATH, "fake-launch", "fake-points"),
    ),
    _built(
        "a points file by its variable",
        exports=(f"DYN_BENCHMARK_POINTS_FILE={_POINTS_PATH}",),
        bound=_POINTS,
        fields=_MANIFEST,
        nowhere=(_POINTS_PATH, "fake-launch", "fake-points"),
    ),
    # The row reads nothing of the value, so a path that the pod computes gives the same request.
    _built(
        "a points file by a variable that the pod computes",
        exports=('DYN_BENCHMARK_POINTS_FILE="$FAKE_POINTS"',),
        bound=_POINTS,
        fields=_MANIFEST,
    ),
    # The request holds the cap as the cell states it; the producer ignores a cap beside a points file.
    _built(
        "a points file beside a cap",
        flags=f"--benchmark-points-file {_POINTS_PATH} --decode-max-batch-size-samples 23",
        bound=_POINTS,
        fields={**_MANIFEST, f"{_CAPS}.decode_batch_size_samples": 23},
    ),
    _built(
        "the other caps",
        flags=(
            "--prefix-max-batch-size-samples 4 --decode-max-kv-read-token-samples 31"
            " --decode-max-batch-size-samples 23 --benchmark-max-batch-size 47"
        ),
        fields={
            f"{_CAPS}.prefill_batch_size_samples": 4,
            f"{_CAPS}.decode_context_token_samples": 31,
            f"{_CAPS}.decode_batch_size_samples": 23,
            f"{_CAPS}.decode_max_batch_size": 47,
        },
    ),
    _built(
        "the caps by their variables",
        exports=(
            "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES=41",
            "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES=11",
            "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES=2",
            "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES=37",
            "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES=19",
            "DYN_BENCHMARK_MAX_BATCH_SIZE=53",
        ),
        fields={
            f"{_CAPS}.prefill_new_token_samples": 41,
            f"{_CAPS}.prefill_cached_token_samples": 11,
            f"{_CAPS}.prefill_batch_size_samples": 2,
            f"{_CAPS}.decode_context_token_samples": 37,
            f"{_CAPS}.decode_batch_size_samples": 19,
            f"{_CAPS}.decode_max_batch_size": 53,
        },
    ),
    _built(
        "imbalanced batches",
        flags="--benchmark-collect-imbalanced",
        exports=("DYN_BENCHMARK_COLLECT_IMBALANCED=on", "DYN_FPM_BENCH_COLLECT_IMBALANCED=TRUE"),
        fields={"workload.imbalanced": True},
    ),
    _built(
        "imbalanced batches switched off",
        exports=("DYN_FPM_BENCH_COLLECT_IMBALANCED=off", "DYN_BENCHMARK_COLLECT_IMBALANCED=false"),
        fields={"workload.imbalanced": False},
    ),
    _built("a random recurrent state", flags="--benchmark-randomize-kda-state", fields={_RECURRENT: "random"}),
    _built(
        "a random recurrent state by its variable",
        exports=("DYN_BENCHMARK_RANDOMIZE_KDA_STATE=1",),
        fields={_RECURRENT: "random"},
    ),
    _built("a live recurrent state", flags="--benchmark-hybrid-live-state", fields={_RECURRENT: "hybrid_live"}),
    _built(
        "a live recurrent state by its variable",
        exports=("DYN_BENCHMARK_HYBRID_LIVE_STATE=yes",),
        fields={_RECURRENT: "hybrid_live"},
    ),
    _built(
        "a recurrent state switched off",
        exports=("DYN_BENCHMARK_RANDOMIZE_KDA_STATE=0", "DYN_BENCHMARK_HYBRID_LIVE_STATE=No"),
    ),
    _built(
        "the clock of the GPU",
        flags="--benchmark-timing-source cuda-event",
        exports=("DYN_BENCHMARK_TIMING_SOURCE=cuda-event",),
        fields={"measurement.clock": "gpu"},
    ),
    _built(
        "the granularity settings",
        flags=(
            "--benchmark-prefill-granularity 6 --benchmark-prefill-kv-read-granularity 7"
            " --benchmark-prefill-batch-granularity 8 --benchmark-decode-length-granularity 9"
            " --benchmark-decode-batch-granularity 5"
        ),
        exports=(
            "DYN_BENCHMARK_PREFILL_GRANULARITY=6",
            "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY=7",
            "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY=8",
            "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY=9",
            "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY=5",
        ),
        fields={
            f"{_CAPS}.prefill_new_token_samples": 6,
            f"{_CAPS}.prefill_cached_token_samples": 7,
            f"{_CAPS}.prefill_batch_size_samples": 8,
            f"{_CAPS}.decode_context_token_samples": 9,
            f"{_CAPS}.decode_batch_size_samples": 5,
        },
    ),
    # A granularity of 1 gives a cap of 2, and of 1 for the batch sizes of a prefill point.
    _built(
        "the granularity settings of 1",
        exports=(
            "DYN_BENCHMARK_PREFILL_GRANULARITY=1",
            "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY=1",
            "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY=1",
            "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY=1",
            "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY=1",
        ),
        fields={
            f"{_CAPS}.prefill_new_token_samples": 2,
            f"{_CAPS}.prefill_cached_token_samples": 2,
            f"{_CAPS}.prefill_batch_size_samples": 1,
            f"{_CAPS}.decode_context_token_samples": 2,
            f"{_CAPS}.decode_batch_size_samples": 2,
        },
    ),
    # The producer does nothing with a granularity name beside a points file, whatever number it holds and
    # beside its cap too: the request is that of the cell without the three names.
    _built(
        "a points file beside the granularity settings",
        flags=(
            f"--benchmark-points-file {_POINTS_PATH} --decode-max-batch-size-samples 23"
            " --benchmark-decode-batch-granularity 5 --benchmark-prefill-granularity 6"
        ),
        exports=("DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY=2048",),
        bound=_POINTS,
        fields={**_MANIFEST, f"{_CAPS}.decode_batch_size_samples": 23},
    ),
    _built(
        "the run by its variables",
        exports=(
            "DYN_BENCHMARK_WARMUP_ITERATIONS=7",
            "DYN_BENCHMARK_OUTPUT_PATH=/fake-results/fake-benchmark.json",
            "DYN_BENCHMARK_TIMEOUT=4321",
            "DYN_BENCHMARK_POWER_WINDOW_S=1.5",
            "DYN_FPM_WORKER_ID=fake-label",
            "HF_HUB_OFFLINE=1",
        ),
        fields={
            "measurement.warmup_iterations": 7,
            "run.output_path": "/fake-results/fake-benchmark.json",
            "run.time_budget_seconds": 4321,
            "measurement.power_window_seconds": 1.5,
            "run.label": "fake-label",
        },
    ),
    _built(
        "the content of a dataset",
        exports=(
            "DYN_BENCH_CONTENT_SEED=71",
            "DYN_BENCH_PREFILL_CONTENT=sharegpt_chain",
            "DYN_BENCH_POOL_TAG=fake-pool-tag",
            "DYN_BENCH_KV_WARMUP_DATASET=fake://example/fake-dataset.jsonl",
            f"DYN_BENCH_KV_WARMUP_SHA256={'5a' * 32}",
            "DYN_BENCH_KV_WARMUP_CACHE_DIR=/fake-cache",
        ),
        fields={
            "content.seed": "71",
            "content.source": "dataset_text",
            f"{_OPTIONS}.content_pool_tag": "fake-pool-tag",
            "content.dataset.uri": "fake://example/fake-dataset.jsonl",
            "content.dataset.sha256": "5a" * 32,
            "content.dataset.cache_dir": "/fake-cache",
        },
    ),
    _built(
        "the content of the other dataset word",
        exports=("DYN_BENCH_PREFILL_CONTENT=sharegpt",),
        fields={"content.source": "dataset_text"},
    ),
    _built(
        "the content of seeded ids",
        exports=("DYN_BENCH_PREFILL_CONTENT=random",),
        fields={"content.source": "seeded_token_ids"},
    ),
    # Every word of the two switches of the cached state, each pair with two different results.
    *(
        _built(
            f"the cached state by the words {prefix} and {context}",
            exports=(f"DYN_BENCH_PREFILL_REAL_SEED={prefix}", f"DYN_BENCH_KV_WARMUP={context}"),
            fields={"state.prefill_prefix": asked_prefix, "state.decode_context": asked_context},
        )
        for prefix, asked_prefix, context, asked_context in (
            ("on", "real", "off", "synthetic"),
            ("1", "real", "auto", "auto"),
            ("true", "real", "0", "synthetic"),
            ("auto", "auto", "false", "synthetic"),
            ("off", "synthetic", "1", "auto"),
            ("0", "synthetic", "true", "auto"),
            ("false", "synthetic", "on", "auto"),
        )
    ),
    _built(
        "repeats of a long context",
        exports=("DYN_BENCH_GIANT_KV_REPEATS=3", "DYN_BENCH_GIANT_KV_THRESHOLD=54321"),
        fields={"measurement.decode_repeats": 3, f"{_OPTIONS}.repeat_threshold_tokens": 54321},
    ),
    _built(
        "the freeze policy and its interval",
        exports=("DYN_FPM_GC_POLICY=Freeze", "DYN_FPM_GC_FREEZE_INTERVAL_S=45"),
        fields={"measurement.gc_policy": "freeze"},
        gaps=("DYN_FPM_GC_FREEZE_INTERVAL_S",),
    ),
    _built(
        "the default policy of the garbage collection",
        exports=("DYN_FPM_GC_POLICY=default",),
        fields={"measurement.gc_policy": "default"},
    ),
    _built(
        "the port of the ranks",
        exports=("DYN_FORWARDPASS_METRIC_PORT=41414",),
        fields={f"{_OPTIONS}.sync_port_base": 41414},
    ),
)


@pytest.mark.parametrize("case", BUILT_CASES, ids=[case["name"] for case in BUILT_CASES])
def test_a_built_cell_for_each_flag_the_stored_cells_lack(case: dict[str, Any]) -> None:
    document, gaps, left = request_from_cell(read_cell(case["texts"]), case["bound"])
    assert left == []
    assert gaps == case["gaps"]
    assert flat(document) == case["fields"]
    assert contract.request_refusals(OPTIONS_TABLE, contract.read_request(document)) == []
    for word in case["nowhere"]:
        assert word not in json.dumps(document)


def test_the_two_dataset_words_of_a_cell_give_one_request() -> None:
    # The gap that ``DATASET_WORDS_WITH_ONE_SOURCE`` names, on the side of the cell: the two cells differ in
    # the word alone, and their requests in nothing. An adapter that gives the word a place changes this test.
    made = [
        request_from_cell(read_cell(built_cell(exports=(f"DYN_BENCH_PREFILL_CONTENT={word}",))), _BOUND)[0]
        for word in DATASET_WORDS_WITH_ONE_SOURCE
    ]
    assert made[0] == made[1] and made[0]["content"]["source"] == "dataset_text"


def test_every_row_is_used_by_a_stored_or_a_built_cell() -> None:
    met: set[str] = set()
    for name in STORED_CELLS:
        met |= rows_met(read_cell(stored_texts(name)), STORED_BOUND[name])
    stored = set(met)
    for case in BUILT_CASES:
        met |= rows_met(read_cell(case["texts"]), case["bound"])
    assert sorted(set(FLAGS) - met) == []
    assert sorted(set(VARIABLES) - met) == []
    assert met <= set(FLAGS) | set(VARIABLES)
    # The stored cells alone leave rows out, which is what the built cells are for.
    assert stored < met


def test_a_name_outside_the_tables_is_left_over() -> None:
    texts = built_cell(
        "--fake-flag fake-value --fake-switch",
        exports=("FAKE_VARIABLE=1", 'FAKE_COMPUTED="$FAKE_VARIABLE"'),
        lines=(f'{_ARRAY}+=(--fake-appended "$FAKE_VARIABLE")',),
    )
    document, gaps, left = request_from_cell(read_cell(texts), _BOUND)
    assert left == ["--fake-flag", "--fake-switch", "--fake-appended", "FAKE_VARIABLE", "FAKE_COMPUTED"]
    assert gaps == []
    assert flat(document) == BUILT_FIELDS


# ---------------------------------------------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------------------------------------------


def test_every_retired_name_has_a_row() -> None:
    assert [name for name in contract.RETIRED_ENV_NAMES if name not in VARIABLES] == []
    # A variable that is the other form of a flag has the row of the flag.
    assert {name: VARIABLES[name] for name in ENV_FORMS} == {name: FLAGS[flag] for name, flag in ENV_FORMS.items()}


def test_the_gaps_are_the_listed_ones() -> None:
    rows = {**FLAGS, **VARIABLES}
    assert tuple(name for name, row in rows.items() if row[0] == GAP) == GAP_NAMES


def test_the_rows_are_well_formed() -> None:
    assert sorted(set(FLAGS) & set(VARIABLES)) == []
    option_fields = {f"{_OPTIONS}.{key}" for key in OPTION_KEYS}
    for table in (FLAGS, VARIABLES):
        for name, (kind, field, word) in table.items():
            assert kind in KINDS, name
            if kind == FIELD:
                assert field in contract.REQUEST_FIELDS or field in option_fields, name
                assert word in TRANSLATIONS, name
            elif kind == LAUNCH:
                assert field is None and word in LAUNCH_WORDS, name
            else:
                assert (field is None or field in contract.REQUEST_FIELDS) and word, name
    for name, (kind, _field, word) in FLAGS.items():
        # The row of one value stands beside the row of its flag, and the row of a key under a JSON flag.
        assert name.split(" ")[0].split(":")[0] in FLAGS, name
        if ":" in name and kind == FIELD:
            assert FLAGS[name.split(":")[0]][2] == "json", name
            assert word in ("text", "capture_sizes", "largest_size"), name
        else:
            assert word not in ("capture_sizes", "largest_size"), name
    for name, (kind, _field, word) in VARIABLES.items():
        assert _NAME.fullmatch(name), name
        assert kind != FIELD or word not in FLAG_ONLY_WORDS, name
    assert len(set(TRANSLATIONS)) == len(TRANSLATIONS)


# ---------------------------------------------------------------------------------------------------------------
# What is bound, and what a cell must not say twice
# ---------------------------------------------------------------------------------------------------------------


def test_the_binding_is_exactly_what_a_cell_lacks() -> None:
    assert tuple(_BOUND) == CELL_BOUND_FIELDS
    cell = read_cell(built_cell())
    whole, _gaps, _left = request_from_cell(cell, _BOUND)
    for name in CELL_BOUND_FIELDS:
        bound = {key: value for key, value in _BOUND.items() if key != name}
        with pytest.raises(ValueError, match=rf"^bound: lacks \['{re.escape(name)}'\]$"):
            request_from_cell(cell, bound)
        # The field is one that the reader of the contract asks for.
        lacking = copy.deepcopy(whole)
        *blocks, key = name.split(".")
        node = lacking
        for block in blocks:
            node = node[block]
        del node[key]
        with pytest.raises(ValueError, match=rf"^request\.{re.escape(name)}: is required"):
            contract.read_request(lacking)
    # A cell with capture sizes needs the policy, and a cell with a points file its text and the digest.
    sizes = read_cell(built_cell(f"{_JSON_FLAG} {_SIZES}"))
    with pytest.raises(ValueError, match=rf"^bound: lacks \['{re.escape(_POLICY)}'\]$"):
        request_from_cell(sizes, _BOUND)
    eager = read_cell(built_cell(f"{_JSON_FLAG} {_SIZES} --enforce-eager"))
    assert flat(request_from_cell(eager, _BOUND)[0])[_POLICY] == "disabled"
    for points in (
        built_cell(f"--benchmark-points-file {_POINTS_PATH}"),
        built_cell(exports=('DYN_BENCHMARK_POINTS_FILE="$FAKE_POINTS"',)),
    ):
        with pytest.raises(
            ValueError, match=r"^bound: lacks \['workload\.points\.manifest', 'workload\.points\.sha256'\]$"
        ):
            request_from_cell(read_cell(points), _BOUND)
        assert computed_variables(read_cell(points)) == []
    # A field that a row gives may be bound to what the row gives, and to nothing else.
    assert request_from_cell(cell, {**_BOUND, "target.layout.dp": 3})[0] == whole
    with pytest.raises(ValueError, match=r"^target\.layout\.dp: bound and --data-parallel-size do not agree$"):
        request_from_cell(cell, {**_BOUND, "target.layout.dp": 2})
    # A field with a default that the cell does not state may be bound; a block and a made-up name may not.
    assert flat(request_from_cell(cell, {**_BOUND, "content.seed": "71"})[0])["content.seed"] == "71"
    for name in ("engine.options", "target.layout", "fake.field"):
        with pytest.raises(ValueError, match=rf"^bound: {re.escape(name)} is not a field that a binding can give$"):
            request_from_cell(cell, {**_BOUND, name: {}})
    # What the producer does for a cell that says nothing is not for a binding to change.
    for name, value, rule in (
        ("measurement.on_point_failure", "stop", "ON_POINT_FAILURE"),
        ("run.time_budget_seconds", 4321, "PRODUCER_TIME_BUDGET_SECONDS"),
    ):
        with pytest.raises(ValueError, match=rf"^{re.escape(name)}: bound and {rule} do not agree$"):
            request_from_cell(cell, {**_BOUND, name: value})
    # A time budget that the pod computes is not the producer's default: the request says nothing of it.
    computed = read_cell(built_cell(exports=('DYN_BENCHMARK_TIMEOUT="$FAKE_BUDGET"',)))
    assert computed_variables(computed) == ["DYN_BENCHMARK_TIMEOUT"]
    assert "run.time_budget_seconds" not in flat(request_from_cell(computed, _BOUND)[0])


# A cell that the rows cannot apply: the cell, its binding beyond ``_BOUND``, and the refusal.
_NOT_APPLIED = (
    (
        "a flag and its variable that differ",
        built_cell("--benchmark-warmup-iterations 7", exports=("DYN_BENCHMARK_WARMUP_ITERATIONS=8",)),
        {},
        r"^measurement\.warmup_iterations: --benchmark-warmup-iterations and DYN_BENCHMARK_WARMUP_ITERATIONS do not",
    ),
    (
        "two variables of one field that differ",
        built_cell(exports=("DYN_BENCHMARK_COLLECT_IMBALANCED=1", "DYN_FPM_BENCH_COLLECT_IMBALANCED=0")),
        {},
        r"^workload\.imbalanced: DYN_BENCHMARK_COLLECT_IMBALANCED and DYN_FPM_BENCH_COLLECT_IMBALANCED do not agree$",
    ),
    (
        "two recurrent states",
        built_cell("--benchmark-randomize-kda-state --benchmark-hybrid-live-state"),
        {},
        r"recurrent_state: --benchmark-randomize-kda-state and --benchmark-hybrid-live-state do not agree$",
    ),
    (
        "a whole number where the row reads a number with a fraction",
        built_cell("--benchmark-power-window-s 2.0"),
        {"measurement.power_window_seconds": 2},
        r"^measurement\.power_window_seconds: bound and --benchmark-power-window-s do not agree$",
    ),
    (
        "expert parallelism without bound expert ranks",
        built_cell(_EXPERT_FLAG),
        {},
        r"^--enable-expert-parallel: stands exactly when the bound target\.layout\.moe_ep is above 1$",
    ),
    (
        "bound expert ranks without expert parallelism",
        built_cell(),
        {"target.layout.moe_ep": 3},
        r"^--enable-expert-parallel: stands exactly when the bound target\.layout\.moe_ep is above 1$",
    ),
    ("a switch with a value", built_cell("--enforce-eager fake"), {}, r"^--enforce-eager: takes no value"),
    ("a flag without its value", built_cell("--max-num-seqs"), {}, r"^--max-num-seqs: stands without a value$"),
    ("a count that is no number", built_cell("--max-num-seqs fake"), {}, r"^--max-num-seqs: .* not a whole number$"),
    ("a count with a fraction", built_cell(exports=("DYN_BENCHMARK_TIMEOUT=1.5",)), {}, r"not a whole number$"),
    ("a share that is no number", built_cell("--gpu-memory-utilization fake"), {}, r"its value is not a number$"),
    ("a share that is not finite", built_cell("--gpu-memory-utilization nan"), {}, r"is not a finite number$"),
    (
        "a mode outside its words",
        built_cell("--benchmark-mode both", without=("--benchmark-mode",)),
        {},
        r"^--benchmark-mode: its value is not a word of PHASE_WORDS$",
    ),
    (
        "a clock outside its words",
        built_cell("--benchmark-timing-source wall"),
        {},
        r"^--benchmark-timing-source: its value is not a word of CLOCK_WORDS$",
    ),
    (
        "a content outside its words",
        built_cell(exports=("DYN_BENCH_PREFILL_CONTENT=fake-content",)),
        {},
        r"^DYN_BENCH_PREFILL_CONTENT: its value is not a word of CONTENT_WORDS$",
    ),
    (
        "a prefix switch outside its words",
        built_cell(exports=("DYN_BENCH_PREFILL_REAL_SEED=fake-word",)),
        {},
        r"^DYN_BENCH_PREFILL_REAL_SEED: its value is not a word of PREFIX_SWITCH_WORDS$",
    ),
    (
        "a state outside its words",
        built_cell(exports=("DYN_BENCH_KV_WARMUP=OFF",)),
        {},
        r"^DYN_BENCH_KV_WARMUP: its value is not a word of STATE_SWITCH_WORDS$",
    ),
    (
        "a policy outside its words",
        built_cell(exports=("DYN_FPM_GC_POLICY=off",)),
        {},
        r"^DYN_FPM_GC_POLICY: its value is not a word of GC_WORDS$",
    ),
    (
        "a switch outside its words",
        built_cell(exports=("DYN_BENCHMARK_HYBRID_LIVE_STATE=maybe",)),
        {},
        r"^DYN_BENCHMARK_HYBRID_LIVE_STATE: its value is not a word of SWITCH_WORDS$",
    ),
    ("a configuration that is no JSON", built_cell(f"{_JSON_FLAG} fake"), {}, r"^--compilation-config: .* not JSON$"),
    ("a configuration that is a list", built_cell(f"{_JSON_FLAG} '[3]'"), {}, r"its value is not a JSON object$"),
    (
        "capture sizes that are no sizes",
        built_cell(f"{_JSON_FLAG} '{{\"cudagraph_capture_sizes\": [3, 0]}}'"),
        {},
        r"^--compilation-config:cudagraph_capture_sizes: not a list of whole numbers of 1 or more$",
    ),
    (
        "a graph mode that is no text",
        built_cell(f"{_JSON_FLAG} '{{\"cudagraph_mode\": 3}}'"),
        {},
        r"^--compilation-config:cudagraph_mode: not a text$",
    ),
    (
        "capture sizes without phases",
        built_cell(f"{_JSON_FLAG} {_SIZES}", without=("--benchmark-mode",)),
        {_POLICY: "explicit"},
        r"^--compilation-config: the capture sizes go by the phases, and nothing gives workload\.phases$",
    ),
    (
        "a word that the pod replaces in a value that a row reads",
        built_cell("--benchmark-output-path /fake-results/fake-__FPM_NODE_RANK__.json"),
        {},
        r"^--benchmark-output-path: its value holds a word that the pod replaces$",
    ),
    (
        "a flag of a field that is appended inside the pod",
        built_cell(lines=(f"{_ARRAY}+=(--max-num-seqs 77)",)),
        {},
        r"^--max-num-seqs: appended to the command inside the pod, and its row is not of the launch$",
    ),
    (
        "a prefill context-parallel size that is not the one of every cell",
        built_cell("--prefill-context-parallel-size 2"),
        {},
        r"^--prefill-context-parallel-size: its value is not PREFILL_CP$",
    ),
    (
        "a granularity name beside the flag of its cap",
        built_cell("--benchmark-prefill-granularity 6 --prefill-max-new-token-samples 41"),
        {},
        r"^--benchmark-prefill-granularity: stands beside --prefill-max-new-token-samples, its sample cap$",
    ),
    # The producer's default of this cap is 3: a name is refused beside its cap whatever the value of the cap.
    (
        "a granularity name beside the variable of its cap",
        built_cell("--benchmark-prefill-batch-granularity 8", exports=("DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES=3",)),
        {},
        r"^--benchmark-prefill-batch-granularity: stands beside DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES, its sample cap$",
    ),
    (
        "the variable of a granularity name beside the flag of its cap",
        built_cell("--decode-max-kv-read-token-samples 31", exports=("DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY=9",)),
        {},
        r"^DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY: stands beside --decode-max-kv-read-token-samples, its sample cap$",
    ),
    # The refusal goes by the names of the cell, so a value that the pod computes changes nothing.
    (
        "a granularity variable that the pod computes beside the flag of its cap",
        built_cell(
            "--prefill-max-new-token-samples 41", exports=('DYN_BENCHMARK_PREFILL_GRANULARITY="$FAKE_GRANULARITY"',)
        ),
        {},
        r"^DYN_BENCHMARK_PREFILL_GRANULARITY: stands beside --prefill-max-new-token-samples, its sample cap$",
    ),
    (
        "a granularity name beside the variable of its cap that the pod computes",
        built_cell("--benchmark-prefill-granularity 6", exports=('DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES="$FAKE_CAP"',)),
        {},
        r"^--benchmark-prefill-granularity: stands beside DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES, its sample cap$",
    ),
    (
        "a granularity of 0",
        built_cell("--benchmark-prefill-kv-read-granularity 0"),
        {},
        r"^--benchmark-prefill-kv-read-granularity: its value is not from 1 to 1024$",
    ),
    (
        "a granularity above 1024",
        built_cell(exports=("DYN_BENCHMARK_DECODE_BATCH_GRANULARITY=1025",)),
        {},
        r"^DYN_BENCHMARK_DECODE_BATCH_GRANULARITY: its value is not from 1 to 1024$",
    ),
    (
        "another program",
        {"run.sh": _shell(f"{_ARRAY}=(python3 -m dynamo.fake --model example-org/fake-model)")},
        {},
        r"^program: the rows are those of -m dynamo\.vllm$",
    ),
)


@pytest.mark.parametrize(
    ("texts", "bound", "refusal"), [case[1:] for case in _NOT_APPLIED], ids=[case[0] for case in _NOT_APPLIED]
)
def test_a_cell_that_the_rows_cannot_apply_is_refused(
    texts: dict[str, str], bound: dict[str, Any], refusal: str
) -> None:
    cell = read_cell(texts)
    with pytest.raises(ValueError, match=refusal):
        request_from_cell(cell, {**_BOUND, **bound})


def _disagreeing(texts: Mapping[str, str], bound: Mapping[str, Any] = _BOUND) -> list[str]:
    """The copies of a cell that ``held_copies`` names against the request that the cell itself gives."""
    cell = read_cell(texts)
    return held_copies(cell, contract.read_request(request_from_cell(cell, bound)[0]))


def test_a_copy_of_the_gate_that_disagrees_is_named() -> None:
    texts = stored_texts("collection")
    cell = read_cell(texts)
    document = request_from_cell(cell, STORED_BOUND["collection"])[0]
    request = contract.read_request(document)
    assert held_copies(cell, request) == []
    # The line of each copy in the stored texts, and what is put in its place: another word, another path,
    # another count, another count of one node, another wait, and the power copy taken away or given a value
    # that the gate does not read as set.
    edits = {
        "FPM_BENCHMARK_MODE": ("export FPM_BENCHMARK_MODE=prefill\n", ["export FPM_BENCHMARK_MODE=decode\n"]),
        "FPM_BENCHMARK_OUTPUT_PATH": (
            f"export FPM_BENCHMARK_OUTPUT_PATH={_RESULT_FILE}\n",
            ["export FPM_BENCHMARK_OUTPUT_PATH=/fake-results/fake-benchmark.json\n"],
        ),
        "FPM_DATA_PARALLEL_SIZE": ("export FPM_DATA_PARALLEL_SIZE=2\n", ["export FPM_DATA_PARALLEL_SIZE=3\n"]),
        "FPM_LOCAL_DATA_PARALLEL_SIZE": (
            "export FPM_LOCAL_DATA_PARALLEL_SIZE=2\n",
            ["export FPM_LOCAL_DATA_PARALLEL_SIZE=3\n"],
        ),
        "FPM_WAIT_TIMEOUT_SECONDS": (
            "export FPM_WAIT_TIMEOUT_SECONDS=11400\n",
            ["export FPM_WAIT_TIMEOUT_SECONDS=11401\n"],
        ),
        "FPM_POWER_WINDOW_REQUIRED": (
            "export FPM_POWER_WINDOW_REQUIRED=1\n",
            ["", "export FPM_POWER_WINDOW_REQUIRED=0\n"],
        ),
    }
    assert tuple(edits) == HELD_COPIES
    for name, (line, others) in edits.items():
        # A copy whose value the pod computes cannot be held, so it is named as well.
        for other in (*others, f'export {name}="$FAKE_COPY"\n'):
            edited = {file: text.replace(line, other) for file, text in texts.items()}
            assert edited != texts
            changed = read_cell(edited)
            assert held_copies(changed, request) == [name]
            # A copy is of the gate alone: the edited cell gives the request of the stored cell.
            assert request_from_cell(changed, STORED_BOUND["collection"])[0] == document
    # The other stored cell has no flag of the time budget: its wait is the one the Generator writes there.
    other_texts = stored_texts("generator")
    assert _BUDGET_FLAG not in dict(read_cell(other_texts)["flags"])
    assert _disagreeing(other_texts, STORED_BOUND["generator"]) == []
    longer = {
        file: text.replace("export FPM_WAIT_TIMEOUT_SECONDS=7800\n", "export FPM_WAIT_TIMEOUT_SECONDS=7801\n")
        for file, text in other_texts.items()
    }
    assert longer != other_texts
    assert _disagreeing(longer, STORED_BOUND["generator"]) == ["FPM_WAIT_TIMEOUT_SECONDS"]
    # Another output path and another time budget: with the copies that say the same, with the path of the
    # stored cells, and with a wait that lacks the margin.
    flags = "--benchmark-output-path /fake-results/fake-benchmark.json --benchmark-timeout 4321"
    for path, seconds, wrong in (
        ("/fake-results/fake-benchmark.json", 4921, []),
        (_RESULT_FILE, 4921, ["FPM_BENCHMARK_OUTPUT_PATH"]),
        ("/fake-results/fake-benchmark.json", 4321, ["FPM_WAIT_TIMEOUT_SECONDS"]),
    ):
        exports = (f"FPM_BENCHMARK_OUTPUT_PATH={path}", f"FPM_WAIT_TIMEOUT_SECONDS={seconds}")
        assert _disagreeing(built_cell(flags, exports=exports)) == wrong
    # A cell with the flag of the time budget must export the wait.
    assert _disagreeing(built_cell(flags)) == ["FPM_WAIT_TIMEOUT_SECONDS"]
    # The count of one node is the count of the cell over its nodes, and 1 for a cell of one rank.
    for count, local, wrong in ((4, 2, []), (4, 4, ["FPM_LOCAL_DATA_PARALLEL_SIZE"]), (1, 1, [])):
        spread = built_cell(
            f"--data-parallel-size {count}",
            exports=(f"FPM_LOCAL_DATA_PARALLEL_SIZE={local}",),
            without=("--data-parallel-size",),
            nodes=2,
        )
        assert _disagreeing(spread) == wrong
    # The power copy without a power window in the request.
    assert _disagreeing(built_cell(exports=("FPM_POWER_WINDOW_REQUIRED=1",))) == ["FPM_POWER_WINDOW_REQUIRED"]


# ---------------------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------------------

_ENGINE_LINE = f"{_ARRAY}=({_PROGRAM_TEXT} --model example-org/fake-model)"
_LOOP = ('for index in "${!engine_command[@]}"; do', "done")
_POD = """\
apiVersion: v1
kind: Pod
spec:
  containers:
  - name: fake-container
    env:
    - name: FAKE_LITERAL
      value: fake-value
    - name: FAKE_REFERENCE
      value: $(FAKE_LITERAL)-more
    - name: FAKE_SECRET
      valueFrom:
        fieldRef:
          fieldPath: metadata.name
    - name: FPM_RUN_ID
      value: fake-cell-id
    - name: DYN_BENCH_CONTENT_SEED
      value: "71"
"""


def _run_sh(*lines: str) -> dict[str, str]:
    """A cell of one file: an engine line, then ``lines``."""
    return {"run.sh": _shell(_ENGINE_LINE, *lines)}


def _engine(words: str) -> dict[str, str]:
    """A cell of one file that holds one line: an engine line of ``words``."""
    return {"run.sh": _shell(f"{_ARRAY}=({words})")}


def _pod(entries: str) -> dict[str, str]:
    return {**_run_sh(), POD_FILE: f"kind: Pod\nspec:\n  containers:\n  - name: fake-container\n{entries}"}


def test_the_reader_takes_a_literal_only_where_the_text_gives_one() -> None:
    cell = read_cell(
        {
            "fpm_env.sh": _shell(
                # A comment is not read, and its backslash does not join the line behind it to it.
                "# export FAKE_COMMENT=1 `eval` <<FAKE \\",
                "export FAKE_BARE=fake-bare",
                "export FAKE_SINGLE='fake single'",
                'export FAKE_DOUBLE="fake double"',
                "export FAKE_EMPTY=",
                'export FAKE_COMPUTED="$FAKE_BARE"',
                # The shell expands nothing inside single quotes.
                "export FAKE_DOLLAR='fake$dollar'",
                "export FAKE_NAMED",
                # A block that closes on its line leaves the depth, so what follows stands outside every block.
                "if true; then true; fi",
                "{ true; }",
                "fake_function() { true; }",
                "export FAKE_AFTER=fake-after",
                "if true; then",
                "  export FAKE_INSIDE=fake-inside",
                # The literal of this name outside the block wins over this export.
                "  export FAKE_BARE",
                "fi",
                # A loop, the branches of a choice and a group over several lines are blocks too.
                "while true; do",
                "  export FAKE_LOOP=fake-loop",
                "done",
                "case fake in",
                "  fake)",
                "    export FAKE_CHOICE=fake-choice",
                "    ;;",
                "esac",
                "{",
                "  export FAKE_GROUP=fake-group",
                "}",
                "export FAKE_JOINED=fake-\\",
                "joined",
            ),
            "run.sh": _shell(
                "set -Eeuo pipefail",
                "source ./fpm_env.sh",
                f"{_ARRAY}=({_PROGRAM_TEXT} --model example-org/fake-model --max-num-seqs=77 --max-model-len -1"
                " --trust-remote-code --served-model-name 'fake served name')",
                _LOOP[0],
                '  engine_command[$index]="${engine_command[$index]//__FPM_NODE_RANK__/$FPM_NODE_RANK}"',
                _LOOP[1],
                f'{_ARRAY}+=(--node-rank "$FPM_NODE_RANK" --master-port=31313)',
                f"{_ARRAY}+=(--headless --node-rank 0)",
                f"exec python3 -c 'import os, sys; os.execvp(sys.argv[1], sys.argv[1:])' {_RUN_WORD}",
            ),
        }
    )
    assert cell == {
        "program": PROGRAM,
        "flags": [
            ("--model", "example-org/fake-model"),
            ("--max-num-seqs", "77"),
            ("--max-model-len", "-1"),
            ("--trust-remote-code", None),
            ("--served-model-name", "fake served name"),
        ],
        "appended": ["--node-rank", "--master-port", "--headless"],
        "exports": {
            "FAKE_BARE": {"value": "fake-bare", "files": ["fpm_env.sh"]},
            "FAKE_SINGLE": {"value": "fake single", "files": ["fpm_env.sh"]},
            "FAKE_DOUBLE": {"value": "fake double", "files": ["fpm_env.sh"]},
            "FAKE_EMPTY": {"value": "", "files": ["fpm_env.sh"]},
            "FAKE_COMPUTED": {"value": None, "files": ["fpm_env.sh"]},
            "FAKE_DOLLAR": {"value": "fake$dollar", "files": ["fpm_env.sh"]},
            "FAKE_NAMED": {"value": None, "files": ["fpm_env.sh"]},
            "FAKE_AFTER": {"value": "fake-after", "files": ["fpm_env.sh"]},
            "FAKE_INSIDE": {"value": None, "files": ["fpm_env.sh"]},
            "FAKE_LOOP": {"value": None, "files": ["fpm_env.sh"]},
            "FAKE_CHOICE": {"value": None, "files": ["fpm_env.sh"]},
            "FAKE_GROUP": {"value": None, "files": ["fpm_env.sh"]},
            "FAKE_JOINED": {"value": "fake-joined", "files": ["fpm_env.sh"]},
        },
    }


def test_the_env_entries_of_a_pod_specification_are_read_as_exports() -> None:
    cell = read_cell({**built_cell(), POD_FILE: _POD})
    assert {name: entry for name, entry in cell["exports"].items() if POD_SOURCE in entry["files"]} == {
        "FAKE_LITERAL": {"value": "fake-value", "files": [POD_SOURCE]},
        "FAKE_REFERENCE": {"value": None, "files": [POD_SOURCE]},
        "FAKE_SECRET": {"value": None, "files": [POD_SOURCE]},
        "FPM_RUN_ID": {"value": "fake-cell-id", "files": ["run.sh", POD_SOURCE]},
        "DYN_BENCH_CONTENT_SEED": {"value": "71", "files": [POD_SOURCE]},
    }
    # A name of the pod specification is looked up as an export of a shell file is.
    document, _gaps, left = request_from_cell(cell, _BOUND)
    assert left == ["FAKE_LITERAL", "FAKE_REFERENCE", "FAKE_SECRET"]
    assert flat(document) == {**BUILT_FIELDS, "content.seed": "71"}


# A text that the reader does not take: the texts of the cell, and the refusal.
_NOT_READ = (
    ("a here-document", _run_sh("cat <<FAKE", "export FAKE_NAME=1", "FAKE"), r"^run\.sh, line 2: a here-document$"),
    ("a backtick", _run_sh("export FAKE_NAME=`fake`"), r"^run\.sh, line 2: a backtick$"),
    ("eval", _run_sh("eval 'export FAKE_NAME=1'"), r"^run\.sh, line 2: eval$"),
    ("a declaration that exports", _run_sh("declare -x FAKE_NAME=1"), r"line 2: a declaration that exports$"),
    ("the other declaration that exports", _run_sh("typeset -x FAKE_NAME=1"), r"line 2: a declaration that exports$"),
    (
        "a local declaration that exports",
        _run_sh("fake_function() {", "  local -rx FAKE_NAME=1", "}"),
        r"line 3: a declaration that exports$",
    ),
    (
        "env with a variable in front of the command",
        _run_sh(f"exec env FAKE_NAME=1 {_RUN_WORD}"),
        r"line 2: a command behind env with a variable$",
    ),
    (
        "env with an option and a variable in front of a command",
        _run_sh("env -i FAKE_NAME=1 true"),
        r"line 2: a command behind env with a variable$",
    ),
    (
        "a command behind env by a path with a variable",
        _run_sh(f"exec /usr/bin/env FAKE_OTHER=1 {_RUN_WORD}"),
        r"line 2: a command behind env with a variable$",
    ),
    (
        "env with an option on the line that runs the command",
        _run_sh(f"exec env -i {_RUN_WORD}"),
        r"line 2: env with an option on the line that runs the command$",
    ),
    (
        "env by a path with an option on the line that runs the command",
        _run_sh(f"exec /usr/bin/env -i {_RUN_WORD}"),
        r"line 2: env with an option on the line that runs the command$",
    ),
    ("set -a", _run_sh("set -a"), r"line 2: a set that exports every variable$"),
    ("set -ea", _run_sh("set -ea"), r"line 2: a set that exports every variable$"),
    ("set -o allexport", _run_sh("set -e -o pipefail -o allexport"), r"line 2: a set that exports every variable$"),
    (
        "an export behind another word",
        _run_sh("true && export FAKE_NAME=1"),
        r"line 2: export is not the first word of its line$",
    ),
    (
        "a source behind another word",
        _run_sh("[[ -f run.sh ]] && source run.sh"),
        r"line 2: source is not the first word of its line$",
    ),
    *(
        (
            f"an export behind a line that ends in {operator}",
            _run_sh(f"{command} {operator}", "export FAKE_NAME=1"),
            r"line 3: an export behind a line that ends in \|\|, && or \|$",
        )
        for command, operator in (("true", "||"), ("false", "&&"), ("true", "|"))
    ),
    (
        "an export behind a line that ends in an operator, with a comment line between",
        _run_sh("false &&", "# fake comment", "export FAKE_NAME=1"),
        r"line 4: an export behind a line that ends in \|\|, && or \|$",
    ),
    (
        "an export behind a line that ends in an operator and a comment",
        _run_sh("true || # fake comment", "export FAKE_NAME=1"),
        r"line 3: an export behind a line that ends in \|\|, && or \|$",
    ),
    (
        "an export behind a line that ends in an operator and holds a number sign in quotes",
        _run_sh('echo "fake & # text" ||', "export FAKE_NAME=1"),
        r"line 3: an export behind a line that ends in \|\|, && or \|$",
    ),
    (
        "an export inside a subshell",
        _run_sh("(", "  export FAKE_NAME=1", ")"),
        r"line 3: an export inside a subshell$",
    ),
    (
        "a line behind the line that runs the command",
        _run_sh(_RUN_LINE, "export FAKE_NAME=1"),
        r"line 3: a line behind the line that runs the command$",
    ),
    ("a carriage return", {"run.sh": f"{_ENGINE_LINE}\r\n"}, r"^run\.sh: a carriage return$"),
    ("an export with an option", _run_sh("export -n FAKE_NAME"), r"line 2: an export with an option$"),
    ("an export of two words", _run_sh("export FAKE_NAME=1 FAKE_OTHER=2"), r"line 2: an export of 2 words$"),
    ("an export of no word", _run_sh("export"), r"line 2: an export of 0 words$"),
    ("an export of no name", _run_sh("export 1FAKE=1"), r"line 2: an export of something that is not a name$"),
    ("an export with an open quote", _run_sh("export FAKE_NAME='fake"), r"line 2: an export cannot be split"),
    (
        "an export with a value that is not written plainly",
        _run_sh("export FAKE_NAME=fake\\ value"),
        r"line 2: the value of FAKE_NAME is neither a bare word nor one text in one pair of quotes$",
    ),
    (
        "a source of a file outside the texts",
        _run_sh("source ./fake_other.sh"),
        r"line 2: sources a file that is not among the texts$",
    ),
    (
        "the dot form of a source",
        _run_sh(". ./fake_other.sh"),
        r"line 2: sources a file that is not among the texts$",
    ),
    ("no engine line", {"run.sh": _shell("export FAKE_NAME=1")}, r"^no engine line$"),
    ("two engine lines", _run_sh(_ENGINE_LINE), r"^run\.sh, line 2: a second engine line$"),
    (
        "an engine line over two lines",
        {"run.sh": _shell(f"{_ARRAY}=({_PROGRAM_TEXT}", "  --model example-org/fake-model)")},
        r"line 1: the engine line does not close on its line$",
    ),
    (
        "an engine line inside a block",
        {"run.sh": _shell("if true; then", f"  {_ENGINE_LINE}", "fi")},
        r"line 2: the engine line stands inside a block$",
    ),
    (
        "a variable in the engine line",
        _engine(f'{_PROGRAM_TEXT} --model "$FAKE_MODEL"'),
        r"line 1: the engine line holds an expansion$",
    ),
    (
        "a template word in the engine line",
        _engine(f"{_PROGRAM_TEXT} --model {{{{ fake }}}}"),
        r"line 1: the engine line holds an expansion$",
    ),
    (
        "an open quote in the engine line",
        _engine(f"{_PROGRAM_TEXT} --model 'fake"),
        r"line 1: the engine line cannot be split into words$",
    ),
    (
        "a word of the engine line that the shell expands",
        _engine(f"{_PROGRAM_TEXT} --model ~/fake-model"),
        r"line 1: word 5 of the engine line is not written plainly$",
    ),
    (
        "a word of the engine line with a blank behind a backslash",
        _engine(f"{_PROGRAM_TEXT} --model fake\\ model"),
        r"line 1: a word of the engine line is not written plainly$",
    ),
    (
        "a value that starts with one dash and is no number",
        _engine(f"{_PROGRAM_TEXT} --model example-org/fake-model --no-enable-log-requests -O3"),
        r"line 1: word 4 behind the program starts with one dash and is no number$",
    ),
    (
        "an engine line of two program words",
        _engine("python3 -m"),
        r"line 1: the engine line does not start with 3 program words$",
    ),
    (
        "a word that is neither a flag nor a value",
        _engine(f"{_PROGRAM_TEXT} --model fake-first fake-second"),
        r"line 1: word 3 behind the program is neither a flag nor the value of one$",
    ),
    (
        "a flag given twice",
        _engine(f"{_PROGRAM_TEXT} --model fake-first --model=fake-second"),
        r"line 1: the flag --model is given twice$",
    ),
    (
        "a flag on the engine line and appended to it",
        _run_sh(f"{_ARRAY}+=(--model fake-other)"),
        r"^the flag --model is on the engine line and is appended to it$",
    ),
    (
        "appended flags that do not close",
        _run_sh(f"{_ARRAY}+=(--headless"),
        r"line 2: the appended flags do not close on their line$",
    ),
    (
        "appended flags with an open quote",
        _run_sh(f"{_ARRAY}+=(--node-rank 'fake)"),
        r"line 2: the line of appended flags cannot be split into words$",
    ),
    (
        "an appended value without a flag",
        _run_sh(f'{_ARRAY}+=("$FAKE_NAME")'),
        r"line 2: what is appended to the command does not start with a flag$",
    ),
    (
        "a word of the command set by hand",
        _run_sh(f"{_ARRAY}[1]=fake"),
        r"line 2: names engine_command in a form the reader does not know$",
    ),
    (
        "a loop that replaces another word",
        _run_sh(_LOOP[0], '  engine_command[$index]="${engine_command[$index]//__FAKE__/$FAKE_NAME}"', _LOOP[1]),
        r"line 3: names engine_command in a form the reader does not know$",
    ),
    (
        "a variable in front of the line that runs the command",
        _run_sh(f"FAKE_NAME=1 {_RUN_LINE}"),
        r"line 2: names engine_command in a form the reader does not know$",
    ),
    (
        "two literal values in one file",
        _run_sh("export FAKE_NAME=1", "export FAKE_NAME=2"),
        r"^run\.sh: FAKE_NAME is exported with two different literal values$",
    ),
    (
        "two literal values across files",
        {**_run_sh("export FAKE_NAME=1"), "fpm_env.sh": _shell("export FAKE_NAME=2")},
        r"^fpm_env\.sh: FAKE_NAME is exported with two different literal values$",
    ),
    (
        "a literal value against the pod specification",
        {
            **_pod("    env:\n    - name: FAKE_NAME\n      value: fake-first\n"),
            "fpm_env.sh": _shell("export FAKE_NAME=2"),
        },
        r"^fpm_env\.sh: FAKE_NAME is exported with two different literal values$",
    ),
    (
        "a file that ends inside a block",
        _run_sh("if true; then", "  export FAKE_NAME=1"),
        r"^run\.sh: ends inside a block$",
    ),
    ("a block that was not opened", _run_sh("fi"), r"^run\.sh, line 2: closes a block that was not opened$"),
    ("a file the reader does not know", {**_run_sh(), "fake.txt": ""}, r"^fake\.txt: not a file the reader knows$"),
    (
        "names from another object of the cluster",
        _pod("    envFrom:\n    - configMapRef:\n        name: fake-map\n"),
        r"^k8s_deploy\.yaml: envFrom gives a container names that the text does not show$",
    ),
    ("a pod specification that is a list", {**_run_sh(), POD_FILE: "- fake\n"}, r"^k8s_deploy\.yaml: not a mapping$"),
    (
        "a pod specification that is no YAML",
        {**_run_sh(), POD_FILE: "fake: [\n"},
        r"^k8s_deploy\.yaml: not a YAML text$",
    ),
    (
        "an env that is no list",
        _pod("    env:\n      FAKE_NAME: fake-value\n"),
        r"^k8s_deploy\.yaml: an env that is not a list$",
    ),
    (
        "an env entry that is no mapping",
        _pod("    env:\n    - FAKE_NAME\n"),
        r"^k8s_deploy\.yaml: an env entry that is not a mapping$",
    ),
    (
        "a second container with env",
        _pod("  - name: fake-sidecar\n    env:\n    - name: FAKE_NAME\n      value: fake-value\n"),
        r"^k8s_deploy\.yaml: a second container with env$",
    ),
    (
        "an env entry without a name",
        _pod("    env:\n    - value: fake-value\n"),
        r"^k8s_deploy\.yaml: an env entry without a name$",
    ),
    (
        "an env value that is a number",
        _pod("    env:\n    - name: FAKE_NAME\n      value: 1\n"),
        r"^k8s_deploy\.yaml: the value of FAKE_NAME is not a text$",
    ),
)


@pytest.mark.parametrize(("texts", "refusal"), [case[1:] for case in _NOT_READ], ids=[case[0] for case in _NOT_READ])
def test_the_reader_refuses_what_it_cannot_read(texts: dict[str, str], refusal: str) -> None:
    with pytest.raises(ValueError, match=refusal):
        read_cell(texts)
