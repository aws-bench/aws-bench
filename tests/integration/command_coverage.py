"""Which CLI commands have an integration test, and the checks that keep that map honest.

``COVERAGE`` has one entry per user-facing leaf command of the ``aws-bench`` CLI.
The unit test ``tests/test_command_coverage.py`` (part of ``make check``) fails
when a command has no entry, an entry names a command that no longer exists, a
``covered`` entry names a test that does not exist, is skipped (detected forms
below) or is not marked ``integration``, a ``planned`` entry names a BACKLOG row
that is not in the prioritised table, or the table published in ``BACKLOG.md``
differs from the one rendered here.

What the check does NOT prove: that a ``covered`` entry's tests exercise the
command. The link from a command to its tests is a claim by the author of the
entry, enforced at review time. The check verifies that each named test exists,
is not skipped in a detected form, and is marked ``integration``.

Detected forms (``ast`` only, nothing is imported or collected). Skip: the
decorators ``@pytest.mark.skip`` and ``@mark.skip`` (``from pytest import
mark``), and ``skipif`` whose condition is the literal ``True``, applied either as
a decorator of the test or by a direct module-level assignment ``pytestmark = ...``
of one mark or of a list or tuple literal of marks. Only the owner chain
``pytest.mark`` or the bare name ``mark`` is accepted, so ``foo.mark.skip`` is not
a mark. The ``integration`` marker is detected in the same two places as
``pytest.mark.integration`` or ``mark.integration``.

The marker rule enforces a source-level convention (a module-level
``pytestmark = pytest.mark.integration`` or a per-function marker), not test
selection: ``tests/integration/conftest.py`` also tags everything under
``tests/integration`` at collection. The rule intentionally rejects a module that
relies only on that conftest tag.

NOT detected (the list is not complete: other ways to disable a test or module
that are not listed here are also not detected; each spelling below is pinned by
a test in ``tests/test_command_coverage.py``):

- ``skipif`` with any other condition, ``xfail``, a runtime ``pytest.skip()``;
- a zero-case parametrization, or one where every case is skipped;
- tests defined inside classes, and tests defined inside another function (not
  discovered, so a ``covered`` entry cannot name them);
- ``pytestmark`` set by an annotated assignment (``pytestmark: list = ...``) or an
  augmented one (``+=``), bound to a name, or built in a branch;
- marks held in variables or aliases (``SKIP = pytest.mark.skip``,
  ``import pytest as pt``), for the skip marks and for ``integration``;
- async test functions are accepted as live tests without checking for an
  async-runner mark;
- tests in subdirectories of ``tests/integration``.

Discovery is limited to ``tests/integration/test_*.py`` (one directory). A key is
``<file name>::<function>``; a function defined twice in a file resolves to its
last definition.

This module is outside the coverage source (``aws_bench``), so ``make check``
does not measure its coverage; its behaviour is pinned by
``tests/test_command_coverage.py``. Nothing here runs the CLI or calls AWS.

After changing the CLI or ``COVERAGE``, regenerate the table::

    python -m tests.integration.command_coverage --write

Statuses:

- ``covered``: the author claims that a test in ``tests/integration`` drives the
  command with a live happy path and fails if the command fails. ``note`` says
  so when that is only indirect (for example through a deployment that another test also uses).
- ``planned``: no test yet; the command belongs to a numbered row of the
  BACKLOG prioritised table (the row number must exist there).
- ``none``: no test is planned; ``note`` gives the reason.

The figure divides by the visible commands found in the CLI, not by the size of
the map. Hidden commands (or commands below a hidden group) are not counted.
Aliases are separate commands here (each registered path is one entry); an alias
that no test invokes is not covered. Options and error paths are not counted.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Status = Literal["covered", "planned", "none"]

INTEGRATION_DIR = Path(__file__).resolve().parent
BACKLOG_PATH = INTEGRATION_DIR / "BACKLOG.md"
START_MARKER = "<!-- command-coverage:start -->"
END_MARKER = "<!-- command-coverage:end -->"
REGENERATE = "python -m tests.integration.command_coverage --write"
STATUSES: tuple[str, ...] = ("covered", "planned", "none")


@dataclass(frozen=True)
class CommandCoverage:
    """Integration test status of one command path such as ``env show``."""

    command: str
    status: Status
    tests: tuple[str, ...] = ()  # "test_file.py::test_function", for covered
    backlog_rows: tuple[int, ...] = ()  # BACKLOG table row numbers, for planned
    note: str = ""


COVERAGE: tuple[CommandCoverage, ...] = (
    CommandCoverage(
        "env init",
        "covered",
        tests=(
            "test_acceptance.py::test_quickstart_oracle_earns_full_reward",
            "test_acceptance.py::test_env_show_happy_path",
            "test_env_cleanup.py::test_env_cleanup_happy_path",
        ),
        note="via the quickstart and `env show` deployment (shared `deployed_env`) and the"
        " `env cleanup` test's own deployment: the helper that runs it errors the tests unless"
        " it exits 0, and the show and cleanup tests then require a healthy stack in every"
        " account",
    ),
    CommandCoverage(
        "env setup",
        "covered",
        tests=(
            "test_acceptance.py::test_quickstart_oracle_earns_full_reward",
            "test_acceptance.py::test_env_show_happy_path",
            "test_env_cleanup.py::test_env_cleanup_happy_path",
        ),
        note="via the quickstart and `env show` deployment (shared `deployed_env`) and the"
        " `env cleanup` test's own deployment: asserts a zero exit from the helper that runs it"
        " and a healthy `<scenario>-*` stack in every account afterwards; does not show that"
        " this invocation created the stack (a pre-init empty-account check would)",
    ),
    CommandCoverage(
        "env show",
        "covered",
        tests=("test_acceptance.py::test_env_show_happy_path",),
    ),
    CommandCoverage(
        "env list",
        "covered",
        tests=("test_acceptance.py::test_env_list_happy_path",),
    ),
    CommandCoverage(
        "env cleanup",
        "covered",
        tests=("test_env_cleanup.py::test_env_cleanup_happy_path",),
    ),
    CommandCoverage(
        "run",
        "covered",
        tests=("test_acceptance.py::test_quickstart_oracle_earns_full_reward",),
        note="oracle agent only",
    ),
    CommandCoverage(
        "env creds",
        "planned",
        backlog_rows=(3,),
        note="skipped placeholder `test_env_creds_happy_path`",
    ),
    CommandCoverage(
        "env verify",
        "planned",
        backlog_rows=(5,),
        note="`run` verifies the environment itself; no test invokes this command",
    ),
    CommandCoverage("env reset", "planned", backlog_rows=(5,)),
    CommandCoverage("env snapshot", "planned", backlog_rows=(6,)),
    CommandCoverage(
        "env terminate",
        "planned",
        backlog_rows=(8,),
        note="skipped placeholder `test_env_terminate_happy_path`; closes real accounts",
    ),
    CommandCoverage(
        "job start",
        "planned",
        backlog_rows=(9,),
        note="same function as `run`, registered twice; no test invokes this path",
    ),
    CommandCoverage("view", "planned", backlog_rows=(9,)),
)


@dataclass(frozen=True)
class CliCommand:
    """A leaf command found in the CLI tree."""

    path: str
    hidden: bool


# --- Walking the CLI ---------------------------------------------------------------


def walk_commands(root: Any) -> list[CliCommand]:
    """Return every leaf command below ``root`` (a Typer-built command object).

    A command below a hidden group is hidden. A group with no subcommands yields nothing.

    Limit: a node with a ``commands`` mapping is never a leaf, so a group that is
    also invokable on its own (for example ``invoke_without_command=True``) is
    missed: it needs no entry and does not reach the figure's denominator.

    Duck-typed on a ``commands`` mapping instead of ``isinstance(..., click.Group)``:
    Typer 0.26 ships its own copy of click's classes (``typer._click``), so the
    public ``click.Group`` is not a base class of Typer's groups.
    """
    found: list[CliCommand] = []

    def visit(cmd: Any, path: tuple[str, ...], hidden: bool) -> None:
        hidden = hidden or bool(getattr(cmd, "hidden", False))
        children = getattr(cmd, "commands", None)
        if isinstance(children, Mapping):  # a group, even an empty one, is never a leaf
            for name, child in children.items():  # pyright: ignore[reportUnknownVariableType]
                visit(child, (*path, str(name)), hidden)  # pyright: ignore[reportUnknownArgumentType]
        elif path:
            found.append(CliCommand(" ".join(path), hidden))

    visit(root, (), False)
    return found


def discover_commands() -> list[CliCommand]:
    """Walk the real ``aws-bench`` CLI."""
    import typer.main

    from aws_bench.cli.main import app

    return walk_commands(typer.main.get_command(app))


# --- Finding integration tests -------------------------------------------------------


@dataclass(frozen=True)
class FoundTest:
    """What the ``ast`` pass learned about one top-level test function."""

    skipped: bool  # a detected skip form (see the module docstring)
    marked: bool  # `pytest.mark.integration` on the function or in module `pytestmark`


def _mark(node: ast.expr) -> tuple[str, ast.Call | None] | None:
    """``("skip", call)`` for ``pytest.mark.skip(...)`` or ``mark.skip``; else ``None``.

    The owner chain must be exactly ``pytest.mark`` or the bare name ``mark``.
    """
    call = node if isinstance(node, ast.Call) else None
    target = call.func if call else node
    if not isinstance(target, ast.Attribute):
        return None
    owner = target.value
    pytest_mark = (
        isinstance(owner, ast.Attribute)
        and owner.attr == "mark"
        and isinstance(owner.value, ast.Name)
        and owner.value.id == "pytest"
    )
    if pytest_mark or (isinstance(owner, ast.Name) and owner.id == "mark"):
        return target.attr, call
    return None


def _is_skip_mark(node: ast.expr) -> bool:
    found = _mark(node)
    if found is None:
        return False
    name, call = found
    if name == "skip":
        return True
    if name != "skipif" or call is None:
        return False
    condition = (
        call.args[0]
        if call.args
        else next((k.value for k in call.keywords if k.arg == "condition"), None)
    )
    return isinstance(condition, ast.Constant) and condition.value is True


def _is_integration_mark(node: ast.expr) -> bool:
    found = _mark(node)
    return found is not None and found[0] == "integration"


def _module_marks(tree: ast.Module) -> list[ast.expr]:
    """Marks of a direct module-level ``pytestmark = ...`` (one mark or a list/tuple literal)."""
    marks: list[ast.expr] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            if isinstance(node.value, (ast.List, ast.Tuple)):
                marks.extend(node.value.elts)
            else:
                marks.append(node.value)
    return marks


def find_tests(directory: Path = INTEGRATION_DIR) -> dict[str, FoundTest]:
    """Map ``"test_file.py::test_name"`` to what ``ast`` shows about it.

    Reads top-level ``test_*`` functions of ``test_*.py`` files; nothing is imported.
    """
    tests: dict[str, FoundTest] = {}
    for path in sorted(directory.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module_marks = _module_marks(tree)
        module_skipped = any(_is_skip_mark(m) for m in module_marks)
        module_marked = any(_is_integration_mark(m) for m in module_marks)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                "test_"
            ):
                tests[f"{path.name}::{node.name}"] = FoundTest(
                    skipped=module_skipped or any(_is_skip_mark(d) for d in node.decorator_list),
                    marked=module_marked
                    or any(_is_integration_mark(d) for d in node.decorator_list),
                )
    return tests


# --- Checks ----------------------------------------------------------------------------


def coverage_problems(
    commands: Iterable[CliCommand],
    entries: Iterable[CommandCoverage],
    tests: Mapping[str, FoundTest],
) -> list[str]:
    """Problems between the real commands, the map and the integration tests."""
    problems: list[str] = []
    visible = {c.path for c in commands if not c.hidden}
    seen: set[str] = set()
    for entry in entries:
        if entry.command in seen:
            problems.append(f"duplicate entry for `{entry.command}`")
            continue
        seen.add(entry.command)
        if entry.command not in visible:
            problems.append(
                f"stale entry `{entry.command}`: no such visible command; remove or rename it"
            )
        if entry.status not in STATUSES:
            problems.append(f"`{entry.command}`: unknown status {entry.status!r}")
        elif entry.status == "covered":
            if not entry.tests:
                problems.append(f"`{entry.command}`: covered but names no test")
            if entry.backlog_rows:
                problems.append(
                    f"`{entry.command}`: covered entries must not name BACKLOG rows; "
                    "remove `backlog_rows` or change the status to planned"
                )
            for test in entry.tests:
                if test not in tests:
                    problems.append(f"`{entry.command}`: test `{test}` not found")
                elif tests[test].skipped:
                    problems.append(f"`{entry.command}`: test `{test}` is a skipped placeholder")
                elif not tests[test].marked:
                    problems.append(
                        f"`{entry.command}`: test `{test}` is not marked `integration`; add "
                        "`pytestmark = pytest.mark.integration` to its module"
                    )
        elif entry.status == "planned":
            if not entry.backlog_rows:
                problems.append(f"`{entry.command}`: planned but names no BACKLOG row")
            if entry.tests:
                problems.append(
                    f"`{entry.command}`: planned entries must not name tests; "
                    "remove `tests` or change the status to covered"
                )
        else:
            if not entry.note.strip():
                problems.append(f"`{entry.command}`: status none needs a reason in `note`")
            if entry.tests or entry.backlog_rows:
                problems.append(
                    f"`{entry.command}`: none entries must not name tests or BACKLOG rows; "
                    "remove them or change the status"
                )
    for path in sorted(visible - seen):
        problems.append(f"command `{path}` has no entry in COVERAGE")
    return problems


# --- Table -----------------------------------------------------------------------------


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _visible(commands: Iterable[CliCommand]) -> set[str]:
    return {c.path for c in commands if not c.hidden}


def coverage_figure(entries: Iterable[CommandCoverage], commands: Iterable[CliCommand]) -> str:
    """``N of M commands (P%)``: M is the visible commands found in the CLI.

    N counts distinct visible commands whose entry is ``covered``, so the
    denominator cannot be changed by editing the map.
    """
    visible = _visible(commands)
    covered = len({e.command for e in entries if e.status == "covered"} & visible)
    percent = round(100 * covered / len(visible)) if visible else 0
    return f"`{covered} of {len(visible)} commands ({percent}%)`"


def render_table(entries: Iterable[CommandCoverage], commands: Iterable[CliCommand]) -> str:
    """The figure line and the markdown table, sorted by command, without markers."""
    rows = sorted(entries, key=lambda e: e.command)
    lines = [
        f"Integration test coverage: {coverage_figure(rows, commands)}",
        "",
        "| Command | Status | Test or BACKLOG row | Note |",
        "|---|---|---|---|",
    ]
    for e in rows:
        if e.tests:
            where = ", ".join(f"`{t}`" for t in e.tests)
        elif e.backlog_rows:
            where = "row " + ", ".join(str(r) for r in e.backlog_rows)
        else:
            where = ""
        lines.append(f"| `{e.command}` | {e.status} | {_cell(where)} | {_cell(e.note)} |")
    return "\n".join(lines)


def _block_span(text: str) -> tuple[int, int] | str:
    """Offsets of the text between the markers, or a description of what is wrong."""
    if text.count(START_MARKER) != 1 or text.count(END_MARKER) != 1:
        return (
            f"BACKLOG.md needs exactly one `{START_MARKER}` and one `{END_MARKER}` line "
            f"(found {text.count(START_MARKER)} and {text.count(END_MARKER)})"
        )
    start = text.index(START_MARKER) + len(START_MARKER)
    end = text.index(END_MARKER)
    if end < start:
        return "BACKLOG.md has the command-coverage end marker before the start marker"
    return start, end


def table_problems(
    backlog_text: str, entries: Iterable[CommandCoverage], commands: Iterable[CliCommand]
) -> list[str]:
    """Problems if the published block differs from the rendered table."""
    span = _block_span(backlog_text)
    if isinstance(span, str):
        return [span]
    block = backlog_text[span[0] : span[1]].replace("\r\n", "\n").strip()
    if block != render_table(entries, commands):
        return [f"the command coverage table in BACKLOG.md is out of date; run `{REGENERATE}`"]
    return []


PRIORITISED_HEADING = "## Prioritised commands"
_HEADING_RE = re.compile(rf"^{re.escape(PRIORITISED_HEADING)}[ \t]*\r?$", re.MULTILINE)
_ROW_RE = re.compile(r"^ {0,3}\|[ \t]*(\d+)[ \t]*\|", re.MULTILINE)


def backlog_row_problems(backlog_text: str, entries: Iterable[CommandCoverage]) -> list[str]:
    """Problems for ``planned`` rows that are not rows of the prioritised table.

    Only the lines between the ``## Prioritised commands`` heading and the next
    heading are scanned. A row is a line with up to three leading spaces, a pipe,
    optional spaces or tabs, a number and a pipe. The row text is not required to
    mention the command.
    """
    heading = _HEADING_RE.search(backlog_text)
    if heading is None:
        return [
            f"BACKLOG.md has no `{PRIORITISED_HEADING}` heading, so planned rows cannot be "
            "checked; restore the heading"
        ]
    section = backlog_text[heading.end() :]
    following = re.search(r"^#", section, flags=re.MULTILINE)
    if following:
        section = section[: following.start()]
    rows = {int(n) for n in _ROW_RE.findall(section)}
    return [
        f"`{e.command}`: BACKLOG row {row} is not in the prioritised table of BACKLOG.md"
        for e in entries
        if e.status == "planned"
        for row in e.backlog_rows
        if row not in rows
    ]


def replace_block(
    backlog_text: str, entries: Iterable[CommandCoverage], commands: Iterable[CliCommand]
) -> str:
    """Return ``backlog_text`` with only the marker block rewritten.

    The block uses the line ending that follows the start marker (CRLF or LF).
    """
    span = _block_span(backlog_text)
    if isinstance(span, str):
        raise ValueError(span)
    newline = "\r\n" if backlog_text.startswith("\r\n", span[0]) else "\n"
    table = render_table(entries, commands).replace("\n", newline)
    return f"{backlog_text[: span[0]]}{newline}{table}{newline}{backlog_text[span[1] :]}"


def all_problems(
    commands: Sequence[CliCommand],
    entries: Iterable[CommandCoverage],
    tests: Mapping[str, FoundTest],
    backlog_text: str,
) -> list[str]:
    """Every problem, each worded as an instruction."""
    rows = list(entries)
    return (
        coverage_problems(commands, rows, tests)
        + backlog_row_problems(backlog_text, rows)
        + table_problems(backlog_text, rows, commands)
    )


def main(argv: list[str] | None = None, backlog_path: Path = BACKLOG_PATH) -> int:
    """Print the table, or with ``--write`` rewrite the block in ``backlog_path``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--write", action="store_true", help="rewrite the table in BACKLOG.md")
    args = parser.parse_args(argv)
    commands = discover_commands()
    with backlog_path.open(encoding="utf-8", newline="") as f:  # keep CRLF as it is
        text = f.read()
    problems = coverage_problems(commands, COVERAGE, find_tests()) + backlog_row_problems(
        text, COVERAGE
    )
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if args.write:
        try:
            new_text = replace_block(text, COVERAGE, commands)
        except ValueError as exc:
            print(f"cannot update {backlog_path}: {exc}; restore the markers", file=sys.stderr)
            return 1
        with backlog_path.open("w", encoding="utf-8", newline="") as f:
            f.write(new_text)
        print(f"updated {backlog_path}")
    else:
        print(f"{START_MARKER}\n{render_table(COVERAGE, commands)}\n{END_MARKER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
