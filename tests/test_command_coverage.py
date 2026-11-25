"""Unit tests for ``tests/integration/command_coverage.py``.

Kept outside ``tests/integration`` so they run in ``make test``. Nothing here runs a
CLI command or calls AWS; the real check reads the CLI tree and the test files.
"""

import shutil
from pathlib import Path

import pytest

from tests.integration import command_coverage
from tests.integration.command_coverage import (
    BACKLOG_PATH,
    COVERAGE,
    END_MARKER,
    REGENERATE,
    START_MARKER,
    CliCommand,
    CommandCoverage,
    FoundTest,
    all_problems,
    backlog_row_problems,
    coverage_figure,
    coverage_problems,
    discover_commands,
    find_tests,
    main,
    render_table,
    replace_block,
    table_problems,
    walk_commands,
)

TESTS = {
    "test_a.py::test_live": FoundTest(skipped=False, marked=True),
    "test_a.py::test_placeholder": FoundTest(skipped=True, marked=True),
    "test_a.py::test_unmarked": FoundTest(skipped=False, marked=False),
}
COMMANDS = [CliCommand("env show", False), CliCommand("run", False)]
GOOD = (
    CommandCoverage("env show", "covered", tests=("test_a.py::test_live",)),
    CommandCoverage("run", "planned", backlog_rows=(7,)),
)


ROWS = "## Prioritised commands\n\n| # | Item |\n|---|---|\n| 1 | a |\n| 7 | b |\n"


def _doc(entries: tuple[CommandCoverage, ...] = GOOD) -> str:
    table = render_table(entries, COMMANDS)
    return f"intro\n{ROWS}{START_MARKER}\n{table}\n{END_MARKER}\noutro\n"


# --- The real check ------------------------------------------------------------------


def test_real_cli_matches_the_map_the_tests_and_the_published_table():
    commands = discover_commands()
    problems = all_problems(
        commands,
        COVERAGE,
        find_tests(),
        BACKLOG_PATH.read_text(encoding="utf-8"),
    )
    assert problems == [], (
        "integration command coverage is out of sync:\n  "
        + "\n  ".join(problems)
        + "\nFix: add, rename or remove the entry in tests/integration/command_coverage.py "
        + f"(COVERAGE), then run `{REGENERATE}` and commit BACKLOG.md."
    )


def test_walker_finds_known_commands():
    # A Typer upgrade that changes its classes must fail here, not see an empty tree.
    paths = {c.path for c in discover_commands()}
    assert {"env init", "env setup", "env show", "env cleanup", "run", "job start"} <= paths
    assert len(paths) >= 10


def test_walker_finds_nested_commands_of_a_duck_typed_tree():
    class Node:
        def __init__(self, commands=None, hidden=False):
            self.commands = commands
            self.hidden = hidden

    tree = Node({"a": Node({"b": Node(), "c": Node(hidden=True)}), "d": Node()})
    found = {c.path: c.hidden for c in walk_commands(tree)}
    assert found == {"a b": False, "a c": True, "d": False}


class _Node:
    def __init__(self, commands=None, hidden=False):
        self.commands = commands
        self.hidden = hidden


def test_child_of_a_hidden_group_is_hidden():
    tree = _Node({"g": _Node({"x": _Node(), "y": _Node(hidden=False)}, hidden=True), "v": _Node()})
    found = {c.path: c.hidden for c in walk_commands(tree)}
    assert found == {"g x": True, "g y": True, "v": False}
    assert (
        coverage_problems(walk_commands(tree), [CommandCoverage("v", "none", note="x")], {}) == []
    )


def test_empty_group_is_not_a_command():
    assert walk_commands(_Node({"g": _Node({}), "v": _Node()})) == [CliCommand("v", False)]


def test_walker_on_a_bare_command_finds_nothing():
    assert walk_commands(object()) == []


# --- Checker must fail ---------------------------------------------------------------


def test_good_input_has_no_problems():
    assert coverage_problems(COMMANDS, GOOD, TESTS) == []


def test_command_without_entry_is_reported():
    problems = coverage_problems(COMMANDS, GOOD[:1], TESTS)
    assert problems == ["command `run` has no entry in COVERAGE"]


def test_stale_entry_is_reported():
    stale = (*GOOD, CommandCoverage("env gone", "none", note="x"))
    problems = coverage_problems(COMMANDS, stale, TESTS)
    assert len(problems) == 1 and "stale entry `env gone`" in problems[0]


def test_entry_for_hidden_command_is_stale_and_hidden_command_needs_no_entry():
    commands = [*COMMANDS, CliCommand("secret", True)]
    assert coverage_problems(commands, GOOD, TESTS) == []
    with_hidden = (*GOOD, CommandCoverage("secret", "none", note="x"))
    assert "stale entry `secret`" in coverage_problems(commands, with_hidden, TESTS)[0]


def test_missing_test_is_reported():
    bad = (CommandCoverage("env show", "covered", tests=("test_a.py::test_nope",)), GOOD[1])
    assert coverage_problems(COMMANDS, bad, TESTS) == [
        "`env show`: test `test_a.py::test_nope` not found"
    ]


def test_skipped_placeholder_does_not_count_as_covered():
    bad = (CommandCoverage("env show", "covered", tests=("test_a.py::test_placeholder",)), GOOD[1])
    problems = coverage_problems(COMMANDS, bad, TESTS)
    assert len(problems) == 1 and "skipped placeholder" in problems[0]


def test_covered_without_tests_is_reported():
    bad = (CommandCoverage("env show", "covered"), GOOD[1])
    assert "names no test" in coverage_problems(COMMANDS, bad, TESTS)[0]


def test_planned_without_row_is_reported():
    bad = (GOOD[0], CommandCoverage("run", "planned"))
    assert "names no BACKLOG row" in coverage_problems(COMMANDS, bad, TESTS)[0]


def test_covered_test_without_integration_marker_is_reported():
    bad = (CommandCoverage("env show", "covered", tests=("test_a.py::test_unmarked",)), GOOD[1])
    problems = coverage_problems(COMMANDS, bad, TESTS)
    assert len(problems) == 1 and "not marked `integration`" in problems[0]


def test_planned_rows_resolve_against_the_prioritised_table():
    assert backlog_row_problems(_doc(), GOOD) == []


@pytest.mark.parametrize("row", [9999, 2])
def test_planned_row_missing_from_the_table_is_reported(row: int):
    bad = (GOOD[0], CommandCoverage("run", "planned", backlog_rows=(row,)))
    problems = backlog_row_problems(_doc(bad), bad)
    assert len(problems) == 1 and f"row {row}" in problems[0]


def test_renumbered_row_is_reported():
    renumbered = _doc().replace("| 7 | b |", "| 8 | b |")
    assert len(backlog_row_problems(renumbered, GOOD)) == 1


def test_coverage_table_rows_are_not_mistaken_for_prioritised_rows():
    doc = "## Prioritised commands\n\n| 1 | a |\n\n## Other\n\n| `run` | planned | row 7 |\n"
    assert len(backlog_row_problems(doc, GOOD)) == 1


def test_row_number_only_in_an_unrelated_table_is_reported():
    doc = f"{ROWS}\n## Other\n\n| # | x |\n|---|---|\n| 10 | unrelated |\n"
    ten = (GOOD[0], CommandCoverage("run", "planned", backlog_rows=(10,)))
    problems = backlog_row_problems(doc, ten)
    assert len(problems) == 1 and "row 10" in problems[0]


def test_row_before_the_prioritised_heading_is_reported():
    doc = f"| 10 | before |\n\n{ROWS}"
    ten = (GOOD[0], CommandCoverage("run", "planned", backlog_rows=(10,)))
    assert len(backlog_row_problems(doc, ten)) == 1


@pytest.mark.parametrize(
    "row_line", ["  | 10 | target |", "   |\t10\t| target |", "| 10 | target |"]
)
def test_indented_multi_digit_prioritised_row_is_found(row_line: str):
    doc = f"{ROWS}{row_line}\n\n## Other\n"
    ten = (GOOD[0], CommandCoverage("run", "planned", backlog_rows=(10,)))
    assert backlog_row_problems(doc, ten) == []


def test_row_indented_four_spaces_is_a_code_block_not_a_row():
    doc = f"{ROWS}    | 10 | target |\n"
    ten = (GOOD[0], CommandCoverage("run", "planned", backlog_rows=(10,)))
    assert len(backlog_row_problems(doc, ten)) == 1


def test_missing_prioritised_heading_is_reported():
    doc = ROWS.replace("## Prioritised commands", "## Something else")
    problems = backlog_row_problems(doc, GOOD)
    assert len(problems) == 1 and "## Prioritised commands" in problems[0]


def test_all_problems_includes_row_and_table_problems():
    bad = (GOOD[0], CommandCoverage("run", "planned", backlog_rows=(9999,)))
    doc = _doc(GOOD)  # table is for GOOD, map is `bad`
    problems = all_problems(COMMANDS, bad, TESTS, doc)
    assert any("row 9999" in p for p in problems) and any("out of date" in p for p in problems)


@pytest.mark.parametrize("note", ["", "   "])
def test_none_without_reason_is_reported(note: str):
    bad = (GOOD[0], CommandCoverage("run", "none", note=note))
    assert "needs a reason" in coverage_problems(COMMANDS, bad, TESTS)[0]


def test_none_with_reason_passes():
    ok = (GOOD[0], CommandCoverage("run", "none", note="not testable"))
    assert coverage_problems(COMMANDS, ok, TESTS) == []


def test_duplicate_entry_is_reported():
    problems = coverage_problems(COMMANDS, (*GOOD, GOOD[0]), TESTS)
    assert problems == ["duplicate entry for `env show`"]


@pytest.mark.parametrize(
    ("entry", "fragment"),
    [
        (
            CommandCoverage("run", "covered", tests=("test_a.py::test_live",), backlog_rows=(7,)),
            "covered entries must not name BACKLOG rows",
        ),
        (
            CommandCoverage("run", "planned", tests=("test_a.py::test_live",), backlog_rows=(7,)),
            "planned entries must not name tests",
        ),
        (
            CommandCoverage("run", "none", tests=("ghost.py::test_nope",), note="reason"),
            "none entries must not name tests or BACKLOG rows",
        ),
        (
            CommandCoverage("run", "none", backlog_rows=(9999,), note="reason"),
            "none entries must not name tests or BACKLOG rows",
        ),
    ],
)
def test_contradictory_status_fields_are_reported(entry: CommandCoverage, fragment: str):
    problems = coverage_problems(COMMANDS, (GOOD[0], entry), TESTS)
    assert len(problems) == 1 and fragment in problems[0]


def test_contradictory_entry_cannot_be_published(backlog_copy: Path, monkeypatch, capsys):
    ghost = CommandCoverage("view", "none", tests=("ghost.py::test_nope",), note="reason")
    entries = tuple(e for e in COVERAGE if e.command != "view") + (ghost,)
    monkeypatch.setattr(command_coverage, "COVERAGE", entries)
    before = backlog_copy.read_bytes()
    assert main(["--write"], backlog_path=backlog_copy) == 1
    assert "none entries must not name tests" in capsys.readouterr().err
    assert backlog_copy.read_bytes() == before


def test_unknown_status_is_reported():
    bad = (GOOD[0], CommandCoverage("run", "done"))  # pyright: ignore[reportArgumentType]
    assert "unknown status" in coverage_problems(COMMANDS, bad, TESTS)[0]


def test_empty_command_list_reports_every_entry_as_stale():
    assert len(coverage_problems([], GOOD, TESTS)) == len(GOOD)


# --- Table ---------------------------------------------------------------------------


def test_figure_counts_covered_entries():
    assert coverage_figure(GOOD, COMMANDS) == "`1 of 2 commands (50%)`"
    assert coverage_figure((), []) == "`0 of 0 commands (0%)`"


def test_figure_denominator_is_the_visible_commands_not_the_map():
    commands = [*COMMANDS, CliCommand("view", False), CliCommand("secret", True)]
    assert coverage_figure(GOOD, commands) == "`1 of 3 commands (33%)`"
    # Dropping or adding map entries cannot change the denominator ...
    assert coverage_figure(GOOD[:1], commands) == "`1 of 3 commands (33%)`"
    extra = (*GOOD, CommandCoverage("secret", "covered", tests=("t.py::t",)))
    assert coverage_figure(extra, commands) == "`1 of 3 commands (33%)`"
    # ... and the stale entry for a hidden command is still reported.
    stale = coverage_problems(commands, extra, TESTS)
    assert any("stale entry `secret`" in p for p in stale)


def test_table_is_sorted_and_escapes_pipes():
    entries = (
        CommandCoverage("run", "none", note="a | b"),
        CommandCoverage("env show", "covered", tests=("t.py::test_x",)),
    )
    lines = render_table(
        entries, [CliCommand("run", False), CliCommand("env show", False)]
    ).splitlines()
    assert lines[0] == "Integration test coverage: `1 of 2 commands (50%)`"
    assert lines[4].startswith("| `env show` | covered | `t.py::test_x` |")
    assert lines[5] == "| `run` | none |  | a \\| b |"


def test_current_table_passes():
    assert table_problems(_doc(), GOOD, COMMANDS) == []


def test_table_out_of_sync_is_reported_with_the_fix():
    doc = _doc().replace("| `run` | planned |", "| `run` | covered |")
    problems = table_problems(doc, GOOD, COMMANDS)
    assert len(problems) == 1 and REGENERATE in problems[0]


def test_table_for_a_changed_map_is_reported():
    assert table_problems(_doc(GOOD[:1]), GOOD, COMMANDS)


@pytest.mark.parametrize(
    "text",
    [
        "no markers at all",
        f"{START_MARKER}\nonly start",
        f"only end\n{END_MARKER}",
        f"{END_MARKER}\n{START_MARKER}",
        f"{START_MARKER}\n{END_MARKER}\n{START_MARKER}\n{END_MARKER}",
    ],
)
def test_malformed_or_missing_markers_are_reported(text: str):
    problems = table_problems(text, GOOD, COMMANDS)
    assert len(problems) == 1 and "command-coverage" in problems[0]
    with pytest.raises(ValueError):
        replace_block(text, GOOD, COMMANDS)


def test_replace_block_rewrites_only_the_block():
    old = f"keep top\n{START_MARKER}\nstale\n{END_MARKER}\nkeep bottom\n"
    new = replace_block(old, GOOD, COMMANDS)
    assert new.startswith("keep top\n") and new.endswith(f"{END_MARKER}\nkeep bottom\n")
    assert table_problems(new, GOOD, COMMANDS) == []
    assert replace_block(new, GOOD, COMMANDS) == new  # idempotent


# --- Finding tests -------------------------------------------------------------------


LIVE = FoundTest(skipped=False, marked=True)
SKIPPED = FoundTest(skipped=True, marked=True)


def _found(tmp_path: Path, source: str) -> dict[str, FoundTest]:
    (tmp_path / "test_x.py").write_text(source)
    return find_tests(tmp_path)


def test_find_tests_reads_names_without_importing(tmp_path: Path):
    (tmp_path / "test_x.py").write_text(
        "import pytest\n"
        "pytestmark = pytest.mark.integration\n"
        "raise SystemExit('must not be imported')\n"
        "def test_a(): ...\n"
        "async def test_b(): ...\n"
        "def helper(): ...\n"
        "class TestK:\n"
        "    def test_inner(self): ...\n"
    )
    (tmp_path / "other.py").write_text("def test_ignored(): ...\n")
    assert find_tests(tmp_path) == {"test_x.py::test_a": LIVE, "test_x.py::test_b": LIVE}


@pytest.mark.parametrize(
    "decorator",
    [
        "@pytest.mark.skip(reason='later')",
        "@pytest.mark.skip",
        "@mark.skip(reason='later')",
        "@pytest.mark.skipif(True, reason='x')",
        "@pytest.mark.skipif(condition=True, reason='x')",
        "@mark.skipif(True, reason='x')",
    ],
)
def test_decorator_skip_forms_are_detected(tmp_path: Path, decorator: str):
    src = f"import pytest\nfrom pytest import mark\n{decorator}\ndef test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"].skipped is True


@pytest.mark.parametrize(
    "assignment",
    [
        "pytestmark = pytest.mark.skip(reason='x')",
        "pytestmark = pytest.mark.skip",
        "pytestmark = [pytest.mark.integration, pytest.mark.skip(reason='x')]",
        "pytestmark = (mark.skipif(True, reason='x'),)",
        "pytestmark = mark.skip(reason='x')",
    ],
)
def test_module_level_skip_forms_are_detected(tmp_path: Path, assignment: str):
    src = f"import pytest\nfrom pytest import mark\n{assignment}\ndef test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"].skipped is True


@pytest.mark.parametrize(
    "decorator",
    [
        "@pytest.mark.skipif(False, reason='x')",
        "@pytest.mark.skipif(sys.platform == 'win32', reason='x')",
        "@pytest.mark.skipif(SOME_FLAG, reason='x')",
        "@pytest.mark.skipif",
        "@pytest.mark.xfail(strict=True)",
        "@pytest.mark.parametrize('x', [])",
        "@pytest.mark.integration",
    ],
)
def test_undetected_skip_forms_stay_documented_limitations(tmp_path: Path, decorator: str):
    # These are NOT detected as skipped; the module docstring and BACKLOG.md say so.
    src = f"import sys\nimport pytest\nSOME_FLAG = True\n{decorator}\ndef test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"].skipped is False


@pytest.mark.parametrize(
    "setup",
    [
        # Each spelling is NOT detected today; update this test deliberately if that changes.
        "@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.skip)])",
        "pytestmark: list = [pytest.mark.skip(reason='x')]",
        "pytestmark = []\npytestmark += [pytest.mark.skip]",
        "SKIPS = [pytest.mark.skip(reason='x')]\npytestmark = SKIPS",
        "SKIP = pytest.mark.skip\npytestmark = [pytest.mark.integration, SKIP]",
        "SKIP = pytest.mark.skip\n@SKIP",
        "import pytest as pt\n@pt.mark.skip",
        "if True:\n    pytestmark = pytest.mark.skip",
        "@foo.mark.skip",
        "@foo.pytest.mark.skip",
        "@foo.mark.skipif(True, reason='x')",
    ],
)
def test_other_skip_spellings_are_not_detected(tmp_path: Path, setup: str):
    src = f"import pytest\n{setup}\ndef test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"].skipped is False


@pytest.mark.parametrize(
    ("source", "marked"),
    [
        ("pytestmark: list = [pytest.mark.integration]\n", False),
        ("pytestmark = []\npytestmark += [pytest.mark.integration]\n", False),
        ("MARKS = [pytest.mark.integration]\npytestmark = MARKS\n", False),
        ("pytestmark = foo.mark.integration\n", False),
        ("pytestmark = foo.pytest.mark.integration\n", False),
        ("INT = pytest.mark.integration\npytestmark = [INT]\n", False),
        ("if True:\n    pytestmark = pytest.mark.integration\n", False),
    ],
)
def test_other_integration_marker_spellings_are_not_detected(
    tmp_path: Path, source: str, marked: bool
):
    src = f"import pytest\n{source}def test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"].marked is marked


def test_a_foreign_mark_owner_is_not_a_pytest_mark(tmp_path: Path):
    src = "import foo\n@foo.mark.integration\n@foo.mark.skip\ndef test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"] == FoundTest(skipped=False, marked=False)


def test_async_test_is_accepted_without_an_async_runner_mark(tmp_path: Path):
    src = "import pytest\npytestmark = pytest.mark.integration\nasync def test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"] == LIVE


def test_test_inside_a_function_is_not_discovered(tmp_path: Path):
    src = "def outer():\n    def test_inner(): ...\ndef test_a(): ...\n"
    assert set(_found(tmp_path, src)) == {"test_x.py::test_a"}


def test_discovery_is_limited_to_one_directory(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "test_deep.py").write_text("def test_deep(): ...\n")
    (tmp_path / "test_top.py").write_text("def test_top(): ...\n")
    assert set(find_tests(tmp_path)) == {"test_top.py::test_top"}


def test_a_function_defined_twice_resolves_to_the_last_definition(tmp_path: Path):
    src = "import pytest\ndef test_a(): ...\n@pytest.mark.skip\ndef test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"].skipped is True


def test_runtime_skip_in_the_body_is_not_detected(tmp_path: Path):
    src = "import pytest\ndef test_a():\n    pytest.skip('later')\n"
    assert _found(tmp_path, src)["test_x.py::test_a"].skipped is False


def test_class_based_tests_are_not_discovered(tmp_path: Path):
    src = "import pytest\nclass TestK:\n    @pytest.mark.skip\n    def test_a(self): ...\n"
    assert _found(tmp_path, src) == {}


@pytest.mark.parametrize(
    ("source", "marked"),
    [
        ("pytestmark = pytest.mark.integration\n", True),
        ("pytestmark = [pytest.mark.slow, pytest.mark.integration]\n", True),
        ("pytestmark = mark.integration\n", True),
        ("pytestmark = pytest.mark.slow\n", False),
        ("", False),
    ],
)
def test_integration_marker_in_module_pytestmark(tmp_path: Path, source: str, marked: bool):
    src = f"import pytest\nfrom pytest import mark\n{source}def test_a(): ...\n"
    assert _found(tmp_path, src)["test_x.py::test_a"].marked is marked


def test_integration_marker_on_the_function(tmp_path: Path):
    src = "import pytest\n@pytest.mark.integration\ndef test_a(): ...\ndef test_b(): ...\n"
    found = _found(tmp_path, src)
    assert found["test_x.py::test_a"].marked is True
    assert found["test_x.py::test_b"].marked is False


def test_real_placeholders_are_detected_as_skipped():
    tests = find_tests()
    assert tests["test_acceptance.py::test_env_creds_happy_path"].skipped is True
    assert tests["test_acceptance.py::test_env_show_happy_path"].skipped is False
    assert all(t.marked for t in tests.values())


# --- main() --------------------------------------------------------------------------


@pytest.fixture
def backlog_copy(tmp_path: Path) -> Path:
    path = tmp_path / "BACKLOG.md"
    shutil.copy(BACKLOG_PATH, path)
    return path


def test_main_prints_the_table_with_markers_by_default(backlog_copy: Path, capsys):
    before = backlog_copy.read_bytes()
    assert main([], backlog_path=backlog_copy) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"{START_MARKER}\n") and out.endswith(f"{END_MARKER}\n")
    assert "Integration test coverage: " in out
    assert backlog_copy.read_bytes() == before


def test_main_write_rewrites_only_the_block_of_the_given_file(backlog_copy: Path, capsys):
    text = backlog_copy.read_text(encoding="utf-8")
    start = text.index(START_MARKER) + len(START_MARKER)
    end = text.index(END_MARKER)
    backlog_copy.write_text(text[:start] + "\nstale\n" + text[end:], encoding="utf-8")
    real_before = BACKLOG_PATH.read_bytes()
    assert main(["--write"], backlog_path=backlog_copy) == 0
    assert backlog_copy.read_text(encoding="utf-8") == text
    assert BACKLOG_PATH.read_bytes() == real_before
    assert "updated" in capsys.readouterr().out


def _stale(text: str) -> str:
    start = text.index(START_MARKER) + len(START_MARKER)
    end = text.index(END_MARKER)
    nl = "\r\n" if text.startswith("\r\n", start) else "\n"
    return text[:start] + nl + "stale" + nl + text[end:]


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_main_write_preserves_the_files_newline_style(backlog_copy: Path, newline: str):
    lf = BACKLOG_PATH.read_bytes().decode("utf-8")
    assert "\r" not in lf
    good = lf.replace("\n", newline).encode("utf-8")
    stale = _stale(good.decode("utf-8")).encode("utf-8")
    backlog_copy.write_bytes(stale)
    start = stale.index(START_MARKER.encode()) + len(START_MARKER)
    end = stale.index(END_MARKER.encode())

    assert main(["--write"], backlog_path=backlog_copy) == 0
    first = backlog_copy.read_bytes()
    new_end = first.index(END_MARKER.encode())
    assert first[:start] == stale[:start]  # bytes before the start marker
    assert first[new_end:] == stale[end:]  # bytes from the end marker on
    assert first == good  # the rendered block uses the file's newline
    if newline == "\r\n":
        assert first.count(b"\r\n") == first.count(b"\n")  # no bare LF anywhere

    assert main(["--write"], backlog_path=backlog_copy) == 0  # idempotent
    assert backlog_copy.read_bytes() == first


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_check_accepts_a_published_block_in_either_newline_style(newline: str):
    text = f"{ROWS}{START_MARKER}\n{render_table(GOOD, COMMANDS)}\n{END_MARKER}\n"
    text = text.replace("\n", newline)
    assert table_problems(text, GOOD, COMMANDS) == []
    assert backlog_row_problems(text, GOOD) == []
    assert replace_block(text, GOOD, COMMANDS) == text


def test_main_write_refuses_when_problems_exist(backlog_copy: Path, monkeypatch, capsys):
    monkeypatch.setattr(command_coverage, "COVERAGE", command_coverage.COVERAGE[1:])
    before = backlog_copy.read_bytes()
    assert main(["--write"], backlog_path=backlog_copy) == 1
    assert "has no entry in COVERAGE" in capsys.readouterr().err
    assert backlog_copy.read_bytes() == before


def test_main_write_refuses_on_an_unresolved_backlog_row(backlog_copy: Path, capsys):
    text = backlog_copy.read_text(encoding="utf-8").replace("\n| 9 | ", "\n| 90 | ")
    backlog_copy.write_text(text, encoding="utf-8")
    assert main(["--write"], backlog_path=backlog_copy) == 1
    assert "row 9 is not in the prioritised table" in capsys.readouterr().err
    assert backlog_copy.read_text(encoding="utf-8") == text


def test_main_reports_malformed_markers_without_a_traceback(backlog_copy: Path, capsys):
    text = backlog_copy.read_text(encoding="utf-8").replace(END_MARKER, "")
    backlog_copy.write_text(text, encoding="utf-8")
    assert main(["--write"], backlog_path=backlog_copy) == 1
    err = capsys.readouterr().err
    assert "cannot update" in err and "markers" in err and "Traceback" not in err
    assert backlog_copy.read_text(encoding="utf-8") == text
