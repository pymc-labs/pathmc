#   Copyright 2025 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from dead_code_policy import is_candidate
from dead_code_report import (
    _candidate,
    _require_unique_ids,
    _scope,
    build_report,
)


def test_candidate_policy_is_shared_and_scoped() -> None:
    assert is_candidate("pathmc/module.py", "unused", "variable", 100)
    assert is_candidate("pathmc/module.py", "_helper", "function", 60)
    assert not is_candidate("pathmc/module.py", "helper", "function", 60)
    assert not is_candidate("tests/test_module.py", "_helper", "function", 60)
    assert not is_candidate("benchmarks/run.py", "unused", "variable", 100)


def test_candidate_identity_does_not_depend_on_line_number(tmp_path: Path) -> None:
    source = tmp_path / "example.py"
    source.write_text("def helper():\n    pass\n", encoding="utf-8")
    item = SimpleNamespace(
        name="helper",
        filename=str(source),
        first_lineno=1,
        typ="function",
        confidence=60,
    )
    first = _candidate(item, "abc123")
    source.write_text("\n" * 98 + "def helper():\n    pass\n", encoding="utf-8")
    item.first_lineno = 99
    second = _candidate(item, "abc123")

    assert first["id"] == second["id"]
    assert first["line"] == 1
    assert second["line"] == 99
    assert first["url"].endswith("#L1")


def test_scope_names_nested_definitions(tmp_path: Path) -> None:
    source = tmp_path / "example.py"
    source.write_text(
        "class Example:\n    def _helper(self):\n        pass\n", encoding="utf-8"
    )

    assert _scope(source, 3) == "Example._helper"


def test_test_and_benchmark_references_keep_symbol_out_of_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = ("pathmc", "tests", "scripts", "benchmarks")
    for root in roots:
        directory = tmp_path / root
        directory.mkdir()
        (directory / "module.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "pathmc" / "module.py").write_text(
        "def _from_test():\n    return 'term'\n"
        "def _from_benchmark():\n    return 'term'\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "module.py").write_text(
        "from pathmc.module import _from_test\n_from_test()\n",
        encoding="utf-8",
    )
    (tmp_path / "benchmarks" / "module.py").write_text(
        "from pathmc.module import _from_benchmark\n_from_benchmark()\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    report = build_report("abc123")

    assert report["scanned_file_count"] == 4
    assert report["candidates"] == []
    assert report["revision"] == "abc123"


def test_report_rejects_empty_production_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for root in ("pathmc", "tests", "scripts", "benchmarks"):
        directory = tmp_path / root
        directory.mkdir()
        if root != "pathmc":
            (directory / "module.py").write_text("value = 1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="production scan root"):
        build_report("abc123")


def test_report_rejects_missing_scan_root(tmp_path: Path) -> None:
    package = tmp_path / "pathmc"
    package.mkdir()
    (package / "module.py").write_text("value = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Scan root does not exist"):
        build_report(
            "abc123",
            roots=(
                package,
                tmp_path / "tests",
                tmp_path / "scripts",
                tmp_path / "benchmarks",
            ),
        )


def test_report_fails_when_vulture_rejects_an_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for root in ("pathmc", "tests", "scripts", "benchmarks"):
        directory = tmp_path / root
        directory.mkdir()
        (directory / "module.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "pathmc" / "invalid.py").write_text(
        "value = 1  # type:\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="Vulture rejected"):
        build_report("abc123")


def test_unreachable_candidate_identity_distinguishes_duplicate_blocks(
    tmp_path: Path,
) -> None:
    source = tmp_path / "example.py"
    source.write_text(
        "if False:\n    print('first')\nif False:\n    print('second')\n",
        encoding="utf-8",
    )
    first = SimpleNamespace(
        name="if",
        filename=str(source),
        first_lineno=1,
        last_lineno=2,
        typ="unreachable_code",
        confidence=100,
    )
    second = SimpleNamespace(
        name="if",
        filename=str(source),
        first_lineno=3,
        last_lineno=4,
        typ="unreachable_code",
        confidence=100,
    )

    assert _candidate(first, "abc123")["id"] != _candidate(second, "abc123")["id"]


def test_report_rejects_duplicate_candidate_ids() -> None:
    with pytest.raises(ValueError, match="identities are ambiguous"):
        _require_unique_ids([{"id": "same"}, {"id": "same"}])
