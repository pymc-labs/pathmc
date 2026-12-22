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
from __future__ import annotations

import subprocess
import sys
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

SPEC = spec_from_file_location(
    "check_doc_calls", Path(__file__).parents[1] / "scripts" / "check_doc_calls.py"
)
assert SPEC is not None and SPEC.loader is not None
check_doc_calls = module_from_spec(SPEC)
sys.modules[SPEC.name] = check_doc_calls
SPEC.loader.exec_module(check_doc_calls)


def test_extract_page_keeps_code_order_and_original_line_numbers() -> None:
    source = """# Heading

```{python}
import math
```

```python
display_only()
```

~~~~markdown
```{python}
nested_example()
```
~~~~

```{python}
value = math.pi
```
"""

    extracted, count = check_doc_calls.extract_page(source)

    assert count == 2
    assert extracted.splitlines()[3] == "import math"
    assert extracted.splitlines()[17] == "value = math.pi"
    assert "display_only" not in extracted
    assert "nested_example" not in extracted


def test_extract_page_skips_eval_false_chunks() -> None:
    source = """```{python}
#| eval: false
not_executed()
```
```{python, eval=false}
also_not_executed()
```
```{python}
executed()
```
"""

    extracted, count = check_doc_calls.extract_page(source)

    assert count == 1
    assert "executed()" in extracted
    assert "not_executed()" not in extracted
    assert "also_not_executed()" not in extracted


def test_extract_page_keeps_code_with_eval_false_literals_or_comments() -> None:
    source = '''```{python}
api(boguz=True)
label = "eval=false"
# A note about eval: false is not a Quarto cell option.
example = """
#| eval: false
"""
```
'''

    extracted, count = check_doc_calls.extract_page(source)

    assert count == 1
    assert "api(boguz=True)" in extracted
    assert 'label = "eval=false"' in extracted
    assert "#| eval: false" in extracted


def test_extract_page_strips_quarto_fence_indentation() -> None:
    source = "  ```{python}\n  from math import sqrt\n  sqrt(4)\n  ```\n"

    extracted, count = check_doc_calls.extract_page(source)

    assert count == 1
    assert extracted.splitlines()[1:3] == ["from math import sqrt", "sqrt(4)"]


def test_discover_pages_keeps_pages_isolated_and_includes_nested_paths(
    tmp_path: Path,
) -> None:
    root = tmp_path / "docs"
    first = root / "examples" / "same" / "page.qmd"
    second = root / "user_guide" / "same" / "page.qmd"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_text("```{python}\nfirst = 1\n```\n", encoding="utf-8")
    second.write_text("```{python}\nsecond = first\n```\n", encoding="utf-8")

    pages = check_doc_calls.discover_pages(root)

    assert set(pages) == {first, second}
    assert "second = first" in pages[second]
    assert "first = 1" not in pages[second]


def test_check_pages_reports_empty_discovery(tmp_path: Path, capsys) -> None:
    result = check_doc_calls.check_pages({}, tmp_path, sys.executable)

    assert result == 2
    assert "No executable Python Quarto pages" in capsys.readouterr().err


def test_check_pages_reports_checker_process_failure(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    source = tmp_path / "docs" / "examples" / "page.qmd"
    monkeypatch.setattr(check_doc_calls.shutil, "which", lambda _: "/usr/bin/ty")
    monkeypatch.setattr(
        check_doc_calls.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 2, "", "crashed"),
    )

    result = check_doc_calls.check_pages(
        {source: "\n"}, tmp_path / "docs", sys.executable
    )

    assert result == 2
    assert "ty check failed to run" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("call", "rule"),
    [
        ('scm.comparisons("Y", "X", bogus=True)', "unknown-argument"),
        ("scm.comparisons()", "missing-argument"),
        ('scm.comparisons("Y", "X", "extra")', "too-many-positional-arguments"),
    ],
)
def test_ty_reports_call_errors_at_original_quarto_source(
    tmp_path: Path, capsys, call: str, rule: str
) -> None:
    root = tmp_path / "docs"
    page = root / "examples" / "probe.qmd"
    source = (
        "```{python}\nimport pathmc\nscm = pathmc.model('Y ~ X')\n```\n\n"
        f"```{{python}}\n{call}\n```\n"
    )
    code, _ = check_doc_calls.extract_page(source)

    result = check_doc_calls.check_pages({page: code}, root, sys.executable)
    output = capsys.readouterr().out

    assert result == 1
    assert f"error[{rule}]" in output
    assert f"{page}:7:" in output


def test_ty_maps_relative_generated_paths_back_to_quarto_source(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    scratch = Path(__file__).parents[1] / ".scratch"
    scratch.mkdir(exist_ok=True)
    root = tmp_path / "docs"
    page = root / "examples" / "probe.qmd"
    source = (
        "```{python}\nimport pathmc\nscm = pathmc.model('Y ~ X')\n```\n\n"
        "```{python}\nscm.comparisons('Y', 'X', bogus=True)\n```\n"
    )
    code, _ = check_doc_calls.extract_page(source)

    with tempfile.TemporaryDirectory(dir=scratch) as temp_root:
        monkeypatch.setattr(check_doc_calls.tempfile, "tempdir", temp_root)
        result = check_doc_calls.check_pages({page: code}, root, sys.executable)
    output = capsys.readouterr().out

    assert result == 1
    assert f"{page}:7:" in output
    assert "doc-calls-test-temp" not in output
