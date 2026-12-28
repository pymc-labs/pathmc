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
"""Check callable arguments in executable Python chunks in Quarto docs."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

EXECUTABLE_PYTHON = re.compile(r"^\s*\{python(?:\s*[,}])")
FENCE_OPEN = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
EVAL_FALSE_HEADER = re.compile(
    r"(?:^|,)\s*eval\s*=\s*['\"]?false['\"]?\s*(?:,|$)", re.I
)
EVAL_FALSE_OPTION = re.compile(r"^\s*#\s*\|\s*eval\s*:\s*['\"]?false['\"]?\s*$", re.I)


@dataclass(frozen=True)
class Fence:
    marker: str
    info: str
    start: int
    end: int
    indent: int
    body: tuple[str, ...]


def _fences(lines: list[str]) -> list[Fence]:
    fences: list[Fence] = []
    opener: tuple[str, str, int, int] | None = None
    body: list[str] = []
    for index, line in enumerate(lines):
        if opener is None:
            match = FENCE_OPEN.match(line.rstrip("\r\n"))
            if match:
                opener = (match.group(2), match.group(3), index, len(match.group(1)))
                body = []
            continue

        marker, info, start, indent = opener
        stripped = line.rstrip("\r\n")
        if re.match(
            rf"^ {{0,3}}{re.escape(marker[0])}{{{len(marker)},}}\s*$", stripped
        ):
            fences.append(Fence(marker, info, start, index + 1, indent, tuple(body)))
            opener = None
            body = []
        else:
            body.append(line)
    return fences


def _has_disabled_cell_option(body: tuple[str, ...]) -> bool:
    for line in body:
        line = line.rstrip("\r\n")
        if not re.match(r"^\s*#\s*\|", line):
            return False
        if EVAL_FALSE_OPTION.match(line):
            return True
    return False


def extract_page(source: str) -> tuple[str, int]:
    """Return page-sized Python source with original line positions preserved."""
    lines = source.splitlines(keepends=True)
    output = ["\n" if line.endswith(("\n", "\r")) else "" for line in lines]
    executable = 0
    for fence in _fences(lines):
        if not EXECUTABLE_PYTHON.match(fence.info):
            continue
        attributes = fence.info.strip()[1:-1].removeprefix("python").strip()
        if attributes.startswith(","):
            attributes = attributes[1:].strip()
        disabled = EVAL_FALSE_HEADER.search(attributes) or _has_disabled_cell_option(
            fence.body
        )
        if disabled:
            continue
        executable += 1
        for offset, line in enumerate(fence.body, start=fence.start + 1):
            leading_spaces = len(line) - len(line.lstrip(" "))
            output[offset] = line[min(fence.indent, leading_spaces) :]
    return "".join(output), executable


def discover_pages(root: Path) -> dict[Path, str]:
    pages: dict[Path, str] = {}
    for section in (root / "examples", root / "user_guide"):
        for source_path in sorted(section.rglob("*.qmd")):
            source = source_path.read_text(encoding="utf-8")
            python_source, chunks = extract_page(source)
            if chunks:
                pages[source_path] = python_source
    return pages


def check_pages(pages: dict[Path, str], root: Path, python: str) -> int:
    if not pages:
        print(f"No executable Python Quarto pages found under {root}", file=sys.stderr)
        return 2
    checker = shutil.which("ty")
    if checker is None:
        print(
            "Could not find ty; sync the project development dependencies first",
            file=sys.stderr,
        )
        return 2

    with tempfile.TemporaryDirectory(prefix="pathmc-doc-calls-") as temp_dir:
        temp_root = Path(temp_dir)
        generated_to_source: dict[str, str] = {}
        generated_files: list[str] = []
        for source_path, source in pages.items():
            relative = source_path.relative_to(root.parent)
            generated = temp_root / relative.with_suffix(".py")
            generated.parent.mkdir(parents=True, exist_ok=True)
            generated.write_text(source, encoding="utf-8")
            generated_files.append(str(generated))
            generated_to_source[str(generated)] = str(source_path)

        result = subprocess.run(
            [
                checker,
                "check",
                "--python",
                python,
                "--ignore",
                "all",
                "--error",
                "unknown-argument",
                "--error",
                "missing-argument",
                "--error",
                "too-many-positional-arguments",
                *generated_files,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    output = result.stdout + result.stderr
    path_mappings = dict(generated_to_source)
    for generated, source in generated_to_source.items():
        try:
            relative = str(Path(generated).relative_to(Path.cwd()))
        except ValueError:
            continue
        path_mappings[relative] = source
    for generated, source in sorted(
        path_mappings.items(), key=lambda item: len(item[0]), reverse=True
    ):
        output = output.replace(generated, source)
    if result.returncode and "error[" not in output:
        print(
            f"ty check failed to run (exit {result.returncode}):\n{output}",
            file=sys.stderr,
        )
        return result.returncode
    if output:
        print(output, end="" if output.endswith("\n") else "\n")
    elif result.returncode == 0:
        print(f"Checked {len(pages)} executable Quarto pages; no call errors found.")
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs"))
    args = parser.parse_args()
    root = args.root.resolve()
    pages = discover_pages(root)
    return check_pages(pages, root, sys.executable)


if __name__ == "__main__":
    raise SystemExit(main())
