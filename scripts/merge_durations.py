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
"""Merge the timings and junit reports of separately recorded test groups.

`make record-test-durations` runs each pytest-split group in its own process and
calls this script to produce the single pair of files duration_drift.py reads.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def merge_durations(paths: list[Path]) -> dict[str, float]:
    """Combine durations files, refusing a test recorded in two groups."""
    merged: dict[str, float] = {}
    for path in paths:
        durations = json.loads(path.read_text())
        repeated = sorted(merged.keys() & durations.keys())
        if repeated:
            raise ValueError(
                f"{len(repeated)} tests were recorded in more than one group, "
                f"starting with {repeated[0]}. Record every group from the same "
                "starting timings."
            )
        merged.update(durations)
    return merged


def merge_junit(paths: list[Path]) -> ET.ElementTree:
    """Collect the test suites of every report under one root."""
    root = ET.Element("testsuites")
    for path in paths:
        root.extend(ET.parse(path).getroot().iter("testsuite"))
    return ET.ElementTree(root)


def main(argv: list[str] | None = None) -> int:
    """Merge ``<path>.1`` to ``<path>.N`` into ``<path>`` for both file kinds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--durations", type=Path, required=True)
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--groups", type=int, required=True)
    args = parser.parse_args(argv)

    def parts(path: Path) -> list[Path]:
        return [Path(f"{path}.{group}") for group in range(1, args.groups + 1)]

    try:
        durations = merge_durations(parts(args.durations))
        junit = merge_junit(parts(args.junit))
    except (OSError, ValueError, ET.ParseError) as exc:
        print(exc, file=sys.stderr)
        return 1
    args.durations.write_text(json.dumps(durations, sort_keys=True, indent=4))
    junit.write(args.junit, encoding="utf-8", xml_declaration=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
