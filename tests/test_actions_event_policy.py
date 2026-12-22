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
"""Check that the pull_request_target event policy matches the workflows."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
POLICY = REPO_ROOT / ".github" / "actions-policies" / "pull-request-target.json"

# PyYAML is not a direct test dependency, so read the trigger names from the
# `on:` block directly: its keys sit at two spaces of indentation.
_ON_BLOCK = re.compile(r"^on:[ \t]*\n((?:(?:[ \t]+.*|[ \t]*)\n)+)", re.MULTILINE)
_EVENT = re.compile(r"^  ([a-z_]+):", re.MULTILINE)


def _events(path: Path) -> set[str]:
    match = _ON_BLOCK.search(path.read_text(encoding="utf-8"))
    assert match is not None, f"{path.name}: expected a block-style `on:` key"
    return set(_EVENT.findall(match.group(1)))


def test_events_reads_the_triggers_of_a_known_workflow() -> None:
    assert _events(WORKFLOWS / "welcome.yml") == {"pull_request_target", "issues"}


def test_policy_matches_pull_request_target_workflows() -> None:
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    included = set(policy["conditions"]["workflow_path"]["include"])
    (rule,) = policy["rules"]
    assert rule["type"] == "restrict_action_events"
    allowed = set(rule["parameters"]["allowed_events"])

    users = {
        f".github/workflows/{path.name}"
        for path in WORKFLOWS.glob("*.y*ml")
        if "pull_request_target" in _events(path)
    }
    assert included == users

    used = set().union(*(_events(REPO_ROOT / path) for path in included))
    assert used <= allowed
