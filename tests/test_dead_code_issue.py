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
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from dead_code_issue import (  # noqa: E402
    FAILURE_MARKER,
    GENERATED_END,
    GENERATED_START,
    REVIEW_MARKER,
    _markdown,
    main,
    update,
)
from dead_code_report import build_report  # noqa: E402


class MockGitHub:
    def __init__(self, issues=None):
        self.data = issues or []
        self.calls = []

    def issues(self):
        self.calls.append(("list",))
        return self.data

    def create(self, title, body):
        self.calls.append(("create", title, body))

    def edit(self, number, **data):
        self.calls.append(("edit", number, data))


def report(revision="abc", candidates=None):
    candidates = candidates or []
    return {
        "schema_version": 1,
        "revision": "a" * 40,
        "roots": ["pathmc", "tests", "scripts", "benchmarks"],
        "candidates": candidates,
        "full_scan": [
            {
                "path": item["path"],
                "line": item["line"],
                "name": item["symbol"],
                "kind": item["kind"],
                "confidence": item["confidence"],
            }
            for item in candidates
        ],
        "scanned_file_count": 4,
    }


def candidate(line=10):
    return {
        "id": "stable-id",
        "path": "pathmc/foo.py",
        "scope": "",
        "line": line,
        "url": f"https://example/{line}",
        "kind": "function",
        "symbol": "unused",
        "confidence": 100,
    }


def issue(title, marker, body="", number=1):
    return {
        "number": number,
        "title": title,
        "body": marker + body,
        "user": {"login": "github-actions[bot]"},
        "state": "open",
    }


def test_first_candidates_create_review_issue():
    gh = MockGitHub()
    update(report(candidates=[candidate()]), False, False, "run", gh, lambda _: None)
    assert gh.calls[1][0:2] == ("create", "Weekly dead-code review")
    assert REVIEW_MARKER in gh.calls[1][2]


def test_pr1_report_json_creates_issue_through_mocked_github():
    pr1_report = json.loads(
        json.dumps({
            **report(),
            "candidates": [
                {
                    "id": "d1f2fc57bc539ea4",
                    "path": "pathmc/checks/placebo_in_time.py",
                    "scope": "PlaceboInTime._get_fold_data",
                    "kind": "method",
                    "symbol": "_get_fold_data",
                    "line": 999,
                    "confidence": 60,
                    "url": "https://github.com/pymc-labs/pathmc/blob/"
                    + "a" * 40
                    + "/pathmc/checks/placebo_in_time.py#L999",
                }
            ],
            "full_scan": [
                {
                    "path": "pathmc/checks/placebo_in_time.py",
                    "line": 999,
                    "name": "_get_fold_data",
                    "kind": "method",
                    "confidence": 60,
                }
            ],
        })
    )
    gh = MockGitHub()
    update(pr1_report, False, False, "run", gh, lambda _: None)
    assert gh.calls[-1][0:2] == ("create", "Weekly dead-code review")
    assert "_get_fold_data" in gh.calls[-1][2]


def test_actual_pr1_scanner_json_drives_cli_issue_lifecycle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    roots = tuple(Path(name) for name in ("pathmc", "tests", "scripts", "benchmarks"))
    for root in roots:
        root.mkdir()
    source = roots[0] / "module.py"
    source.write_text("def _possibly_unused():\n    return 1\n")
    report_json = json.dumps(build_report("a" * 40, roots=roots))
    (tmp_path / "dead-code-report.json").write_text(report_json)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "pymc-labs/pathmc")
    monkeypatch.setenv("GITHUB_RUN_ID", "55")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setattr("sys.argv", ["dead_code_issue.py"])
    saved = json.loads(report_json)
    assert saved["roots"] == ["pathmc", "tests", "scripts", "benchmarks"]
    assert len(saved["candidates"]) == 1
    gh = MockGitHub()
    monkeypatch.setattr("dead_code_issue.GitHub", lambda _: gh)
    assert main() == 0
    created = gh.calls[-1][2]
    prior = issue(
        "Renamed title",
        REVIEW_MARKER,
        "\n" + created.split(REVIEW_MARKER, 1)[1],
        number=9,
    )
    gh = MockGitHub([prior])
    monkeypatch.setattr("dead_code_issue.GitHub", lambda _: gh)
    assert main() == 0
    assert not any(call[0] in {"edit", "create"} for call in gh.calls)


def test_workflow_uses_matching_artifact_and_pathmc_dependency_group():
    workflow = Path(".github/workflows/dead-code.yml").read_text()
    artifact = "dead-code-report-${{ github.run_id }}-${{ github.run_attempt }}"
    assert workflow.count(f"name: {artifact}") == 2
    assert "uv sync --locked --group dev" in workflow
    assert "--extra dev" not in workflow
    assert "--summary-only" in workflow


def test_repeated_candidates_and_line_movement_leave_issue_untouched():
    prior = issue(
        "Weekly dead-code review",
        REVIEW_MARKER,
        '\n<!-- candidates-json:[{"id": "stable-id", "line": 10}] -->',
    )
    gh = MockGitHub([prior])
    update(report(candidates=[candidate(25)]), False, False, "run", gh, lambda _: None)
    assert not any(call[0] in {"edit", "create"} for call in gh.calls)


def test_candidate_change_updates_and_empty_set_closes_review():
    prior = issue(
        "Weekly dead-code review", REVIEW_MARKER, "\n<!-- candidates-json:[] -->"
    )
    gh = MockGitHub([prior])
    update(report(candidates=[candidate()]), False, False, "run", gh, lambda _: None)
    assert gh.calls[-1][0] == "edit"
    gh = MockGitHub([issue("Weekly dead-code review", REVIEW_MARKER)])
    update(report(), False, False, "run", gh, lambda _: None)
    assert gh.calls[-1] == ("edit", 1, {"state": "closed"})


def test_failure_then_recovery_tracks_separate_issue():
    gh = MockGitHub()
    update(None, True, False, "run", gh, lambda _: None)
    assert gh.calls[-1][1] == "Weekly dead-code scan failing"
    failure = issue("Weekly dead-code scan failing", FAILURE_MARKER)
    gh = MockGitHub([failure])
    update(report(), False, False, "run", gh, lambda _: None)
    assert gh.calls[-1] == ("edit", 1, {"state": "closed"})


def test_manual_dispatch_only_writes_summary():
    gh = MockGitHub()
    summaries = []
    update(report(candidates=[candidate()]), False, True, "run", gh, summaries.append)
    assert gh.calls == []
    assert summaries


def test_validation_rejects_incomplete_reports_before_issue_lookup():
    gh = MockGitHub()
    invalid = report()
    invalid["scanned_file_count"] = 0
    with pytest.raises(ValueError, match="incomplete scan"):
        update(invalid, False, False, "run", gh, lambda _: None)
    assert gh.calls == [("list",)]


def test_markdown_shows_candidate_additions_and_removals_and_preserves_notes():
    previous_candidate = {**candidate(), "id": "old-id", "line": 2}
    previous = issue(
        "Weekly dead-code review",
        REVIEW_MARKER,
        "\n<!-- candidates-json:"
        + json.dumps([previous_candidate])
        + " -->\n<!-- dead-code-generated:end -->\nHuman note",
    )
    body = _markdown(report(candidates=[candidate()]), "run", previous)
    assert "Removed" in body
    assert "Human note" in body
    assert "Added" in body


def test_markdown_preserves_human_notes_before_generated_section():
    previous = issue(
        "A renamed issue title",
        REVIEW_MARKER + "\nHuman note before generated section\n"
        "<!-- dead-code-generated:start -->\n<!-- candidates-json:[] -->\n"
        "<!-- dead-code-generated:end -->",
    )
    body = _markdown(report(candidates=[candidate()]), "run", previous)
    assert body.startswith(REVIEW_MARKER + "\nHuman note before generated section")
    assert body.count(REVIEW_MARKER) == 1


def test_markdown_preserves_indented_human_text_exactly():
    before = "```text\n    keep this indentation\n```\n"
    after = "\n```text\n    keep this too\n```\n"
    previous = issue(
        "Weekly dead-code review",
        REVIEW_MARKER
        + "\n"
        + before
        + GENERATED_START
        + "\n<!-- candidates-json:[] -->\n"
        + GENERATED_END
        + after,
    )
    body = _markdown(report(candidates=[candidate()]), "run", previous)
    assert before in body
    assert body.endswith(after)


def test_repeated_update_keeps_single_review_marker():
    prior = issue(
        "Weekly dead-code review",
        REVIEW_MARKER,
        "\nHuman note\n<!-- dead-code-generated:start -->\n"
        "<!-- candidates-json:[] -->\n<!-- dead-code-generated:end -->",
    )
    body = _markdown(report(candidates=[candidate()]), "run", prior)
    assert body.count(REVIEW_MARKER) == 1


@pytest.mark.parametrize(
    "malformed",
    [
        "[]",
        '{"schema_version": 1}',
        '{"schema_version":1,"revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","roots":["pathmc","tests","scripts","benchmarks"],"scanned_file_count":1,"candidates":[],"full_scan":[{"path":"pathmc/foo.py","line":1,"name":"unused","kind":"variable","confidence":"100"}]}',
    ],
)
def test_malformed_report_opens_failure_issue_without_touching_review(
    tmp_path, monkeypatch, malformed
):
    (tmp_path / "dead-code-report.json").write_text(malformed)
    summary = tmp_path / "summary.md"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr("sys.argv", ["dead_code_issue.py"])
    gh = MockGitHub([issue("Weekly dead-code review", REVIEW_MARKER)])
    monkeypatch.setattr("dead_code_issue.GitHub", lambda _: gh)

    assert main() == 1
    assert gh.calls[0] == ("list",)
    assert gh.calls[1][0:2] == ("create", "Weekly dead-code scan failing")
    assert not any(call[0] == "edit" for call in gh.calls)
    assert "Dead-code report invalid:" in summary.read_text()


def test_managed_issue_matches_marker_and_bot_even_with_null_body_and_other_titles():
    gh = MockGitHub([
        {
            "number": 1,
            "title": "Weekly dead-code review",
            "body": None,
            "user": {"login": "github-actions[bot]"},
            "state": "open",
        },
        issue("Renamed by maintainer", REVIEW_MARKER),
    ])
    update(report(candidates=[candidate()]), False, False, "run", gh, lambda _: None)
    assert gh.calls[-1][0:2] == ("edit", 1)


def test_empty_scan_does_not_close_already_closed_review_issue():
    prior = issue("Weekly dead-code review", REVIEW_MARKER)
    prior["state"] = "closed"
    gh = MockGitHub([prior])
    update(report(), False, False, "run", gh, lambda _: None)
    assert not any(
        call[0] == "edit" and call[2].get("state") == "closed" for call in gh.calls
    )


def test_reporter_artifact_name_matches_workflow_upload_and_download():
    workflow = Path(".github/workflows/dead-code.yml").read_text()
    assert (
        workflow.count(
            "name: dead-code-report-${{ github.run_id }}-${{ github.run_attempt }}"
        )
        == 2
    )
