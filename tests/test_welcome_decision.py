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
"""Test the welcome workflow against mocked GitHub responses."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

WORKFLOW = (
    Path(__file__).resolve().parents[1] / ".github" / "workflows" / "welcome.yml"
).read_text(encoding="utf-8")


def _block(key: str) -> str:
    # PyYAML is not a test dependency. Read the step's literal YAML values.
    match = re.search(
        rf"^          {key}: \|\n((?: {{12}}[^\n]*\n|\n)+)", WORKFLOW, re.M
    )
    assert match is not None, key
    return dedent(match[1])


_RUN = """
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const {
  script, event, historyPages = [[]], author = 'ada', actor = author, number = 709,
  repo = {owner: 'pymc-labs', repo: 'pathmc'}, repeats = 1, expectedBody, apiFailure,
} = JSON.parse(readFileSync(0, 'utf8'));
const item = event === 'issues' ? 'issue' : 'pull_request';
const context = {
  eventName: event, actor, repo, issue: {number},
  payload: {[item]: {user: {login: author}}},
};
const thread = {...repo, issue_number: number};
const bot = {login: 'github-actions[bot]'};
const commentPages = [[
  {user: bot, body: 'An unrelated policy comment.'},
  {user: {login: actor}, body: expectedBody},
]];
const calls = [], posts = [], errors = [];
const issues = {
  listForRepo: Symbol('listForRepo'),
  listComments: Symbol('listComments'),
  async createComment(args) {
    calls.push('post');
    posts.push(args);
    commentPages.push([{user: bot, body: '  ' + args.body + '\\n'}]);
  },
};
const github = {
  rest: {issues},
  async paginate(method, args) {
    if (method === issues.listForRepo) {
      calls.push('history');
      assert.deepEqual(args, {...repo, creator: author, state: 'all', per_page: 100});
      if (apiFailure === 'history') throw new Error('History API unavailable');
      return historyPages?.flat();
    }
    calls.push('comments');
    assert.equal(method, issues.listComments);
    assert.deepEqual(args, {...thread, per_page: 100});
    if (apiFailure === 'comments') throw new Error('Comments API unavailable');
    return commentPages.flat();
  },
};
const run = new AsyncFunction('github', 'context', 'core', script);
(async () => {
  for (let index = 0; index < repeats; index++) {
    try {
      await run(github, context, {info() {}});
    } catch (error) {
      errors.push(error.message);
    }
  }
  console.log(JSON.stringify({calls, posts, errors}));
})().catch((error) => { console.error(error); process.exitCode = 1; });
"""


@pytest.fixture(scope="module")
def run_welcome():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the workflow script")

    def run(event: str, **scenario: object) -> dict:
        result = subprocess.run(
            [node, "-e", _RUN],
            input=json.dumps({"script": _block("script"), "event": event, **scenario}),
            env={
                **os.environ,
                "pr_message": _block("pr_message"),
                "issue_message": _block("issue_message"),
            },
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    return run


@pytest.mark.parametrize("event", ["pull_request_target", "issues"])
@pytest.mark.parametrize("history", ["unindexed", "first", "returning"])
def test_welcome_counts_only_earlier_items_of_the_same_type(
    run_welcome, event: str, history: str
) -> None:
    pr = event == "pull_request_target"
    author = "leninworld" if pr and history == "returning" else "newcomer"
    actor = "ada"
    message = "pr_message" if pr else "issue_message"
    body = _block(message).replace("{actor}", actor)
    same_kind = {"pull_request": {}} if pr else {}
    other_kind = {} if pr else {"pull_request": {}}
    history_pages = []
    if history != "unindexed":
        history_pages = [[{"number": 709, **same_kind}, {"number": 710, **same_kind}]]
        earlier = same_kind if history == "returning" else other_kind
        history_pages.append([{"number": 554, **earlier}])
    result = run_welcome(
        event,
        historyPages=history_pages,
        author=author,
        actor=actor,
        expectedBody=body,
        repeats=1 if history == "returning" else 2,
    )
    if history == "returning":
        assert result == {"posts": [], "calls": ["history"], "errors": []}
    else:
        assert result == {
            "posts": [
                {
                    "owner": "pymc-labs",
                    "repo": "pathmc",
                    "issue_number": 709,
                    "body": body,
                }
            ],
            "calls": ["history", "comments", "post", "history", "comments"],
            "errors": [],
        }


def test_earlier_closed_unmerged_pr_prevents_welcome(run_welcome) -> None:
    result = run_welcome(
        "pull_request_target",
        author="NathanielF",
        number=775,
        historyPages=[
            [{"number": 775, "pull_request": {}}],
            [{"number": 774, "state": "closed", "pull_request": {"merged_at": None}}],
        ],
    )
    assert result == {"posts": [], "calls": ["history"], "errors": []}


@pytest.mark.parametrize(
    ("event", "scenario", "calls", "message"),
    [
        ("pull_request", {}, [], "Unsupported welcome event"),
        ("pull_request_target", {"author": ""}, [], "Incomplete welcome event"),
        ("issues", {"actor": ""}, [], "Incomplete welcome event"),
        ("issues", {"number": None}, [], "Incomplete welcome event"),
        ("issues", {"repo": {}}, [], "Incomplete welcome event"),
        ("issues", {"historyPages": None}, ["history"], None),
        ("issues", {"historyPages": [[{}]]}, ["history"], "no valid number"),
        ("issues", {"apiFailure": "history"}, ["history"], "History API unavailable"),
        (
            "issues",
            {"apiFailure": "comments"},
            ["history", "comments"],
            "Comments API unavailable",
        ),
    ],
)
def test_malformed_events_and_api_failures_do_not_post(
    run_welcome, event: str, scenario: dict, calls: list[str], message: str | None
) -> None:
    result = run_welcome(event, **scenario)
    assert result["posts"] == []
    assert result["calls"] == calls
    (error,) = result["errors"]
    if message is not None:
        assert message in error


def test_workflow_uses_only_a_pinned_script_with_comment_permissions() -> None:
    (action,) = re.findall(r"^ +(?:- )?uses: (\S+)", WORKFLOW, re.M)
    assert re.fullmatch(r"actions/github-script@[0-9a-f]{40}", action)
    assert not re.search(r"^ +(?:- )?run:", WORKFLOW, re.M)
    assert "\npermissions: {}\n" in WORKFLOW
    assert (
        "\n    permissions:\n      issues: write\n      pull-requests: write\n    steps:"
        in WORKFLOW
    )
    assert "head.sha" not in WORKFLOW
    assert "github.event.pull_request.head" not in WORKFLOW
    assert re.findall(
        r"^  (pull_request_target|issues):\n    types: \[opened\]$", WORKFLOW, re.M
    ) == [
        "pull_request_target",
        "issues",
    ]
    assert (
        "welcome-${{ github.event.issue.number || github.event.pull_request.number }}"
        in WORKFLOW
    )
    assert "cancel-in-progress: false" in WORKFLOW


def test_job_excludes_bot_actors() -> None:
    job_if = WORKFLOW.split("if: >-\n", 1)[1].split("    permissions:", 1)[0]
    assert dedent(job_if) == (
        "!contains(github.actor, '[bot]') &&\n"
        "!contains(github.actor, 'dependabot') &&\n"
        "!contains(github.actor, 'renovate')\n"
    )


def test_workflow_keeps_the_welcome_text() -> None:
    pr_message = _block("pr_message")
    issue_message = _block("issue_message")
    for message in (pr_message, issue_message):
        assert message.count("Welcome to pathmc") == 1
        assert "@{actor}" in message
        assert "LinkedIn" not in message
        assert "review your changes soon" not in message
    assert "CONTRIBUTING.md#first-pull-requests" in pr_message
    assert "assignment" in pr_message
    assert "spam?" in pr_message
    assert "first pull request" in pr_message
    assert "first issue" not in pr_message
    assert "first issue" in issue_message
    assert "pull request" not in issue_message
    assert "spam?" not in issue_message
