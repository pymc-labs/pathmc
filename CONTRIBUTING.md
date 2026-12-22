# Guidelines for Contributing

pathmc welcomes contributions from users, researchers, and developers interested in Bayesian path analysis and structural causal modeling. These guidelines describe how to set up a local development environment, open useful issues, and prepare pull requests that are easy to review.

## Quick Start

The development environment is managed with [uv](https://docs.astral.sh/uv/), a fast Python package and project manager that replaces the old conda-based setup. [Install uv](https://docs.astral.sh/uv/getting-started/installation/) first if you don't have it. After forking this repository on GitHub, get up and running in a few commands:

```bash
git clone git@github.com:<your-github-handle>/pathmc.git
cd pathmc
make setup
make test-fast
```

Common contributor commands are collected in the root `Makefile`; run `make help` to list the available setup, lint, test, docs, and build targets. The targets are thin aliases over the underlying `uv` commands (for example `make setup` runs `uv sync --all-extras` plus the hook install, and `make test-fast` runs `uv run pytest -x -v -m "not slow and not nightly"`), so you can read the `Makefile` to see the exact command behind each alias.

`make setup` runs `uv sync --all-extras`, which reads `pyproject.toml` and `uv.lock`, then creates a project virtual environment at `.venv/` containing the correct Python (per `.python-version`), pathmc installed in editable mode, the default `dev` dependency group, and every dependency from the `docs` and `samplers` extras. It then installs the pre-commit hooks with `uv run prek install -f`. You do not need to `source .venv/bin/activate` or otherwise activate the environment by hand: the `Makefile` targets prefix commands with `uv run`, which runs them inside `.venv/` (syncing first if anything is stale). If you need a command without a target, prefix it with `uv run` yourself (for example `uv run pytest` or `uv run python -c "import pathmc"`).

## Opening issues

Please file bugs, feature requests, and documentation issues in the [GitHub issue tracker](https://github.com/pymc-labs/pathmc/issues). Before opening a new issue, search existing issues and pull requests for related work so discussion stays consolidated.

Usage questions can also start as issues while the project is young; if GitHub Discussions are enabled later, usage questions should move there and the issue tracker should stay focused on bugs and planned enhancements.

## Use of agents

Pull requests with agent-generated code are welcome, but contributors are responsible for understanding, testing, and maintaining the code they submit. See [AGENTS.md](https://github.com/pymc-labs/pathmc/blob/main/AGENTS.md) for repository-specific guidance used by maintainers and coding agents.

The repository ships five [Great Docs Agent Skills](https://posit-dev.github.io/great-docs/) under `.agents/skills/`: `great-docs`, `configure-site`, `write-user-guide`, `revise-docstrings`, and `author-skills`. They are checked in and pinned via `skills-lock.json`; you do not need to install anything to use them. To refresh them against the latest upstream skills, run `npx skills add https://posit-dev.github.io/great-docs/` from the repo root and commit the result. The Great Docs wheel does not bundle these repository-specific companion skills, so use the skills CLI for the refresh.

pathmc itself ships a curated agent skill at `pathmc/skills/pathmc/SKILL.md`, bundled inside the wheel. Users (not contributors — agents working in this repo see the source file directly) can install it into their own projects with `npx skills add pymc-labs/pathmc --skill pathmc`, which `skills.sh.json` points at `pathmc/skills/`, or with `great-docs skill install pathmc` and keep it fresh with `great-docs skill check --update`, which compares the installed copy's content hash against the installed pathmc package. The same file is also published on the docs site via the `skill` section of `great-docs.yml`.

## Contributing code via pull requests

The preferred workflow is to fork the repository, clone your fork locally, and develop on a feature branch. Keep pull requests focused on one issue or behavior change, include tests and documentation when appropriate, and explain the user-facing reason for the change in the pull request description. A first pull request also needs a maintainer assignment. See [First pull requests](#first-pull-requests).

### First pull requests

This is the policy enforced by [`.github/workflows/first-pr-assignment.yml`](https://github.com/pymc-labs/pathmc/blob/main/.github/workflows/first-pr-assignment.yml). A pull request is a review obligation. We accept a first pull request for review when a maintainer has assigned that author to an issue in this repository that the pull request fixes. The check applies when the pull request API reports `author_association` as `FIRST_TIMER`, `FIRST_TIME_CONTRIBUTOR`, or `NONE`. A member token sees the first two values for a new author. The workflow token sees `NONE` for those authors, and it still sees `MEMBER`, `OWNER`, `COLLABORATOR`, or `CONTRIBUTOR` for everyone else. It does not flag those established roles, and it does not flag bot actors.

Commenting "I will take this" is not an assignment. Opening an issue and a pull request together is not an assignment. The pull request must name the issue with a closing keyword, for example `Fixes #123`, in the description or a commit message. A bare `#123` does not close the issue. A link to another repository does not count. The assignee match ignores case.

The automatic check adds a `spam?` label and one policy comment. That label is a triage flag, not a rejection. A maintainer removes it by hand. Re-running the workflow does not post a second comment. The workflow does not close the pull request.

### GitHub Actions event policy for pull_request_target

Since 2 December 2026 GitHub blocks the `pull_request_target` event by default in public repositories that have no Actions event policy ([GitHub docs](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target#default-policy-for-pull_request_target)). A blocked run ends as `startup_failure` with no jobs, and `gh run view` blames the workflow file even though the file is fine. `first-pr-assignment.yml`, `pr-closing-issue-labels.yml`, and `welcome.yml` need this event because they label and comment on pull requests from forks, which the read-only `pull_request` token cannot do. None of them checks out or runs pull request code.

The policy that allows them is kept in [`.github/actions-policies/pull-request-target.json`](https://github.com/pymc-labs/pathmc/blob/main/.github/actions-policies/pull-request-target.json). GitHub does not read this file. A repository admin applies it under Settings > Actions > Policies, or with:

```bash
gh api -X POST -H "X-GitHub-Api-Version: 2026-03-10" repos/pymc-labs/pathmc/actions/policies --input .github/actions-policies/pull-request-target.json
```

To change an existing policy, send `PUT repos/pymc-labs/pathmc/actions/policies/<policy id>` with the fields to change ([REST docs](https://docs.github.com/en/rest/actions/policies)).

An event policy is an allowlist for the workflows it targets, so keep it scoped to these files by path and list every event they use: `welcome.yml` also runs on `issues`. A policy that targets every workflow and allows only `pull_request_target` would block the `pull_request` and `push` runs of CI. Organization and repository policies add to each other's restrictions, so a repository policy cannot loosen an organization one.

`tests/test_actions_event_policy.py` checks that the JSON file targets exactly the workflows that use `pull_request_target` and allows every event they use. When a workflow starts or stops using the event, or adds another trigger, update the JSON file in the same pull request and have an admin apply the change after it merges.

## Local development steps

Fork the [project repository](https://github.com/pymc-labs/pathmc), clone your fork, and add the upstream repository:

```bash
git clone git@github.com:<your-github-handle>/pathmc.git
cd pathmc
git remote add upstream git@github.com:pymc-labs/pathmc.git
```

Create a feature branch for your work:

```bash
git checkout -b my-feature
```

Create the development environment and install the pre-commit hooks:

```bash
make setup
```

Update an existing environment after pulling changes that touch dependencies:

```bash
uv sync --all-extras
```

Dependencies and their version constraints are declared in `pyproject.toml` under `[project].dependencies` (the runtime stack, including the `pymc>=6.0,<7` and matching `pytensor>=3.0,<4` pins), `[dependency-groups]` (the `dev` tools), and `[project.optional-dependencies]` (the `docs` and `samplers` extras). Edit those lists to add or bump a dependency. The `uv.lock` lockfile then pins exact resolved versions for reproducible contributor environments; `uv sync` updates it automatically after `pyproject.toml` changes, and the updated lockfile should be committed alongside the metadata edit.

Run fast tests only, excluding slow MCMC sampling tests:

```bash
make test-fast
```

Run the per-commit suite, including slow integration tests and excluding nightly Tier 5, and report coverage:

```bash
make test
```

`make test` measures line and branch coverage of `pathmc` and fails if total coverage drops below the `fail_under` threshold in `pyproject.toml` (`[tool.coverage.report]`). Locally that is one run, and it stops at the first failure. CI runs the same selection, including slow MCMC and the small fuzz budget, on four computers with [pytest-split](https://github.com/jerry-git/pytest-split). Each computer still uses the cores it has. A computer does not stop at the first failure, and it does not enforce the coverage threshold alone. The required `test` check fails if any computer fails, then combines coverage and enforces that same threshold. Timings live in `.test_durations`. A new test still runs if it is missing from that file; it is treated as average length. A weekly job records a fresh full run on GitHub's computer and opens a pull request only when the slowest group's estimated total test time would move by at least 2 minutes. That estimate is the sum pytest-split uses, not the wall clock. It never pushes straight to `main`. Nightly Tier 5 and the larger Hypothesis fuzz budget stay on `make test-nightly`. Coverage is intentionally not collected by `make test-fast` or by single-file gate runs, so those stay fast and never trip the threshold on a partial run.

Run a targeted milestone or module test while iterating:

```bash
uv run pytest tests/test_parse.py -x -v
```

Check formatting, linting, and types before opening a pull request:

```bash
make check_lint
```

To apply automatic lint and format fixes by running the pre-commit hooks:

```bash
make lint
```

Ruff and mypy run from the project's locked environment in both commands and in pre-commit hooks. They do not install another set of typing dependencies in an isolated hook environment. Mypy checks the whole package even when only one source file is staged. Validation uses `uv run --locked --all-extras`, so a stale lockfile fails instead of silently selecting new tool versions. `make lint` prints the selected tool versions. CI calls `make lint`, and calls `make test-shard` on each of the four split jobs. `make test` stays the local one-computer run.

Run both CI lint and per-commit test gates on the current checkout with:

```bash
make check
```

GitHub validates a pull request's **merge commit**, which can include target-branch changes absent from the feature head. For an existing PR, commit your changes, check out its branch, and run:

```bash
make check-pr PR=546
```

This fetches the PR and current target branch, then runs `make check` in a disposable worktree. When the checkout matches the pushed head and GitHub's merge ref is current, it validates that exact merge commit. For committed unpublished descendants, or while GitHub's merge ref is stale, it creates and clearly labels a local merge preview. It never pushes or changes your checkout. Uncommitted changes, merge conflicts, a different PR branch, validation failures, and inputs advancing during validation all fail the command. A record of the head, base, merge commit, source tree, and outcome is saved in `.scratch/ci-preflight/last-run.json`; rerun if the candidate or target branch changes.

Before creating a new PR, use `make check-merge BASE=main` to preview the committed candidate merged into the current remote target branch. This uses the same validation and worktree isolation without requiring a PR number. Override `REMOTE=upstream` for a fork, and set `BASE` to the intended target branch.

This aligns source inputs, tool versions, and lint/test commands. Local platform-specific behavior can still differ from Ubuntu CI. Documentation and distribution jobs remain separate checks; use `make docs` and `make check-build` when those are relevant. `make test-nightly` remains outside the per-commit gate.

## Pull request checklist

- Link the issue being addressed, preferably with `Closes #<issue-number>` in the pull request description.
- Add or update tests for user-facing behavior changes.
- Update documentation, examples, or README content when behavior or setup instructions change.
- Run relevant targeted tests while iterating, then `make check-pr PR=<number>` for an existing PR or `make check-merge BASE=main` for a new one. Repeat if the candidate or target branch changes. Pull requests run the same per-commit test scope, including slow MCMC and the small fuzz budget, and excluding nightly Tier 5 and the larger fuzz budget. That scope is split across four computers; the required check still enforces the combined coverage gate.
- Label the pull request before merge so GitHub's generated release notes place it in the correct category; use labels such as `bug`, `documentation`, or `enhancement` when they apply.
- Use `agents` for changes to agent skills, workflows, or repository agent guidance, not merely because an agent wrote the pull request. A more specific label such as `bug` or `documentation` still takes the earlier release-note category.
- Mark work-in-progress pull requests as drafts until the implementation and test plan are ready for review.

## Building the documentation locally

The documentation site is built with [Great Docs](https://posit-dev.github.io/great-docs/), with [Quarto](https://quarto.org/docs/get-started/) as the underlying renderer. Install Quarto separately before running the docs commands.

The `pathmc` Jupyter kernel is registered automatically by `make setup`, `make docs`, `make freeze-page`, and `make refreeze-docs` (executable pages declare `jupyter: pathmc`). To register it manually:

```bash
make jupyter-kernel
```

Build the static site to `great-docs/_site/` from the project root:

```bash
make docs
```

`make docs` renders HTML from the committed `_freeze/` cache. It does not re-execute notebook cells. `make cleandocs` only removes the ephemeral `great-docs/` build directory and leaves `_freeze/` untouched, so `make cleandocs && make docs` still shows the last-frozen outputs.

Preview the docs locally:

```bash
uv run great-docs preview
```

The site uses `freeze: true` to cache notebook outputs in the committed `_freeze/` directory, so ordinary builds never spawn a Jupyter kernel. After editing a single executable page (or changing pathmc behavior that affects that page's rendered output), refresh its cache and commit it:

```bash
make freeze-page PAGE=docs/examples/01-foundations/my_page.qmd
git add _freeze/
```

To re-execute every `.qmd` page after a dependency upgrade or other change that may affect outputs site-wide, run:

```bash
make refreeze-docs
git add _freeze/
```

This wipes `_freeze/`, re-runs every example and user-guide notebook, and prints a reminder to commit `_freeze/`. Expect this to take a long time: many example notebooks run MCMC sampling.

See the "Building the docs" section of [AGENTS.md](https://github.com/pymc-labs/pathmc/blob/main/AGENTS.md) for freeze-cache details and caveats.

## README assets on PyPI

The PyPI project page renders `README.md` and loads its images from absolute `raw.githubusercontent.com/.../main/docs/assets/...` URLs at **view** time, not from the sdist. Do not rename or relocate `docs/assets/logo_light.png`, `logo_dark.png`, or `contributors.svg` without updating `README.md`; if those paths disappear from `main`, images break on PyPI for every previously published release. PyPI currently has no dark-mode toggle, so the README uses a `<picture>` block for GitHub (light/dark logos) with a light-background fallback for PyPI.

## Releasing

`make release-patch`, `make release-minor`, and `make release-major` open a pull request that bumps `[project].version` in `pyproject.toml`, the `pathmc` entry in `uv.lock` via `uv lock`, and `CITATION.cff` `version` plus `date-released` (the UTC date the pull request is opened). They compute the next `MAJOR.MINOR.PATCH`, create a `release/pathmc-X.Y.Z` branch, commit only those files, push that branch, and open the pull request. They do not commit on `main`, push `main`, or create a tag. Run them from a clean `main` that matches `origin/main`. If the local checkout is ahead of `origin/main` or has diverged, move those commits to another branch and `git reset --hard origin/main` locally. Fast-forward only when the checkout is behind `origin/main`. Do not push `main`. `pathmc.__version__` stays `importlib.metadata.version`; do not add a second version literal.

After that pull request is squash-merged or rebased, and on the same UTC day as `date-released`, run `make release-publish` from a clean `main` that matches `origin/main`. It tags only the merged bump commit and pushes the bare tag (`0.6.1`, not `v0.6.1`) with your stored credentials. It unsets `GITHUB_TOKEN` and `GH_TOKEN` for that push, so a token in the environment cannot authenticate it. It refuses, and names the fix, if `main` is not that bump, if the tag already exists, if the tag would not equal the package version, if a version field is missing, or if `date-released` is not today's UTC date. It does not commit the date change. Tag on the same UTC day the bump pull request is opened. If that day has passed, later commits landed, the version files disagree, or a version field is missing, Protect main cannot rewrite the tip. Open a new bump pull request that moves all three version files to the next version with today's date, then run `make release-publish` on that bump. Do not reset or align `main` to tag the existing version. A parent commit that cannot be parsed cannot be repaired in place either. Do not add a missing field on the merged tip: that commit is not a bump, and Protect main would reject the rewrite.

The tag push creates the GitHub Release with generated notes and starts the PyPI workflow. Test PyPI runs first. The real upload still waits for approval on the `release` environment. Tag protection and the Protect main ruleset are unchanged. Publishing is an admin action.
