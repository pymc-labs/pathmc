#################################################################################
# GLOBALS                                                                       #
#################################################################################

PACKAGE_NAME = pathmc
BUILD_CHECK_DIR = .build-check
VENV_JUPYTER := $(CURDIR)/.venv/share/jupyter
UV_RUN = uv run --locked --all-extras
# Release targets must not discover the project. --locked and --frozen both
# exit before the script when uv.lock has no pathmc member or pyproject.toml
# cannot be parsed, and that failure says to run `uv lock`. Protect main
# cannot commit that lock. --no-project --no-config starts the stdlib script
# without reading the project, so the script's named fix is what Make prints.
# The script runs `uv lock` only after it has switched to the release branch.
UV_RUN_RELEASE = uv run --no-project --no-config
REMOTE ?= origin
REFREEZE_QMD_PAGES := $(shell find docs/examples docs/user_guide -name '*.qmd' | sort)

#################################################################################
# COMMANDS                                                                      #
#################################################################################

.PHONY: setup lint check_lint check check-pr check-merge dead-code check-doc-calls test-fast test test-shard record-test-durations test-nightly jupyter-kernel docs freeze-page refreeze-docs cleandocs build check-build release-patch release-minor release-major release-publish help

setup: ## Set up the complete development environment (uv)
	uv sync --all-extras
	uv run prek install -f
	$(MAKE) jupyter-kernel
	@echo "Development environment ready!"

jupyter-kernel: ## Register the pathmc Jupyter kernel for Quarto execution
	uv run python -m ipykernel install --sys-prefix --name pathmc --display-name pathmc

lint: ## Run prek hooks, applying fixes
	$(UV_RUN) python -c 'import platform; from importlib.metadata import version; print("Python", platform.python_version(), *(f"{name}={version(name)}" for name in ("prek", "ruff", "mypy", "narwhals", "numpy", "pandas-stubs")))'
	$(UV_RUN) prek run --all-files

check_lint: ## Check formatting, linting, and types without making changes
	$(UV_RUN) ruff check .
	$(UV_RUN) ruff format --diff --check .
	$(UV_RUN) mypy --ignore-missing-imports

check: ## Run the shared CI lint and per-commit test gates on this checkout
	uv sync --all-extras --locked
	$(MAKE) lint
	$(MAKE) test

check-pr: ## Validate a PR merge candidate in a disposable worktree (PR=number)
	@test -n "$(PR)" || { echo "Usage: make check-pr PR=number"; exit 1; }
	$(UV_RUN) python scripts/check_pr.py --pr "$(PR)"

check-merge: ## Validate a new branch against its target before publishing (BASE=main)
	@test -n "$(BASE)" || { echo "Usage: make check-merge BASE=main [REMOTE=origin]"; exit 1; }
	$(UV_RUN) python scripts/check_pr.py --base "$(BASE)" --remote "$(REMOTE)"

dead-code: ## Print the full Vulture scan and scoped review candidates
	$(UV_RUN) python scripts/dead_code_report.py --revision "$$(git rev-parse HEAD)"

check-doc-calls: ## Check API call arguments in executable Quarto Python chunks
	$(UV_RUN) python scripts/check_doc_calls.py

TEST_ENV = OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# One xdist worker per logical CPU; -n auto counts physical cores
# instead (psutil is installed through the test extra), which can be
# fewer than the runner's vCPUs. --dist loadfile keeps a file's
# tests, and so its module fixtures, on one worker: loadscope or the
# default load spread a file over workers, so each one rebuilds those
# fixtures, and on a cold compile cache that is minutes per file.

test-fast: ## Run fast tests, excluding slow MCMC tests and nightly Tier 5
	$(TEST_ENV) $(UV_RUN) pytest -x -v -n logical --dist loadfile -m "not slow and not nightly"

test: ## Run per-commit tests with coverage, including slow MCMC, excluding nightly Tier 5
	$(TEST_ENV) $(UV_RUN) pytest -x -v -n logical --dist loadfile -m "not nightly" --cov=pathmc --cov-report=term-missing

test-shard: ## Run one CI group of the per-commit selection (GROUP=1 SPLITS=4)
# Shards record coverage and must not enforce the threshold; the combine job does.
	@test -n "$(GROUP)" && test -n "$(SPLITS)" || { echo "Usage: make test-shard GROUP=1 SPLITS=4"; exit 1; }
	$(TEST_ENV) $(UV_RUN) pytest -v -n logical --dist loadfile -m "not nightly" --cov=pathmc --cov-report=term-missing --cov-fail-under=0 --splits $(SPLITS) --group $(GROUP) --splitting-algorithm least_duration

# Numba keeps compiled code until its process exits, so one process per worker
# for the whole suite exhausts a 16 GB runner. Each group gets new processes.
# Every group starts from the committed timings because pytest-split packs from
# the file it then overwrites.
record-test-durations: ## Record per-commit timings for the CI split, one group at a time. No fail-fast.
	@rc=0; \
	for group in 1 2 3 4; do \
		durations="$(or $(DURATIONS_PATH),fresh.test_durations).$$group"; \
		cp .test_durations "$$durations" || exit 1; \
		$(TEST_ENV) $(UV_RUN) pytest -v -n logical --dist loadfile -m "not nightly" --cov=pathmc --cov-report=term-missing --cov-fail-under=0 --splits 4 --group $$group --splitting-algorithm least_duration --store-durations --clean-durations --durations-path "$$durations" --junitxml "$(or $(JUNIT_PATH),fresh-junit.xml).$$group" || rc=$$?; \
	done; \
	exit $$rc
	$(UV_RUN) python scripts/merge_durations.py --groups 4 --durations "$(or $(DURATIONS_PATH),fresh.test_durations)" --junit "$(or $(JUNIT_PATH),fresh-junit.xml)"

test-nightly: ## Run Tier 5 MCMC/SBC and the larger Hypothesis fuzz budget
	$(TEST_ENV) $(UV_RUN) pytest -x -v -n logical --dist loadfile -m nightly

docs: jupyter-kernel ## Build the documentation site
	JUPYTER_PATH=$(VENV_JUPYTER) uv run great-docs build

freeze-page: jupyter-kernel ## Re-execute one doc page and refresh its _freeze/ cache (PAGE=docs/examples/.../my_page.qmd)
	@test -n "$(PAGE)" || { echo "Usage: make freeze-page PAGE=docs/examples/01-foundations/my_page.qmd"; exit 1; }
	JUPYTER_PATH=$(VENV_JUPYTER) uv run great-docs freeze "$(PAGE)"
	@echo "Freeze cache refreshed. Commit with: git add _freeze/"

refreeze-docs: jupyter-kernel ## Re-execute all doc notebooks and refresh the committed _freeze/ cache
	JUPYTER_PATH=$(VENV_JUPYTER) uv run great-docs freeze --clean $(REFREEZE_QMD_PAGES)
	@echo "Freeze cache refreshed. Commit with: git add _freeze/"

cleandocs: ## Clean the ephemeral great-docs build directory
	rm -rf great-docs

build: ## Build source and wheel distributions
	rm -rf dist build *.egg-info
	uv build

check-build: build ## Build artifacts and smoke-test sdist and wheel installs
	rm -rf $(BUILD_CHECK_DIR)
	uv venv $(BUILD_CHECK_DIR)/sdist
	uv pip install --python $(BUILD_CHECK_DIR)/sdist/bin/python dist/$(PACKAGE_NAME)-*.tar.gz
	$(BUILD_CHECK_DIR)/sdist/bin/python -c "import $(PACKAGE_NAME); print($(PACKAGE_NAME).__name__)"
	uv venv $(BUILD_CHECK_DIR)/wheel
	uv pip install --python $(BUILD_CHECK_DIR)/wheel/bin/python dist/$(PACKAGE_NAME)-*.whl
	$(BUILD_CHECK_DIR)/wheel/bin/python -c "import $(PACKAGE_NAME); print($(PACKAGE_NAME).__name__)"
	rm -rf $(BUILD_CHECK_DIR)

release-patch: ## Open a patch-version pull request
	$(UV_RUN_RELEASE) python scripts/release.py bump patch

release-minor: ## Open a minor-version pull request
	$(UV_RUN_RELEASE) python scripts/release.py bump minor

release-major: ## Open a major-version pull request
	$(UV_RUN_RELEASE) python scripts/release.py bump major

release-publish: ## Tag the merged bump and push that bare tag
	$(UV_RUN_RELEASE) python scripts/release.py publish

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'
