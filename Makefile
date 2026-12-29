.DEFAULT_GOAL := help
.PHONY: help setup data bench bench-threads bench-rust report notebook format lint types scan test test-cluster check

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked packages
	uv sync --locked

data: ## Download the taxi trips and the photos to .data (690 MB, once)
	uv run --locked python -m engine_comparison.data.loader

# Benchmarks. They write their results to benchmarks/.

bench: ## Time the taxi query and the image job
	uv run --locked python -m engine_comparison.benchmarks.tabular
	uv run --locked python -m engine_comparison.benchmarks.multimodal

bench-threads: ## Time the taxi query with 1, 2, 4, 8 and all cores
	uv run --locked python -m engine_comparison.benchmarks.threads

bench-rust: ## Time both jobs in Rust (needs cargo)
	cd rust_benchmark && cargo run --release

report: ## Show the Python and Rust results in one table, draw charts
	uv run --locked python -m engine_comparison.benchmarks.aggregate

notebook: ## Open the notebooks for Spark, Ray and Daft in JupyterLab
	uv run --locked --extra notebook jupyter lab notebook/

# Development

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked pyrefly check

# Skylos reads every lock file below its folder, also the one that cargo writes in rust_benchmark/
# and that Git ignores. So the second command checks a folder with a copy of uv.lock alone.
SKYLOS := SKYLOS_NO_TELEMETRY=1 uv run --locked skylos --gate --no-upload --no-clipboard --format concise

scan: ## Skylos: secrets, security findings, vulnerable packages in uv.lock
	$(SKYLOS) --danger --secrets --quality --ai-defects .
	mkdir -p .skylos/packages && cp pyproject.toml uv.lock .skylos/packages/
	$(SKYLOS) --sca .skylos/packages

test: ## Unit tests, no internet
	uv run --locked python -m pytest -q

test-cluster: ## Also test the Daft and the Ray script (installs 2 GB)
	uv run --locked --extra distributed python -m pytest -q

check: lint types scan test ## Run lint, types, scan and test; do it before a commit
