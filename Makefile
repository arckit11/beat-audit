.PHONY: setup preflight time-epoch lint format types test verify check-claims demo

setup:
	uv sync --group crosscheck

preflight:
	@uv run python -m scripts.preflight

time-epoch:
	uv run python -m scripts.time_epoch

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

types:
	uv run mypy

test:
	uv run pytest -q -n 4

# The three checks do not depend on each other, so they run at the same time.
verify:
	@$(MAKE) --no-print-directory -j3 -O lint types test
	@echo "verify: all checks passed"

check-claims demo:
	@echo "$@: not built yet"; exit 1
