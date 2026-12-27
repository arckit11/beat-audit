.PHONY: setup preflight time-epoch lint format types test page-types page-numbers page-browser verify-python verify check-claims claims demo

setup:
	uv sync --group crosscheck
	cd web && npm ci && npx playwright install chromium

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

page-types:
	cd web && npx tsc --noEmit

page-numbers:
	cd web && npx vitest run

page-browser:
	cd web && npm run build && npx playwright test --reporter=line

# Independent checks run at the same time.
verify-python:
	@$(MAKE) --no-print-directory -j3 -O lint types test

verify:
	@$(MAKE) --no-print-directory -j3 -O lint types test
	@$(MAKE) --no-print-directory -j3 -O page-types page-numbers page-browser
	@echo "verify: all checks passed"

claims:
	uv run python -m scripts.check_claims --write

check-claims:
	uv run python -m scripts.check_claims

demo:
	cd web && npm run build && npm run preview
