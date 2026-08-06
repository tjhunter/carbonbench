COMMON_PACKAGE := carbonbench/common

.PHONY: format lint

format:
	uv run ruff check --fix $(COMMON_PACKAGE)
	uv run ruff format $(COMMON_PACKAGE)

lint:
	uv run ruff check $(COMMON_PACKAGE)
	uv run ruff format --check $(COMMON_PACKAGE)
	uv run pyrefly check
