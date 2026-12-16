.PHONY: help install install-dev install-locked reproduce reproduce-private compare test check clean-results

help:
	@echo "install           editable install"
	@echo "install-dev       editable install with the test extras"
	@echo "install-locked    the exact versions that produced expected_results/"
	@echo "reproduce         run from public data into results/"
	@echo "reproduce-private run from the committed runtime input into results/"
	@echo "compare           diff results/ against the reference run in expected_results/"
	@echo "test              unit tests"
	@echo "check             test + compare"
	@echo "clean-results     remove results/ and the downloaded data cache"

install:
	python -m pip install -e .

install-dev:
	python -m pip install -e '.[dev]'

install-locked:
	python -m pip install -r requirements-lock.txt
	python -m pip install -e . --no-deps

reproduce:
	vcc-core reproduce --data-dir .vcc_core/data --output-dir results

reproduce-private:
	python scripts/reproduce_private.py

compare:
	python scripts/compare_results.py

test:
	python -m pytest

check: test compare

clean-results:
	python -c "import shutil; shutil.rmtree('results', ignore_errors=True); shutil.rmtree('.vcc_core', ignore_errors=True)"
