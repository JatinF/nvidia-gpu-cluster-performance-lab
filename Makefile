.PHONY: install test test-fast coverage lint fixtures demo report dashboard serve hardware-test clean

install:
	pip install -e ".[dev]"
	pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" && pip install "numpy>=1.24"

test:
	pytest -q

test-fast:
	pytest -q -m "not slow"

coverage:
	pytest -q --cov=gpu_performance_lab --cov-report=term --cov-report=xml --cov-fail-under=85

lint:
	ruff check src tests

fixtures:
	gpulab fixtures generate

demo:
	bash scripts/demo.sh

report:
	gpulab report --scenario rdma-fallback --format all --out-dir results/synthetic/reports

dashboard:
	python scripts/export_dashboard_data.py
	cd dashboard && npm ci && npm run build

serve:
	gpulab serve

hardware-test:
	pytest -q tests/hardware -m hardware

clean:
	rm -rf .pytest_cache .coverage coverage.xml htmlcov dashboard/dist
