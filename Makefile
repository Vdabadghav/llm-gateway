.PHONY: help install run test bench sweep micro calibrate lint docker clean

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime + dev dependencies
	pip install -r requirements.txt

run:      ## Run the gateway locally (mock upstreams, in-memory backends)
	GATEWAY_MYSQL_ENABLED=false python -m uvicorn gateway.app:app --reload --port 8080

test:     ## Run the test suite
	python -m pytest

bench:    ## Baseline vs cached load benchmark (README table)
	./bench/run_bench.sh 30 48

sweep:    ## Cache sensitivity sweep across workload reuse
	./bench/run_sweep.sh 20 48

micro:    ## Microbenchmark the cache's own CPU cost
	python bench/microbench_cache.py

calibrate: ## Semantic-cache threshold calibration
	python bench/calibrate_semantic_cache.py

docker:   ## Full stack with MySQL and Redis
	docker compose up --build

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} + ; rm -rf .pytest_cache bench/results
