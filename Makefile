CC := gcc
CFLAGS := -O3 -std=c99 -Wall -Wextra -Ibuild/c_rocket -Icontroller
LDFLAGS := -lm

.PHONY: all fetch plants c_runner sim validate test benchmark secret-check pipeline clean

all: plants c_runner

fetch:
	python3 python/fetch_reference.py

plants:
	python3 python/build_plants.py

c_runner: build/run_case17_c

build/run_case17_c: sim/run_case17.c controller/staging_controller.c build/c_rocket/RocketSim_Plant_RocketPlant6DOF_ode.c
	@mkdir -p build results
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

sim: all
	./build/run_case17_c results/case17_c.csv 0.002 50
	python3 python/run_sim.py

validate:
	python3 python/compare.py

test:
	pytest -v

benchmark:
	python3 python/benchmark.py

secret-check:
	@if git grep --untracked -nIE "((api[_-]?key|secret|token|password|credential)[[:space:]]*[:=]|PRIVATE KEY|ghp_[A-Za-z0-9]|github_pat_|AIza[0-9A-Za-z_-]{20}|BEARER[[:space:]]+[A-Za-z0-9._-]{10}|/opt/antigravity|/home/antigravity|jetski)" -- . ':!.github/workflows/**' ':!Makefile'; then \
		echo "ERROR: potential secret or internal path detected"; \
		exit 1; \
	else \
		echo "Secret and path hygiene check clean."; \
	fi

pipeline: fetch all sim validate test benchmark

clean:
	rm -rf build results/*.csv results/junit.xml results/ci_summary.md
