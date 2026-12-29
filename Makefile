CC := gcc
CFLAGS := -O3 -std=c99 -Wall -Wextra -Ibuild/c_rocket -Icontroller
LDFLAGS := -lm

.PHONY: all fetch plants c_runner sim ascent-orbit validate simupy-plots rocketpy-fetch rocketpy-validate pages test benchmark secret-check pipeline clean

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

ascent-orbit: all
	python3 python/run_ascent_to_orbit.py

validate:
	python3 python/compare.py

simupy-plots:
	python3 python/simupy_plots.py

rocketpy-fetch:
	python3 rocketpy_bridge/fetch_examples.py

rocketpy-validate:
	python3 rocketpy_bridge/validate_examples.py

pages:
	python3 python/build_pages.py --output-dir build/site

test:
	pytest -v

benchmark:
	python3 python/benchmark.py

secret-check:
	@if command -v gitleaks >/dev/null 2>&1; then \
		gitleaks git --config .gitleaks.toml --redact --verbose . && \
		gitleaks dir --config .gitleaks.toml --redact --verbose .; \
	else \
		echo "WARNING: gitleaks not found on PATH (install from https://github.com/gitleaks/gitleaks); falling back to regex scan."; \
		if git grep --untracked -nIE "((api[_-]?key|secret|token|password|credential)[[:space:]]*[:=]|PRIVATE KEY|ghp_[A-Za-z0-9]|github_pat_|AIza[0-9A-Za-z_-]{20}|BEARER[[:space:]]+[A-Za-z0-9._-]{10})" -- . ':!.github/workflows/**' ':!Makefile'; then \
			echo "ERROR: potential secret detected"; \
			exit 1; \
		fi; \
	fi
	@if git grep --untracked -nIE "(/opt/antigravity|/home/antigravity|jetski)" -- . ':!.github/workflows/**' ':!Makefile'; then \
		echo "ERROR: internal sandbox path detected"; \
		exit 1; \
	else \
		echo "Secret and path hygiene check clean."; \
	fi

pipeline: fetch all sim ascent-orbit validate simupy-plots test benchmark pages

clean:
	rm -rf build results/*.csv results/*.json results/junit.xml results/ci_summary.md results/plots
