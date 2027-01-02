CC := gcc
CFLAGS := -O3 -std=c99 -Wall -Wextra -Ibuild/c_rocket -Icontroller -Icontroller/gnc_c
LDFLAGS := -lm

.PHONY: all params params-check fetch lunar-fetch hl20-fetch plants c_runner rocketpy_c_runner gnc_controller hl20_aero grail sim ascent-orbit validate simupy-plots lunar reentry rocketpy-fetch rocketpy-validate rocketpy-mc pages test benchmark hl20-benchmark secret-check pipeline clean

all: plants c_runner rocketpy_c_runner gnc_controller hl20_aero grail

params:
	python3 -m tools.gen_params

params-check:
	python3 -m tools.gen_params --check

fetch:
	python3 -m validation.fetch_reference

lunar-fetch:
	python3 -m validation.fetch_lunar_reference

hl20-fetch:
	python3 -m validation.fetch_hl20_reference

plants:
	python3 -m sim.py.build_plants

hl20_aero: build/libhl20_aero.so

build/libhl20_aero.so: sim/c/hl20_aero.c sim/c/hl20_aero.h
	@mkdir -p build results
	$(CC) -O3 -fPIC -shared -Wall -Wextra sim/c/hl20_aero.c -o $@ $(LDFLAGS)

grail: build/libgrail.so

build/libgrail.so: sim/c/grail_harmonics.c sim/c/grail_harmonics.h
	@mkdir -p build results
	$(CC) -O3 -fPIC -shared -Wall -Wextra sim/c/grail_harmonics.c -o $@ $(LDFLAGS)

c_runner: build/run_case17_c

build/run_case17_c: sim/c/run_case17.c controller/staging_controller.c build/c_rocket/RocketModel_Plant_RocketPlant6DOF_ode.c sim/c/common.h controller/gnc_c/gnc_params.h
	@mkdir -p build results
	$(CC) $(CFLAGS) sim/c/run_case17.c controller/staging_controller.c build/c_rocket/RocketModel_Plant_RocketPlant6DOF_ode.c -o $@ $(LDFLAGS)

rocketpy_c_runner: build/librocketpy_runner.so

build/librocketpy_runner.so: sim/c/rocketpy_c_runner.c build/c_rocketpy/RocketModel_Plant_RocketPyPlant6DOF_ode.c sim/c/common.h controller/gnc_c/gnc_params.h
	@mkdir -p build results
	$(CC) -O3 -std=c99 -Wall -Wextra -fopenmp -fPIC -shared -Isim/c -Icontroller/gnc_c -Ibuild/c_rocketpy sim/c/rocketpy_c_runner.c build/c_rocketpy/RocketModel_Plant_RocketPyPlant6DOF_ode.c -o $@ $(LDFLAGS)

GNC_C_SRCS := \
	controller/gnc_c/gnc_manifold.c \
	controller/gnc_c/gnc_nav.c \
	controller/gnc_c/gnc_guidance.c \
	controller/gnc_c/gnc_attitude.c \
	controller/gnc_c/gnc_executive.c

CMSIS_DSP_SRCS := \
	third_party/cmsis_dsp/Source/MatrixFunctions/arm_mat_cholesky_f64.c \
	third_party/cmsis_dsp/Source/MatrixFunctions/arm_mat_init_f64.c \
	third_party/cmsis_dsp/Source/MatrixFunctions/arm_mat_inverse_f64.c \
	third_party/cmsis_dsp/Source/MatrixFunctions/arm_mat_mult_f64.c \
	third_party/cmsis_dsp/Source/MatrixFunctions/arm_mat_solve_lower_triangular_f64.c \
	third_party/cmsis_dsp/Source/MatrixFunctions/arm_mat_solve_upper_triangular_f64.c \
	third_party/cmsis_dsp/Source/MatrixFunctions/arm_mat_sub_f64.c \
	third_party/cmsis_dsp/Source/MatrixFunctions/arm_mat_trans_f64.c

GNC_INCLUDES := \
	-Icontroller/gnc_c \
	-Ithird_party/cmsis_dsp/Include \
	-Ithird_party/cmsis_dsp/PrivateInclude \
	-Ithird_party/quaternion \
	-Ibuild/c_ins \
	-Ibuild/c_ins_jac

build/c_ins_jac/ins_mekf_jac.c: build/casadi/StrapdownINS_casadi.py controller/gnc/ins_backend.py controller/gnc/gen_c_jac.py
	python3 -m controller.gnc.gen_c_jac

gnc_controller: build/libgnc_controller.so

build/libgnc_controller.so: $(GNC_C_SRCS) build/c_ins/RocketModel_Navigation_StrapdownINS_ode.c build/c_ins_jac/ins_mekf_jac.c $(CMSIS_DSP_SRCS) third_party/quaternion/Quaternion.c controller/gnc_c/gnc_params.h controller/gnc_c/gnc_types.h
	@mkdir -p build results
	$(CC) -O3 -std=c99 -fPIC -shared -D__GNUC_PYTHON__ -DDISABLEFLOAT16 $(GNC_INCLUDES) $(GNC_C_SRCS) build/c_ins/RocketModel_Navigation_StrapdownINS_ode.c build/c_ins_jac/ins_mekf_jac.c $(CMSIS_DSP_SRCS) third_party/quaternion/Quaternion.c -o $@ $(LDFLAGS)

sim: all
	./build/run_case17_c results/case17_c.csv 0.002 50
	python3 -m sim.py.run_nesc

ascent-orbit: all
	python3 -m examples.ascent
	python3 -m examples.ascent --vehicle two_stage_lv --json-out results/two_stage_lv_ascent_metrics.json

validate:
	python3 -m validation.nesc

lunar: all
	python3 -m sim.py.run_lunar
	python3 -m validation.lunar.plots

reentry: all
	python3 -m sim.py.run_hl20
	python3 -m validation.reentry.plots

simupy-plots:
	python3 -m validation.simupy_plots

rocketpy-fetch:
	python3 -m examples.rocketpy_bridge.fetch_examples

rocketpy-validate:
	python3 -m examples.rocketpy_bridge.validate_examples

rocketpy-mc:
	python3 -m examples.rocketpy_bridge.benchmark_monte_carlo

pages:
	python3 -m validation.pages --output-dir build/site

test:
	pytest -n auto -v

benchmark:
	python3 -m examples.benchmark

hl20-benchmark: all
	python3 -m examples.hl20_dyad_benchmark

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

pipeline: fetch lunar-fetch hl20-fetch all sim ascent-orbit validate simupy-plots lunar reentry rocketpy-validate rocketpy-mc test benchmark hl20-benchmark pages

clean:
	rm -rf build results/*.csv results/*.json results/junit.xml results/ci_summary.md results/plots results/lunar results/reentry
