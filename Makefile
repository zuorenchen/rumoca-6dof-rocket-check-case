CC := gcc
CFLAGS := -O3 -std=c99 -Wall -Wextra -Ibuild/c_rocket -Icontroller
LDFLAGS := -lm

.PHONY: all plants c_runner clean

all: plants c_runner

plants:
	python3 python/build_plants.py

c_runner: build/run_case17_c

build/run_case17_c: sim/run_case17.c controller/staging_controller.c build/c_rocket/RocketSim_Plant_RocketPlant6DOF_ode.c
	@mkdir -p build results
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf build
