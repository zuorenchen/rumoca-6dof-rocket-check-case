# Third-Party Notice: ARM CMSIS-DSP (minimal `f64` matrix subset)

- **Upstream:** https://github.com/ARM-software/CMSIS-DSP
- **Commit:** `6c27d38bd524ad829e20b2f95d6e792bea6b9b52`
- **License:** Apache License 2.0 (see [`LICENSE`](LICENSE))
- **Modifications:** None. Only the minimal double-precision (`f64`) matrix functions and headers required by `controller/gnc_c/` are vendored:
  - `Include/`: `arm_math_types.h`, `arm_math_memory.h`, `dsp/{matrix_functions,matrix_utils,none,utils}.h`
  - `PrivateInclude/`: `arm_compiler_specific.h`
  - `Source/MatrixFunctions/`: `arm_mat_{cholesky,init,inverse,mult,solve_lower_triangular,solve_upper_triangular,sub,trans}_f64.c`
- **Portable desktop build flag:** Compiled with `-D__GNUC_PYTHON__ -DDISABLEFLOAT16` so no CMSIS-Core dependency is required on x86_64/non-ARM hosts. On ARM Cortex-M/R/A flight computers, omit `-D__GNUC_PYTHON__` and link against full CMSIS-DSP/CMSIS-Core for hardware FPU/SIMD acceleration.
