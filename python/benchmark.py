#!/usr/bin/env python3
"""Benchmark Rumoca-generated C99 (HIL / realtime) and JAX vmap+jit (ML/RL) throughput."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ic_builder import build_eci_ic

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"


def load_jax_rhs():
    jax_path = BUILD_DIR / "jax" / "RocketPlant6DOF_jax.py"
    spec = importlib.util.spec_from_file_location("rocket_jax", jax_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_c_benchmark() -> str:
    out = subprocess.check_output(
        [str(BUILD_DIR / "run_case17_c"), str(REPO_ROOT / "results" / "case17_c.csv"), "0.005", "500"],
        text=True,
    )
    return out.strip()


def run_jax_benchmark(batch_size: int = 1024, n_steps: int = 200) -> dict[str, float]:
    mod = load_jax_rhs()
    rhs_fn = mod.rhs
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0, (0.0, 0.0, -0.32808399), (0.0, 55.22, 90.0), (0.0, 0.0, 0.0)
    )
    x0 = jnp.array(np.concatenate([r0, v0, q0, w0, [314000.0]]), dtype=jnp.float64)
    u0 = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    # Parameter vector order matches RocketPlant6DOF declaration order (check p_default if exposed)
    p0 = jnp.array(mod.p_default, dtype=jnp.float64) if hasattr(mod, "p_default") else jnp.array([], dtype=jnp.float64)

    batch_rhs = jax.jit(jax.vmap(lambda t, x, u: rhs_fn(t, x, u, p0), in_axes=(None, 0, None)))
    X = jnp.tile(x0, (batch_size, 1))
    # Add small perturbations across the batch
    rng = np.random.default_rng(0)
    X = X + jnp.array(rng.normal(0.0, 1e-3, X.shape), dtype=jnp.float64)

    # Warmup compile
    y = batch_rhs(10.0, X, u0)
    y.block_until_ready()

    @jax.jit
    def rollout_rk4(X_init: jnp.ndarray) -> jnp.ndarray:
        dt = 0.01
        def body(carry, i):
            t = i * dt
            k1 = batch_rhs(t, carry, u0)
            k2 = batch_rhs(t + 0.5 * dt, carry + 0.5 * dt * k1, u0)
            k3 = batch_rhs(t + 0.5 * dt, carry + 0.5 * dt * k2, u0)
            k4 = batch_rhs(t + dt, carry + dt * k3, u0)
            return carry + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None
        X_f, _ = jax.lax.scan(body, X_init, jnp.arange(n_steps, dtype=jnp.float64))
        return X_f

    Xf = rollout_rk4(X)
    Xf.block_until_ready()

    t0 = time.perf_counter()
    Xf = rollout_rk4(X)
    Xf.block_until_ready()
    dt_wall = time.perf_counter() - t0
    total_env_steps = batch_size * n_steps
    return {
        "batch_size": float(batch_size),
        "n_steps": float(n_steps),
        "wall_s": dt_wall,
        "env_steps_per_s": total_env_steps / dt_wall,
        "agg_rtf": (total_env_steps * 0.01) / dt_wall,
        "finite": float(bool(jnp.all(jnp.isfinite(Xf)))),
    }


def main() -> None:
    print("=== Pure C99 Benchmark (HIL / Monte Carlo) ===")
    c_out = run_c_benchmark()
    print(c_out)
    print("\n=== JAX vmap + jit Benchmark (CPU, ML/RL Rollout) ===")
    try:
        jres = run_jax_benchmark()
        print(
            f"  batch={int(jres['batch_size'])}, steps={int(jres['n_steps'])}, "
            f"wall={jres['wall_s']*1000:.2f} ms, "
            f"throughput={jres['env_steps_per_s']:.3e} env-steps/s "
            f"({jres['agg_rtf']:.1f}x realtime, finite={bool(jres['finite'])})"
        )
    except Exception as e:
        print(f"  JAX benchmark error: {e}")


if __name__ == "__main__":
    main()
