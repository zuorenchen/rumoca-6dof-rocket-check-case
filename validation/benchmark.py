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

from sim.py.ic_builder import build_eci_ic

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"


def load_jax_rhs():
    jax_path = BUILD_DIR / "jax" / "RocketPlant6DOF_jax.py"
    spec = importlib.util.spec_from_file_location("rocket_jax", jax_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_c_benchmark(c_runs: int = 200) -> str:
    out = subprocess.check_output(
        [str(BUILD_DIR / "run_case17_c"), str(REPO_ROOT / "results" / "case17_c.csv"), "0.002", str(c_runs)],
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
    p0 = jnp.array(mod.DEFAULT_P, dtype=jnp.float64)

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


def _append_markdown_summary(path: Path, c_out: str, jres: dict[str, float] | None, jerr: str | None) -> None:
    m_flight = re.search(r"Benchmark \((\d+) runs, no I/O\):\s*([0-9.]+)\s*ms / 200s flight \(([0-9.]+)x realtime\)", c_out)
    m_rhs = re.search(r"Single RHS latency:\s*([0-9.]+)\s*ns/call", c_out)
    lines = [
        "## Performance Benchmarks (HIL & ML/RL)",
        "",
        "| Workload | Latency / Runtime | Throughput / RTF |",
        "|---|---:|---:|",
    ]
    if m_rhs:
        ns = float(m_rhs.group(1))
        lines.append(f"| Pure C99 single RHS (`-O3`, 14-state) | {ns:.1f} ns / call | {1e9 / ns / 1e6:.2f}M calls/s |")
    if m_flight:
        runs, ms, rtf = m_flight.group(1), float(m_flight.group(2)), float(m_flight.group(3))
        lines.append(f"| Pure C99 200 s Case 17 (`dt=2 ms`, {runs} runs) | {ms:.2f} ms / flight | **{rtf:.0f}× realtime** |")
    if jres is not None:
        lines.append(
            f"| JAX CPU `vmap+jit` (`batch={int(jres['batch_size'])}`, `steps={int(jres['n_steps'])}`) "
            f"| {jres['wall_s']*1000:.2f} ms | **{jres['env_steps_per_s']:.3e} env-steps/s ({jres['agg_rtf']:.1f}× RT)** |"
        )
    elif jerr:
        lines.append(f"| JAX CPU `vmap+jit` | error | `{jerr}` |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def _write_metrics_json(path: Path, c_out: str, jres: dict[str, float] | None, jerr: str | None) -> None:
    import json

    m_flight = re.search(r"Benchmark \((\d+) runs, no I/O\):\s*([0-9.]+)\s*ms / 200s flight \(([0-9.]+)x realtime\)", c_out)
    m_rhs = re.search(r"Single RHS latency:\s*([0-9.]+)\s*ns/call", c_out)
    m_ev = re.search(r"Events:\s*t_bo1=([0-9.]+)\s*s,\s*t_stage=([0-9.]+)\s*s,\s*t_bo2=([0-9.]+)\s*s", c_out)

    c99_data: dict[str, object] = {
        "rhs_ns": float(m_rhs.group(1)) if m_rhs else None,
        "rhs_mcalls_s": (1e3 / float(m_rhs.group(1))) if m_rhs else None,
        "c_runs": int(m_flight.group(1)) if m_flight else None,
        "flight_ms": float(m_flight.group(2)) if m_flight else None,
        "flight_rtf": float(m_flight.group(3)) if m_flight else None,
        "events": (
            {
                "t_bo1": float(m_ev.group(1)),
                "t_stage": float(m_ev.group(2)),
                "t_bo2": float(m_ev.group(3)),
            }
            if m_ev
            else None
        ),
    }
    jax_data: dict[str, object] = (
        {
            "batch_size": int(jres["batch_size"]),
            "n_steps": int(jres["n_steps"]),
            "wall_ms": float(jres["wall_s"] * 1000.0),
            "env_steps_per_s": float(jres["env_steps_per_s"]),
            "agg_rtf": float(jres["agg_rtf"]),
            "finite": bool(jres["finite"]),
            "error": None,
        }
        if jres is not None
        else {
            "batch_size": None,
            "n_steps": None,
            "wall_ms": None,
            "env_steps_per_s": None,
            "agg_rtf": None,
            "finite": False,
            "error": jerr,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"c99": c99_data, "jax": jax_data}, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark C99 HIL and JAX batched rollout performance.")
    parser.add_argument("--c-runs", type=int, default=200, help="Number of C99 200 s flights to average.")
    parser.add_argument("--jax-batch", type=int, default=1024, help="JAX batch size for vmap+jit rollout.")
    parser.add_argument("--markdown-summary", default="", help="Append Markdown benchmark summary to this file.")
    parser.add_argument(
        "--json-out",
        default=str(REPO_ROOT / "results" / "benchmark_metrics.json"),
        help="Write benchmark metrics JSON to this path (empty string disables).",
    )
    args = parser.parse_args()

    print("=== Pure C99 Benchmark (HIL / Monte Carlo) ===")
    c_out = run_c_benchmark(c_runs=args.c_runs)
    print(c_out)
    print("\n=== JAX vmap + jit Benchmark (CPU, ML/RL Rollout) ===")
    jres: dict[str, float] | None = None
    jerr: str | None = None
    try:
        jres = run_jax_benchmark(batch_size=args.jax_batch)
        print(
            f"  batch={int(jres['batch_size'])}, steps={int(jres['n_steps'])}, "
            f"wall={jres['wall_s']*1000:.2f} ms, "
            f"throughput={jres['env_steps_per_s']:.3e} env-steps/s "
            f"({jres['agg_rtf']:.1f}x realtime, finite={bool(jres['finite'])})"
        )
    except (ImportError, RuntimeError, ValueError, OSError) as e:
        jerr = str(e)
        print(f"  JAX benchmark error: {jerr}")

    if args.json_out:
        _write_metrics_json(Path(args.json_out), c_out, jres, jerr)

    if args.markdown_summary:
        _append_markdown_summary(Path(args.markdown_summary), c_out, jres, jerr)


if __name__ == "__main__":
    main()
