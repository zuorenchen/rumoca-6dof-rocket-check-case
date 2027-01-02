"""Example HTML section renderers (runtimes, RocketPy, ascent, TwoStageLV, models)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from validation.pages.html_utils import _esc, _figure, _fmt, _fmt_ms_auto, _fmt_rtf, _render_table

def render_runtimes_section(
    nesc: dict[str, Any] | None,
    bench: dict[str, Any] | None,
    rpy: dict[str, Any] | None,
) -> list[str]:
    body = ['<h2 id="runtimes">1. Run Times &amp; HIL / JAX Benchmarks</h2>']
    if isinstance(nesc, dict) and nesc.get("runtime_summary"):
        rs = nesc["runtime_summary"]
        o_min = _fmt_rtf(rs.get("orbital_min_rtf"))
        o_max = _fmt_rtf(rs.get("orbital_max_rtf"))
        c99 = bench.get("c99", {}) if isinstance(bench, dict) else {}
        p_rows = nesc.get("passive", [])
        p_rtfs = [r["solve_rtf"] for r in p_rows if isinstance(r.get("solve_rtf"), (int, float))]
        p_range = f"{_fmt_rtf(min(p_rtfs))} – {_fmt_rtf(max(p_rtfs))}" if p_rtfs else "—"
        suite_rows = [
            [("Atmos 01–10 (Py DOP853)", False), ("10", True), ("30 s", True), (_fmt_ms_auto(rs.get("atmos_passive_total_ms")), True), (_fmt_ms_auto(rs.get("atmos_passive_med_ms")), True), (p_range, True)],
            [("Atmos 17 (Py DOP853)", False), ("1", True), ("200 s", True), (_fmt_ms_auto(rs.get("atmos_17_py_ms")), True), (_fmt_ms_auto(rs.get("atmos_17_py_ms")), True), (_fmt_rtf((nesc.get("case17") or {}).get("solve_rtf_py")), True)],
            [("Atmos 17 (C99 RK4, dt=2 ms)", False), ("1", True), ("200 s", True), (_fmt_ms_auto(c99.get("flight_ms")), True), (_fmt_ms_auto(c99.get("flight_ms")), True), (_fmt_rtf(c99.get("flight_rtf")), True)],
            [("Orbit 02–11 (Py DOP853)", False), (str(len(nesc.get("orbital", []))), True), ("28,800 s (8 h)", True), (_fmt_ms_auto(rs.get("orbital_total_ms")), True), (_fmt_ms_auto(rs.get("orbital_med_ms")), True), (f"{o_min} – {o_max}", True)],
            [("<strong>All 37 NESC Cases (Py DOP853)</strong>", False), ("<strong>37</strong>", True), ("—", True), (f'<strong>{_fmt_ms_auto(rs.get("all_37_total_ms"))}</strong>', True), ("—", True), ("—", True)],
        ]
        body.append("<h3>NESC Suite Solve Times</h3>")
        body.append(
            _render_table(
                [("Suite", False), ("Cases", True), ("Horizon", True), ("Total Solve", True), ("Median / Case", True), ("RTF Range", True)],
                suite_rows,
            )
        )

    if isinstance(bench, dict):
        c99 = bench.get("c99", {})
        jx = bench.get("jax", {})
        bench_rows = [
            [("Pure C99 single RHS (<code>-O3</code>, 14-state)", False), (f'{_fmt(c99.get("rhs_ns"), ".1f")} ns / call', True), (f'{_fmt(c99.get("rhs_mcalls_s"), ".2f")}M calls/s', True)],
            [(f'Pure C99 200 s Case 17 (<code>dt=2 ms</code>, {c99.get("c_runs") or "—"} runs, no I/O)', False), (f'{_fmt(c99.get("flight_ms"), ".2f")} ms / flight', True), (_fmt_rtf(c99.get("flight_rtf")), True)],
        ]
        if jx.get("error"):
            bench_rows.append([("JAX CPU <code>vmap+jit</code>", False), ("error", True), (_esc(jx["error"]), False)])
        else:
            bench_rows.append([
                (f'JAX CPU <code>vmap+jit</code> (batch={jx.get("batch_size")}, steps={jx.get("n_steps")}, dt=10 ms)', False),
                (f'{_fmt(jx.get("wall_ms"), ".2f")} ms', True),
                (f'{_fmt(jx.get("env_steps_per_s"), ".3e")} steps/s ({_fmt_rtf(jx.get("agg_rtf"))})', True),
            ])
        body.append("<h3>HIL (C99) &amp; Batched ML/RL (JAX) Benchmarks</h3>")
        body.append(_render_table([("Workload", False), ("Latency / Runtime", True), ("Throughput / RTF", True)], bench_rows))
    if isinstance(rpy, dict) and any(f.get("rp_solve_time_ms") is not None for f in rpy.get("flights", [])):
        body.append('<p class="note">See <a href="#rocketpy-runtime">Example 2</a> for RocketPy vs Rumoca ascent-only and Calisto Monte Carlo CPU runtime comparisons.</p>')
    return body


def render_rocketpy_section(
    rpy: dict[str, Any] | None,
    rpy_mc: dict[str, Any] | None,
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = ['<h2 id="rocketpy">2. RocketPy Real-Flight Examples, Benchmark &amp; Monte Carlo</h2>']
    if isinstance(rpy, dict) and rpy.get("flights"):
        t1_rows = []
        t2_rows = []
        for f in rpy["flights"]:
            t1_rows.append([
                (_esc(f["name"]), False),
                (_fmt(f.get("apogee_sim_m"), ".1f"), True),
                (_fmt(f.get("apogee_meas_m"), ".1f"), True),
                (_fmt(f.get("apogee_abs_err_m"), ".1f", signed=True), True),
                (_fmt(f.get("apogee_rel_err_pct"), ".2f", "%", signed=True), True),
                (f'{_fmt(f.get("t_apo_sim_s"), ".2f")} / {_fmt(f.get("t_apo_meas_s"), ".2f")}', True),
                (_fmt(f.get("t_apo_err_s"), ".2f", signed=True), True),
                (_fmt(f.get("alt_rmse_m"), ".1f"), True),
                (_fmt(f.get("solve_time_ms"), ".1f"), True),
                (_fmt_rtf(f.get("rtf")), True),
            ])
            gnss_s = "—" if f.get("gnss_horiz_rmse_m") is None else f'{_fmt(f.get("gnss_horiz_rmse_m"), ".1f")} / {_fmt(f.get("gnss_apo_err_m"), ".1f")}'
            az_rmse_s = "—" if f.get("az_rmse") is None else f'{_fmt(f.get("az_rmse"), ".1f")} / {_fmt(f.get("az_coast_rmse"), ".1f")}'
            t2_rows.append([
                (_esc(f["name"]), False),
                (f'{_fmt(f.get("vz_max_sim"), ".1f")} / {_fmt(f.get("vz_max_meas"), ".1f")}', True),
                (_fmt(f.get("vz_rmse"), ".1f"), True),
                (f'{_fmt(f.get("az_max_sim"), ".1f")} / {_fmt(f.get("az_max_meas"), ".1f")}', True),
                (az_rmse_s, True),
                (gnss_s, True),
                (f'{_fmt(f.get("out_of_rail_time_s"), ".2f")} / {_fmt(f.get("out_of_rail_vel_m_s"), ".1f")}', True),
                (_fmt(f.get("max_mach"), ".2f"), True),
                ("Yes (<code>F_aero_ext_bx</code>)" if f.get("has_air_brakes") else "No", False),
            ])
        body.append(
            _render_table(
                [
                    ("Flight", False),
                    ("Rumoca Apogee [m]", True),
                    ("Measured [m]", True),
                    ("Err [m]", True),
                    ("Rel Err", True),
                    ("t_apo Sim / Meas [s]", True),
                    ("Err [s]", True),
                    ("z_AGL RMSE [m]", True),
                    ("Py Solve [ms]", True),
                    ("Py RTF", True),
                ],
                t1_rows,
            )
        )
        body.append(
            _render_table(
                [
                    ("Flight", False),
                    ("v_z Peak Sim / Meas [m/s]", True),
                    ("v_z RMSE [m/s]", True),
                    ("a_z Peak Sim / Meas [m/s²]", True),
                    ("a_z RMSE All / Coast [m/s²]", True),
                    ("GNSS Horiz RMSE / Apo [m]", True),
                    ("Rail Exit [s / m/s]", True),
                    ("Peak Mach", True),
                    ("AirBrakes", False),
                ],
                t2_rows,
            )
        )
        body.append(
            '<p class="note">Ascent-only ECI/WGS-84/J2 propagation (no parachutes or rail-button forces); errors vs measured flight telemetry with zero tuning. '
            "Camões COTS <code>filtered_acceleration</code> is low-pass filtered across motor burn; Cavour uses calibrated barometric <code>z_AGL</code>/<code>v_z</code> channels.</p>"
        )
    else:
        body.append('<p class="note">No RocketPy validation metrics found.</p>')
    if has_plot("plots/rocketpy_ascent_validation.png"):
        body.append(_figure("plots/rocketpy_ascent_validation.png", "RocketPy ascent validation", "All 4 RocketPy flights: altitude AGL, vertical velocity/accel vs measured onboard telemetry."))
    if has_plot("plots/rocketpy_camoes_gnss.png"):
        body.append(_figure("plots/rocketpy_camoes_gnss.png", "Camoes GNSS and AirBrakes", "Técnico Camões 3D GNSS ground track vs launch pad, plus recorded AirBrakes deployment and axial drag."))

    if isinstance(rpy, dict) and any(
        f.get("rp_solve_time_ms") is not None or f.get("c99_solve_time_ms") is not None
        for f in rpy.get("flights", [])
    ):
        body.append('<h3 id="rocketpy-runtime">Ascent-Only Runtime Comparison (CPU, Launch &rarr; Apogee)</h3>')
        rt_rows = []
        ext_times = []
        for f in rpy["flights"]:
            if isinstance(f.get("extract_time_ms"), (int, float)):
                ext_times.append(float(f["extract_time_ms"]))
            d_apo = None
            if isinstance(f.get("c99_apogee_m"), (int, float)) and isinstance(f.get("apogee_sim_m"), (int, float)):
                d_apo = float(f["c99_apogee_m"]) - float(f["apogee_sim_m"])
            c99_spd = f.get("c99_speedup_vs_rp")
            c99_spd_s = f"<strong>{_fmt(c99_spd, '.1f', '×')}</strong>" if isinstance(c99_spd, (int, float)) else "—"
            py_spd = f.get("py_speedup_vs_rp")
            py_spd_s = _fmt(py_spd, ".1f", "×") if isinstance(py_spd, (int, float)) else "—"
            rt_rows.append([
                (_esc(f["name"]), False),
                (_fmt(f.get("t_apo_sim_s"), ".2f"), True),
                (_fmt(f.get("rp_solve_time_ms"), ".1f"), True),
                (_fmt(f.get("solve_time_ms"), ".1f"), True),
                (py_spd_s, True),
                (f'<strong>{_fmt(f.get("c99_solve_time_ms"), ".2f")}</strong>', True),
                (c99_spd_s, True),
                (_fmt_rtf(f.get("c99_rtf")), True),
                (_fmt(d_apo, ".2f", signed=True), True),
            ])
        body.append(
            _render_table(
                [
                    ("Flight", False),
                    ("t_apo [s]", True),
                    ("RocketPy (Py/LSODA) [ms]", True),
                    ("Rumoca (Py/LSODA) [ms]", True),
                    ("Py vs RP", True),
                    ("Rumoca (C99/DOPRI5) [ms]", True),
                    ("C99 vs RP", True),
                    ("C99 RTF", True),
                    ("C99 vs Py ΔApo [m]", True),
                ],
                rt_rows,
            )
        )
        cpu_lbl = f'{rpy.get("cpu_count", "?")} cores ({_esc(rpy.get("cpu_model", "CPU"))})'
        ext_med = _fmt(sorted(ext_times)[len(ext_times) // 2], ".1f") if ext_times else "—"
        body.append(
            f'<p class="note">CPU: {cpu_lbl}. One-time <code>extract_rocketpy_params</code> median: {ext_med} ms/rocket. '
            "Camões executes the identical <code>actuation.csv</code> AirBrakes schedule in both RocketPy and Rumoca. "
            "<code>Rumoca (Py/LSODA)</code> matches RocketPy's <code>scipy.integrate.LSODA</code> settings "
            "(<code>rtol=1e-6</code>, <code>atol=[1e-3]*6 + [1e-6]*4 + [1e-3]*3</code>, <code>max_step=∞</code>), "
            "timing free-flight ascent ODE integration over Rumoca's compiled C plant via <code>ctypes</code> "
            "(excluding rail loop and post-solve telemetry replay) with a pre-sampled 41×41 bilinear AirBrakes grid on Camões. "
            "<code>RocketPy (Py/LSODA)</code> times <code>Flight(..., terminate_on_apogee=True)</code> (lazy post-processing). "
            "<code>Rumoca (C99/DOPRI5)</code> runs the full native C99 rail + adaptive DOPRI5 ascent with zero Python callbacks "
            "and remains the top single-flight and OpenMP Monte Carlo showcase. "
            "<code>ctypes</code> C99 is used instead of JAX for scalar SciPy ODE callbacks because Python→XLA dispatch and JIT compilation "
            "are ~80×+ slower per scalar RHS call on CPU (JAX targets batched <code>vmap+lax.scan</code> rollouts).</p>"
        )

    if isinstance(rpy_mc, dict) and rpy_mc.get("modes"):
        body.append('<h3 id="rocketpy-mc">Monte Carlo Ascent Benchmark — Calisto Example (CPU Only)</h3>')
        modes = rpy_mc["modes"]
        mode_order = [
            "rp_serial",
            "rp_parallel",
            "rumoca_hybrid_1core",
            "rumoca_hybrid_omp",
            "rumoca_param_1core",
            "rumoca_param_omp",
        ]
        mc_rows = []
        for mk in mode_order:
            md = modes.get(mk)
            if not md:
                continue
            cores = int(md.get("cpu_cores", 1))
            spd_key = "speedup_vs_rp_serial" if cores == 1 else "speedup_vs_rp_parallel"
            spd_val = md.get(spd_key)
            if mk in ("rp_serial", "rp_parallel"):
                spd_s = "1.0× (base)"
            else:
                spd_s = f"<strong>{_fmt(spd_val, '.1f', '×')}</strong>" if isinstance(spd_val, (int, float)) else "—"
            proj_s = _fmt(md.get("projected_1000_s"), ".2f")
            if int(md.get("n_sims", 0) or 0) != 1000:
                proj_s = f"{proj_s} (est.)"
            apo_s = f'{_fmt(md.get("apogee_agl_mean_m"), ".1f")} ± {_fmt(md.get("apogee_agl_std_m"), ".1f")}'
            mc_rows.append([
                (_esc(md.get("label", mk)), False),
                (str(cores), True),
                (str(md.get("n_sims", "—")), True),
                (_fmt(md.get("total_wall_s"), ".2f"), True),
                (_fmt(md.get("ms_per_sim"), ".2f"), True),
                (_fmt(md.get("sims_per_s"), ".1f"), True),
                (proj_s, True),
                (spd_s, True),
                (apo_s, True),
            ])
        body.append(
            _render_table(
                [
                    ("Mode (Ascent Only)", False),
                    ("CPU Cores", True),
                    ("Runs (N)", True),
                    ("Total Wall [s]", True),
                    ("Per-Sim [ms]", True),
                    ("Throughput [sims/s]", True),
                    ("1,000-Sim Wall [s]", True),
                    ("Speedup vs RocketPy", True),
                    ("Apogee AGL Mean ± 1σ [m]", True),
                ],
                mc_rows,
            )
        )
        hyb_1 = modes.get("rumoca_hybrid_1core", {})
        hyb_omp = modes.get("rumoca_hybrid_omp", {})
        hyb_note = ""
        if hyb_1.get("sample_wall_s") is not None:
            hyb_note = (
                f' Hybrid row splits into {_fmt(hyb_1.get("sample_wall_s"), ".2f")} s Python <code>Stochastic*</code> sampling/extraction '
                f'+ {_fmt(hyb_1.get("solve_wall_s"), ".3f")} s C99 solve (1c) / {_fmt(hyb_omp.get("solve_wall_s"), ".3f")} s ({hyb_omp.get("cpu_cores", "?")}c OpenMP).'
            )
        body.append(
            '<p class="note">Official RocketPy Calisto example (<code>Cesaroni M1670</code>, Portugal site, deterministic offline wind profile, no parachutes, <code>terminate_on_apogee=True</code>). '
            "1,000-sim wall times marked <code>(est.)</code> are linearly scaled from measured <code>N</code> runs; the OpenMP parametric C99 row executes all 1,000 simulations."
            f"{hyb_note}</p>"
        )
    if has_plot("plots/rocketpy_mc_benchmark.png"):
        body.append(_figure("plots/rocketpy_mc_benchmark.png", "RocketPy vs Rumoca Monte Carlo benchmark", "Ascent-only per-flight CPU runtime (log scale), Calisto MC apogee distribution, and horizontal apogee dispersion."))
    return body


def render_ascent_to_orbit_section(
    ato: dict[str, Any] | None,
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = ['<h2 id="ascent-to-orbit">3. Ascent-to-Orbit Case (Two-Stage RocketPlant6DOF)</h2>']
    if isinstance(ato, dict) and ato.get("nominal") and ato.get("orbital"):
        ato_rows = []
        for label, key in [("Nominal Case 17 (re-entry)", "nominal"), ("Orbital Insertion (8 h)", "orbital")]:
            entry = ato[key]
            bo = entry.get("burnout_elements", {})
            outcome = f'Re-entry @ {_fmt(entry.get("t_impact") / 60.0 if isinstance(entry.get("t_impact"), (int, float)) else None, ".1f")} min' if entry.get("impacted") else f'{_fmt(entry.get("n_orbits"), ".2f")} orbits'
            ato_rows.append([
                (_esc(label), False),
                (f'{_fmt(entry.get("pitch_deg"), ".2f")}° / {_fmt(entry.get("coast_s"), ".2f")} s', True),
                (_fmt(bo.get("alt_km"), ".1f"), True),
                (_fmt(bo.get("v_mag_mps"), ".1f"), True),
                (_fmt(bo.get("fpa_deg"), ".2f", "°"), True),
                (f'{_fmt(bo.get("hp_km"), ".1f")} × {_fmt(bo.get("ha_km"), ".1f")}', True),
                (outcome, False),
                (_fmt(entry.get("rel_e_j2_drift"), ".2e"), True),
                (_fmt(entry.get("rel_h_drift"), ".2e"), True),
                (_fmt(entry.get("max_q_err_orb"), ".2e"), True),
                (_fmt(entry.get("solve_ms"), ".1f"), True),
                (_fmt_rtf(entry.get("solve_rtf")), True),
            ])
        body.append(
            _render_table(
                [
                    ("Scenario", False),
                    ("Pitch / Coast", True),
                    ("BO Alt [km]", True),
                    ("BO Speed [m/s]", True),
                    ("BO FPA", True),
                    ("hp × ha [km]", True),
                    ("Outcome", False),
                    ("Rel J2 E Drift", True),
                    ("Rel |h| Drift", True),
                    ("Max |‖q‖−1|", True),
                    ("Solve [ms]", True),
                    ("RTF", True),
                ],
                ato_rows,
            )
        )
    if has_plot("plots/ascent_to_orbit.png"):
        body.append(_figure("plots/ascent_to_orbit.png", "Ascent to orbit verification", "Unmodified 14-state RocketPlant6DOF extended from launch to 8 h orbital propagation (open-loop and closed-loop TVC)."))

    gnc_entries = [ato[k] for k in ("gnc_mekf", "gnc_ukf") if isinstance(ato, dict) and isinstance(ato.get(k), dict)]
    if gnc_entries:
        body.append("<h3>Closed-Loop GNC Circular-Orbit Insertion (5 Hz / ±15° TVC, LN-200S IMU, TR-2S LEO GPS)</h3>")
        gnc_rows = []
        for entry in gnc_entries:
            bo = entry.get("burnout_elements", {})
            outcome = (
                f'Re-entry @ {_fmt(entry.get("t_impact") / 60.0 if isinstance(entry.get("t_impact"), (int, float)) else None, ".1f")} min'
                if entry.get("impacted")
                else f'{_fmt(entry.get("n_orbits"), ".2f")} orbits'
            )
            gnc_rows.append([
                (_esc(str(entry.get("nav_filter", "")).upper()), False),
                (_fmt(entry.get("coast_s"), ".1f", " s"), True),
                (f'{_fmt(bo.get("hp_km"), ".1f")} × {_fmt(bo.get("ha_km"), ".1f")}', True),
                (_fmt(bo.get("ecc"), ".5f"), True),
                (_fmt(bo.get("inc_deg"), ".3f", "°"), True),
                (outcome, False),
                (_fmt(entry.get("max_tvc_deg"), ".2f", "°"), True),
                (_fmt(entry.get("gems_peak_deg"), ".1f", "°"), True),
                (_fmt(entry.get("nav_pos_rmse_m"), ".2f", " m"), True),
                (_fmt(entry.get("nav_vel_rmse_mps"), ".3f", " m/s"), True),
                (_fmt(entry.get("nav_att_rmse_deg"), ".3f", "°"), True),
                (_fmt(entry.get("nav_pos_3sig_pct"), ".1f", "%"), True),
            ])
        body.append(
            _render_table(
                [
                    ("Nav Filter", False),
                    ("Coast", True),
                    ("hp × ha [km]", True),
                    ("Eccentricity", True),
                    ("Inc", True),
                    ("Outcome (8 h)", False),
                    ("Peak TVC", True),
                    ("GEMS Max", True),
                    ("Pos RMSE", True),
                    ("Vel RMSE", True),
                    ("Att RMSE", True),
                    ("Pos 3σ", True),
                ],
                gnc_rows,
            )
        )
        body.append('<h4 id="ascent-to-orbit-runtime">Closed-Loop Ascent-to-Orbit Runtime</h4>')
        gnc_rt_rows = []
        for entry in gnc_entries:
            t_bo2 = entry.get("t_bo2")
            ascent_wall = entry.get("ascent_wall_s")
            ascent_rtf = entry.get("ascent_rtf")
            if ascent_rtf is None and isinstance(t_bo2, (int, float)) and isinstance(ascent_wall, (int, float)) and ascent_wall > 0:
                ascent_rtf = t_bo2 / ascent_wall
            orbit_ms = entry.get("orbit_solve_ms")
            total_s = entry.get("total_s")
            if total_s is None and isinstance(ascent_wall, (int, float)) and isinstance(orbit_ms, (int, float)):
                total_s = ascent_wall + orbit_ms / 1000.0
            total_rtf = entry.get("solve_rtf")
            gnc_rt_rows.append([
                (_esc(str(entry.get("nav_filter", "")).upper()), False),
                (_fmt(t_bo2, ".2f", " s"), True),
                (_fmt(ascent_wall, ".2f", " s"), True),
                (_fmt_rtf(ascent_rtf), True),
                (_fmt(orbit_ms, ".1f"), True),
                (_fmt(total_s, ".2f", " s"), True),
                (_fmt_rtf(total_rtf), True),
            ])
        body.append(
            _render_table(
                [
                    ("Nav Filter", False),
                    ("Ascent Sim", True),
                    ("Ascent Wall", True),
                    ("Ascent RTF", True),
                    ("Orbit 8 h [ms]", True),
                    ("Total Wall", True),
                    ("Total RTF", True),
                ],
                gnc_rt_rows,
            )
        )
        body.append(
            '<p class="note">Closed-loop ascent runs a fixed <code>200 Hz</code> RK4 loop coupling unmodified '
            '<code>RocketPlant6DOF</code> (C99), 5 Hz TVC actuator, LN-200S IMU, 5 Hz TR-2S GPS, and Rumoca '
            '<code>StrapdownINS</code> navigation (MEKF/UKF), followed by adaptive DOP853 8 h J2 orbital propagation.</p>'
        )
        if has_plot("plots/ascent_to_orbit_gnc.png"):
            body.append(
                _figure(
                    "plots/ascent_to_orbit_gnc.png",
                    "Closed-loop GNC diagnostics",
                    "5 Hz / ±15° TVC gimbal response, Stage 1 loads, Stage 2 PEG + GEMS yaw weave, and Rumoca-driven MEKF/UKF estimation errors with ±3σ bounds.",
                )
            )
        if has_plot("plots/ascent_to_orbit_tvc.png"):
            body.append(
                _figure(
                    "plots/ascent_to_orbit_tvc.png",
                    "TVC commands and actuator response",
                    "Stage 1 and Stage 2 zoomed pitch/yaw TVC commands vs achieved gimbal angles, full-ascent cone deflection (MEKF vs UKF), and 5 Hz actuator tracking lag.",
                )
            )
    return body


def render_two_stage_lv_section(el: dict[str, Any] | None, has_plot: Callable[[str], bool]) -> list[str]:
    """TwoStageLV-class LOX/RP-1 42-state closed-loop ascent (throttle + slosh + flex + notch)."""
    body = ['<h2 id="two_stage_lv">4. Two-Stage LV (42-State TwoStageLV RocketPlant6DOF)</h2>']
    entries = [el[k] for k in ("two_stage_lv_mekf", "two_stage_lv_ukf") if isinstance(el, dict) and isinstance(el.get(k), dict)]
    body.append(
        '<p class="note">Synthetic TwoStageLV-class vehicle (no ground truth): single throttle+TVC engine per stage, '
        "propellant slosh pendulums, two flexible bending modes, bending notch filter, 200 kg payload to a 400 km "
        "circular orbit. Slosh/flex/throttle are compile-time/runtime toggles that are off for NESC Case 17.</p>"
    )
    if entries:
        rows = []
        for e in entries:
            bo = e.get("burnout_elements", {})
            rows.append([
                (_esc(str(e.get("nav_filter", "")).upper()), False),
                (_fmt(e.get("t_bo1"), ".1f", " s"), True),
                (_fmt(e.get("t_bo2"), ".1f", " s"), True),
                (f'{_fmt(bo.get("hp_km"), ".1f")} × {_fmt(bo.get("ha_km"), ".1f")}', True),
                (_fmt(bo.get("ecc"), ".5f"), True),
                (_fmt(e.get("min_orb_alt_km"), ".1f", " km"), True),
                (_fmt(e.get("prop_margin_kg"), ".1f", " kg"), True),
                (_fmt(e.get("max_ax_g"), ".2f", " g"), True),
                (_fmt(e.get("max_qbar_kpa"), ".1f", " kPa"), True),
                (_fmt((e.get("max_slosh_disp_m") or 0.0) * 1e3, ".1f", " mm"), True),
                (_fmt((e.get("max_flex_tip_m") or 0.0) * 1e3, ".2f", " mm"), True),
                (_fmt(e.get("nav_pos_rmse_m"), ".2f", " m"), True),
            ])
        body.append(
            _render_table(
                [
                    ("Filter", False),
                    ("t_bo1", True),
                    ("t_bo2", True),
                    ("hp × ha [km]", True),
                    ("ecc", True),
                    ("Min Orbit Alt", True),
                    ("Prop Margin", True),
                    ("Peak Axial", True),
                    ("Peak q̄", True),
                    ("Slosh Disp", True),
                    ("Flex Tip", True),
                    ("Nav Pos RMSE", True),
                ],
                rows,
            )
        )
    else:
        body.append('<p class="note">No TwoStageLV metrics available.</p>')
    if has_plot("plots/two_stage_lv_flex_slosh.png"):
        body.append(_figure("plots/two_stage_lv_flex_slosh.png", "TwoStageLV flex/slosh/throttle diagnostics", "Throttle, axial acceleration, slosh displacement and flex tip deflection through the closed-loop ascent."))
    return body


def render_models_section(plants: dict[str, Any] | None, junit: dict[str, int] | None) -> list[str]:
    body = ['<h2 id="models">5. Modelica Plants &amp; Multi-Target Codegen</h2>']
    if isinstance(plants, dict) and plants.get("plants"):
        prows = []
        for p in plants["plants"]:
            prows.append([
                (f'<code>{_esc(p["qname"])}</code>', False),
                (str(p["n_states"]), True),
                (str(p["n_inputs"]), True),
                (str(p["n_params"]), True),
                (str(p["n_algebraic_loops"]), True),
                ("Yes" if (p.get("balanced") and p.get("matched")) else "No", False),
                (", ".join(f"<code>{_esc(t)}</code>" for t in p.get("targets", [])), False),
            ])
        body.append(
            _render_table(
                [
                    ("Plant Model", False),
                    ("States", True),
                    ("Inputs", True),
                    ("Params", True),
                    ("Alg. Loops", True),
                    ("Balanced", False),
                    ("Targets", False),
                ],
                prows,
            )
        )
    if junit is not None:
        body.append(
            f'<p class="note">CI pytest summary: <strong>{junit["passed"]} passed</strong>, '
            f'{junit["failures"]} failed, {junit["errors"]} errors, {junit["skipped"]} skipped '
            f'({junit["tests"]} total).</p>'
        )
    return body


def render_hl20_benchmark_section(
    hl20_bench: dict[str, Any] | None,
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = ['<h2 id="hl20-dyad">6. HL-20 Benchmark: Rumoca vs. JuliaHub Dyad</h2>']
    if not (isinstance(hl20_bench, dict) and hl20_bench.get("comparison_matrix")):
        body.append(
            '<p class="note">Run <code>make hl20-benchmark</code> to generate '
            '<code>results/hl20_dyad_benchmark.json</code> and comparison plots.</p>'
        )
        return body

    repo_url = _esc(str(hl20_bench.get("dyad_repo_url", "https://github.com/DyadLang/HL20Demo")))
    ci_note = _esc(str(hl20_bench.get("dyad_ci_blocked_reason", "")))
    body.append(
        f'<p class="note">Side-by-side numbers comparing Rumoca <code>unified_hl20</code> + '
        f'<code>libhl20_aero.so</code> (measured in CI) against published metrics and checked-in snapshots from '
        f'<a href="{repo_url}"><code>DyadLang/HL20Demo</code></a> '
        f'(<code>docs/trim-rodas5p-validation.md</code>, Dyad 3.6.0 / Julia 1.13.4, 2026-12-27). '
        f'<strong>License:</strong> no <code>LICENSE</code> file is published on <code>DyadLang/HL20Demo</code> '
        f'or <code>DyadLang/DyadDemos</code> (all rights reserved by default; excluded from this repo&rsquo;s MIT license). '
        f'<strong>CI status:</strong> {ci_note}</p>'
    )

    body.append('<h3>6.1 Performance &amp; Accuracy Comparison</h3>')
    rows = [
        [
            (f"<strong>{_esc(r['dimension'])}</strong>", False),
            (_esc(r["rumoca"]), False),
            (_esc(r["dyad"]), False),
        ]
        for r in hl20_bench["comparison_matrix"]
    ]
    body.append(
        _render_table(
            [
                ("Metric", False),
                ("Rumoca (Measured in CI)", False),
                ("DyadLang/HL20Demo (Published / Snapshot)", False),
            ],
            rows,
        )
    )
    if has_plot("plots/hl20_dyad_benchmark.png"):
        body.append(
            _figure(
                "plots/hl20_dyad_benchmark.png",
                "Rumoca HL-20 benchmark",
                "Measured C99 kernel throughput, closed-loop 50 Hz RK4 real-time factors, and artifact footprint for unified_hl20 + libhl20_aero.so.",
            )
        )

    t0d = hl20_bench.get("trim0_vs_dyad")
    if isinstance(t0d, dict) and t0d.get("errors"):
        errs = t0d["errors"]
        errs_nasa = t0d.get("errors_vs_nasa") or {}
        body.append('<h3>6.2 Trim Case 0 Trajectory Residual vs. NASA TM-107580 &amp; DyadLang/HL20Demo</h3>')
        body.append(
            '<p class="note">10 s aft pitch stick pulse (<code>300 KEAS, 10,000 ft</code>, <code>t ∈ [1, 2] s</code>) '
            'comparing Rumoca <code>unified_hl20</code> and the checked-in <code>DyadLang/HL20Demo</code> snapshot '
            '(<code>TestHL20FullSystem_pitchpulse_sig0..4.ref</code>; wall time not published) against the original '
            '1991 NASA TM-107580 scans (<code>F-5</code>, <code>F-9</code>, <code>F-20</code>, <code>F-21</code>). '
            '<strong>Note:</strong> NASA numerical time series are <em>optically digitized</em> from the deskewed PDF '
            'scans via connected-component centerline tracing (no simulation prior); <code>n_z</code> has no single-panel '
            'crop in the Appendix F overlay set. For all 12 Appendix F overlay cases, see the '
            '<a href="hl20_appf/index.html">Appendix F Overlay Gallery</a>.</p>'
        )
        chan_labels = [
            ("alpha_deg", "α [deg]", ".4f"),
            ("q_deg_s", "q [deg/s]", ".4f"),
            ("de_cmd_deg", "δ_e,cmd [deg]", ".4f"),
            ("dle_deg", "δ_wf,L [deg]", ".4f"),
            ("nz_g", "n_z [g]", ".4f"),
        ]
        d_rows = []
        for key, lbl, fmt in chan_labels:
            en = errs_nasa.get(key)
            r_nasa = f"{_fmt(en.get('rumoca_rmse'), fmt)} / {_fmt(en.get('rumoca_max'), fmt)}" if en else "—"
            d_nasa = f"{_fmt(en.get('dyad_rmse'), fmt)} / {_fmt(en.get('dyad_max'), fmt)}" if en else "—"
            r_dyad = f"{_fmt(errs.get(key, {}).get('rmse'), fmt)} / {_fmt(errs.get(key, {}).get('max_abs'), fmt)}"
            d_rows.append([
                (lbl, False),
                (r_nasa, True),
                (d_nasa, True),
                (r_dyad, True),
            ])
        body.append(
            _render_table(
                [
                    ("Signal", False),
                    ("Rumoca vs. NASA (RMSE / Max)", True),
                    ("Dyad vs. NASA (RMSE / Max)", True),
                    ("Rumoca vs. Dyad (RMSE / Max)", True),
                ],
                d_rows,
            )
        )
        if has_plot("plots/hl20_trim0_vs_dyad.png"):
            body.append(
                _figure(
                    "plots/hl20_trim0_vs_dyad.png",
                    "HL-20 Trim Case 0: Rumoca vs Dyad vs NASA TM-107580",
                    "3-trace overlay on deskewed 1991 NASA TM-107580 scans (t ∈ [0, 10] s): optically traced NASA curve (dotted black), DyadLang/HL20Demo snapshot (dashed orange), and Rumoca unified_hl20 (solid blue).",
                )
            )
    return body

