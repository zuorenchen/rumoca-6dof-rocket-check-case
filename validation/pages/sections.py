"""HTML section renderers for the static Rumoca 6-DoF validation report."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from validation.pages.html_utils import _esc, _figure, _fmt, _fmt_ms_auto, _fmt_rtf, _render_table

CASE17_DISPLAY_COLS: tuple[tuple[str, str], ...] = (
    ("altitudeMsl_ft", "altitudeMsl_ft [ft]"),
    ("longitude_deg", "longitude_deg [deg]"),
    ("eiVelocity_3d_ft_s", "eiVelocity_3d [ft/s]"),
    ("eulerAngle_deg_Pitch", "eulerAngle_deg_Pitch [deg]"),
    ("bodyAngularRateWrtEi_deg_s_Pitch", "bodyAngularRate_Pitch [deg/s]"),
    ("localGravity_ft_s2", "localGravity [ft/s²]"),
    ("airDensity_slug_ft3", "airDensity [slug/ft³]"),
    ("mach", "mach"),
    ("dynamicPressure_lbf_ft2", "dynamicPressure [lbf/ft²]"),
    ("aero_bodyForce_lbf_X", "aero_bodyForce_X [lbf]"),
    ("aero_bodyForce_lbf_Z", "aero_bodyForce_Z [lbf]"),
    ("aero_bodyMoment_ftlbf_M", "aero_bodyMoment_M [ft·lbf]"),
)


def render_nesc_passive_section(
    nesc: dict[str, Any] | None,
    case_link: Callable[[str], str],
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = [
        '<h2 id="val-atmosphere">1. Atmosphere Check-Cases (Atmos 01–10 &amp; Case 17; F-16 ignored)</h2>',
        '<h3 id="nesc-passive">1.1 Passive Atmospheric (Atmos 01–10, t = 30 s)</h3>',
    ]
    if isinstance(nesc, dict) and nesc.get("passive"):
        rows = []
        for r in nesc["passive"]:
            rows.append([
                (case_link(r["case_id"]), False),
                (_esc(r.get("description", "")), False),
                (_fmt(r.get("final_pos_err_ft"), ".3f"), True),
                (_fmt(r.get("max_pos_err_ft"), ".3f"), True),
                (_fmt(r.get("max_vel_err_fps"), ".4f"), True),
                (_fmt(r.get("max_alt_err_ft"), ".3f"), True),
                (f'{_fmt(r.get("ensemble_best_ft"), ".3f")} / {_fmt(r.get("ensemble_median_ft"), ".3f")}', True),
                (_fmt(r.get("max_euler_err_deg"), ".4f"), True),
                (_fmt(r.get("max_rate_err_deg_s"), ".4f"), True),
                (_fmt(r.get("solve_ms"), ".1f"), True),
                (_fmt_rtf(r.get("solve_rtf")), True),
            ])
        body.append(
            _render_table(
                [
                    ("Case", False),
                    ("Description", False),
                    ("SIM 04 Final Δr [ft]", True),
                    ("Max Δr [ft]", True),
                    ("Max Vel [ft/s]", True),
                    ("Max Alt [ft]", True),
                    ("Ens. Best / Med [ft]", True),
                    ("Max Euler [deg]", True),
                    ("Max Rate [deg/s]", True),
                    ("Solve [ms]", True),
                    ("RTF", True),
                ],
                rows,
            )
        )
    else:
        body.append('<p class="note">No NESC passive metrics found.</p>')
    if has_plot("plots/passive_cases_validation.png"):
        body.append(_figure("plots/passive_cases_validation.png", "Passive cases validation", "Passive 13-state stepping-stone cases vs NASA NESC ensemble."))
    return body


def render_case17_section(
    nesc: dict[str, Any] | None,
    bench: dict[str, Any] | None,
    simupy_set: set[str],
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = ['<h3 id="nesc-case17">1.2 Atmospheric Case 17 (Two-Stage Rocket, t = 200 s)</h3>']
    if isinstance(nesc, dict) and nesc.get("case17"):
        c17 = nesc["case17"]
        phases = c17.get("phases", {})
        pkeys = [
            "S1_burn [0, 37.38s]",
            "Coast [37.38, 134.17s]",
            "S2_burn [134.17, 195.36s]",
            "Orbit [195.36, 200s]",
        ]
        c99 = bench.get("c99", {}) if isinstance(bench, dict) else {}
        fin = c17.get("final_pos_err_ft", {})
        mvel = c17.get("max_vel_err_fps", {})
        rows17 = [
            [
                ("<strong>Rumoca (Py DOP853)</strong>", False),
                *[(_fmt(phases.get(k, {}).get("py_max_ft"), ".3f"), True) for k in pkeys],
                (f'<strong>{_fmt(fin.get("py"), ".4f")}</strong>', True),
                (_fmt(mvel.get("py"), ".4f"), True),
                (_fmt(c17.get("solve_ms_py"), ".1f"), True),
                (_fmt_rtf(c17.get("solve_rtf_py")), True),
            ],
            [
                ("<strong>Rumoca (C99 RK4, dt=2 ms)</strong>", False),
                *[(_fmt(phases.get(k, {}).get("c_max_ft"), ".3f"), True) for k in pkeys],
                (f'<strong>{_fmt(fin.get("c"), ".4f")}</strong>', True),
                (_fmt(mvel.get("c"), ".4f"), True),
                (_fmt(c99.get("flight_ms"), ".1f"), True),
                (_fmt_rtf(c99.get("flight_rtf")), True),
            ],
            [
                ("NESC SIM 05 (1 kHz ref)", False),
                *[(_fmt(phases.get(k, {}).get("05_max_ft"), ".3f"), True) for k in pkeys],
                (_fmt(fin.get("sim05"), ".4f"), True),
                (_fmt(mvel.get("sim05"), ".4f"), True),
                ("—", True),
                ("—", True),
            ],
            [
                ("Rumoca Py vs C99", False),
                ("—", True),
                ("—", True),
                ("—", True),
                ("—", True),
                (_fmt(fin.get("py_vs_c"), ".4f"), True),
                ("—", True),
                ("—", True),
                ("—", True),
            ],
        ]
        body.append("<h3>Phase-wise &amp; Final 3D ECI Error vs SIM 04</h3>")
        body.append(
            _render_table(
                [
                    ("Run", False),
                    ("S1 Burn [ft]", True),
                    ("Coast [ft]", True),
                    ("S2 Burn [ft]", True),
                    ("Orbit [ft]", True),
                    ("Final Pos [ft]", True),
                    ("Max Vel [ft/s]", True),
                    ("Solve [ms]", True),
                    ("RTF", True),
                ],
                rows17,
            )
        )

        ev_ref = c17.get("events_sim04_ref") or {}
        ev_py = c17.get("events_py") or {}
        ev_c = c99.get("events") or {}
        body.append("<h3>Discrete Event Timing (Zero-Delay Root Finding)</h3>")
        body.append(
            _render_table(
                [("Event", False), ("SIM 04 [s]", True), ("Rumoca Py [s]", True), ("Rumoca C99 [s]", True)],
                [
                    [("Stage 1 burnout (<code>t_bo1</code>)", False), (_fmt(ev_ref.get("t_bo1"), ".6f"), True), (_fmt(ev_py.get("t_bo1"), ".9f"), True), (_fmt(ev_c.get("t_bo1"), ".9f"), True)],
                    [("Stage separation (<code>t_stage</code>)", False), (_fmt(ev_ref.get("t_stage"), ".6f"), True), (_fmt(ev_py.get("t_stage"), ".9f"), True), (_fmt(ev_c.get("t_stage"), ".9f"), True)],
                    [("Stage 2 burnout (<code>t_bo2</code>)", False), (_fmt(ev_ref.get("t_bo2"), ".6f"), True), (_fmt(ev_py.get("t_bo2"), ".9f"), True), (_fmt(ev_c.get("t_bo2"), ".9f"), True)],
                ],
            )
        )

        col_rep = c17.get("col_report", {})
        col_rows = []
        for key, label in CASE17_DISPLAY_COLS:
            if key not in col_rep:
                continue
            d = col_rep[key]
            spec = ".4e" if key in {"airDensity_slug_ft3", "longitude_deg", "localGravity_ft_s2", "bodyAngularRateWrtEi_deg_s_Pitch"} else ".4f"
            col_rows.append([
                (f"<code>{_esc(label)}</code>", False),
                (_fmt(d.get("py_max"), spec), True),
                (_fmt(d.get("c_max"), spec), True),
                (_fmt(d.get("sim05_max"), spec), True),
            ])
        body.append("<h3>Key Channel Max |Error| vs SIM 04</h3>")
        body.append(
            _render_table(
                [("Channel", False), ("Rumoca (Py)", True), ("Rumoca (C99)", True), ("NESC SIM 05", True)],
                col_rows,
            )
        )
    if "Atmos_17" in simupy_set:
        body.append('<p class="note">Per-channel SimuPy-Flight-style plots: <a href="simupy/Atmos_17.html"><code>simupy/Atmos_17.html</code></a></p>')
    if has_plot("plots/case17_overview.png"):
        body.append(_figure("plots/case17_overview.png", "Case 17 overview", "Case 17 trajectory &amp; loads vs SIM 04/05/06."))
    if has_plot("plots/case17_residuals_vs_sim04.png"):
        body.append(_figure("plots/case17_residuals_vs_sim04.png", "Case 17 residuals", "Case 17 residuals relative to SIM 04 (22 ft target band = SIM 05 spread)."))
    return body


def render_nesc_orbital_section(
    nesc: dict[str, Any] | None,
    case_link: Callable[[str], str],
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = ['<h2 id="nesc-orbital">2. Orbital Check-Cases (All 26 Scenarios, 8 h vs SIM B)</h2>']
    if isinstance(nesc, dict) and nesc.get("orbital"):
        orb_rows = []
        omap: dict[str, dict[str, Any]] = {}
        skipped_notes: list[str] = []
        for r in nesc["orbital"]:
            cid = r["case_id"]
            omap[cid] = r
            rho_str = "fixed ρ" if cid == "Orbit_06A" else _fmt(r.get("med_rho_rel_pct"), ".2f", "%")
            if r.get("skipped"):
                skipped_notes.append(f"{cid}: {', '.join(r['skipped'])}")
            orb_rows.append([
                (case_link(cid), False),
                (_esc(r.get("description", "")), False),
                (_fmt(r.get("final_eci_err_m"), ".3f"), True),
                (_fmt(r.get("max_eci_err_m"), ".3f"), True),
                (_fmt(r.get("max_vel_err_mps"), ".4f"), True),
                (_fmt(r.get("max_ecef_err_m"), ".3f"), True),
                (_fmt(r.get("max_eul_err_deg"), ".4f"), True),
                (_fmt(r.get("max_rate_err_deg_s"), ".5f"), True),
                (rho_str, True),
                (_fmt(r.get("solve_ms"), ".1f"), True),
                (_fmt_rtf(r.get("solve_rtf")), True),
            ])
        body.append(
            _render_table(
                [
                    ("Case", False),
                    ("Description", False),
                    ("Final ECI [m]", True),
                    ("Max ECI [m]", True),
                    ("Max Vel [m/s]", True),
                    ("Max ECEF [m]", True),
                    ("Max LVLH Euler [deg]", True),
                    ("Max Rate [deg/s]", True),
                    ("Med ρ Err", True),
                    ("Solve [ms]", True),
                    ("RTF", True),
                ],
                orb_rows,
            )
        )
        notes = []
        c06c = omap.get("Orbit_06C", {}).get("sim_c_final_eci_err_m")
        c06d = omap.get("Orbit_06D", {}).get("sim_c_final_eci_err_m")
        if c06c is not None or c06d is not None:
            notes.append(
                f"Pulse vs SIM C: <code>Orbit_06C</code> {_fmt(c06c, '.4f')} m, "
                f"<code>Orbit_06D</code> {_fmt(c06d, '.4f')} m (SIM B fixed-step lag across pulse edges)."
            )
        notes.append("<code>Orbit_06A</code> uses fixed ρ = 1.4e-12 kg/m³ in EOM while SIM B logs dynamic MET density.")
        if skipped_notes:
            notes.append(f"Skipped corrupted NASA archive(s): <code>{_esc('; '.join(skipped_notes))}</code>.")
        body.append(f'<p class="note">{" ".join(notes)}</p>')
    if has_plot("plots/orbital_cases_validation.png"):
        body.append(_figure("plots/orbital_cases_validation.png", "Orbital cases validation", "Orbital 13-state check-cases vs SIM B (gravity, MET density, drag/escape, LVLH pitch)."))
    return body


def render_lunar_section(
    lunar: list[dict[str, Any]] | None,
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = ['<h2 id="val-lunar">3. Lunar Check-Cases (NESC 2023, Cases 1–9b)</h2>']
    if isinstance(lunar, list) and lunar:
        rows = []
        for r in lunar:
            rows.append([
                (f"<code>{_esc(r.get('case_id', ''))}</code>", False),
                (_esc(r.get("body", "")), False),
                (_esc(r.get("grav_model", "")), False),
                ("On" if r.get("third_body") else "Off", False),
                (_fmt(r.get("duration_s"), ".0f"), True),
                (_fmt(r.get("max_pos_err_m"), ".3e") if "max_pos_err_m" in r else "—", True),
                (_fmt(r.get("max_vel_err_mps"), ".3e") if "max_vel_err_mps" in r else "—", True),
                (_fmt(r.get("max_att_err_deg"), ".3e") if "max_att_err_deg" in r else "—", True),
                (_fmt(r.get("max_sens_pos_err_m"), ".3e") if "max_sens_pos_err_m" in r else "—", True),
                (_fmt_rtf(r.get("speedup_x")), True),
            ])
        body.append(
            '<p class="note">Executed on the lean 13-state hybrid <code>unified_lunar</code> build '
            '(<code>enable_lunar_env = true</code>) with DE440 spline ephemerides '
            '(<code>&lt;1.5 cm</code>, <code>&lt;5e-13 rad</code>) and GRAIL '
            '<code>gggrx_1200a</code> (pure Modelica <code>8×8</code>; C99 normalized Cunningham '
            '<code>320×320</code> for <code>Lunar_03</code>). Errors reported vs NASA <code>sim_07</code>.</p>'
        )
        body.append(
            _render_table(
                [
                    ("Case", False),
                    ("Body", False),
                    ("Gravity", False),
                    ("Sun/Earth 3B", False),
                    ("Duration [s]", True),
                    ("Max |Δr| [m]", True),
                    ("Max |Δv| [m/s]", True),
                    ("Max |Δθ| [deg]", True),
                    ("Sensor |Δr| [m]", True),
                    ("RTF", True),
                ],
                rows,
            )
        )
        if has_plot("plots/lunar_summary_errors.png"):
            body.append(_figure("plots/lunar_summary_errors.png", "Lunar validation errors", "Max position and attitude error across all 17 NASA NESC 2023 Lunar check-cases vs sim_07."))
        if has_plot("plots/lunar_orbits_and_attitude.png"):
            body.append(_figure("plots/lunar_orbits_and_attitude.png", "Representative lunar trajectories", "GRAIL 320×320 altitude (Lunar 03), 7-day NRHO (Lunar 08), and 12-phase torque rates (Lunar 09b)."))
    else:
        body.append(
            '<div class="placeholder-card">'
            'Validation metrics for the 17 <strong>NASA NESC 2023 Lunar Check-Cases</strong> '
            '(<code>Cases 1–9b</code>) are generated in the <code>lunar-validation</code> CI job.'
            '</div>'
        )
    return body


def render_lunar_placeholder_section() -> list[str]:
    return render_lunar_section(None, lambda _p: False)


def render_reentry_section(
    hl20: dict[str, Any] | None,
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = ['<h2 id="val-reentry">4. Reentry Check-Cases (NASA HL-20, TM-107580)</h2>']
    if isinstance(hl20, dict) and hl20.get("static_shots"):
        ss = hl20["static_shots"]
        g = hl20.get("entry_glide", {})
        body.append(
            f'<p class="note">Executed on the lean 13-state hybrid <code>unified_hl20</code> build '
            f'(<code>enable_hl20_aero = true</code>) coupled with the exact C99 DAVE-ML evaluator '
            f'(<code>HL20_aero.dml</code> Mod K, <code>{ss.get("n_checks", 144)}</code> checks across '
            f'<code>{ss.get("n_shots", 24)}</code> NASA staticShots, max |ΔC| = '
            f'<code>{_fmt(ss.get("max_err"), ".3e")}</code> vs tol <code>1.0e-6</code>; '
            f'<code>8.7e-18</code> vs DAVE-ML internalValues). '
            f'Continuous glide: M <code>{_fmt(g.get("mach_start"), ".2f")} → {_fmt(g.get("mach_end"), ".2f")}</code>, '
            f'alt <code>{_fmt(g.get("alt_start_m", 0) / 1000.0 if g.get("alt_start_m") else None, ".1f")} → '
            f'{_fmt(g.get("alt_end_m", 0) / 1000.0 if g.get("alt_end_m") else None, ".1f")} km</code>, '
            f'α ∈ [<code>{_fmt(g.get("min_alpha_deg"), ".1f")}°</code>, <code>{_fmt(g.get("max_alpha_deg"), ".1f")}°</code>].</p>'
        )
        trims = hl20.get("trim_envelope") or []
        if trims:
            rows = []
            for r in trims:
                rows.append([
                    (_fmt(r.get("mach"), ".2f"), True),
                    (_fmt(r.get("alt_m"), ".0f"), True),
                    (_fmt(r.get("alpha_deg"), ".2f"), True),
                    (_fmt(r.get("de_deg"), ".2f"), True),
                    (_fmt(r.get("dbfu_deg"), ".2f"), True),
                    (_fmt(r.get("gamma_deg"), ".2f"), True),
                    (_fmt(r.get("L_over_D"), ".2f"), True),
                    (_fmt(r.get("qdot_rad_s2"), ".2e"), True),
                ])
            body.append(
                _render_table(
                    [
                        ("Mach", True),
                        ("Alt [m]", True),
                        ("α [deg]", True),
                        ("δ_wf [deg]", True),
                        ("δ_bfu [deg]", True),
                        ("γ [deg]", True),
                        ("L/D", True),
                        ("q̇ [rad/s²]", True),
                    ],
                    rows,
                )
            )
        if has_plot("plots/hl20_static_and_trim.png"):
            body.append(_figure("plots/hl20_static_and_trim.png", "HL-20 static shots and trim", "24 DAVE-ML staticShot residuals, trimmed 1-g L/D envelope, and elevon/upper-flap trim deflections."))
        if has_plot("plots/hl20_pitch_pulses.png"):
            body.append(_figure("plots/hl20_pitch_pulses.png", "HL-20 pitch pulse responses", "Closed-loop 1-s pitch-stick pulse responses at Mach 0.8 (AFT), 2.0 (FWD), and 4.0 (AFT)."))
        if has_plot("plots/hl20_entry_glide.png"):
            body.append(_figure("plots/hl20_entry_glide.png", "HL-20 reentry glide", "Continuous Mach 4.0 → 0.56 reentry glide on unified_hl20 with trim-scheduled FCS."))
    else:
        body.append(
            '<div class="placeholder-card">'
            'Validation metrics for the <strong>NASA HL-20 Lifting Body</strong> '
            '(<code>NASA-TM-107580</code>) are generated in the <code>reentry-validation</code> CI job.'
            '</div>'
        )
    return body


def render_reentry_placeholder_section() -> list[str]:
    return render_reentry_section(None, lambda _p: False)


def render_simupy_section(case_ids: list[str], simupy_manifest: list[dict[str, Any]]) -> list[str]:
    body = ['<h2 id="simupy-plots">5. SimuPy-Flight-Style Comparison Plots</h2>']
    if case_ids:
        atmos_ids = [c for c in case_ids if c.startswith("Atmos_")]
        orb_ids = [c for c in case_ids if c.startswith("Orbit_")]
        total_pngs = sum(len(e.get("groups", [])) * 2 for e in simupy_manifest)
        body.append(
            f'<p class="note"><a href="simupy/index.html"><strong>Open full gallery index ({len(case_ids)} cases, {total_pngs} plots)</strong></a> '
            "&middot; Generated with unmodified NASA <code>nesc_testcase_helper.py</code> (NOSA-1.3).</p>"
        )
        if atmos_ids:
            links = " &middot; ".join(f'<a href="simupy/{_esc(c)}.html"><code>{_esc(c)}</code></a>' for c in atmos_ids)
            body.append(f"<p><strong>Atmospheric ({len(atmos_ids)}):</strong> {links}</p>")
        if orb_ids:
            links = " &middot; ".join(f'<a href="simupy/{_esc(c)}.html"><code>{_esc(c)}</code></a>' for c in orb_ids)
            body.append(f"<p><strong>Orbital ({len(orb_ids)}):</strong> {links}</p>")
    else:
        body.append('<p class="note">No SimuPy-style plot manifest found.</p>')
    return body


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
