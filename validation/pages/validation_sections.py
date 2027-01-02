"""Validation HTML section renderers (NESC atmos/orbital, lunar, reentry, SimuPy)."""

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
                (_fmt(r.get("max_rate_err_deg_s"), ".3e") if "max_rate_err_deg_s" in r else "—", True),
                (_fmt(r.get("max_sens_pos_err_m"), ".3e") if "max_sens_pos_err_m" in r else "—", True),
                (_fmt_rtf(r.get("speedup_x")), True),
            ])
        body.append(
            '<p class="note">Executed on the lean 13-state hybrid <code>unified_lunar</code> build '
            '(<code>enable_lunar_env = true</code>) with DE440 spline ephemerides '
            '(<code>&lt;1.5 cm</code>, <code>&lt;5e-13 rad</code>) and GRAIL '
            '<code>gggrx_1200a</code> (pure Modelica <code>8×8</code>; C99 normalized Cunningham '
            '<code>320×320</code> for <code>Lunar_03</code>). Full-trajectory max errors reported vs NASA <code>sim_07</code>.</p>'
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
                    ("Max |Δω| [deg/s]", True),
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


def render_reentry_section(
    hl20: dict[str, Any] | None,
    has_plot: Callable[[str], bool],
) -> list[str]:
    body = ['<h2 id="val-reentry">4. Reentry Check-Cases (NASA HL-20, TM-107580)</h2>']
    if not (isinstance(hl20, dict) and hl20.get("static_shots")):
        body.append(
            '<div class="placeholder-card">'
            'Validation metrics for the <strong>NASA HL-20 Lifting Body</strong> '
            '(<code>NASA-TM-107580</code>) are generated in the <code>reentry-validation</code> CI job.'
            '</div>'
        )
        return body

    ss = hl20["static_shots"]
    g = hl20.get("entry_glide", {})
    trims = hl20.get("trim_envelope") or []
    appf = hl20.get("appf_overlays") or {}
    body.append(
        '<p class="note">'
        f'<strong>Static Aero:</strong> <code>{ss.get("n_checks", 144)}</code> checks '
        f'(<code>{ss.get("n_shots", 24)}</code> DAVE-ML Mod K staticShots), '
        f'max |ΔC| = <code>{_fmt(ss.get("max_err"), ".3e")}</code> (tol <code>1.0e-6</code>) &middot; '
        f'<strong>Trim Envelope:</strong> <code>{len(trims)}</code> points (M 0.3–4.0) &middot; '
        f'<strong>Appendix F Overlays:</strong> <code>{len(appf)}</code> maneuvers '
        '(Pitch, Roll, Yaw, Speedbrake &times; Subsonic / Mach 2 / Mach 4) &middot; '
        f'<strong>Glide:</strong> M <code>{_fmt(g.get("mach_start"), ".2f")} → {_fmt(g.get("mach_end"), ".2f")}</code> '
        f'(<code>{_fmt(g.get("alt_start_m", 0) / 1000.0 if g.get("alt_start_m") else None, ".1f")} → '
        f'{_fmt(g.get("alt_end_m", 0) / 1000.0 if g.get("alt_end_m") else None, ".1f")} km</code>, '
        f'α ∈ [<code>{_fmt(g.get("min_alpha_deg"), ".1f")}°</code>, <code>{_fmt(g.get("max_alpha_deg"), ".1f")}°</code>]).'
        '</p>'
    )

    body.append('<h3>4.1 Static Aerodynamics &amp; 1-g Trim Envelope</h3>')
    err_by_c = ss.get("max_err_by_coeff")
    if isinstance(err_by_c, dict) and err_by_c:
        coeff_labels = {
            "CL": "C_L (Lift)",
            "CD": "C_D (Drag)",
            "CY": "C_Y (Sideforce)",
            "CR": "C_l / C_R (Roll moment)",
            "CM": "C_m (Pitch moment)",
            "CN": "C_n (Yaw moment)",
        }
        c_rows = [
            [
                (f"<strong>{_esc(coeff_labels.get(k, k))}</strong>", False),
                (_fmt(val, ".3e"), True),
                ("1.000e-06", True),
                ("PASS" if float(val) <= 1e-6 else "FAIL", False),
            ]
            for k, val in err_by_c.items()
        ]
        body.append(
            _render_table(
                [("Coefficient (24 Static Shots)", False), ("Max |ΔC|", True), ("NASA Tol", True), ("Status", False)],
                c_rows,
            )
        )
    if trims:
        rows = [
            [
                (_fmt(r.get("mach"), ".2f"), True),
                (_fmt(r.get("alt_m"), ".0f"), True),
                (_fmt(r.get("alpha_deg"), ".2f"), True),
                (_fmt(r.get("de_deg"), ".2f"), True),
                (_fmt(r.get("dbfu_deg"), ".2f"), True),
                (_fmt(r.get("gamma_deg"), ".2f"), True),
                (_fmt(r.get("L_over_D"), ".2f"), True),
                (_fmt(abs(r["CM_cm"]) if isinstance(r.get("CM_cm"), (int, float)) else None, ".2e"), True),
                (_fmt(r.get("qdot_rad_s2"), ".2e"), True),
                (_fmt(r.get("residual_norm"), ".2e"), True),
            ]
            for r in trims
        ]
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
                    ("|C_m,cg|", True),
                    ("q̇ [rad/s²]", True),
                    ("Res ‖f‖", True),
                ],
                rows,
            )
        )
    if has_plot("plots/hl20_static_and_trim.png"):
        body.append(
            _figure(
                "plots/hl20_static_and_trim.png",
                "HL-20 static shots and trim",
                "24 DAVE-ML staticShot residuals, trimmed 1-g L/D envelope, and elevon/upper-flap trim deflections.",
            )
        )

    body.append('<h3>4.2 Dynamic Check-Cases — NASA TM-107580 Appendix F Overlays</h3>')
    body.append(
        '<p class="note">'
        f'<a href="hl20_appf/index.html"><strong>Open full Appendix F overlay gallery ({len(appf)} cases, 48 calibrated panels)</strong></a> '
        '&middot; Deskewed, tick-calibrated crops from the original Dec 1991 NASA TM-107580 PDF '
        '(extracted via <code>tools/extract_hl20_appf.py</code>) rendered directly behind Rumoca '
        '<code>unified_hl20</code> curves (blue) with the full 4-axis Sec. 4.1 + Appendix B-11 FCS. '
        'Note: Appendix F index <code>F-1</code> lists Trim Case 4 at <code>105,000 ft</code>, while plot headers '
        '<code>F-163..F-242</code> run at <code>104,000 ft</code>.</p>'
    )
    if appf:
        appf_rows = [
            [
                (f'<a href="hl20_appf/index.html#{_esc(k)}"><code>{_esc(k)}</code></a>', False),
                (_fmt(v.get("mach0"), ".3f"), True),
                (_fmt(v.get("alt0_m"), ".0f"), True),
                (_fmt(v.get("alpha_peak_deg"), ".2f"), True),
                (_fmt(v.get("beta_peak_deg"), ".2f", signed=True), True),
                (_fmt(v.get("p_peak_deg_s"), ".2f", signed=True), True),
                (_fmt(v.get("q_peak_deg_s"), ".2f", signed=True), True),
                (_fmt(v.get("r_peak_deg_s"), ".2f", signed=True), True),
                (_fmt_ms_auto(v.get("wall_s", 0.0) * 1e3), True),
                (_fmt_rtf(v.get("rtf")), True),
            ]
            for k, v in appf.items()
        ]
        body.append(
            _render_table(
                [
                    ("Case", False),
                    ("Mach₀", True),
                    ("Alt₀ [m]", True),
                    ("α_peak [°]", True),
                    ("β_peak [°]", True),
                    ("p_peak [°/s]", True),
                    ("q_peak [°/s]", True),
                    ("r_peak [°/s]", True),
                    ("Wall", True),
                    ("RTF", True),
                ],
                appf_rows,
            )
        )

    overlay_previews = [
        (
            "plots/hl20_appf_overlay_trim0_pitch.png",
            "TM-107580 Appendix F Trim Case 0 pitch overlay",
            "Trim Case 0 Pitch (300 KEAS, 10,000 ft, AFT pulse): α vs F-5, q vs F-9, δ_e,cmd vs F-20, δ_wf,L vs F-21.",
        ),
        (
            "plots/hl20_appf_overlay_trim2_yaw.png",
            "TM-107580 Appendix F Trim Case 2 yaw overlay",
            "Trim Case 2 Yaw (Mach 2.0, 58,700 ft, pedal pulse, B-11 supersonic mixer): β, p (+81°/s roll coupling), r, δ_r,cmd.",
        ),
        (
            "plots/hl20_appf_overlay_trim4_sb.png",
            "TM-107580 Appendix F Trim Case 4 speedbrake overlay",
            "Trim Case 4 Speedbrake (Mach 4.0, 104,000 ft, 60° SB pulse): α, q, δ_e,cmd, δ_bfl,L.",
        ),
    ]
    for src, alt, cap in overlay_previews:
        if has_plot(src):
            body.append(_figure(src, alt, cap))

    body.append('<h3>4.3 Continuous Supersonic-to-Subsonic Reentry Glide</h3>')
    if has_plot("plots/hl20_pitch_pulses.png"):
        body.append(
            _figure(
                "plots/hl20_pitch_pulses.png",
                "HL-20 pitch pulse summary",
                "Closed-loop 1-s pitch-stick pulse responses on unified_hl20 at M = 0.8 (AFT), 2.0 (FWD), and 4.0 (AFT) using the repository FCS.",
            )
        )
    if has_plot("plots/hl20_entry_glide.png"):
        body.append(
            _figure(
                "plots/hl20_entry_glide.png",
                "HL-20 reentry glide",
                "Continuous Mach 4.0 → 0.56 reentry glide on unified_hl20 with trim-scheduled FCS.",
            )
        )
    return body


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


