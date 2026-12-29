#!/usr/bin/env python3
"""Generate SimuPy-Flight-style NESC comparison plots by reusing NASA's
unmodified ``nesc_testcase_helper.py`` (vendored under ``third_party/simupy_flight/``).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import types
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
HELPER_PATH = REPO_ROOT / "third_party" / "simupy_flight" / "nesc_testcase_helper.py"
REF_DATA = REPO_ROOT / "reference" / "data"
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_OUTPUT_DIR = RESULTS_DIR / "plots" / "simupy_style"

sys.path.insert(0, str(REPO_ROOT / "python"))

from compare import (
    ATMOS_CASE_IDS,
    ORBITAL_CASE_IDS,
    _is_corrupted_orbital_ref,
    load_csv,
)

# Exact Planet output indices from nasa/simupy-flight simupy_flight/__init__.py
PLANET_INDICES: dict[str, int] = {
    "p_x_idx": 0,
    "p_y_idx": 1,
    "p_z_idx": 2,
    "q_0_idx": 3,
    "q_1_idx": 4,
    "q_2_idx": 5,
    "q_3_idx": 6,
    "v_x_idx": 7,
    "v_y_idx": 8,
    "v_z_idx": 9,
    "omega_X_idx": 10,
    "omega_Y_idx": 11,
    "omega_Z_idx": 12,
    "lamda_D_idx": 13,
    "phi_D_idx": 14,
    "h_D_idx": 15,
    "psi_idx": 16,
    "theta_idx": 17,
    "phi_idx": 18,
    "rho_idx": 19,
    "c_s_idx": 20,
    "mu_idx": 21,
    "V_T_idx": 22,
    "alpha_idx": 23,
    "beta_idx": 24,
    "p_B_idx": 25,
    "q_B_idx": 26,
    "r_B_idx": 27,
    "V_N_idx": 28,
    "V_E_idx": 29,
    "V_D_idx": 30,
    "W_N_idx": 31,
    "W_E_idx": 32,
    "W_D_idx": 33,
}

ORBITAL_COLORS = {
    "A": "C0",
    "B": "C1",
    "C": "C2",
    "D": "C3",
    "E": "C4",
    "F": "C5",
    "soln": "C6",
}


class _CsvFrame:
    """Minimal pandas.DataFrame-compatible wrapper used when pandas is absent."""

    def __init__(self, index: np.ndarray, columns: dict[str, np.ndarray]) -> None:
        self.index = index
        self._columns = columns
        self.columns = list(columns.keys())

    def __contains__(self, key: object) -> bool:
        return key in self._columns

    def __getitem__(self, key: str) -> np.ndarray:
        return self._columns[key]

    def __setitem__(self, key: str, value: np.ndarray) -> None:
        self._columns[key] = value
        if key not in self.columns:
            self.columns.append(key)


def _ensure_fallback_stubs() -> None:
    """Register minimal stubs for optional upstream imports if not installed.

    Avoids installing simupy-flight directly (its setup.py pins numpy<2, which
    conflicts with numpy>=2.0 / jax / rumoca in this environment).
    """
    if "simupy" not in sys.modules and importlib.util.find_spec("simupy") is None:
        simupy_mod = types.ModuleType("simupy")
        bd_mod = types.ModuleType("simupy.block_diagram")
        bd_mod.DEFAULT_INTEGRATOR_OPTIONS = {}
        bd_mod.SimulationResult = types.SimpleNamespace
        utils_mod = types.ModuleType("simupy.utils")
        utils_mod.isclose = None
        simupy_mod.block_diagram = bd_mod
        simupy_mod.utils = utils_mod
        sys.modules["simupy"] = simupy_mod
        sys.modules["simupy.block_diagram"] = bd_mod
        sys.modules["simupy.utils"] = utils_mod

    if "simupy_flight" not in sys.modules and importlib.util.find_spec("simupy_flight") is None:
        sf_mod = types.ModuleType("simupy_flight")
        sf_mod.Planet = type("Planet", (), PLANET_INDICES)
        sf_mod.Vehicle = object
        sys.modules["simupy_flight"] = sf_mod

    if "pandas" not in sys.modules and importlib.util.find_spec("pandas") is None:
        pd_mod = types.ModuleType("pandas")

        def _read_csv(fname: str | Path, index_col: int = 0) -> _CsvFrame:
            data = load_csv(Path(fname))
            keys = list(data.keys())
            idx_key = keys[index_col]
            idx = data.pop(idx_key)
            return _CsvFrame(idx, data)

        pd_mod.read_csv = _read_csv
        pd_mod.DataFrame = _CsvFrame
        sys.modules["pandas"] = pd_mod


def load_simupy_helper() -> types.ModuleType:
    """Import the verbatim vendored ``nesc_testcase_helper.py`` safely."""
    if not HELPER_PATH.exists():
        raise FileNotFoundError(f"Missing vendored helper at {HELPER_PATH}")

    _ensure_fallback_stubs()

    # nesc_testcase_helper.py runs argparse.parse_args() at import time unless sys.ps1 exists.
    had_ps1 = hasattr(sys, "ps1")
    old_ps1 = getattr(sys, "ps1", None)
    try:
        sys.ps1 = ">>> "
        spec = importlib.util.spec_from_file_location("nesc_testcase_helper", HELPER_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load module spec from {HELPER_PATH}")
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
    finally:
        if had_ps1:
            sys.ps1 = old_ps1
        elif hasattr(sys, "ps1"):
            delattr(sys, "ps1")

    helper.nesc_options["interactive_mode"] = False
    helper.nesc_options["regression_test"] = False
    helper.nesc_options["include_simupy_in_autoscale"] = True
    helper.nesc_colors.update(ORBITAL_COLORS)
    return helper


def _make_frame(data: dict[str, np.ndarray]) -> Any:
    """Build a DataFrame-like baseline container compatible with plot_cols."""
    cols = dict(data)
    t = cols.pop("time")
    pd_mod = sys.modules.get("pandas")
    if pd_mod is not None and getattr(pd_mod, "DataFrame", None) is not _CsvFrame:
        return pd_mod.DataFrame(cols, index=t)
    return _CsvFrame(t, cols)


def _atmos_plot_specs(planet_cls: Any) -> list[tuple[str, str, list[int], list[str], list[str]]]:
    """Return the exact 5 plot groups from nesc_testcase_helper.plot_nesc_comparisons."""
    return [
        (
            "geodetic_pos",
            "Geodetic Position",
            [planet_cls.lamda_D_idx, planet_cls.phi_D_idx, planet_cls.h_D_idx],
            ["longitude_deg", "latitude_deg", "altitudeMsl_ft"],
            ["longitude, deg", "latitude, deg", "altitude, ft"],
        ),
        (
            "eulerangle",
            "Euler Angles (3-2-1)",
            [planet_cls.psi_idx, planet_cls.theta_idx, planet_cls.phi_idx],
            ["eulerAngle_deg_Yaw", "eulerAngle_deg_Pitch", "eulerAngle_deg_Roll"],
            ["$\\psi$, deg", "$\\theta$, deg", "$\\phi$, deg"],
        ),
        (
            "body_rates",
            "Body Angular Rates wrt ECI",
            [planet_cls.omega_X_idx, planet_cls.omega_Y_idx, planet_cls.omega_Z_idx],
            [
                "bodyAngularRateWrtEi_deg_s_Roll",
                "bodyAngularRateWrtEi_deg_s_Pitch",
                "bodyAngularRateWrtEi_deg_s_Yaw",
            ],
            ["$p$, deg/s", "$q$, deg/s", "$r$, deg/s"],
        ),
        (
            "inertial_pos",
            "Inertial (ECI) Position",
            [planet_cls.p_x_idx, planet_cls.p_y_idx, planet_cls.p_z_idx],
            ["eiPosition_ft_X", "eiPosition_ft_Y", "eiPosition_ft_Z"],
            ["inertial $x$, ft", "inertial $y$, ft", "inertial $z$, ft"],
        ),
        (
            "velocity_NED",
            "Earth-Relative Velocity (NED)",
            [planet_cls.V_N_idx, planet_cls.V_E_idx, planet_cls.V_D_idx],
            ["feVelocity_ft_s_X", "feVelocity_ft_s_Y", "feVelocity_ft_s_Z"],
            [
                "relative velocity\nN, ft/s",
                "relative velocity\nE, ft/s",
                "relative velocity\nD, ft/s",
            ],
        ),
    ]


ORBITAL_PLOT_SPECS: list[tuple[str, str, list[int], list[str], list[str]]] = [
    (
        "inertial_pos",
        "Inertial (ECI) Position",
        [0, 1, 2],
        ["eiPosition_m_X", "eiPosition_m_Y", "eiPosition_m_Z"],
        ["inertial $x$, m", "inertial $y$, m", "inertial $z$, m"],
    ),
    (
        "ecef_pos",
        "Earth-Fixed (ECEF) Position",
        [3, 4, 5],
        ["gePosition_m_X", "gePosition_m_Y", "gePosition_m_Z"],
        ["ECEF $x$, m", "ECEF $y$, m", "ECEF $z$, m"],
    ),
    (
        "inertial_vel",
        "Inertial (ECI) Velocity",
        [6, 7, 8],
        ["eiVelocity_m_s_X", "eiVelocity_m_s_Y", "eiVelocity_m_s_Z"],
        ["inertial $v_x$, m/s", "inertial $v_y$, m/s", "inertial $v_z$, m/s"],
    ),
    (
        "eulerangle",
        "LVLH Euler Angles (3-2-1)",
        [9, 10, 11],
        ["eulerAngle_deg_Yaw", "eulerAngle_deg_Pitch", "eulerAngle_deg_Roll"],
        ["$\\psi$ (LVLH), deg", "$\\theta$ (LVLH), deg", "$\\phi$ (LVLH), deg"],
    ),
    (
        "body_rates",
        "Body Angular Rates wrt ECI",
        [12, 13, 14],
        [
            "bodyAngularRateWrtEi_deg_s_Roll",
            "bodyAngularRateWrtEi_deg_s_Pitch",
            "bodyAngularRateWrtEi_deg_s_Yaw",
        ],
        ["$p$, deg/s", "$q$, deg/s", "$r$, deg/s"],
    ),
    (
        "environment",
        "Altitude & Thermosphere",
        [15, 16, 17],
        ["altitudeMsl_m", "airDensity_kg_m3", "ambientTemperature_dgK"],
        ["altitude, m", "density, kg/m³", "temperature, K"],
    ),
]


def _rumoca_csv_path(case_id: str) -> Path:
    if case_id == "Atmos_17":
        return RESULTS_DIR / "case17_rumoca.csv"
    return RESULTS_DIR / f"{case_id.lower()}_rumoca.csv"


def _load_atmos_data(
    case_id: str, helper: Any, planet_cls: Any
) -> tuple[types.SimpleNamespace, list[Any], list[str]]:
    ours = load_csv(_rumoca_csv_path(case_id))
    t = ours["time"]
    y = np.zeros((t.size, 34), dtype=np.float64)

    # plot_cols multiplies "ft" columns by helper.ft_per_m and "deg" columns by 180/pi.
    # Pre-divide Rumoca's ft/deg outputs by those exact factors so plot_cols cancels them cleanly.
    ft_inv = 1.0 / helper.ft_per_m
    deg_inv = np.pi / 180.0

    mapping = [
        ("lamda_D_idx", "longitude_deg", deg_inv),
        ("phi_D_idx", "latitude_deg", deg_inv),
        ("h_D_idx", "altitudeMsl_ft", ft_inv),
        ("psi_idx", "eulerAngle_deg_Yaw", deg_inv),
        ("theta_idx", "eulerAngle_deg_Pitch", deg_inv),
        ("phi_idx", "eulerAngle_deg_Roll", deg_inv),
        ("omega_X_idx", "bodyAngularRateWrtEi_deg_s_Roll", deg_inv),
        ("omega_Y_idx", "bodyAngularRateWrtEi_deg_s_Pitch", deg_inv),
        ("omega_Z_idx", "bodyAngularRateWrtEi_deg_s_Yaw", deg_inv),
        ("p_x_idx", "eiPosition_ft_X", ft_inv),
        ("p_y_idx", "eiPosition_ft_Y", ft_inv),
        ("p_z_idx", "eiPosition_ft_Z", ft_inv),
        ("V_N_idx", "feVelocity_ft_s_X", ft_inv),
        ("V_E_idx", "feVelocity_ft_s_Y", ft_inv),
        ("V_D_idx", "feVelocity_ft_s_Z", ft_inv),
    ]
    for idx_name, col, scale in mapping:
        y[:, getattr(planet_cls, idx_name)] = ours[col] * scale

    baseline_pds: list[Any] = []
    baseline_labels: list[str] = []
    case_dir = REF_DATA / case_id
    for p in sorted(case_dir.rglob("*.csv")):
        lbl = p.stem.rsplit("_", maxsplit=1)[-1]
        baseline_pds.append(_make_frame(load_csv(p)))
        baseline_labels.append(lbl)

    return types.SimpleNamespace(t=t, y=y), baseline_pds, baseline_labels


def _add_orbital_deg_columns(data: dict[str, np.ndarray]) -> None:
    pairs = [
        ("eulerAngle_rad_Yaw", "eulerAngle_deg_Yaw"),
        ("eulerAngle_rad_Pitch", "eulerAngle_deg_Pitch"),
        ("eulerAngle_rad_Roll", "eulerAngle_deg_Roll"),
        ("bodyAngularRateWrtEi_rad_s_Roll", "bodyAngularRateWrtEi_deg_s_Roll"),
        ("bodyAngularRateWrtEi_rad_s_Pitch", "bodyAngularRateWrtEi_deg_s_Pitch"),
        ("bodyAngularRateWrtEi_rad_s_Yaw", "bodyAngularRateWrtEi_deg_s_Yaw"),
    ]
    for src, dst in pairs:
        if src in data:
            data[dst] = np.degrees(data[src])


def _load_orbital_data(case_id: str) -> tuple[types.SimpleNamespace, list[Any], list[str], list[str]]:
    ours = load_csv(_rumoca_csv_path(case_id))
    t = ours["time"]
    y = np.zeros((t.size, 18), dtype=np.float64)

    # Kept in SI (m, m/s, rad, rad/s, kg/m^3, K); plot_cols converts rad -> deg for *_deg_* columns.
    cols = [
        "eiPosition_m_X",
        "eiPosition_m_Y",
        "eiPosition_m_Z",
        "gePosition_m_X",
        "gePosition_m_Y",
        "gePosition_m_Z",
        "eiVelocity_m_s_X",
        "eiVelocity_m_s_Y",
        "eiVelocity_m_s_Z",
        "eulerAngle_rad_Yaw",
        "eulerAngle_rad_Pitch",
        "eulerAngle_rad_Roll",
        "bodyAngularRateWrtEi_rad_s_Roll",
        "bodyAngularRateWrtEi_rad_s_Pitch",
        "bodyAngularRateWrtEi_rad_s_Yaw",
        "altitudeMsl_m",
        "airDensity_kg_m3",
        "ambientTemperature_dgK",
    ]
    for i, col in enumerate(cols):
        y[:, i] = ours[col]

    baseline_pds: list[Any] = []
    baseline_labels: list[str] = []
    skipped: list[str] = []
    case_dir = REF_DATA / case_id
    for p in sorted(case_dir.rglob("*.csv")):
        raw = load_csv(p)
        if _is_corrupted_orbital_ref(raw):
            skipped.append(p.stem)
            continue
        _add_orbital_deg_columns(raw)
        lbl = p.stem.rsplit("_", maxsplit=1)[-1]
        baseline_pds.append(_make_frame(raw))
        baseline_labels.append(lbl)

    return types.SimpleNamespace(t=t, y=y), baseline_pds, baseline_labels, skipped


def _relabel_and_save(
    abs_fig: plt.Figure,
    delta_fig: plt.Figure | None,
    case_id: str,
    group_slug: str,
    group_title: str,
    out_dir: Path,
    fmt: str,
    dpi: int,
    figsize: tuple[float, float],
) -> tuple[Path, Path | None]:
    case_out = out_dir / case_id
    case_out.mkdir(parents=True, exist_ok=True)

    # Relabel "SimuPy" -> "Rumoca" and capture exact baseline labels per subplot
    per_axis_baseline_labels: list[list[str]] = []
    for ax in abs_fig.axes:
        b_labels: list[str] = []
        for line in ax.get_lines():
            lbl = str(line.get_label())
            if lbl == "SimuPy":
                line.set_label("Rumoca")
            elif not lbl.startswith("_"):
                b_labels.append(lbl)
        per_axis_baseline_labels.append(b_labels)

    abs_fig.axes[0].legend(ncol=2, fontsize=8)
    abs_fig.suptitle(f"{case_id} — {group_title}", fontsize=10)
    abs_fig.set_size_inches(*figsize)
    abs_path = case_out / f"{case_id}_{group_slug}.{fmt}"
    abs_fig.savefig(abs_path, dpi=dpi)
    plt.close(abs_fig)

    delta_path: Path | None = None
    if delta_fig is not None:
        # Replace upstream's sequential "NESC 1", "NESC 2", ... with the actual baseline labels.
        for ax, b_labels in zip(delta_fig.axes, per_axis_baseline_labels):
            b_idx = 0
            for line in ax.get_lines():
                lbl = str(line.get_label())
                if lbl == "SimuPy":
                    line.set_label("Rumoca")
                elif not lbl.startswith("_") and b_idx < len(b_labels):
                    line.set_label(b_labels[b_idx])
                    b_idx += 1

        delta_fig.axes[0].legend(ncol=2, fontsize=8)
        delta_fig.suptitle(f"{case_id} — {group_title} (Δ vs NESC Avg)", fontsize=10)
        delta_fig.set_size_inches(*figsize)
        delta_path = case_out / f"{case_id}_{group_slug}_delta.{fmt}"
        delta_fig.savefig(delta_path, dpi=dpi)
        plt.close(delta_fig)

    return abs_path, delta_path


def _write_gallery_index(
    out_dir: Path,
    entries: list[dict[str, Any]],
    fmt: str,
) -> Path:
    lines = [
        "# SimuPy-Flight-Style NESC Comparison Plots",
        "",
        (
            "Generated directly with NASA's unmodified [`nesc_testcase_helper.py`](../../../third_party/simupy_flight/nesc_testcase_helper.py) "
            "(from [nasa/simupy-flight](https://github.com/nasa/simupy-flight), NOSA-1.3; see [`NOTICE.md`](../../../third_party/simupy_flight/NOTICE.md))."
        ),
        "",
        (
            "Each panel matches the [SimuPy-Flight NESC gallery](https://nasa.github.io/simupy-flight/nesc_test_cases/index.html) format, "
            "plotting **Rumoca** (dashed black) against the NASA NESC reference ensemble and the corresponding **Δ vs NESC ensemble average**."
        ),
        "",
        "## Cases",
        "",
    ]
    for e in entries:
        cid = e["case_id"]
        lines.append(f"- [{cid}](#{cid.lower()})")
    lines.append("")

    for e in entries:
        cid = e["case_id"]
        sims = ", ".join(e["labels"])
        note = f" *(skipped corrupted archive: {', '.join(e['skipped'])})*" if e["skipped"] else ""
        lines.extend([
            f"## {cid}",
            "",
            f"Baselines plotted: `{sims}`{note}",
            "",
            "| Quantity | Value vs NESC | Δ vs NESC Ensemble Avg |",
            "|---|---|---|",
        ])
        for slug, title in e["groups"]:
            abs_rel = f"{cid}/{cid}_{slug}.{fmt}"
            delta_rel = f"{cid}/{cid}_{slug}_delta.{fmt}"
            lines.append(f"| {title} | ![{cid} {title}]({abs_rel}) | ![{cid} {title} delta]({delta_rel}) |")
        lines.append("")

    index_path = out_dir / "README.md"
    index_path.write_text("\n".join(lines), encoding="utf-8")

    import json

    manifest = [
        {
            "case_id": e["case_id"],
            "labels": e["labels"],
            "skipped": e["skipped"],
            "groups": [
                {
                    "slug": slug,
                    "title": title,
                    "abs_file": f"{e['case_id']}/{e['case_id']}_{slug}.{fmt}",
                    "delta_file": f"{e['case_id']}/{e['case_id']}_{slug}_delta.{fmt}",
                }
                for slug, title in e["groups"]
            ],
        }
        for e in entries
    ]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return index_path


def generate_plots(
    cases: list[str] | None = None,
    group: str = "all",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    fmt: str = "png",
    dpi: int = 120,
    autoscale: bool = True,
    only_baseline05: bool = False,
) -> tuple[list[Path], Path]:
    """Generate SimuPy-Flight-style plots for the requested NESC check-cases."""
    helper = load_simupy_helper()
    planet_cls = sys.modules["simupy_flight"].Planet

    helper.nesc_options["include_simupy_in_autoscale"] = autoscale
    helper.nesc_options["only_baseline05"] = only_baseline05

    atmos_specs = _atmos_plot_specs(planet_cls)
    figsize = (4.0, 6.0) if fmt == "pdf" else (5.0, 6.2)

    if cases is not None:
        selected = cases
    else:
        selected = []
        if group in ("all", "atmos"):
            selected.extend(c for c in ATMOS_CASE_IDS if _rumoca_csv_path(c).exists())
        if group in ("all", "orbital"):
            selected.extend(c for c in ORBITAL_CASE_IDS if _rumoca_csv_path(c).exists())

    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    entries: list[dict[str, Any]] = []

    for cid in selected:
        if cid.startswith("Atmos_"):
            helper.frame_rate_for_differencing = 10
            res_ns, baselines, labels = _load_atmos_data(cid, helper, planet_cls)
            skipped: list[str] = []
            specs = atmos_specs
        elif cid.startswith("Orbit_"):
            helper.frame_rate_for_differencing = 1.0 / 60.0
            res_ns, baselines, labels, skipped = _load_orbital_data(cid)
            specs = ORBITAL_PLOT_SPECS
        else:
            raise ValueError(f"Unsupported case id: {cid}")

        group_meta: list[tuple[str, str]] = []
        for slug, title, idxs, cols, ylabels in specs:
            abs_fig, delta_fig = helper.plot_cols(
                res_ns,
                baselines,
                labels,
                idxs,
                cols,
                ylabels,
            )
            abs_path, delta_path = _relabel_and_save(
                abs_fig,
                delta_fig,
                cid,
                slug,
                title,
                output_dir,
                fmt,
                dpi,
                figsize,
            )
            generated.append(abs_path)
            if delta_path is not None:
                generated.append(delta_path)
            group_meta.append((slug, title))

        entries.append({"case_id": cid, "labels": labels, "skipped": skipped, "groups": group_meta})

    index_path = _write_gallery_index(output_dir, entries, fmt)
    return generated, index_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SimuPy-Flight-style comparison plots reusing nesc_testcase_helper.py."
    )
    parser.add_argument("--cases", nargs="+", default=None, help="Specific case IDs to plot (e.g. Atmos_01 Orbit_02).")
    parser.add_argument("--group", choices=("all", "atmos", "orbital"), default="all", help="Case group to plot.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for plots.")
    parser.add_argument("--format", dest="fmt", choices=("png", "pdf"), default="png", help="Output image format.")
    parser.add_argument("--dpi", type=int, default=120, help="DPI for raster formats.")
    parser.add_argument("--no-autoscale", action="store_true", help="Exclude Rumoca from subplot y-axis autoscale.")
    parser.add_argument(
        "--only-baseline05",
        action="store_true",
        help="Forward --baseline05 to nesc_testcase_helper (average only SIM 05).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    files, index_path = generate_plots(
        cases=args.cases,
        group=args.group,
        output_dir=args.output_dir,
        fmt=args.fmt,
        dpi=args.dpi,
        autoscale=not args.no_autoscale,
        only_baseline05=args.only_baseline05,
    )
    dt = time.perf_counter() - t0
    print(f"Generated {len(files)} plot files and index {index_path} in {dt:.2f} s.")


if __name__ == "__main__":
    main()
