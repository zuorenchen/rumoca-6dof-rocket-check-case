# NASA NESC 2023 Lunar Check-Case Errata & Mismatches

This catalog consolidates every report discrepancy, omitted specification, superseded reference artifact, and cross-simulator outlier discovered while validating all 17 NASA NESC 2023 Lunar 6-DoF check-cases (`Lunar_01` through `Lunar_09b`) against `NESC-RP-23-01853` Vol. 1 (09-19-24), `nescacademy.nasa.gov/flightsim/2023`, NASA PDS GRAIL SHADR products, NAIF DE440 SPICE kernels, and the 8 archived NASA simulation CSVs (`sim_01`–`sim_08`).

---

## Master Errata & Mismatches Table (6 Items)

| # | Scope / Case(s) | Source with Mistake / Ambiguity | Printed / Archived Discrepancy | Verified Ground Truth (CSV / Kernel / PDS) | Impact & Repo Handling |
|---:|---|---|---|---|---|
| 1 | **Lunar 02–09b** (GRAIL cases) | `NESC-RP-23-01853` Vol. 1 §7.3.4.2 (p. 28) | Points to the PDS directory `/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/` (containing 16 files, including `gggrx_1200a`, `gggrx_1200l`, `gggrx_0660pm`, `jggrx_0420a`, `jggrx_1500e`, `jggrx_1800f`) **without naming the exact SHADR file**. | **`gggrx_1200a_sha.tab`** (`R_ref = 1738.0 km`, `GM = 4902.8001224453001 km³/s²`, `norm = 1`) matches `sim_07` to **`4.450e-16 m/s²`** (`8×8`) and **`1.456e-14 m/s²`** (`320×320`) at `t = 0`. | Generated deterministically by [`tools/gen_grail_tables.py`](../tools/gen_grail_tables.py) into `LunarGravity8x8.mo` and `params/grail_320.bin`. |
| 2 | **Lunar 02 & 03** (`8×8`, `320×320`) | NASA archive `sim_01`–`sim_08` CSVs | Five simulators (`sim_01, 03, 04, 05, 08`) agree with each other at `t = 0` (`|a| = 1.4195510854 m/s²`) yet differ **purely radially** by **`7.747e-8 m/s²`** (`5.46e-8` relative) from `sim_07` (`1.4195511629 m/s²`). | `sim_07` matches `gggrx_1200a_sha.tab` to IEEE-754 double precision (`4.45e-16 m/s²` on `8×8`, `1.46e-14 m/s²` on `320×320`). The `5.46e-8` radial offset in `sim_01/03/04/05/08` is consistent with slightly different spherical-harmonic/tide/frame product versions across teams. | Repo validates against `sim_07` (`0.33 μm – 16.5 mm` across all 17 scenarios) using `gggrx_1200a_sha.tab`. |
| 3 | **Lunar 01–09b** (SPICE FK) | `NESC-RP-23-01853` Vol. 1 §7.3.5 (p. 28) | Recommends frame kernel **`moon_de440_220930.tf`** at the top-level NAIF generic kernels URL. | That exact file is no longer at NAIF's top-level `/fk/satellites/` directory; it has been superseded by **`moon_de440_250416.tf`**. `MOON_PA` and `MOON_PA_DE440` match identically (`diff = 0.0`) with `moon_pa_de440_200625.bpc`. | Verified in [`params/lunar_ephem_de440.json`](../params/lunar_ephem_de440.json) (`< 1.5 cm` Sun/Earth, `< 5e-13 rad` `MI→PAM`). |
| 4 | **Lunar 01–09b** (Report URL) | `nescacademy.nasa.gov/flightsim/2023` downloads | Vol. 2 Pt. 1 App. A PDF filename contains a **double space** (`NESC-RP-23-01853  Expansion...`). | URL-encoding single space returns 404; double space (`%20%20`) is required. | Documented here for future reference-fetch automation. |
| 5 | **Lunar 04–09b** (Apollo LM inertia) | `NESC-RP-23-01853` Vol. 1 §7.3.1 (p. 19) vs Table D (p. 21) | Cross-check required against the opposite textbook sign convention (`I_xy = -∫xy dm`). | Vol. 1 Eq. 1 explicitly uses the **positive integral definition** (`I_xz = +∫xz dm`), so the inertia matrix carries **negated** off-diagonals (`-Ixy = +27.1`, `-Iyz = -1152.4`, `-Izx = -233.2 kg·m²`). Verified directly on `Lunar_09b_sim_07.csv` torque inversion to **`0.00 N·m`** residual. | Matches `RigidBody6DOF.mo` directly (`I_mat = [Ixx, -Ixy, -Izx; ...]`). |
| 6 | **Lunar 01** (`GM`) | `NESC-RP-23-01853` Vol. 1 Table E (p. 28) vs §7.3.4.2 | Case 1 uses DE440 `GM = 4902.8001184575496 km³/s²`, while GRAIL cases use `gggrx_1200a` `GM = 4902.8001224453001 km³/s²` (`ΔGM = 3.99e-6 km³/s²`, `1.15e-9 m/s²` at LLO). | Mixing the two `GM` values causes `~1.15e-9 m/s²` acceleration error on `Lunar_01` (`sim_01`–`sim_08` all agree with Table E to `±6e-12 km³/s²`). | Each TOML in `params/cases/lunar/lunar_*.toml` pins its exact `mu_central` (`DE440` for `Lunar_01`, `GRAIL` for `Lunar_02–09b`). |

---

## Notable Cross-Simulator Outliers in NASA 2023 Lunar Archives

| Simulator | Case(s) | Observed Discrepancy at `t = 0` / `t = 60 s` | Reference Note |
|---|---|---|---|
| `sim_06` | `Lunar_02`, `Lunar_03` | `~3.10e-4 m/s²` (`8×8`) / `~2.89e-4 m/s²` (`320×320`) acceleration error at `t = 0` vs `sim_07` | ~200× larger than `sim_01/03/04/05/08`; consistent with a lunar fixed-frame (`MEM` vs `PAM`) or epoch mismatch (~0.01°–0.05°). |
| `sim_02` | `Lunar_02`, `Lunar_03` | `2.23e-7 m/s²` (`8×8`) / `2.70e-7 m/s²` (`320×320`) acceleration error at `t = 0` vs `sim_07` | ~3× larger than the `sim_01/03/04/05/08` cluster. |
| `sim_02`, `sim_04`, `sim_05`, `sim_06` | `Lunar_09b` | `ω_x(t = 60 s)` spans `0.235517` (`sim_01/03/07`) to `0.235583 deg/s` (`sim_06`) | Differences in step-boundary alignment across the `t = 30 s` torque onset (step-end vs fixed-step averaging). |
