# Third-Party Reference Assets Notice

## NASA TM-107580 Appendix F Scanned Plot Pages (`hl20_appf_*.png`)

- `hl20_appf_f04_velocities.png` — Page F-4 (2 of 20): Velocities (`IAS, QBAR, VTOTALI, MACH`)
- `hl20_appf_f05_flow_angles.png` — Page F-5 (3 of 20): Flow & flight-path angles (`ALPDEG, BETADEG, GAMMAD, TKANG`)
- `hl20_appf_f07_euler_angles.png` — Page F-7 (5 of 20): Euler angles (`ALT, PHID, THETAD, PSID`)
- `hl20_appf_f09_angular_rates.png` — Page F-9 (7 of 20): Body-axis angular rates (`PDEG, QDEG, RDEG`)
- `hl20_appf_f20_fcs_commands.png` — Page F-20 (18 of 20): FCS surface commands (`DECMD, DACMD, DRCMD, DSBCMD`)
- `hl20_appf_f21_surface_pos.png` — Page F-21 (19 of 20): Surface positions (`DLE, DRE, DLRDEG, DLGPCT`)
- `Real-time_simulation_model_of_the_HL-20_lifting_bo.pdf` — Full 476-page NASA TM-107580 PDF (public-domain U.S. Government work).
- `overlays/t{0,2,4}_*.png` + `overlays/meta.json` — 12 deskewed, tick-calibrated subplot crops extracted from the PDF via `tools/extract_hl20_appf.py`:
  - Trim Case 0 (`300 KEAS, 10,000 ft`, AFT pulse): `F-5`, `F-9`, `F-20`, `F-21`
  - Trim Case 2 (`Mach 2.0, 58,700 ft`, FWD pulse): `F-85`, `F-89`, `F-100`, `F-101`
  - Trim Case 4 (`Mach 4.0, 104,000 ft`, AFT pulse): `F-165`, `F-169`, `F-180`, `F-181`

These images are scanned pages from *Real-Time Simulation Model of the HL-20 Lifting Body* (NASA TM-107580, Dec 1991 / July 1992). As U.S. Government works prepared by NASA employees, they are in the public domain in the United States. The 6 raw Trim Case 0 page PNGs were originally mirrored from [`DyadLang/HL20Demo`](https://github.com/DyadLang/HL20Demo/tree/main/assets/shared/scanned_pages); all 12 calibrated overlay crops are generated directly from the local PDF via `python3 tools/extract_hl20_appf.py`.

## DyadLang/HL20Demo Numerical Snapshot (`params/cases/reentry/dyad_trim0_pitchpulse.json`)

The numerical reference trajectory in `params/cases/reentry/dyad_trim0_pitchpulse.json` is extracted from `test/snapshots/TestHL20FullSystem_pitchpulse_sig0..4.ref` in [`DyadLang/HL20Demo`](https://github.com/DyadLang/HL20Demo) (part of [`DyadLang/DyadDemos`](https://github.com/DyadLang/DyadDemos)).

- **License status:** Neither `DyadLang/HL20Demo` nor `DyadLang/DyadDemos` includes a `LICENSE` file (GitHub license API returns HTTP 404, and no license notice appears in `README.md` or `Project.toml`). Under default copyright law, all rights remain reserved by the respective copyright holders (JuliaHub, Inc. / contributors). The Dyad compiler CLI (`JuliaComputing/dyad-lang`) is private/proprietary.
- **Scope:** Excluded from this repository's MIT License and kept strictly as read-only numerical reference output for cross-simulator regression checking.
