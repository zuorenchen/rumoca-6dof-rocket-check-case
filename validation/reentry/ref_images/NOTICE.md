# Third-Party Reference Assets Notice

## NASA TM-107580 Appendix F Scanned Plot Pages (`hl20_appf_*.png`)

- `hl20_appf_f05_flow_angles.png` — Page F-5 (3 of 20): Flow & flight-path angles (`ALPDEG, BETADEG, GAMMAD, TKANG`)
- `hl20_appf_f09_angular_rates.png` — Page F-9 (7 of 20): Body-axis angular rates (`PDEG, QDEG, RDEG`)
- `hl20_appf_f20_fcs_commands.png` — Page F-20 (18 of 20): FCS surface commands (`DECMD, DACMD, DRCMD, DSBCMD`)

These images are scanned pages from *Real-Time Simulation Model of the HL-20 Lifting Body* (NASA TM-107580, Dec 1991 / July 1992, Trim Case 0: 300 KEAS, 10,000 ft, aft pitch stick pulse). As U.S. Government works prepared by NASA employees, they are in the public domain in the United States. They were obtained via the mirror in [`DyadLang/HL20Demo`](https://github.com/DyadLang/HL20Demo/tree/main/assets/shared/scanned_pages) (`appf_sub_237-237.png`, `appf_sub_241-241.png`, and `appf_sub_252-252.png`).

## DyadLang/HL20Demo Numerical Snapshot (`params/cases/reentry/dyad_trim0_pitchpulse.json`)

The numerical reference trajectory in `params/cases/reentry/dyad_trim0_pitchpulse.json` is extracted from `test/snapshots/TestHL20FullSystem_pitchpulse_sig0..4.ref` in [`DyadLang/HL20Demo`](https://github.com/DyadLang/HL20Demo) (part of [`DyadLang/DyadDemos`](https://github.com/DyadLang/DyadDemos)).

- **License status:** Neither `DyadLang/HL20Demo` nor `DyadLang/DyadDemos` includes a `LICENSE` file (GitHub license API returns HTTP 404, and no license notice appears in `README.md` or `Project.toml`). Under default copyright law, all rights remain reserved by the respective copyright holders (JuliaHub, Inc. / contributors). The Dyad compiler CLI (`JuliaComputing/dyad-lang`) is private/proprietary.
- **Scope:** Excluded from this repository's MIT License and kept strictly as read-only numerical reference output for cross-simulator regression checking.
