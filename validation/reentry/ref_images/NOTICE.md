# Third-Party Reference Assets Notice

## NASA TM-107580 Appendix F Reference PDF & Overlays

- `Real-time_simulation_model_of_the_HL-20_lifting_bo.pdf` — Full 476-page NASA TM-107580 PDF (public-domain U.S. Government work).
- `overlays/t{0,2,4}_{pitch,roll,yaw,sb}_*.png` + `overlays/meta.json` — 48 deskewed, tick-calibrated subplot crops (12 maneuvers &times; 4 panels) extracted from the PDF via `tools/extract_hl20_appf.py`:
  - Trim Case 0 (`300 KEAS, 10,000 ft`): Pitch (`F-3..22`), Roll (`F-23..42`), Yaw (`F-43..62`), Speedbrake (`F-63..82`)
  - Trim Case 2 (`Mach 2.0, 58,700 ft`): Pitch (`F-83..102`), Roll (`F-103..122`), Yaw (`F-123..142`), Speedbrake (`F-143..162`)
  - Trim Case 4 (`Mach 4.0, 104,000 ft`): Pitch (`F-163..182`), Roll (`F-183..202`), Yaw (`F-203..222`), Speedbrake (`F-223..242`)

These images are extracted from *Real-Time Simulation Model of the HL-20 Lifting Body* (NASA TM-107580, Dec 1991 / July 1992). As U.S. Government works prepared by NASA employees, they are in the public domain in the United States. All 48 calibrated overlay crops are generated directly from the local PDF via `python3 tools/extract_hl20_appf.py`.

## DyadLang/HL20Demo Numerical Snapshot (`params/cases/reentry/dyad_trim0_pitchpulse.json`)

The numerical reference trajectory in `params/cases/reentry/dyad_trim0_pitchpulse.json` is extracted from `test/snapshots/TestHL20FullSystem_pitchpulse_sig0..4.ref` in [`DyadLang/HL20Demo`](https://github.com/DyadLang/HL20Demo) (part of [`DyadLang/DyadDemos`](https://github.com/DyadLang/DyadDemos)).

- **License status:** Neither `DyadLang/HL20Demo` nor `DyadLang/DyadDemos` includes a `LICENSE` file (GitHub license API returns HTTP 404, and no license notice appears in `README.md` or `Project.toml`). Under default copyright law, all rights remain reserved by the respective copyright holders (JuliaHub, Inc. / contributors). The Dyad compiler CLI (`JuliaComputing/dyad-lang`) is private/proprietary.
- **Scope:** Excluded from this repository's MIT License and kept strictly as read-only numerical reference output for cross-simulator regression checking.
