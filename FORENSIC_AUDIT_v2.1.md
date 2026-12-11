# ParticleBench v2.1 Forensic Audit

**Status:** **PASS (All 7 Audit Passes Verified)**  
**Manuscript:** `particlebench_v2.1.md` (5696 total words, 237-word Abstract)  
**Rendered PDF:** `Pang_particlebench_preprint_v2.1.pdf` (13 A4 pages, SHA-256 `5bb10c7265c130d95f0dd063a28eee7138f99178b9751db7af3ad29ebbacff93`)  
**Frozen Dataset SHA-256:** `be20a4698b70ced43bfb4fa9f249501d4a953c2cb33f3390da309abdb0aebea9`
**Evaluated Complete Models:** 6

## Pass Summary

1. **Pass 1 — Funnel, Sample & Denominator Arithmetic:** Verified `particlebench_v1_800.jsonl` (`800` items, `400` pairs, `100` per language), `0` mixed-politeness Korean pairs, `160`-item blind packet, and exact agreement with `leaderboard_and_sycophancy_v2.1.json`, `benchmark_results.json`, `shortcut_results.json`, and `v2_diagnostic_extras.json`.
2. **Pass 2 — Cross-Section & Table-vs-Prose Reconciliation:** Verified Abstract, prose, Tables 1–7, and Figures 1–5 against live JSON summaries, confirming `[PENDING_MODEL_EVAL_RUNS]` is absent while `[PENDING_HUMAN_ADJUDICATION]` remains disclosed.
3. **Pass 3 — Qualitative Examples & Provenance:** Confirmed verbatim match against `particlebench_v1_800.jsonl` for all `14` interlinear surface utterances (with concise Table 3 circumstance summaries disclosed) and verbatim prompt `PB-YUE-001A`; zero private/raw-text/path leaks detected.
4. **Pass 4 — Figure & Table Pointers + Asset DPI:** Confirmed Figures `1–5` (`figs_house/`) and Tables `1–7` appear in strict ascending order; all `5` source PNGs carry `300`-DPI metadata, match render-check SHA-256 digests, and loaded with `0` broken images.
5. **Pass 5 — 1-to-1 Citation & Link Hygiene:** Verified `23` References strictly in alphabetical order, `100%` 1-to-1 citation parity, Crossref-verified authors/page ranges, and untruncated clickable PDF URI targets (including `Lee 1999` `00066-6`).
6. **Pass 6 — Prose Lint:** Confirmed `0` banned phrases and `0` forbidden colons, semicolons, or em-dashes in body prose.
7. **Pass 7 — PDF Extract-Text & Visual QC:** Verified `13` A4 pages via both `pymupdf` and `pypdf`, `5` embedded figures, LMRoman font embed, `0` blank pages, `0` replacement characters, `0` raw markdown leaks, and full extraction of multilingual UTF-8 examples and leaderboard metrics.

## Page-by-Page PDF Verification

| Page | Extracted Characters | Embedded Figures |
|---:|---:|---:|
| 1 | 3731 | 0 |
| 2 | 3714 | 0 |
| 3 | 3617 | 0 |
| 4 | 1977 | 0 |
| 5 | 1530 | 0 |
| 6 | 2403 | 0 |
| 7 | 2656 | 1 |
| 8 | 1198 | 1 |
| 9 | 2698 | 1 |
| 10 | 2767 | 1 |
| 11 | 2434 | 1 |
| 12 | 3363 | 0 |
| 13 | 4019 | 0 |
