# `DecisionAwareAcquisition` (`v2.3.2` — Threshold-Aware Selective Feature Acquisition & Two-Phase Pilot Suite)

[![Tests](https://img.shields.io/badge/pytest-54%2F54%20passing-brightgreen)](tests/)
[![Verifier](https://img.shields.io/badge/verifier-769%2F769%20checks%20(%3C1s)-brightgreen)](scripts/verify_paper3_v2_3_tables.py)
[![Release](https://img.shields.io/badge/release-v2.3.2-blue)](https://github.com/deesatzed/DecisionAwareAcquisition/releases/tag/v2.3.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Threshold-Aware Selective Feature Acquisition: Offset-Adjusted Two-Phase Pilots and a Retrospective Multi-Site ED Evaluation**

**Author:** Wayne A. Satz, MD (Department of Emergency Medicine, Lewis Katz School of Medicine at Temple University; `satzwa@temple.edu`)

- **Public GitHub Release (`v2.3.2`, Manuscript-Only Polish on Immutable Computational Commit `ba32132`):** [https://github.com/deesatzed/DecisionAwareAcquisition/releases/tag/v2.3.2](https://github.com/deesatzed/DecisionAwareAcquisition/releases/tag/v2.3.2)
- **Manuscript PDF (`<200`-word Abstract):** [`manuscript/main.pdf`](manuscript/main.pdf)
- **Preprint Archival:** Prepared for **Preprints.org** Crossref DOI archival (`CITATION.cff`, `LICENSE`, `SEED_MANIFEST.md`, `requirements-lock.txt`).
- **Companion Research Program (`0` Shared Clinical Encounters Across Studies):**
  - Paper 1 (`imboreceipt` `v2.2.1`, Preprints.org `10.20944/preprints202611.2517.v1`; `UCI Diabetes` + 5 OpenML benchmarks): [https://github.com/deesatzed/imboreceipt/releases/tag/v2.2.1](https://github.com/deesatzed/imboreceipt/releases/tag/v2.2.1)
  - Paper 2 (`collision-zone-ed` `v2.3.1`, upstream constants commit `8c8c4c8`; PhysioNet-2019 ICU Sepsis + Yale ED `600,154` visits): [https://github.com/deesatzed/collision-zone-ed/releases/tag/v2.3.1](https://github.com/deesatzed/collision-zone-ed/releases/tag/v2.3.1)

---

## Overview (`v2.3.2`)

`DecisionAwareAcquisition` (`v2.3.2`, manuscript-only polish on computational commit `ba32132`) evaluates threshold-weighted two-phase channel discovery, out-of-fold pre-purchase policy screening, and selective Stage-2 routing across **`4,600` synthetic runs** and **`157,324` unique emergency encounters** (`89,395` Stanford `MC-MED >2.0h` [`51,736` discharged subset], `51,158` BWH `ED-ECG`, and `16,771` NTUH `Pre-Arrest SCA`, plus `818` supplementary `[1]ROSC` traces):

1. **Breslow–Cain Offset Two-Phase Pilots & Cross-Fitting Conservatism** (`Propositions 1 & 4`, `Assumption 1`): Embeds case–control log-odds offsets (`Breslow & Cain, 1988`) into unweighted boosted-tree pilots under mode-aligned Beta-KL proper scoring (`Schervish, 1989`; `Buja, Stuetzle & Shen, 2005`) and Bessel-corrected two-phase Horvitz–Thompson variance (`s^2/n` SRS exactness `2.7e-20`). Across `500` repeated `20%` Stanford ICU pilots, offsets lift full-training-set top-1 concordance from `73.8%` (`Weighted-CZ`) and `67.6%` (`IPW`) to **`87.4%` (`b = 85, c = 17, p = 4.70e-12`; `-34.5%` parametric slope variance vs. IPW)**, while `4`-fold cross-fitting shows zero empirical FWER inflation (`0.0%–0.5%` vs. `1.0%–1.5%` under `50/50` split-pilot confirmation).
2. **Pre-Purchase Identifiability Separation & Operating Envelope** (`Proposition 5`): Proves that channels active on unidentifiable latent subgroups have positive post-purchase CMI/Beta-KL gain yet zero VOI-routed policy value when $\rho g < C(\{m\}) < g$. Across `1,000` synthetic `E5` replicates and a `72`-cell (`3,600`-run) grid, screening holds null FWER at `0.10%` and lifts tight-budget ($B=1$) Net Benefit by `+0.47/1,000` (`p = 1.4e-11`).
3. **Multiplicity-Adjusted Clinical Contrasts, Screened & Unscreened Proximity Routing, Prospective-Ordering vs. Zero-Cost Fee Sweeps, & Availability Deconfounding**:
   - **Vs. Zero Stage-2 Acquisition (`Stage-1`, `6`-Task Holm Adjusted):** Under the post-hoc `R = 10` `Common-Panel Bagged VOI` estimand and post-hoc `1.0/1,000` `MCID`, selective retrieval survives `6`-task Holm adjustment on **Stanford Inpatient Admission** (`+5.35/1,000, p_Holm = 0.0048`, holding up to `4.60x` fees, with post-hoc Medicare heterogeneity `-5.17, p_het = 0.00036`) and is inconclusive on the remaining five tasks (`+0.12, p_Holm = 1.00` on ICU; `+1.71, p_Holm = 0.091` on BWH Revascularization).
   - **Screened (`BU-Own`) & Unscreened (`BU-All-M`) Threshold-Proximity Routing:** Across all `6` tasks, VOI routing is statistically indistinguishable from querying encounters closest to $|\hat{p}_1 - \tau^*|$ both on independently screened `Global-CMI` panels (`p_Holm >= 0.720`) and with no channel screening at all (`BU-All-M`: `p_Holm = 1.00` across all `6` tasks; Spearman $\rho_S(d_i, -|\hat{p}_{1,i}-\tau^*|) \in [+0.693, +0.951]$), with both `BU-Own` (`+4.50, p_Holm = 0.0384`) and `BU-All-M` (`+5.63, p_Holm = 0.0036`) also beating `Stage-1` on Admission.
   - **Prospective-Ordering Fee Scope vs. Zero-Cost Retrieval (`0.00x–3.00x`):** CMS CLFS/PFS reference fees model prospective test ordering, where selective acquisition beats universal querying above **`0.15x` (ICU), `0.28x` (Admission), `0.33x` (BWH Revascularization), `0.36x` (NTUH), `0.63x` (BWH Mortality), and `0.83x` (Bounceback)**; at `0x` (near-zero-cost retrieval/computation of existing data), universal use wins on `5/6` tasks.
   - **Channel Availability & Zero-Indicator Complete-Case Refits:** Audits all `17` channels (`99.97%–100%` digital ECG availability on BWH/NTUH vs. `20.7%–92.0%` clinician-ordered availability on Stanford), showing that Inpatient Admission gains hold on full `R = 10` indicator-free complete-availability refits (`+7.30/1,000, p = 0.0026`) and under `Bingham & Arussy (2026)` availability-constrained retrieval (`+6.07, p = 0.0004`).

![Figure 1 — Synthetic Operating Envelope, Conservative FWER & Pilot-to-Full-Data Concordance](results/fig1_operating_envelope_and_regime.png)

![Figure 2 — Decision Curves, Multiplicity-Adjusted R=10 Common-Bagged Contrasts & Routed AUPRC](results/fig2_clinical_net_benefit_and_dca.png)

![Figure 3 — Flexible Spline Calibration Curves, CITL, Slope & ICI Across All 6 Tasks](results/fig3_calibration_curves.png)

![Figure 4 — Directional Skipped-Case Disagreement Bounds & Subgroup Cochran's Q Audits](results/fig4_skipped_disagreement_and_subgroups.png)

![Figure 5 — 0.0x-3.0x Break-Even Fee Sweeps, Pre-Fee/Fee-Saving Exchange Ledger & 4-Way Prior-Shift Taxonomy](results/fig5_fee_sweep_and_missed_case_ledger.png)

---

## Standalone Installation, `< 1s` `769`-Check Verifier & `54/54` Unit Tests

```bash
git clone https://github.com/deesatzed/DecisionAwareAcquisition.git
cd DecisionAwareAcquisition
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e ".[dev]"

# 1. Verify all 769 algebraic table, Holm, break-even, BU-Own/All-M & availability invariants (< 1s)
python scripts/verify_paper3_v2_3_tables.py

# 2. Run full standalone automated test suite (54/54 passing, 0 ruff errors)
pytest -q
```

### Repository Layout

- `src/decision_aware_acq/` & `src/collision_zone/` — Standalone library: `upca_v2_core.py`, `upca_v2_2_repairs.py`, `upca_v2_3_repairs.py` (`tune_boundary_uncertainty_q_on_cal`, `compute_break_even_fee_multipliers`, `audit_cohort_channel_availability`, `compute_escalation_exchange_summary`, `build_holm_family_table`, `compute_voi_proximity_spearman`, `xor_noisy_z_finite_capacity_counterexample`), and bundled `collision_zone` primitives.
- `scripts/build_audited_cohorts_v2.py` — Leak-free cohort builders across Stanford `MC-MED`, BWH `ED-ECG`, and NTUH `Arrest-ECG`.
- `scripts/run_paper3_v2_2_remediation.py` & `scripts/run_paper3_v2_3_remediation.py` — Modular 5-block execution pipeline producing `results/paper3_v2_3_remediation_results.json`.
- `scripts/verify_paper3_v2_3_tables.py` — Deterministic `< 1s` checkpoint-to-table algebraic verifier (`769` verified checks).
- `scripts/plot_paper3_v2_3_figures.py` — Generates all `5` `300-DPI` publication figures (`fig1`–`fig5`).
- `SEED_MANIFEST.md`, `requirements-lock.txt`, `CITATION.cff`, `LICENSE` — Deterministic RNG seed & provenance ledger and pinned Python 3.12 environment (`LightGBM 4.7.0`, `scikit-learn 1.9.1`, `SciPy 1.18.1`).
- `tests/` — Standalone `pytest` suite (`54/54` passing).
- `manuscript/` — Self-contained `main.tex` (`v2.3.2`, `<200`-word plain-language Abstract, Appendices A–E including `v2.3.2` Revision Ledger and `tripod_ai_checklist.tex`), `references.bib`, `main.pdf`, and `300-DPI` figures.

### De-Identified Clinical Data Access (Zero Patient Records in Repo)
No patient-level clinical records are committed to this repository. Underlying de-identified datasets are accessible to credentialed researchers via **Nightingale Open Science** (`https://ngsci.org`; `10.48815/N5CC7R`, `10.48815/N5WC7D`, `mcmed-stanford-multi`) and **PhysioNet** (`https://physionet.org`; `mcmed-stanford-multi`).

---

## Acknowledgments & Clinical Governance

Computational and agentic research platform access was supported in part by the **Google Antigravity for Science** program. Portions of the computational workflow—bibliographic verification, Python evaluation scripts, figure formatting, and manuscript editing—were conducted using *Google Antigravity* powered by *Gemini Pro* models in accordance with COPE guidelines (zero generative fabrication or alteration of primary clinical or empirical data). All study design decisions, mathematical proofs, executed code, bibliographic citations, and conclusions were independently verified by the human author, who takes full responsibility for this work. All results represent retrospective *in-silico* methodological evaluations not cleared for clinical patient care.
