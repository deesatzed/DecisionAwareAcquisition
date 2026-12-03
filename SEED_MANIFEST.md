# Deterministic Random-Seed & Constants Provenance Manifest (`DecisionAwareAcquisition` `v2.3.2`)

All stochastic evaluations, two-phase stratified pilot draws, disjoint `50/50` split-pilot confirmations, patient-grouped repeated development splits, synthetic operating-envelope sweeps, standalone `Boundary Uncertainty` calibration-slice query-rate sweeps, indicator-free complete-availability refits, and `10,000`-replicate patient-cluster bootstraps in `DecisionAwareAcquisition` (`v2.3.2`, manuscript-only polish on immutable computational commit `ba32132`) use explicit `numpy.random.default_rng(seed)` streams with zero unseeded global randomness.

## 1. Provenance Separation: Upstream Commit `8c8c4c8` vs. Post-Hoc Methodological Evaluations

Only the shared architectural and routing constants imported from the companion paper (`collision-zone-ed`, public GitHub commit `8c8c4c8` dated `2026-11-22T18:16:58-05:00` at `https://github.com/deesatzed/collision-zone-ed`, developed exclusively on PhysioNet-2019 ICU Sepsis and Yale ED Admission with **`0` shared encounters** across Stanford `MC-MED`, BWH `ED-ECG`, or NTUH `Arrest-ECG`) were frozen prior to cohort construction (`2026-11-24/25`). Stage-B parameters were fixed during synthetic `E5` design, whereas all `v2.0`–`v2.3.0` additions (`ChannelCostSchedule`, post-hoc `Common-Panel Bagged VOI`, post-hoc `2026-11-25` reference `MCID = 1.0/1,000`, `6`-task Holm multiplicity families, standalone `BU-Own` reruns, `0.00x–3.00x` break-even fee sweeps, per-channel availability and zero-indicator complete-case refits, directional VOI ledgers, and 4-way prior-shift taxonomy) are transparently documented as post-hoc evaluations:

| Parameter | Symbol | Fixed Value | Provenance / Source |
| :--- | :---: | :---: | :--- |
| Pilot sampling fraction | $\rho_{\text{pilot}}$ | `0.20` | `collision-zone-ed` `8c8c4c8` (`Sensitivity: {0.15, 0.20, 0.30}`) |
| Two-phase Neyman logit-risk strata | $B_{\text{score}}$ | `8` (`16` cells $\times Y$) | `collision-zone-ed` `8c8c4c8` (`Sensitivity: {6, 8, 12}`) |
| Schervish / Buja Beta-KL concentration | $\kappa$ | `24.0` | `collision-zone-ed` `8c8c4c8` |
| Weighted-Pilot baseline stratum floor | $\text{floor}$ | `0.05` | `collision-zone-ed` `8c8c4c8` |
| Stage-2 KL-gate maximum concentration | $\kappa_{\max}$ | `20.0` | `collision-zone-ed` `8c8c4c8` |
| Stage-2 minimum collision-zone ESS | $M_{\min}$ | `240.0` | `collision-zone-ed` `8c8c4c8` |
| Pre-purchase VOI base-risk bins & quantiles | $(B_{\text{voi}}, K_q)$ | `(12, 33)` | `collision-zone-ed` `8c8c4c8` |
| Pre-purchase 2D dispersion quantile | $q_{\text{disp}}$ | `0.75` | `DecisionAwareAcquisition` `v2` (`Sensitivity: {0.65, 0.75, 0.85}`) |
| Stage-B OOF policy-screening FWER | $\alpha_{\text{pol}}$ | `0.10` | `DecisionAwareAcquisition` `v2` (`Sensitivity: {0.05, 0.10, 0.20}`) |
| Encounter overhead share (`ChannelCostSchedule`) | $\omega_0$ | `0.25` | Post-hoc cost-accounting audit (`Sweep: 0.00x..3.00x`) |
| Reference bundle weight (Stanford / BWH & NTUH) | $w_{\text{ref}}$ | `2.00 / 1.20` | Post-hoc cost-accounting audit (`Sweep: 0.00x..3.00x`) |
| Reference clinical utility threshold | $\texttt{MCID}$ | `1.0 / 1,000` | Post-hoc reference (`2026-11-25`, labeled post hoc in Abstract) |

---

## 2. Deterministic Seed Ledger Across Scripts & Tables

| Script / Module | Experiment / Table | Deterministic RNG Seed Formula | Replicates / Splits |
| :--- | :--- | :--- | :--- |
| `scripts/build_audited_cohorts_v2.py` | Patient-grouped `train/cal/test` splits (`89,395` Stanford `>2h` [`51,736` discharged subset], `51,158` BWH, `16,771` NTUH = `157,324` primary + `818` `[1]ROSC`) | `seed = 20261124` | `1` canonical patient-disjoint split per cohort |
| `scripts/run_paper3_v2_remediation.py` | Canonical clinical tasks & `1,000`-rep / `3,600`-run synthetic operating-envelope suite | `canonical_seed = 42..49`; `1000 + rep` (`rep = 0..999`); `50000 + cell_idx * 100 + rep` (`rep = 0..49`) | `1,000` E5 reps + `72 x 50 = 3,600` envelope runs; `B = 10,000` cluster bootstraps |
| `scripts/run_paper3_v2_1_upgrades.py` | **Two-Phase Pilot Full-Data Concordance Benchmark** (`Weighted-CZ`, `IPW-CZ`, `UPCA Offset-CZ`, parametric Tao-Zeng-Lin offset MLE vs. IPW, `500`-seed independence audit) | `seed = 700 + rep` (`rep = 0..499` at $\rho=0.20$; `0..199` at $\rho \in \{0.15, 0.30\}$); perm `9000 + s` | `500` pilots ($\rho=0.20$) + `400` sensitivity pilots + `500` parametric + `500` perm |
| `scripts/run_paper3_v2_2_remediation.py` (`Blocks 1–4`) | Beta-KL / SRS HT identities, `XOR` counterexample, `400`-rep `E5` & `200`-pilot Stanford `50/50` split vs. `4`-fold CF, `R = 10` `Common-Panel Bagged VOI`, `Covert-CMI`/`Direct-VOI`, ICU exchange ledger, 4-way prior shift, & `36` Cochran's $Q$ tests | `seed_r = 2100 + 100 * (canonical_seed % 10) + r_i` (`r_i = 0..9`); `B = 10,000` patient-cluster bootstraps `seed = 101..112, 600..900` | `R = 10` splits $\times 6$ tasks; `4 x 8 = 32` exchange rows; `36` Cochran's $Q$ tests |
| `scripts/run_paper3_v2_3_remediation.py` (`Block 5`) | **Editorial Remediation Suite (`v2.3.0`–`v2.3.1`):** Standalone `BU-Own` (`Global-CMI`, `Offset-Stage-A`, `All-M`; $\mathcal{D}_{\text{cal}}$-tuned $q^*_{\text{cal}}$), VOI-proximity Spearman rank audit, noisy-`Z` `XOR` counterexample, `14`-pt `0.00x..3.00x` sweeps & exact $m_{\text{BE}}$, per-channel availability, `R = 10` zero-indicator complete-case refits, & `Bingham & Arussy (2026)` availability-constrained retrieval | `seed_r = 2100 + 100 * (canonical_seed % 10) + r_i` (`+ 400/500/900/950/970` for indicator-free & complete-case refits); `B = 10,000` cluster bootstraps `seed = 510..516, 770..1365`; noisy `XOR` `seed = 13` | `R = 10` splits $\times 6$ tasks; `14` cost multipliers $\times 6$ tasks; `12` `6`-task Holm families |
| `scripts/verify_paper3_v2_3_tables.py` | Deterministic `< 1s` algebraic checkpoint-to-table verifier (tested in `tests/test_upca_v2_3_repairs.py`, `54/54` `pytest` passing) | Deterministic algebraic verification (`0` randomness) | `769` exact invariants across all `5` blocks |
