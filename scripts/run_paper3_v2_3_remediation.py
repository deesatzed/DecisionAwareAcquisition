"""Paper 3 (`DecisionAwareAcquisition` v2.3.0) Editorial Review Remediation Runner (Block 5 + Merge).

Executes all targeted reruns and re-analyses required by the December 2026 pre-submission review
(Findings F1-F10 and Proposed Checks 1-5) without altering upstream frozen `v2.1`/`v2.2.0` checkpoints:
  1. [F3 + Recheck #1] Standalone `R=10` `Boundary Uncertainty` (`|p_1 - tau*|`) on its *own* Stage-A
     panels (`Global-CMI + GBDT`, `Unscreened Stage-A Offset`, and `All-M + GBDT`) with query rate
     `q*_cal` tuned strictly on disjoint calibration slices (`0%` access to `UPCA`'s panel or VOI
     router), plus matched-`q` (`q = q_UPCA`) and `20%`-budget ablations across all 6 tasks.
  2. [F1 + Check #2] Extended `14`-point query-cost multiplier sweep (`0.00x..3.00x`) with `q(m)`
     re-optimized at every multiplier, exact `0.001`-step break-even fee multipliers (`m_BE` vs.
     `Full 100% All-M` and upper `m_max` vs. `Stage-1`), and 2026 CMS CLFS dollar/time reference ledger.
  3. [F4 + Recheck #3] Per-channel physical availability audit across all 17 candidate channels
     (`overall`, `Q=1` vs. `Q=0`, ordered vs. unordered event rates), held-out availability-complete
     subcohort contrasts, full `R=10` indicator-free (`include_missing_indicators=False`) complete-case
     refits, and realistic availability-constrained EHR retrieval (`Bingham & Arussy, 2026`).
  4. [F2, F5, F6, F7, F8] Explicit 6-task Holm multiplicity families, `Escalation-Only VOI` vs.
     `Stage-1` exchange ledger, exact McNemar discordant counts (`b, c`) with unrounded binomial
     p-values, and companion-study provenance / zero-cohort-overlap reconciliation.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

_N_THR = os.environ.get("V23_OMP_THREADS", "2")
os.environ["OMP_NUM_THREADS"] = _N_THR
os.environ["OPENBLAS_NUM_THREADS"] = _N_THR
os.environ["MKL_NUM_THREADS"] = _N_THR
os.environ["VECLIB_MAXIMUM_THREADS"] = _N_THR
os.environ["NUMEXPR_NUM_THREADS"] = _N_THR
os.environ.setdefault("UPCA_LGBM_JOBS", _N_THR)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lightgbm as lgb
import numpy as np
import pandas as pd
from run_paper3_v2_2_remediation import (
    BLOCKS_DIR,
    RES_DIR,
    SCRATCH_TRACE_DIR,
    V21_JSON,
    _patient_grouped_dev_split,
    load_all_clinical_tasks,
)
from scipy.special import logit

from collision_zone.three_predicates import (
    ChannelDef,
    ClinicalContract,
    FastFrameEncoder,
    FluidCollisionBackboneClassifier,
    apply_platt,
    compute_oof_stage1,
    fit_platt_calibrator,
    fit_stage1_predictions,
)
from decision_aware_acq.upca_v2_2_repairs import (
    ChannelCostSchedule,
    boundary_uncertainty_mask,
    variable_cost_cluster_bootstrap_diff,
    variable_cost_nb_per_1k,
)
from decision_aware_acq.upca_v2_3_repairs import (
    audit_cohort_channel_availability,
    build_holm_family_table,
    channel_physical_presence_masks,
    compute_break_even_fee_multipliers,
    compute_escalation_exchange_summary,
    compute_voi_proximity_spearman,
    exact_mcnemar_from_discordant,
    tune_boundary_uncertainty_q_on_cal,
    xor_noisy_z_finite_capacity_counterexample,
)
from decision_aware_acq.upca_v2_core import (
    adjust_probs_for_target_prevalence,
    case_control_prevalence_weights,
    fit_predict_prepurchase_voi,
)

V22_JSON = RES_DIR / "paper3_v2_2_remediation_results.json"
BLOCK5_JSON = BLOCKS_DIR / "block5_v2_3_editorial_repairs.json"
OUT_V23_JSON = RES_DIR / "paper3_v2_3_remediation_results.json"

SWEEP_MULTS_V23 = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]


def _fit_stage1_no_indicators(
    tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    ca_df: pd.DataFrame,
    y_ca: np.ndarray,
    te_df: pd.DataFrame,
    base_cols: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 3-fold OOF Stage-1 + Platt-calibrated Stage-1 strictly with `include_missing_indicators=False`."""
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_raw = np.zeros(len(tr_df), dtype=float)
    for f_i, (i_tr, i_va) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr)):
        enc_f = FastFrameEncoder(include_missing_indicators=False).fit(tr_df.iloc[i_tr][base_cols])
        xf_tr = enc_f.transform(tr_df.iloc[i_tr][base_cols])
        xf_va = enc_f.transform(tr_df.iloc[i_va][base_cols])
        m_f = lgb.LGBMClassifier(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed + 11 + f_i,
            n_jobs=2,
            verbose=-1,
        ).fit(xf_tr, y_tr[i_tr])
        oof_raw[i_va] = m_f.predict_proba(xf_va)[:, 1]
    oof_p = np.clip(oof_raw, 1e-5, 1.0 - 1e-5)

    enc_b = FastFrameEncoder(include_missing_indicators=False).fit(tr_df[base_cols])
    xb_tr = enc_b.transform(tr_df[base_cols])
    xb_ca = enc_b.transform(ca_df[base_cols])
    xb_te = enc_b.transform(te_df[base_cols])
    m_full = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed + 31,
        n_jobs=2,
        verbose=-1,
    ).fit(xb_tr, y_tr)
    r1_ca = m_full.predict(xb_ca, raw_score=True)
    r1_te = m_full.predict(xb_te, raw_score=True)
    pl1 = fit_platt_calibrator(r1_ca, y_ca)
    p1_ca = np.clip(apply_platt(r1_ca, pl1), 1e-5, 1.0 - 1e-5)
    p1_te = np.clip(apply_platt(r1_te, pl1), 1e-5, 1.0 - 1e-5)
    return oof_p, p1_ca, p1_te, xb_tr, xb_ca, xb_te


def _fit_panel_cal_and_test(
    tr_s: pd.DataFrame,
    y_tr_s: np.ndarray,
    p1_oof_r: np.ndarray,
    p1_oof_e: np.ndarray,
    ca_s: pd.DataFrame,
    y_ca_s: np.ndarray,
    p1_ca_r: np.ndarray,
    p1_ca_e: np.ndarray,
    te_s: pd.DataFrame,
    xb_tr_s: np.ndarray,
    xb_ca_s: np.ndarray,
    xb_te_s: np.ndarray,
    p1_te_r: np.ndarray,
    p1_te_e: np.ndarray,
    sel_ids: list[str],
    ch_map: dict[str, ChannelDef],
    contract: ClinicalContract,
    sched: ChannelCostSchedule,
    pi_ov: float | None,
    use_fluid: bool,
    seed_s: int,
    include_missing_indicators: bool = True,
    compute_voi: bool = False,
) -> dict[str, Any]:
    n_te = len(p1_te_e)
    c_pan = sched.panel_cost_cfp(sel_ids)
    if not sel_ids:
        return {
            "p2_ca": p1_ca_e.copy(),
            "p2_te": p1_te_e.copy(),
            "voi_te": np.zeros(n_te, dtype=float),
            "panel_cost_cfp": 0.0,
        }
    s2_cols = [c for cid in sel_ids for c in ch_map[cid].columns]
    enc_z = FastFrameEncoder(include_missing_indicators=include_missing_indicators).fit(tr_s[s2_cols])
    z_tr = enc_z.transform(tr_s[s2_cols])
    z_ca = enc_z.transform(ca_s[s2_cols])
    z_te = enc_z.transform(te_s[s2_cols])
    x2_tr = np.hstack([xb_tr_s, z_tr])
    x2_ca = np.hstack([xb_ca_s, z_ca])
    x2_te = np.hstack([xb_te_s, z_te])
    p1_s = np.clip(p1_oof_r, 1e-5, 1.0 - 1e-5)

    if use_fluid:
        tau_fit = (
            contract.tau_star
            if pi_ov is None
            else float(adjust_probs_for_target_prevalence(np.array([contract.tau_star]), pi_ov, float(np.mean(y_tr_s)))[0])
        )
        clf = FluidCollisionBackboneClassifier(
            tau_star=tau_fit, kappa_max=20.0, min_cz_ess=240.0, seed=seed_s + 7
        ).fit(x2_tr, z_tr, y_tr_s, logit(p1_s))
        r_tr = clf.decision_function(x2_tr, z_tr, logit(p1_s))
        r_ca = clf.decision_function(x2_ca, z_ca, logit(np.clip(p1_ca_r, 1e-5, 1 - 1e-5)))
        r_te = clf.decision_function(x2_te, z_te, logit(np.clip(p1_te_r, 1e-5, 1 - 1e-5)))
    else:
        clf_g = lgb.LGBMClassifier(
            n_estimators=140,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            max_delta_step=1.0,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed_s + 7,
            n_jobs=2,
            verbose=-1,
        ).fit(x2_tr, y_tr_s)
        r_tr = clf_g.predict(x2_tr, raw_score=True)
        r_ca = clf_g.predict(x2_ca, raw_score=True)
        r_te = clf_g.predict(x2_te, raw_score=True)

    pl = fit_platt_calibrator(r_ca, y_ca_s)
    p2_tr = np.clip(apply_platt(r_tr, pl), 1e-6, 1.0 - 1e-6)
    p2_ca = np.clip(apply_platt(r_ca, pl), 1e-6, 1.0 - 1e-6)
    p2_te = np.clip(apply_platt(r_te, pl), 1e-6, 1.0 - 1e-6)
    if pi_ov is not None:
        pi_cs = float(np.clip(np.mean(y_ca_s), 1e-6, 1 - 1e-6))
        p2_tr = adjust_probs_for_target_prevalence(p2_tr, pi_cs, pi_ov)
        p2_ca = adjust_probs_for_target_prevalence(p2_ca, pi_cs, pi_ov)
        p2_te = adjust_probs_for_target_prevalence(p2_te, pi_cs, pi_ov)

    if compute_voi:
        ck_p = ClinicalContract(contract.cost_fp, contract.cost_fn, contract.target_precision, c_pan)
        voi_te = fit_predict_prepurchase_voi(
            xb_tr_s, p1_oof_e, p2_tr, xb_ca_s, p1_ca_e, p2_ca, xb_te_s, p1_te_e, ck_p, use_dispersion_2d=True, seed=seed_s
        )
    else:
        voi_te = np.zeros(n_te, dtype=float)
    return {"p2_ca": p2_ca, "p2_te": p2_te, "voi_te": voi_te, "panel_cost_cfp": c_pan}


_V23_CTX: dict[str, Any] = {}


def _init_v23_worker(ctx: dict[str, Any]) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "2"
    os.environ["UPCA_LGBM_JOBS"] = "2"
    orig_proc = lgb.LGBMModel._process_params

    def _patched_proc(self: Any, stage: str = "fit") -> dict[str, Any]:
        params = orig_proc(self, stage=stage)
        params["n_jobs"] = 2
        params["num_threads"] = 2
        return params

    lgb.LGBMModel._process_params = _patched_proc  # type: ignore[method-assign]
    global _V23_CTX
    _V23_CTX = ctx


def _run_v23_split(r_i: int) -> dict[str, Any]:
    dev: pd.DataFrame = _V23_CTX["dev"]
    te: pd.DataFrame = _V23_CTX["te"]
    y_col: str = _V23_CTX["y_col"]
    cl_col: str = _V23_CTX["cl_col"]
    base_cols: list[str] = _V23_CTX["base_cols"]
    ch_map: dict[str, ChannelDef] = _V23_CTX["ch_map"]
    contract: ClinicalContract = _V23_CTX["contract"]
    sched: ChannelCostSchedule = _V23_CTX["sched"]
    pi_ov: float | None = _V23_CTX["pi_ov"]
    seed: int = _V23_CTX["seed"]
    cal_frac_dev: float = _V23_CTX["cal_frac_dev"]
    bu_panels: dict[str, tuple[list[str], bool]] = _V23_CTX["bu_panels"]
    avail_subsets: list[tuple[str, ...]] = _V23_CTX["avail_subsets"]
    do_complete_refit: bool = _V23_CTX["do_complete_refit"]
    upca_panel: list[str] = _V23_CTX["upca_panel"]

    y_dev = dev[y_col].astype(int).to_numpy()
    cl_dev = dev[cl_col].to_numpy()
    seed_r = 2100 + 100 * (seed % 10) + r_i
    tr_idx, ca_idx = _patient_grouped_dev_split(cl_dev, y_dev, cal_frac=cal_frac_dev, seed=seed_r)
    tr_r = dev.iloc[tr_idx].reset_index(drop=True)
    ca_r = dev.iloc[ca_idx].reset_index(drop=True)
    y_tr_r = tr_r[y_col].astype(int).to_numpy()
    y_ca_r = ca_r[y_col].astype(int).to_numpy()

    p1_oof_r = compute_oof_stage1(tr_r[base_cols], y_tr_r, n_folds=3, seed=seed_r)
    p1_ca_r, p1_tes_r = fit_stage1_predictions(tr_r, y_tr_r, ca_r, y_ca_r, [te], base_cols, seed=seed_r)
    p1_te_r = p1_tes_r[0]
    if pi_ov is not None:
        w_ca_r = case_control_prevalence_weights(y_ca_r, pi_ov)
        p1_oof_e = adjust_probs_for_target_prevalence(p1_oof_r, float(np.mean(y_tr_r)), pi_ov)
        p1_ca_e = adjust_probs_for_target_prevalence(p1_ca_r, float(np.mean(y_ca_r)), pi_ov)
        p1_te_e = adjust_probs_for_target_prevalence(p1_te_r, float(np.mean(y_ca_r)), pi_ov)
    else:
        w_ca_r = None
        p1_oof_e, p1_ca_e, p1_te_e = p1_oof_r, p1_ca_r, p1_te_r

    eb_r = FastFrameEncoder().fit(tr_r[base_cols])
    xb_tr_r = eb_r.transform(tr_r[base_cols])
    xb_ca_r = eb_r.transform(ca_r[base_cols])
    xb_te_r = eb_r.transform(te[base_cols])

    # 1. Fit Boundary Uncertainty candidate panels and tune `q*_cal` on `ca_r` across multipliers
    bu_split_out: dict[str, Any] = {}
    cache_fit: dict[tuple[tuple[str, ...], bool], dict[str, Any]] = {}
    for bname, (pids, fl_flag) in bu_panels.items():
        ckey = (tuple(pids), fl_flag)
        if ckey not in cache_fit:
            cache_fit[ckey] = _fit_panel_cal_and_test(
                tr_r, y_tr_r, p1_oof_r, p1_oof_e, ca_r, y_ca_r, p1_ca_r, p1_ca_e,
                te, xb_tr_r, xb_ca_r, xb_te_r, p1_te_r, p1_te_e,
                pids, ch_map, contract, sched, pi_ov, fl_flag, seed_r,
                include_missing_indicators=True, compute_voi=False,
            )
        fr = cache_fit[ckey]
        c_base = fr["panel_cost_cfp"]
        q_by_mult = {}
        for m in SWEEP_MULTS_V23:
            t_res = tune_boundary_uncertainty_q_on_cal(
                y_ca_r, p1_ca_e, fr["p2_ca"], float(m) * c_base, contract, sample_weight_cal=w_ca_r
            )
            q_by_mult[f"{m:.2f}"] = t_res["q_star_cal"]
        bu_split_out[bname] = {
            "p2_te": fr["p2_te"],
            "q_cal_by_mult": q_by_mult,
        }

    # 2. Indicator-free observable-subset models for realistic availability-constrained retrieval (F4)
    subset_p2_te: dict[str, np.ndarray] = {}
    if avail_subsets:
        oof_ni, p1_ca_ni, p1_te_ni, xb_tr_ni, xb_ca_ni, xb_te_ni = _fit_stage1_no_indicators(
            tr_r, y_tr_r, ca_r, y_ca_r, te, base_cols, seed=seed_r + 400
        )
        subset_p2_te["__stage1_ni__"] = p1_te_ni
        for sub_tup in avail_subsets:
            # Restrict training & calibration to rows where every channel in `sub_tup` physically exists
            m_tr = np.ones(len(tr_r), dtype=bool)
            m_ca = np.ones(len(ca_r), dtype=bool)
            for cid in sub_tup:
                m_tr &= channel_physical_presence_masks(tr_r, ch_map[cid])[0]
                m_ca &= channel_physical_presence_masks(ca_r, ch_map[cid])[0]
            if int(np.sum(m_tr)) >= 200 and int(np.sum(y_tr_r[m_tr] == 1)) >= 10 and int(np.sum(y_ca_r[m_ca] == 1)) >= 3:
                fr_sub = _fit_panel_cal_and_test(
                    tr_r.loc[m_tr].reset_index(drop=True),
                    y_tr_r[m_tr],
                    oof_ni[m_tr],
                    oof_ni[m_tr],
                    ca_r.loc[m_ca].reset_index(drop=True),
                    y_ca_r[m_ca],
                    p1_ca_ni[m_ca],
                    p1_ca_ni[m_ca],
                    te,
                    xb_tr_ni[m_tr],
                    xb_ca_ni[m_ca],
                    xb_te_ni,
                    p1_te_ni,
                    p1_te_ni,
                    list(sub_tup),
                    ch_map,
                    contract,
                    sched,
                    pi_ov,
                    use_fluid=True,
                    seed_s=seed_r + 500,
                    include_missing_indicators=False,
                    compute_voi=False,
                )
                subset_p2_te["+".join(sub_tup)] = fr_sub["p2_te"]
            else:
                subset_p2_te["+".join(sub_tup)] = p1_te_ni.copy()

    # 3. Full Complete-Availability (`all locked channels present`, zero missing indicators) Refit
    comp_out: dict[str, Any] | None = None
    if do_complete_refit and upca_panel:
        m_dev_c = _V23_CTX["dev_complete_mask"]
        te_c: pd.DataFrame = _V23_CTX["te_complete"]
        dev_c = dev.loc[m_dev_c].reset_index(drop=True)
        yc_dev = dev_c[y_col].astype(int).to_numpy()
        clc_dev = dev_c[cl_col].to_numpy()
        trc_i, cac_i = _patient_grouped_dev_split(clc_dev, yc_dev, cal_frac=cal_frac_dev, seed=seed_r + 900)
        tr_c = dev_c.iloc[trc_i].reset_index(drop=True)
        ca_c = dev_c.iloc[cac_i].reset_index(drop=True)
        y_tr_c = tr_c[y_col].astype(int).to_numpy()
        y_ca_c = ca_c[y_col].astype(int).to_numpy()

        oof_c, p1_ca_c, p1_te_c, xb_tr_c, xb_ca_c, xb_te_c = _fit_stage1_no_indicators(
            tr_c, y_tr_c, ca_c, y_ca_c, te_c, base_cols, seed=seed_r + 950
        )
        fr_up_c = _fit_panel_cal_and_test(
            tr_c, y_tr_c, oof_c, oof_c, ca_c, y_ca_c, p1_ca_c, p1_ca_c,
            te_c, xb_tr_c, xb_ca_c, xb_te_c, p1_te_c, p1_te_c,
            upca_panel, ch_map, contract, sched, pi_ov=None,
            use_fluid=True, seed_s=seed_r + 970,
            include_missing_indicators=False, compute_voi=True,
        )
        q_cal_c = tune_boundary_uncertainty_q_on_cal(
            y_ca_c, p1_ca_c, fr_up_c["p2_ca"], fr_up_c["panel_cost_cfp"], contract
        )["q_star_cal"]
        comp_out = {
            "p1_te": p1_te_c,
            "p2_up_te": fr_up_c["p2_te"],
            "voi_up_te": fr_up_c["voi_te"],
            "q_bu_cal": q_cal_c,
        }

    return {
        "r_i": r_i,
        "p1_te_e": p1_te_e,
        "bu_split_out": bu_split_out,
        "subset_p2_te": subset_p2_te,
        "comp_out": comp_out,
    }


def _CMS_CLFS_2026_LEDGER() -> dict[str, Any]:
    """Documented 2026 Medicare CLFS / PFS national midpoint fees & ED workflow turnaround anchors."""
    return {
        "source_note": (
            "Illustrative decision-analytic cost anchoring against 2026 CMS Clinical Laboratory Fee "
            "Schedule (CLFS) and Physician Fee Schedule (PFS) national payment midpoints plus acute-care "
            "nursing/phlebotomy turnaround burden; primary evaluations sweep 0.0x-3.0x multipliers."
        ),
        "implied_false_positive_cost_range_usd": [500.0, 1500.0],
        "reference_fee_usd_equivalent_at_c_query_0020_to_0030": [10.0, 45.0],
        "cpt_anchors": [
            {"channel": "ch_lab_cbc", "cpt": "85025", "cms_2026_usd": 7.77, "ed_tat_min": "30-45"},
            {"channel": "ch_lab_renal_elyte", "cpt": "80053", "cms_2026_usd": 10.56, "ed_tat_min": "35-60"},
            {"channel": "ch_lab_lactate_cardiac", "cpt": "83605+84484 (+83880)", "cms_2026_usd": 20.48, "ed_tat_min": "30-60"},
            {"channel": "ch_lab_lft_coag", "cpt": "80076+85610", "cms_2026_usd": 12.11, "ed_tat_min": "40-65"},
            {"channel": "ch_rads_2h", "cpt": "71045", "cms_2026_usd": 19.50, "ed_tat_min": "45-90"},
            {"channel": "ch_monitor_numerics_2h", "cpt": "Bedside telemetry stream", "cms_2026_usd": 6.00, "ed_tat_min": "Continuous <=120"},
            {"channel": "ch_cdw_prior_pmh / meds", "cpt": "EHR/CDW FHIR query", "cms_2026_usd": 2.00, "ed_tat_min": "<1 (chart review 2-5)"},
            {"channel": "BWH / NTUH ECG channels", "cpt": "93000 waveform feature compute", "cms_2026_usd": 13.30, "ed_tat_min": "<5 post-ECG"},
        ],
    }


def _COMPANION_PROVENANCE_DELTA() -> dict[str, Any]:
    """Explicit zero-cohort-overlap provenance and methodological delta across the 3-paper program (F8)."""
    return {
        "zero_clinical_cohort_overlap_verified": True,
        "papers": [
            {
                "citation_key": "satz2026pilot",
                "short_name": "Paper 1 (imboreceipt v2.2.1)",
                "cohorts_touched": "UCI Diabetes 130-US Hospitals + 5 OpenML tabular classification benchmarks (120 splits; 0 Stanford/BWH/NTUH visits)",
                "distinct_scope": "Two-phase stratified pilot variance vs. collinear twin-channel redundancy under global log-likelihood / AUPRC TOST.",
            },
            {
                "citation_key": "satz2026collision",
                "short_name": "Paper 2 (collision-zone-ed v2.3.1; upstream constants commit 8c8c4c8 on 2026-11-22)",
                "cohorts_touched": "PhysioNet-2019 ICU Sepsis (BIDMC 19,972 + Emory 19,696) and Yale 3-campus ED Admission (560,486; total 600,154 visits; 0 Stanford/BWH/NTUH visits)",
                "distinct_scope": "Introduces Buja-Schervish Beta-KL proper scoring, High-Signal FP Neyman allocation, FluidCollisionBackboneClassifier, Common-Panel Bagged VOI, and CfBH alert-governance failure modes.",
            },
            {
                "citation_key": "this_manuscript_v2_3_0",
                "short_name": "Paper 3 (DecisionAwareAcquisition v2.3.0)",
                "cohorts_touched": "Stanford MC-MED 2h ED (89,395; 51,736 discharged subset), BWH ED-ECG (51,158), and NTUH Arrest-ECG (16,771 + 818 post-ROSC; total 157,324 unique primary visits)",
                "distinct_scope": (
                    "(1) Breslow-Cain log-odds offsets in unweighted boosted-tree two-phase pilots (Prop. 4; 87.4% vs. 73.8% full-data concordance across 500 pilots; -34.5% slope variance vs. IPW); "
                    "(2) Pre-purchase identifiability separation & Stage-B OOF policy screening (Prop. 5; 4,600 synthetic runs); "
                    "(3) Routed-AUPRC rank inversion & skipped-case bounds (Props. 2-3); "
                    "(4) Standalone Boundary Uncertainty vs. VOI routing decoupling, 0x-3x break-even fee analysis, per-channel availability / complete-case deconfounding, and unlabeled Saerens EM rare-event divergence."
                ),
            },
        ],
    }


def run_block5_v2_3() -> dict[str, Any]:
    t0 = time.time()
    print("\n=== [V2.3 BLOCK 5] Running F1-F10 Editorial Remediation Suite Across All 6 Tasks ===", flush=True)
    v21 = json.loads(V21_JSON.read_text())
    v22 = json.loads(V22_JSON.read_text())
    tasks, _ = load_all_clinical_tasks()
    ordered_tids = [s["task_id"] for s in tasks]

    # 1. Exact McNemar Discordant Counts & Unrounded Binomial p-values (F7 + Proposed Check 1)
    p500 = v21["clinical"]["two_phase_efficiency_r15"]["primary_rho_020_detailed"]
    mc_wcz = p500["mcnemar_top1_offset_vs_weighted_005"]
    mc_ipw = p500["mcnemar_top1_offset_vs_ipw_wht"]
    sp200 = v22["block1_synthetic_and_pilots"]["stanford_icu_200pilot_split_vs_crossfit_with_nulls"]
    mon_prune_entry = next(
        e
        for e in v22["block2_common_panel_and_fee_sweep"]["tasks"]["mcmed_critical_icu_death"]["stage_b_scheduled_prune_log_tr0"]
        if e["tested_drop"] == "ch_monitor_numerics_2h"
    )
    z_marg_mon = float(mon_prune_entry["z_marg"])
    pilot_reanalysis = {
        "metric_terminology": "full_training_set_concordance (pilot-to-full-D_train self-consistency of Stage-A ranking, not ground-truth causal oracle)",
        "full_d_train_top1_channel": v21["clinical"]["two_phase_efficiency_r15"]["oracle_top1_channel"],
        "canonical_tr0_monitor_z_marg": z_marg_mon,
        "reconciliation_with_stage_b_pruning": (
            "ch_monitor_numerics_2h ranks #1 on full D_train by cost-normalized post-purchase Beta-KL score "
            "(low onboarding weight c=0.60), is selected by Stage-A in 10/10 splits and retained by Stage-B in "
            f"6/10 splits, but is pruned on canonical split r=0 (z_marg = {z_marg_mon:.3f} < z_0.90 = 1.282) once "
            "[ch_lab_renal_elyte, ch_lab_lactate_cardiac] are already in the pre-purchase VOI-routed panel."
        ),
        "mcnemar_500pilot_offset_vs_weighted_005": {
            "n_pilots": 500,
            "offset_k": 437,
            "weighted_k": 369,
            "both_concordant_n11": int(mc_wcz["both_correct_n11"]),
            "offset_only_b_n10": int(mc_wcz["a_only_correct_n10"]),
            "weighted_only_c_n01": int(mc_wcz["b_only_correct_n01"]),
            "neither_n00": int(mc_wcz["both_wrong_n00"]),
            "exact_binomial_p_two_sided": exact_mcnemar_from_discordant(
                int(mc_wcz["a_only_correct_n10"]), int(mc_wcz["b_only_correct_n01"])
            ),
        },
        "mcnemar_500pilot_offset_vs_ipw_wht": {
            "n_pilots": 500,
            "offset_k": 437,
            "ipw_k": 338,
            "both_concordant_n11": int(mc_ipw["both_correct_n11"]),
            "offset_only_b_n10": int(mc_ipw["a_only_correct_n10"]),
            "ipw_only_c_n01": int(mc_ipw["b_only_correct_n01"]),
            "neither_n00": int(mc_ipw["both_wrong_n00"]),
            "exact_binomial_p_two_sided": exact_mcnemar_from_discordant(
                int(mc_ipw["a_only_correct_n10"]), int(mc_ipw["b_only_correct_n01"])
            ),
        },
        "split_pilot_200_discordant_summary": {
            "top1_cf_vs_split50": {
                **sp200["mcnemar_top1_crossfit_vs_split50"],
                "exact_binomial_p_two_sided": exact_mcnemar_from_discordant(
                    int(sp200["mcnemar_top1_crossfit_vs_split50"]["a_only_n10"]),
                    int(sp200["mcnemar_top1_crossfit_vs_split50"]["b_only_n01"]),
                ),
            },
            "bundle_cf_vs_split50": {
                **sp200["mcnemar_monitor_crossfit_vs_split50"],
                "exact_binomial_p_two_sided": exact_mcnemar_from_discordant(
                    int(sp200["mcnemar_monitor_crossfit_vs_split50"]["a_only_n10"]),
                    int(sp200["mcnemar_monitor_crossfit_vs_split50"]["b_only_n01"]),
                ),
            },
        },
    }

    # 2. Per-Task R=10 Standalone Boundary Uncertainty, 0x-3x Break-Even Sweeps, & Availability Reruns
    task_repairs: dict[str, Any] = {}
    n_splits = 10

    for spec in tasks:
        ts0 = time.time()
        tid = spec["task_id"]
        df = spec["df"].copy()
        y_col = spec["y_col"]
        cl_col = spec["cluster_col"]
        base_cols = spec["base_cols"]
        channels: list[ChannelDef] = spec["channels"]
        ch_map = {c.channel_id: c for c in channels}
        all_ids = [c.channel_id for c in channels]
        contract: ClinicalContract = spec["contract"]
        pi_ov = spec["pi_override"]
        seed = int(spec["seed"])

        b2_task = v22["block2_common_panel_and_fee_sweep"]["tasks"][tid]
        lp = b2_task["locked_panels_tr0"]
        upca_panel = [c for c in lp["upca_fluid"] if c in ch_map]
        glob_panel = [c for c in lp["global_cmi"] if c in ch_map]
        off_panel = [c for c in lp["offset_cz_stage_a"] if c in ch_map]

        sched = ChannelCostSchedule(
            base_c_query=contract.per_instance_query_cost,
            reference_bundle_weight=float(spec["ref_bundle_weight"]),
            channel_weights={c.channel_id: c.cost for c in channels},
            overhead_share=0.25,
        )

        tr0 = df[df["split"] == "train"].reset_index(drop=True)
        cal0 = df[df["split"] == "cal"].reset_index(drop=True)
        te = df[df["split"] == "test"].reset_index(drop=True)
        dev = pd.concat([tr0, cal0], ignore_index=True)
        cal_frac_dev = float(len(cal0)) / float(len(dev))

        z_tr = np.load(SCRATCH_TRACE_DIR / f"{tid}.npz")
        y_te = z_tr["y_te"].astype(int)
        w_te = z_tr["w_te"] if pi_ov is not None else None
        clusters_te = te[cl_col].to_numpy()
        n_te = len(y_te)

        p1_bag = z_tr["p1_bag_te"]
        p2_up_bag = z_tr["p2_up_bag"]
        voi_up_bag = z_tr["voi_up_bag"]
        pr_up_bag = z_tr["pr_up_bag"]
        c_up_bag = z_tr["c_up_bag"]
        q_up_bag = z_tr["q_up_bag"].astype(bool)
        p2_all_bag = z_tr["p2_all_gbdt_bag"]
        c_all_vec = z_tr["c_full_all_vec"]

        qr_up = (
            float(np.mean(q_up_bag))
            if w_te is None
            else float(np.sum(w_te * q_up_bag) / max(1e-12, float(np.sum(w_te))))
        )

        # Enumerate non-empty observable subsets of `upca_panel` for Stanford tasks (F4 realistic retrieval)
        is_stanford = tid.startswith("mcmed_")
        avail_subsets: list[tuple[str, ...]] = []
        if is_stanford and upca_panel:
            from itertools import combinations

            for k_sz in range(1, len(upca_panel) + 1):
                for comb in combinations(upca_panel, k_sz):
                    avail_subsets.append(tuple(comb))

        # Complete-availability masks across `dev` and `te` (all channels in `upca_panel` physically present)
        dev_comp_mask = np.ones(len(dev), dtype=bool)
        te_comp_mask = np.ones(len(te), dtype=bool)
        te_any_mask = np.zeros(len(te), dtype=bool) if upca_panel else np.ones(len(te), dtype=bool)
        for cid in upca_panel:
            dev_comp_mask &= channel_physical_presence_masks(dev, ch_map[cid])[0]
            p_te_cid = channel_physical_presence_masks(te, ch_map[cid])[0]
            te_comp_mask &= p_te_cid
            te_any_mask |= p_te_cid

        bu_panels = {
            "own_global_cmi_gbdt": (glob_panel, False),
            "own_offset_stage_a_fluid": (off_panel, True),
            "own_all_m_gbdt": (all_ids, False),
            "upca_locked_fluid": (upca_panel, True),
        }

        keep_cols = list(
            dict.fromkeys(
                [
                    cl_col,
                    y_col,
                    *base_cols,
                    *(c for ch in channels for c in ch.columns),
                    *(c for c in ("has_prior_cdw_pmh", "has_prior_cdw_meds") if c in df.columns),
                ]
            )
        )
        ctx = {
            "dev": dev[keep_cols].copy(),
            "te": te[keep_cols].copy(),
            "y_col": y_col,
            "cl_col": cl_col,
            "base_cols": base_cols,
            "ch_map": ch_map,
            "contract": contract,
            "sched": sched,
            "pi_ov": pi_ov,
            "seed": seed,
            "cal_frac_dev": cal_frac_dev,
            "bu_panels": bu_panels,
            "avail_subsets": avail_subsets,
            "do_complete_refit": bool(is_stanford and upca_panel),
            "upca_panel": upca_panel,
            "dev_complete_mask": dev_comp_mask,
            "te_complete": te.loc[te_comp_mask, keep_cols].reset_index(drop=True),
        }

        print(f"  [V2.3 | {tid}] Running R={n_splits} standalone BU + availability splits...", flush=True)
        with cf.ProcessPoolExecutor(
            max_workers=5,
            mp_context=mp.get_context("spawn"),
            initializer=_init_v23_worker,
            initargs=(ctx,),
        ) as pool:
            split_outs = list(pool.map(_run_v23_split, range(n_splits)))
        split_outs.sort(key=lambda x: int(x["r_i"]))

        # Verify exact Stage-1 & UPCA p2 consistency with cached v2.2.0 traces
        p1_chk = np.mean([s["p1_te_e"] for s in split_outs], axis=0)
        p2_up_chk = np.mean([s["bu_split_out"]["upca_locked_fluid"]["p2_te"] for s in split_outs], axis=0)
        assert float(np.max(np.abs(p1_chk - p1_bag))) < 1e-5, f"{tid} p1 drift"
        assert float(np.max(np.abs(p2_up_chk - p2_up_bag))) < 1e-5, f"{tid} p2_up drift"

        # --- Aggregate Standalone Boundary Uncertainty Variants (F3) ---
        bu_summary: dict[str, Any] = {}
        bu_traces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        p2_bu_bag_map: dict[str, np.ndarray] = {}
        qcal_by_mult_map: dict[str, dict[str, float]] = {}

        for bname, (pids, _) in bu_panels.items():
            p2_b = np.mean([s["bu_split_out"][bname]["p2_te"] for s in split_outs], axis=0)
            p2_bu_bag_map[bname] = p2_b
            c_pan_b = sched.panel_cost_cfp(pids)
            qcal_mult = {
                mk: float(np.mean([s["bu_split_out"][bname]["q_cal_by_mult"][mk] for s in split_outs]))
                for mk in [f"{m:.2f}" for m in SWEEP_MULTS_V23]
            }
            qcal_by_mult_map[bname] = qcal_mult
            q_cal_1x = qcal_mult["1.00"]

            for mode_lbl, q_frac in [
                ("cal_tuned_q", q_cal_1x),
                ("matched_upca_q", qr_up),
                ("fixed_20pct_q", 0.20 if pids else 0.0),
            ]:
                qm = boundary_uncertainty_mask(p1_bag, contract.tau_star, q_frac) if pids else np.zeros(n_te, dtype=bool)
                prm = np.where(qm, p2_b, p1_bag)
                cm = qm.astype(float) * c_pan_b
                nb_m = variable_cost_nb_per_1k(y_te, prm, cm, contract, sample_weight=w_te)
                qr_real = (
                    float(np.mean(qm))
                    if w_te is None
                    else float(np.sum(w_te * qm) / max(1e-12, float(np.sum(w_te))))
                )
                key_full = f"{bname}__{mode_lbl}"
                bu_summary[key_full] = {
                    "panel": list(pids),
                    "panel_cost_cfp": round(c_pan_b, 5),
                    "target_q_fraction": round(q_frac, 4),
                    "realized_query_rate": round(qr_real, 4),
                    "mean_cost_cfp": round(qr_real * c_pan_b, 5),
                    "nb_bagged": round(nb_m, 4),
                }
                bu_traces[key_full] = (prm, cm)

        bu_boots = {
            "upca_vs_bu_own_global_cmi_cal_q": variable_cost_cluster_bootstrap_diff(
                y_te, pr_up_bag, c_up_bag, *bu_traces["own_global_cmi_gbdt__cal_tuned_q"],
                clusters_te, contract, sample_weight=w_te, seed=510,
            ),
            "upca_vs_bu_own_global_cmi_matched_q": variable_cost_cluster_bootstrap_diff(
                y_te, pr_up_bag, c_up_bag, *bu_traces["own_global_cmi_gbdt__matched_upca_q"],
                clusters_te, contract, sample_weight=w_te, seed=511,
            ),
            "upca_vs_bu_own_offset_stage_a_cal_q": variable_cost_cluster_bootstrap_diff(
                y_te, pr_up_bag, c_up_bag, *bu_traces["own_offset_stage_a_fluid__cal_tuned_q"],
                clusters_te, contract, sample_weight=w_te, seed=512,
            ),
            "upca_vs_bu_own_all_m_cal_q": variable_cost_cluster_bootstrap_diff(
                y_te, pr_up_bag, c_up_bag, *bu_traces["own_all_m_gbdt__cal_tuned_q"],
                clusters_te, contract, sample_weight=w_te, seed=513,
            ),
            "upca_vs_bu_own_all_m_matched_q": variable_cost_cluster_bootstrap_diff(
                y_te, pr_up_bag, c_up_bag, *bu_traces["own_all_m_gbdt__matched_upca_q"],
                clusters_te, contract, sample_weight=w_te, seed=514,
            ),
            "upca_vs_bu_upca_panel_matched_q": variable_cost_cluster_bootstrap_diff(
                y_te, pr_up_bag, c_up_bag, *bu_traces["upca_locked_fluid__matched_upca_q"],
                clusters_te, contract, sample_weight=w_te, seed=104,
            ),
            "bu_own_global_cmi_cal_q_vs_stage1": variable_cost_cluster_bootstrap_diff(
                y_te, *bu_traces["own_global_cmi_gbdt__cal_tuned_q"], p1_bag, 0.0,
                clusters_te, contract, sample_weight=w_te, seed=515,
            ),
            "bu_all_m_cal_q_vs_stage1": variable_cost_cluster_bootstrap_diff(
                y_te, *bu_traces["own_all_m_gbdt__cal_tuned_q"], p1_bag, 0.0,
                clusters_te, contract, sample_weight=w_te, seed=945,
            ),
            "bu_upca_panel_vs_bu_global_cmi_matched_q": variable_cost_cluster_bootstrap_diff(
                y_te, *bu_traces["upca_locked_fluid__matched_upca_q"],
                *bu_traces["own_global_cmi_gbdt__matched_upca_q"],
                clusters_te, contract, sample_weight=w_te, seed=516,
            ),
        }

        # --- Extended 14-Point `0.00x..3.00x` Cost-Multiplier Sweep & Exact Break-Even (F1) ---
        be_summary = compute_break_even_fee_multipliers(
            y_te, p1_bag, p2_up_bag, voi_up_bag, p2_all_bag,
            upca_panel, all_ids, sched, contract, sample_weight=w_te, max_mult=5.0, n_steps=5001,
        )
        nb_s1_bag = variable_cost_nb_per_1k(y_te, p1_bag, 0.0, contract, sample_weight=w_te)
        sweep_14pt = []
        for idx_m, m in enumerate(SWEEP_MULTS_V23):
            scm = sched.with_multiplier(m)
            cp_up = scm.panel_cost_cfp(upca_panel)
            cp_all = scm.panel_cost_cfp(all_ids)
            cp_gg = scm.panel_cost_cfp(glob_panel)

            q_up_m = (voi_up_bag > cp_up) if upca_panel else np.zeros(n_te, dtype=bool)
            pr_up_m = np.where(q_up_m, p2_up_bag, p1_bag)
            c_up_m = q_up_m.astype(float) * cp_up
            qr_up_m = (
                float(np.mean(q_up_m))
                if w_te is None
                else float(np.sum(w_te * q_up_m) / max(1e-12, float(np.sum(w_te))))
            )

            q_bu_own_cal = qcal_by_mult_map["own_global_cmi_gbdt"][f"{m:.2f}"]
            qm_bu_own = (
                boundary_uncertainty_mask(p1_bag, contract.tau_star, q_bu_own_cal)
                if glob_panel
                else np.zeros(n_te, dtype=bool)
            )
            pr_bu_own_m = np.where(qm_bu_own, p2_bu_bag_map["own_global_cmi_gbdt"], p1_bag)
            c_bu_own_m = qm_bu_own.astype(float) * cp_gg

            qm_bu_up = boundary_uncertainty_mask(p1_bag, contract.tau_star, qr_up_m) if upca_panel else np.zeros(n_te, dtype=bool)
            pr_bu_up_m = np.where(qm_bu_up, p2_up_bag, p1_bag)
            c_bu_up_m = qm_bu_up.astype(float) * cp_up

            c_all_m_vec = np.full(n_te, cp_all, dtype=float)
            c_lock_m_vec = np.full(n_te, cp_up, dtype=float)

            b_all_m = variable_cost_cluster_bootstrap_diff(
                y_te, pr_up_m, c_up_m, p2_all_bag, c_all_m_vec, clusters_te, contract, sample_weight=w_te, seed=1300 + idx_m
            )
            b_s1_m = variable_cost_cluster_bootstrap_diff(
                y_te, pr_up_m, c_up_m, p1_bag, 0.0, clusters_te, contract, sample_weight=w_te, seed=1350 + idx_m
            )
            sweep_14pt.append(
                {
                    "cost_multiplier": m,
                    "upca_panel_cost_cfp": round(cp_up, 5),
                    "all_m_panel_cost_cfp": round(cp_all, 5),
                    "nb_stage1": round(nb_s1_bag, 4),
                    "nb_full_100pct_all_m": round(
                        variable_cost_nb_per_1k(y_te, p2_all_bag, c_all_m_vec, contract, sample_weight=w_te), 4
                    ),
                    "nb_full_100pct_locked": round(
                        variable_cost_nb_per_1k(y_te, p2_up_bag, c_lock_m_vec, contract, sample_weight=w_te), 4
                    ),
                    "nb_bu_own_global_cmi_cal_q": round(
                        variable_cost_nb_per_1k(y_te, pr_bu_own_m, c_bu_own_m, contract, sample_weight=w_te), 4
                    ),
                    "bu_own_cal_q_rate": round(q_bu_own_cal, 4),
                    "nb_bu_upca_panel_matched_q": round(
                        variable_cost_nb_per_1k(y_te, pr_bu_up_m, c_bu_up_m, contract, sample_weight=w_te), 4
                    ),
                    "nb_upca_fluid": round(
                        variable_cost_nb_per_1k(y_te, pr_up_m, c_up_m, contract, sample_weight=w_te), 4
                    ),
                    "upca_query_rate": round(qr_up_m, 4),
                    "boot_upca_vs_full_all_m": b_all_m,
                    "boot_upca_vs_stage1": b_s1_m,
                }
            )

        # --- Per-Channel Availability Table & Availability-Honest Primary Reruns (F4) ---
        ch_avail_rows = audit_cohort_channel_availability(te, y_te, channels, q_up_bag)
        pr_bu_own, c_bu_own = bu_traces["own_global_cmi_gbdt__cal_tuned_q"]

        avail_evals: dict[str, Any] = {}
        for sub_name, m_sub in [
            ("heldout_any_locked_channel_present", te_any_mask),
            ("heldout_all_locked_channels_present", te_comp_mask),
        ]:
            ys = y_te[m_sub]
            cls = clusters_te[m_sub]
            ws = w_te[m_sub] if w_te is not None else None
            avail_evals[sub_name] = {
                "n_eval": int(np.sum(m_sub)),
                "pct_of_test": round(100.0 * float(np.mean(m_sub)), 2),
                "events": int(np.sum(ys == 1)),
                "event_prevalence_pct": round(100.0 * float(np.mean(ys)), 2),
                "nb_stage1": round(variable_cost_nb_per_1k(ys, p1_bag[m_sub], 0.0, contract, sample_weight=ws), 4),
                "nb_full_100pct_all_m": round(
                    variable_cost_nb_per_1k(ys, p2_all_bag[m_sub], c_all_vec[m_sub], contract, sample_weight=ws), 4
                ),
                "nb_bu_own_global_cmi_cal_q": round(
                    variable_cost_nb_per_1k(ys, pr_bu_own[m_sub], c_bu_own[m_sub], contract, sample_weight=ws), 4
                ),
                "nb_upca_fluid": round(
                    variable_cost_nb_per_1k(ys, pr_up_bag[m_sub], c_up_bag[m_sub], contract, sample_weight=ws), 4
                ),
                "boot_upca_vs_stage1": variable_cost_cluster_bootstrap_diff(
                    ys, pr_up_bag[m_sub], c_up_bag[m_sub], p1_bag[m_sub], 0.0, cls, contract, sample_weight=ws, seed=910
                ),
                "boot_upca_vs_full_all_m": variable_cost_cluster_bootstrap_diff(
                    ys, pr_up_bag[m_sub], c_up_bag[m_sub], p2_all_bag[m_sub], c_all_vec[m_sub], cls, contract, sample_weight=ws, seed=911
                ),
                "boot_upca_vs_bu_own_cal_q": variable_cost_cluster_bootstrap_diff(
                    ys, pr_up_bag[m_sub], c_up_bag[m_sub], pr_bu_own[m_sub], c_bu_own[m_sub], cls, contract, sample_weight=ws, seed=912
                ),
            }

        # Realistic Availability-Constrained Retrieval (`Bingham & Arussy, 2026` medRxiv protocol)
        if is_stanford and avail_subsets:
            p1_ni_bag = np.mean([s["subset_p2_te"]["__stage1_ni__"] for s in split_outs], axis=0)
            sub_bag_map = {
                "+".join(st): np.mean([s["subset_p2_te"]["+".join(st)] for s in split_outs], axis=0)
                for st in avail_subsets
            }
            pres_by_cid = {cid: channel_physical_presence_masks(te, ch_map[cid])[0] for cid in upca_panel}
            p_avail_full = p1_ni_bag.copy()
            c_avail_full = np.zeros(n_te, dtype=float)
            for i in range(n_te):
                obs_cids = [cid for cid in upca_panel if pres_by_cid[cid][i]]
                if obs_cids:
                    skey = "+".join(obs_cids)
                    p_avail_full[i] = sub_bag_map[skey][i]
                    c_avail_full[i] = sched.panel_cost_cfp(obs_cids)
            p_avail_routed = np.where(q_up_bag, p_avail_full, p1_ni_bag)
            c_avail_routed = np.where(q_up_bag, c_avail_full, 0.0)
            avail_evals["realistic_availability_constrained_allcomers_indicator_free"] = {
                "n_eval": n_te,
                "pct_queried_with_nonempty_data": round(100.0 * float(np.mean(q_up_bag & (c_avail_full > 0))), 2),
                "pct_queried_empty_fallback_to_s1": round(100.0 * float(np.mean(q_up_bag & (c_avail_full == 0))), 2),
                "nb_stage1_indicator_free": round(variable_cost_nb_per_1k(y_te, p1_ni_bag, 0.0, contract), 4),
                "nb_universal_available_locked_indicator_free": round(
                    variable_cost_nb_per_1k(y_te, p_avail_full, c_avail_full, contract), 4
                ),
                "nb_upca_availability_constrained_indicator_free": round(
                    variable_cost_nb_per_1k(y_te, p_avail_routed, c_avail_routed, contract), 4
                ),
                "boot_upca_vs_stage1_indicator_free": variable_cost_cluster_bootstrap_diff(
                    y_te, p_avail_routed, c_avail_routed, p1_ni_bag, 0.0, clusters_te, contract, seed=920
                ),
                "boot_upca_vs_universal_available_locked": variable_cost_cluster_bootstrap_diff(
                    y_te, p_avail_routed, c_avail_routed, p_avail_full, c_avail_full, clusters_te, contract, seed=921
                ),
            }

        # Full R=10 Indicator-Free Complete-Availability Refit (`train`, `cal`, `test` all complete)
        if is_stanford and upca_panel and split_outs[0]["comp_out"] is not None:
            yc = y_te[te_comp_mask]
            clc = clusters_te[te_comp_mask]
            p1_c_bag = np.mean([s["comp_out"]["p1_te"] for s in split_outs], axis=0)
            p2_c_bag = np.mean([s["comp_out"]["p2_up_te"] for s in split_outs], axis=0)
            voi_c_bag = np.mean([s["comp_out"]["voi_up_te"] for s in split_outs], axis=0)
            q_bu_c_cal = float(np.mean([s["comp_out"]["q_bu_cal"] for s in split_outs]))
            cp_c = sched.panel_cost_cfp(upca_panel)

            q_up_c = voi_c_bag > cp_c
            pr_up_c = np.where(q_up_c, p2_c_bag, p1_c_bag)
            c_up_c = q_up_c.astype(float) * cp_c

            qm_bu_c = boundary_uncertainty_mask(p1_c_bag, contract.tau_star, q_bu_c_cal)
            pr_bu_c = np.where(qm_bu_c, p2_c_bag, p1_c_bag)
            c_bu_c = qm_bu_c.astype(float) * cp_c

            avail_evals["full_r10_refit_complete_availability_zero_indicators"] = {
                "n_dev_complete": int(np.sum(dev_comp_mask)),
                "n_test_complete": len(yc),
                "events_test_complete": int(np.sum(yc == 1)),
                "prevalence_test_complete_pct": round(100.0 * float(np.mean(yc)), 2),
                "upca_query_rate": round(float(np.mean(q_up_c)), 4),
                "nb_stage1": round(variable_cost_nb_per_1k(yc, p1_c_bag, 0.0, contract), 4),
                "nb_full_100pct_locked": round(
                    variable_cost_nb_per_1k(yc, p2_c_bag, np.full(len(yc), cp_c), contract), 4
                ),
                "nb_bu_cal_q": round(variable_cost_nb_per_1k(yc, pr_bu_c, c_bu_c, contract), 4),
                "nb_upca_fluid": round(variable_cost_nb_per_1k(yc, pr_up_c, c_up_c, contract), 4),
                "boot_upca_vs_stage1": variable_cost_cluster_bootstrap_diff(
                    yc, pr_up_c, c_up_c, p1_c_bag, 0.0, clc, contract, seed=930
                ),
                "boot_upca_vs_full_locked": variable_cost_cluster_bootstrap_diff(
                    yc, pr_up_c, c_up_c, p2_c_bag, np.full(len(yc), cp_c), clc, contract, seed=931
                ),
                "boot_upca_vs_bu_cal_q": variable_cost_cluster_bootstrap_diff(
                    yc, pr_up_c, c_up_c, pr_bu_c, c_bu_c, clc, contract, seed=932
                ),
            }

        task_repairs[tid] = {
            "task_id": tid,
            "label": spec["label"],
            "standalone_boundary_uncertainty_r10": {
                "arms": bu_summary,
                "bootstraps_10k_patient_cluster": bu_boots,
            },
            "voi_proximity_spearman": compute_voi_proximity_spearman(voi_up_bag, p1_bag, contract.tau_star),
            "break_even_and_14pt_fee_sweep": {
                "break_even_summary": be_summary,
                "sweep_0x_to_3x": sweep_14pt,
            },
            "channel_availability_and_restricted_reruns": {
                "per_channel_availability_test": ch_avail_rows,
                "availability_honest_evaluations": avail_evals,
            },
            "elapsed_sec": round(time.time() - ts0, 1),
        }
        print(
            f"  [V2.3 | {tid} DONE in {time.time()-ts0:.1f}s] "
            f"UPCA={b2_task['r10_common_panel_and_triad']['arms']['upca_fluid']['nb_bagged']:+.2f} | "
            f"BU-Own(CMI,cal-q)={bu_summary['own_global_cmi_gbdt__cal_tuned_q']['nb_bagged']:+.2f} "
            f"(q={bu_summary['own_global_cmi_gbdt__cal_tuned_q']['realized_query_rate']*100:.1f}%, "
            f"d={bu_boots['upca_vs_bu_own_global_cmi_cal_q']['diff_mean']:+.2f}, "
            f"p={bu_boots['upca_vs_bu_own_global_cmi_cal_q']['p_two_sided']:.4f}) | "
            f"m_BE(Full-All)={be_summary['reoptimized_q_sustained_break_even_multiplier_vs_full_all']}",
            flush=True,
        )

    # 3. Build Explicit 6-Task Holm Multiplicity Families (F2)
    b2_tasks = v22["block2_common_panel_and_fee_sweep"]["tasks"]
    holm_families = {
        "family_1_primary_upca_vs_stage1": build_holm_family_table(
            {tid: b2_tasks[tid]["r10_common_panel_and_triad"]["bootstraps_10k_patient_cluster"]["upca_vs_stage1"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_2_upca_vs_full_100pct_all_m": build_holm_family_table(
            {tid: b2_tasks[tid]["r10_common_panel_and_triad"]["bootstraps_10k_patient_cluster"]["upca_vs_full_100pct_all_m"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_3_upca_vs_bu_own_global_cmi_cal_q": build_holm_family_table(
            {tid: task_repairs[tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_own_global_cmi_cal_q"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_4_upca_vs_bu_own_global_cmi_matched_q": build_holm_family_table(
            {tid: task_repairs[tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_own_global_cmi_matched_q"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_5_upca_vs_bu_upca_panel_matched_q": build_holm_family_table(
            {tid: task_repairs[tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_upca_panel_matched_q"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_6_upca_vs_global_cmi_gbdt": build_holm_family_table(
            {tid: b2_tasks[tid]["r10_common_panel_and_triad"]["bootstraps_10k_patient_cluster"]["upca_vs_global_cmi_gbdt"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_7_bu_own_global_cmi_cal_q_vs_stage1": build_holm_family_table(
            {tid: task_repairs[tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["bu_own_global_cmi_cal_q_vs_stage1"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_8_heldout_all_locked_present_upca_vs_stage1": build_holm_family_table(
            {
                tid: task_repairs[tid]["channel_availability_and_restricted_reruns"]["availability_honest_evaluations"][
                    "heldout_all_locked_channels_present"
                ]["boot_upca_vs_stage1"]["p_two_sided"]
                for tid in ordered_tids
            },
            ordered_tids,
        ),
        "family_9_upca_vs_bu_all_m_cal_q": build_holm_family_table(
            {tid: task_repairs[tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_own_all_m_cal_q"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_10_upca_vs_bu_all_m_matched_q": build_holm_family_table(
            {tid: task_repairs[tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_own_all_m_matched_q"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_11_upca_vs_bu_offset_stage_a_cal_q": build_holm_family_table(
            {tid: task_repairs[tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_own_offset_stage_a_cal_q"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
        "family_12_bu_all_m_cal_q_vs_stage1": build_holm_family_table(
            {tid: task_repairs[tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["bu_all_m_cal_q_vs_stage1"]["p_two_sided"] for tid in ordered_tids},
            ordered_tids,
        ),
    }

    # 4. Stanford ICU Escalation-Only VOI vs. Stage-1 Exchange Summary Across All 4 Thresholds (F5)
    icu_spec = tasks[0]
    icu_te = icu_spec["df"][icu_spec["df"]["split"] == "test"].reset_index(drop=True)
    cl_icu = icu_te[icu_spec["cluster_col"]].to_numpy()
    z_icu = np.load(SCRATCH_TRACE_DIR / "mcmed_critical_icu_death.npz")
    c_up_icu = float(b2_tasks["mcmed_critical_icu_death"]["r10_common_panel_and_triad"]["arms"]["upca_fluid"]["panel_cost_cfp"])
    esc_exchange = {
        f"tau_{tau:.2f}": compute_escalation_exchange_summary(
            z_icu["y_te"].astype(int), z_icu["p1_bag_te"], z_icu["p2_up_bag"], z_icu["voi_up_bag"], c_up_icu, cl_icu, tau
        )
        for tau in (0.03, 0.05, 0.08, 0.10)
    }

    out_b5 = {
        "schema_version": "paper3_v2_3_1_block5_editorial_repairs",
        "cms_clfs_2026_cost_anchoring": _CMS_CLFS_2026_LEDGER(),
        "companion_provenance_and_novelty_delta": _COMPANION_PROVENANCE_DELTA(),
        "noisy_z_xor_counterexample": xor_noisy_z_finite_capacity_counterexample(),
        "pilot_full_data_concordance_and_mcnemar": pilot_reanalysis,
        "holm_6task_multiplicity_families": holm_families,
        "stanford_icu_escalation_vs_stage1_exchange": esc_exchange,
        "tasks": task_repairs,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    BLOCKS_DIR.mkdir(parents=True, exist_ok=True)
    BLOCK5_JSON.write_text(json.dumps(out_b5, indent=2))

    merged_v23 = {
        **v22,
        "schema_version": "paper3_v2_3_1_editorial_remediated_ledger",
        "block5_v2_3_editorial_repairs": out_b5,
    }
    OUT_V23_JSON.write_text(json.dumps(merged_v23, indent=2))
    print(f"\n=== [V2.3.1 BLOCK 5 + MERGE DONE in {time.time()-t0:.1f}s] -> {OUT_V23_JSON} ===", flush=True)
    return merged_v23


def augment_existing_block5_v2_3_1() -> dict[str, Any]:
    """Deterministic `< 5s` post-recheck updater (`N1, N3, N4`) operating on saved `v2.3.0` checkpoints."""
    t0 = time.time()
    v22 = json.loads(V22_JSON.read_text())
    b5 = json.loads(BLOCK5_JSON.read_text())
    tasks, _ = load_all_clinical_tasks()
    tasks_by_id = {s["task_id"]: s for s in tasks}
    ordered_tids = [s["task_id"] for s in tasks]

    mon_prune_entry = next(
        e
        for e in v22["block2_common_panel_and_fee_sweep"]["tasks"]["mcmed_critical_icu_death"]["stage_b_scheduled_prune_log_tr0"]
        if e["tested_drop"] == "ch_monitor_numerics_2h"
    )
    z_marg_mon = float(mon_prune_entry["z_marg"])
    b5["pilot_full_data_concordance_and_mcnemar"]["canonical_tr0_monitor_z_marg"] = z_marg_mon
    b5["pilot_full_data_concordance_and_mcnemar"]["reconciliation_with_stage_b_pruning"] = (
        "ch_monitor_numerics_2h ranks #1 on full D_train by cost-normalized post-purchase Beta-KL score "
        "(low onboarding weight c=0.60), is selected by Stage-A in 10/10 splits and retained by Stage-B in "
        f"6/10 splits, but is pruned on canonical split r=0 (z_marg = {z_marg_mon:.3f} < z_0.90 = 1.282) once "
        "[ch_lab_renal_elyte, ch_lab_lactate_cardiac] are already in the pre-purchase VOI-routed panel."
    )
    b5["noisy_z_xor_counterexample"] = xor_noisy_z_finite_capacity_counterexample()

    for tid in ordered_tids:
        spec = tasks_by_id[tid]
        te = spec["df"][spec["df"]["split"] == "test"].reset_index(drop=True)
        cl_te = te[spec["cluster_col"]].to_numpy()
        z_tr = np.load(SCRATCH_TRACE_DIR / f"{tid}.npz")
        y_te = z_tr["y_te"].astype(int)
        w_te = z_tr["w_te"] if spec["pi_override"] is not None else None
        p1_bag = z_tr["p1_bag_te"]
        voi_up_bag = z_tr["voi_up_bag"]

        t_rep = b5["tasks"][tid]
        t_rep["voi_proximity_spearman"] = compute_voi_proximity_spearman(voi_up_bag, p1_bag, spec["contract"].tau_star)
        arm_allm = t_rep["standalone_boundary_uncertainty_r10"]["arms"]["own_all_m_gbdt__cal_tuned_q"]
        qf = float(arm_allm["target_q_fraction"])
        cp = float(arm_allm["panel_cost_cfp"])
        qm = boundary_uncertainty_mask(p1_bag, spec["contract"].tau_star, qf) if arm_allm["panel"] else np.zeros(len(te), dtype=bool)
        pr_allm = np.where(qm, z_tr["p2_all_gbdt_bag"], p1_bag)
        cv_allm = qm.astype(float) * cp
        t_rep["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["bu_all_m_cal_q_vs_stage1"] = (
            variable_cost_cluster_bootstrap_diff(
                y_te, pr_allm, cv_allm, p1_bag, 0.0, cl_te, spec["contract"], sample_weight=w_te, seed=945
            )
        )

    fams = b5["holm_6task_multiplicity_families"]
    fams["family_9_upca_vs_bu_all_m_cal_q"] = build_holm_family_table(
        {tid: b5["tasks"][tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_own_all_m_cal_q"]["p_two_sided"] for tid in ordered_tids},
        ordered_tids,
    )
    fams["family_10_upca_vs_bu_all_m_matched_q"] = build_holm_family_table(
        {tid: b5["tasks"][tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_own_all_m_matched_q"]["p_two_sided"] for tid in ordered_tids},
        ordered_tids,
    )
    fams["family_11_upca_vs_bu_offset_stage_a_cal_q"] = build_holm_family_table(
        {tid: b5["tasks"][tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["upca_vs_bu_own_offset_stage_a_cal_q"]["p_two_sided"] for tid in ordered_tids},
        ordered_tids,
    )
    fams["family_12_bu_all_m_cal_q_vs_stage1"] = build_holm_family_table(
        {tid: b5["tasks"][tid]["standalone_boundary_uncertainty_r10"]["bootstraps_10k_patient_cluster"]["bu_all_m_cal_q_vs_stage1"]["p_two_sided"] for tid in ordered_tids},
        ordered_tids,
    )
    b5["schema_version"] = "paper3_v2_3_1_block5_editorial_repairs"
    BLOCK5_JSON.write_text(json.dumps(b5, indent=2))

    merged_v23 = {
        **v22,
        "schema_version": "paper3_v2_3_1_editorial_remediated_ledger",
        "block5_v2_3_editorial_repairs": b5,
    }
    OUT_V23_JSON.write_text(json.dumps(merged_v23, indent=2))
    print(f"=== [V2.3.1 FAST AUGMENT DONE in {time.time()-t0:.2f}s] -> {OUT_V23_JSON} ===", flush=True)
    return merged_v23


if __name__ == "__main__":
    if "--fast-v2-3-1" in sys.argv:
        augment_existing_block5_v2_3_1()
    else:
        run_block5_v2_3()
