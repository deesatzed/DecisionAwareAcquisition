"""Unit tests for Paper 3 v2.3.0 editorial remediation primitives and deterministic ledger verifier."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from verify_paper3_v2_3_tables import verify_all_paper3_v2_3_ledgers

from collision_zone.three_predicates import ChannelDef, ClinicalContract
from decision_aware_acq.upca_v2_2_repairs import ChannelCostSchedule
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


def test_tune_boundary_uncertainty_q_on_cal_behavior() -> None:
    ck = ClinicalContract(cost_fp=1.0, cost_fn=19.0, target_precision=0.25, per_instance_query_cost=0.030)
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p1 = np.array([0.048, 0.049, 0.052, 0.051, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005])
    p2 = np.array([0.35, 0.30, 0.01, 0.01, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005])
    # Near-threshold cases (40% of sample) strongly benefit; high cost makes 100% worse than ~40%
    out = tune_boundary_uncertainty_q_on_cal(y, p1, p2, panel_cost_cfp=0.10, contract=ck)
    assert 0.20 <= out["q_star_cal"] <= 0.60
    assert out["nb_cal_at_q_star"] > out["nb_cal_stage1"]
    # Prohibitive fee (> C_FN = 19.0) forces q*_cal == 0.0
    out_high = tune_boundary_uncertainty_q_on_cal(y, p1, p2, panel_cost_cfp=25.0, contract=ck)
    assert out_high["q_star_cal"] == 0.0


def test_compute_break_even_fee_multipliers_crossing() -> None:
    ck = ClinicalContract(cost_fp=1.0, cost_fn=19.0, target_precision=0.25, per_instance_query_cost=0.120)
    sched = ChannelCostSchedule(
        base_c_query=0.120,
        reference_bundle_weight=1.0,
        channel_weights={"ch_a": 0.4, "ch_b": 2.0},
        overhead_share=0.25,
    )
    rng = np.random.default_rng(7)
    n = 400
    y = rng.binomial(1, 0.05, size=n)
    p1 = np.clip(0.04 + 0.02 * rng.normal(size=n), 0.002, 0.5)
    p2_up = np.clip(p1 + 0.08 * (y - 0.05), 0.002, 0.8)
    # Full-all slightly better pre-fee (+1 extra TP), much more expensive per encounter
    p2_all = p2_up.copy()
    pos_idx = np.flatnonzero((y == 1) & (p2_up < 0.05))
    if pos_idx.size > 0:
        p2_all[pos_idx[0]] = 0.08
    voi = np.where(np.abs(p1 - 0.05) < 0.015, 0.20, 0.001)
    be = compute_break_even_fee_multipliers(
        y, p1, p2_up, voi, p2_all, ["ch_a"], ["ch_a", "ch_b"], sched, ck, max_mult=3.0, n_steps=601
    )
    assert be["reoptimized_q_sustained_break_even_multiplier_vs_full_all"] is not None
    assert 0.0 < float(be["reoptimized_q_sustained_break_even_multiplier_vs_full_all"]) <= 3.0


def test_channel_availability_and_escalation_exchange() -> None:
    df = pd.DataFrame(
        {
            "lab_a": [1.2, np.nan, 3.4, np.nan, 2.1],
            "lab_b": [0.5, np.nan, np.nan, np.nan, 1.0],
            "has_prior_cdw_pmh": [1, 0, 1, 1, 0],
            "cdw_pmh_00": [1, 0, 0, 1, 0],
        }
    )
    ch_lab = ChannelDef("ch_lab_test", ("lab_a", "lab_b"), 0.80)
    ch_pmh = ChannelDef("ch_cdw_prior_pmh", ("cdw_pmh_00",), 0.40)
    any_l, all_l = channel_physical_presence_masks(df, ch_lab)
    assert any_l.tolist() == [True, False, True, False, True]
    assert all_l.tolist() == [True, False, False, False, True]
    rows = audit_cohort_channel_availability(
        df, np.array([1, 0, 1, 0, 0]), [ch_lab, ch_pmh], np.array([True, False, True, False, False])
    )
    assert rows[0]["overall_any_present_pct"] == 60.0
    assert rows[0]["overall_all_present_pct"] == 40.0
    assert rows[1]["overall_any_present_pct"] == 60.0

    ex = compute_escalation_exchange_summary(
        y_te=np.array([1, 1, 0, 0, 0, 0]),
        p1_te=np.array([0.08, 0.03, 0.04, 0.04, 0.01, 0.01]),
        p2_te=np.array([0.02, 0.12, 0.09, 0.08, 0.01, 0.01]),
        voi_te=np.array([0.05, 0.05, 0.05, 0.05, 0.0, 0.0]),
        panel_cost_cfp=0.02,
        clusters_te=np.arange(6),
        tau=0.05,
    )
    # Stage-1 positive at index 0 is NOT de-escalated under Escalation-Only; index 1 is rescued (+1 TP, +2 FP)
    assert ex["tp_stage1"] == 1 and ex["tp_escalation_only"] == 2
    assert ex["extra_tp_caught"] == 1 and ex["extra_fp_incurred"] == 2
    assert ex["realized_fp_per_extra_tp"] == 2.0


def test_holm_family_and_exact_mcnemar() -> None:
    fam = build_holm_family_table(
        {"t1": 0.758, "t2": 0.0008, "t3": 0.064, "t4": 0.137, "t5": 0.0182, "t6": 1.0},
        ["t1", "t2", "t3", "t4", "t5", "t6"],
    )
    assert abs(fam["t2"]["p_holm_6task"] - 0.0048) < 1e-5 and fam["t2"]["survives_alpha_005"] is True
    assert abs(fam["t5"]["p_holm_6task"] - 0.0910) < 1e-5 and fam["t5"]["survives_alpha_005"] is False
    p_mc = exact_mcnemar_from_discordant(85, 17)
    assert 4.0e-12 < p_mc < 5.5e-12


def test_voi_proximity_spearman_and_noisy_z_xor() -> None:
    p1 = np.linspace(0.01, 0.25, 200)
    voi = np.exp(-30.0 * np.abs(p1 - 0.05))
    sp = compute_voi_proximity_spearman(voi, p1, tau_star=0.05)
    assert sp["constant_zero_voi"] is False
    assert sp["spearman_rho"] is not None and float(sp["spearman_rho"]) > 0.99
    sp_zero = compute_voi_proximity_spearman(np.zeros(50), np.linspace(0.01, 0.2, 50), tau_star=0.05)
    assert sp_zero["constant_zero_voi"] is True and sp_zero["spearman_rho"] is None

    xor_nz = xor_noisy_z_finite_capacity_counterexample(n_samples=2000, seed=13, noise_sd=0.35)
    assert xor_nz["stump_d1_cz_score_gain"] > 0.04
    assert xor_nz["stump_d1_logloss_gain"] > 0.15
    assert xor_nz["tree_d2_cz_score_gain"] <= 0.01


def test_paper3_v2_3_deterministic_ledger_verifier() -> None:
    res_json = REPO_ROOT / "results" / "paper3_v2_3_remediation_results.json"
    if not res_json.exists():
        pytest.skip("paper3_v2_3_remediation_results.json not yet generated.")
    t0 = time.perf_counter()
    summary = verify_all_paper3_v2_3_ledgers(res_json)
    elapsed = time.perf_counter() - t0
    assert summary["status"] == "PASS"
    assert summary["checks_verified"] >= 450
    assert elapsed < 1.5
