"""Paper 3 (`DecisionAwareAcquisition` v2.3.0) Editorial & Methodological Repair Primitives.

Implements deterministic, unit-tested helpers closing findings F1-F10 from the
December 2026 pre-submission editorial review:
  - F1: Extended `0.0x-3.0x` query-cost multiplier sweeps with `q(m)` re-optimized at each
        multiplier, exact break-even fee multipliers (`m_BE` vs. `Full 100% All-M` and
        upper `m_max` vs. `Stage-1`), and 2026 CMS CLFS dollar/turnaround-time reference ledger.
  - F2: Explicit 6-task Holm step-down multiplicity families across primary comparators.
  - F3: Standalone `Boundary Uncertainty` (`|p_1 - tau*|`) evaluated on its *own* Stage-A panels
        (`Global-CMI + GBDT`, `Unscreened Stage-A Offset`, and `All-M + GBDT`) with query rate
        `q*_cal` tuned strictly on disjoint `D_cal` (zero access to UPCA's panel or VOI router)
        as well as matched-`q` (`q = q_UPCA`) to separate panel screening from routing.
  - F4: Per-channel physical availability ledger (`overall`, `Q=1` vs. `Q=0`, ordered vs.
        unordered outcome prevalence), held-out availability-complete subcohort evaluations,
        full `R=10` indicator-free (`include_missing_indicators=False`) complete-availability
        refits, and realistic availability-constrained EHR retrieval (`Bingham & Arussy, 2026`).
  - F5: Explicit `Escalation-Only VOI` vs. `Stage-1` false-alert-per-extra-TP exchange ledger.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, spearmanr

from collision_zone.three_predicates import (
    ChannelDef,
    ClinicalContract,
    holm_adjust,
    log_likelihood_score,
    schervish_collision_proper_score,
)
from decision_aware_acq.upca_v2_2_repairs import (
    ChannelCostSchedule,
    boundary_uncertainty_mask,
    variable_cost_cluster_bootstrap_diff,
    variable_cost_nb_per_1k,
)


def tune_boundary_uncertainty_q_on_cal(
    y_cal: np.ndarray,
    p1_cal: np.ndarray,
    p2_cal: np.ndarray,
    panel_cost_cfp: float,
    contract: ClinicalContract,
    *,
    sample_weight_cal: np.ndarray | None = None,
    q_grid: np.ndarray | None = None,
) -> dict[str, float]:
    """Select query fraction `q*_cal` in `[0, 1]` on disjoint `D_cal` maximizing calibration NB."""
    if panel_cost_cfp <= 0.0 and np.allclose(p1_cal, p2_cal):
        nb0 = variable_cost_nb_per_1k(y_cal, p1_cal, 0.0, contract, sample_weight=sample_weight_cal)
        return {"q_star_cal": 0.0, "nb_cal_at_q_star": round(nb0, 4), "nb_cal_stage1": round(nb0, 4)}

    grid = np.linspace(0.0, 1.0, 51) if q_grid is None else np.asarray(q_grid, dtype=float)
    best_q = 0.0
    nb_s1 = variable_cost_nb_per_1k(y_cal, p1_cal, 0.0, contract, sample_weight=sample_weight_cal)
    best_nb = nb_s1
    for q_cand in grid:
        qf = float(np.clip(q_cand, 0.0, 1.0))
        q_mask = boundary_uncertainty_mask(p1_cal, contract.tau_star, qf)
        p_rt = np.where(q_mask, p2_cal, p1_cal)
        c_vec = q_mask.astype(float) * float(panel_cost_cfp)
        nb_q = variable_cost_nb_per_1k(y_cal, p_rt, c_vec, contract, sample_weight=sample_weight_cal)
        if nb_q > best_nb + 1e-12:
            best_nb = nb_q
            best_q = qf
    return {
        "q_star_cal": round(best_q, 4),
        "nb_cal_at_q_star": round(best_nb, 4),
        "nb_cal_stage1": round(nb_s1, 4),
    }


def compute_break_even_fee_multipliers(
    y_te: np.ndarray,
    p1_te: np.ndarray,
    p2_upca_te: np.ndarray,
    voi_upca_te: np.ndarray,
    p2_full_all_te: np.ndarray,
    upca_panel_ids: list[str],
    all_panel_ids: list[str],
    sched: ChannelCostSchedule,
    contract: ClinicalContract,
    *,
    sample_weight: np.ndarray | None = None,
    max_mult: float = 5.0,
    n_steps: int = 5001,
) -> dict[str, Any]:
    """Compute exact re-optimized and fixed-`q` break-even fee multipliers across `[0, max_mult]`."""
    n = y_te.size
    mults = np.linspace(0.0, float(max_mult), int(n_steps))
    nb_s1 = variable_cost_nb_per_1k(y_te, p1_te, 0.0, contract, sample_weight=sample_weight)

    c_up_1x = sched.panel_cost_cfp(upca_panel_ids)
    c_all_1x = sched.panel_cost_cfp(all_panel_ids)
    q_1x = (voi_upca_te > c_up_1x) if upca_panel_ids else np.zeros(n, dtype=bool)
    p_rt_1x = np.where(q_1x, p2_upca_te, p1_te)
    pre_fee_up_1x = variable_cost_nb_per_1k(y_te, p_rt_1x, 0.0, contract, sample_weight=sample_weight)
    pre_fee_all_1x = variable_cost_nb_per_1k(y_te, p2_full_all_te, 0.0, contract, sample_weight=sample_weight)
    qr_1x = (
        float(np.mean(q_1x))
        if sample_weight is None
        else float(np.sum(sample_weight * q_1x) / max(1e-12, float(np.sum(sample_weight))))
    )
    fee_saving_1x = 1000.0 * (c_all_1x - qr_1x * c_up_1x) / contract.cost_fn
    pre_fee_loss_1x = pre_fee_all_1x - pre_fee_up_1x
    if pre_fee_loss_1x <= 0.0:
        fixed_q_be = 0.0
    elif fee_saving_1x > 1e-12:
        fixed_q_be = float(pre_fee_loss_1x / fee_saving_1x)
    else:
        fixed_q_be = float("inf")

    diffs_vs_all = np.empty_like(mults)
    diffs_vs_s1 = np.empty_like(mults)
    q_rates = np.empty_like(mults)

    for idx, m in enumerate(mults):
        cp_up = float(m) * c_up_1x
        cp_all = float(m) * c_all_1x
        qm = (voi_upca_te > cp_up) if upca_panel_ids else np.zeros(n, dtype=bool)
        prm = np.where(qm, p2_upca_te, p1_te)
        nb_up = variable_cost_nb_per_1k(y_te, prm, qm.astype(float) * cp_up, contract, sample_weight=sample_weight)
        nb_all = variable_cost_nb_per_1k(
            y_te, p2_full_all_te, np.full(n, cp_all, dtype=float), contract, sample_weight=sample_weight
        )
        diffs_vs_all[idx] = nb_up - nb_all
        diffs_vs_s1[idx] = nb_up - nb_s1
        q_rates[idx] = (
            float(np.mean(qm))
            if sample_weight is None
            else float(np.sum(sample_weight * qm) / max(1e-12, float(np.sum(sample_weight))))
        )

    # First crossing (`UPCA >= Full-All`) and sustained crossing (`UPCA >= Full-All` for all m >= m*)
    ge_mask = diffs_vs_all >= -1e-9
    first_be = float(mults[int(np.argmax(ge_mask))]) if np.any(ge_mask) else None
    sustained_idx = None
    for i in range(len(mults)):
        if np.all(ge_mask[i:]):
            sustained_idx = i
            break
    sustained_be = float(mults[sustained_idx]) if sustained_idx is not None else None

    # Upper break-even vs Stage-1 (`UPCA > Stage-1 + 1e-6`)
    pos_s1 = np.flatnonzero(diffs_vs_s1 > 1e-6)
    max_s1_be = float(mults[int(pos_s1[-1])]) if pos_s1.size > 0 else 0.0

    return {
        "pre_fee_nb_upca_at_1x": round(pre_fee_up_1x, 4),
        "pre_fee_nb_full_all_at_1x": round(pre_fee_all_1x, 4),
        "pre_fee_delta_upca_minus_full_all_at_1x": round(pre_fee_up_1x - pre_fee_all_1x, 4),
        "fee_saving_upca_vs_full_all_at_1x": round(fee_saving_1x, 4),
        "fixed_q_break_even_multiplier_vs_full_all": round(fixed_q_be, 4) if np.isfinite(fixed_q_be) else None,
        "reoptimized_q_first_break_even_multiplier_vs_full_all": round(first_be, 4) if first_be is not None else None,
        "reoptimized_q_sustained_break_even_multiplier_vs_full_all": (
            round(sustained_be, 4) if sustained_be is not None else None
        ),
        "reoptimized_q_at_sustained_break_even": (
            round(float(q_rates[sustained_idx]), 4) if sustained_idx is not None else None
        ),
        "delta_vs_full_all_at_0x_zero_fee": round(float(diffs_vs_all[0]), 4),
        "query_rate_at_0x_zero_fee": round(float(q_rates[0]), 4),
        "upper_break_even_multiplier_vs_stage1": (
            f">{max_mult:.1f}x" if max_s1_be >= max_mult - 1e-3 else round(max_s1_be, 3)
        ),
    }


def channel_physical_presence_masks(df: pd.DataFrame, ch: ChannelDef) -> tuple[np.ndarray, np.ndarray]:
    """Return `(any_present, all_present)` boolean masks for physical availability of channel `ch`."""
    cid = ch.channel_id
    cols = list(ch.columns)
    if cid == "ch_cdw_prior_pmh" and "has_prior_cdw_pmh" in df.columns:
        m = df["has_prior_cdw_pmh"].to_numpy(dtype=float) > 0.5
        return m, m
    if cid == "ch_cdw_prior_meds" and "has_prior_cdw_meds" in df.columns:
        m = df["has_prior_cdw_meds"].to_numpy(dtype=float) > 0.5
        return m, m
    if cid == "ch_rads_2h":
        m = (df[cols].fillna(0.0).to_numpy(dtype=float) != 0.0).any(axis=1)
        return m, m
    notna_mat = df[cols].notna().to_numpy(dtype=bool)
    return notna_mat.any(axis=1), notna_mat.all(axis=1)


def audit_cohort_channel_availability(
    df_te: pd.DataFrame,
    y_te: np.ndarray,
    channels: list[ChannelDef],
    q_upca: np.ndarray,
) -> list[dict[str, Any]]:
    """Audit physical channel availability overall, stratified by `Q=1` vs `Q=0`, and outcome association."""
    q_bool = np.asarray(q_upca, dtype=bool)
    yv = np.asarray(y_te, dtype=int)
    rows: list[dict[str, Any]] = []
    for ch in channels:
        any_p, all_p = channel_physical_presence_masks(df_te, ch)
        ov_any = float(np.mean(any_p))
        ov_all = float(np.mean(all_p))
        q1_any = float(np.mean(any_p[q_bool])) if np.any(q_bool) else None
        q0_any = float(np.mean(any_p[~q_bool])) if np.any(~q_bool) else None

        if np.any(q_bool) and np.any(~q_bool) and (0 < int(np.sum(any_p)) < len(any_p)):
            a11 = int(np.sum(q_bool & any_p))
            a10 = int(np.sum(q_bool & (~any_p)))
            a01 = int(np.sum((~q_bool) & any_p))
            a00 = int(np.sum((~q_bool) & (~any_p)))
            odds_q, p_fish = fisher_exact([[a11, a10], [a01, a00]])
            or_val: float | None = round(float(odds_q), 3) if np.isfinite(odds_q) else None
            p_val: float | None = round(float(p_fish), 6)
        else:
            or_val, p_val = None, None

        ev_pres = float(np.mean(yv[any_p])) if np.any(any_p) else None
        ev_abs = float(np.mean(yv[~any_p])) if np.any(~any_p) else None
        rows.append(
            {
                "channel_id": ch.channel_id,
                "n_columns": len(ch.columns),
                "cost_weight": ch.cost,
                "overall_any_present_pct": round(100.0 * ov_any, 2),
                "overall_all_present_pct": round(100.0 * ov_all, 2),
                "queried_q1_present_pct": round(100.0 * q1_any, 2) if q1_any is not None else None,
                "skipped_q0_present_pct": round(100.0 * q0_any, 2) if q0_any is not None else None,
                "routing_vs_availability_or": or_val,
                "routing_vs_availability_fisher_p": p_val,
                "event_prev_when_present_pct": round(100.0 * ev_pres, 2) if ev_pres is not None else None,
                "event_prev_when_absent_pct": round(100.0 * ev_abs, 2) if ev_abs is not None else None,
            }
        )
    return rows


def compute_escalation_exchange_summary(
    y_te: np.ndarray,
    p1_te: np.ndarray,
    p2_te: np.ndarray,
    voi_te: np.ndarray,
    panel_cost_cfp: float,
    clusters_te: np.ndarray,
    tau: float,
) -> dict[str, Any]:
    """Quantify `Escalation-Only VOI` vs. `Stage-1` extra TPs, extra FPs, and NB exchange rate."""
    c_fn = (1.0 - float(tau)) / float(tau)
    ck = ClinicalContract(1.0, c_fn, 0.25, panel_cost_cfp)
    q_esc = (voi_te > panel_cost_cfp) & (p1_te < tau)
    p_esc = np.where(q_esc, p2_te, p1_te)
    c_esc = q_esc.astype(float) * panel_cost_cfp

    act_s1 = p1_te >= tau
    act_esc = p_esc >= tau
    tp_s1 = int(np.sum(act_s1 & (y_te == 1)))
    fp_s1 = int(np.sum(act_s1 & (y_te == 0)))
    tp_esc = int(np.sum(act_esc & (y_te == 1)))
    fp_esc = int(np.sum(act_esc & (y_te == 0)))
    extra_tp = tp_esc - tp_s1
    extra_fp = fp_esc - fp_s1
    fp_per_extra_tp = float(extra_fp) / float(extra_tp) if extra_tp > 0 else float("inf")

    nb_s1 = variable_cost_nb_per_1k(y_te, p1_te, 0.0, ck)
    nb_esc = variable_cost_nb_per_1k(y_te, p_esc, c_esc, ck)
    boot = variable_cost_cluster_bootstrap_diff(
        y_te, p_esc, c_esc, p1_te, 0.0, clusters_te, ck, seed=770 + round(tau * 1000)
    )
    return {
        "tau": tau,
        "indifference_fp_per_tp": round(c_fn, 2),
        "tp_stage1": tp_s1,
        "tp_escalation_only": tp_esc,
        "extra_tp_caught": extra_tp,
        "fp_stage1": fp_s1,
        "fp_escalation_only": fp_esc,
        "extra_fp_incurred": extra_fp,
        "realized_fp_per_extra_tp": round(fp_per_extra_tp, 2) if np.isfinite(fp_per_extra_tp) else None,
        "nb_stage1": round(nb_s1, 3),
        "nb_escalation_only": round(nb_esc, 3),
        "boot_escalation_minus_stage1": boot,
    }


def exact_mcnemar_from_discordant(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value without floating rounding to zero."""
    tot = int(n10) + int(n01)
    if tot <= 0:
        return 1.0
    return float(binomtest(int(n10), tot, 0.5, alternative="two-sided").pvalue)


def build_holm_family_table(raw_p_by_task: dict[str, float], ordered_task_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Apply Holm (1979) step-down multiplicity adjustment across the 6 clinical tasks."""
    raw_list = [float(raw_p_by_task[tid]) for tid in ordered_task_ids]
    adj_list = holm_adjust(raw_list)
    return {
        tid: {
            "p_raw": round(raw_list[i], 5),
            "p_holm_6task": round(float(adj_list[i]), 5),
            "survives_alpha_005": bool(float(adj_list[i]) < 0.05),
        }
        for i, tid in enumerate(ordered_task_ids)
    }


def compute_voi_proximity_spearman(
    voi_te: np.ndarray,
    p1_te: np.ndarray,
    tau_star: float,
) -> dict[str, Any]:
    """Compute Spearman rank correlation between `d_i = VOI_i` and `-|p_{1,i} - tau*|` (`v2.3.1` N4)."""
    v = np.asarray(voi_te, dtype=float)
    p1 = np.asarray(p1_te, dtype=float)
    prox = -np.abs(p1 - float(tau_star))
    if v.size == 0 or float(np.std(v)) <= 1e-15:
        return {
            "n_eval": int(v.size),
            "tau_star": round(float(tau_star), 4),
            "constant_zero_voi": True,
            "spearman_rho": None,
            "p_two_sided": None,
            "pct_positive_voi": 0.0,
            "spearman_rho_among_positive_voi": None,
        }
    rho_all, p_all = spearmanr(v, prox)
    pos = v > 0.0
    if int(np.sum(pos)) >= 3 and float(np.std(v[pos])) > 1e-15:
        rho_pos, _ = spearmanr(v[pos], prox[pos])
        rho_pos_out: float | None = round(float(rho_pos), 4)
    else:
        rho_pos_out = None
    return {
        "n_eval": int(v.size),
        "tau_star": round(float(tau_star), 4),
        "constant_zero_voi": False,
        "spearman_rho": round(float(rho_all), 4),
        "p_two_sided": float(p_all),
        "pct_positive_voi": round(100.0 * float(np.mean(pos)), 2),
        "spearman_rho_among_positive_voi": rho_pos_out,
    }


def xor_noisy_z_finite_capacity_counterexample(
    n_samples: int = 2400,
    seed: int = 13,
    noise_sd: float = 0.35,
    tau_star: float = 0.25,
    kappa: float = 12.0,
) -> dict[str, float]:
    """Non-trivial noisy-`Z` finite-capacity `XOR` counterexample (`v2.3.1` N3c).

    Generates `X1, X2 ~ iid Bern(0.5)`, `Y | (X1, X2) ~ Bern(0.10 + 0.70*(X1 xor X2))`, and
    `Z = (X1 xor X2) + eps_Z` with `eps_Z ~ N(0, noise_sd^2)` independent of `(X1, X2, Y)`.
    Thus `Z != Y` (`P(Z == Y) == 0`) and `Z perp Y | (X1, X2)` (`I(Y; Z | X1, X2) == 0` identically),
    yet depth-1 GBDT stumps gain strictly positive held-out Schervish/log-loss score from `Z`
    whereas depth-2 GBDT trees (which can represent `X1 xor X2` directly) do not.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 2, size=n_samples)
    x2 = rng.integers(0, 2, size=n_samples)
    parity = x1 ^ x2
    p_true = np.where(parity == 1, 0.80, 0.10)
    y = rng.binomial(1, p_true).astype(int)
    z_noisy = parity.astype(float) + rng.normal(0.0, float(noise_sd), size=n_samples)

    half = n_samples // 2
    xb_tr, xb_te = np.column_stack([x1[:half], x2[:half]]), np.column_stack([x1[half:], x2[half:]])
    xz_tr = np.column_stack([xb_tr, z_noisy[:half]])
    xz_te = np.column_stack([xb_te, z_noisy[half:]])
    y_tr, y_te = y[:half], y[half:]

    stump_b = lgb.LGBMClassifier(
        n_estimators=40, max_depth=1, num_leaves=2, learning_rate=0.1, random_state=seed, verbose=-1
    ).fit(xb_tr, y_tr)
    stump_z = lgb.LGBMClassifier(
        n_estimators=40, max_depth=1, num_leaves=2, learning_rate=0.1, random_state=seed, verbose=-1
    ).fit(xz_tr, y_tr)
    pb_d1 = np.clip(stump_b.predict_proba(xb_te)[:, 1], 1e-6, 1.0 - 1e-6)
    pz_d1 = np.clip(stump_z.predict_proba(xz_te)[:, 1], 1e-6, 1.0 - 1e-6)
    cz_d1 = float(
        np.mean(
            schervish_collision_proper_score(y_te, pz_d1, tau_star, kappa=kappa)
            - schervish_collision_proper_score(y_te, pb_d1, tau_star, kappa=kappa)
        )
    )
    ll_d1 = float(np.mean(log_likelihood_score(y_te, pz_d1) - log_likelihood_score(y_te, pb_d1)))

    tree_b = lgb.LGBMClassifier(
        n_estimators=40, max_depth=2, num_leaves=4, learning_rate=0.1, random_state=seed, verbose=-1
    ).fit(xb_tr, y_tr)
    tree_z = lgb.LGBMClassifier(
        n_estimators=40, max_depth=2, num_leaves=4, learning_rate=0.1, random_state=seed, verbose=-1
    ).fit(xz_tr, y_tr)
    pb_d2 = np.clip(tree_b.predict_proba(xb_te)[:, 1], 1e-6, 1.0 - 1e-6)
    pz_d2 = np.clip(tree_z.predict_proba(xz_te)[:, 1], 1e-6, 1.0 - 1e-6)
    cz_d2 = float(
        np.mean(
            schervish_collision_proper_score(y_te, pz_d2, tau_star, kappa=kappa)
            - schervish_collision_proper_score(y_te, pb_d2, tau_star, kappa=kappa)
        )
    )
    ll_d2 = float(np.mean(log_likelihood_score(y_te, pz_d2) - log_likelihood_score(y_te, pb_d2)))

    return {
        "noise_sd": float(noise_sd),
        "stump_d1_cz_score_gain": round(cz_d1, 5),
        "stump_d1_logloss_gain": round(ll_d1, 5),
        "tree_d2_cz_score_gain": round(cz_d2, 5),
        "tree_d2_logloss_gain": round(ll_d2, 5),
    }
