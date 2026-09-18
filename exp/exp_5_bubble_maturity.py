"""
Experiment 5 – Fundamental Price and Bubble Construction Across Maturity Structures.

Three model classes are analysed to illustrate how the bubble β_t = Ŝ_t − S_t^*
and its martingale-type properties depend on the maturity structure.

Model A – Bounded maturity (G-supermartingale)
    Two-period non-recombining tree (τ = T = 2).
    Terminal payoff X_τ = 1 (fixed, below market prices).
    θ ∈ [0.4, 0.6] at each node.
    β_t designed to satisfy: β_t ≥ sup_Q E_Q[β_{t+1} | F_t].

Model B – Unbounded maturity (infi-supermartingale, fiat money)
    Infinite horizon, T_max = 15 steps shown.
    Ŝ_t = 1/P_t, S_t^* = 0, β_t = Ŝ_t.
    inf_Q E_Q[β_{t+1} | F_t] = β_t / z_upper ≤ β_t  (z_upper = 1.2 ≥ 1).

Model C – Mixed maturity (P(τ = ∞) > 0, infi-SM but not G-SM)
    One-step, two states.
    ω_1: τ = 1, X_τ = 1  (finite liquidation)
    ω_2: τ = ∞, S^* = 0 (no liquidation)
    θ ∈ [0.2, 0.8].
    inf_Q E_Q[β_1] ≤ β_0  but  sup_Q E_Q[β_1] > β_0.
"""

import os
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Helper: one-step conditional sup/inf over an interval family
# ---------------------------------------------------------------------------

def _sup_E(beta_next: list[float], theta_lo: float, theta_hi: float) -> float:
    """sup_{theta in [theta_lo, theta_hi]} [beta_next[0]*theta + beta_next[1]*(1-theta)]."""
    e_lo = beta_next[0] * theta_lo + beta_next[1] * (1 - theta_lo)
    e_hi = beta_next[0] * theta_hi + beta_next[1] * (1 - theta_hi)
    return max(e_lo, e_hi)


def _inf_E(beta_next: list[float], theta_lo: float, theta_hi: float) -> float:
    """inf_{theta in [theta_lo, theta_hi]} [beta_next[0]*theta + beta_next[1]*(1-theta)]."""
    e_lo = beta_next[0] * theta_lo + beta_next[1] * (1 - theta_lo)
    e_hi = beta_next[0] * theta_hi + beta_next[1] * (1 - theta_hi)
    return min(e_lo, e_hi)


# ===========================================================================
# Model A – Bounded Maturity (G-Supermartingale)
# ===========================================================================

def _run_model_A() -> dict:
    """
    Two-period non-recombining tree, deterministic τ = T = 2.

    Tree structure (0: root → 1: {up, down} → 2: {uu, ud, du, dd})

    Terminal payoff:  X_τ = 1 in ALL states.
    θ ∈ [0.4, 0.6] at each node.

    Fundamental price via backward induction:
        S_2^*(any) = 1
        S_1^*(up)  = sup_θ E_Q[X_τ | up]  = 1   (X_τ constant)
        S_1^*(dn)  = 1
        S_0^*      = 1

    Bubble components (chosen to satisfy G-SM by construction):
        β_0          = 1.0
        β_1(up)      = 0.7,  β_1(down) = 0.5
        β_2(uu/ud)  = 0.3 / 0.2,  β_2(du/dd) = 0.2 / 0.1

    Market prices:  Ŝ_t = S_t^* + β_t
    """
    theta_lo, theta_hi = 0.4, 0.6
    X_tau = 1.0

    # --- Fundamental price (backward induction) ---
    S2_star = {"uu": X_tau, "ud": X_tau, "du": X_tau, "dd": X_tau}
    S1_star_up   = _sup_E([S2_star["uu"], S2_star["ud"]], theta_lo, theta_hi)
    S1_star_down = _sup_E([S2_star["du"], S2_star["dd"]], theta_lo, theta_hi)
    S0_star      = _sup_E([S1_star_up, S1_star_down],     theta_lo, theta_hi)

    # --- Bubble components ---
    beta0      = 1.0
    beta1_up   = 0.7
    beta1_down = 0.5
    beta2      = {"uu": 0.3, "ud": 0.2, "du": 0.2, "dd": 0.1}

    # --- Market prices ---
    hatS0         = S0_star      + beta0
    hatS1_up      = S1_star_up   + beta1_up
    hatS1_down    = S1_star_down + beta1_down
    hatS2         = {k: S2_star[k] + beta2[k] for k in beta2}

    # --- G-SM residuals ---
    sup_exp_t0 = _sup_E([beta1_up, beta1_down], theta_lo, theta_hi)
    R0_G       = beta0      - sup_exp_t0

    sup_exp_t1_up   = _sup_E([beta2["uu"], beta2["ud"]], theta_lo, theta_hi)
    sup_exp_t1_down = _sup_E([beta2["du"], beta2["dd"]], theta_lo, theta_hi)
    R1_G_up         = beta1_up   - sup_exp_t1_up
    R1_G_down       = beta1_down - sup_exp_t1_down

    # --- Verification ---
    g_sm_holds    = all(r >= -1e-12 for r in [R0_G, R1_G_up, R1_G_down])
    all_beta_nonneg = all(b >= -1e-12 for b in (
        [beta0, beta1_up, beta1_down] + list(beta2.values())
    ))

    return {
        "model":      "A",
        "label":      "Bounded (G-SM, τ=2)",
        "theta_lo":   theta_lo,
        "theta_hi":   theta_hi,
        "S0_star":    S0_star,
        "hatS0":      hatS0,
        "beta0":      beta0,
        "nodes": {
            "t0": {"hatS": hatS0, "S_star": S0_star, "beta": beta0,
                   "sup_exp": sup_exp_t0, "R_G": R0_G, "R_I": None},
            "t1_up": {"hatS": hatS1_up, "S_star": S1_star_up,
                      "beta": beta1_up,
                      "sup_exp": sup_exp_t1_up, "R_G": R1_G_up, "R_I": None},
            "t1_dn": {"hatS": hatS1_down, "S_star": S1_star_down,
                      "beta": beta1_down,
                      "sup_exp": sup_exp_t1_down, "R_G": R1_G_down, "R_I": None},
            "t2_uu": {"hatS": hatS2["uu"], "S_star": S2_star["uu"],
                      "beta": beta2["uu"], "sup_exp": None, "R_G": None, "R_I": None},
            "t2_ud": {"hatS": hatS2["ud"], "S_star": S2_star["ud"],
                      "beta": beta2["ud"], "sup_exp": None, "R_G": None, "R_I": None},
            "t2_du": {"hatS": hatS2["du"], "S_star": S2_star["du"],
                      "beta": beta2["du"], "sup_exp": None, "R_G": None, "R_I": None},
            "t2_dd": {"hatS": hatS2["dd"], "S_star": S2_star["dd"],
                      "beta": beta2["dd"], "sup_exp": None, "R_G": None, "R_I": None},
        },
        "g_sm_holds":    g_sm_holds,
        "infi_sm_holds": True,          # G-SM ⟹ infi-SM
        "all_beta_nonneg": all_beta_nonneg,
    }


# ===========================================================================
# Model B – Unbounded Maturity (Infi-Supermartingale, Fiat Money)
# ===========================================================================

def _run_model_B() -> dict:
    """
    Infinite-horizon fiat money model (T_max steps displayed).

    P_0 = 1,  P_{t+1} = P_t * Z_{t+1},  Z_t ∈ [z_lower, z_upper].
    Ŝ_t = 1/P_t,  S_t^* = 0,  β_t = Ŝ_t.

    Realised path: alternating Z = 0.9, 1.1, 0.9, 1.1, ...

    inf_Q E_Q[β_{t+1} | F_t] = β_t / z_upper  ≤  β_t  (z_upper ≥ 1)
    R_t^I = β_t * (1 − 1/z_upper) ≥ 0.

    sup_Q E_Q[β_{t+1} | F_t] = β_t / z_lower  >  β_t  (z_lower < 1)
    ⟹ NOT a G-supermartingale.
    """
    z_lower = 0.8
    z_upper = 1.2
    T_max   = 15
    z_path  = [0.9 if t % 2 == 0 else 1.1 for t in range(T_max)]

    rows = []
    P_t = 1.0
    for t in range(T_max + 1):
        hat_S    = 1.0 / P_t
        S_star   = 0.0
        beta     = hat_S

        inf_exp      = beta / z_upper
        sup_exp      = beta / z_lower
        residual_I   = beta - inf_exp          # R^I = beta*(1 - 1/z_upper)
        residual_G   = beta - sup_exp          # R^G < 0

        rows.append({
            "t": t, "P_t": P_t, "hatS_t": hat_S,
            "S_star": S_star, "beta_t": beta,
            "inf_exp": inf_exp, "sup_exp": sup_exp,
            "R_I": residual_I, "R_G": residual_G,
        })
        if t < T_max:
            P_t *= z_path[t]

    infi_sm_holds = all(r["R_I"] >= -1e-12 for r in rows)
    g_sm_holds    = all(r["R_G"] >= -1e-12 for r in rows)
    all_beta_nonneg = all(r["beta_t"] >= 0 for r in rows)

    return {
        "model":         "B",
        "label":         "Unbounded (infi-SM, fiat money)",
        "z_lower":       z_lower,
        "z_upper":       z_upper,
        "rows":          rows,
        "infi_sm_holds": infi_sm_holds,
        "g_sm_holds":    g_sm_holds,
        "all_beta_nonneg": all_beta_nonneg,
    }


# ===========================================================================
# Model C – Mixed Maturity (P(τ = ∞) > 0, infi-SM but not G-SM)
# ===========================================================================

def _run_model_C() -> dict:
    """
    One-step, two states.  Maturity is random:
        ω_1: τ = 1 (finite liquidation, X_τ = 1)
        ω_2: τ = ∞ (no finite liquidation, lim S^* → 0)

    θ = Q(ω_1) ∈ [0.2, 0.8].

    Fundamental price:
        S_1^*(ω_1) = 1.0,  S_1^*(ω_2) = 0.0
        S_0^* = sup_{θ ∈ [0.2,0.8]} E_Q[S_1^*]
              = sup_θ [θ * 1.0]
              = 0.8

    Market prices exhibiting a bubble:
        β_1(ω_1) = 1.5,  β_1(ω_2) = 0.5,  β_0 = 1.0
        Ŝ_0 = 0.8 + 1.0 = 1.8
        Ŝ_1(ω_1) = 1.0 + 1.5 = 2.5,  Ŝ_1(ω_2) = 0.0 + 0.5 = 0.5

    E_Q[β_1] = 1.5θ + 0.5(1−θ) = 0.5 + θ  (same formula as Examples 3.2/3.3)
    inf_Q E_Q[β_1] = 0.5 + 0.2 = 0.7  ≤  1.0 = β_0  →  R^I = 0.3 ≥ 0 (infi-SM ✓)
    sup_Q E_Q[β_1] = 0.5 + 0.8 = 1.3  >  1.0 = β_0             (G-SM ✗)
    """
    theta_lo = 0.2
    theta_hi = 0.8

    # Fundamental prices
    S1_star = {"omega1": 1.0, "omega2": 0.0}
    S0_star = _sup_E([S1_star["omega1"], S1_star["omega2"]], theta_lo, theta_hi)

    # Bubble components
    beta1_up   = 1.5   # beta_1(omega_1)
    beta1_down = 0.5   # beta_1(omega_2)
    beta0      = 1.0

    # Market prices
    hatS1_up   = S1_star["omega1"] + beta1_up
    hatS1_down = S1_star["omega2"] + beta1_down
    hatS0      = S0_star + beta0

    # Conditional expectations
    inf_exp = _inf_E([beta1_up, beta1_down], theta_lo, theta_hi)
    sup_exp = _sup_E([beta1_up, beta1_down], theta_lo, theta_hi)

    R_I = beta0 - inf_exp
    R_G = beta0 - sup_exp

    infi_sm_holds = R_I >= -1e-12
    g_sm_holds    = R_G >= -1e-12
    all_beta_nonneg = all(b >= 0 for b in [beta0, beta1_up, beta1_down])

    return {
        "model":      "C",
        "label":      "Mixed maturity (infi-SM only)",
        "theta_lo":   theta_lo,
        "theta_hi":   theta_hi,
        "S0_star":    S0_star,
        "S1_star":    S1_star,
        "hatS0":      hatS0,
        "hatS1_up":   hatS1_up,
        "hatS1_down": hatS1_down,
        "beta0":      beta0,
        "beta1_up":   beta1_up,
        "beta1_down": beta1_down,
        "inf_exp":    inf_exp,
        "sup_exp":    sup_exp,
        "R_I":        R_I,
        "R_G":        R_G,
        "infi_sm_holds": infi_sm_holds,
        "g_sm_holds":    g_sm_holds,
        "all_beta_nonneg": all_beta_nonneg,
    }


# ===========================================================================
# Printing helpers
# ===========================================================================

def _print_model_A(mA: dict):
    sep = "-" * 65
    print(sep)
    print(f"  Model A: {mA['label']}")
    print(f"  θ ∈ [{mA['theta_lo']}, {mA['theta_hi']}],  X_τ = 1,  S_0^* = {mA['S0_star']:.4f}")
    print(sep)
    header = f"  {'Node':<10}  {'Ŝ_t':>7}  {'S*_t':>7}  {'β_t':>7}  {'sup_E':>7}  {'R^G':>8}"
    print(header)
    print(f"  {'-'*60}")
    for node, vals in mA["nodes"].items():
        sup_str = f"{vals['sup_exp']:.4f}" if vals["sup_exp"] is not None else "  —   "
        R_str   = f"{vals['R_G']:.4f}"    if vals["R_G"]    is not None else "  —   "
        print(
            f"  {node:<10}  {vals['hatS']:>7.4f}  {vals['S_star']:>7.4f}  "
            f"{vals['beta']:>7.4f}  {sup_str:>7}  {R_str:>8}"
        )
    print(f"\n  G-SM holds (all R^G ≥ 0): {mA['g_sm_holds']}")
    print(f"  All β ≥ 0:                 {mA['all_beta_nonneg']}")


def _print_model_B(mB: dict):
    sep = "-" * 75
    print(sep)
    print(f"  Model B: {mB['label']}")
    print(f"  z_lower={mB['z_lower']}, z_upper={mB['z_upper']}")
    print(sep)
    header = (
        f"  {'t':>3}  {'P_t':>8}  {'Ŝ_t':>9}  {'β_t':>9}  "
        f"{'inf_E':>9}  {'sup_E':>9}  {'R^I':>8}  {'R^G':>8}"
    )
    print(header)
    print(f"  {'-'*72}")
    for r in mB["rows"]:
        print(
            f"  {r['t']:>3}  {r['P_t']:>8.5f}  {r['hatS_t']:>9.5f}  {r['beta_t']:>9.5f}  "
            f"{r['inf_exp']:>9.5f}  {r['sup_exp']:>9.5f}  {r['R_I']:>8.5f}  {r['R_G']:>8.5f}"
        )
    print(f"\n  Infi-SM holds (all R^I ≥ 0): {mB['infi_sm_holds']}")
    print(f"  G-SM holds (all R^G ≥ 0):    {mB['g_sm_holds']}  ← expected False")
    print(f"  All β ≥ 0:                    {mB['all_beta_nonneg']}")


def _print_model_C(mC: dict):
    sep = "-" * 65
    print(sep)
    print(f"  Model C: {mC['label']}")
    print(f"  θ ∈ [{mC['theta_lo']}, {mC['theta_hi']}]")
    print(sep)
    rows_c = [
        ("t=0",     mC["hatS0"],      mC["S0_star"],           mC["beta0"],      None, None),
        ("t=1,ω_1", mC["hatS1_up"],   mC["S1_star"]["omega1"], mC["beta1_up"],   None, None),
        ("t=1,ω_2", mC["hatS1_down"], mC["S1_star"]["omega2"], mC["beta1_down"], None, None),
    ]
    header = f"  {'Node':<10}  {'Ŝ_t':>7}  {'S*_t':>7}  {'β_t':>7}"
    print(header)
    print(f"  {'-'*40}")
    for node, hatS, Ss, beta, _, __ in rows_c:
        print(f"  {node:<10}  {hatS:>7.4f}  {Ss:>7.4f}  {beta:>7.4f}")
    print()
    print(f"  E_Q[β_1] = 0.5 + θ  (affine, increasing)")
    print(f"  inf_Q E  = {mC['inf_exp']:.4f}  →  R^I = {mC['R_I']:.4f}  (≥ 0: {mC['infi_sm_holds']})")
    print(f"  sup_Q E  = {mC['sup_exp']:.4f}  →  R^G = {mC['R_G']:.4f}  (≥ 0: {mC['g_sm_holds']})")
    print(f"\n  Infi-SM holds: {mC['infi_sm_holds']}  |  G-SM holds: {mC['g_sm_holds']}  (expected False)")
    print(f"  All β ≥ 0:     {mC['all_beta_nonneg']}")


# ===========================================================================
# CSV / Figure helpers
# ===========================================================================

def _save_csv_A(mA: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["node", "hatS", "S_star", "beta", "sup_exp", "R_G"]
        )
        writer.writeheader()
        for node, vals in mA["nodes"].items():
            writer.writerow({
                "node": node,
                "hatS":    vals["hatS"],
                "S_star":  vals["S_star"],
                "beta":    vals["beta"],
                "sup_exp": vals["sup_exp"] if vals["sup_exp"] is not None else "",
                "R_G":     vals["R_G"]     if vals["R_G"]     is not None else "",
            })


def _save_csv_B(mB: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["t", "P_t", "hatS_t", "S_star", "beta_t",
                           "inf_exp", "sup_exp", "R_I", "R_G"]
        )
        writer.writeheader()
        writer.writerows(mB["rows"])


def _save_csv_C(mC: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["node", "hatS", "S_star", "beta"]
        )
        writer.writeheader()
        writer.writerows([
            {"node": "t0",     "hatS": mC["hatS0"],
             "S_star": mC["S0_star"],           "beta": mC["beta0"]},
            {"node": "t1_w1",  "hatS": mC["hatS1_up"],
             "S_star": mC["S1_star"]["omega1"], "beta": mC["beta1_up"]},
            {"node": "t1_w2",  "hatS": mC["hatS1_down"],
             "S_star": mC["S1_star"]["omega2"], "beta": mC["beta1_down"]},
        ])


def _save_comparison_figure(mA: dict, mB: dict, mC: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # ---- Panel A: bubble components at each node ----
    ax = axes[0]
    node_labels = list(mA["nodes"].keys())
    betas_A = [mA["nodes"][n]["beta"] for n in node_labels]
    hatS_A  = [mA["nodes"][n]["hatS"] for n in node_labels]
    Ss_A    = [mA["nodes"][n]["S_star"] for n in node_labels]
    x = np.arange(len(node_labels))
    w = 0.28
    ax.bar(x - w, hatS_A, w,  label=r"$\hat{S}_t$",    color="steelblue",   alpha=0.8)
    ax.bar(x,     Ss_A,   w,  label=r"$S_t^*$",         color="darkorange",  alpha=0.8)
    ax.bar(x + w, betas_A, w, label=r"$\beta_t$",        color="forestgreen", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(node_labels, rotation=30, ha="right", fontsize=8)
    ax.set_title("Model A – Bounded Maturity\n(G-supermartingale bubble)")
    ax.set_ylabel("Value")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # ---- Panel B: time series of beta and inf/sup expectations ----
    ax2 = axes[1]
    ts   = [r["t"]       for r in mB["rows"]]
    bB   = [r["beta_t"]  for r in mB["rows"]]
    infB = [r["inf_exp"] for r in mB["rows"]]
    supB = [r["sup_exp"] for r in mB["rows"]]
    ax2.plot(ts, bB,   "b-o",  markersize=4, label=r"$\beta_t = \hat{S}_t$")
    ax2.plot(ts, infB, "g--s", markersize=3, label=r"$\inf_Q E[\beta_{t+1}|F_t]$")
    ax2.plot(ts, supB, "r--^", markersize=3, label=r"$\sup_Q E[\beta_{t+1}|F_t]$")
    ax2.set_title("Model B – Unbounded (fiat money)\n(infi-supermartingale bubble)")
    ax2.set_xlabel("Time t")
    ax2.set_ylabel("Value")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # ---- Panel C: one-step bar chart for mixed model ----
    ax3 = axes[2]
    nodes_C = ["t=0", "t=1, ω₁", "t=1, ω₂"]
    hatS_C  = [mC["hatS0"],      mC["hatS1_up"],             mC["hatS1_down"]]
    Ss_C    = [mC["S0_star"],    mC["S1_star"]["omega1"],     mC["S1_star"]["omega2"]]
    bC      = [mC["beta0"],      mC["beta1_up"],              mC["beta1_down"]]
    xC = np.arange(3)
    ax3.bar(xC - w, hatS_C, w, label=r"$\hat{S}_t$",  color="steelblue",  alpha=0.8)
    ax3.bar(xC,     Ss_C,   w, label=r"$S_t^*$",       color="darkorange", alpha=0.8)
    ax3.bar(xC + w, bC,     w, label=r"$\beta_t$",      color="forestgreen",alpha=0.8)
    # Annotate inf/sup expectations
    ax3.axhline(mC["inf_exp"], color="purple", linestyle=":",
                label=f"inf E={mC['inf_exp']:.2f}", linewidth=1.5)
    ax3.axhline(mC["sup_exp"], color="crimson", linestyle=":",
                label=f"sup E={mC['sup_exp']:.2f}", linewidth=1.5)
    ax3.axhline(mC["beta0"], color="k", linestyle="--",
                label=f"β₀={mC['beta0']:.2f}", linewidth=1.2)
    ax3.set_xticks(xC)
    ax3.set_xticklabels(nodes_C, fontsize=9)
    ax3.set_title("Model C – Mixed Maturity\n(infi-SM ✓, G-SM ✗)")
    ax3.set_ylabel("Value")
    ax3.legend(fontsize=7, loc="upper right")
    ax3.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ===========================================================================
# Public entry point
# ===========================================================================

def run_exp_5() -> dict:
    """
    Run Experiment 5 (three maturity models) and return key results.

    Returns
    -------
    dict with keys:
        model_A_g_sm    : bool   (G-SM holds in Model A)
        model_B_infi_sm : bool   (infi-SM holds in Model B)
        model_C_infi_sm : bool   (infi-SM holds in Model C)
        all_beta_nonneg : bool   (β ≥ 0 across all models)
    """
    sep = "=" * 72
    print(sep)
    print("Experiment 5 – Bubble Maturity Structure Comparison")
    print(sep)

    mA = _run_model_A()
    mB = _run_model_B()
    mC = _run_model_C()

    _print_model_A(mA)
    print()
    _print_model_B(mB)
    print()
    _print_model_C(mC)

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  {'Model':<35}  {'Infi-SM':>8}  {'G-SM':>6}")
    print(f"  {'-'*52}")
    print(f"  {mA['label']:<35}  {'Yes':>8}  {'Yes':>6}")
    print(f"  {mB['label']:<35}  {'Yes':>8}  {'No':>6}")
    print(f"  {mC['label']:<35}  {'Yes':>8}  {'No':>6}")
    print(f"{'─'*55}")

    # -----------------------------------------------------------------------
    # Save CSVs and figure
    # -----------------------------------------------------------------------
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    _save_csv_A(mA, os.path.join(results_dir, "exp_5_bounded.csv"))
    _save_csv_B(mB, os.path.join(results_dir, "exp_5_unbounded.csv"))
    _save_csv_C(mC, os.path.join(results_dir, "exp_5_mixed.csv"))
    _save_comparison_figure(
        mA, mB, mC, os.path.join(results_dir, "exp_5_comparison.png")
    )
    print(f"\nResults saved to {os.path.abspath(results_dir)}/exp_5_*")

    all_beta_nonneg = (
        mA["all_beta_nonneg"] and mB["all_beta_nonneg"] and mC["all_beta_nonneg"]
    )

    return {
        "model_A_g_sm":    mA["g_sm_holds"],
        "model_B_infi_sm": mB["infi_sm_holds"],
        "model_C_infi_sm": mC["infi_sm_holds"],
        "all_beta_nonneg": all_beta_nonneg,
    }


if __name__ == "__main__":
    run_exp_5()
