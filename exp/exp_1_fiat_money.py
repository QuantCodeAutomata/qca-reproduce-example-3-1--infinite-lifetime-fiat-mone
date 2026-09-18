"""
Experiment 1 – Infinite-Lifetime Fiat Money Bubble (Example 3.1).

Methodology
-----------
Price level P_t = P_{t-1} * Z_t with Z_t in [z_lower, z_upper].
Discounted asset price hat_S_t = 1 / P_t.
No dividends, no finite-horizon liquidation  ⟹  S_t^* = 0.
Bubble component beta_t = hat_S_t - S_t^* = hat_S_t.

One-step conditional expectations over the interval measure family:
    inf_Q  E_Q[beta_{t+1} | F_t] = beta_t / z_upper   (Z → z_upper minimises 1/Z)
    sup_Q  E_Q[beta_{t+1} | F_t] = beta_t / z_lower   (Z → z_lower maximises 1/Z)

Infi-supermartingale residual:
    R_t^I = beta_t − inf_Q E_Q[beta_{t+1} | F_t] = beta_t * (1 − 1/z_upper) ≥ 0
                                                     because z_upper ≥ 1.

The sup can exceed beta_t when z_lower < 1, so hat_S is NOT a G-supermartingale.
"""

import os
import csv
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import sympy as sp
    _SYMPY = True
except ImportError:
    _SYMPY = False

# ---------------------------------------------------------------------------
# Inline implementation (no src dependency)
# ---------------------------------------------------------------------------

def _compute_path(z_lower: float, z_upper: float, z_path: list[float]):
    """
    Given a realised Z path compute all relevant quantities at each time step.

    Returns a list of dicts (one per time index 0..T).
    """
    T = len(z_path)
    rows = []

    P_t = 1.0
    for t in range(T + 1):
        hat_S = 1.0 / P_t
        S_star = 0.0
        beta = hat_S                        # hat_S - S_star

        inf_exp = beta / z_upper            # inf_Q E_Q[beta_{t+1}|F_t]
        sup_exp = beta / z_lower            # sup_Q E_Q[beta_{t+1}|F_t]

        residual_inf = beta - inf_exp       # R_t^I  ≥ 0
        residual_sup = beta - sup_exp       # R_t^G  (can be negative)

        rows.append({
            "t": t,
            "Z_t": z_path[t - 1] if t > 0 else None,
            "P_t": P_t,
            "hat_S_t": hat_S,
            "S_star_t": S_star,
            "beta_t": beta,
            "inf_exp": inf_exp,
            "sup_exp": sup_exp,
            "residual_inf": residual_inf,
            "residual_sup": residual_sup,
        })

        if t < T:
            P_t = P_t * z_path[t]

    return rows


def _sympy_verify(z_lower: float, z_upper: float):
    """Return a dict of symbolic verification results."""
    if not _SYMPY:
        return {"skipped": True}

    beta, z, z_l, z_u = sp.symbols("beta z z_l z_u", positive=True)

    beta_next = beta / z

    # inf over z in [z_l, z_u] of beta/z  →  achieved at z = z_u
    inf_expr = beta / z_u
    sup_expr = beta / z_l

    residual_I = sp.simplify(beta - inf_expr)   # beta*(1 - 1/z_u)
    residual_G = sp.simplify(beta - sup_expr)   # beta*(1 - 1/z_l)

    # nonnegativity conditions
    cond_I = sp.simplify(residual_I.subs(z_u, sp.Symbol("z_u", positive=True)))
    # R^I >= 0  iff  1 - 1/z_u >= 0  iff  z_u >= 1
    infi_sm_cond = sp.simplify(residual_I - 0)  # just check expression

    # Substitute numeric values
    subs = {z_l: z_lower, z_u: z_upper}

    return {
        "beta_next_symbolic": str(beta_next),
        "inf_exp_symbolic": str(inf_expr),
        "sup_exp_symbolic": str(sup_expr),
        "residual_I_symbolic": str(residual_I),
        "residual_G_symbolic": str(residual_G),
        "residual_I_numeric": float(residual_I.subs(subs).subs(beta, 1)),
        "residual_G_numeric": float(residual_G.subs(subs).subs(beta, 1)),
        "infi_sm_holds_symbolically": float(residual_I.subs(subs).subs(beta, 1)) >= 0,
    }


def _print_table(rows: list[dict]):
    header = (
        f"{'t':>3}  {'Z_t':>6}  {'P_t':>8}  {'hat_S_t':>9}  "
        f"{'S*_t':>6}  {'beta_t':>8}  {'inf_exp':>9}  "
        f"{'sup_exp':>9}  {'R^I':>8}  {'R^G':>8}"
    )
    sep = "-" * len(header)
    print(sep)
    print("Experiment 1 – Infinite-Lifetime Fiat Money Bubble")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        z_str = f"{r['Z_t']:.3f}" if r["Z_t"] is not None else "  n/a"
        print(
            f"{r['t']:>3}  {z_str:>6}  {r['P_t']:>8.5f}  {r['hat_S_t']:>9.5f}  "
            f"{r['S_star_t']:>6.3f}  {r['beta_t']:>8.5f}  {r['inf_exp']:>9.5f}  "
            f"{r['sup_exp']:>9.5f}  {r['residual_inf']:>8.5f}  {r['residual_sup']:>8.5f}"
        )
    print(sep)


def _save_csv(rows: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _save_figure(rows: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    times = [r["t"] for r in rows]
    beta   = [r["beta_t"]       for r in rows]
    inf_e  = [r["inf_exp"]      for r in rows]
    sup_e  = [r["sup_exp"]      for r in rows]
    res_i  = [r["residual_inf"] for r in rows]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    ax = axes[0]
    ax.plot(times, beta,  "b-o", label=r"$\hat{S}_t = \beta_t$", linewidth=1.8)
    ax.plot(times, inf_e, "g--s", label=r"$\inf_Q E[\beta_{t+1}|F_t]$", linewidth=1.5)
    ax.plot(times, sup_e, "r--^", label=r"$\sup_Q E[\beta_{t+1}|F_t]$", linewidth=1.5)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Value")
    ax.set_title(
        "Example 3.1 – Fiat Money Bubble: "
        r"$\hat{S}_t$, inf/sup conditional expectations"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.bar(times, res_i, color="steelblue", alpha=0.7, label=r"$R^I_t \geq 0$")
    ax2.axhline(0, color="k", linewidth=0.8)
    ax2.set_xlabel("Time t")
    ax2.set_ylabel(r"$R^I_t$")
    ax2.set_title("Infi-Supermartingale Residual (must be ≥ 0)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_exp_1() -> dict:
    """
    Run Experiment 1 and return a dict of key results for test assertions.

    Returns
    -------
    dict with keys:
        verified_infi_supermartingale : bool
        all_S_star_zero               : bool
        all_beta_positive             : bool
        residuals_nonneg              : bool
    """
    z_lower = 0.8
    z_upper = 1.2
    T_max   = 10

    # Fixed realised Z path – alternating 0.9 and 1.1
    z_path = [0.9 if t % 2 == 0 else 1.1 for t in range(T_max)]

    rows = _compute_path(z_lower, z_upper, z_path)

    # ---------- verification checks ----------
    all_S_star_zero    = all(r["S_star_t"] == 0.0     for r in rows)
    all_beta_positive  = all(r["beta_t"]   >  0.0     for r in rows)
    residuals_nonneg   = all(r["residual_inf"] >= -1e-12 for r in rows)

    # Infi-supermartingale: inf_exp <= beta at every step
    verified_infi_supermartingale = all(
        r["inf_exp"] <= r["beta_t"] + 1e-12 for r in rows
    )

    # Sup exceeds beta when z_lower < 1 (at least for one row)
    sup_exceeds_beta = any(r["sup_exp"] > r["beta_t"] + 1e-12 for r in rows)

    # ---------- output ----------
    _print_table(rows)

    print("\nInfi-supermartingale property (inf_exp ≤ beta_t):", verified_infi_supermartingale)
    print("Sup can exceed beta (z_lower < 1, NOT G-supermartingale):", sup_exceeds_beta)
    print("All S*_t = 0:", all_S_star_zero)
    print("All beta_t > 0:", all_beta_positive)
    print("All residuals R^I ≥ 0:", residuals_nonneg)

    # ---------- symbolic verification ----------
    sym = _sympy_verify(z_lower, z_upper)
    print("\n--- Sympy Symbolic Verification ---")
    if sym.get("skipped"):
        print("  (sympy not available, skipped)")
    else:
        print(f"  beta_{{t+1}}       = {sym['beta_next_symbolic']}")
        print(f"  inf_Q E[beta_{{t+1}}] = {sym['inf_exp_symbolic']}")
        print(f"  sup_Q E[beta_{{t+1}}] = {sym['sup_exp_symbolic']}")
        print(f"  R^I  (symbolic)  = {sym['residual_I_symbolic']}")
        print(f"  R^G  (symbolic)  = {sym['residual_G_symbolic']}")
        print(f"  R^I at beta=1    = {sym['residual_I_numeric']:.4f}  (must be ≥ 0)")
        print(f"  R^G at beta=1    = {sym['residual_G_numeric']:.4f}  (negative → not G-SM)")

    # ---------- save outputs ----------
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    _save_csv(rows, os.path.join(results_dir, "exp_1_data.csv"))
    _save_figure(rows, os.path.join(results_dir, "exp_1_table.png"))
    print(f"\nResults saved to {os.path.abspath(results_dir)}/exp_1_*")

    return {
        "verified_infi_supermartingale": verified_infi_supermartingale,
        "all_S_star_zero":               all_S_star_zero,
        "all_beta_positive":             all_beta_positive,
        "residuals_nonneg":              residuals_nonneg,
    }


if __name__ == "__main__":
    run_exp_1()
