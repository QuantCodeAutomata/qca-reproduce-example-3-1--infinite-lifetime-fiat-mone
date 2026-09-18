"""
Experiment 3 – One-Step Bubble with G-Supermartingale (Example 3.3).

Model (identical to Example 3.2)
---------------------------------
Omega = {omega_1, omega_2}, one time step.

    hat_S_0          = 2
    hat_S_1(omega_1) = 5/2   (= 2.5)
    hat_S_1(omega_2) = 3/2   (= 1.5)

Terminal fundamental value  S_1^* = 1  in both states.

Bubble components
    beta_1(omega_1) = 3/2,   beta_1(omega_2) = 1/2,   beta_0 = 1

Measure parameterisation
    E_Q[beta_1] = 1/2 + theta_1   (affine, increasing in theta_1)

G-supermartingale condition:   beta_0 >= sup_Q E_Q[beta_1]

Interval [1/5, 2/5]:   sup at theta_1 = 2/5  →  E = 9/10,   R^G = 1/10 > 0
Interval [1/5, 1/2]:   sup at theta_1 = 1/2  →  E = 1,      R^G = 0

Both intervals satisfy the G-supermartingale condition (R^G ≥ 0).

Contrast with Experiment 2
    Exp 2 used intervals [1/5, 2/5] and [1/2, 7/10]; the infi-SM is weaker
    (uses inf rather than sup).  Here we use the stricter G-SM condition.
"""

import os
import csv
from fractions import Fraction

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Exact arithmetic helpers
# ---------------------------------------------------------------------------

def _E_Q(theta: Fraction, beta1_up: Fraction, beta1_down: Fraction) -> Fraction:
    """E_Q[beta_1] = beta1_up * theta + beta1_down * (1 − theta)."""
    return beta1_up * theta + beta1_down * (Fraction(1) - theta)


def _analyse_interval(
    theta_lo: Fraction,
    theta_hi: Fraction,
    beta0: Fraction,
    beta1_up: Fraction,
    beta1_down: Fraction,
) -> dict:
    """
    For interval [theta_lo, theta_hi] compute inf, sup, and both residuals.
    E_Q is affine in theta so extrema are at endpoints.
    """
    e_lo = _E_Q(theta_lo, beta1_up, beta1_down)
    e_hi = _E_Q(theta_hi, beta1_up, beta1_down)

    inf_exp   = min(e_lo, e_hi)
    sup_exp   = max(e_lo, e_hi)
    sup_theta = theta_hi if e_hi >= e_lo else theta_lo

    residual_G = beta0 - sup_exp     # R^G  (G-supermartingale residual)
    residual_I = beta0 - inf_exp     # R^I  (infi-SM residual, shown for comparison)

    g_sm_holds    = residual_G >= Fraction(0)
    infi_sm_holds = residual_I >= Fraction(0)

    return {
        "theta_lo":     theta_lo,
        "theta_hi":     theta_hi,
        "E_at_lo":      e_lo,
        "E_at_hi":      e_hi,
        "sup_theta":    sup_theta,
        "sup_exp":      sup_exp,
        "inf_exp":      inf_exp,
        "beta_0":       beta0,
        "residual_G":   residual_G,
        "residual_I":   residual_I,
        "g_sm_holds":   g_sm_holds,
        "infi_sm_holds": infi_sm_holds,
    }


def _print_results(title: str, r: dict):
    print(f"\n  {title}")
    print(f"    theta interval   : [{r['theta_lo']}, {r['theta_hi']}]")
    print(f"    E_Q at theta_lo  : {r['E_at_lo']}  = {float(r['E_at_lo']):.6f}")
    print(f"    E_Q at theta_hi  : {r['E_at_hi']}  = {float(r['E_at_hi']):.6f}")
    print(f"    sup_Q E_Q        : {r['sup_exp']}  (at theta = {r['sup_theta']})")
    print(f"    inf_Q E_Q        : {r['inf_exp']}  (for comparison)")
    print(f"    beta_0           : {r['beta_0']}")
    print(f"    R^G = beta_0 − sup_exp : {r['residual_G']}  = {float(r['residual_G']):.6f}")
    print(f"    R^I = beta_0 − inf_exp : {r['residual_I']}  = {float(r['residual_I']):.6f}")
    status_g = "✓ HOLDS" if r["g_sm_holds"]    else "✗ FAILS"
    status_i = "✓ HOLDS" if r["infi_sm_holds"] else "✗ FAILS"
    print(f"    G-SM             : {status_g}")
    print(f"    Infi-SM (ref)    : {status_i}")


def _save_csv(results: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    for i, r in enumerate(results):
        rows.append({
            "interval_index": i + 1,
            "theta_lo":       str(r["theta_lo"]),
            "theta_hi":       str(r["theta_hi"]),
            "sup_exp":        str(r["sup_exp"]),
            "inf_exp":        str(r["inf_exp"]),
            "beta_0":         str(r["beta_0"]),
            "residual_G":     str(r["residual_G"]),
            "residual_I":     str(r["residual_I"]),
            "g_sm_holds":     r["g_sm_holds"],
            "infi_sm_holds":  r["infi_sm_holds"],
        })
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_figure(results: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    labels   = [f"[{r['theta_lo']}, {r['theta_hi']}]" for r in results]
    sup_vals = [float(r["sup_exp"])    for r in results]
    inf_vals = [float(r["inf_exp"])    for r in results]
    res_G    = [float(r["residual_G"]) for r in results]
    res_I    = [float(r["residual_I"]) for r in results]
    beta0    = float(results[0]["beta_0"])

    x     = np.arange(len(results))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left – sup/inf vs beta_0
    ax1.bar(x - width / 2, sup_vals, width, label=r"$\sup_Q E_Q[\beta_1]$",
            color="salmon", alpha=0.85)
    ax1.bar(x + width / 2, inf_vals, width, label=r"$\inf_Q E_Q[\beta_1]$",
            color="steelblue", alpha=0.85)
    ax1.axhline(beta0, color="k", linestyle="--", linewidth=1.4,
                label=r"$\beta_0 = 1$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Value")
    ax1.set_title(
        "Example 3.3 – G-Supermartingale\n"
        r"$\sup_Q E_Q[\beta_1]$ and $\inf_Q E_Q[\beta_1]$ vs $\beta_0$"
    )
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # Right – residuals R^G and R^I
    ax2.bar(x - width / 2, res_G, width,
            color=["forestgreen" if v >= 0 else "red" for v in res_G],
            alpha=0.85, label=r"$R^G$ (G-SM residual)")
    ax2.bar(x + width / 2, res_I, width,
            color="steelblue", alpha=0.65, label=r"$R^I$ (Infi-SM, ref)")
    ax2.axhline(0, color="k", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Residual value")
    ax2.set_title(r"G-SM residual $R^G \geq 0$ and infi-SM $R^I$ (reference)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_exp_3() -> dict:
    """
    Run Experiment 3 and return a dict of key results for test assertions.

    Returns
    -------
    dict with keys:
        sup_exp_interval_1 : Fraction  (= 9/10)
        sup_exp_interval_2 : Fraction  (= 1)
        residual_1         : Fraction  (= 1/10)
        residual_2         : Fraction  (= 0)
        g_sm_holds_1       : bool      (True)
        g_sm_holds_2       : bool      (True)
    """
    # ---------- model parameters (exact fractions) ----------
    hat_S0      = Fraction(2)
    hat_S1_up   = Fraction(5, 2)   # 2.5
    hat_S1_down = Fraction(3, 2)   # 1.5

    S1_star = Fraction(1)          # terminal fundamental value, both states
    S0_star = Fraction(1)          # backward-induction: sup_Q E_Q[S1^*] = 1

    beta1_up   = hat_S1_up   - S1_star   # = 3/2
    beta1_down = hat_S1_down - S1_star   # = 1/2
    beta0      = hat_S0 - S0_star        # = 1

    # Verify E_Q formula: (3/2)*theta + (1/2)*(1-theta) = 1/2 + theta
    for th in [Fraction(1, 4), Fraction(3, 4)]:
        assert _E_Q(th, beta1_up, beta1_down) == Fraction(1, 2) + th

    # ---------- two intervals ----------
    intervals = [
        (Fraction(1, 5), Fraction(2, 5)),   # [0.2, 0.4]
        (Fraction(1, 5), Fraction(1, 2)),   # [0.2, 0.5]
    ]

    results = []
    for theta_lo, theta_hi in intervals:
        r = _analyse_interval(theta_lo, theta_hi, beta0, beta1_up, beta1_down)
        results.append(r)

    # ---------- print ----------
    sep = "=" * 60
    print(sep)
    print("Experiment 3 – G-Supermartingale (Example 3.3)")
    print(sep)
    print(f"  hat_S_0          = {hat_S0}")
    print(f"  hat_S_1(omega_1) = {hat_S1_up}   beta_1(up)   = {beta1_up}")
    print(f"  hat_S_1(omega_2) = {hat_S1_down}   beta_1(down) = {beta1_down}")
    print(f"  S_1^*            = {S1_star}  (both states)")
    print(f"  S_0^*            = {S0_star}  →  beta_0 = {beta0}")
    print(f"  E_Q[beta_1]      = 1/2 + theta_1  (affine, increasing)")
    print(f"  G-SM condition   : beta_0 >= sup_Q E_Q[beta_1]")

    for i, r in enumerate(results):
        _print_results(f"Interval {i + 1}: [{r['theta_lo']}, {r['theta_hi']}]", r)

    print()
    for i, r in enumerate(results):
        status = "✓ HOLDS" if r["g_sm_holds"] else "✗ FAILS"
        print(
            f"  Interval {i+1}: R^G = {r['residual_G']} "
            f"({float(r['residual_G']):.4f})  →  G-SM {status}"
        )

    # ---------- save ----------
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    _save_csv(results, os.path.join(results_dir, "exp_3_table.csv"))
    _save_figure(results, os.path.join(results_dir, "exp_3_table.png"))
    print(f"\nResults saved to {os.path.abspath(results_dir)}/exp_3_*")

    return {
        "sup_exp_interval_1": results[0]["sup_exp"],
        "sup_exp_interval_2": results[1]["sup_exp"],
        "residual_1":         results[0]["residual_G"],
        "residual_2":         results[1]["residual_G"],
        "g_sm_holds_1":       results[0]["g_sm_holds"],
        "g_sm_holds_2":       results[1]["g_sm_holds"],
    }


if __name__ == "__main__":
    run_exp_3()
