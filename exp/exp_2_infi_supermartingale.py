"""
Experiment 2 – One-Step Bubble with Infi-Supermartingale (Example 3.2).

Model
-----
Omega = {omega_1, omega_2}, one time step.

    hat_S_0          = 2
    hat_S_1(omega_1) = 5/2   (= 2.5)
    hat_S_1(omega_2) = 3/2   (= 1.5)

Terminal fundamental value  S_1^* = 1  in both states.

Bubble components
    beta_1(omega_1) = hat_S_1(omega_1) − S_1^* = 3/2
    beta_1(omega_2) = hat_S_1(omega_2) − S_1^* = 1/2
    beta_0          = hat_S_0 − S_0^*           = 1
                      (S_0^* = sup_Q E_Q[S_1^*] = 1)

Measure parameterisation
    theta_1 = Q(omega_1),  theta_2 = 1 − theta_1
    E_Q[beta_1] = (3/2)*theta_1 + (1/2)*(1 − theta_1)
               = 1/2 + theta_1      ← increasing in theta_1

Infi-supermartingale condition:   beta_0 >= inf_Q E_Q[beta_1]

Interval [1/5, 2/5]:
    inf at theta_1 = 1/5  →  E = 7/10,   R^I = 3/10 > 0
Interval [1/2, 7/10]:
    inf at theta_1 = 1/2  →  E = 1,      R^I = 0

Note on corrected formula
    Some sources write E_Q[beta_1] = theta_1*(b_1 − b_2) + b_2 = theta_1*(1) + 1/2.
    That is the same as 1/2 + theta_1 – consistent with exact computation here.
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
    For an interval [theta_lo, theta_hi], compute the inf and sup of E_Q[beta_1]
    (E_Q is affine in theta, so extrema are at endpoints).
    """
    e_lo = _E_Q(theta_lo, beta1_up, beta1_down)
    e_hi = _E_Q(theta_hi, beta1_up, beta1_down)

    inf_exp = min(e_lo, e_hi)
    sup_exp = max(e_lo, e_hi)
    inf_theta = theta_lo if e_lo <= e_hi else theta_hi

    residual_I = beta0 - inf_exp
    infi_sm_holds = residual_I >= Fraction(0)

    return {
        "theta_lo":      theta_lo,
        "theta_hi":      theta_hi,
        "E_at_lo":       e_lo,
        "E_at_hi":       e_hi,
        "inf_theta":     inf_theta,
        "inf_exp":       inf_exp,
        "sup_exp":       sup_exp,
        "beta_0":        beta0,
        "residual_I":    residual_I,
        "infi_sm_holds": infi_sm_holds,
    }


def _print_results(title: str, result: dict):
    print(f"\n  {title}")
    print(f"    theta interval  : [{result['theta_lo']}, {result['theta_hi']}]")
    print(f"    E_Q at theta_lo : {result['E_at_lo']}  = {float(result['E_at_lo']):.6f}")
    print(f"    E_Q at theta_hi : {result['E_at_hi']}  = {float(result['E_at_hi']):.6f}")
    print(f"    inf_Q E_Q       : {result['inf_exp']}  (at theta = {result['inf_theta']})")
    print(f"    sup_Q E_Q       : {result['sup_exp']}")
    print(f"    beta_0          : {result['beta_0']}")
    print(f"    R^I = beta_0 − inf_exp : {result['residual_I']}  = {float(result['residual_I']):.6f}")
    print(f"    Infi-SM holds   : {result['infi_sm_holds']}")


def _save_csv(results: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    for i, r in enumerate(results):
        rows.append({
            "interval_index": i + 1,
            "theta_lo":       str(r["theta_lo"]),
            "theta_hi":       str(r["theta_hi"]),
            "inf_exp":        str(r["inf_exp"]),
            "sup_exp":        str(r["sup_exp"]),
            "beta_0":         str(r["beta_0"]),
            "residual_I":     str(r["residual_I"]),
            "infi_sm_holds":  r["infi_sm_holds"],
        })
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_figure(results: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    labels       = [f"[{r['theta_lo']}, {r['theta_hi']}]" for r in results]
    inf_vals     = [float(r["inf_exp"])    for r in results]
    sup_vals     = [float(r["sup_exp"])    for r in results]
    residuals    = [float(r["residual_I"]) for r in results]
    beta0_val    = float(results[0]["beta_0"])

    x = np.arange(len(results))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # Left panel – inf / sup expectations vs beta_0
    ax1.bar(x - width / 2, inf_vals, width, label=r"$\inf_Q E_Q[\beta_1]$",
            color="steelblue", alpha=0.85)
    ax1.bar(x + width / 2, sup_vals, width, label=r"$\sup_Q E_Q[\beta_1]$",
            color="salmon", alpha=0.85)
    ax1.axhline(beta0_val, color="k", linestyle="--", linewidth=1.4,
                label=r"$\beta_0 = 1$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Value")
    ax1.set_title(
        "Example 3.2 – Infi-Supermartingale\n"
        r"$\inf_Q E_Q[\beta_1]$ and $\sup_Q E_Q[\beta_1]$ vs $\beta_0$"
    )
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # Right panel – residuals
    colors = ["forestgreen" if v >= 0 else "red" for v in residuals]
    ax2.bar(x, residuals, color=colors, alpha=0.85)
    ax2.axhline(0, color="k", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel(r"$R^I = \beta_0 - \inf_Q E_Q[\beta_1]$")
    ax2.set_title("Infi-Supermartingale Residual R^I ≥ 0")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_exp_2() -> dict:
    """
    Run Experiment 2 and return a dict of key results for test assertions.

    Returns
    -------
    dict with keys:
        inf_exp_interval_1  : Fraction  (= 7/10)
        inf_exp_interval_2  : Fraction  (= 1)
        residual_1          : Fraction  (= 3/10)
        residual_2          : Fraction  (= 0)
        infi_sm_holds_1     : bool      (True)
        infi_sm_holds_2     : bool      (True)
    """
    # ---------- model parameters (exact fractions) ----------
    hat_S0      = Fraction(2)
    hat_S1_up   = Fraction(5, 2)    # 2.5
    hat_S1_down = Fraction(3, 2)    # 1.5

    S1_star = Fraction(1)           # terminal fundamental value, both states
    S0_star = Fraction(1)           # backward-induced: sup_Q E_Q[S1^*] = 1

    beta1_up   = hat_S1_up   - S1_star   # = 3/2
    beta1_down = hat_S1_down - S1_star   # = 1/2
    beta0      = hat_S0 - S0_star        # = 1

    # Sanity: E_Q[beta_1] = (3/2)*theta + (1/2)*(1-theta) = 1/2 + theta
    # Verify linearity by checking two values
    for th in [Fraction(1, 4), Fraction(3, 4)]:
        expected = Fraction(1, 2) + th
        computed = _E_Q(th, beta1_up, beta1_down)
        assert computed == expected, f"E_Q formula mismatch at theta={th}"

    # ---------- two intervals ----------
    intervals = [
        (Fraction(1, 5),  Fraction(2, 5)),   # [0.2, 0.4]
        (Fraction(1, 2),  Fraction(7, 10)),  # [0.5, 0.7]
    ]

    results = []
    for theta_lo, theta_hi in intervals:
        r = _analyse_interval(theta_lo, theta_hi, beta0, beta1_up, beta1_down)
        results.append(r)

    # ---------- print ----------
    sep = "=" * 60
    print(sep)
    print("Experiment 2 – Infi-Supermartingale (Example 3.2)")
    print(sep)
    print(f"  hat_S_0          = {hat_S0}")
    print(f"  hat_S_1(omega_1) = {hat_S1_up}   beta_1(up)   = {beta1_up}")
    print(f"  hat_S_1(omega_2) = {hat_S1_down}   beta_1(down) = {beta1_down}")
    print(f"  S_1^*            = {S1_star}  (both states)")
    print(f"  S_0^*            = {S0_star}  →  beta_0 = {beta0}")
    print(f"  E_Q[beta_1]      = 1/2 + theta_1  (affine, increasing)")

    for i, r in enumerate(results):
        _print_results(f"Interval {i + 1}: [{r['theta_lo']}, {r['theta_hi']}]", r)

    print()
    for i, r in enumerate(results):
        status = "✓ HOLDS" if r["infi_sm_holds"] else "✗ FAILS"
        print(
            f"  Interval {i+1}: R^I = {r['residual_I']} "
            f"({float(r['residual_I']):.4f})  →  Infi-SM {status}"
        )

    # ---------- save ----------
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    _save_csv(results, os.path.join(results_dir, "exp_2_table.csv"))
    _save_figure(results, os.path.join(results_dir, "exp_2_table.png"))
    print(f"\nResults saved to {os.path.abspath(results_dir)}/exp_2_*")

    return {
        "beta_1_up":          beta1_up,
        "beta_1_down":        beta1_down,
        "beta_0":             beta0,
        "inf_exp_interval_1": results[0]["inf_exp"],
        "inf_exp_interval_2": results[1]["inf_exp"],
        "residual_1":         results[0]["residual_I"],
        "residual_2":         results[1]["residual_I"],
        "infi_sm_holds_1":    results[0]["infi_sm_holds"],
        "infi_sm_holds_2":    results[1]["infi_sm_holds"],
    }


if __name__ == "__main__":
    run_exp_2()
