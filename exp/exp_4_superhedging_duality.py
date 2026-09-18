"""
Experiment 4 – Super-Hedging Duality on Finite-State Trees.

Primal (superhedging LP)
------------------------
Find the minimal initial capital x_0 such that a self-financing trading strategy
replicates or super-replicates a claim H in every scenario.

Dual (risk-neutral pricing)
----------------------------
The dual price equals  sup_{Q ∈ EMM(model)} E_Q[H], where EMM is the set of
equivalent martingale measures for the given price tree.

For a two-state one-period model with S_0=2, S_1∈{3,1}, there is a unique EMM:
    theta^* = (S_0 - S_1^d) / (S_1^u - S_1^d) = (2-1)/(3-1) = 1/2

For a four-scenario two-period model with S_0=4, theta^*=1/2 at every node.

Strong duality: primal price = dual price (gap = 0).

The interval family Q = {theta ∈ [0.2, 0.8]} models ambiguity about the
transition probabilities.  The unique EMM (theta=1/2) lies in [0.2, 0.8],
so the robust dual coincides with the standard dual.
"""

import os
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cvxpy as cp
    _CVXPY = True
except ImportError:
    _CVXPY = False

try:
    from scipy.optimize import linprog
    _SCIPY = True
except ImportError:
    _SCIPY = False

# ---------------------------------------------------------------------------
# LP solver: one-period, two-state
# ---------------------------------------------------------------------------
# Primal LP
#   minimize  x
#   s.t.      x + pi*(S_1(j) - S_0) >= H(j),   j = 0, 1
#             x, pi free
#
# Dual LP
#   maximize  q_0*H_0 + q_1*H_1
#   s.t.      q_0 + q_1 = 1            (dual of x)
#             q_0*(dS_0) + q_1*(dS_1) = 0  (dual of pi free)
#             q_j >= 0
# ⟹ unique solution q_j = theta^*  (the EMM probability)

def _solve_one_period_primal(S0: float, S1: list[float], H: list[float]) -> float:
    """Solve the one-period superhedging LP and return the primal price."""
    n = len(S1)
    if _CVXPY:
        x  = cp.Variable()
        pi = cp.Variable()
        constraints = [x + pi * (S1[j] - S0) >= H[j] for j in range(n)]
        prob = cp.Problem(cp.Minimize(x), constraints)
        prob.solve(solver=cp.CLARABEL, verbose=False)
        return float(x.value)
    elif _SCIPY:
        # Standard form: minimise c^T z  s.t.  -A z <= -b
        # z = [x, pi]; c = [1, 0]
        # -A z <= -b  ⟺  -(1)*x - (S1[j]-S0)*pi <= -H[j]
        c = [1.0, 0.0]
        A_ub = [[-1.0, -(S1[j] - S0)] for j in range(n)]
        b_ub = [-H[j] for j in range(n)]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 2,
                      method="highs")
        return float(res.fun)
    else:
        raise RuntimeError("Neither cvxpy nor scipy is available.")


def _one_period_dual(S0: float, S1: list[float], H: list[float]) -> tuple[float, float]:
    """
    Compute dual price as EMM expectation.
    Returns (dual_price, theta_star).
    """
    # Unique EMM: theta*(S1_u - S0) + (1-theta)*(S1_d - S0) = 0
    # => theta = (S0 - S1_d) / (S1_u - S1_d)
    theta_star = (S0 - S1[1]) / (S1[0] - S1[1])
    dual = theta_star * H[0] + (1.0 - theta_star) * H[1]
    return dual, theta_star


# ---------------------------------------------------------------------------
# LP solver: two-period, four-scenario (non-recombining treated as general)
# ---------------------------------------------------------------------------
# Scenarios indexed (j, k): j ∈ {u, d}, k ∈ {u, d}
# Strategy: (x_0, pi_0, pi_1_u, pi_1_d)
#
# Constraints for each terminal scenario (j,k):
#   x_0 + pi_0*(S_1[j] - S_0) + pi_1[j]*(S_2[j,k] - S_1[j]) >= H[j,k]
#
# 4 constraints, 4 real-valued variables.

def _solve_two_period_primal(
    S0: float,
    S1: list[float],       # [S1_u, S1_d]
    S2: list[list[float]], # [[S2_uu, S2_ud], [S2_du, S2_dd]]
    H: list[list[float]],  # [[H_uu, H_ud], [H_du, H_dd]]
) -> float:
    """Return primal two-period superhedging price via LP."""
    if _CVXPY:
        x0    = cp.Variable()
        pi0   = cp.Variable()
        pi1_u = cp.Variable()
        pi1_d = cp.Variable()

        pi1 = [pi1_u, pi1_d]
        constraints = []
        for j in range(2):
            for k in range(2):
                val = (x0
                       + pi0  * (S1[j]    - S0)
                       + pi1[j] * (S2[j][k] - S1[j]))
                constraints.append(val >= H[j][k])

        prob = cp.Problem(cp.Minimize(x0), constraints)
        prob.solve(solver=cp.CLARABEL, verbose=False)
        return float(x0.value)
    elif _SCIPY:
        # Variables z = [x0, pi0, pi1_u, pi1_d]
        # 4 constraints -A z <= -b
        c = [1.0, 0.0, 0.0, 0.0]
        A_ub = []
        b_ub = []
        for j in range(2):
            for k in range(2):
                row = [
                    -1.0,
                    -(S1[j]    - S0),
                    -(S2[j][k] - S1[j]) if j == 0 else 0.0,
                    -(S2[j][k] - S1[j]) if j == 1 else 0.0,
                ]
                A_ub.append(row)
                b_ub.append(-H[j][k])
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 4,
                      method="highs")
        return float(res.fun)
    else:
        raise RuntimeError("No LP solver available.")


def _two_period_dual(
    S0: float,
    S1: list[float],
    S2: list[list[float]],
    H: list[list[float]],
) -> tuple[float, list[float]]:
    """
    Compute dual price as EMM expectation.
    Returns (dual_price, [p_uu, p_ud, p_du, p_dd]).
    """
    theta0  = (S0 - S1[1]) / (S1[0] - S1[1])
    theta1u = (S1[0] - S2[0][1]) / (S2[0][0] - S2[0][1])
    theta1d = (S1[1] - S2[1][1]) / (S2[1][0] - S2[1][1])

    p_uu = theta0 * theta1u
    p_ud = theta0 * (1 - theta1u)
    p_du = (1 - theta0) * theta1d
    p_dd = (1 - theta0) * (1 - theta1d)

    dual = p_uu * H[0][0] + p_ud * H[0][1] + p_du * H[1][0] + p_dd * H[1][1]
    return dual, [p_uu, p_ud, p_du, p_dd]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_exp_4() -> dict:
    """
    Run Experiment 4 and return a dict of key results for test assertions.

    Returns
    -------
    dict with keys:
        all_gaps_zero  : bool
        primal_prices  : dict[claim_name → float]
        dual_prices    : dict[claim_name → float]
        gaps           : dict[claim_name → float]
    """
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(results_dir, exist_ok=True)

    sep = "=" * 72
    print(sep)
    print("Experiment 4 – Super-Hedging Duality Verification")
    print(sep)

    # -----------------------------------------------------------------------
    # Part A – One-period, two-state model
    # -----------------------------------------------------------------------
    S0_1p  = 2.0
    S1_1p  = [3.0, 1.0]              # [up, down]
    theta_interval = (0.2, 0.8)      # ambiguity interval (informational)

    claims_1p = {
        "digital":      [1.0, 0.0],
        "call_K1.5":    [1.5, 0.0],  # max(3-1.5,0)=1.5, max(1-1.5,0)=0
        "linear":       [3.0, 1.0],
        "put_K2":       [0.0, 1.0],  # max(2-3,0)=0, max(2-1,0)=1
    }

    rows_1p = []
    print(f"\n{'─'*72}")
    print(f"  Part A: One-period model  S_0={S0_1p}  S_1∈{S1_1p}")
    print(f"  Interval family Q: theta ∈ [{theta_interval[0]}, {theta_interval[1]}]")
    theta_star_1p = (S0_1p - S1_1p[1]) / (S1_1p[0] - S1_1p[1])
    print(f"  Unique EMM: theta* = {theta_star_1p}  (in interval: {theta_interval[0] <= theta_star_1p <= theta_interval[1]})")
    print(f"{'─'*72}")
    header = f"  {'Claim':<14}  {'Primal':>9}  {'Dual':>9}  {'Gap':>12}  {'theta*':>7}"
    print(header)
    print(f"  {'-'*65}")

    primal_prices: dict[str, float] = {}
    dual_prices:   dict[str, float] = {}
    gaps:          dict[str, float] = {}

    for name, H in claims_1p.items():
        pr = _solve_one_period_primal(S0_1p, S1_1p, H)
        du, th = _one_period_dual(S0_1p, S1_1p, H)
        gap = abs(pr - du)
        primal_prices[f"1p_{name}"] = pr
        dual_prices[f"1p_{name}"]   = du
        gaps[f"1p_{name}"]          = gap
        rows_1p.append({
            "period": 1, "claim": name,
            "primal": pr, "dual": du, "gap": gap, "theta_star": th,
        })
        print(f"  {name:<14}  {pr:>9.6f}  {du:>9.6f}  {gap:>12.2e}  {th:>7.4f}")

    # -----------------------------------------------------------------------
    # Part B – Two-period, four-scenario model
    # -----------------------------------------------------------------------
    S0_2p = 4.0
    S1_2p = [6.0, 2.0]                     # [up, down]
    S2_2p = [[8.0, 4.0], [4.0, 0.0]]       # [[uu, ud], [du, dd]]

    # Martingale check (each theta should be 1/2)
    th0 = (S0_2p - S1_2p[1]) / (S1_2p[0] - S1_2p[1])          # = 0.5
    th1u = (S1_2p[0] - S2_2p[0][1]) / (S2_2p[0][0] - S2_2p[0][1])  # = 0.5
    th1d = (S1_2p[1] - S2_2p[1][1]) / (S2_2p[1][0] - S2_2p[1][1])  # = 0.5

    claims_2p = {
        "call_K5":   [[max(s - 5, 0) for s in row] for row in S2_2p],
        "put_K3":    [[max(3 - s, 0) for s in row] for row in S2_2p],
        "digital_dd":[[0.0, 0.0], [0.0, 1.0]],
    }

    rows_2p = []
    print(f"\n{'─'*72}")
    print(f"  Part B: Two-period model  S_0={S0_2p}")
    print(f"    S_1∈{{up={S1_2p[0]}, down={S1_2p[1]}}}")
    print(f"    S_2∈{{uu={S2_2p[0][0]}, ud={S2_2p[0][1]}, du={S2_2p[1][0]}, dd={S2_2p[1][1]}}}")
    print(f"  EMM thetas: theta_0={th0:.3f}, theta_1(u)={th1u:.3f}, theta_1(d)={th1d:.3f}")
    print(f"{'─'*72}")
    header2 = (
        f"  {'Claim':<14}  {'Primal':>9}  {'Dual':>9}  {'Gap':>12}  "
        f"{'p_uu':>6}  {'p_ud':>6}  {'p_du':>6}  {'p_dd':>6}"
    )
    print(header2)
    print(f"  {'-'*72}")

    _, probs_2p = _two_period_dual(S0_2p, S1_2p, S2_2p, [[0, 0], [0, 0]])
    print(
        f"  {'[probs]':<14}  {'':>9}  {'':>9}  {'':>12}  "
        f"{probs_2p[0]:>6.4f}  {probs_2p[1]:>6.4f}  "
        f"{probs_2p[2]:>6.4f}  {probs_2p[3]:>6.4f}"
    )

    for name, H in claims_2p.items():
        pr = _solve_two_period_primal(S0_2p, S1_2p, S2_2p, H)
        du, ps = _two_period_dual(S0_2p, S1_2p, S2_2p, H)
        gap = abs(pr - du)
        primal_prices[f"2p_{name}"] = pr
        dual_prices[f"2p_{name}"]   = du
        gaps[f"2p_{name}"]          = gap
        rows_2p.append({
            "period": 2, "claim": name,
            "primal": pr, "dual": du, "gap": gap,
        })
        print(
            f"  {name:<14}  {pr:>9.6f}  {du:>9.6f}  {gap:>12.2e}  "
            f"{'':>6}  {'':>6}  {'':>6}  {'':>6}"
        )

    all_gaps_zero = all(v < 1e-7 for v in gaps.values())
    print(f"\n  All duality gaps < 1e-7: {all_gaps_zero}")

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    csv_path = os.path.join(results_dir, "exp_4_duality_table.csv")
    all_rows = rows_1p + rows_2p
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["period", "claim", "primal", "dual", "gap"])
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r[k] for k in ["period", "claim", "primal", "dual", "gap"]})
    print(f"\n  Results saved to {os.path.abspath(csv_path)}")

    # -----------------------------------------------------------------------
    # Save plot
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Part A bar chart
    ax = axes[0]
    names_1p = list(claims_1p.keys())
    pr_vals  = [primal_prices[f"1p_{n}"] for n in names_1p]
    du_vals  = [dual_prices[f"1p_{n}"]   for n in names_1p]
    x = np.arange(len(names_1p))
    w = 0.35
    ax.bar(x - w/2, pr_vals, w, label="Primal", color="steelblue", alpha=0.85)
    ax.bar(x + w/2, du_vals, w, label="Dual",   color="salmon",    alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(names_1p, rotation=15)
    ax.set_ylabel("Price")
    ax.set_title("One-Period: Primal vs. Dual Prices\n(gap = 0 for all claims)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Part B bar chart
    ax2 = axes[1]
    names_2p = list(claims_2p.keys())
    pr2  = [primal_prices[f"2p_{n}"] for n in names_2p]
    du2  = [dual_prices[f"2p_{n}"]   for n in names_2p]
    x2   = np.arange(len(names_2p))
    ax2.bar(x2 - w/2, pr2, w, label="Primal", color="steelblue", alpha=0.85)
    ax2.bar(x2 + w/2, du2, w, label="Dual",   color="salmon",    alpha=0.85)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(names_2p, rotation=15)
    ax2.set_ylabel("Price")
    ax2.set_title("Two-Period: Primal vs. Dual Prices\n(gap = 0 for all claims)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(results_dir, "exp_4_duality_plot.png")
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"  Plot saved to {os.path.abspath(fig_path)}")

    print(sep)

    return {
        "all_gaps_zero": all_gaps_zero,
        "primal_prices": primal_prices,
        "dual_prices":   dual_prices,
        "gaps":          gaps,
    }


if __name__ == "__main__":
    run_exp_4()
