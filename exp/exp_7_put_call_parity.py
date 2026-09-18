"""
Experiment 7: Fundamental Pricing of Forwards and Options and Failure of
Fundamental Put-Call Parity.

Self-contained — no src imports required.

One-step three-state model:
    hat_S_T in {3.0, 2.0, 1.0}
    Q: q1 in [0.1, 0.4], q3 in [0.1, 0.4], q2 = 1 - q1 - q3  (q2 >= 0)
    Strike K = 2.0  (also tested at K in {1.5, 2.5})

Closed-form results for K = 2.0:
    F_t^*     = sup_Q (q1 - q3)          = 0.4 - 0.1 = 0.3
    C_t^{E*}  = sup_Q q1                 = 0.4
    P_t^{E*}  = sup_Q q3                 = 0.4
    PCP gap   = C^{E*} - P^{E*} - F^*   = 0.4 - 0.4 - 0.3 = -0.3  (parity fails)
    L_t       = inf_Q (q1 - q3)          = 0.1 - 0.4 = -0.3
    Bounds: L_t <= C^{E*} - P^{E*} <= F_t^*
            -0.3 <= 0.0 <= 0.3  ✓

Singleton Q benchmark: q1=0.3, q2=0.5, q3=0.2
    F=0.1, C=0.3, P=0.2  =>  gap = 0  (parity holds exactly).
"""

import os
import csv

import numpy as np
import cvxpy as cp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

# Model constants
S_VALUES = np.array([3.0, 2.0, 1.0])   # hat_S_T outcomes
Q1_LO, Q1_HI = 0.1, 0.4               # bounds on q1
Q3_LO, Q3_HI = 0.1, 0.4               # bounds on q3
# q2 = 1 - q1 - q3,  q2 >= 0

# Singleton benchmark
Q1_SING, Q3_SING = 0.3, 0.2
Q2_SING = 1.0 - Q1_SING - Q3_SING      # 0.5


def _solve_lp(objective_coeffs: np.ndarray, maximize: bool = True) -> float:
    """
    Solve LP:  opt  c^T q
    s.t.  q1 in [Q1_LO, Q1_HI],  q3 in [Q3_LO, Q3_HI],
          q2 = 1 - q1 - q3,  q2 >= 0.

    objective_coeffs = [c1, c2, c3] for [q1, q2, q3].
    """
    q1 = cp.Variable()
    q3 = cp.Variable()
    q2 = 1.0 - q1 - q3

    c1, c2, c3 = float(objective_coeffs[0]), float(objective_coeffs[1]), float(objective_coeffs[2])
    obj_expr = c1 * q1 + c2 * q2 + c3 * q3

    constraints = [
        q1 >= Q1_LO, q1 <= Q1_HI,
        q3 >= Q3_LO, q3 <= Q3_HI,
        q2 >= 0.0,
    ]
    sense = cp.Maximize if maximize else cp.Minimize
    prob = cp.Problem(sense(obj_expr), constraints)
    prob.solve(solver=cp.CLARABEL)
    return float(prob.value)


def _compute_prices(K: float) -> dict:
    """
    Compute F_t^*, C_t^{E*}, P_t^{E*}, L_t for a given strike K
    using LP optimisation over the uncertainty set Q.
    """
    payoffs_fwd = S_VALUES - K                          # hat_S_T - K
    payoffs_call = np.maximum(S_VALUES - K, 0.0)        # (hat_S_T - K)^+
    payoffs_put = np.maximum(K - S_VALUES, 0.0)         # (K - hat_S_T)^+

    F_star = _solve_lp(payoffs_fwd, maximize=True)
    L_t    = _solve_lp(payoffs_fwd, maximize=False)
    C_star = _solve_lp(payoffs_call, maximize=True)
    P_star = _solve_lp(payoffs_put,  maximize=True)

    gap = C_star - P_star - F_star
    bounds_ok = (L_t <= C_star - P_star + 1e-9) and (C_star - P_star <= F_star + 1e-9)

    return {
        'K': K,
        'F_star': F_star,
        'C_star': C_star,
        'P_star': P_star,
        'L_t': L_t,
        'gap': gap,
        'bounds_ok': bounds_ok,
    }


def _singleton_prices(K: float) -> dict:
    """Compute prices under the fixed singleton Q."""
    q = np.array([Q1_SING, Q2_SING, Q3_SING])
    F = float(np.dot(q, S_VALUES - K))
    C = float(np.dot(q, np.maximum(S_VALUES - K, 0.0)))
    P = float(np.dot(q, np.maximum(K - S_VALUES, 0.0)))
    gap = C - P - F
    return {'K': K, 'F': F, 'C': C, 'P': P, 'gap': gap}


def run_exp_7() -> dict:
    """
    Run Experiment 7: Put-Call Parity under Knightian uncertainty.

    Returns
    -------
    dict with keys:
        'non_singleton_parity_fails' : bool
        'singleton_parity_holds'     : bool
        'bounds_satisfied'           : bool
        'parity_gaps'                : list[float]  — one per strike in {1.5, 2.0, 2.5}
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print('=' * 60)
    print('Experiment 7: Put-Call Parity Under Model Uncertainty')
    print('=' * 60)
    print(f'  Model: hat_S_T in {S_VALUES.tolist()}')
    print(f'  Q:  q1 in [{Q1_LO}, {Q1_HI}],  q3 in [{Q3_LO}, {Q3_HI}],  q2 = 1-q1-q3')
    print(f'  Singleton Q:  q1={Q1_SING}, q2={Q2_SING}, q3={Q3_SING}')

    strikes = [1.5, 2.0, 2.5]
    tol = 1e-7

    # ------------------------------------------------------------------
    # Non-singleton results
    # ------------------------------------------------------------------
    ns_rows = []
    parity_gaps = []
    all_ns_fail = True
    all_bounds_ok = True

    print('\n--- Non-Singleton Q (LP optimisation) ---')
    print(f'  {"K":>5}  {"F^*":>8}  {"C^{E*}":>8}  {"P^{E*}":>8}  '
          f'{"L_t":>8}  {"gap":>8}  {"Bounds":>8}  {"Parity fails":>13}')
    for K in strikes:
        r = _compute_prices(K)
        parity_fails = abs(r['gap']) > tol
        if not parity_fails:
            all_ns_fail = False
        if not r['bounds_ok']:
            all_bounds_ok = False
        parity_gaps.append(r['gap'])
        ns_rows.append({**r, 'parity_fails': parity_fails})
        print(f'  {K:>5.1f}  {r["F_star"]:>8.4f}  {r["C_star"]:>8.4f}  '
              f'{r["P_star"]:>8.4f}  {r["L_t"]:>8.4f}  {r["gap"]:>8.4f}  '
              f'{str(r["bounds_ok"]):>8}  {str(parity_fails):>13}')

    # ------------------------------------------------------------------
    # Singleton results
    # ------------------------------------------------------------------
    sing_rows = []
    all_sing_hold = True

    print('\n--- Singleton Q (q1=0.3, q2=0.5, q3=0.2) ---')
    print(f'  {"K":>5}  {"F":>8}  {"C":>8}  {"P":>8}  {"gap":>8}  {"Parity holds":>13}')
    for K in strikes:
        r = _singleton_prices(K)
        parity_holds = abs(r['gap']) < tol
        if not parity_holds:
            all_sing_hold = False
        sing_rows.append({**r, 'parity_holds': parity_holds})
        print(f'  {K:>5.1f}  {r["F"]:>8.4f}  {r["C"]:>8.4f}  {r["P"]:>8.4f}  '
              f'{r["gap"]:>8.4f}  {str(parity_holds):>13}')

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(RESULTS_DIR, 'exp_7_parity_table.csv')
    with open(csv_path, 'w', newline='') as fh:
        fieldnames = ['type', 'K', 'F_or_F_star', 'C', 'P', 'gap', 'bounds_ok', 'parity_holds']
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in ns_rows:
            writer.writerow({
                'type': 'non_singleton',
                'K': r['K'],
                'F_or_F_star': round(r['F_star'], 8),
                'C': round(r['C_star'], 8),
                'P': round(r['P_star'], 8),
                'gap': round(r['gap'], 8),
                'bounds_ok': r['bounds_ok'],
                'parity_holds': not r['parity_fails'],
            })
        for r in sing_rows:
            writer.writerow({
                'type': 'singleton',
                'K': r['K'],
                'F_or_F_star': round(r['F'], 8),
                'C': round(r['C'], 8),
                'P': round(r['P'], 8),
                'gap': round(r['gap'], 8),
                'bounds_ok': True,
                'parity_holds': r['parity_holds'],
            })
    print(f'\nCSV saved to {csv_path}')

    # ------------------------------------------------------------------
    # Plot: parity gap vs strike
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(strikes, parity_gaps, 'o-', color='steelblue', label='Non-singleton gap', linewidth=2)
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--', label='Zero (parity)')
    sing_gaps = [_singleton_prices(K)['gap'] for K in strikes]
    ax.plot(strikes, sing_gaps, 's--', color='darkorange', label='Singleton gap', linewidth=2)
    ax.set_xlabel('Strike K')
    ax.set_ylabel(r'$C^{E*} - P^{E*} - F^*$')
    ax.set_title('Fundamental Put-Call Parity Gap vs Strike')
    ax.legend()
    ax.grid(True, alpha=0.3)
    png_path = os.path.join(RESULTS_DIR, 'exp_7_parity_gap.png')
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    print(f'Plot saved to {png_path}')

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print('\n--- Summary ---')
    print(f'  Non-singleton parity fails   : '
          f'{"PASS" if all_ns_fail else "FAIL (some strikes had zero gap)"}')
    print(f'  Singleton parity holds       : '
          f'{"PASS" if all_sing_hold else "FAIL"}')
    print(f'  Parity bounds satisfied      : '
          f'{"PASS" if all_bounds_ok else "FAIL"}')
    print(f'  Parity gaps (non-singleton)  : {[round(g, 4) for g in parity_gaps]}')

    return {
        'non_singleton_parity_fails': all_ns_fail,
        'singleton_parity_holds': all_sing_hold,
        'bounds_satisfied': all_bounds_ok,
        'parity_gaps': parity_gaps,
    }


if __name__ == '__main__':
    run_exp_7()
