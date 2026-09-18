"""
Experiment 6: No-Dominance and Bubble Elimination Under Model Uncertainty.

Self-contained — no src imports required.

Model 1 (bubble market): hat_S_0=2, S_0^*=1, beta_0=1
  Competitor strategy costs S_0^*=1 and delivers X_tau={1,1} in both states.
  Market asset costs hat_S_0=2 and delivers X_tau={1,1} in both states.
  Because cost(market) > cost(competitor) with identical cash flows,
  the competitor weakly dominates the market asset => no-dominance violated.

Model 2 (no bubble): hat_S_0 = S_0^* = 1, beta_0 = 0 => no violation.
"""

import os
import csv

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')


def _check_dominance(hat_S_0: float, S_star: float, tol: float = 1e-12) -> dict:
    """
    Check no-dominance condition.

    A competitor strategy at cost S_star delivers the same terminal cash flows
    X_tau as the market asset at cost hat_S_0.  When hat_S_0 > S_star the
    competitor strictly dominates the market asset => no-dominance violated.

    Returns a dict with keys: beta, violated.
    """
    beta = hat_S_0 - S_star
    violated = beta > tol
    return {'beta': beta, 'violated': violated}


def run_exp_6() -> dict:
    """
    Run Experiment 6: No-Dominance and Bubble Elimination.

    Returns
    -------
    dict with keys:
        'bubble_model_violated'   : bool  – bubble model triggers no-dominance failure
        'no_dominance_model_ok'   : bool  – no-bubble model satisfies no-dominance
        'bubble_cases_violated'   : bool  – every positive-beta case yields a violation
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print('=' * 60)
    print('Experiment 6: No-Dominance and Bubble Elimination')
    print('=' * 60)

    # ------------------------------------------------------------------
    # Model 1: Bubble market
    # ------------------------------------------------------------------
    # One-step two-state tree.
    # hat_S_1 in {2.5, 1.5}, X_tau = {1, 1} (liquidation value, fundamental).
    # S_0^* = sup_Q E_Q[X_tau] = 1  (constant payoff, independent of Q).
    # hat_S_0 = 2  =>  beta_0 = hat_S_0 - S_0^* = 1 > 0.
    hat_S_0_bubble = 2.0
    S_star_bubble = 1.0          # fundamental price: sup_Q E_Q[X_tau]
    omega1_payoff = 1.0          # X_tau(omega_1) — same for market and competitor
    omega2_payoff = 1.0          # X_tau(omega_2)

    bubble_result = _check_dominance(hat_S_0_bubble, S_star_bubble)
    beta_0_bubble = bubble_result['beta']
    bubble_model_violated = bubble_result['violated']

    print('\n--- Model 1: Bubble Market ---')
    print(f'  States          : omega_1, omega_2')
    print(f'  hat_S_1 payoffs : {hat_S_0_bubble + 0.5:.1f}, {hat_S_0_bubble - 0.5:.1f}  '
          f'(market price process)')
    print(f'  X_tau payoffs   : {omega1_payoff}, {omega2_payoff}  (liquidation / fundamental)')
    print(f'  hat_S_0         = {hat_S_0_bubble}')
    print(f'  S_0^*           = {S_star_bubble}')
    print(f'  beta_0          = {beta_0_bubble}')
    print(f'  Competitor cost = {S_star_bubble}  (buys the cash-flow stream X_tau)')
    print(f'  Market cost     = {hat_S_0_bubble}  (buys same cash-flow stream X_tau)')
    print(f'  No-dominance violated: {bubble_model_violated}  '
          f'[{"FAIL — violation detected" if bubble_model_violated else "PASS"}]')

    # ------------------------------------------------------------------
    # Model 2: No-bubble market
    # ------------------------------------------------------------------
    hat_S_0_nd = 1.0
    S_star_nd = 1.0

    nd_result = _check_dominance(hat_S_0_nd, S_star_nd)
    beta_0_nd = nd_result['beta']
    nd_model_ok = not nd_result['violated']

    print('\n--- Model 2: No-Dominance Market ---')
    print(f'  hat_S_0         = {hat_S_0_nd}')
    print(f'  S_0^*           = {S_star_nd}')
    print(f'  beta_0          = {beta_0_nd}')
    print(f'  No-dominance satisfied: {nd_model_ok}  [{"PASS" if nd_model_ok else "FAIL"}]')

    # ------------------------------------------------------------------
    # Multiple bubble sizes
    # ------------------------------------------------------------------
    bubble_sizes = [0.5, 1.0, 1.5]
    bubble_cases = []
    all_bubble_cases_violated = True

    print('\n--- Multiple Bubble Sizes (S_0^* = 1.0) ---')
    print(f'  {"beta":>6}  {"hat_S_0":>8}  {"S_0^*":>6}  {"Violated":>10}  {"Status":>6}')
    for beta in bubble_sizes:
        S_star_i = 1.0
        hat_S_i = S_star_i + beta
        case = _check_dominance(hat_S_i, S_star_i)
        case['hat_S_0'] = hat_S_i
        case['S_star'] = S_star_i
        bubble_cases.append(case)
        if not case['violated']:
            all_bubble_cases_violated = False
        status = 'FAIL' if case['violated'] else 'PASS'
        print(f'  {beta:>6.2f}  {hat_S_i:>8.2f}  {S_star_i:>6.2f}  '
              f'{str(case["violated"]):>10}  {status:>6}')

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(RESULTS_DIR, 'exp_6_dominance_table.csv')
    rows = [
        {'model': 'bubble_market', 'hat_S_0': hat_S_0_bubble,
         'S_star': S_star_bubble, 'beta_0': beta_0_bubble,
         'violated': bubble_model_violated},
        {'model': 'no_dominance_market', 'hat_S_0': hat_S_0_nd,
         'S_star': S_star_nd, 'beta_0': beta_0_nd,
         'violated': not nd_model_ok},
    ]
    for case in bubble_cases:
        rows.append({
            'model': f"bubble_beta_{case['beta']:.1f}",
            'hat_S_0': case['hat_S_0'],
            'S_star': case['S_star'],
            'beta_0': case['beta'],
            'violated': case['violated'],
        })

    fieldnames = ['model', 'hat_S_0', 'S_star', 'beta_0', 'violated']
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nResults saved to {csv_path}')

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print('\n--- Summary ---')
    print(f'  Bubble model violated       : '
          f'{"PASS (violation detected)" if bubble_model_violated else "FAIL"}')
    print(f'  No-dominance model OK       : '
          f'{"PASS" if nd_model_ok else "FAIL"}')
    print(f'  All bubble cases violated   : '
          f'{"PASS" if all_bubble_cases_violated else "FAIL"}')

    return {
        'bubble_model_violated': bubble_model_violated,
        'no_dominance_model_ok': nd_model_ok,
        'bubble_cases_violated': all_bubble_cases_violated,
    }


if __name__ == '__main__':
    run_exp_6()
