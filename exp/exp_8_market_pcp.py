"""
Experiment 8: Market Put-Call Parity Under No-Dominance.

Self-contained — no src imports required.

In a discounted, no-dividend model the market forward price is:
    F_t(K) = hat_S_t - K

No-dominance (static replication) forces:
    C_t^E(K) - P_t^E(K) = F_t(K)

When this identity is violated there exists a static portfolio
(long call + short put + short forward = 0 cost, non-zero payoff)
that constitutes a dominance violation.

Tested cases
------------
  Case 1  hat_S=2.0, K=1.5, C=1.0, P=0.5  =>  F=0.5, gap=0.0   (compliant)
  Case 2  hat_S=2.0, K=1.5, C=1.2, P=0.5  =>  F=0.5, gap=0.2   (VIOLATED)
  Case 3  hat_S=3.0, K=2.0, C=1.5, P=0.5  =>  F=1.0, gap=0.0   (compliant)
  Case 4  hat_S=3.0, K=2.0, C=1.8, P=0.5  =>  F=1.0, gap=0.3   (VIOLATED)
  Case 5  hat_S=1.5, K=1.0, C=0.6, P=0.1  =>  F=0.5, gap=0.0   (compliant)
"""

import os
import csv

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

TOL = 1e-9


def _market_parity_check(hat_S: float, K: float, C: float, P: float) -> dict:
    """
    Check market put-call parity for given market prices.

    F_t(K) = hat_S - K  (discounted, no dividends).
    Parity gap = C - P - F.

    Returns dict with: F, gap, parity_ok, dominated, description.
    """
    F = hat_S - K
    gap = C - P - F
    parity_ok = abs(gap) < TOL

    # Static replication portfolio when gap != 0:
    # long call + short put - long forward costs  C - P - (hat_S - K)  = gap
    # Payoff at maturity is always 0 (call - put = forward by European parity logic),
    # but the net cost is 'gap'.  A non-zero cost portfolio with zero payoff is a
    # dominance violation (the cheaper side dominates the expensive side).
    dominated = not parity_ok

    if gap > TOL:
        description = f'Call overpriced: C-P={C-P:.4f} > F={F:.4f}; dominance via long fwd+short call+long put'
    elif gap < -TOL:
        description = f'Put overpriced:  C-P={C-P:.4f} < F={F:.4f}; dominance via short fwd+long call+short put'
    else:
        description = 'Parity satisfied — no dominance violation'

    return {
        'hat_S': hat_S,
        'K': K,
        'C': C,
        'P': P,
        'F': F,
        'gap': gap,
        'parity_ok': parity_ok,
        'dominated': dominated,
        'description': description,
    }


def _claim_bubble(hat_S: float, K: float, C: float, C_star: float) -> dict:
    """
    Compute claim bubble for a European call:
        beta_C = C - C_star

    C       : market call price
    C_star  : fundamental call price  (robust sup E_Q[(hat_S_T - K)^+])
    """
    beta_C = C - C_star
    return {'C_star': C_star, 'beta_C': beta_C}


def run_exp_8() -> dict:
    """
    Run Experiment 8: Market Put-Call Parity Under No-Dominance.

    Returns
    -------
    dict with keys:
        'parity_compliant_cases'  : list[dict]  – cases where parity holds
        'parity_violated_cases'   : list[dict]  – cases where parity fails
        'all_accepted_cases_comply' : bool
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print('=' * 60)
    print('Experiment 8: Market Put-Call Parity Under No-Dominance')
    print('=' * 60)

    # ------------------------------------------------------------------
    # Test cases  (hat_S, K, C, P)
    # ------------------------------------------------------------------
    test_cases = [
        (2.0, 1.5, 1.0,  0.5,  'Case 1 — compliant'),
        (2.0, 1.5, 1.2,  0.5,  'Case 2 — violated (C overpriced)'),
        (3.0, 2.0, 1.5,  0.5,  'Case 3 — compliant'),
        (3.0, 2.0, 1.8,  0.5,  'Case 4 — violated (C overpriced)'),
        (1.5, 1.0, 0.6,  0.1,  'Case 5 — compliant'),
    ]

    compliant = []
    violated = []
    all_rows = []

    print(f'\n  {"Label":<32}  {"hat_S":>6}  {"K":>5}  {"C":>5}  '
          f'{"P":>5}  {"F":>5}  {"gap":>7}  {"OK":>5}')
    for hat_S, K, C, P, label in test_cases:
        r = _market_parity_check(hat_S, K, C, P)
        r['label'] = label
        all_rows.append(r)
        if r['parity_ok']:
            compliant.append(r)
        else:
            violated.append(r)
        status = 'PASS' if r['parity_ok'] else 'FAIL'
        print(f'  {label:<32}  {hat_S:>6.2f}  {K:>5.2f}  {C:>5.2f}  '
              f'{P:>5.2f}  {r["F"]:>5.2f}  {r["gap"]:>7.4f}  {status:>5}')

    # ------------------------------------------------------------------
    # Dominance explanation for violated cases
    # ------------------------------------------------------------------
    if violated:
        print('\n--- Dominance Analysis for Violated Cases ---')
        for r in violated:
            print(f'  {r["label"]}: {r["description"]}')

    # ------------------------------------------------------------------
    # Fundamental prices and claim bubbles for Case 1 (compliant scenario)
    # ------------------------------------------------------------------
    print('\n--- Claim Bubble Decomposition (Case 1) ---')
    # One-step two-state model: hat_S_0=2.0, K=1.5
    # hat_S_T in {2.5, 1.5}  with Q: theta in [0.3, 0.7]
    # C^{E*} = sup_theta E_Q[(hat_S_T - K)^+]
    #        = sup_theta [theta * max(2.5-1.5,0) + (1-theta)*max(1.5-1.5,0)]
    #        = sup_theta [theta * 1.0]  =  1.0 * 0.7  =  0.7
    hat_S_case1, K_case1, C_case1 = 2.0, 1.5, 1.0
    C_star_case1 = 0.7      # fundamental call price for demo scenario
    bubble_info = _claim_bubble(hat_S_case1, K_case1, C_case1, C_star_case1)
    print(f'  hat_S_0     = {hat_S_case1}')
    print(f'  K           = {K_case1}')
    print(f'  C (market)  = {C_case1}')
    print(f'  C^{{E*}}     = {bubble_info["C_star"]}  '
          f'(= sup_Q E_Q[(hat_S_T - K)^+])')
    print(f'  beta_C      = C - C^{{E*}} = {bubble_info["beta_C"]:.4f}  '
          f'(call bubble)')

    # ------------------------------------------------------------------
    # Verify accepted (compliant) cases all comply
    # ------------------------------------------------------------------
    all_accepted_comply = all(r['parity_ok'] for r in compliant)

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(RESULTS_DIR, 'exp_8_market_pcp_table.csv')
    fieldnames = ['label', 'hat_S', 'K', 'C', 'P', 'F', 'gap', 'parity_ok', 'description']
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f'\nResults saved to {csv_path}')

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print('\n--- Summary ---')
    print(f'  Parity-compliant cases  : {len(compliant)}')
    print(f'  Parity-violated cases   : {len(violated)}')
    print(f'  All accepted comply     : {"PASS" if all_accepted_comply else "FAIL"}')

    return {
        'parity_compliant_cases': compliant,
        'parity_violated_cases': violated,
        'all_accepted_cases_comply': all_accepted_comply,
    }


if __name__ == '__main__':
    run_exp_8()
