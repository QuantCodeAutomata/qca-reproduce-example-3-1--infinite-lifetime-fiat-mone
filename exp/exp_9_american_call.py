"""
Experiment 9: American Call Fundamental Prices and Bubble-Based Bounds.

Self-contained — no src imports required.

Two-period binomial tree:
    hat_S_0 = 2.0
    hat_S_1 : u = 2.5,  d = 1.5
    hat_S_2 : uu = 3.2, ud = 2.1, du = 1.9, dd = 1.1
    Q       : transition probability theta in [0.4, 0.6] at each node

European call at each node: sup_Q E_Q[(hat_S_2 - K)^+ | F_t]
American call at each node: max(immediate exercise, continuation value)
Underlying fundamental price S_0^* = inf_Q E_Q[hat_S_2 | F_0]
Bubble beta_0 = hat_S_0 - S_0^*

Theoretical bounds (Proposition from paper):
    C_E^* <= C_A^* <= C_E^* + beta_0
"""

import os
import csv

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

# -----------------------------------------------------------------------
# Tree parameters (fixed — independent of strike)
# -----------------------------------------------------------------------
HAT_S = {
    't0': 2.0,
    't1_u': 2.5,
    't1_d': 1.5,
    't2_uu': 3.2,
    't2_ud': 2.1,
    't2_du': 1.9,
    't2_dd': 1.1,
}
THETA_LO = 0.4
THETA_HI = 0.6


def _sup_one_step(v_up: float, v_down: float) -> float:
    """sup_{theta in [THETA_LO, THETA_HI]} (theta*v_up + (1-theta)*v_down)."""
    # Linear in theta => maximum at one of the endpoints.
    lo = THETA_LO * v_up + (1.0 - THETA_LO) * v_down
    hi = THETA_HI * v_up + (1.0 - THETA_HI) * v_down
    return max(lo, hi)


def _inf_one_step(v_up: float, v_down: float) -> float:
    """inf_{theta in [THETA_LO, THETA_HI]} (theta*v_up + (1-theta)*v_down)."""
    lo = THETA_LO * v_up + (1.0 - THETA_LO) * v_down
    hi = THETA_HI * v_up + (1.0 - THETA_HI) * v_down
    return min(lo, hi)


def _european_call(K: float) -> dict:
    """
    Backward induction for the fundamental European call price.

    At each node: V_t^* = sup_Q E_Q[V_{t+1}^* | F_t].
    Terminal condition: V_2^* = max(hat_S_2 - K, 0).
    """
    # --- Terminal payoffs ---
    c_uu = max(HAT_S['t2_uu'] - K, 0.0)
    c_ud = max(HAT_S['t2_ud'] - K, 0.0)
    c_du = max(HAT_S['t2_du'] - K, 0.0)
    c_dd = max(HAT_S['t2_dd'] - K, 0.0)

    # --- t=1 nodes ---
    c_u = _sup_one_step(c_uu, c_ud)   # sup at node u
    c_d = _sup_one_step(c_du, c_dd)   # sup at node d

    # --- t=0 ---
    c_0 = _sup_one_step(c_u, c_d)

    return {
        'terminal': {'uu': c_uu, 'ud': c_ud, 'du': c_du, 'dd': c_dd},
        't1': {'u': c_u, 'd': c_d},
        't0': c_0,
    }


def _american_call(K: float, european: dict) -> dict:
    """
    Backward induction for the fundamental American call price.

    At each node: V_t^A = max(immediate exercise, sup_Q E_Q[V_{t+1}^A | F_t]).
    Immediate exercise = max(hat_S_t - K, 0).
    """
    # --- Terminal payoffs (same as European) ---
    terminal = european['terminal'].copy()

    # --- t=1 nodes ---
    cont_u = _sup_one_step(terminal['uu'], terminal['ud'])
    cont_d = _sup_one_step(terminal['du'], terminal['dd'])

    imm_u = max(HAT_S['t1_u'] - K, 0.0)
    imm_d = max(HAT_S['t1_d'] - K, 0.0)

    a_u = max(imm_u, cont_u)
    a_d = max(imm_d, cont_d)

    # --- t=0 ---
    cont_0 = _sup_one_step(a_u, a_d)
    imm_0 = max(HAT_S['t0'] - K, 0.0)
    a_0 = max(imm_0, cont_0)

    return {
        'terminal': terminal,
        't1': {'u': a_u, 'd': a_d,
               'imm_u': imm_u, 'imm_d': imm_d,
               'cont_u': cont_u, 'cont_d': cont_d},
        't0': a_0,
        'imm_0': imm_0,
        'cont_0': cont_0,
    }


def _underlying_fundamental() -> float:
    """
    Fundamental price of the underlying using inf_Q (pessimistic measure).

    S_t^* = inf_Q E_Q[hat_S_2 | F_t]
    """
    # --- t=1 nodes ---
    s_u = _inf_one_step(HAT_S['t2_uu'], HAT_S['t2_ud'])
    s_d = _inf_one_step(HAT_S['t2_du'], HAT_S['t2_dd'])

    # --- t=0 ---
    s_0 = _inf_one_step(s_u, s_d)
    return s_0


def _run_single_strike(K: float) -> dict:
    """Full computation for one strike K."""
    eur = _european_call(K)
    amer = _american_call(K, eur)
    S_star = _underlying_fundamental()
    beta = HAT_S['t0'] - S_star

    C_E = eur['t0']
    C_A = amer['t0']

    lower_ok = C_A >= C_E - 1e-9
    upper_ok = C_A <= C_E + beta + 1e-9

    return {
        'K': K,
        'C_E_star': C_E,
        'C_A_star': C_A,
        'S_star': S_star,
        'beta': beta,
        'lower_bound_ok': lower_ok,
        'upper_bound_ok': upper_ok,
        'bounds_ok': lower_ok and upper_ok,
        'eur_nodes': eur,
        'amer_nodes': amer,
    }


def _print_dp_table(K: float, eur: dict, amer: dict) -> None:
    print(f'\n  Strike K = {K}')
    print(f'  {"Node":<8}  {"hat_S":>6}  {"C_E^*":>8}  {"C_A^*":>8}  '
          f'{"Imm":>8}  {"Cont":>8}  {"Exercise?":>10}')

    def _ex(imm, cont):
        return 'YES' if imm > cont + 1e-9 else 'no'

    # terminal
    for node, s_key in [('uu', 't2_uu'), ('ud', 't2_ud'), ('du', 't2_du'), ('dd', 't2_dd')]:
        ce = eur['terminal'][node]
        ca = amer['terminal'][node]
        print(f'  {node:<8}  {HAT_S[s_key]:>6.2f}  {ce:>8.4f}  {ca:>8.4f}  '
              f'{"N/A":>8}  {"N/A":>8}  {"TERM":>10}')
    # t=1
    for side in ['u', 'd']:
        s_key = f't1_{side}'
        ce = eur['t1'][side]
        ca = amer['t1'][side]
        imm = amer['t1'][f'imm_{side}']
        cont = amer['t1'][f'cont_{side}']
        print(f'  {side:<8}  {HAT_S[s_key]:>6.2f}  {ce:>8.4f}  {ca:>8.4f}  '
              f'{imm:>8.4f}  {cont:>8.4f}  {_ex(imm, cont):>10}')
    # t=0
    ce = eur['t0']
    ca = amer['t0']
    imm0 = amer['imm_0']
    cont0 = amer['cont_0']
    print(f'  {"root":<8}  {HAT_S["t0"]:>6.2f}  {ce:>8.4f}  {ca:>8.4f}  '
          f'{imm0:>8.4f}  {cont0:>8.4f}  {_ex(imm0, cont0):>10}')


def run_exp_9() -> dict:
    """
    Run Experiment 9: American Call Prices and Bubble Bounds.

    Returns
    -------
    dict with keys:
        'C_E_star'              : float  — European call price at K=2.0
        'C_A_star'              : float  — American call price at K=2.0
        'beta'                  : float  — underlying bubble beta_0
        'lower_bound_ok'        : bool
        'upper_bound_ok'        : bool
        'all_strikes_bounds_ok' : bool
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print('=' * 60)
    print('Experiment 9: American Call Prices and Bubble Bounds')
    print('=' * 60)
    print(f'  hat_S_0  = {HAT_S["t0"]}')
    print(f'  hat_S_1  : u={HAT_S["t1_u"]}, d={HAT_S["t1_d"]}')
    print(f'  hat_S_2  : uu={HAT_S["t2_uu"]}, ud={HAT_S["t2_ud"]}, '
          f'du={HAT_S["t2_du"]}, dd={HAT_S["t2_dd"]}')
    print(f'  theta in [{THETA_LO}, {THETA_HI}]')

    S_star = _underlying_fundamental()
    beta_0 = HAT_S['t0'] - S_star
    print(f'\n  Underlying S_0^* = {S_star:.6f}  (inf_Q E_Q[hat_S_2])')
    print(f'  Bubble beta_0    = {beta_0:.6f}')

    # ------------------------------------------------------------------
    # Multiple strikes
    # ------------------------------------------------------------------
    strikes = [1.5, 2.0, 2.5]
    all_results = []
    all_strikes_ok = True

    print('\n--- Backward Induction (nodewise DP tables) ---')
    for K in strikes:
        r = _run_single_strike(K)
        _print_dp_table(K, r['eur_nodes'], r['amer_nodes'])
        all_results.append(r)
        if not r['bounds_ok']:
            all_strikes_ok = False

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print('\n--- Bounds Verification Table ---')
    print(f'  {"K":>5}  {"C_E^*":>8}  {"C_A^*":>8}  {"beta_0":>8}  '
          f'{"UB=C_E+beta":>12}  {"LB ok":>7}  {"UB ok":>7}')
    for r in all_results:
        UB = r['C_E_star'] + r['beta']
        print(f'  {r["K"]:>5.1f}  {r["C_E_star"]:>8.4f}  {r["C_A_star"]:>8.4f}  '
              f'{r["beta"]:>8.4f}  {UB:>12.4f}  '
              f'{"PASS" if r["lower_bound_ok"] else "FAIL":>7}  '
              f'{"PASS" if r["upper_bound_ok"] else "FAIL":>7}')

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(RESULTS_DIR, 'exp_9_american_call_table.csv')
    fieldnames = ['K', 'C_E_star', 'C_A_star', 'S_star', 'beta',
                  'upper_bound', 'lower_bound_ok', 'upper_bound_ok', 'bounds_ok']
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                'K': r['K'],
                'C_E_star': round(r['C_E_star'], 8),
                'C_A_star': round(r['C_A_star'], 8),
                'S_star': round(r['S_star'], 8),
                'beta': round(r['beta'], 8),
                'upper_bound': round(r['C_E_star'] + r['beta'], 8),
                'lower_bound_ok': r['lower_bound_ok'],
                'upper_bound_ok': r['upper_bound_ok'],
                'bounds_ok': r['bounds_ok'],
            })
    print(f'\nCSV saved to {csv_path}')

    # ------------------------------------------------------------------
    # Plot: bounds visualisation
    # ------------------------------------------------------------------
    Ks = [r['K'] for r in all_results]
    C_E_vals = [r['C_E_star'] for r in all_results]
    C_A_vals = [r['C_A_star'] for r in all_results]
    UB_vals = [r['C_E_star'] + r['beta'] for r in all_results]

    x = np.arange(len(Ks))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, C_E_vals, width, label=r'$C_E^*$ (European)', color='steelblue')
    ax.bar(x, C_A_vals, width, label=r'$C_A^*$ (American)', color='darkorange')
    ax.bar(x + width, UB_vals, width, label=r'$C_E^* + \beta_0$ (upper bound)',
           color='mediumseagreen', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f'K={k}' for k in Ks])
    ax.set_ylabel('Fundamental price')
    ax.set_title('American Call Bounds: $C_E^* \\leq C_A^* \\leq C_E^* + \\beta_0$')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    png_path = os.path.join(RESULTS_DIR, 'exp_9_bounds.png')
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    print(f'Plot saved to {png_path}')

    # ------------------------------------------------------------------
    # Return results for K=2.0 (default strike)
    # ------------------------------------------------------------------
    r_main = next(r for r in all_results if r['K'] == 2.0)

    print('\n--- Summary ---')
    print(f'  C_E^* (K=2.0)       : {r_main["C_E_star"]:.6f}')
    print(f'  C_A^* (K=2.0)       : {r_main["C_A_star"]:.6f}')
    print(f'  beta_0              : {r_main["beta"]:.6f}')
    print(f'  Lower bound ok      : {"PASS" if r_main["lower_bound_ok"] else "FAIL"}')
    print(f'  Upper bound ok      : {"PASS" if r_main["upper_bound_ok"] else "FAIL"}')
    print(f'  All strikes OK      : {"PASS" if all_strikes_ok else "FAIL"}')

    return {
        'C_E_star': r_main['C_E_star'],
        'C_A_star': r_main['C_A_star'],
        'beta': r_main['beta'],
        'lower_bound_ok': r_main['lower_bound_ok'],
        'upper_bound_ok': r_main['upper_bound_ok'],
        'all_strikes_bounds_ok': all_strikes_ok,
    }


if __name__ == '__main__':
    run_exp_9()
