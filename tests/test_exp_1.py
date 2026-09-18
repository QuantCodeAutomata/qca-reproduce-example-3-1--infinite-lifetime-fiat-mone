import sys
sys.path.insert(0, '/workspace/project')

from fractions import Fraction
import numpy as np
import pytest


def test_fiat_money_s_star_is_zero():
    # S_t^* should be 0 for all t (no dividends, no finite liquidation)
    from exp.exp_1_fiat_money import run_exp_1
    results = run_exp_1()
    assert results['all_S_star_zero'], 'S_t^* should be zero for fiat money'


def test_fiat_money_beta_positive():
    from exp.exp_1_fiat_money import run_exp_1
    results = run_exp_1()
    assert results['all_beta_positive'], 'beta_t should be strictly positive'


def test_fiat_money_infi_supermartingale():
    from exp.exp_1_fiat_money import run_exp_1
    results = run_exp_1()
    assert results['verified_infi_supermartingale'], 'infi-supermartingale inequality must hold'


def test_fiat_money_residuals_nonneg():
    from exp.exp_1_fiat_money import run_exp_1
    results = run_exp_1()
    assert results['residuals_nonneg'], 'infi-SM residuals must be nonneg'


def test_hat_S_formula():
    # hat_S_t = 1/P_t with P_t = prod of Z_i
    z_lower, z_upper = 0.8, 1.2
    z_path = np.array([1.1, 0.9, 1.1, 0.9])
    P = np.ones(5)
    for i in range(4):
        P[i + 1] = P[i] * z_path[i]
    hat_S = 1.0 / P
    assert np.all(hat_S > 0)
    assert abs(hat_S[0] - 1.0) < 1e-12


def test_infi_sm_residual_formula():
    # R_t^I = beta_t * (1 - 1/z_upper) for fiat money
    z_upper = 1.2
    beta_t = 1.5
    inf_exp = beta_t / z_upper
    residual = beta_t - inf_exp
    assert residual >= 0
    assert abs(residual - beta_t * (1 - 1 / z_upper)) < 1e-12


def test_sup_exp_can_exceed_beta():
    # When z_lower < 1, sup_Q E[beta_{t+1}] = beta_t / z_lower > beta_t
    z_lower = 0.8
    beta_t = 1.0
    sup_exp = beta_t / z_lower
    assert sup_exp > beta_t


def test_empty_z_path_edge_case():
    # Edge case: zero steps
    P = np.array([1.0])
    hat_S = 1.0 / P
    assert hat_S[0] == 1.0
