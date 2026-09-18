import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest


def test_lower_bound_holds():
    from exp.exp_9_american_call import run_exp_9
    results = run_exp_9()
    assert results['lower_bound_ok'], 'C_E^* <= C_A^* must hold'


def test_upper_bound_holds():
    from exp.exp_9_american_call import run_exp_9
    results = run_exp_9()
    assert results['upper_bound_ok'], 'C_A^* <= C_E^* + beta must hold'


def test_american_ge_european():
    from exp.exp_9_american_call import run_exp_9
    results = run_exp_9()
    assert results['C_A_star'] >= results['C_E_star'] - 1e-10


def test_bubble_nonneg():
    from exp.exp_9_american_call import run_exp_9
    results = run_exp_9()
    assert results['beta'] >= -1e-10


def test_all_strikes_bounds():
    from exp.exp_9_american_call import run_exp_9
    results = run_exp_9()
    assert results['all_strikes_bounds_ok']


def test_call_payoff_nonneg():
    # (hat_S - K)^+ >= 0 always
    hat_S = np.array([3.2, 2.1, 1.9, 1.1])
    K = 2.0
    payoff = np.maximum(hat_S - K, 0)
    assert np.all(payoff >= 0)
    assert abs(payoff[0] - 1.2) < 1e-12
    assert abs(payoff[1] - 0.1) < 1e-12
    assert abs(payoff[2] - 0.0) < 1e-12
    assert abs(payoff[3] - 0.0) < 1e-12
