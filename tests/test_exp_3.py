import sys
sys.path.insert(0, '/workspace/project')

import pytest


def test_sup_exp_interval_1():
    from exp.exp_3_g_supermartingale import run_exp_3
    results = run_exp_3()
    assert abs(float(results['sup_exp_interval_1']) - 0.9) < 1e-12


def test_sup_exp_interval_2():
    from exp.exp_3_g_supermartingale import run_exp_3
    results = run_exp_3()
    assert abs(float(results['sup_exp_interval_2']) - 1.0) < 1e-12


def test_residual_interval_1():
    from exp.exp_3_g_supermartingale import run_exp_3
    results = run_exp_3()
    assert abs(float(results['residual_1']) - 0.1) < 1e-12


def test_residual_interval_2():
    from exp.exp_3_g_supermartingale import run_exp_3
    results = run_exp_3()
    assert abs(float(results['residual_2']) - 0.0) < 1e-12


def test_g_sm_holds_both_intervals():
    from exp.exp_3_g_supermartingale import run_exp_3
    results = run_exp_3()
    assert results['g_sm_holds_1']
    assert results['g_sm_holds_2']


def test_sup_at_right_endpoint():
    # E_Q[beta_1]=0.5+theta is increasing, so sup at right endpoint
    from fractions import Fraction
    theta_u1 = Fraction(2, 5)  # 0.4
    theta_u2 = Fraction(1, 2)  # 0.5
    sup1 = Fraction(1, 2) + theta_u1
    sup2 = Fraction(1, 2) + theta_u2
    assert sup1 == Fraction(9, 10)   # 0.9
    assert sup2 == Fraction(1, 1)    # 1.0


def test_g_sm_residual_nonneg():
    # beta_0 >= sup_Q E => residual >= 0
    from exp.exp_3_g_supermartingale import run_exp_3
    results = run_exp_3()
    assert float(results['residual_1']) >= 0
    assert float(results['residual_2']) >= 0
