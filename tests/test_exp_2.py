import sys
sys.path.insert(0, '/workspace/project')

from fractions import Fraction
import pytest


def test_exact_beta_values():
    # beta_1(omega_1) = 1.5, beta_1(omega_2) = 0.5, beta_0 = 1
    from exp.exp_2_infi_supermartingale import run_exp_2
    results = run_exp_2()
    assert abs(float(results['beta_1_up']) - 1.5) < 1e-12
    assert abs(float(results['beta_1_down']) - 0.5) < 1e-12


def test_inf_exp_interval_1():
    from exp.exp_2_infi_supermartingale import run_exp_2
    results = run_exp_2()
    assert abs(float(results['inf_exp_interval_1']) - 0.7) < 1e-12


def test_inf_exp_interval_2():
    from exp.exp_2_infi_supermartingale import run_exp_2
    results = run_exp_2()
    assert abs(float(results['inf_exp_interval_2']) - 1.0) < 1e-12


def test_residual_interval_1():
    from exp.exp_2_infi_supermartingale import run_exp_2
    results = run_exp_2()
    assert abs(float(results['residual_1']) - 0.3) < 1e-12


def test_residual_interval_2():
    from exp.exp_2_infi_supermartingale import run_exp_2
    results = run_exp_2()
    assert abs(float(results['residual_2']) - 0.0) < 1e-12


def test_infi_sm_holds_both_intervals():
    from exp.exp_2_infi_supermartingale import run_exp_2
    results = run_exp_2()
    assert results['infi_sm_holds_1']
    assert results['infi_sm_holds_2']


def test_corrected_formula():
    # E_Q[beta_1] = 0.5 + theta_1 (not some other expression)
    beta_up = Fraction(3, 2)    # 1.5
    beta_down = Fraction(1, 2)  # 0.5
    theta = Fraction(1, 3)
    E = beta_up * theta + beta_down * (1 - theta)
    expected = Fraction(1, 2) + theta
    assert E == expected


def test_edge_theta_boundary():
    # At theta=0.2 (left boundary of interval 1), inf is attained
    theta_l = Fraction(1, 5)
    E_at_left = Fraction(1, 2) + theta_l
    assert E_at_left == Fraction(7, 10)  # 0.7
