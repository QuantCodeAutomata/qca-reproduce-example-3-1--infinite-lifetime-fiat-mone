import sys
sys.path.insert(0, '/workspace/project')

import pytest


def test_bounded_maturity_g_sm():
    from exp.exp_5_bubble_maturity import run_exp_5
    results = run_exp_5()
    assert results['model_A_g_sm'], 'Bounded maturity should yield G-SM bubble'


def test_unbounded_maturity_infi_sm():
    from exp.exp_5_bubble_maturity import run_exp_5
    results = run_exp_5()
    assert results['model_B_infi_sm'], 'Unbounded maturity should yield infi-SM bubble'


def test_mixed_maturity_infi_sm():
    from exp.exp_5_bubble_maturity import run_exp_5
    results = run_exp_5()
    assert results['model_C_infi_sm'], 'Mixed maturity (P(tau=inf)>0) should yield infi-SM bubble'


def test_all_beta_nonneg():
    from exp.exp_5_bubble_maturity import run_exp_5
    results = run_exp_5()
    assert results['all_beta_nonneg'], 'All bubble values must be nonneg'
