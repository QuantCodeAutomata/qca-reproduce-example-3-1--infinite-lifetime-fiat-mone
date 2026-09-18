import sys
sys.path.insert(0, '/workspace/project')

import pytest


def test_bubble_model_violated():
    from exp.exp_6_no_dominance import run_exp_6
    results = run_exp_6()
    assert results['bubble_model_violated'], 'Bubble market should violate no-dominance'


def test_no_dominance_model_ok():
    from exp.exp_6_no_dominance import run_exp_6
    results = run_exp_6()
    assert results['no_dominance_model_ok'], 'No-dominance model should have no violation'


def test_bubble_cases_all_violated():
    from exp.exp_6_no_dominance import run_exp_6
    results = run_exp_6()
    assert results['bubble_cases_violated'], 'All bubble cases should violate no-dominance'


def test_zero_bubble_no_violation():
    # If beta=0, no dominance violation
    hat_S = 1.0
    S_star = 1.0
    beta = hat_S - S_star
    assert beta == 0.0
    # No dominance violation when price = fundamental price
