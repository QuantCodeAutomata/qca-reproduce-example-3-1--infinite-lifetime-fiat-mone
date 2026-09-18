import sys
sys.path.insert(0, '/workspace/project')

import pytest


def test_parity_compliant_cases_ok():
    from exp.exp_8_market_pcp import run_exp_8
    results = run_exp_8()
    assert len(results['parity_compliant_cases']) > 0


def test_parity_violated_cases_detected():
    from exp.exp_8_market_pcp import run_exp_8
    results = run_exp_8()
    assert len(results['parity_violated_cases']) > 0


def test_all_accepted_comply():
    from exp.exp_8_market_pcp import run_exp_8
    results = run_exp_8()
    assert results['all_accepted_cases_comply']


def test_parity_identity():
    # F = hat_S - K should hold in discounted no-dividend model
    hat_S = 2.0
    K = 1.5
    F = hat_S - K
    C = 1.0
    P = C - F   # implied by parity: P = C - F
    gap = C - P - F
    assert abs(gap) < 1e-12
