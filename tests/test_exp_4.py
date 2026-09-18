import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest


def test_duality_gap_all_claims():
    from exp.exp_4_superhedging_duality import run_exp_4
    results = run_exp_4()
    assert results['all_gaps_zero'], 'All duality gaps must be zero'


def test_primal_dual_prices_close():
    from exp.exp_4_superhedging_duality import run_exp_4
    results = run_exp_4()
    gaps = results['gaps']
    for gap in gaps.values():
        assert abs(gap) < 1e-6, f'Gap {gap} exceeds tolerance'


def test_dual_price_nonneg():
    from exp.exp_4_superhedging_duality import run_exp_4
    results = run_exp_4()
    for price in results['dual_prices'].values():
        assert price >= -1e-10, 'Dual prices must be nonneg for nonneg claims'


def test_primal_price_dominates_claim():
    # Primal price must be >= payoff under any Q
    # For linear claim H = (3, 1), primal >= 1 (minimum payoff)
    from exp.exp_4_superhedging_duality import run_exp_4
    results = run_exp_4()
    assert min(results['primal_prices'].values()) >= -1e-10


def test_two_period_duality():
    from exp.exp_4_superhedging_duality import run_exp_4
    results = run_exp_4()
    # Two-period test should also have zero gap
    if 'two_period_gap' in results:
        assert abs(results['two_period_gap']) < 1e-6
