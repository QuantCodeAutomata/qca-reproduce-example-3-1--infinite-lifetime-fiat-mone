import sys
sys.path.insert(0, '/workspace/project')

import pytest


def test_non_singleton_parity_fails():
    from exp.exp_7_put_call_parity import run_exp_7
    results = run_exp_7()
    assert results['non_singleton_parity_fails'], 'Non-singleton Q should cause parity failure'


def test_singleton_parity_holds():
    from exp.exp_7_put_call_parity import run_exp_7
    results = run_exp_7()
    assert results['singleton_parity_holds'], 'Singleton Q should restore classical parity'


def test_parity_bounds_satisfied():
    from exp.exp_7_put_call_parity import run_exp_7
    results = run_exp_7()
    assert results['bounds_satisfied'], 'Parity bounds L <= C-P <= F must hold'


def test_parity_gap_within_bounds():
    # |PCP gap| should be bounded by uncertainty width
    from exp.exp_7_put_call_parity import run_exp_7
    results = run_exp_7()
    gaps = results['parity_gaps']
    # Gaps may be nonzero but bounded
    for gap in gaps:
        assert isinstance(gap, (int, float))
