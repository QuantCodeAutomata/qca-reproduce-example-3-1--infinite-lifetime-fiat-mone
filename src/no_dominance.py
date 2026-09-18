"""No-dominance checker for bubble-bearing assets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DominanceResult:
    """Outcome of a dominance check between two strategies.

    Attributes:
        is_dominated: True if strategy A is dominated by strategy B.
        dominator_cost: Initial cost of the dominating strategy (B).
        dominated_cost: Initial cost of the dominated strategy (A).
        payoff_dominated: State-wise payoffs of strategy A.
        payoff_dominator: State-wise payoffs of strategy B.
        violation_states: Indices of states where dominance is violated
            (i.e. payoff_a > payoff_b).  Empty if A is dominated.
    """

    is_dominated: bool
    dominator_cost: float
    dominated_cost: float
    payoff_dominated: np.ndarray
    payoff_dominator: np.ndarray
    violation_states: list[int]


def check_dominance(
    cost_a: float,
    payoff_a: np.ndarray,
    cost_b: float,
    payoff_b: np.ndarray,
    tol: float = 1e-10,
) -> DominanceResult:
    """Check whether strategy B dominates strategy A.

    Strategy B dominates strategy A if:
        1. cost_b <= cost_a  (B is at least as cheap), and
        2. payoff_b[i] >= payoff_a[i]  for all states i, and
        3. payoff_b[i] > payoff_a[i]   for at least one state i.

    Args:
        cost_a: Initial cost of strategy A.
        payoff_a: State-wise terminal payoffs of strategy A, shape (n,).
        cost_b: Initial cost of strategy B.
        payoff_b: State-wise terminal payoffs of strategy B, shape (n,).
        tol: Numerical tolerance for inequality comparisons.

    Returns:
        A DominanceResult describing whether B dominates A.
    """
    payoff_a = np.asarray(payoff_a, dtype=float)
    payoff_b = np.asarray(payoff_b, dtype=float)

    cost_ok = cost_b <= cost_a + tol
    payoff_weakly_better = np.all(payoff_b >= payoff_a - tol)
    payoff_strictly_better = np.any(payoff_b > payoff_a + tol)

    is_dominated = cost_ok and payoff_weakly_better and payoff_strictly_better

    # States where B does NOT weakly dominate A
    violation_states = list(np.where(payoff_b < payoff_a - tol)[0])

    return DominanceResult(
        is_dominated=is_dominated,
        dominator_cost=cost_b,
        dominated_cost=cost_a,
        payoff_dominated=payoff_a,
        payoff_dominator=payoff_b,
        violation_states=violation_states,
    )


def check_no_dominance(
    market_price: float,
    fundamental_price: float,
    market_payoffs: np.ndarray,
    fundamental_payoffs: np.ndarray,
) -> DominanceResult:
    """Check whether the overpriced (bubble-bearing) asset is dominated.

    Treats the fundamental replication strategy as the potential dominator of
    the market asset.  If the fundamental strategy costs less (fundamental_price
    <= market_price) and delivers at least the same payoff in every state, then
    the market asset is dominated.

    Args:
        market_price: Current market price of the asset.
        fundamental_price: Cost of the fundamental replication portfolio.
        market_payoffs: State-wise payoffs of the market asset.
        fundamental_payoffs: State-wise payoffs of the fundamental strategy.

    Returns:
        A DominanceResult with is_dominated=True if the market asset is
        dominated by the fundamental strategy.
    """
    return check_dominance(
        cost_a=market_price,
        payoff_a=np.asarray(market_payoffs, dtype=float),
        cost_b=fundamental_price,
        payoff_b=np.asarray(fundamental_payoffs, dtype=float),
    )


def bubble_creates_dominance(
    hat_S: float,
    S_star: float,
    payoffs: np.ndarray,
    fundamental_payoffs: np.ndarray,
) -> bool:
    """Return True if the bubble (hat_S > S_star) creates a dominance violation.

    A bubble creates a dominance violation when the cheaper fundamental
    strategy pays off at least as much in every state and strictly more in
    at least one state, so holding the overpriced asset is dominated.

    Args:
        hat_S: Current discounted market price of the asset.
        S_star: Fundamental (fair) price of the asset.
        payoffs: State-wise payoffs of the market asset.
        fundamental_payoffs: State-wise payoffs of the fundamental strategy.

    Returns:
        True if the market asset is dominated by the fundamental strategy.
    """
    if hat_S <= S_star:
        return False
    result = check_no_dominance(hat_S, S_star, payoffs, fundamental_payoffs)
    return result.is_dominated
