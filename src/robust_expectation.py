"""Robust (nonlinear) conditional expectations under ambiguous probabilities."""

from __future__ import annotations

import cvxpy as cp
import numpy as np


def robust_sup_linear(
    values: np.ndarray,
    probs_lower: np.ndarray,
    probs_upper: np.ndarray,
) -> float:
    """Compute sup_{Q in Q} E_Q[f] via LP with interval probability constraints.

    The ambiguity set Q consists of probability vectors q satisfying:
        probs_lower[i] <= q[i] <= probs_upper[i]  for all i,
        sum(q) = 1.

    The objective is to maximise sum_i q[i] * values[i].

    Args:
        values: Payoff values f(omega_i) for each state i, shape (n,).
        probs_lower: Lower bounds on q[i], shape (n,).
        probs_upper: Upper bounds on q[i], shape (n,).

    Returns:
        Supremum of E_Q[f] over the ambiguity set, or np.inf if infeasible.
    """
    n = len(values)
    q = cp.Variable(n)
    objective = cp.Maximize(values @ q)
    constraints = [
        q >= probs_lower,
        q <= probs_upper,
        cp.sum(q) == 1,
    ]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return np.inf
    return float(prob.value)


def robust_inf_linear(
    values: np.ndarray,
    probs_lower: np.ndarray,
    probs_upper: np.ndarray,
) -> float:
    """Compute inf_{Q in Q} E_Q[f] via LP with interval probability constraints.

    Args:
        values: Payoff values f(omega_i) for each state i, shape (n,).
        probs_lower: Lower bounds on q[i], shape (n,).
        probs_upper: Upper bounds on q[i], shape (n,).

    Returns:
        Infimum of E_Q[f] over the ambiguity set, or -np.inf if infeasible.
    """
    n = len(values)
    q = cp.Variable(n)
    objective = cp.Minimize(values @ q)
    constraints = [
        q >= probs_lower,
        q <= probs_upper,
        cp.sum(q) == 1,
    ]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return -np.inf
    return float(prob.value)


def robust_sup_endpoint(
    values: np.ndarray,
    theta_lower: float,
    theta_upper: float,
) -> tuple[float, float]:
    """Compute the supremum of E_Q[f] over a two-state interval model.

    E_Q[f] = values[0] * theta + values[1] * (1 - theta)
    with theta in [theta_lower, theta_upper].

    Args:
        values: Array of length 2: [f(state_1), f(state_2)].
        theta_lower: Minimum probability assigned to state 1.
        theta_upper: Maximum probability assigned to state 1.

    Returns:
        (sup_value, theta_opt): The supremum and the maximising theta.
    """
    # E_Q[f] = values[1] + (values[0] - values[1]) * theta  — linear in theta.
    a = float(values[1])
    b = float(values[0] - values[1])
    return interval_linear_extremum(a, b, (theta_lower, theta_upper), mode="sup")


def robust_inf_endpoint(
    values: np.ndarray,
    theta_lower: float,
    theta_upper: float,
) -> tuple[float, float]:
    """Compute the infimum of E_Q[f] over a two-state interval model.

    E_Q[f] = values[0] * theta + values[1] * (1 - theta)
    with theta in [theta_lower, theta_upper].

    Args:
        values: Array of length 2: [f(state_1), f(state_2)].
        theta_lower: Minimum probability assigned to state 1.
        theta_upper: Maximum probability assigned to state 1.

    Returns:
        (inf_value, theta_opt): The infimum and the minimising theta.
    """
    a = float(values[1])
    b = float(values[0] - values[1])
    return interval_linear_extremum(a, b, (theta_lower, theta_upper), mode="inf")


def expectation_two_state(values: np.ndarray, theta: float) -> float:
    """Compute E_Q[f] = values[0]*theta + values[1]*(1-theta).

    Args:
        values: Array of length 2: [f(state_1), f(state_2)].
        theta: Probability of state 1.

    Returns:
        The expected value of f under Q parameterised by theta.
    """
    return float(values[0]) * theta + float(values[1]) * (1.0 - theta)


def interval_linear_extremum(
    a: float,
    b: float,
    interval: tuple[float, float],
    mode: str,
) -> tuple[float, float]:
    """Find the extremum of the linear function a + b*theta over [l, u].

    Because the function is affine in theta, the extremum is always attained
    at an endpoint of the interval.

    Args:
        a: Constant term of the linear function.
        b: Coefficient of theta.
        interval: (l, u) — the closed interval for theta.
        mode: ``'sup'`` to maximise or ``'inf'`` to minimise.

    Returns:
        (extremum_value, theta_opt): Value of the function at the optimum and
        the corresponding theta.

    Raises:
        ValueError: If mode is not ``'sup'`` or ``'inf'``.
    """
    l, u = interval
    val_l = a + b * l
    val_u = a + b * u

    if mode == "sup":
        if val_l >= val_u:
            return (val_l, l)
        return (val_u, u)
    elif mode == "inf":
        if val_l <= val_u:
            return (val_l, l)
        return (val_u, u)
    else:
        raise ValueError(f"mode must be 'sup' or 'inf', got '{mode}'")
