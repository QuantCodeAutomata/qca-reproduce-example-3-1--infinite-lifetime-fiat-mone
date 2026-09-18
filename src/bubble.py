"""Bubble computation for discounted price processes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class BubbleResult:
    """Stores bubble decomposition data for a single time step.

    Attributes:
        t: Time index.
        hat_S: Discounted market price hat_S_t.
        S_star: Fundamental price S^*_t.
        beta: Bubble component beta_t = hat_S_t - S^*_t.
        inf_exp: inf_Q E_Q[beta_{t+1} | F_t].
        sup_exp: sup_Q E_Q[beta_{t+1} | F_t].
        residual_inf: R^I_t = beta_t - inf_Q E_Q[beta_{t+1} | F_t].
        residual_sup: R^G_t = beta_t - sup_Q E_Q[beta_{t+1} | F_t].
    """

    t: int
    hat_S: float
    S_star: float
    beta: float
    inf_exp: float
    sup_exp: float
    residual_inf: float
    residual_sup: float


def compute_fundamental_price(
    hat_S_t: np.ndarray,
    dividends: np.ndarray,
    Q_sup_fn: Callable[[np.ndarray], float],
    tau_finite: bool = True,
) -> np.ndarray:
    """Compute fundamental prices S^*_t by backward induction.

    For the case of zero dividends and tau = infinity (no terminal payoff),
    the fundamental price is identically zero.  For finite tau, S^*_T is
    the terminal payoff and earlier values are computed by backward induction
    using the supplied robust supremum operator.

    Args:
        hat_S_t: Discounted market prices, shape (T+1,).
        dividends: Dividend paid at each time step, shape (T+1,).
            Dividends at time t represent cash flows received at t.
        Q_sup_fn: A callable that accepts an array of continuation values
            at t+1 and returns sup_Q E_Q[V_{t+1} | F_t].
        tau_finite: If True, use hat_S_T as the terminal fundamental value
            and apply backward induction.  If False, return zeros.

    Returns:
        Array of shape (T+1,) with fundamental prices S^*_t.
    """
    T = len(hat_S_t) - 1
    S_star = np.zeros(T + 1)

    if not tau_finite:
        return S_star

    # Terminal condition: fundamental value equals market price at maturity.
    S_star[T] = hat_S_t[T]

    # Backward induction: S^*_t = dividend_t + sup_Q E_Q[S^*_{t+1}|F_t]
    for t in range(T - 1, -1, -1):
        continuation = Q_sup_fn(S_star[t + 1 : t + 2])
        S_star[t] = dividends[t] + continuation

    return S_star


def compute_bubble(hat_S: np.ndarray, S_star: np.ndarray) -> np.ndarray:
    """Compute the bubble component beta_t = hat_S_t - S^*_t.

    Args:
        hat_S: Discounted market prices, shape (T+1,).
        S_star: Fundamental prices, shape (T+1,).

    Returns:
        Array of shape (T+1,) with beta_t values.

    Raises:
        AssertionError: If any beta_t is negative (below tolerance).
    """
    beta = hat_S - S_star
    assert verify_nonnegativity(beta, "beta"), (
        f"Bubble component beta_t must be >= 0; min value = {beta.min():.6g}"
    )
    return beta


def compute_infi_supermartingale_residual(
    beta: np.ndarray,
    inf_next_exp: np.ndarray,
) -> np.ndarray:
    """Compute the infimum-supermartingale residual R^I_t = beta_t - inf_Q E[beta_{t+1}|F_t].

    A positive residual at t indicates that the bubble decreases on average
    under the worst-case (infimum) measure.

    Args:
        beta: Bubble values, shape (T+1,).
        inf_next_exp: inf_Q E_Q[beta_{t+1}|F_t] for t=0..T-1, shape (T,).

    Returns:
        Array of shape (T,) with R^I_t values.
    """
    return beta[:-1] - inf_next_exp


def compute_g_supermartingale_residual(
    beta: np.ndarray,
    sup_next_exp: np.ndarray,
) -> np.ndarray:
    """Compute the G-supermartingale residual R^G_t = beta_t - sup_Q E[beta_{t+1}|F_t].

    A positive residual at t indicates that the bubble decreases even under
    the best-case (supremum) measure.

    Args:
        beta: Bubble values, shape (T+1,).
        sup_next_exp: sup_Q E_Q[beta_{t+1}|F_t] for t=0..T-1, shape (T,).

    Returns:
        Array of shape (T,) with R^G_t values.
    """
    return beta[:-1] - sup_next_exp


def verify_nonnegativity(arr: np.ndarray, name: str, tol: float = 1e-10) -> bool:
    """Check that all elements of arr are >= -tol.

    Args:
        arr: Numeric array to check.
        name: Descriptive name used in error messages.
        tol: Absolute tolerance for near-zero negativity.

    Returns:
        True if all values >= -tol, False otherwise.
    """
    return bool(np.all(arr >= -tol))


def bubble_table(results: list[BubbleResult]) -> pd.DataFrame:
    """Format a list of BubbleResult objects as a tidy DataFrame.

    Args:
        results: List of BubbleResult instances, one per time step.

    Returns:
        DataFrame with columns matching BubbleResult fields, indexed by t.
    """
    rows = [
        {
            "t": r.t,
            "hat_S": r.hat_S,
            "S_star": r.S_star,
            "beta": r.beta,
            "inf_exp": r.inf_exp,
            "sup_exp": r.sup_exp,
            "residual_inf": r.residual_inf,
            "residual_sup": r.residual_sup,
        }
        for r in results
    ]
    return pd.DataFrame(rows).set_index("t")
