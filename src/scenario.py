"""Discrete-time pathwise scenario models for price processes."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ScenarioModel:
    """Configuration for a discrete-time pathwise scenario model.

    Attributes:
        T_max: Number of time steps.
        z_lower: Lower bound for the gross return multiplier Z_{t+1}.
        z_upper: Upper bound for the gross return multiplier Z_{t+1}.
        P0: Initial price level (numeraire); defaults to 1.0.
    """

    T_max: int
    z_lower: float
    z_upper: float
    P0: float = 1.0


def generate_price_levels(model: ScenarioModel, path_z: np.ndarray) -> np.ndarray:
    """Compute cumulative price levels P_t = P_0 * prod(Z_1, ..., Z_t).

    Args:
        model: A ScenarioModel instance defining bounds and P0.
        path_z: Array of shape (T_max,) containing Z_{t+1} values for t=0..T_max-1.

    Returns:
        Array of shape (T_max+1,) where index t holds P_t.
        P_0 = model.P0 and P_t = P_0 * Z_1 * ... * Z_t for t >= 1.
    """
    validate_z_path(model, path_z)
    prices = np.empty(model.T_max + 1)
    prices[0] = model.P0
    for t in range(1, model.T_max + 1):
        prices[t] = prices[t - 1] * path_z[t - 1]
    return prices


def discounted_price(P: np.ndarray) -> np.ndarray:
    """Compute the discounted (inverse) price hat_S_t = 1 / P_t.

    Args:
        P: Array of price levels, shape (T_max+1,).

    Returns:
        Array of the same shape with element-wise reciprocal.
    """
    return 1.0 / P


def validate_z_path(model: ScenarioModel, path_z: np.ndarray) -> None:
    """Assert that all Z values lie within [z_lower, z_upper].

    Args:
        model: A ScenarioModel instance.
        path_z: Array of Z_{t+1} values to validate.

    Raises:
        AssertionError: If any value falls outside the allowed range.
    """
    assert np.all(path_z >= model.z_lower) and np.all(path_z <= model.z_upper), (
        f"Z values must lie in [{model.z_lower}, {model.z_upper}]; "
        f"got min={path_z.min():.6g}, max={path_z.max():.6g}"
    )


def generate_scenarios(
    model: ScenarioModel, n_scenarios: int, seed: int = 42
) -> np.ndarray:
    """Randomly sample Z paths and return discounted price matrix.

    Args:
        model: A ScenarioModel instance.
        n_scenarios: Number of independent paths to generate.
        seed: Random seed for reproducibility.

    Returns:
        Array of shape (n_scenarios, T_max+1) where entry [i, t] = hat_S_t
        for scenario i.
    """
    rng = np.random.default_rng(seed)
    # Sample Z values uniformly in [z_lower, z_upper]
    Z = rng.uniform(model.z_lower, model.z_upper, size=(n_scenarios, model.T_max))

    hat_S = np.empty((n_scenarios, model.T_max + 1))
    for i in range(n_scenarios):
        P = generate_price_levels(model, Z[i])
        hat_S[i] = discounted_price(P)
    return hat_S
