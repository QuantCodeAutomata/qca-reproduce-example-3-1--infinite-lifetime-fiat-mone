"""American option pricing via robust backward induction on finite event trees."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.filtration import backward_induction_inf, backward_induction_sup
from src.robust_expectation import interval_linear_extremum
from src.tree_builder import FiniteTree, get_nodes_at_time, get_terminal_nodes


@dataclass
class AmericanCallResult:
    """Results of the American call pricing and bound verification.

    Attributes:
        C_A_star: Fundamental American call price at the root node.
        C_E_star: Fundamental European call price at the root node.
        beta: Bubble component of the underlying at the root node
            (beta = hat_S_root - S^*_root).
        lower_bound_satisfied: True if C_E_star <= C_A_star (up to tolerance).
        upper_bound_satisfied: True if C_A_star <= C_E_star + beta (up to tolerance).
        node_values: Mapping from node_id to the American call value at that node.
        stopping_decisions: Mapping from node_id to ``'exercise'`` or ``'continue'``.
    """

    C_A_star: float
    C_E_star: float
    beta: float
    lower_bound_satisfied: bool
    upper_bound_satisfied: bool
    node_values: dict[int, float]
    stopping_decisions: dict[int, str]


def compute_european_call_fundamental(
    tree: FiniteTree,
    K: float,
) -> dict[int, float]:
    """Compute the robust European call fundamental price C^{E*}_t(K).

    C^{E*}_T = (hat_S_T - K)^+  at terminal nodes.
    C^{E*}_t = sup_Q E_Q[C^{E*}_{t+1} | F_t]  at earlier nodes,
    computed by backward induction via the supremum operator.

    Args:
        tree: A FiniteTree instance.
        K: Strike price.

    Returns:
        Mapping from every node_id to its European call fundamental value.
    """
    terminal_values: dict[int, float] = {
        n.node_id: max(n.hat_S - K, 0.0) for n in get_terminal_nodes(tree)
    }
    return backward_induction_sup(tree, terminal_values)


def compute_american_call_fundamental(
    tree: FiniteTree,
    K: float,
) -> dict[int, float]:
    """Compute the robust American call fundamental price C^{A*}_t(K).

    At terminal nodes: C^{A*}_T = (hat_S_T - K)^+.
    At internal nodes: C^{A*}_t = max((hat_S_t - K)^+, robust_sup_continuation),
    where the continuation value is sup_Q E_Q[C^{A*}_{t+1} | F_t].

    The backward induction is performed time step by time step so that the
    early-exercise check can be incorporated at each node.

    Args:
        tree: A FiniteTree instance.
        K: Strike price.

    Returns:
        Mapping from every node_id to its American call fundamental value.
    """
    values: dict[int, float] = {
        n.node_id: max(n.hat_S - K, 0.0) for n in get_terminal_nodes(tree)
    }

    for t in range(tree.T - 1, -1, -1):
        for node in get_nodes_at_time(tree, t):
            nid = node.node_id
            children = node.children_ids
            theta_lo, theta_hi = tree.Q_intervals[nid]
            v_children = np.array([values[c] for c in children])

            if len(children) == 2:
                a = float(v_children[1])
                b = float(v_children[0] - v_children[1])
                sup_cont, _ = interval_linear_extremum(
                    a, b, (theta_lo, theta_hi), mode="sup"
                )
            else:
                from src.robust_expectation import robust_sup_linear
                n_c = len(children)
                sup_cont = robust_sup_linear(
                    v_children,
                    np.zeros(n_c),
                    np.ones(n_c),
                )

            exercise_value = max(node.hat_S - K, 0.0)
            values[nid] = max(exercise_value, sup_cont)

    return values


def verify_american_call_bounds(
    tree: FiniteTree,
    K: float,
    beta_root: float,
) -> AmericanCallResult:
    """Verify the bounds C^{E*} <= C^{A*} <= C^{E*} + beta at the root.

    Also records node-level stopping decisions (``'exercise'`` vs
    ``'continue'``) based on whether the early-exercise value exceeds the
    robust continuation.

    Args:
        tree: A FiniteTree instance.
        K: Strike price.
        beta_root: Bubble component beta_0 = hat_S_0 - S^*_0 at the root.

    Returns:
        An AmericanCallResult with prices, bounds, and stopping decisions.
    """
    tol = 1e-8
    eu_values = compute_european_call_fundamental(tree, K)
    am_values = compute_american_call_fundamental(tree, K)

    root_nodes = [n for n in tree.nodes.values() if n.time == 0]
    root_id = root_nodes[0].node_id

    C_E_star = eu_values[root_id]
    C_A_star = am_values[root_id]

    lower_ok = C_E_star <= C_A_star + tol
    upper_ok = C_A_star <= C_E_star + beta_root + tol

    # Determine stopping decisions at each internal node
    stopping: dict[int, str] = {}
    terminal_ids = {n.node_id for n in get_terminal_nodes(tree)}
    for node in tree.nodes.values():
        if node.node_id in terminal_ids:
            stopping[node.node_id] = "exercise"
            continue
        children = node.children_ids
        theta_lo, theta_hi = tree.Q_intervals[node.node_id]
        v_children = np.array([am_values[c] for c in children])

        if len(children) == 2:
            a = float(v_children[1])
            b = float(v_children[0] - v_children[1])
            sup_cont, _ = interval_linear_extremum(
                a, b, (theta_lo, theta_hi), mode="sup"
            )
        else:
            from src.robust_expectation import robust_sup_linear
            sup_cont = robust_sup_linear(v_children, np.zeros(len(children)), np.ones(len(children)))

        exercise_value = max(node.hat_S - K, 0.0)
        stopping[node.node_id] = "exercise" if exercise_value >= sup_cont - tol else "continue"

    return AmericanCallResult(
        C_A_star=C_A_star,
        C_E_star=C_E_star,
        beta=beta_root,
        lower_bound_satisfied=lower_ok,
        upper_bound_satisfied=upper_ok,
        node_values=am_values,
        stopping_decisions=stopping,
    )


def compute_underlying_fundamental(tree: FiniteTree) -> dict[int, float]:
    """Compute S^*_t = sup_Q E_Q[hat_S_T | F_t] via backward induction.

    Terminal values are hat_S at each leaf node.  Backward induction uses the
    supremum operator at every internal node.

    Args:
        tree: A FiniteTree instance.

    Returns:
        Mapping from every node_id to its fundamental price S^*_t.
    """
    terminal_values: dict[int, float] = {
        n.node_id: n.hat_S for n in get_terminal_nodes(tree)
    }
    return backward_induction_sup(tree, terminal_values)
