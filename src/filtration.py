"""Filtration atom construction and backward induction on finite event trees."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.robust_expectation import interval_linear_extremum
from src.tree_builder import FiniteTree, TreeNode, get_nodes_at_time

if TYPE_CHECKING:
    pass


def get_filtration_atoms(tree: FiniteTree, t: int) -> list[list[int]]:
    """Return the filtration atoms at time t.

    Each atom is the set of terminal node_ids that can be reached from a
    single time-t node.  For a non-recombining tree, this is determined by
    a depth-first traversal from every node at time t to the leaves.

    Args:
        tree: A FiniteTree instance.
        t: The time step whose sigma-algebra atoms are requested.

    Returns:
        A list of atoms; each atom is a list of reachable node_ids at time t
        (i.e. the node itself), grouped by their common ancestor at time t.
        For consistency, each atom contains the node_ids of the nodes at
        time t (one per atom), not just the leaves — the atom boundary is
        defined by which time-t node is the ancestor.
    """
    nodes_at_t = get_nodes_at_time(tree, t)
    atoms: list[list[int]] = []
    for node in sorted(nodes_at_t, key=lambda n: n.node_id):
        descendants = _collect_descendants(tree, node.node_id)
        atoms.append(descendants)
    return atoms


def _collect_descendants(tree: FiniteTree, node_id: int) -> list[int]:
    """DFS-collect node_id itself and all descendant node_ids.

    Args:
        tree: A FiniteTree instance.
        node_id: Starting node.

    Returns:
        Sorted list of node_ids reachable from (and including) node_id.
    """
    result: list[int] = []
    stack = [node_id]
    while stack:
        nid = stack.pop()
        result.append(nid)
        stack.extend(tree.nodes[nid].children_ids)
    return sorted(result)


def conditional_prob_path(tree: FiniteTree, path: list[int]) -> float:
    """Compute the path probability as the product of reference transition probabilities.

    Each internal node n in ``path`` (except the last) contributes the
    transition probability from n to its next node.  The reference probability
    is taken as the midpoint of the Q_interval at n.

    The child is the next element of ``path``; its index among the parent's
    children_ids determines which probability is used:
        - First child  → theta  (midpoint of [theta_lower, theta_upper])
        - Second child → 1 - theta

    Args:
        tree: A FiniteTree instance.
        path: Ordered list of node_ids from root to leaf.

    Returns:
        Product of reference transition probabilities along the path.
    """
    prob = 1.0
    for k in range(len(path) - 1):
        parent_id = path[k]
        child_id = path[k + 1]
        node = tree.nodes[parent_id]
        theta_lo, theta_hi = tree.Q_intervals[parent_id]
        theta = 0.5 * (theta_lo + theta_hi)          # reference midpoint

        child_index = node.children_ids.index(child_id)
        if child_index == 0:
            prob *= theta
        else:
            prob *= 1.0 - theta
    return prob


def backward_induction_sup(
    tree: FiniteTree,
    terminal_values: dict[int, float],
) -> dict[int, float]:
    """Compute sup_{Q in Q} E_Q[V_T | F_t] at every node by backward induction.

    At each internal node n with children c_1, c_2 and Q_interval
    [theta_lower, theta_upper]:

        V(n) = sup_{theta in [theta_lo, theta_hi]}
                   theta * V(c_1) + (1 - theta) * V(c_2)

    which is maximised at an endpoint of the interval (linear in theta).

    Args:
        tree: A FiniteTree instance.
        terminal_values: Mapping from terminal node_id to payoff value.

    Returns:
        Mapping from every node_id to its robust-sup conditional value.
    """
    values: dict[int, float] = dict(terminal_values)

    # Process time steps from T-1 down to 0
    for t in range(tree.T - 1, -1, -1):
        for node in get_nodes_at_time(tree, t):
            nid = node.node_id
            children = node.children_ids
            if not children:
                # Leaf node (shouldn't happen for t < T, but be safe)
                continue
            theta_lo, theta_hi = tree.Q_intervals[nid]
            v_vals = np.array([values[c] for c in children])

            if len(children) == 2:
                # Linear in theta: a + b*theta
                a = float(v_vals[1])
                b = float(v_vals[0] - v_vals[1])
                sup_val, _ = interval_linear_extremum(
                    a, b, (theta_lo, theta_hi), mode="sup"
                )
                values[nid] = sup_val
            else:
                # More than two children: use LP via robust_sup_linear
                from src.robust_expectation import robust_sup_linear

                n_c = len(children)
                probs_lower = np.full(n_c, 0.0)
                probs_upper = np.full(n_c, 1.0)
                # Respect theta_lower / theta_upper only for first child
                probs_lower[0] = theta_lo
                probs_upper[0] = theta_hi
                values[nid] = robust_sup_linear(v_vals, probs_lower, probs_upper)

    return values


def backward_induction_inf(
    tree: FiniteTree,
    terminal_values: dict[int, float],
) -> dict[int, float]:
    """Compute inf_{Q in Q} E_Q[V_T | F_t] at every node by backward induction.

    Mirrors :func:`backward_induction_sup` but minimises at each step.

    Args:
        tree: A FiniteTree instance.
        terminal_values: Mapping from terminal node_id to payoff value.

    Returns:
        Mapping from every node_id to its robust-inf conditional value.
    """
    values: dict[int, float] = dict(terminal_values)

    for t in range(tree.T - 1, -1, -1):
        for node in get_nodes_at_time(tree, t):
            nid = node.node_id
            children = node.children_ids
            if not children:
                continue
            theta_lo, theta_hi = tree.Q_intervals[nid]
            v_vals = np.array([values[c] for c in children])

            if len(children) == 2:
                a = float(v_vals[1])
                b = float(v_vals[0] - v_vals[1])
                inf_val, _ = interval_linear_extremum(
                    a, b, (theta_lo, theta_hi), mode="inf"
                )
                values[nid] = inf_val
            else:
                from src.robust_expectation import robust_inf_linear

                n_c = len(children)
                probs_lower = np.full(n_c, 0.0)
                probs_upper = np.full(n_c, 1.0)
                probs_lower[0] = theta_lo
                probs_upper[0] = theta_hi
                values[nid] = robust_inf_linear(v_vals, probs_lower, probs_upper)

    return values
