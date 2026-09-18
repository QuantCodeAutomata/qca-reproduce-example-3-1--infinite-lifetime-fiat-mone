"""Finite-state tree construction for discrete-time asset pricing models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class TreeNode:
    """A single node in a finite event tree.

    Attributes:
        node_id: Unique integer identifier.
        time: Time step t at which this node lives.
        parent_id: node_id of the parent, or None for the root.
        children_ids: Ordered list of node_ids for the children of this node.
        hat_S: Discounted asset price hat_S_t at this node.
        dividend: Cash dividend paid at this node; defaults to 0.0.
        state_prob: Reference probability of reaching this node; defaults to 1.0.
    """

    node_id: int
    time: int
    parent_id: Optional[int]
    children_ids: list[int]
    hat_S: float
    dividend: float = 0.0
    state_prob: float = 1.0


@dataclass
class FiniteTree:
    """A finite event tree with interval ambiguity over transition probabilities.

    Attributes:
        nodes: Mapping from node_id to TreeNode.
        T: Horizon (maximum time step).
        Q_intervals: Mapping from node_id to (theta_lower, theta_upper),
            the interval for the probability of transitioning to the *first*
            child of that node (so the probability of the second child is
            1 - theta in a binary branching tree).
    """

    nodes: dict[int, TreeNode]
    T: int
    Q_intervals: dict[int, tuple[float, float]]


def build_one_period_tree(
    hat_S0: float,
    hat_S1_up: float,
    hat_S1_down: float,
    theta_lower: float,
    theta_upper: float,
) -> FiniteTree:
    """Build a one-step, two-state event tree.

    Node layout:
        0  (root, t=0)  →  1 (up, t=1)
                         →  2 (down, t=1)

    The interval [theta_lower, theta_upper] constrains the probability of
    moving to the *up* node (node 1).

    Args:
        hat_S0: Discounted price at the root node.
        hat_S1_up: Discounted price in the up state at t=1.
        hat_S1_down: Discounted price in the down state at t=1.
        theta_lower: Lower bound on probability of the up move.
        theta_upper: Upper bound on probability of the up move.

    Returns:
        A FiniteTree with T=1 and three nodes.
    """
    root = TreeNode(node_id=0, time=0, parent_id=None, children_ids=[1, 2], hat_S=hat_S0)
    up = TreeNode(node_id=1, time=1, parent_id=0, children_ids=[], hat_S=hat_S1_up)
    down = TreeNode(node_id=2, time=1, parent_id=0, children_ids=[], hat_S=hat_S1_down)

    nodes = {0: root, 1: up, 2: down}
    Q_intervals = {0: (theta_lower, theta_upper)}
    return FiniteTree(nodes=nodes, T=1, Q_intervals=Q_intervals)


def build_two_period_tree(
    hat_S0: float,
    hat_S1: list[float],
    hat_S2: list[list[float]],
    theta_lower: float,
    theta_upper: float,
) -> FiniteTree:
    """Build a non-recombining two-period, two-state event tree.

    Node layout (node_id in parentheses):
        t=0: (0)
        t=1: (1) [up from 0]  (2) [down from 0]
        t=2: (3) [up from 1]  (4) [down from 1]
             (5) [up from 2]  (6) [down from 2]

    The same interval [theta_lower, theta_upper] is applied at every
    non-terminal node for the probability of the *first* (up) child.

    Args:
        hat_S0: Discounted price at the root.
        hat_S1: List of length 2 with discounted prices at t=1:
            hat_S1[0]=up price, hat_S1[1]=down price.
        hat_S2: List of 2 sublists, each of length 2:
            hat_S2[i][j] is the price at the j-th child of the i-th t=1 node.
        theta_lower: Lower bound on transition probability to first child.
        theta_upper: Upper bound on transition probability to first child.

    Returns:
        A FiniteTree with T=2 and seven nodes.
    """
    nodes: dict[int, TreeNode] = {}
    Q_intervals: dict[int, tuple[float, float]] = {}

    # Root (node 0, t=0)
    nodes[0] = TreeNode(node_id=0, time=0, parent_id=None, children_ids=[1, 2], hat_S=hat_S0)
    Q_intervals[0] = (theta_lower, theta_upper)

    # t=1 nodes (1, 2)
    for i, price in enumerate(hat_S1):
        nid = i + 1                          # 1 or 2
        child_ids = [3 + 2 * i, 3 + 2 * i + 1]
        nodes[nid] = TreeNode(
            node_id=nid, time=1, parent_id=0, children_ids=child_ids, hat_S=price
        )
        Q_intervals[nid] = (theta_lower, theta_upper)

    # t=2 nodes (3..6)
    for i in range(2):          # parent index at t=1
        for j in range(2):      # child index
            nid = 3 + 2 * i + j
            nodes[nid] = TreeNode(
                node_id=nid,
                time=2,
                parent_id=i + 1,
                children_ids=[],
                hat_S=hat_S2[i][j],
            )

    return FiniteTree(nodes=nodes, T=2, Q_intervals=Q_intervals)


def get_nodes_at_time(tree: FiniteTree, t: int) -> list[TreeNode]:
    """Return all nodes that live at time step t.

    Args:
        tree: A FiniteTree instance.
        t: The time step to filter on.

    Returns:
        List of TreeNode objects at time t, ordered by node_id.
    """
    return [node for node in tree.nodes.values() if node.time == t]


def get_terminal_nodes(tree: FiniteTree) -> list[TreeNode]:
    """Return all leaf (terminal) nodes of the tree.

    Args:
        tree: A FiniteTree instance.

    Returns:
        List of TreeNode objects at time T, ordered by node_id.
    """
    return get_nodes_at_time(tree, tree.T)


def tree_to_dataframe(tree: FiniteTree) -> pd.DataFrame:
    """Convert a FiniteTree to a tidy DataFrame for display.

    Args:
        tree: A FiniteTree instance.

    Returns:
        DataFrame with one row per node and columns:
        node_id, time, parent_id, children_ids, hat_S, dividend,
        state_prob, theta_lower, theta_upper.
    """
    rows = []
    for nid, node in sorted(tree.nodes.items()):
        interval = tree.Q_intervals.get(nid, (np.nan, np.nan))
        rows.append(
            {
                "node_id": node.node_id,
                "time": node.time,
                "parent_id": node.parent_id,
                "children_ids": node.children_ids,
                "hat_S": node.hat_S,
                "dividend": node.dividend,
                "state_prob": node.state_prob,
                "theta_lower": interval[0],
                "theta_upper": interval[1],
            }
        )
    return pd.DataFrame(rows).set_index("node_id")
