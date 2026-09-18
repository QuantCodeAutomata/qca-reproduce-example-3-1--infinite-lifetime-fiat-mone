"""LP-based super-hedging for contingent claims on finite event trees."""

from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

from src.filtration import backward_induction_sup
from src.tree_builder import FiniteTree, get_nodes_at_time, get_terminal_nodes


@dataclass
class SuperhedgePrimalResult:
    """Output of the super-hedging LP.

    Attributes:
        primal_price: Minimum initial capital needed to super-replicate the claim.
        pi_strategy: Mapping from node_id (non-terminal) to the risky-asset
            holding pi at that node.
        gap: Absolute duality gap |primal_price - dual_price|.
        dual_price: Upper bound on the claim value via the dual (robust expectation).
    """

    primal_price: float
    pi_strategy: dict[int, float]
    gap: float
    dual_price: float


def compute_dual_price(tree: FiniteTree, claim: dict[int, float]) -> float:
    """Compute the dual super-hedging price sup_{Q in Q} E_Q[H].

    For any tree topology, this is computed by backward induction using the
    robust supremum operator at each node.

    Args:
        tree: A FiniteTree instance.
        claim: Mapping from terminal node_id to claim payoff H(omega).

    Returns:
        The dual price as a float.
    """
    values = backward_induction_sup(tree, claim)
    root_id = _get_root_id(tree)
    return float(values[root_id])


def solve_superhedge_lp(
    tree: FiniteTree,
    claim: dict[int, float],
) -> SuperhedgePrimalResult:
    """Formulate and solve the primal super-hedging LP.

    The portfolio consists of a risk-free bond (numeraire) and one risky
    asset with discounted price hat_S.  At every non-terminal node n the
    investor chooses a holding pi_n >= 0 in the risky asset.

    Self-financing / terminal domination constraints:
        For each child c of node n:
            V(n) + pi_n * (hat_S(c) - hat_S(n)) >= claim(c)   [if c is terminal]
            V(n) + pi_n * (hat_S(c) - hat_S(n)) >= V(c)       [if c is internal]

    where V(n) is the portfolio value (cash position + hat_S gains) at node n.
    The initial value is x = V(root).  We minimise x.

    Args:
        tree: A FiniteTree instance.
        claim: Mapping from terminal node_id to claim payoff H(omega).

    Returns:
        A SuperhedgePrimalResult with the optimal primal price, strategy,
        dual price, and duality gap.
    """
    terminal_ids = {n.node_id for n in get_terminal_nodes(tree)}
    internal_nodes = [
        n for n in tree.nodes.values() if n.node_id not in terminal_ids
    ]

    # Decision variables: portfolio value V at every non-terminal node
    V_vars: dict[int, cp.Variable] = {n.node_id: cp.Variable(name=f"V_{n.node_id}")
                                       for n in internal_nodes}
    # Risky-asset holdings: one per non-terminal node
    pi_vars: dict[int, cp.Variable] = {n.node_id: cp.Variable(
        nonneg=True, name=f"pi_{n.node_id}"
    ) for n in internal_nodes}

    constraints: list[cp.Constraint] = []

    for node in internal_nodes:
        nid = node.node_id
        V_n = V_vars[nid]
        pi_n = pi_vars[nid]
        hat_S_n = node.hat_S

        for child_id in node.children_ids:
            child = tree.nodes[child_id]
            hat_S_c = child.hat_S
            gain = pi_n * (hat_S_c - hat_S_n)

            if child_id in terminal_ids:
                # Terminal domination
                constraints.append(V_n + gain >= claim[child_id])
            else:
                # Self-financing: value must cover continuation
                constraints.append(V_n + gain >= V_vars[child_id])

    root_id = _get_root_id(tree)
    objective = cp.Minimize(V_vars[root_id])
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(
            f"Super-hedging LP did not converge; status: {prob.status}"
        )

    primal_price = float(V_vars[root_id].value)
    pi_strategy = {nid: float(pi_vars[nid].value) for nid in pi_vars}
    dual_price = compute_dual_price(tree, claim)
    gap = abs(primal_price - dual_price)

    return SuperhedgePrimalResult(
        primal_price=primal_price,
        pi_strategy=pi_strategy,
        gap=gap,
        dual_price=dual_price,
    )


def verify_duality(result: SuperhedgePrimalResult, tol: float = 1e-8) -> bool:
    """Check whether the strong duality gap is within tolerance.

    Args:
        result: A SuperhedgePrimalResult to verify.
        tol: Absolute tolerance.

    Returns:
        True if |gap| <= tol, False otherwise.
    """
    return result.gap <= tol


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_root_id(tree: FiniteTree) -> int:
    """Return the node_id of the unique root (time=0) node."""
    roots = [n.node_id for n in tree.nodes.values() if n.time == 0]
    if len(roots) != 1:
        raise ValueError(f"Expected exactly one root node; found {roots}")
    return roots[0]
