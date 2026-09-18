# Project: Asset Price Bubbles under Interval Uncertainty

## Repository Structure

```
/workspace/project/
├── data/          – raw input data (currently empty)
├── exp/           – experiment scripts (self-contained, runnable)
├── results/       – generated output: CSVs and PNG figures
├── src/           – shared library modules (may be partially complete)
└── tests/         – test suite
```

## Experiment Overview (`exp/`)

Each `exp_N_*.py` exposes a `run_exp_N() -> dict` entry point and is
**fully self-contained**: it implements all required logic inline and does
NOT depend on `src/` being present.

| File | Example | Topic | Key return keys |
|------|---------|-------|-----------------|
| `exp_1_fiat_money.py` | 3.1 | Infinite-horizon fiat money bubble | `verified_infi_supermartingale`, `all_S_star_zero`, `all_beta_positive`, `residuals_nonneg` |
| `exp_2_infi_supermartingale.py` | 3.2 | One-step infi-supermartingale bubble | `inf_exp_interval_1/2`, `residual_1/2`, `infi_sm_holds_1/2` |
| `exp_3_g_supermartingale.py` | 3.3 | One-step G-supermartingale bubble | `sup_exp_interval_1/2`, `residual_1/2`, `g_sm_holds_1/2` |
| `exp_4_superhedging_duality.py` | — | Superhedging LP vs. EMM duality | `all_gaps_zero`, `primal_prices`, `dual_prices`, `gaps` |
| `exp_5_bubble_maturity.py` | — | Three maturity structures | `model_A_g_sm`, `model_B_infi_sm`, `model_C_infi_sm`, `all_beta_nonneg` |

## Core Mathematical Conventions

- **hat_S_t**: discounted market price of the asset at time t
- **S_t^***: fundamental price = sup_Q E_Q[discounted future dividends + terminal value | F_t]
- **beta_t = hat_S_t − S_t^***: bubble component (≥ 0)
- **Interval family Q**: Q(omega_1) = theta ∈ [theta_lo, theta_hi]
- **Infi-supermartingale**: beta_t ≥ inf_Q E_Q[beta_{t+1} | F_t],  residual R^I ≥ 0
- **G-supermartingale**: beta_t ≥ sup_Q E_Q[beta_{t+1} | F_t],     residual R^G ≥ 0  (stricter)

## Key Numeric Results to Expect

### Exp 2 (infi-SM)
- E_Q[beta_1] = 1/2 + theta  (affine, increasing)
- Interval [1/5, 2/5]: inf_exp = 7/10,  R^I = 3/10
- Interval [1/2, 7/10]: inf_exp = 1,     R^I = 0

### Exp 3 (G-SM)
- Same E_Q formula
- Interval [1/5, 2/5]: sup_exp = 9/10, R^G = 1/10
- Interval [1/5, 1/2]: sup_exp = 1,    R^G = 0

### Exp 4 (duality)
- One-period: S_0=2, S_1={3,1}, unique EMM theta^*=1/2
- primal = dual = E_{1/2}[H] for all claims (gap = 0)
- Two-period: S_0=4, S_1={6,2}, S_2={{8,4},{4,0}}, all theta^*=1/2
- primal = dual (gap = 0 for call, put, digital)

### Exp 5 (maturity structures)
- Model A (bounded, τ=2): G-SM holds (residuals 0.38, 0.44, 0.34 at each node)
- Model B (unbounded, fiat): infi-SM holds, NOT G-SM
- Model C (mixed): infi-SM holds (R^I=0.3), NOT G-SM (R^G=−0.3)

## Dependencies
All standard: `numpy`, `matplotlib`, `sympy`, `cvxpy` (with CLARABEL solver),
`scipy.optimize.linprog`, `fractions` (stdlib).

## src/ Module Signatures (for reference)
- `src/scenario.py`: ScenarioModel, generate_price_levels, discounted_price, generate_scenarios
- `src/robust_expectation.py`: robust_sup_linear, robust_inf_linear, robust_sup_endpoint, robust_inf_endpoint, expectation_two_state, interval_linear_extremum
- `src/bubble.py`: BubbleResult, compute_fundamental_price, compute_bubble, compute_infi_supermartingale_residual, compute_g_supermartingale_residual, verify_nonnegativity, bubble_table
- `src/tree_builder.py`: TreeNode, FiniteTree, build_one_period_tree, build_two_period_tree, get_nodes_at_time, get_terminal_nodes, tree_to_dataframe
- `src/filtration.py`: backward_induction_sup, backward_induction_inf
- `src/superhedge_primal.py`: compute_dual_price, solve_superhedge_lp, verify_duality
