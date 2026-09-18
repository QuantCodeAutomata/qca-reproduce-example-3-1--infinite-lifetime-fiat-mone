# Financial Bubbles Under Model Uncertainty

This repository implements experiments from a paper on financial asset price bubbles under model uncertainty (Knightian uncertainty) and short-sale constraints. The framework uses robust (nonlinear) expectations — infimum/supremum over a family of probability measures Q — to define fundamental asset prices and bubble processes.

## Experiments

- **exp_1**: Infinite-Lifetime Fiat Money Bubble and Infi-Supermartingale Classification
- **exp_2**: One-Step Bubble with Infi-Supermartingale Verification (Example 3.2)
- **exp_3**: One-Step Bubble with G-Supermartingale Verification (Example 3.3)
- **exp_4**: Super-Hedging Duality Verification on Finite-State Trees
- **exp_5**: Fundamental Price and Bubble Construction Across Maturity Structures
- **exp_6**: No-Dominance and Bubble Elimination Under Model Uncertainty
- **exp_7**: Fundamental Pricing of Forward and European Options and Failure of Fundamental Put-Call Parity
- **exp_8**: Market Put-Call Parity Under No-Dominance
- **exp_9**: American Call Fundamental Prices and Bubble-Based Bounds

## Setup

```bash
pip install numpy pandas scipy sympy cvxpy matplotlib seaborn
```

## Running Experiments

```bash
# Run all experiments
python run_all.py

# Run individual experiments
python exp/exp_1_fiat_money.py
python exp/exp_2_infi_supermartingale.py
# ... etc
```

## Running Tests

```bash
pytest tests/ -v
```

## Key Concepts

- **Robust fundamental price** S_t^*: supremum over Q of discounted future cash flows
- **Bubble** beta_t = hat_S_t - S_t^*: excess of market price over fundamental value
- **G-supermartingale**: bubble satisfies beta_t >= sup_Q E_Q[beta_{t+1}|F_t] (bounded maturity)
- **Infi-supermartingale**: bubble satisfies beta_t >= inf_Q E_Q[beta_{t+1}|F_t] (unbounded maturity)
- **No-dominance**: bubbles cannot exist if asset is dominated by cheaper equivalent strategy
- **Put-call parity**: holds for market prices under no-dominance, may fail for fundamental prices under non-singleton Q

## Results

See `results/RESULTS.md` for a summary of all experiment findings.
