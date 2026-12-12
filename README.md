# Monte Carlo Portfolio Simulator (educational)

Simulates how long a retirement portfolio lasts under random yearly returns, comparing full market exposure with a simplified "floor and cap" strategy. Both strategies face the exact same simulated markets, so the comparison is fair.

## Run it
```
pip install -r requirements.txt -r requirements-dev.txt
python simulator.py
pytest
```
Results are reproducible (fixed random seed, configurable). Every config field is also a command-line option, for example:
```
python simulator.py --annual-fee 0.01 --annual-inflation 0.02 --distribution student_t --cap 0.08
python simulator.py --seed none --simulations 500
python simulator.py --help
```
The default seed (`42`) makes results reproducible; pass `--seed none` to use fresh random entropy instead. Invalid settings print a one-line error and exit with status 2. Add `--json` to emit the two strategy results as a machine-readable JSON array:
```
python simulator.py --simulations 500 --json
```

Each strategy result includes terminal-wealth percentiles at the 10th, 50th (median), and 90th percentile, alongside its success rate.
Set `annual_inflation` in `SimulationConfig` to increase withdrawals each year (for example, `0.02` for 2%); the default `0.0` keeps withdrawals fixed. Returns remain nominal, and inflation adjusts withdrawals only.

## Compare return distributions

The default `return_distribution="normal"` preserves the original model. For a heavier-tailed alternative, set `return_distribution="student_t"` and choose `student_t_df` (default `5`; values must be greater than 2 so variance is finite). Student-t draws are standardized to unit variance before applying `mean_return` and `volatility`, making those parameters the same underlying targets in either mode. Sampled simple returns below -100% are floored at -100% (a total loss, not a loss greater than the investment).

```python
from simulator import RetirementSimulator, SimulationConfig

for distribution in ("normal", "student_t"):
    config = SimulationConfig(return_distribution=distribution, student_t_df=5)
    print(distribution, RetirementSimulator(config).run_market())
```

The seeded outputs can differ because each distribution generates different paths; equal input parameters do not make the simulated year-by-year returns identical. A Student-t model can produce more extreme outcomes, but this is still a simplified teaching comparison, not a forecast or product illustration.

## Fee sensitivity chart (optional)

Install the plotting dependency and generate a PNG comparing success rates across annual fees:

```sh
python -m pip install -r requirements-plot.txt
python plot_fee_sensitivity.py --output fee_sensitivity.png
```

The default sweep uses 0%, 1% and 2% annual fees. A fixed seed gives each fee the same simulated market paths, so the plotted differences reflect the fee setting in this teaching model. The chart is not a forecast, product illustration, or advice.

## Example output (default settings: $500k, $25k/yr withdrawals, 30 years, 7% mean, 16% volatility, 10,000 runs)
| Annual fee | Full market success | Floor 0% / cap 9.5% success |
|---|---|---|
| 0% | 74.9% | 98.5% |
| 1% | 65.0% | 86.6% |
| 2% | 54.5% | 52.7% |

## Read this before drawing conclusions
This is a **teaching model**, not a product illustration or advice.
- The floor strategy looks very strong with no fees and **loses its advantage as fees rise** (see the 2% row). A free floor does not exist in real products.
- The selected normal or Student-t distribution is a simplified, stationary return model; real markets can have different tail behavior and changing return sequences.
- Inflation only adjusts withdrawals when `annual_inflation` is set; returns remain nominal. The model ignores taxes, surrender charges, participation rates and rider terms.
- Do not use these numbers to sell or recommend anything.
