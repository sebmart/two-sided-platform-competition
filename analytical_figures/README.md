# Analytical figures: four-firm and two-firm examples

This component reproduces Figure 6a-b of *Labor Cost Free-Riding in the Gig
Economy* by Zhen Lian, Sébastien Martin, and Garrett van Ryzin: workers' pay and
firms' profits in the four-firm example. The code was reconstructed from the
accepted paper's analytical equations during publication preparation; it is not
the original historical plotting program. The numerical curves are calculated
from those equations, with independent checks against the accepted figure.

A second script reproduces Figure 2, the two-firm example, with the same
equilibrium calculation. It is described in the last section.

## Run

From the repository root, with Python 3.12:

```sh
python3 -m venv analytical_figures/.venv
analytical_figures/.venv/bin/python -m pip install -r analytical_figures/requirements.txt
analytical_figures/.venv/bin/python analytical_figures/generate_four_firm_figure.py
analytical_figures/.venv/bin/python analytical_figures/generate_two_firm_figure.py
```

On Windows, use `analytical_figures\.venv\Scripts\python.exe`. The tested
versions are Python 3.12.14, matplotlib 3.11.2, and NumPy 2.5.5. NumPy is a
matplotlib dependency; the equilibrium calculation uses Python's standard
library. No Julia, LaTeX, random seed, or external dataset is required.
After dependency installation, the run is offline and usually takes seconds
apart from the first font-cache build.

Outputs go to `analytical_figures/generated/` by default. Use `--output-dir PATH`
to select another directory; relative paths are resolved from the working
directory. Input/reference paths are resolved relative to the script, so the
program also runs from another directory.

| Output | Contents |
|---|---|
| `fourfirms_price.pdf` | Figure 6a: pay by firm (`price` retains the manuscript's figure filename) |
| `fourfirms_profit.pdf` | Figure 6b: hourly profit by firm |
| `fourfirms_price.png`, `fourfirms_profit.png` | Preview images |
| `fourfirms_values.csv` | All 500 computed parameter configurations at full precision |
| `validation.json` | Closed-form/best-response checks and comparison with accepted PDF vertices |

Generated files and local environments/caches are ignored by Git. The script
does not modify the existing Julia simulations or manuscript figures. The
reconstructed curves match the accepted curves within PDF-coordinate precision;
typography may differ from the original plotting program.

## Equations and parameters

For unit-duration jobs, define `s_i = (v - w0) * mu_i` and
`g(rho) = w0 * rho / (1-rho)^2`. The positive-worker-pool equilibrium solves

```text
(1-rho) * sum_i max(s_i - g(rho), 0) = w0
r_i = min(s_i, g(rho))
p_i = v - r_i / mu_i
profit_i = rho * r_i
```

These are the equations labeled `eqn:unique-rho-star` and
`eqn:equilibrium_r_i`, with the wage-subgame reformulation's definition of `r_i`
and objective `objective:r_i`, in the accepted LaTeX appendix. Bisection solves
the decreasing scalar residual. The example uses `w0=20`, `v=30`, unit job
duration, and `mu2=8`, `mu3=10`, `mu4=12` arrivals per hour. `mu1` ranges from
0 to 25 over 500 evenly spaced points, including both endpoints. For a firm
with zero demand, displayed pay is conventionally `w0` and profit is zero;
its pay is economically irrelevant.

## Data dictionary

`fourfirms_values.csv` has one row per value of `mu1`:

| Column | Meaning and units |
|---|---|
| `mu1` | Firm 1's demand arrival rate, jobs per hour |
| `completion_rate` | Equilibrium job-completion probability `rho` |
| `threshold_surplus` | Equilibrium threshold `g(rho)`, dollars per hour |
| `pay_1` through `pay_4` | Pay per job, dollars; also dollars per job hour for unit-duration jobs |
| `profit_1` through `profit_4` | Each firm's profit, dollars per calendar hour |

`data/four_firm_reference_vertices.csv` contains 104 line vertices extracted
from the accepted Figure 6 PDFs. Columns are `figure` (panel filename), `series`
(`pay_1` through `pay_4`, or `profit_1` through `profit_4`), `x` (arrival rate
`mu1`), and `y` (pay or profit, in the units above). Coordinates were converted
to plotted units using the PDF's labeled axis grid. Vector-path simplification
means the accepted PDFs retain fewer vertices than the 500 computed points.
This file is validation evidence only; the program never uses it to construct
the calculated curves.

## Validation

Each run checks independent monopoly and symmetric two-firm closed-form
solutions, each firm's closed-form best response at all 500 four-firm
configurations, and all eight curves against the 104 reference vertices.
The reference tolerance is $0.00001; observed maximum errors are below
$0.000001, consistent with the precision saved in the accepted PDFs.
Failures stop execution with a nonzero exit status. The two-firm closed-form
checks in the four-firm script test the common equilibrium calculation; the
two-firm figure has its own script and checks, described next.

## Two-firm figure (Figure 2)

`generate_two_firm_figure.py` reproduces Figure 2: workers' pay and firms'
profits when two firms share a fixed total demand. It imports `equilibrium`
from the four-firm script, so the equations above apply unchanged, and it takes
the same `--output-dir` option. Like the four-firm script, it was written
during publication preparation and is not the original plotting program.

Total demand is `mu = mu1 + mu2 = 20` jobs per hour, with `w0=20`, `v=30`, and
unit job duration. Firm 1's share `mu1/mu` ranges from 0 to 1 over 100 evenly
spaced points, including both endpoints. Average pay is the demand-weighted
average `(mu1*p_1 + mu2*p_2)/mu`. A firm with zero demand follows the
convention above: displayed pay `w0` and zero profit.

| Output | Contents |
|---|---|
| `twofirms_price.pdf` | Figure 2, pay panel: pay by firm and average pay |
| `twofirms_profit.pdf` | Figure 2, profit panel: hourly profit by firm and total profit |
| `twofirms_price.png`, `twofirms_profit.png` | Preview images |
| `twofirms_values.csv` | All 100 computed demand shares at full precision |
| `twofirms_validation.json` | Closed-form checks and comparison with accepted PDF vertices |

`twofirms_values.csv` has one row per demand share:

| Column | Meaning and units |
|---|---|
| `share_1` | Firm 1's share of total demand, `mu1/mu` |
| `completion_rate` | Equilibrium job-completion probability `rho` |
| `pay_1`, `pay_2` | Pay per job, dollars |
| `pay_average` | Demand-weighted average pay per job, dollars |
| `profit_1`, `profit_2` | Each firm's profit, dollars per calendar hour |
| `profit_total` | Sum of the two firms' profits, dollars per calendar hour |

`data/two_firm_reference_vertices.csv` contains the 600 line vertices of the
accepted Figure 2 PDFs (six curves, 100 vertices each), with the same columns
and the same axis-grid conversion as the four-firm reference file. Its `series`
values are the six pay and profit column names above, and `x` is the demand
share. It is validation evidence only.

Each run checks the monopoly closed-form solution at shares 0 and 1, the
symmetric closed-form solution at share 0.5, that swapping the two firms'
demands swaps their outcomes at all 100 shares, and all six curves against the
600 reference vertices. The reference tolerance is $0.00001; observed maximum
errors are below $0.000001.
