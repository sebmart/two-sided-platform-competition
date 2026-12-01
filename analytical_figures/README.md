# Four-firm analytical figure

This component reproduces Figure 6a-b of *Labor Cost Free-Riding in the Gig
Economy* by Zhen Lian, Sébastien Martin, and Garrett van Ryzin: workers' pay and
firms' profits in the four-firm example. The code was reconstructed from the
accepted paper's analytical equations during publication preparation; it is not
the original historical plotting program. The numerical curves are calculated
from those equations, with independent checks against the accepted figure.

## Run

From the repository root, with Python 3.12:

```sh
python3 -m venv analytical_figures/.venv
analytical_figures/.venv/bin/python -m pip install -r analytical_figures/requirements.txt
analytical_figures/.venv/bin/python analytical_figures/generate_four_firm_figure.py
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
checks test the common equilibrium calculation; this component produces only
the four-firm figure.
