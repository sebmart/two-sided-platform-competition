# Labor Cost Free-Riding in the Gig Economy: simulation code

Simulation code and results for *Labor Cost Free-Riding in the Gig Economy* by Zhen Lian, Sébastien Martin, and Garrett van Ryzin. The code, written in Julia, simulates price, pay, demand, and supply competition between two firms that draw on a shared pool of multi-apping workers (Section 5 and the simulation appendix of the paper). Two small Python scripts also reproduce the analytical two-firm and four-firm examples (Figures 2 and 6).

## What is in this repository

| Path | What it is |
|---|---|
| `simulation_utils_logit.jl` | The engine (`module FreeridingSimulation`): the queueing model, the metrics, and the nested best-response solvers (`sequentialNE`, `simultaneousNE`). |
| `freeriding_simulations/` | The Julia project (`Project.toml` and `Manifest.toml`). |
| `figure_regeneration/` | **The current pipeline, used for the published paper.** `experiments.jl` holds every parameter and grid behind the four simulation figures, `regenerate_all.sh` re-runs the four experiments from scratch, and `results/` holds the merged 32-seed results. |
| `figure_regeneration/figures_timeavg/` | **The four simulation figures that appear in the paper** (`order_of_events.pdf`, `supply_sensitivity.pdf`, `dedicated_supply.pdf`, `dedicated_demand.pdf`), built by `build_figures_timeavg.jl`. Each outcome is summarized by the time average over its terminal cycle. The `compare_*.pdf` and `changes_*.txt` files compare them with the earlier versions. |
| `figure_regeneration/diagnostics.jl`, `run_diagnostics.sh`, `diagnostics/` | The diagnostics of the numerical procedure: terminal cycles (Table 8) and sensitivity to the queue cap and to the grid (Table 9). `diagnostics/summary.txt` is the output the two tables are read from, and `diagnostics/units/` holds the per-seed outputs. See `figure_regeneration/DIAGNOSTICS_README.md`. |
| `figure_regeneration/figures/` | The earlier versions of the four figures (June 2026 revision), which summarize each outcome by the most favorable state of its terminal cycle. Kept for comparison; not the figures in the paper. |
| `analytical_figures/` | **The two analytical examples, Figure 2 (two firms) and Figure 6 (four firms)**: workers' pay and firms' profits as firm 1's demand grows. These figures are not simulations. Two standalone Python scripts, `generate_two_firm_figure.py` and `generate_four_firm_figure.py`, compute them from the paper's equilibrium equations and check the curves against the published figures. They do not use the Julia code. See `analytical_figures/README.md`. |
| `paper_simulations.jmd`, `results_cap5_32seeds.jld2`, `figures/` | The original November 2024 pipeline and its results (first revision). Kept for the record; superseded by `figure_regeneration/`. |

## Parameters

All parameters live in `figure_regeneration/experiments.jl` (`BASE_P` and the four `configs_*` functions). The base case is the parameter table of the simulation appendix:

| Paper | Code field | Base value |
|---|---|---|
| T1, T2: average task time | `time1`, `time2` | 1 hour each |
| w0: workers' outside wage | `supply_reservation_wage` | $40 per hour |
| N: multi-apping worker pool | `firm12_supply` | 4 workers |
| N1, N2: truly dedicated worker pools | `firm1_supply`, `firm2_supply` | 0 |
| alpha: supply logit sensitivity | `supply_sensitivity` | 5 |
| U_service: service utility | `service_value` | $100 |
| D1, D2: each firm's own customer pool | `firm1_demand`, `firm2_demand` | 2 per hour each |
| Dc: competitive (multi-apping) customer pool | `firm12_demand` | 0 |
| alpha_demand: demand logit sensitivity | `demand_sensitivity` | 0.2 |
| Cap of the three queues | `max_queue` | 5 |
| Cost of not being served (not in the table) | `no_service_cost` | 0 |

The numerical procedure uses the same settings in every experiment:

| Setting | Code | Value |
|---|---|---|
| Step for price and pay | `price_step` | $1 |
| Step for arrival rates (demand and supply stages) | `rate_step` | 0.02 per hour |
| Random starts per configuration | `initial_guess(p, seed; randomness)`, seeds 1, 2, ... | 32 converged seeds, `randomness = 0.1` |
| Iteration cap per stage | `max_iter` | 1000 |
| Cap on queueing solves per equilibrium | `max_simulations` | 500,000 |

The engine works on an integer grid: prices and pay are integers in units of `price_step`, arrival rates in units of `rate_step`. Each stage moves one decision by one step at a time and stops when it returns to a state it has already visited, which is either a fixed point or a cycle. The engine returns the most favorable state of a terminal cycle (the state with the largest minimum profit across the two firms), and this is what `results/` stores. The figures in the paper instead summarize each outcome by the time average of profits and pay over the states of its terminal cycle. The `cycles` diagnostic recovers these cycles from the saved outcomes (`diagnostics/cycles_<experiment>.jld2`), and `build_figures_timeavg.jl` plots the time averages. The saved results record whether each solve finished within the budget (the `converged` column) but not whether it ended in a fixed point or in a cycle; the cycle lengths are in the diagnostics (Table 8).

## The four experiments

Figure and table numbers are those of the accepted manuscript (October 2026).

| Experiment | Figure in the paper | What varies |
|---|---|---|
| `order_of_events` | Figure 3 (Section 5.2) | Firm 1's share of a fixed total demand of 4 per hour, from 5% to 95% in 19 points, under sequential and simultaneous timing. Only shares at or below 50% are simulated; the right half is the mirror image with the two firms swapped, since the model is exactly symmetric in the firms. |
| `supply_sensitivity` | Figure 4 (Section 5.3) | alpha on a log grid from 0.1 to 10 (11 points), at a 25/75 and a 50/50 demand split. |
| `dedicated_supply` | Figure 10 (Appendix F.3, dedicated worker pools) | Share of truly dedicated workers from 0% to 100% in steps of 10%, plus 85% and 95%, split 0/100, 25/75, or 50/50 between the firms. **The total workforce N + N1 + N2 is 1.5 in this experiment** (not 4), so that the three regimes are visible. |
| `dedicated_demand` | Figure 12 (Appendix F.4, competitive demand) | Share of demand that is firm-specific, from 0% to 100% in steps of 10%, split 0/100, 25/75, or 50/50; the rest is the competitive pool Dc. |

Every configuration has 32 converged random starts; the harness draws replacement seeds until it does. The only configuration that needed more than 32 attempts is `dedicated_demand` at 90% firm-specific demand, all of it on firm 2, where about a fifth of the starts hit the solve cap.

Tables 8 and 9 (Appendix F.5) come from the diagnostics:

| Table | What it reports | Where the numbers are |
|---|---|---|
| Table 8 | Length of the terminal cycles in `order_of_events` and `supply_sensitivity` | `diagnostics/summary.txt`, sections `cycles: order_of_events` and `cycles: supply_sensitivity` |
| Table 9 | The ten sequential `order_of_events` configurations re-solved with a queue cap of 7 or 10 (`cap7`, `cap10`) or a grid refined by 2 or 4 (`step05r`, `step025r`) | `diagnostics/summary.txt`, `TABLE 2, time average` in the sensitivity section |

The diagnostics also include checks that the paper does not report (best-response residuals, called `regret`, and three more grid variants). `DIAGNOSTICS_README.md` describes them. The diagnostics text was written during the revision and calls the base-case figure "Figure 4"; it is Figure 3 in the accepted manuscript.

## Reproducing the figures

The four simulation figures and Tables 8 and 9 use the Julia pipeline described below. Figures 2 and 6 have their own short instructions in `analytical_figures/README.md` (Python 3.12 and matplotlib, a few seconds).

Requires Julia 1.12 (the `Manifest.toml` is resolved for 1.12.6).

```bash
cd figure_regeneration
julia --project=../freeriding_simulations -e 'using Pkg; Pkg.instantiate()'
julia --project=../freeriding_simulations build_figures_timeavg.jl   # the paper's figures, from the saved results and cycles, without simulating
```

To redo everything from scratch (`run_diagnostics.sh` skips a unit whose output file already exists, so the saved cycle units have to be removed first):

```bash
./regenerate_all.sh                   # the four experiments (about 30 min with 10 workers on an Apple M4 Max); writes results/ and figures/
for e in order_of_events supply_sensitivity dedicated_supply dedicated_demand; do
  rm -f diagnostics/units/cycles_${e}_seed*.jld2
  ./run_diagnostics.sh cycles $e      # terminal cycles of every reported outcome (a few minutes each)
done
./run_diagnostics.sh summarize        # merges the cycles and writes diagnostics/summary.txt (Table 8)
julia --project=../freeriding_simulations build_figures_timeavg.jl   # writes figures_timeavg/, the paper's figures
```

`./regenerate_all.sh order_of_events` runs a single experiment. Each (experiment, seed) pair runs as its own single-threaded subprocess; `supervise.jl` kills and replaces any that hang. See `figure_regeneration/README.md` for the details of the harness.

Table 9 needs the four sensitivity variants, then their cycles:

```bash
for v in cap7 cap10 step05r step025r; do
  rm -f diagnostics/units/sensitivity_${v}_seed*.jld2 diagnostics/units/cycles_sens-${v}_seed*.jld2
  DIAG_SEEDS="$(seq 1 32)" ./run_diagnostics.sh sensitivity $v
  ./run_diagnostics.sh cycles sens-$v
done
./run_diagnostics.sh summarize
```

`cap10` is the expensive one, about 76 CPU-hours for its 32 seeds; the other three take minutes per seed. The saved per-seed outputs in `diagnostics/units/` let `summarize` rebuild `summary.txt` without re-running any of this.

Random starts depend on Julia's random number stream, which changed between Julia 1.11 and 1.12, so a fresh run reproduces the figures but not every individual outcome bit for bit. The same holds across machines: last-bit floating-point differences in the stationary-distribution solve can move an outcome by a grid step. The November 2024 results were produced with Julia 1.11.1; its lock file is available with `git show 92d1419:freeriding_simulations/Manifest.toml`.

## What changed in the October 2026 revision (accepted version)

- **Competitive-demand fix.** In the logit choice of the competitive customer pool, the utilities of the three service options were shifted by their maximum for numerical stability but the outside option was not, so the outside option was valued at the best option's utility instead of 0. It is now shifted like the others. Only `dedicated_demand` has a competitive pool (`firm12_demand > 0`), so it is the only experiment affected; it was re-run from scratch with the fix. The other three experiments have `firm12_demand = 0` and their results are unchanged.
- **Time-average figures.** The four figures now summarize each outcome by the time average over its terminal cycle (`figures_timeavg/`) instead of the most favorable state (`figures/`).
- **Diagnostics.** `diagnostics.jl` and `run_diagnostics.sh` are new, with the outputs behind Tables 8 and 9.

## What changed in the June 2026 revision

- **Engine fix.** When a queue has zero arrivals the Markov chain is reducible and the stationary-distribution system is rank-deficient. The sparse least-squares solve then returned an arbitrary, firm-asymmetric solution at extreme demand splits (for instance 95/5). Those cases now use a dense minimum-norm solve. Mid-range results are unchanged.
- **Speed.** The stationary distribution is memoized within one equilibrium solve, the full-rank case uses a square sparse LU solve, and BLAS is pinned to one thread. Validated bit-identical to the previous engine on every tested configuration.
- **Figure 4.** The earlier version mirrored the simulated left half without swapping the two firms' series, so the right half showed the wrong firm. The mirror now swaps the firms.
- **Dedicated-pool figure.** Total workforce set to 1.5 instead of 4.
- **Retired.** The "quality" (cost of no service) experiment is no longer in the paper.
- **Harness.** All four figures regenerated from scratch, with 32 converged seeds per configuration, through `figure_regeneration/`.
