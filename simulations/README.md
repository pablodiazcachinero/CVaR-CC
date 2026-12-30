# Published results

Results reported in the paper and read by `analysis.ipynb`.

## `problemprob<k>/RESULTS_prob<k>_method_<method>.csv`

One row per run. Methods 1-4 (`Bisection`, `Unit-Slope`, `Bisection_AS`, `Unit-Slope_AS`)
cover seeds 0-4, p = 0.90, 0.95, 0.99 and S = 1000, 5000, 10000, 50000 (60 rows per file).
Problem 4 was only solved with `Unit-Slope_AS`. `SAA` covers seed 0 and S = 5000.

- Columns are described in `main.ipynb`. The probability level is called `p` in the most
  recent files and `pf0` in the older ones; both are the reliability level.
- `time_s` depends on the computer.
- In the `SAA` files, `CC_prob` is computed from the binary variables of the big-M model.
  Because of solver tolerances, the share of scenarios with g <= 0 can be slightly lower
  (for example 0.8994 instead of 0.90 in Problem 2). `H` is the exact quantile of g.
- `Status = maxTimeLimit` means that Gurobi reached the 10-hour limit, so the solution is
  the best one found and may change between computers (Problem 1 with p = 0.90 and all of
  Problem 4).

## `pickle/prob<k>_saa_solution_<S>_<p>.pkl`

SAA solutions (decision variables only), all of them for seed 0. The files with S = 1000
belong to the figures of `analysis.ipynb`; those of Problems 1 and 2 also reached the
10-hour limit.

## `problemprob4/saa_result099.pkl`

Full SAA report of Problem 4 for seed 0, S = 1000 and p = 0.99.
