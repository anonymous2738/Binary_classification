# Binary AddiVortes simulation studies

`run_simulations.R` reproduces the two synthetic binary-classification
experiments from Section 4 of the Binary AddiVortes paper with the `thiessen`
probit classifier. Each setting draws independent training and test samples
uniformly from `[0, 1]^2`; the default size is 1,000 observations in each.

- **Rotated axes:** centre the coordinates at `(0.5, 0.5)`, rotate by
  `theta`, and label positive when the product of the rotated coordinates is
  positive. The default angles range from 0 to 90 degrees.
- **Sinusoidal boundary:** label positive when
  `x2 > alpha * sin(10 * x1)`. The default `alpha` values range from 0.1 to
  0.5.

The script fits Thiessen Binary (probit) at every setting and reports held-out
accuracy. It writes one accuracy plot and one estimated-probability surface
for each experiment, plus replicate-level accuracy CSV data. Every PDF is
created at 6 by 5 inches. The default uses five replicates, 50 tessellations,
200 burn-in sweeps and 1,000 posterior draws.

Run from the repository root:

```sh
Rscript Binary_Classification_testing/run_simulations.R
```

The default output directory is `Binary_Classification_testing/results`.
Override the run size, sampler schedule or output location for a quick check:

```sh
Rscript Binary_Classification_testing/run_simulations.R \
  --replicates 1 --n 40 --burn-in 5 --draws 10 --tessellations 8 \
  --out /tmp/binary-simulation-check
```

## Intercept and class-imbalance comparison

`run_intercept_simulation.R` compares the zero-intercept and estimated-
intercept probit models in paired runs at 5%, 10%, 25%, 45%, 50%, 75%, and
95% target
positive prevalence. The default runs 8 replicates per prevalence and
reports held-out predictive scores as well as recovery and interval coverage
for the true intercept. Its signal is the simple mean-zero function
`0.25 sin(2 pi X1) + 0.2 (X2 - 0.5)`; the intercept is calibrated for each
prevalence. Outputs default to `Binary_Intercept_Simple_Revised_Results/`
and include per-replicate paired metrics and intercept-recovery CSVs, summary
tables, and comparison plots. Example heat maps, reliability plots,
probability comparisons, risk-coverage plots, and posterior diagnostics are
saved separately for each prevalence, with filenames prefixed
`prevalence_05`, `prevalence_10`, `prevalence_25`, `prevalence_45`,
`prevalence_50`, `prevalence_75`, or `prevalence_95`.
Aggregate metric plots compare all prevalences together. Both model variants
use adaptive global shrinkage for cell means (`tau^2`) and an intercept prior
standard deviation of 3 for the estimated-intercept fit. Runs request up to
16 workers by default, capped by detected physical
cores and the number of jobs. Chain threads are split across workers to avoid
CPU oversubscription; use `--workers 1` to run paired simulations serially,
or increase `--workers` if your machine has enough memory. PNG copies are
disabled by default to save disk space; pass
`--png true` to generate them. Reduce the replicate count and sampler
schedule for a quick pipeline check:

These studies require the repository build of `thiessen` with intercept
support. From the repository root, install it with:

```sh
R CMD INSTALL r
```

Run the full study with:

```sh
Rscript Binary_Classification_testing/run_intercept_simulation.R
```

For a quick pipeline check, reduce the data and sampler schedule:

```sh
Rscript Binary_Classification_testing/run_intercept_simulation.R \
  --replicates 1 --n 200 --burn-in 5 --draws 10 --tessellations 8 \
  --workers 1 --out /tmp/binary-intercept-check
```

`--n` sets both training and test sample sizes; use `--n-train` and
`--n-test` to set them separately. At least two chains are required. Increase
replicates and posterior draws for stable comparisons; the quick settings
are only for checking the pipeline.

## Simple intercept performance check

`run_simple_intercept_simulation.R` gives a small paired comparison at 10%
target prevalence: fixed zero intercept versus the estimated intercept.
Each replicate uses the same generated training and test sets for both
methods, with adaptive global shrinkage (`tau^2`) enabled for both fits, and
reports accuracy, balanced accuracy, Brier score, probability MSE against the
known probabilities, and runtime. It writes replicate-level
and summary CSV files, paired estimated-minus-fixed differences, and a 6 by
5 inch Brier-score PDF.

Run it from the repository root with:

```sh
Rscript Binary_Classification_testing/run_simple_intercept_simulation.R
```

The sample size, number of replicates, and sampler settings are at the top
of the script and can be reduced for a quick check.
