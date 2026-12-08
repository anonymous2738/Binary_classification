# Binary AddiVortes simulation studies

`Rotated_axis_Sin_simulation.R` saves accuracy, balanced accuracy, Brier
score, probability MSPE, and log-loss curves for both simulations to
`Binary_Rotated_Sinusoid_Results/`, as PDF and PNG files. The scores and
their summaries are also saved as CSV files. Because the generating labels
are deterministic, the true probabilities are 0 or 1, so MSPE and Brier
score are identical in these simulations.
The script runs up to four settings concurrently by default and divides
available physical cores between workers for the AddiVortes chains. Change
`n_workers_requested` near the top of the script to adjust concurrency; use
`1` for sequential settings. More workers require more memory.
AddiVortes uses `x_test` prediction-only mode for test and heatmap points;
it does not retain fitted tessellation draws or convergence diagnostics.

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
intercept probit models in paired runs at 5%, 10%, 25%, 45%, 50%, and 95%
target positive prevalence. The default runs 8 replicates per prevalence and
reports held-out predictive scores. Its signal is the simple mean-zero function
`0.25 sin(2 pi X1) + 0.2 (X2 - 0.5)`; the intercept is calibrated for each
prevalence. Outputs default to `Binary_Intercept_Simple_Revised_Results/`
and include per-replicate paired metrics, summary
tables, and comparison plots. Example heat maps, reliability plots,
probability comparisons, and risk-coverage plots are
saved separately for each prevalence, with filenames prefixed
`prevalence_05`, `prevalence_10`, `prevalence_25`, `prevalence_45`,
`prevalence_50`, or `prevalence_95`.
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
are only for checking the pipeline. Fits use `x_test` to compute posterior mean
probabilities without retaining tessellation draws. Intercept recovery,
credible intervals, and convergence diagnostics are therefore unavailable.
Illustrative runs predict both test observations and a 10,000-point plotting
grid, so their recorded runtimes include more prediction work than other runs.
Use a fresh output directory to avoid confusing old diagnostic files with the
current results.

## Real-world benchmark

`Real_world_benchmarking.R` uses Thiessen's binary-probit prediction-only
mode: it averages predictions for the test rows during sampling without
retaining posterior tessellation draws. The benchmark saves scores and
hyperparameters, not fitted models. Reinstall the current local package
with `THIESSEN_EXPERIMENTAL=1 R CMD INSTALL r` before running it; this mode
does not provide convergence diagnostics or predictions at additional rows.
After each dataset's results are checkpointed, the script removes that entry
from `benchmark_datasets` (including a supplied list), clears its worker
copies, and requests garbage collection. Other references to the data can
keep it in memory.
Each run saves its checkpoint and 6 by 5.5 inch PDFs in a new directory under
`Binary_Classification_Real_World_Results/`. The relative accuracy and
balanced-accuracy plots share one PDF, and relative log loss and Brier score
share another; relative ROC AUC and mean accuracy have separate PDFs.
Relative accuracy uses the same methods and labels as the other relative plots.
When plotting results already in an R session, run the output-directory setup
immediately above `save_boxplots()` before the plot-saving calls. It creates a
new run directory if needed and leaves any existing checkpoint in place.
The relative log-loss box plot divides each method's mean log loss by the
dataset's mean across the plotted methods; lower is better. It excludes
`Thiessen_No_Intercept_Tau` from the plot and its denominator, but retains it
in the benchmark and other results. The plot labels `Thiessen_No_Intercept`
as AV-Std, `Thiessen_Intercept_Tau` as AV-Tau, dbarts as BART, and
RandomForest as RF.
The relative balanced-accuracy plot uses the same methods and labels, dividing
each method's mean balanced accuracy by the dataset mean across those methods;
higher is better.
The relative Brier-score plot uses the same methods, labels, and per-dataset
normalization; lower is better.
The benchmark also records binary ROC AUC, using the second response level as
the positive class. Its relative AUC plot uses the same methods, labels, and
per-dataset normalization; higher is better.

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
