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

`run_intercept_simulation.R` compares the original zero-intercept model, a
fixed offset initialised from the stabilised training prevalence, and the
estimated-intercept model. The same generated train/test sets and tessellation
hyperparameters are used for all three fits at target marginal prevalences of
50%, 25%, 10%, 5% and 1%. It writes replicate-level CSV data for accuracy,
balanced accuracy, macro F1, ROC-AUC, PR-AUC, Brier score, log loss,
probability MSE, runtime, intercept draws, and intercept convergence. All
generated plots are PDF files sized 6 by 5 inches.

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
  --out /tmp/binary-intercept-check
```

The script uses two or more chains for the intercept R-hat and effective
sample-size plots. Increase replicates and posterior draws for stable
comparisons; the quick settings are only for checking the pipeline.

## Simple intercept performance check

`run_simple_intercept_simulation.R` gives a small paired comparison at 10%
target prevalence: fixed zero intercept versus the estimated intercept.
Each replicate uses the same generated training and test sets for both
methods and reports accuracy, balanced accuracy, Brier score, probability
MSE against the known probabilities, and runtime. It writes replicate-level
and summary CSV files, paired estimated-minus-fixed differences, and a 6 by
5 inch Brier-score PDF.

Run it from the repository root with:

```sh
Rscript Binary_Classification_testing/run_simple_intercept_simulation.R
```

The sample size, number of replicates, and sampler settings are at the top
of the script and can be reduced for a quick check.
