#!/usr/bin/env Rscript
if (!requireNamespace("remotes", quietly = TRUE)) {
  install.packages("remotes")
}

remotes::install_local(
  "/home/jd191252/thiessen/r",
  force = TRUE
)


if (!requireNamespace("thiessen", quietly = TRUE)) {
  stop("Install the thiessen R package before running this simulation.")
}
if (!"estimate_intercept" %in% names(formals(thiessen::probit_outcome))) {
  stop(
    "This simulation requires a thiessen build with intercept support. ",
    "From the repository root, install the current source with `R CMD INSTALL r`, ",
    "restart R, and rerun the script."
  )
}
if (!requireNamespace("posterior", quietly = TRUE)) {
  stop("Install the posterior R package before running this simulation.")
}

replicates <- 5L
n_train <- 2000L
n_test <- 2000L
target_prevalence <- 0.10
slope <- 6
tessellations <- 30L
burn_in <- 100L
draws <- 200L
seed <- 2026L
out <- file.path("Binary_Classification_testing", "simple_intercept_results")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

truth_intercept <- stats::uniroot(
  function(intercept) {
    marginal_prevalence <- stats::integrate(
      function(x) stats::pnorm(intercept + slope * (x - 0.5)),
      lower = 0,
      upper = 1
    )$value
    marginal_prevalence - target_prevalence
  },
  interval = c(-12, 12)
)$root

make_data <- function(n) {
  x <- matrix(stats::runif(n), ncol = 1L, dimnames = list(NULL, "x"))
  true_probability <- stats::pnorm(truth_intercept + slope * (x[, 1L] - 0.5))
  y <- stats::rbinom(n, size = 1L, prob = true_probability)
  list(x = x, y = y, true_probability = true_probability)
}

fit_model <- function(training, estimate_intercept, fit_seed) {
  control <- thiessen::thiessen_control(
    outcome = thiessen::probit_outcome(
      estimate_intercept = estimate_intercept
    ),
    tessellations = tessellations,
    general_params = thiessen::general_params(
      burn_in = burn_in,
      draws = draws
    )
  )
  thiessen::thiessen(
    training$x,
    factor(training$y, levels = c(0, 1), labels = c("negative", "positive")),
    control = control,
    seed = fit_seed,
    chains = 1
  )
}

methods <- c("fixed_zero", "estimated_intercept")
estimate_intercept <- c(FALSE, TRUE)
results <- vector("list", replicates * length(methods))
result_index <- 0L

for (replicate in seq_len(replicates)) {
  replicate_seed <- seed + replicate * 1000L
  set.seed(replicate_seed)
  training <- make_data(n_train)
  testing <- make_data(n_test)

  for (method_index in seq_along(methods)) {
    method <- methods[[method_index]]
    elapsed <- system.time({
      fit <- fit_model(
        training,
        estimate_intercept[[method_index]],
        replicate_seed + method_index
      )
      probability <- as.numeric(stats::predict(fit, testing$x))
    })[["elapsed"]]

    predicted <- probability >= 0.5
    sensitivity <- mean(predicted[testing$y == 1L])
    specificity <- mean(!predicted[testing$y == 0L])
    result_index <- result_index + 1L
    results[[result_index]] <- data.frame(
      replicate = replicate,
      method = method,
      train_prevalence = mean(training$y),
      test_prevalence = mean(testing$y),
      accuracy = mean(predicted == testing$y),
      balanced_accuracy = (sensitivity + specificity) / 2,
      brier_score = mean((probability - testing$y)^2),
      probability_mse = mean((probability - testing$true_probability)^2),
      runtime_seconds = elapsed
    )
  }
}

results <- do.call(rbind, results)
utils::write.csv(
  results,
  file = file.path(out, "metrics_by_replicate.csv"),
  row.names = FALSE
)

summary_rows <- lapply(split(results, results$method), function(rows) {
  metrics <- c(
    "accuracy", "balanced_accuracy", "brier_score",
    "probability_mse", "runtime_seconds"
  )
  data.frame(
    method = rows$method[[1L]],
    metric = metrics,
    mean = vapply(rows[metrics], mean, numeric(1L)),
    standard_error = vapply(
      rows[metrics],
      function(values) stats::sd(values) / sqrt(length(values)),
      numeric(1L)
    )
  )
})
summary_data <- do.call(rbind, summary_rows)
utils::write.csv(
  summary_data,
  file = file.path(out, "summary.csv"),
  row.names = FALSE
)

metrics <- c(
  "accuracy", "balanced_accuracy", "brier_score",
  "probability_mse", "runtime_seconds"
)
paired_differences <- do.call(rbind, lapply(metrics, function(metric) {
  estimated <- results[results$method == "estimated_intercept", metric]
  fixed <- results[results$method == "fixed_zero", metric]
  differences <- estimated - fixed
  data.frame(
    metric = metric,
    mean_difference = mean(differences),
    standard_error = stats::sd(differences) / sqrt(length(differences))
  )
}))
utils::write.csv(
  paired_differences,
  file = file.path(out, "paired_differences.csv"),
  row.names = FALSE
)

brier <- summary_data[summary_data$metric == "brier_score", , drop = FALSE]
grDevices::pdf(file.path(out, "brier_score.pdf"), width = 6, height = 5)
bar_centers <- graphics::barplot(
  brier$mean,
  names.arg = brier$method,
  ylim = c(0, max(brier$mean + brier$standard_error) * 1.15),
  ylab = "Held-out Brier score (lower is better)",
  main = sprintf("Binary Probit, target prevalence %.0f%%", 100 * target_prevalence)
)
graphics::arrows(
  x0 = bar_centers,
  y0 = pmax(0, brier$mean - brier$standard_error),
  x1 = bar_centers,
  y1 = brier$mean + brier$standard_error,
  angle = 90,
  code = 3,
  length = 0.05
)
grDevices::dev.off()

print(summary_data, row.names = FALSE)
print(paired_differences, row.names = FALSE)
message("Simulation results written to ", normalizePath(out))
