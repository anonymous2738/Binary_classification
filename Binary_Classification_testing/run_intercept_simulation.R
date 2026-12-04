#!/usr/bin/env Rscript
# ==============================================================
# Binary AddiVortes: estimated intercept versus zero intercept
# Self-contained simulation and figures (base R graphics)
# Requires the modified thiessen package with probit_outcome().
# ==============================================================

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

parse_args <- function(args) {
  settings <- list(
    n_train = 2000L,
    n_test = 1000L,
    replicates = 8L,
    burn_in = 4000L,
    draws = 1000L,
    tessellations = 200L,
    chains = 2L,
    workers = 16L,
    png = FALSE,
    seed = 2026L,
    out = "Binary_Intercept_Simple_Revised_Results"
  )
  keys <- c(
    n = "n", `n-train` = "n_train", `n-test` = "n_test",
    replicates = "replicates", `burn-in` = "burn_in",
    draws = "draws", tessellations = "tessellations",
    chains = "chains", workers = "workers", png = "png",
    seed = "seed", out = "out"
  )
  i <- 1L
  while (i <= length(args)) {
    if (!startsWith(args[[i]], "--")) {
      stop("Arguments must use --name value or --name=value.")
    }
    token <- substring(args[[i]], 3L)
    if (grepl("=", token, fixed = TRUE)) {
      pair <- strsplit(token, "=", fixed = TRUE)[[1L]]
      key <- pair[[1L]]
      value <- paste(pair[-1L], collapse = "=")
      i <- i + 1L
    } else {
      key <- token
      i <- i + 1L
      if (i > length(args)) stop("Missing value for --", key, ".")
      value <- args[[i]]
      i <- i + 1L
    }
    if (!key %in% names(keys)) stop("Unknown argument --", key, ".")
    field <- unname(keys[[key]])
    if (field == "png") {
      value <- tolower(value)
      if (!value %in% c("true", "false")) {
        stop("--png must be true or false.")
      }
      settings[[field]] <- identical(value, "true")
    } else if (field == "out") {
      settings[[field]] <- value
    } else {
      number <- suppressWarnings(as.numeric(value))
      if (length(number) != 1L || is.na(number) || !is.finite(number) ||
          number < 1 || number != floor(number) || number > .Machine$integer.max) {
        stop("--", key, " must be a positive whole number.")
      }
      settings[[field]] <- as.integer(number)
      if (key == "n") {
        settings$n_train <- settings$n_test <- as.integer(number)
      }
    }
  }
  if (settings$chains < 2L) {
    stop("--chains must be at least 2 for convergence diagnostics.")
  }
  if (!nzchar(settings$out)) stop("--out must not be empty.")
  settings
}

options <- parse_args(commandArgs(trailingOnly = TRUE))
dir.create(options$out, showWarnings = FALSE, recursive = TRUE)

# --------------------------------------------------------------
# 1. Settings
# --------------------------------------------------------------
n_train <- options$n_train
n_test <- options$n_test
P <- 2L
n_runs <- options$replicates
burn_in <- options$burn_in
draws <- options$draws
tessellations <- options$tessellations
chains <- options$chains
write_png <- options$png
prevalences <- c(0.05, 0.10, 0.25, 0.45, 0.50, 0.75, 0.95)
n_jobs <- n_runs * length(prevalences)
available_cores <- parallel::detectCores(logical = FALSE)
if (is.na(available_cores) || available_cores < 1L) available_cores <- 1L
n_workers <- min(options$workers, available_cores, n_jobs)
fit_threads <- min(chains, max(1L, available_cores %/% n_workers))
if (n_workers < options$workers) {
  message(sprintf(
    "Capping requested workers from %d to %d (available cores/jobs).",
    options$workers, n_workers
  ))
}
message(sprintf(
  "Running %d paired simulations with %d worker(s); up to %d chain thread(s) per fit.",
  n_jobs, n_workers, fit_threads
))
out_dir <- options$out
models <- c("AV-Original", "AV-Intercept")
cols <- c("AV-Original" = "firebrick", "AV-Intercept" = "darkorange")

# --------------------------------------------------------------
# 2. New binary data-generating function
# --------------------------------------------------------------
interaction_signal <- function(x) {

  0.25 * sin(2 * pi * x[, 1]) +
    0.2 * (x[, 2] - 0.5)

}

interaction_probabilities <- function(x, alpha) {

  pnorm(alpha + interaction_signal(x))

}

calibrate_intercept <- function(target, grid_size = 200L) {
  stopifnot(target > 0, target < 1)
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_seed) old_seed <- get(".Random.seed", envir = .GlobalEnv)
  on.exit({
    if (had_seed) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }, add = TRUE)
  set.seed(2026L)
  points <- matrix(runif(grid_size^2 * P), ncol = P)
  signal <- interaction_signal(points)
  uniroot(function(alpha) mean(pnorm(alpha + signal)) - target,
          interval = c(-12, 12), tol = 1e-11)$root
}

sim_interaction <- function(N, P, alpha) {
  stopifnot(P >= 2, N >= 1)
  X <- matrix(runif(N * P), nrow = N, ncol = P,
              dimnames = list(NULL, paste0("X", seq_len(P))))
  p <- interaction_probabilities(X, alpha)
  y <- rbinom(N, size = 1L, prob = p)
  list(X = X, y = y,
       Y = factor(y, levels = c(0, 1), labels = c("negative", "positive")),
       probabilities = p, alpha = alpha)
}

alpha_values <- vapply(prevalences, calibrate_intercept, numeric(1))
print(data.frame(target_prevalence = prevalences, true_alpha = alpha_values))

# --------------------------------------------------------------
# 3. Fit both models using the controls supplied in the request
# --------------------------------------------------------------
make_control <- function(estimate_intercept) {
  thiessen::thiessen_control(
    outcome = thiessen::probit_outcome(
      estimate_intercept = estimate_intercept,
      sigma_beta = 3,
      adaptive_shrinkage = TRUE
    ),
    tessellations = tessellations,
    general_params = thiessen::general_params(
      burn_in = burn_in,
      draws = draws
    )
  )
}

fit_model <- function(training, estimate_intercept, seed = 2026L) {
  thiessen::thiessen(
    training$X,
    factor(training$y, levels = c(0, 1),
           labels = c("negative", "positive")),
    control = make_control(estimate_intercept),
    seed = seed,
    chains = chains,
    threads = fit_threads
  )
}

# Binary Probit predictions are the positive-class probabilities.
positive_probability <- function(fit, X) {
  p <- predict(fit, newdata = X, type = "mean")
  if (!is.numeric(p) || !is.null(dim(p)) || length(p) != nrow(X) ||
      any(!is.finite(p)) || any(p < 0 | p > 1)) {
    stop("Invalid positive-class probabilities.")
  }
  as.numeric(p)
}

# --------------------------------------------------------------
# 4. Performance metrics (binary conventions)
# --------------------------------------------------------------
classification_metrics <- function(p, y, true_p) {
  pred <- as.integer(p > 0.5)
  tp <- sum(pred == 1 & y == 1); tn <- sum(pred == 0 & y == 0)
  fp <- sum(pred == 1 & y == 0); fn <- sum(pred == 0 & y == 1)
  safe_div <- function(a, b) if (b == 0) NA_real_ else a/b
  f1 <- function(a, b) if (b == 0) 0 else a/b
  npos <- sum(y == 1); nneg <- sum(y == 0)
  auc <- if (npos > 0 && nneg > 0) {
    (sum(rank(p, ties.method = "average")[y == 1]) - npos*(npos+1)/2) /
      (npos*nneg)
  } else NA_real_
  # Non-interpolated PR-AUC (average precision), grouping tied scores.
  o <- order(p, decreasing = TRUE)
  ends <- which(!duplicated(p[o], fromLast = TRUE))
  cum_tp <- cumsum(y[o])[ends]
  ap <- if (npos > 0 && nneg > 0) {
    sum(diff(c(0, cum_tp/npos)) * (cum_tp/ends))
  } else NA_real_
  pc <- pmin(pmax(p, 1e-15), 1-1e-15)
  c(accuracy = mean(pred == y),
    balanced_accuracy = mean(c(safe_div(tp, tp+fn), safe_div(tn, tn+fp))),
    macro_f1 = mean(c(f1(2*tp, 2*tp+fp+fn), f1(2*tn, 2*tn+fp+fn))),
    roc_auc = auc, pr_auc = ap,
    log_loss = -mean(y*log(pc) + (1-y)*log1p(-pc)),
    brier = mean((p-y)^2), mspe = mean((p-true_p)^2),
    prevalence_bias = mean(p)-mean(true_p),
    abs_prevalence_bias = abs(mean(p)-mean(true_p)))
}

# --------------------------------------------------------------
# 5. One paired simulation
# --------------------------------------------------------------
run_one <- function(target, alpha, replicate, n_train, n_test, P,
                    data_seed, fit_seed, keep_fits = FALSE) {
  set.seed(data_seed)
  training <- sim_interaction(n_train, P, alpha)
  test <- sim_interaction(n_test, P, alpha)
  if (length(unique(training$y)) < 2L) {
    return(list(skipped = TRUE, reason = "Only one training class", scores = NULL))
  }
  time0 <- system.time({
    fit0 <- fit_model(training, FALSE, fit_seed)
    p0 <- positive_probability(fit0, test$X)
  })[["elapsed"]]
  time1 <- system.time({
    fit1 <- fit_model(training, TRUE, fit_seed)
    p1 <- positive_probability(fit1, test$X)
  })[["elapsed"]]
  intercept_fit_summary <- summary(fit1)
  intercept_interval <- intercept_fit_summary$intercept_interval
  probs <- list("AV-Original" = p0, "AV-Intercept" = p1)
  runtimes <- c("AV-Original" = time0, "AV-Intercept" = time1)
  scores <- do.call(rbind, lapply(names(probs), function(model) {
    s <- classification_metrics(probs[[model]], test$y, test$probabilities)
    data.frame(replicate = replicate, prevalence = target, alpha = alpha,
               model = model, train_prevalence = mean(training$y),
               test_prevalence = mean(test$y), true_test_mean = mean(test$probabilities),
               predicted_mean = mean(probs[[model]]), runtime = runtimes[[model]],
               as.list(s), row.names = NULL)
  }))
  intercept_recovery <- data.frame(
    replicate = replicate,
    prevalence = target,
    true_intercept = alpha,
    model = models,
    estimated_intercept = c(0, intercept_fit_summary$intercept_mean),
    interval_lower = c(NA_real_, unname(intercept_interval[[1L]])),
    interval_upper = c(NA_real_, unname(intercept_interval[[2L]])),
    absolute_error = abs(c(0, intercept_fit_summary$intercept_mean) - alpha),
    covered = c(NA, alpha >= intercept_interval[[1L]] &&
      alpha <= intercept_interval[[2L]]),
    row.names = NULL
  )
  ans <- list(skipped = FALSE, scores = scores)
  ans$intercept_recovery <- intercept_recovery
  if (keep_fits) {
    ans$training <- training; ans$test <- test; ans$probs <- probs
    ans$fits <- list("AV-Original" = fit0, "AV-Intercept" = fit1)
  }
  ans
}

# --------------------------------------------------------------
# 6. Repeated experiments, optionally parallel across data sets
# --------------------------------------------------------------
jobs <- expand.grid(replicate = seq_len(n_runs), scenario = seq_along(prevalences))
jobs$target <- prevalences[jobs$scenario]
jobs$alpha <- alpha_values[jobs$scenario]
jobs$data_seed <- options$seed + 10000000L + seq_len(nrow(jobs)) - 1L
jobs$fit_seed <- options$seed + seq_len(nrow(jobs)) - 1L

run_job <- function(i) {
  j <- jobs[i, ]
  run_one(j$target, j$alpha, j$replicate, n_train, n_test, P,
          j$data_seed, j$fit_seed, keep_fits = j$replicate == 1L)
}

run_simulations <- function(n_workers) {
  if (n_workers <= 1L) {
    results <- vector("list", nrow(jobs))
    for (i in seq_len(nrow(jobs))) {
      message(sprintf("Starting paired simulation %d/%d.", i, nrow(jobs)))
      results[[i]] <- run_job(i)
    }
    return(results)
  }
  cl <- parallel::makeCluster(min(n_workers, nrow(jobs)), type = "PSOCK")
  on.exit(parallel::stopCluster(cl), add = TRUE)
  parallel::clusterExport(cl, c("jobs", "n_train", "n_test", "P",
    "burn_in", "draws", "tessellations", "chains", "fit_threads", "models", "run_job",
    "run_one", "fit_model", "make_control", "sim_interaction", "interaction_signal",
    "interaction_probabilities", "positive_probability", "classification_metrics"),
    envir = environment(run_job))
  parallel::clusterEvalQ(cl, library(thiessen))
  results <- vector("list", nrow(jobs))
  started <- Sys.time()
  batch_starts <- seq.int(1L, nrow(jobs), by = n_workers)
  for (batch_index in seq_along(batch_starts)) {
    first <- batch_starts[[batch_index]]
    batch <- first:min(first + n_workers - 1L, nrow(jobs))
    message(sprintf(
      "Starting paired simulations %d-%d/%d.",
      first, tail(batch, 1L), nrow(jobs)
    ))
    results[batch] <- parallel::parLapplyLB(cl, batch, run_job)
    completed <- tail(batch, 1L)
    remaining <- nrow(jobs) - completed
    elapsed <- as.numeric(difftime(Sys.time(), started, units = "secs"))
    eta <- if (completed > 0L) elapsed / completed * remaining else NA_real_
    message(sprintf(
      "Completed %d/%d paired simulations; %d remaining; estimated %.1f min left.",
      completed, nrow(jobs), remaining, eta / 60
    ))
  }
  results
}

simulation_results <- run_simulations(n_workers)
skipped <- vapply(simulation_results, function(x) x$skipped, logical(1))
if (any(skipped)) {
  write.csv(jobs[skipped, ], file.path(out_dir, "skipped_single_class_runs.csv"), row.names = FALSE)
  warning(sum(skipped), " paired runs skipped because the training sample had only one class.")
}
simulation_scores <- do.call(rbind, lapply(simulation_results[!skipped], `[[`, "scores"))
if (is.null(simulation_scores)) stop("No valid paired runs.")
write.csv(simulation_scores, file.path(out_dir, "simulation_scores.csv"), row.names = FALSE)
saveRDS(simulation_scores, file.path(out_dir, "simulation_scores.rds"))
intercept_recovery <- do.call(rbind, lapply(
  simulation_results[!skipped], `[[`, "intercept_recovery"
))
write.csv(
  intercept_recovery,
  file.path(out_dir, "intercept_recovery_by_replicate.csv"),
  row.names = FALSE
)

examples <- vector("list", length(prevalences))
for (scenario in seq_along(prevalences)) {
  valid_indices <- which(jobs$scenario == scenario & !skipped)
  if (!length(valid_indices)) {
    stop("No successful simulations for prevalence ", prevalences[[scenario]], ".")
  }
  example_index <- valid_indices[[1L]]
  example <- simulation_results[[example_index]]
  if (is.null(example$fits)) {
    j <- jobs[example_index, ]
    example <- run_one(j$target, j$alpha, j$replicate, n_train, n_test, P,
                       j$data_seed, j$fit_seed, keep_fits = TRUE)
  }
  if (example$skipped || is.null(example$fits)) {
    stop("Could not retain an illustrative fit for prevalence ",
         prevalences[[scenario]], ".")
  }
  examples[[scenario]] <- example
}
rm(simulation_results)
invisible(gc())

# --------------------------------------------------------------
# 7. Save figures to both PDF and PNG, no external plot helpers
# --------------------------------------------------------------
save_simulation_plot <- function(name, draw, width = 10, height = 5) {
  pdf(file.path(out_dir, paste0(name, ".pdf")), width = width, height = height)
  tryCatch(draw(), finally = dev.off())
  if (write_png) {
    png(file.path(out_dir, paste0(name, ".png")), width = width, height = height,
        units = "in", res = 200)
    tryCatch(draw(), finally = dev.off())
  }
}

save_example_plots <- function(example, prefix) {
  save_example_plot <- function(name, draw, width = 10, height = 5) {
    save_simulation_plot(
      paste0(prefix, "_", name), draw, width = width, height = height
    )
  }

# Figure 1: truth, estimated surfaces, and paired absolute-error improvement
axis_values <- seq(0, 1, length.out = 100L)
coordinates <- expand.grid(x1 = axis_values, x2 = axis_values)
X_grid <- matrix(0.5, nrow(coordinates), P,
                 dimnames = list(NULL, colnames(example$training$X)))
X_grid[, 1:2] <- as.matrix(coordinates)
grid_truth <- interaction_probabilities(X_grid, example$training$alpha)
grid_p0 <- positive_probability(example$fits[[models[1]]], X_grid)
grid_p1 <- positive_probability(example$fits[[models[2]]], X_grid)
surfaces <- list("True probability" = grid_truth, "No intercept" = grid_p0,
                 "Estimated intercept" = grid_p1)
error_gain <- abs(grid_p0-grid_truth) - abs(grid_p1-grid_truth)
# One common probability scale for all three surfaces.
prob_max <- min(1, max(0.1, ceiling(10*max(unlist(surfaces)))/10))
heat_cols <- hcl.colors(100, "YlOrRd")
error_cols <- hcl.colors(101, "Blue-Red 3", rev = TRUE)
mat <- function(p) matrix(p, nrow = length(axis_values))
add_key <- function(limits, palette, label) {
  par(mar = c(4, 0.1, 3, 3.5))
  plot.new(); plot.window(xlim = c(0, 1), ylim = limits)
  br <- seq(limits[1], limits[2], length.out = length(palette)+1L)
  rect(0.2, head(br, -1L), 0.75, tail(br, -1L), col = palette, border = NA)
  axis(4, at = pretty(limits, 4), las = 1, cex.axis = 0.8)
  mtext(label, side = 3, line = 0.5, cex = 0.7)
}
save_example_plot("01_probability_heatmaps", function() {
  layout(matrix(1:4, 1), widths = c(1, 1, 1, 0.25))
  par(mar = c(4, 4, 3, 1))
  for (nm in names(surfaces)) {
    image(axis_values, axis_values, mat(surfaces[[nm]]), col = heat_cols,
          zlim = c(0, prob_max), asp = 1, xlab = expression(x[1]),
          ylab = expression(x[2]), main = nm)
  }
  add_key(c(0, prob_max), heat_cols, "P(Y=1)")
}, width = 11, height = 4)

save_example_plot("02_local_probability_error_improvement", function() {
  lim <- max(abs(error_gain), 1e-8)
  layout(matrix(1:2, 1), widths = c(1, 0.18))
  par(mar = c(4, 4, 4, 1))
  image(axis_values, axis_values, mat(error_gain), col = error_cols,
        zlim = c(-lim, lim), asp = 1, xlab = expression(x[1]),
        ylab = expression(x[2]), main = "Absolute probability error reduction")
  mtext("Positive = estimated intercept is better", side = 3, line = 0.3, cex = 0.8)
  add_key(c(-lim, lim), error_cols, "Gain")
}, width = 6.5, height = 5)

# Figure 3: reliability (observed binary outcomes and known true probabilities)
reliability_data <- function(p, y, true_p, bins = 10L) {
  o <- order(p)
  bin <- ceiling(seq_along(o) * bins / length(o))
  do.call(rbind, lapply(split(o, bin), function(i) {
    data.frame(predicted = mean(p[i]), observed = mean(y[i]), true = mean(true_p[i]), n = length(i))
  }))
}
curves <- lapply(example$probs, reliability_data, y = example$test$y,
                 true_p = example$test$probabilities)
save_example_plot("03_reliability", function() {
  par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
  curve_values <- unlist(lapply(curves, function(d) unlist(d[c("predicted", "observed", "true")])))
  lim <- min(1, max(0.1, ceiling(10 * max(curve_values))/10))
  for (response in c("observed", "true")) {
    plot(NA, xlim = c(0, lim), ylim = c(0, lim), asp = 1,
         xlab = "Mean predicted probability", ylab = if (response == "observed")
           "Observed positive proportion" else "Mean true probability",
         main = if (response == "observed") "Empirical calibration" else "Oracle calibration")
    abline(0, 1, lty = 2, col = "grey50")
    for (model in models) lines(curves[[model]]$predicted, curves[[model]][[response]],
                                type = "b", col = cols[[model]], pch = 19, lwd = 2)
    legend("topleft", models, col = cols, lty = 1, pch = 19, bty = "n", cex = 0.8)
  }
})

# Figure 4: true versus estimated probabilities
save_example_plot("04_true_vs_estimated", function() {
  par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
  lim <- min(1, max(0.1, ceiling(10*max(c(example$test$probabilities, unlist(example$probs))))/10))
  for (model in models) {
    plot(example$test$probabilities, example$probs[[model]], pch = 16, cex = 0.5,
         col = adjustcolor(cols[[model]], 0.35), xlim = c(0, lim), ylim = c(0, lim), asp = 1,
         xlab = "True probability", ylab = "Estimated probability", main = model)
    abline(0, 1, lty = 2)
  }
})
}

# --------------------------------------------------------------
# 8. Repeated-simulation plots and paired improvements
# --------------------------------------------------------------
metric_labels <- c(accuracy = "Accuracy", balanced_accuracy = "Balanced accuracy",
  macro_f1 = "Macro-F1", roc_auc = "ROC-AUC", pr_auc = "PR-AUC (average precision)",
  log_loss = "Log loss", brier = "Brier score", mspe = "Probability MSPE",
  abs_prevalence_bias = "Absolute prevalence bias", runtime = "Fit + prediction (s)")

mean_se <- function(v) {
  v <- v[is.finite(v)]
  if (!length(v)) return(c(mean = NA_real_, se = NA_real_, n = 0))
  c(mean = mean(v), se = if (length(v) > 1) sd(v)/sqrt(length(v)) else NA_real_, n = length(v))
}

plot_metric <- function(metric) {
  stat <- lapply(models, function(model) t(vapply(prevalences, function(p) {
    mean_se(simulation_scores[[metric]][simulation_scores$model == model & simulation_scores$prevalence == p])
  }, numeric(3))))
  means <- unlist(lapply(stat, function(s) s[, "mean"]))
  bounds <- unlist(lapply(stat, function(s) c(s[, "mean"]-s[, "se"], s[, "mean"]+s[, "se"])))
  v <- c(means, bounds); v <- v[is.finite(v)]
  if (!length(v)) { plot.new(); title(metric_labels[[metric]]); return(invisible(NULL)) }
  ylim <- range(v); if (diff(ylim) == 0) ylim <- ylim + c(-1, 1)*max(abs(ylim[1])*0.05, 1e-6)
  ylim[1] <- max(0, ylim[1]); if (metric %in% c("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "pr_auc")) ylim[2] <- min(1, ylim[2])
  plot(NA, xlim = c(0.7, length(prevalences)+0.3), ylim = ylim, xaxt = "n",
       xlab = "Target positive prevalence", ylab = metric_labels[[metric]])
  axis(1, seq_along(prevalences), paste0(100*prevalences, "%"))
  for (i in seq_along(models)) {
    s <- stat[[i]]; x <- seq_along(prevalences) + c(-0.06, 0.06)[i]
    lines(x, s[, "mean"], type = "b", pch = 19, lwd = 2, col = cols[[models[i]]])
    ok <- is.finite(s[, "se"]) & s[, "se"] > 0
    if (any(ok)) arrows(x[ok], s[ok,"mean"]-s[ok,"se"], x[ok], s[ok,"mean"]+s[ok,"se"],
      angle = 90, code = 3, length = 0.04, col = cols[[models[i]]])
  }
  legend("topright", models, col = cols, lty = 1, pch = 19, bty = "n", cex = 0.72)
}

save_simulation_plot("05_classification_scores", function() {
  par(mfrow = c(1, 3), mar = c(4, 4, 2, 1))
  for (metric in c("accuracy", "balanced_accuracy", "macro_f1")) plot_metric(metric)
}, width = 12, height = 4.5)

save_simulation_plot("06_probability_scores", function() {
  par(mfrow = c(1, 3), mar = c(4, 4, 2, 1))
  for (metric in c("log_loss", "brier", "mspe")) plot_metric(metric)
}, width = 12, height = 4.5)

save_simulation_plot("07_discrimination_and_runtime", function() {
  par(mfrow = c(1, 3), mar = c(4, 4, 2, 1))
  for (metric in c("roc_auc", "pr_auc", "runtime")) plot_metric(metric)
}, width = 12, height = 4.5)

# Paired differences: positive always means that the estimated intercept improved.
paired_differences <- function(metric) {
  a <- simulation_scores[simulation_scores$model == models[1], c("replicate", "prevalence", metric)]
  b <- simulation_scores[simulation_scores$model == models[2], c("replicate", "prevalence", metric)]
  names(a)[3] <- "original"; names(b)[3] <- "intercept"
  d <- merge(a, b, by = c("replicate", "prevalence"))
  lower_better <- metric %in% c("log_loss", "brier", "mspe", "abs_prevalence_bias", "runtime")
  d$gain <- if (lower_better) d$original-d$intercept else d$intercept-d$original
  d$metric <- metric
  d
}
paired <- do.call(rbind, lapply(names(metric_labels), paired_differences))
write.csv(paired, file.path(out_dir, "paired_differences.csv"), row.names = FALSE)

save_simulation_plot("08_paired_probability_improvement", function() {
  par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))
  for (metric in c("log_loss", "brier", "mspe")) {
    d <- paired[paired$metric == metric, ]
    groups <- lapply(prevalences, function(p) d$gain[d$prevalence == p])
    names(groups) <- paste0(100*prevalences, "%")
    boxplot(groups, col = "wheat", outline = TRUE, ylim = range(c(-1e-10, 1e-10, unlist(groups)), na.rm = TRUE),
            xlab = "Target positive prevalence", ylab = "Original - intercept", main = metric_labels[[metric]])
    abline(h = 0, lty = 2, col = "grey40")
  }
}, width = 12, height = 4.5)

save_simulation_plot("09_prevalence_recovery", function() {
  par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
  for (model in models) {
    d <- simulation_scores[simulation_scores$model == model, ]
    plot(d$true_test_mean, d$predicted_mean, log = "xy", pch = 19,
         col = adjustcolor(cols[[model]], 0.55), xlim = c(0.005, 1), ylim = c(0.005, 1),
         xlab = "True mean test probability", ylab = "Mean predicted probability", main = model)
    abline(0, 1, lty = 2)
  }
})

# Figure 10: confidence-based selective classification, same test set.
save_example_diagnostics <- function(example, prefix) {
  save_example_plot <- function(name, draw, width = 10, height = 5) {
    save_simulation_plot(
      paste0(prefix, "_", name), draw, width = width, height = height
    )
  }

risk_coverage <- function(p, y) {
  confidence <- pmax(p, 1-p)
  o <- order(confidence, decreasing = TRUE)
  error <- as.integer(p > 0.5) != y
  data.frame(coverage = seq_along(o)/length(o), risk = cumsum(error[o])/seq_along(o))
}
risks <- lapply(example$probs, risk_coverage, y = example$test$y)
save_example_plot("10_risk_coverage", function() {
  par(mar = c(4, 4, 2, 1))
  r <- unlist(lapply(risks, function(d) d$risk[d$coverage >= 0.1]))
  plot(NA, xlim = c(0.1, 1), ylim = range(c(0, 1e-8, r)), xlab = "Proportion retained", ylab = "Classification error")
  for (model in models) lines(risks[[model]]$coverage, risks[[model]]$risk, col = cols[[model]], lwd = 2)
  legend("topleft", models, col = cols, lty = 1, bty = "n")
}, width = 6, height = 4.5)

# --------------------------------------------------------------
# 9. Optional posterior credible-interval diagnostics
# --------------------------------------------------------------
# For a binary Probit fit, `type = "draws"` returns one probability draw
# per row and test observation per column.
positive_draws <- function(fit, newdata) {
  d <- predict(fit, newdata = newdata, type = "draws")
  if (!is.matrix(d) || ncol(d) != nrow(newdata) || nrow(d) < 2L ||
      any(!is.finite(d)) || any(d < 0 | d > 1)) {
    stop("Unexpected binary probability-draw format.")
  }
  d
}

posterior_diagnostics <- function() {
  set.seed(810L)
  ids <- sample.int(nrow(example$test$X), min(1000L, nrow(example$test$X)))
  X <- example$test$X[ids, , drop = FALSE]
  truth <- example$test$probabilities[ids]
  nominal <- c(0.5, 0.8, 0.9, 0.95)
  quantile_probs <- c((1 - nominal) / 2, (1 + nominal) / 2)
  k <- order(truth)[unique(round(seq(1, length(truth), length.out = 24L)))]
  diagnostic_data <- lapply(models, function(model) {
    posterior_draws <- positive_draws(example$fits[[model]], newdata = X)
    bounds <- apply(
      posterior_draws, 2, quantile, probs = quantile_probs, names = FALSE
    )
    coverage <- do.call(rbind, lapply(seq_along(nominal), function(i) {
      lower <- bounds[i, ]
      upper <- bounds[i + length(nominal), ]
      data.frame(
        model = model, nominal = nominal[i],
        coverage = mean(truth >= lower & truth <= upper),
        width = mean(upper - lower)
      )
    }))
    list(coverage = coverage, draws = posterior_draws[, k, drop = FALSE])
  })
  coverage <- do.call(rbind, lapply(diagnostic_data, `[[`, "coverage"))
  selected_draws <- setNames(
    lapply(diagnostic_data, `[[`, "draws"), models
  )
  rm(diagnostic_data)
  invisible(gc())
  write.csv(
    coverage,
    file.path(out_dir, paste0(prefix, "_example_interval_coverage.csv")),
    row.names = FALSE
  )
  save_example_plot("11_credible_interval_coverage", function() {
    par(mfrow = c(1, 2), mar = c(4, 4, 2, 1))
    for (metric in c("coverage", "width")) {
      plot(NA, xlim = c(0.5, 0.95), ylim = if (metric == "coverage") c(0,1) else range(c(0,coverage$width)),
           xlab = "Nominal credible level", ylab = if (metric == "coverage") "Pointwise coverage" else "Mean interval width")
      if (metric == "coverage") abline(0, 1, lty = 2)
      for (model in models) {
        d <- coverage[coverage$model == model, ]
        lines(d$nominal, d[[metric]], col = cols[[model]], lwd = 2, type = "b", pch = 19)
      }
      legend("topleft", models, col = cols, lty = 1, pch = 19, bty = "n", cex = 0.75)
    }
  })
  # Predetermined quantiles of true probability, not selected by model error.
  save_example_plot("12_credible_intervals", function() {
    par(mar = c(4, 4, 2, 1))
    plot(seq_along(k), truth[k], ylim = c(0,1), pch = 4, xlab = "Test observations ordered by true probability", ylab = "Positive-class probability")
    for (i in seq_along(models)) {
      model <- models[i]; d <- selected_draws[[model]]
      b <- apply(d, 2, quantile, probs = c(0.025, 0.975), names = FALSE)
      x <- seq_along(k) + c(-0.15,0.15)[i]
      segments(x, b[1,], x, b[2,], col = cols[[model]], lwd = 2)
      points(x, colMeans(d), pch = 19, col = cols[[model]])
    }
    points(seq_along(k), truth[k], pch = 4)
    legend("topleft", c(models, "True probability"), col = c(cols, "black"), pch = c(19,19,4), bty = "n")
  }, width = 9, height = 5)
}
tryCatch(posterior_diagnostics(), error = function(e) {
  warning("Optional posterior interval plots skipped: ", conditionMessage(e))
})
}

for (scenario in seq_along(examples)) {
  example <- examples[[scenario]]
  prevalence_tag <- sprintf("prevalence_%02d", round(100 * prevalences[[scenario]]))
  message(sprintf(
    "Saving example graphs for %g%% prevalence in %s.",
    100 * prevalences[[scenario]], prevalence_tag
  ))
  save_example_plots(example, prevalence_tag)
  save_example_diagnostics(example, prevalence_tag)
  examples[[scenario]]$fits <- NULL
  invisible(gc())
}

# --------------------------------------------------------------
# 10. Summary tables
# --------------------------------------------------------------
summary_metrics <- c(names(metric_labels), "prevalence_bias")
average_scores <- do.call(rbind, lapply(prevalences, function(p) {
  do.call(rbind, lapply(models, function(model) {
    d <- simulation_scores[simulation_scores$prevalence == p & simulation_scores$model == model, ]
    data.frame(prevalence = p, model = model, n_pairs = nrow(d),
               as.list(setNames(vapply(summary_metrics, function(m) unname(mean_se(d[[m]])["mean"]), numeric(1)), summary_metrics)))
  }))
}))
paired_summary <- do.call(rbind, lapply(prevalences, function(p) {
  do.call(rbind, lapply(names(metric_labels), function(metric) {
    v <- paired$gain[paired$prevalence == p & paired$metric == metric]
    v <- v[is.finite(v)]; n <- length(v)
    s <- mean_se(v); half <- if (n > 1) qt(0.975, n-1)*s["se"] else NA_real_
    data.frame(prevalence = p, metric = metric, n_pairs = n, mean_gain = unname(s["mean"]),
               lower_95 = unname(s["mean"]-half), upper_95 = unname(s["mean"]+half),
               win_rate = if (n) mean(v > 0) else NA_real_)
  }))
}))
write.csv(average_scores, file.path(out_dir, "average_scores.csv"), row.names = FALSE)
write.csv(paired_summary, file.path(out_dir, "paired_summary.csv"), row.names = FALSE)
intercept_recovery_summary <- do.call(rbind, lapply(prevalences, function(p) {
  do.call(rbind, lapply(models, function(model) {
    d <- intercept_recovery[
      intercept_recovery$prevalence == p & intercept_recovery$model == model,
    ]
    estimated <- model == "AV-Intercept"
    estimates <- d$estimated_intercept
    data.frame(
      prevalence = p,
      model = model,
      n_replicates = nrow(d),
      true_intercept = unique(d$true_intercept)[[1L]],
      mean_estimate = mean(estimates),
      estimate_se = if (length(estimates) > 1L) sd(estimates) / sqrt(length(estimates)) else NA_real_,
      bias = mean(estimates - d$true_intercept),
      mean_absolute_error = mean(d$absolute_error),
      interval_coverage = if (estimated) mean(d$covered) else NA_real_,
      mean_interval_width = if (estimated) {
        mean(d$interval_upper - d$interval_lower)
      } else {
        NA_real_
      },
      row.names = NULL
    )
  }))
}))
write.csv(
  intercept_recovery_summary,
  file.path(out_dir, "intercept_recovery_summary.csv"),
  row.names = FALSE
)
save_simulation_plot("13_intercept_recovery", function() {
  par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
  x <- seq_along(prevalences)
  truth <- intercept_recovery_summary[
    intercept_recovery_summary$model == models[1], "true_intercept"
  ]
  estimates <- lapply(models, function(model) {
    intercept_recovery_summary[intercept_recovery_summary$model == model, ]
  })
  y_values <- c(truth, unlist(lapply(estimates, function(d) {
    c(d$mean_estimate - 1.96 * d$estimate_se,
      d$mean_estimate + 1.96 * d$estimate_se)
  })))
  plot(NA, xlim = c(0.7, length(x) + 0.3), ylim = range(y_values, finite = TRUE),
       xaxt = "n", xlab = "Target positive prevalence", ylab = "Probit intercept",
       main = "Mean recovery across replicates")
  axis(1, x, paste0(100 * prevalences, "%"))
  lines(x, truth, lty = 2, lwd = 2, col = "black")
  for (i in seq_along(models)) {
    d <- estimates[[i]]
    offset <- c(-0.06, 0.06)[i]
    points(x + offset, d$mean_estimate, type = "b", pch = 19,
           lwd = 2, col = cols[[models[i]]])
    ok <- is.finite(d$estimate_se)
    if (any(ok)) {
      arrows(x[ok] + offset, d$mean_estimate[ok] - 1.96 * d$estimate_se[ok],
             x[ok] + offset, d$mean_estimate[ok] + 1.96 * d$estimate_se[ok],
             angle = 90, code = 3, length = 0.04, col = cols[[models[i]]])
    }
  }
  legend("topleft", c(models, "True intercept"), col = c(cols, "black"),
         lty = c(1, 1, 2), pch = c(19, 19, NA), bty = "n", cex = 0.75)

  coverage <- intercept_recovery_summary[
    intercept_recovery_summary$model == "AV-Intercept", ]
  plot(x, coverage$interval_coverage, type = "b", pch = 19, lwd = 2,
       col = cols[["AV-Intercept"]], ylim = c(0, 1), xaxt = "n",
       xlab = "Target positive prevalence", ylab = "Coverage",
       main = "95% intercept interval coverage")
  axis(1, x, paste0(100 * prevalences, "%"))
  abline(h = 0.95, lty = 2, col = "black")
})
print(average_scores, row.names = FALSE)
print(paired_summary[paired_summary$metric %in% c("log_loss", "brier", "mspe"), ], row.names = FALSE)
print(intercept_recovery_summary, row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(out_dir, "session_info.txt"))
cat("\nResults saved to:", normalizePath(out_dir), "\n")
