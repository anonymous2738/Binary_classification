#!/usr/bin/env Rscript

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

parse_args <- function(args) {
  if (length(args) > 0L && identical(args[[1L]], "--args")) {
    args <- args[-1L]
  }
  options <- list(
    replicates = 3L,
    n = 1000L,
    burn_in = 2000L,
    draws = 4000L,
    tessellations = 200L,
    chains = 2L,
    seed = 2026L,
    out = file.path("Binary_Classification_testing", "intercept_results")
  )
  keys <- c(
    replicates = "replicates", n = "n", `burn-in` = "burn_in",
    draws = "draws", tessellations = "tessellations", chains = "chains",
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
    if (field == "out") {
      options[[field]] <- value
    } else {
      number <- suppressWarnings(as.numeric(value))
      if (length(number) != 1L || is.na(number) || !is.finite(number) ||
          number < 1 || number != floor(number)) {
        stop("--", key, " must be a positive whole number.")
      }
      options[[field]] <- as.integer(number)
    }
  }
  if (options$chains < 2L) {
    stop("--chains must be at least 2 for convergence diagnostics.")
  }
  options
}

options <- parse_args(commandArgs(trailingOnly = TRUE))
dir.create(options$out, recursive = TRUE, showWarnings = FALSE)
target_prevalences <- c(0.50, 0.25, 0.10, 0.05, 0.01)
methods <- c("no_intercept", "fixed_empirical", "estimated_intercept")
method_labels <- c(
  no_intercept = "No intercept",
  fixed_empirical = "Fixed empirical offset",
  estimated_intercept = "Estimated intercept"
)
method_colors <- c(
  no_intercept = "#2166ac",
  fixed_empirical = "#b2182b",
  estimated_intercept = "#1b7837"
)

truth_intercept <- function(target, slope = 1.5) {
  marginal <- function(intercept) {
    stats::integrate(
      function(x) stats::pnorm(intercept + slope * (x - 0.5)),
      lower = 0, upper = 1, rel.tol = 1e-10
    )$value
  }
  stats::uniroot(
    function(intercept) marginal(intercept) - target,
    interval = c(-12, 12), tol = 1e-10
  )$root
}

make_data <- function(n, target, slope) {
  intercept <- truth_intercept(target, slope)
  x <- matrix(stats::runif(n), ncol = 1L, dimnames = list(NULL, "x"))
  probability <- stats::pnorm(intercept + slope * (x[, 1L] - 0.5))
  label <- as.integer(stats::runif(n) < probability)
  attempts <- 1L
  while (length(unique(label)) < 2L && attempts < 100L) {
    label <- as.integer(stats::runif(n) < probability)
    attempts <- attempts + 1L
  }
  if (length(unique(label)) < 2L) {
    stop("Could not draw both classes; increase --n or change the seed.")
  }
  list(x = x, y = label, probability = probability, intercept = intercept)
}

roc_auc <- function(y, probability) {
  positives <- sum(y == 1L)
  negatives <- sum(y == 0L)
  ranks <- rank(probability, ties.method = "average")
  (sum(ranks[y == 1L]) - positives * (positives + 1) / 2) /
    (positives * negatives)
}

pr_auc <- function(y, probability) {
  order <- order(probability, decreasing = TRUE)
  sorted <- y[order]
  precision <- cumsum(sorted == 1L) / seq_along(sorted)
  mean(precision[sorted == 1L])
}

class_f1 <- function(actual, predicted, label) {
  true_positive <- sum(actual == label & predicted == label)
  false_positive <- sum(actual != label & predicted == label)
  false_negative <- sum(actual == label & predicted != label)
  denominator <- 2 * true_positive + false_positive + false_negative
  if (denominator == 0L) 0 else 2 * true_positive / denominator
}

score_predictions <- function(y, probability, truth) {
  predicted <- as.integer(probability >= 0.5)
  sensitivity <- mean(predicted[y == 1L] == 1L)
  specificity <- mean(predicted[y == 0L] == 0L)
  clipped <- pmin(1 - 1e-15, pmax(1e-15, probability))
  c(
    accuracy = mean(predicted == y),
    balanced_accuracy = (sensitivity + specificity) / 2,
    macro_f1 = mean(c(class_f1(y, predicted, 0L), class_f1(y, predicted, 1L))),
    roc_auc = roc_auc(y, probability),
    pr_auc = pr_auc(y, probability),
    brier_score = mean((probability - y)^2),
    log_loss = -mean(y * log(clipped) + (1 - y) * log(1 - clipped)),
    probability_mse = mean((probability - truth)^2)
  )
}

fit_method <- function(method, training, seed) {
  offset <- switch(
    method,
    no_intercept = NULL,
    fixed_empirical = stats::qnorm((sum(training$y) + 0.5) /
      (length(training$y) + 1)),
    estimated_intercept = NULL
  )
  estimate <- identical(method, "estimated_intercept")
  outcome <- if (is.null(offset)) {
    thiessen::probit_outcome(estimate_intercept = estimate)
  } else {
    thiessen::probit_outcome(offset = offset, estimate_intercept = FALSE)
  }
  control <- thiessen::thiessen_control(
    outcome = outcome,
    tessellations = options$tessellations,
    general_params = thiessen::general_params(
      burn_in = options$burn_in, draws = options$draws
    )
  )
  thiessen::thiessen(
    training$x,
    factor(training$y, levels = c(0, 1), labels = c("negative", "positive")),
    control = control, seed = seed, chains = options$chains
  )
}

metric_rows <- list()
intercept_rows <- list()
trace_rows <- list()
row_index <- 0L
for (prevalence_index in seq_along(target_prevalences)) {
  target <- target_prevalences[[prevalence_index]]
  for (replicate in seq_len(options$replicates)) {
    seed <- options$seed + prevalence_index * 100000L + replicate * 1000L
    set.seed(seed)
    training <- make_data(options$n, target, slope = 1.5)
    testing <- make_data(options$n, target, slope = 1.5)
    for (method_index in seq_along(methods)) {
      method <- methods[[method_index]]
      fit_seed <- seed + method_index
      elapsed <- system.time({
        fit <- fit_method(method, training, fit_seed)
        probability <- as.numeric(stats::predict(fit, testing$x))
      })[["elapsed"]]
      metrics <- score_predictions(testing$y, probability, testing$probability)
      draws <- posterior::as_draws_df(fit)
      beta0 <- draws$beta0
      posterior_summary <- posterior::summarise_draws(
        posterior::as_draws_array(fit), "rhat", "ess_bulk"
      )
      beta_summary <- posterior_summary[
        posterior_summary$variable == "beta0", , drop = FALSE
      ]

      row_index <- row_index + 1L
      metric_rows[[row_index]] <- data.frame(
        target_prevalence = target,
        truth_intercept = training$intercept,
        train_prevalence = mean(training$y),
        test_prevalence = mean(testing$y),
        replicate = replicate,
        method = method,
        runtime_seconds = elapsed,
        intercept_mean = mean(beta0),
        intercept_rhat = beta_summary$rhat[[1L]],
        intercept_ess_bulk = beta_summary$ess_bulk[[1L]],
        as.list(metrics),
        check.names = FALSE
      )
      intercept_rows[[row_index]] <- data.frame(
        target_prevalence = target, replicate = replicate, method = method,
        draw = seq_along(beta0), beta0 = beta0
      )
      trace_array <- posterior::as_draws_array(fit)[, , "beta0"]
      trace_rows[[row_index]] <- data.frame(
        target_prevalence = target, replicate = replicate, method = method,
        iteration = rep(seq_len(nrow(trace_array)), times = ncol(trace_array)),
        chain = rep(seq_len(ncol(trace_array)), each = nrow(trace_array)),
        beta0 = as.vector(trace_array)
      )
    }
  }
}

metric_data <- do.call(rbind, metric_rows)
intercept_data <- do.call(rbind, intercept_rows)
trace_data <- do.call(rbind, trace_rows)
utils::write.csv(
  metric_data, file.path(options$out, "metrics_by_replicate.csv"),
  row.names = FALSE
)
utils::write.csv(
  intercept_data, file.path(options$out, "intercept_draws.csv"),
  row.names = FALSE
)

plot_metric <- function(metric) {
  means <- aggregate(
    metric_data[[metric]],
    metric_data[c("target_prevalence", "method")],
    mean
  )
  errors <- aggregate(
    metric_data[[metric]],
    metric_data[c("target_prevalence", "method")],
    function(values) if (length(values) > 1L) {
      stats::sd(values) / sqrt(length(values))
    } else {
      0
    }
  )
  prevalence_order <- target_prevalences
  grDevices::pdf(
    file.path(options$out, paste0("metric_", metric, ".pdf")),
    width = 6, height = 5
  )
  on.exit(grDevices::dev.off())
  range_y <- range(c(means$x - errors$x, means$x + errors$x), finite = TRUE)
  padding <- max(diff(range_y) * 0.06, abs(range_y) * 0.05, 0.01)
  graphics::plot(
    NA, xlim = c(1, length(prevalence_order)),
    ylim = range_y + c(-1, 1) * padding,
    xaxt = "n", xlab = "Target marginal class-1 prevalence",
    ylab = gsub("_", " ", metric), main = gsub("_", " ", metric)
  )
  graphics::axis(
    1, at = seq_along(prevalence_order),
    labels = paste0(100 * prevalence_order, "%")
  )
  for (method in methods) {
    subset <- means[means$method == method, , drop = FALSE]
    uncertainty <- errors[errors$method == method, , drop = FALSE]
    position <- match(subset$target_prevalence, prevalence_order)
    order <- order(position)
    graphics::lines(
      position[order], subset$x[order], type = "b", pch = 19,
      col = method_colors[[method]]
    )
    graphics::segments(
      position[order], subset$x[order] - uncertainty$x[order],
      position[order], subset$x[order] + uncertainty$x[order],
      col = method_colors[[method]]
    )
  }
  graphics::legend(
    "topright", legend = unname(method_labels[methods]),
    col = method_colors[methods], lty = 1, pch = 19, bty = "n"
  )
}

metrics <- c(
  "accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "pr_auc",
  "brier_score", "log_loss", "probability_mse", "runtime_seconds"
)
for (metric in metrics) plot_metric(metric)

grDevices::pdf(
  file.path(options$out, "intercept_posterior.pdf"), width = 6, height = 5
)
graphics::par(mfrow = c(2, 3), mar = c(3, 3, 2, 1), oma = c(1, 1, 2, 0))
for (target in target_prevalences) {
  rows <- intercept_data[
    intercept_data$target_prevalence == target &
      intercept_data$method == "estimated_intercept", , drop = FALSE
  ]
  graphics::hist(
    rows$beta0, breaks = 30, probability = TRUE,
    main = paste0(100 * target, "% prevalence"),
    xlab = expression(beta[0]), col = "#b7d7b5", border = "white"
  )
  truth <- truth_intercept(target)
  graphics::abline(v = truth, col = "#b2182b", lwd = 2)
}
graphics::plot.new()
graphics::legend(
  "center", legend = "True generating intercept", col = "#b2182b",
  lty = 1, lwd = 2, bty = "n"
)
graphics::mtext("Estimated-intercept posterior draws", outer = TRUE, line = 0.5)
grDevices::dev.off()

grDevices::pdf(
  file.path(options$out, "intercept_trace.pdf"), width = 6, height = 5
)
graphics::par(mfrow = c(2, 3), mar = c(3, 3, 2, 1), oma = c(1, 1, 2, 0))
for (target in target_prevalences) {
  rows <- trace_data[
    trace_data$target_prevalence == target &
      trace_data$method == "estimated_intercept" &
      trace_data$replicate == 1L, , drop = FALSE
  ]
  graphics::plot(
    NA, xlim = range(rows$iteration), ylim = range(rows$beta0),
    xlab = "Iteration", ylab = expression(beta[0]),
    main = paste0(100 * target, "% prevalence")
  )
  for (chain in seq_len(options$chains)) {
    chain_rows <- rows[rows$chain == chain, , drop = FALSE]
    graphics::lines(chain_rows$iteration, chain_rows$beta0, col = chain)
  }
}
graphics::plot.new()
graphics::legend(
  "center", legend = paste("Chain", seq_len(options$chains)),
  col = seq_len(options$chains), lty = 1, bty = "n"
)
graphics::mtext("Estimated-intercept chain traces (replicate 1)", outer = TRUE, line = 0.5)
grDevices::dev.off()

grDevices::pdf(
  file.path(options$out, "intercept_convergence.pdf"), width = 6, height = 5
)
graphics::par(mfrow = c(2, 1), mar = c(4, 4, 2, 1))
estimated <- metric_data[
  metric_data$method == "estimated_intercept", , drop = FALSE
]
graphics::plot(
  NA, xlim = c(1, length(target_prevalences)), ylim = c(0.95, 1.1),
  xaxt = "n", xlab = "Target marginal class-1 prevalence",
  ylab = "Mean intercept R-hat",
  main = "Intercept rank-normalised split R-hat"
)
graphics::axis(1, at = seq_along(target_prevalences),
               labels = paste0(100 * target_prevalences, "%"))
graphics::abline(h = 1.01, lty = 2, col = "grey40")
by_prevalence <- aggregate(
  estimated$intercept_rhat, list(estimated$target_prevalence), mean,
  na.rm = TRUE
)
position <- match(by_prevalence$Group.1, target_prevalences)
graphics::lines(position, by_prevalence$x, type = "b", pch = 19,
                col = method_colors[["estimated_intercept"]])
all_ess <- estimated$intercept_ess_bulk
ess_limit <- max(400, ceiling(max(all_ess, na.rm = TRUE) / 100) * 100)
graphics::plot(
  NA, xlim = c(1, length(target_prevalences)), ylim = c(0, ess_limit),
  xaxt = "n", xlab = "Target marginal class-1 prevalence",
  ylab = "Mean intercept bulk ESS",
  main = "Intercept bulk effective sample size"
)
graphics::axis(1, at = seq_along(target_prevalences),
               labels = paste0(100 * target_prevalences, "%"))
graphics::abline(h = 400, lty = 2, col = "grey40")
by_prevalence <- aggregate(
  estimated$intercept_ess_bulk, list(estimated$target_prevalence), mean,
  na.rm = TRUE
)
position <- match(by_prevalence$Group.1, target_prevalences)
graphics::lines(position, by_prevalence$x, type = "b", pch = 19,
                col = method_colors[["estimated_intercept"]])
grDevices::dev.off()

message("Results and 6 x 5 inch PDFs written to ", options$out)
