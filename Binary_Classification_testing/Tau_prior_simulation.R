library(thiessen)

signal_strengths <- c(0, 0.5, 1, 3, 5)

# When sourced in R, rerun the file in a clean environment for each A.
if (!identical(Sys.getenv("THIESSEN_RUN_SINGLE_A", unset = ""), "1")) {
  script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  output_root <- Sys.getenv("THIESSEN_OUTPUT_ROOT", unset = "Tau_prior_results")
  started <- Sys.time()

  run_one_A_in_session <- function(script_path) {
    env_names <- c(
      "THIESSEN_RUN_SINGLE_A",
      "THIESSEN_SIGNAL_STRENGTH",
      "THIESSEN_OUTPUT_ROOT",
      "THIESSEN_OUTPUT_DIR"
    )
    previous <- Sys.getenv(env_names, unset = NA_character_)
    on.exit({
      for (name in env_names) {
        if (is.na(previous[[name]])) {
          Sys.unsetenv(name)
        } else {
          do.call(Sys.setenv, stats::setNames(list(previous[[name]]), name))
        }
      }
    }, add = TRUE)

    for (i in seq_along(signal_strengths)) {
      A <- signal_strengths[[i]]
      A_label <- format(A, trim = TRUE, scientific = FALSE)
      cat(sprintf(
        "\nStarting A = %s (%d/%d); %d signal strengths after this one.\n",
        A_label, i, length(signal_strengths), length(signal_strengths) - i
      ))
      flush.console()

      Sys.setenv(
        THIESSEN_RUN_SINGLE_A = "1",
        THIESSEN_SIGNAL_STRENGTH = A_label,
        THIESSEN_OUTPUT_ROOT = output_root,
        THIESSEN_OUTPUT_DIR = ""
      )
      run_env <- new.env(parent = globalenv())
      sys.source(script_path, envir = run_env)
      rm(run_env)
      invisible(gc())

      elapsed <- as.numeric(difftime(Sys.time(), started, units = "secs"))
      remaining <- length(signal_strengths) - i
      eta <- elapsed / i * remaining
      cat(sprintf(
        "Finished A = %s (%d/%d); %d remaining; elapsed %.1f min; estimated remaining %.1f min.\n",
        A_label, i, length(signal_strengths), remaining,
        elapsed / 60, eta / 60
      ))
      flush.console()
    }
  }

  if (length(script_arg) && !interactive()) {
    script_path <- normalizePath(
      sub("^--file=", "", script_arg[[1L]]),
      mustWork = TRUE
    )
    rscript <- file.path(R.home("bin"), "Rscript")
    for (i in seq_along(signal_strengths)) {
      A <- signal_strengths[[i]]
      A_label <- format(A, trim = TRUE, scientific = FALSE)
      cat(sprintf(
        "\nStarting A = %s (%d/%d); %d signal strengths after this one.\n",
        A_label, i, length(signal_strengths), length(signal_strengths) - i
      ))
      flush.console()

      status <- system2(
        rscript,
        args = shQuote(script_path),
        env = c(
          "THIESSEN_RUN_SINGLE_A=1",
          paste0("THIESSEN_SIGNAL_STRENGTH=", A_label),
          paste0("THIESSEN_OUTPUT_ROOT=", output_root),
          "THIESSEN_OUTPUT_DIR="
        ),
        stdout = "",
        stderr = ""
      )
      if (!is.null(status) && status != 0L) {
        stop("Simulation failed for A = ", A_label, " (exit status ", status, ").")
      }

      elapsed <- as.numeric(difftime(Sys.time(), started, units = "secs"))
      remaining <- length(signal_strengths) - i
      eta <- elapsed / i * remaining
      cat(sprintf(
        "Finished A = %s (%d/%d); %d remaining; elapsed %.1f min; estimated remaining %.1f min.\n",
        A_label, i, length(signal_strengths), remaining,
        elapsed / 60, eta / 60
      ))
      flush.console()
    }
    cat("\nAll A values completed. Results saved in ", output_root, "/.\n", sep = "")
    quit(save = "no", status = 0L)
  }

  source_frames <- vapply(sys.frames(), function(frame) {
    path <- frame$ofile
    if (is.null(path) || !length(path)) NA_character_ else as.character(path[[1L]])
  }, character(1))
  source_frames <- source_frames[!is.na(source_frames)]
  if (!length(source_frames)) {
    stop("Could not locate the sourced file; use source() on the complete script.")
  }
  run_one_A_in_session(normalizePath(tail(source_frames, 1L), mustWork = TRUE))
} else {

# ============================================================
# 1. Simulation settings
# ============================================================

set.seed(10012001)

n_train <- 1000
n_test <- 2000
P <- 10
n_chains <- 4L
available_threads <- parallel::detectCores(logical = FALSE)
if (is.na(available_threads)) available_threads <- 1L
n_threads <- min(n_chains, available_threads)

signal_strength <- suppressWarnings(as.numeric(
  Sys.getenv("THIESSEN_SIGNAL_STRENGTH", unset = "3")
))
if (length(signal_strength) != 1L || !is.finite(signal_strength) ||
    signal_strength < 0) {
  stop("THIESSEN_SIGNAL_STRENGTH must be one finite, non-negative number.")
}

out_dir_override <- Sys.getenv("THIESSEN_OUTPUT_DIR", unset = "")
output_root <- Sys.getenv("THIESSEN_OUTPUT_ROOT", unset = "Tau_prior_results")
out_dir <- if (nzchar(out_dir_override)) {
  out_dir_override
} else {
  file.path(
    output_root,
    paste0("A_", format(signal_strength, trim = TRUE, scientific = FALSE))
  )
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

col_original <- "firebrick"
col_adaptive <- "darkorange"
col_original_intercept <- "royalblue"
col_adaptive_intercept <- "forestgreen"

# ============================================================
# 2. Generating function
# ============================================================

interaction_signal <- function(x, A = 1) {

  A * (
    sin(2 * pi * x[, 1]) * (0.5 + x[, 2]) +
    2 * (x[, 3] - 0.5) * cos(pi * x[, 4]) +
    4 * (x[, 5] - 0.5) * (x[, 6] - 0.5)
  )

}

interaction_probabilities <- function(x, A = 1) {

  pnorm(interaction_signal(x, A))

}

sim_interaction <- function(N, P, A = signal_strength) {

  X <- matrix(runif(N * P), nrow = N, ncol = P)

  colnames(X) <- paste0("X", seq_len(P))

  probabilities <- interaction_probabilities(X, A)

  y <- rbinom(N, size = 1, prob = probabilities)

  Y <- factor(
    y,
    levels = c(0, 1),
    labels = c("negative", "positive")
  )

  list(
    X = X,
    Y = Y,
    y = y,
    probabilities = probabilities
  )

}

# ============================================================
# 3. Generate training and testing data
# ============================================================

training_data <- sim_interaction(n_train, P)
test_data <- sim_interaction(n_test, P)

X_train <- training_data$X
X_test <- test_data$X

y_train <- training_data$Y
y_test <- test_data$y

p_true <- test_data$probabilities

print(table(y_train))
print(prop.table(table(y_train)))
cat("\nRunning four model fits for signal strength A =", signal_strength, "\n")
cat("Using", n_chains, "chains across", n_threads, "threads per fit.\n")
flush.console()

# ============================================================
# 4. Original Binary AddiVortes controls
# ============================================================

control_original <- thiessen::thiessen_control(

  outcome = thiessen::probit_outcome(
    estimate_intercept = FALSE,
    adaptive_shrinkage = FALSE
  ),

  tessellations = 200,

  general_params = thiessen::general_params(
    burn_in = 2500,
    draws = 2500
  )

)

# ============================================================
# 5. Adaptive Binary AddiVortes controls
# ============================================================

control_adaptive <- thiessen::thiessen_control(

  outcome = thiessen::probit_outcome(
    estimate_intercept = FALSE,
    adaptive_shrinkage = TRUE
  ),

  tessellations = 200,

  general_params = thiessen::general_params(
    burn_in = 2500,
    draws = 2500
  )

)

# ============================================================
# 6. Original Binary AddiVortes with estimated intercept
# ============================================================

control_original_intercept <- thiessen::thiessen_control(

  outcome = thiessen::probit_outcome(
    estimate_intercept = TRUE,
    adaptive_shrinkage = FALSE
  ),

  tessellations = 200,

  general_params = thiessen::general_params(
    burn_in = 2500,
    draws = 2500
  )

)

# ============================================================
# 7. Adaptive Binary AddiVortes with estimated intercept
# ============================================================

control_adaptive_intercept <- thiessen::thiessen_control(

  outcome = thiessen::probit_outcome(
    estimate_intercept = TRUE,
    adaptive_shrinkage = TRUE
  ),

  tessellations = 200,

  general_params = thiessen::general_params(
    burn_in = 2500,
    draws = 2500
  )

)

# ============================================================
# 8. Fit original Binary AddiVortes
# ============================================================

time_original <- system.time({

  Model_AddiVortes_original <- thiessen::thiessen(
    X_train,
    y_train,
    control = control_original,
    seed = 2026,
    chains = n_chains,
    threads = n_threads
  )

})

print(time_original)

# ============================================================
# 9. Fit adaptive Binary AddiVortes
# ============================================================

time_adaptive <- system.time({

  Model_AddiVortes_adaptive <- thiessen::thiessen(
    X_train,
    y_train,
    control = control_adaptive,
    seed = 2026,
    chains = n_chains,
    threads = n_threads
  )

})

print(time_adaptive)

# ============================================================
# 10. Fit original Binary AddiVortes with estimated intercept
# ============================================================

time_original_intercept <- system.time({

  Model_AddiVortes_original_intercept <- thiessen::thiessen(
    X_train,
    y_train,
    control = control_original_intercept,
    seed = 2026,
    chains = n_chains,
    threads = n_threads
  )

})

print(time_original_intercept)

# ============================================================
# 11. Fit adaptive Binary AddiVortes with estimated intercept
# ============================================================

time_adaptive_intercept <- system.time({

  Model_AddiVortes_adaptive_intercept <- thiessen::thiessen(
    X_train,
    y_train,
    control = control_adaptive_intercept,
    seed = 2026,
    chains = n_chains,
    threads = n_threads
  )

})

print(time_adaptive_intercept)

# ============================================================
# 12. Posterior predictive probabilities
# ============================================================

predict_positive <- function(fit, newdata) {

  prob <- predict(
    fit,
    newdata = newdata,
    type = "mean"
  )

  if (!is.numeric(prob) ||
      is.matrix(prob) ||
      is.data.frame(prob) ||
      length(prob) != nrow(newdata) ||
      any(!is.finite(prob)) ||
      any(prob < 0 | prob > 1)) {

    stop("Invalid predicted probabilities.")

  }

  as.numeric(prob)

}

p_original <- predict_positive(
  Model_AddiVortes_original,
  X_test
)

p_adaptive <- predict_positive(
  Model_AddiVortes_adaptive,
  X_test
)

p_original_intercept <- predict_positive(
  Model_AddiVortes_original_intercept,
  X_test
)

p_adaptive_intercept <- predict_positive(
  Model_AddiVortes_adaptive_intercept,
  X_test
)

# ============================================================
# 13. Classification and probability metrics
# ============================================================

classification_metrics <- function(p, y, p_true) {

  predicted <- as.integer(p > 0.5)

  confusion <- table(
    factor(y, levels = c(0, 1)),
    factor(predicted, levels = c(0, 1))
  )

  TP <- diag(confusion)

  recall <- TP / rowSums(confusion)

  f1_denominator <- rowSums(confusion) +
    colSums(confusion)

  f1 <- ifelse(
    f1_denominator == 0,
    0,
    2 * TP / f1_denominator
  )

  p_safe <- pmin(pmax(p, 1e-15), 1 - 1e-15)

  c(

    Accuracy = mean(predicted == y),

    Balanced_Accuracy = mean(recall),

    Macro_F1 = mean(f1),

    Log_Loss = -mean(
      y * log(p_safe) +
        (1 - y) * log(1 - p_safe)
    ),

    Brier = mean((p - y)^2),

    MSPE = mean((p - p_true)^2),

    MAE = mean(abs(p - p_true)),

    Probability_Bias = mean(p - p_true),

    Latent_SD = sd(
      qnorm(pmin(pmax(p, 1e-6), 1 - 1e-6))
    )

  )

}

results <- rbind(

  Original = classification_metrics(
    p_original, y_test, p_true
  ),

  Adaptive = classification_metrics(
    p_adaptive, y_test, p_true
  ),

  `Original + intercept` = classification_metrics(
    p_original_intercept, y_test, p_true
  ),

  `Adaptive + intercept` = classification_metrics(
    p_adaptive_intercept, y_test, p_true
  )
)

results <- cbind(
  results,
  Runtime = c(
    time_original[["elapsed"]],
    time_adaptive[["elapsed"]],
    time_original_intercept[["elapsed"]],
    time_adaptive_intercept[["elapsed"]]
  )
)

print(round(results, 5))
results_output <- data.frame(
  A = signal_strength,
  Chains = n_chains,
  Threads = n_threads,
  Model = rownames(results),
  results,
  row.names = NULL,
  check.names = FALSE
)
write.csv(results_output, file.path(out_dir, "model_metrics.csv"), row.names = FALSE)

# Percentage improvements in probability metrics

error_metrics <- c("Log_Loss", "Brier", "MSPE", "MAE")

improvement <- rbind(
  `Fixed intercept` = 100 * (
    results["Original", error_metrics] -
      results["Adaptive", error_metrics]
  ) / results["Original", error_metrics],
  `Estimated intercept` = 100 * (
    results["Original + intercept", error_metrics] -
      results["Adaptive + intercept", error_metrics]
  ) / results["Original + intercept", error_metrics]
)

cat("\nPercentage reduction in prediction error:\n")

print(round(improvement, 2))
write.csv(
  cbind(A = signal_strength, Comparison = rownames(improvement), improvement),
  file.path(out_dir, "adaptive_improvement_percent.csv"),
  row.names = FALSE
)

# ============================================================
# Trace plots for the adaptive global variance tau^2
# ============================================================

extract_tau_trace <- function(fit) {
  draws <- unclass(posterior::as_draws_array(fit))
  variables <- dimnames(draws)[[3L]]
  if (!"tau2" %in% variables) {
    stop("Adaptive probit fit does not contain tau2 posterior draws.")
  }
  draws[, , "tau2"]
}

tau_traces <- list(
  "Adaptive" = extract_tau_trace(Model_AddiVortes_adaptive),
  "Adaptive + intercept" = extract_tau_trace(Model_AddiVortes_adaptive_intercept)
)
tau_trace_means <- do.call(rbind, lapply(names(tau_traces), function(model) {
  data.frame(
    A = signal_strength,
    Chains = n_chains,
    Threads = n_threads,
    Model = model,
    Iteration = seq_len(nrow(tau_traces[[model]])),
    Mean_tau2 = rowMeans(tau_traces[[model]]),
    row.names = NULL
  )
}))
write.csv(
  tau_trace_means,
  file.path(out_dir, "tau2_chain_mean_traces.csv"),
  row.names = FALSE
)
trace_limits <- range(unlist(tau_traces), finite = TRUE)
chain_colours <- grDevices::hcl.colors(n_chains, "Dark 3")

grDevices::pdf(
  file.path(out_dir, "tau2_traces.pdf"),
  width = 10,
  height = 5
)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
for (model in names(tau_traces)) {
  trace <- tau_traces[[model]]
  matplot(
    seq_len(nrow(trace)),
    trace,
    type = "l",
    lty = 1,
    col = chain_colours,
    xlab = "Iteration",
    ylab = expression(tau^2),
    main = model,
    ylim = trace_limits
  )
  legend(
    "topright",
    legend = paste("Chain", seq_len(ncol(trace))),
    col = chain_colours,
    lty = 1,
    bty = "n",
    cex = 0.8
  )
}
par(mfrow = c(1, 1))
grDevices::dev.off()

# ============================================================
# Metric trends across the requested signal strengths
# ============================================================

results_root <- dirname(out_dir)
metric_files <- file.path(
  results_root,
  paste0(
    "A_",
    vapply(
      signal_strengths,
      format,
      character(1),
      trim = TRUE,
      scientific = FALSE
    )
  ),
  "model_metrics.csv"
)
available_files <- metric_files[file.exists(metric_files)]
read_compatible_metrics <- function(path) {
  data <- read.csv(path, check.names = FALSE)
  if (!all(c("Chains", "Threads") %in% names(data))) return(NULL)
  data <- data[data$Chains == n_chains & data$Threads == n_threads, ,
               drop = FALSE]
  if (!nrow(data)) NULL else data
}
trend_parts <- Filter(
  Negate(is.null),
  lapply(available_files, read_compatible_metrics)
)
trend_data <- if (length(trend_parts)) do.call(rbind, trend_parts) else NULL

metric_names <- c(
  "Accuracy", "Balanced_Accuracy", "Macro_F1", "Log_Loss", "Brier",
  "MSPE", "MAE", "Probability_Bias", "Latent_SD", "Runtime"
)
metric_titles <- c(
  Accuracy = "Accuracy",
  Balanced_Accuracy = "Balanced accuracy",
  Macro_F1 = "Macro F1",
  Log_Loss = "Log loss",
  Brier = "Brier score",
  MSPE = "Probability MSPE",
  MAE = "Mean absolute error",
  Probability_Bias = "Probability bias",
  Latent_SD = "Predicted latent SD",
  Runtime = "Fit runtime (seconds)"
)
trend_models <- c(
  "Original", "Adaptive", "Original + intercept", "Adaptive + intercept"
)
trend_colours <- c(
  "Original" = col_original,
  "Adaptive" = col_adaptive,
  "Original + intercept" = col_original_intercept,
  "Adaptive + intercept" = col_adaptive_intercept
)

if (!is.null(trend_data) && nrow(trend_data) > 0L) {
  plot_metric_group <- function(metrics, filename, models = trend_models,
                                show_legend = TRUE, show_titles = TRUE,
                                shared_x_label = FALSE) {
    plotted_data <- trend_data[trend_data$Model %in% models, , drop = FALSE]
    grDevices::pdf(
      file.path(results_root, filename),
      width = 12,
      height = 4.5
    )
    par(mfrow = c(1, length(metrics)),
        mar = c(if (shared_x_label) 2.5 else 4, 4, 3, 1),
        oma = c(if (shared_x_label) 2.5 else 0, 0, 0, 0))
    for (metric in metrics) {
      observed <- plotted_data[[metric]]
      y_limits <- range(observed, finite = TRUE)
      if (!all(is.finite(y_limits))) y_limits <- c(0, 1)
      if (diff(y_limits) == 0) {
        padding <- max(abs(y_limits[1L]) * 0.05, 0.01)
        y_limits <- y_limits + c(-padding, padding)
      }
      plot(
        NA,
        xlim = range(signal_strengths),
        ylim = y_limits,
        xlab = if (shared_x_label) "" else "Signal strength A",
        ylab = metric_titles[[metric]],
        main = if (show_titles) metric_titles[[metric]] else ""
      )
      for (model in models) {
        model_data <- plotted_data[plotted_data$Model == model, , drop = FALSE]
        model_data <- model_data[order(model_data$A), , drop = FALSE]
        if (nrow(model_data)) {
          lines(
            model_data$A,
            model_data[[metric]],
            type = "b",
            pch = 19,
            lwd = 2,
            col = trend_colours[[model]]
          )
        }
      }
      if (show_legend && identical(metric, metrics[1L])) {
        legend(
          "topright",
          legend = models,
          col = trend_colours[models],
          lty = 1,
          pch = 19,
          bty = "n",
          cex = 0.65
        )
      }
    }
    if (shared_x_label) {
      mtext("Signal strength A", side = 1, outer = TRUE, line = 1)
    }
    par(mfrow = c(1, 1))
    grDevices::dev.off()
  }

  plot_metric_group(
    c("Accuracy", "Balanced_Accuracy", "Macro_F1"),
    "classification_metrics_by_signal_strength.pdf",
    models = c("Original + intercept", "Adaptive + intercept"),
    show_legend = FALSE,
    show_titles = FALSE
  )
  plot_metric_group(
    c("Log_Loss", "Brier", "MSPE"),
    "probability_metrics_by_signal_strength.pdf",
    models = c("Original + intercept", "Adaptive + intercept"),
    show_legend = FALSE,
    show_titles = FALSE,
    shared_x_label = TRUE
  )

  trace_files <- file.path(
    results_root,
    paste0(
      "A_",
      vapply(
        signal_strengths,
        format,
        character(1),
        trim = TRUE,
        scientific = FALSE
      )
    ),
    "tau2_chain_mean_traces.csv"
  )
  available_trace_files <- trace_files[file.exists(trace_files)]
  trace_parts <- Filter(
    Negate(is.null),
    lapply(available_trace_files, function(path) {
      data <- read.csv(path, check.names = FALSE)
      if (!all(c("Chains", "Threads", "Mean_tau2") %in% names(data))) {
        return(NULL)
      }
      data <- data[
        data$Chains == n_chains & data$Threads == n_threads,
        ,
        drop = FALSE
      ]
      if (!nrow(data)) NULL else data
    })
  )
  all_tau_traces <- if (length(trace_parts)) {
    do.call(rbind, trace_parts)
  } else {
    NULL
  }
  if (!is.null(all_tau_traces)) {
    all_tau_traces <- all_tau_traces[
      all_tau_traces$Model == "Adaptive + intercept", , drop = FALSE
    ]
  }
  if (!is.null(all_tau_traces) && nrow(all_tau_traces)) {
    A_colours <- stats::setNames(
      grDevices::hcl.colors(length(signal_strengths), "Dark 3"),
      vapply(
        signal_strengths,
        format,
        character(1),
        trim = TRUE,
        scientific = FALSE
      )
    )
    grDevices::pdf(
      file.path(results_root, "tau2_mean_chain_traces_by_signal_strength.pdf"),
      width = 10,
      height = 6
    )
    y_limits <- range(all_tau_traces$Mean_tau2, finite = TRUE)
    if (diff(y_limits) == 0) {
      padding <- max(abs(y_limits[1L]) * 0.05, 0.01)
      y_limits <- y_limits + c(-padding, padding)
    }
    plot(
      NA,
      xlim = range(all_tau_traces$Iteration),
      ylim = y_limits,
      xlab = "Iteration",
      ylab = expression("Mean across chains of " * tau^2)
    )
    for (A in signal_strengths) {
      trace <- all_tau_traces[
        all_tau_traces$A == A,
        ,
        drop = FALSE
      ]
      trace <- trace[order(trace$Iteration), , drop = FALSE]
      if (nrow(trace)) {
        lines(
          trace$Iteration,
          trace$Mean_tau2,
          col = A_colours[[format(A, trim = TRUE, scientific = FALSE)]],
          lty = 1,
          lwd = 1.5
        )
      }
    }
    legend(
      "topleft",
      legend = paste("A =", signal_strengths),
      col = A_colours,
      lty = 1,
      bty = "n",
      cex = 0.75
    )
    grDevices::dev.off()
  } else {
    message(
      "No combined tau2 trace graph yet: run all A values with the same chain/thread settings."
    )
  }

  cat(
    "\nMetric trends include A =",
    paste(sort(unique(trend_data$A)), collapse = ", "),
    "\n"
  )
} else {
  message(
    "No metric-trend graph yet: run all A values with the same chain/thread settings."
  )
}

# ============================================================
# 14. True versus estimated probabilities
# ============================================================

grDevices::pdf(
  file.path(out_dir, "true_vs_estimated_probabilities.pdf"),
  width = 7,
  height = 4
)

layout(matrix(1:2, nrow = 1), widths = c(3.9, 3.1))
par(
  mar = c(2.5, 4, 1, 0.5),
  oma = c(2.5, 0, 0, 0),
  pty = "s"
)

plot_probability_comparison <- function(probability, colour, show_y_axis = TRUE) {
  par(mar = c(2.5, if (show_y_axis) 4.5 else 0.5, 1, 0.5))
  plot(
    p_true,
    probability,
    pch = 16,
    cex = 0.5,
    col = adjustcolor(colour, alpha.f = 0.25),
    xlim = c(0, 1),
    ylim = c(0, 1),
    xlab = "",
    ylab = if (show_y_axis) "Estimated probability" else "",
    yaxt = if (show_y_axis) "s" else "n",
    asp = 1
  )

  abline(0, 1, lty = 2, lwd = 2)
  lines(lowess(p_true, probability), col = colour, lwd = 3)
}

plot_probability_comparison(
  p_original_intercept,
  col_original_intercept
)

plot_probability_comparison(
  p_adaptive_intercept,
  col_adaptive_intercept,
  show_y_axis = FALSE
)

mtext("True probability", side = 1, outer = TRUE, line = 1)
par(mfrow = c(1, 1))
grDevices::dev.off()

cat("\nSignal strength A =", signal_strength, "\n")
cat("Results saved in:", normalizePath(out_dir), "\n")

}

