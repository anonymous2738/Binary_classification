# ============================================================
# Binary AddiVortes: rotated-axis and sinusoid simulations
# Generates publication-ready PDF/PNG figures and CSV results.
# Run with the user's locally modified thiessen R package.
# ============================================================

required <- c("thiessen", "BART", "randomForest", "xgboost", "ggplot2")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) stop("Install missing packages before running: ", paste(missing, collapse = ", "),
                          "\nUse your own modified source build of thiessen.")
library(ggplot2)

# ----------------------- Settings ---------------------------
n_train <- 1000L
n_test <- 2000L
n_reps <- 1L         # one run per rotation angle and sinusoid amplitude
n_tess <- 200L
burn_in <- 2500L
n_draws <- 2500L
n_chains <- 4L
n_workers_requested <- 4L    # simultaneous settings; increase only if memory permits
estimate_intercept <- TRUE  # original binary formulation
hierarchical_shrinkage <- TRUE
n_trees_bart <- 200L
bart_k <- 2                  # explicit fixed setting, not tuned
rf_trees <- 500L
xgb_rounds <- 200L
xgb_threads <- 1L
grid_size <- 150L
x_limits <- c(-1, 1)          # symmetric domain, see manuscript discrepancy
rotation_angles <- seq(0, pi/4, length.out = 13L) # includes pi/6
amplitudes <- seq(0, 1, by = 0.1)                # includes 0.5
representative_theta <- pi/6
representative_alpha <- 0.5
base_seed <- 2026L
available_cores <- parallel::detectCores(logical = FALSE)
if (is.na(available_cores) || available_cores < 1L) available_cores <- 1L
if (length(n_workers_requested) != 1L || is.na(n_workers_requested) ||
    n_workers_requested < 1L || n_workers_requested != as.integer(n_workers_requested)) {
  stop("n_workers_requested must be a positive integer.")
}
n_workers <- min(n_workers_requested, available_cores,
                 n_reps * max(length(rotation_angles), length(amplitudes)))
n_threads <- min(n_chains, max(1L, available_cores %/% n_workers))
message(sprintf("Running up to %d settings concurrently, with up to %d AddiVortes threads per setting.",
                n_workers, n_threads))
out_dir <- "Binary_Rotated_Sinusoid_Results"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Methods in the accuracy curves; heatmaps match the manuscript.
models <- c("AddiVortes", "BART", "Random forests", "XGBoost")
model_colours <- c("AddiVortes" = "#D55E00", "BART" = "#7851A9",
                   "Random forests" = "#0072B2", "XGBoost" = "#009E73")
model_shapes <- c("AddiVortes" = 16, "BART" = 17,
                  "Random forests" = 15, "XGBoost" = 18)
progress_state <- new.env(parent = emptyenv())
progress_state$total <- n_reps * (length(rotation_angles) + length(amplitudes))
progress_state$completed <- 0L
progress_state$started <- Sys.time()

format_duration <- function(seconds) {
  if (!is.finite(seconds) || seconds < 0) return("estimating")
  seconds <- as.integer(round(seconds))
  sprintf("%02d:%02d:%02d", seconds %/% 3600L,
          (seconds %% 3600L) %/% 60L, seconds %% 60L)
}

announce_stage <- function(stage) {
  message(sprintf("  [%d/%d] %s",
                  progress_state$current, progress_state$total, stage))
}

finish_setting <- function(experiment, replicate, parameter) {
  progress_state$completed <- progress_state$completed + 1L
  elapsed <- as.numeric(difftime(Sys.time(), progress_state$started,
                                 units = "secs"))
  remaining <- progress_state$total - progress_state$completed
  eta <- if (progress_state$completed > 0L) {
    elapsed / progress_state$completed * remaining
  } else {
    Inf
  }
  message(sprintf(
    "Completed %s | repetition %d/%d | parameter %.5f | %d/%d done, %d remaining | elapsed %s | ETA %s",
    experiment, replicate, n_reps, parameter,
    progress_state$completed, progress_state$total, remaining,
    format_duration(elapsed), format_duration(eta)
  ))
}

# -------------------- Generating functions ------------------
rotated_axis <- function(x, theta) {
  u1 <- cos(theta) * x[, 1L] - sin(theta) * x[, 2L]
  u2 <- sin(theta) * x[, 1L] + cos(theta) * x[, 2L]
  as.integer(u1 * u2 > 0)
}

sinusoid <- function(x, alpha) {
  as.integer(x[, 2L] > alpha * sin(10 * x[, 1L]))
}

generate_x <- function(n) {
  matrix(runif(2L * n, min = x_limits[1], max = x_limits[2]),
         nrow = n, ncol = 2L, dimnames = list(NULL, c("x1", "x2")))
}

# Same covariate samples for each parameter value within a repetition.
# Training and test covariates are independently generated.
make_design <- function(replicate) {
  set.seed(base_seed + replicate)
  list(train = generate_x(n_train), test = generate_x(n_test))
}

axis_values <- seq(x_limits[1], x_limits[2], length.out = grid_size)
grid <- expand.grid(x1 = axis_values, x2 = axis_values)
X_grid <- as.matrix(grid)

# --------------------- Model controls -----------------------
control <- thiessen::thiessen_control(
  outcome = thiessen::probit_outcome(
    estimate_intercept = estimate_intercept,
    sigma_beta = 1,
    adaptive_shrinkage = hierarchical_shrinkage
  ),
  tessellations = n_tess,
  general_params = thiessen::general_params(burn_in = burn_in, draws = n_draws)
)

validate_prob <- function(p, n, method) {
  if (!is.numeric(p) || !is.null(dim(p)) || length(p) != n ||
      any(!is.finite(p)) ||
      any(p < -1e-10 | p > 1 + 1e-10)) {
    stop(method, " returned invalid positive-class probabilities.")
  }
  pmin(1, pmax(0, as.numeric(p)))
}

# Fit each algorithm once per dataset, except BART which is run in
# independent chains and pooled (equal numbers of posterior draws).
# Test and optional heatmap points are predicted together to avoid refits.
fit_predict <- function(x_train, y_train, x_new, seed) {
  if (length(unique(y_train)) != 2L) {
    stop("Both classes must be present in the training data. Check x_limits.")
  }
  y_factor <- factor(y_train, levels = c(0, 1), labels = c("negative", "positive"))
  out <- vector("list", length(models)); names(out) <- models

  announce_stage(sprintf("Fitting AddiVortes (%d chains)", n_chains))
  out[["AddiVortes"]] <- validate_prob(
    thiessen::thiessen(x_train, y_factor, control = control,
                       seed = seed, chains = n_chains, threads = n_threads,
                       x_test = x_new),
    nrow(x_new), "AddiVortes")
  announce_stage("AddiVortes fit and predictions complete")

  bart_probs <- matrix(NA_real_, nrow = nrow(x_new), ncol = n_chains)
  for (ch in seq_len(n_chains)) {
    announce_stage(sprintf("Fitting BART chain %d/%d", ch, n_chains))
    set.seed(seed + 100L + ch)
    invisible(utils::capture.output(
      bart <- BART::pbart(x.train = x_train, y.train = y_train,
                          x.test = x_new, ntree = n_trees_bart, k = bart_k,
                          nskip = burn_in, ndpost = n_draws, keepevery = 1L,
                          printevery = .Machine$integer.max),
      file = base::nullfile()
    ))
    bart_probs[, ch] <- validate_prob(bart$prob.test.mean, nrow(x_new), "BART")
    rm(bart)
  }
  out[["BART"]] <- rowMeans(bart_probs)
  announce_stage("BART chains and predictions complete")

  announce_stage("Fitting random forest")
  set.seed(seed + 200L)
  rf <- randomForest::randomForest(x = x_train, y = y_factor,
                                    ntree = rf_trees, mtry = 2L)
  out[["Random forests"]] <- validate_prob(
    predict(rf, newdata = x_new, type = "prob")[, "positive"],
    nrow(x_new), "Random forests")
  rm(rf)
  announce_stage("Random forest fit and predictions complete")

  announce_stage("Fitting XGBoost")
  set.seed(seed + 300L)
  booster <- xgboost::xgb.train(
    params = list(objective = "binary:logistic", eval_metric = "logloss",
                  max_depth = 4L, eta = 0.05, nthread = xgb_threads,
                  subsample = 1, colsample_bytree = 1, seed = seed + 300L),
    data = xgboost::xgb.DMatrix(x_train, label = y_train, nthread = xgb_threads),
    nrounds = xgb_rounds, verbose = 0
  )
  out[["XGBoost"]] <- validate_prob(
    predict(booster, xgboost::xgb.DMatrix(x_new, nthread = xgb_threads)),
    nrow(x_new), "XGBoost")
  announce_stage("XGBoost fit and predictions complete")
  out
}

scores <- function(p, y) {
  # Deterministic generating labels are also the true probabilities (0/1).
  if (!all(c(0, 1) %in% y)) {
    stop("Both classes must be present in the test data to calculate balanced accuracy.")
  }
  predicted <- as.integer(p > 0.5)
  q <- pmin(pmax(p, 1e-15), 1 - 1e-15)
  c(accuracy = mean(predicted == y),
    balanced_accuracy = mean(c(mean(predicted[y == 0] == 0),
                               mean(predicted[y == 1] == 1))),
    brier = mean((p - y)^2),
    mspe = mean((p - y)^2),
    log_loss = -mean(y * log(q) + (1 - y) * log1p(-q)))
}

# -------------------- Run both experiments ------------------
run_setting <- function(job, experiment, values, generator, representative) {
  r <- job$replicate
  j <- job$parameter_index
  value <- values[j]
  progress_state$current <- job$number
  design <- make_design(r)
  y_train <- generator(design$train, value)
  y_test <- generator(design$test, value)
  # Preselect the first repetition, not the best-performing fit.
  keep_grid <- r == 1L && abs(value - representative) < 1e-10
  x_new <- if (keep_grid) rbind(design$test, X_grid) else design$test
  seed <- base_seed + 10000L * r + 10L * j +
    if (experiment == "Sinusoid") 5000L else 0L
  probs <- fit_predict(design$train, y_train, x_new, seed)
  result_scores <- do.call(rbind, lapply(models, function(method) {
    met <- scores(probs[[method]][seq_len(n_test)], y_test)
    data.frame(experiment = experiment, replicate = r, parameter = value,
               model = method, accuracy = unname(met["accuracy"]),
               balanced_accuracy = unname(met["balanced_accuracy"]),
               brier = unname(met["brier"]), mspe = unname(met["mspe"]),
               log_loss = unname(met["log_loss"]))
  }))
  surface <- NULL
  if (keep_grid) {
    surface <- data.frame(grid, True = generator(X_grid, representative))
    for (method in models) {
      surface[[method]] <- probs[[method]][n_test + seq_len(nrow(X_grid))]
    }
  }
  list(scores = result_scores, surface = surface)
}

run_experiment <- function(experiment, values, generator, representative) {
  if (!any(abs(values - representative) < 1e-10)) {
    stop("Representative parameter is absent from sweep: ", experiment)
  }
  jobs <- expand.grid(parameter_index = seq_along(values), replicate = seq_len(n_reps))
  jobs$number <- progress_state$completed + seq_len(nrow(jobs))
  results <- vector("list", nrow(jobs))
  workers <- min(n_workers, nrow(jobs))
  if (workers > 1L) {
    cl <- parallel::makeCluster(workers, type = "PSOCK", outfile = "")
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterExport(cl, c(
      "run_setting", "make_design", "generate_x", "fit_predict", "scores",
      "validate_prob", "announce_stage", "progress_state",
      "n_train", "n_test", "x_limits", "base_seed", "X_grid", "grid", "models",
      "control", "n_chains", "n_threads", "n_trees_bart", "bart_k", "burn_in",
      "n_draws", "rf_trees", "xgb_threads", "xgb_rounds"
    ), envir = environment(run_setting))
  }
  for (first in seq.int(1L, nrow(jobs), by = workers)) {
    indices <- first:min(first + workers - 1L, nrow(jobs))
    batch <- lapply(indices, function(i) as.list(jobs[i, ]))
    message(sprintf("Starting %s settings %d-%d/%d.",
                    experiment, first, tail(indices, 1L), nrow(jobs)))
    results[indices] <- if (workers > 1L) {
      parallel::parLapply(cl, batch, run_setting, experiment = experiment,
                          values = values, generator = generator,
                          representative = representative)
    } else {
      lapply(batch, run_setting, experiment = experiment, values = values,
             generator = generator, representative = representative)
    }
    for (i in indices) {
      finish_setting(experiment, jobs$replicate[i], values[jobs$parameter_index[i]])
    }
  }
  surfaces <- lapply(results, `[[`, "surface")
  surfaces <- Filter(Negate(is.null), surfaces)
  if (length(surfaces) != 1L) {
    stop("Expected one representative surface for ", experiment,
         "; found ", length(surfaces), ".")
  }
  list(scores = do.call(rbind, lapply(results, `[[`, "scores")), surface = surfaces[[1]])
}

rot <- run_experiment("Rotated axis", rotation_angles, rotated_axis, representative_theta)
sin_result <- run_experiment("Sinusoid", amplitudes, sinusoid, representative_alpha)
all_scores <- rbind(rot$scores, sin_result$scores)
write.csv(all_scores, file.path(out_dir, "Simulation_scores.csv"), row.names = FALSE)
write.csv(rot$surface, file.path(out_dir, "Rotated_probability_grid.csv"), row.names = FALSE)
write.csv(sin_result$surface, file.path(out_dir, "Sinusoid_probability_grid.csv"), row.names = FALSE)

# ------------------ Publication-ready graphics --------------
publication_theme <- theme_bw(base_size = 12) + theme(
  panel.grid = element_blank(),
  panel.border = element_rect(colour = "grey35", linewidth = 0.45),
  strip.background = element_rect(fill = "grey96", colour = NA),
  strip.text = element_text(face = "bold", size = 11),
  axis.title = element_text(size = 12),
  legend.title = element_text(size = 10),
  legend.text = element_text(size = 10),
  plot.margin = margin(7, 10, 7, 7)
)

save_plot <- function(p, filename, width, height) {
  pdf_device <- if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf
  ggsave(file.path(out_dir, paste0(filename, ".pdf")), p,
         device = pdf_device, width = width, height = height, units = "in", bg = "white")
  ggsave(file.path(out_dir, paste0(filename, ".png")), p,
         width = width, height = height, units = "in", dpi = 320, bg = "white")
}

# Exact true boundary, drawn in all panels for geometric comparison.
true_boundary <- function(experiment, value) {
  t <- seq(x_limits[1] * 2, x_limits[2] * 2, length.out = 601L)
  if (experiment == "Rotated axis") {
    rbind(data.frame(x1 = sin(value)*t, x2 = cos(value)*t, line = 1L),
          data.frame(x1 = cos(value)*t, x2 = -sin(value)*t, line = 2L))
  } else {
    t <- seq(x_limits[1], x_limits[2], length.out = 601L)
    data.frame(x1 = t, x2 = value*sin(10*t), line = 1L)
  }
}

plot_heatmap <- function(surface, experiment, value, all_methods = FALSE) {
  selected <- if (all_methods) c("True", models) else c("True", "AddiVortes", "BART")
  labels <- ifelse(selected == "True", "True probability", selected)
  d <- do.call(rbind, lapply(seq_along(selected), function(i) {
    data.frame(x1 = surface$x1, x2 = surface$x2,
               probability = surface[[selected[i]]], model = labels[i])
  }))
  d$model <- factor(d$model, levels = labels)
  b <- true_boundary(experiment, value)
  # White underlay makes the thin dashed reference boundary visible on dark colours.
  # The fitted boundary (p = 0.5) is not drawn, so the reference is unambiguous.
  ggplot(d, aes(x1, x2)) +
    geom_raster(aes(fill = probability), interpolate = FALSE) +
    geom_path(data = b, aes(x1, x2, group = line), inherit.aes = FALSE,
              colour = "white", linewidth = 0.75, alpha = 0.9) +
    geom_path(data = b, aes(x1, x2, group = line), inherit.aes = FALSE,
              colour = "grey20", linewidth = 0.35, linetype = "22") +
    facet_wrap(~model, nrow = 1) +
    scale_fill_gradientn(colours = c("#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#B2182B"),
                         limits = c(0, 1), breaks = seq(0, 1, 0.25),
                         name = expression(Pr(Y==1)),
                         guide = guide_colourbar(barheight = grid::unit(40, "mm"),
                                                 barwidth = grid::unit(3.5, "mm"))) +
    scale_x_continuous(breaks = seq(-1, 1, 0.5), expand = expansion(mult = 0)) +
    scale_y_continuous(breaks = seq(-1, 1, 0.5), expand = expansion(mult = 0)) +
    coord_equal(xlim = x_limits, ylim = x_limits, expand = FALSE) +
    labs(x = expression(x[1]), y = expression(x[2])) +
    publication_theme + theme(panel.spacing = grid::unit(8, "pt"), legend.position = "right")
}

p_rot <- plot_heatmap(rot$surface, "Rotated axis", representative_theta)
p_sin <- plot_heatmap(sin_result$surface, "Sinusoid", representative_alpha)
save_plot(p_rot, "Binary_simulated_experiment_rotated", 9.6, 3.5)
save_plot(p_sin, "Binary_Simulated_experiment_sin", 9.6, 3.5)
save_plot(plot_heatmap(rot$surface, "Rotated axis", representative_theta, TRUE),
          "Rotated_all_methods_heatmaps", 14, 3.6)
save_plot(plot_heatmap(sin_result$surface, "Sinusoid", representative_alpha, TRUE),
          "Sinusoid_all_methods_heatmaps", 14, 3.6)

# Pointwise difference in squared probability error: positive favours AV.
plot_error_difference <- function(surface) {
  d <- data.frame(surface[c("x1", "x2")],
                  improvement = (surface$BART - surface$True)^2 -
                    (surface$AddiVortes - surface$True)^2)
  ggplot(d, aes(x1, x2, fill = improvement)) + geom_raster() +
    scale_fill_gradient2(low = "#B2182B", mid = "#F7F7F7", high = "#2166AC",
                         midpoint = 0, limits = c(-1, 1),
                         name = "Error reduction") +
    coord_equal(xlim = x_limits, ylim = x_limits, expand = FALSE) +
    labs(x = expression(x[1]), y = expression(x[2])) + publication_theme
}
save_plot(plot_error_difference(rot$surface), "Rotated_squared_error_difference", 4.8, 4)
save_plot(plot_error_difference(sin_result$surface), "Sinusoid_squared_error_difference", 4.8, 4)

# Summaries: pointwise Monte Carlo 95% confidence intervals for the
# mean across independent repetitions; no interval when n_reps = 1.
summarise_scores <- function(d, metric) {
  groups <- split(d, interaction(d$experiment, d$parameter, d$model, drop = TRUE))
  do.call(rbind, lapply(groups, function(g) {
    x <- g[[metric]]
    avg <- mean(x)
    se <- if (length(x) > 1L) sd(x)/sqrt(length(x)) else NA_real_
    half <- if (length(x) > 1L) qt(0.975, length(x)-1L)*se else NA_real_
    data.frame(experiment = g$experiment[1], parameter = g$parameter[1],
               model = g$model[1], metric = metric, n = length(x), mean = avg,
               se = se, lower = avg-half, upper = avg+half)
  }))
}
summary_scores <- do.call(rbind, lapply(c("accuracy", "balanced_accuracy", "brier", "mspe", "log_loss"),
                                       function(m) summarise_scores(all_scores, m)))
write.csv(summary_scores, file.path(out_dir, "Simulation_summary.csv"), row.names = FALSE)

# Use a single faceted plot with actual parameter values on each x-axis.
# Rotation is shown in degrees for readability; data and CSV retain radians.
plot_curves <- function(metric, ylab) {
  d <- summary_scores[summary_scores$metric == metric, ]
  d$parameter_display <- ifelse(d$experiment == "Rotated axis", d$parameter * 180/pi, d$parameter)
  d$experiment <- factor(d$experiment, levels = c("Rotated axis", "Sinusoid"),
                        labels = c("Rotated axis: angle (degrees)", "Sinusoid: amplitude"))
  d$model <- factor(d$model, levels = models)
  if (metric %in% c("accuracy", "balanced_accuracy", "brier", "mspe")) {
    d$lower <- pmax(0, d$lower); d$upper <- pmin(1, d$upper)
  } else d$lower <- pmax(0, d$lower)
  p <- ggplot(d, aes(parameter_display, mean, colour = model, shape = model, group = model))
  if (n_reps > 1L) p <- p + geom_errorbar(aes(ymin = lower, ymax = upper), width = 0,
                                         linewidth = 0.35, alpha = 0.65)
  p + geom_line(linewidth = 0.8) + geom_point(size = 2) +
    facet_wrap(~experiment, scales = "free_x", nrow = 1) +
    scale_colour_manual(values = model_colours, name = NULL) +
    scale_shape_manual(values = model_shapes, name = NULL) +
    labs(x = NULL, y = ylab) + publication_theme +
    theme(legend.position = "bottom", legend.box = "horizontal",
          panel.grid.major.y = element_line(colour = "grey92", linewidth = 0.3))
}
p_accuracy <- plot_curves("accuracy", "Classification accuracy")
p_balanced_accuracy <- plot_curves("balanced_accuracy", "Balanced accuracy")
p_brier <- plot_curves("brier", "Brier score")
p_mspe <- plot_curves("mspe", "Probability MSPE")
p_logloss <- plot_curves("log_loss", "Log loss")
save_plot(p_accuracy, "Accuracy_rotation_sin", 9.2, 4.1)
save_plot(p_balanced_accuracy, "Balanced_accuracy_rotation_sin", 9.2, 4.1)
save_plot(p_brier, "Brier_rotation_sin", 9.2, 4.1)
save_plot(p_mspe, "MSPE_rotation_sin", 9.2, 4.1)
save_plot(p_logloss, "Logloss_rotation_sin", 9.2, 4.1)

# Save settings and package versions for reproducibility.
settings <- list(n_train = n_train, n_test = n_test, n_reps = n_reps,
                 n_tess = n_tess, burn_in = burn_in, n_draws = n_draws,
                 n_chains = n_chains, n_workers_requested = n_workers_requested,
                 n_workers = n_workers, n_threads = n_threads,
                 estimate_intercept = estimate_intercept,
                 hierarchical_shrinkage = hierarchical_shrinkage,
                 x_limits = x_limits, rotation_angles = rotation_angles,
                 amplitudes = amplitudes, grid_size = grid_size,
                 bart_k = bart_k, n_trees_bart = n_trees_bart,
                 rf_trees = rf_trees, xgb_rounds = xgb_rounds, base_seed = base_seed)
writeLines(capture.output(dput(settings), sessionInfo()), file.path(out_dir, "Settings_and_sessionInfo.txt"))
if (interactive()) {
  print(p_rot); print(p_sin); print(p_accuracy); print(p_balanced_accuracy)
  print(p_brier); print(p_mspe); print(p_logloss)
}
message("Finished. Results: ", normalizePath(out_dir))
