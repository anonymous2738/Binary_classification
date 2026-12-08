if (!requireNamespace("thiessen", quietly = TRUE)) {
  if (!requireNamespace("devtools", quietly = TRUE)) {
    install.packages("devtools")
  }
  Sys.setenv(THIESSEN_EXPERIMENTAL = "1")
  devtools::install_local("r", upgrade = "never")
}

if (!"probit_outcome" %in% getNamespaceExports("thiessen") ||
    !all(c("estimate_intercept", "adaptive_shrinkage") %in%
         names(formals(thiessen::probit_outcome))) ||
    !"x_test" %in% names(formals(getS3method("thiessen", "default",
                                             envir = asNamespace("thiessen"))))) {
  stop(
    "The installed thiessen package lacks binary probit intercept or adaptive ",
    "shrinkage or prediction-only support; install the current local source.",
    call. = FALSE
  )
}
for (package in c("dbarts", "ranger", "e1071", "xgboost", "progressr")) {
  if (!requireNamespace(package, quietly = TRUE)) {
    stop("Install the ", package, " package before running the benchmark.", call. = FALSE)
  }
}

# Each worker can hold a full training set and a large model fit in memory.
# Use up to 20 physical cores; lower this with THIESSEN_BENCHMARK_WORKERS if
# memory is limiting.
available_cores <- parallel::detectCores(logical = FALSE)
if (is.na(available_cores) || available_cores < 1L) {
  available_cores <- 2L
}
default_workers <- min(20L, as.integer(available_cores))
num_cores <- as.integer(Sys.getenv(
  "THIESSEN_BENCHMARK_WORKERS", unset = as.character(default_workers)
))
num_iterations <- 4L
cv_folds <- 5L

# Each run gets its own output directory to avoid overwriting earlier results.
results_root <- file.path(getwd(), "Binary_Classification_Real_World_Results")
if (!dir.exists(results_root) &&
    !dir.create(results_root, recursive = TRUE, showWarnings = FALSE)) {
  stop("Could not create results directory: ", results_root, call. = FALSE)
}
results_dir <- tempfile("run_", tmpdir = results_root)
if (!dir.create(results_dir, showWarnings = FALSE)) {
  stop("Could not create run directory: ", results_dir, call. = FALSE)
}
results_file <- file.path(results_dir, "classification_benchmark.rds")

# MCMC settings: burn-in and retained draws are per chain.
# CV uses one chain; final chains run within each parallel train/test job.
thiessen_chains <- 8L
dbarts_chains <- 8L
cv_thiessen_burn_in <- 2500L
cv_thiessen_draws <- 2500L
cv_dbarts_burn_in <- 2500L
cv_dbarts_draws <- 2500L

thiessen_burn_in <- 2500L
thiessen_draws <- 2500L
dbarts_burn_in <- 2500L
dbarts_draws <- 2500L

positive_settings <- c(
  num_cores = num_cores, num_iterations = num_iterations, cv_folds = cv_folds,
  thiessen_chains = thiessen_chains, dbarts_chains = dbarts_chains,
  cv_thiessen_draws = cv_thiessen_draws, thiessen_draws = thiessen_draws,
  cv_dbarts_draws = cv_dbarts_draws, dbarts_draws = dbarts_draws
)
burn_in_settings <- c(
  cv_thiessen_burn_in = cv_thiessen_burn_in, thiessen_burn_in = thiessen_burn_in,
  cv_dbarts_burn_in = cv_dbarts_burn_in, dbarts_burn_in = dbarts_burn_in
)
if (any(!is.finite(positive_settings) | positive_settings < 1 |
        positive_settings != floor(positive_settings)) ||
    any(!is.finite(burn_in_settings) | burn_in_settings < 0 |
        burn_in_settings != floor(burn_in_settings)) || cv_folds < 2) {
  stop("Settings must be whole numbers; burn-in may be zero and cv_folds must be at least two.",
       call. = FALSE)
}
if (num_iterations > .Machine$integer.max - 20000L) {
  stop("num_iterations is too large to generate replicate seeds.", call. = FALSE)
}
if (dbarts_chains > .Machine$integer.max) {
  stop("dbarts_chains is too large to generate distinct chain seeds.", call. = FALSE)
}
if (dbarts_draws > .Machine$integer.max - dbarts_burn_in ||
    cv_dbarts_draws > .Machine$integer.max - cv_dbarts_burn_in) {
  stop("dbarts burn-in and draw settings require too many sweeps.", call. = FALSE)
}

# Reference-style CV grids, adapted to classification.
# CV selects the lowest pooled held-out log loss; other CV metrics are retained
# for comparison, with ties resolved by grid order.
study_grids <- list(
  Thiessen_No_Intercept = expand.grid(
    tessellations = c(50L, 200L), k = c(0.3, 1, 3),
    omega = c(1, 3), lambda_c = c(3, 5), sigma_c = 0.8
  ),
  Thiessen_Tau = merge(
    expand.grid(
      tessellations = c(50L, 200L), omega = c(1, 3),
      lambda_c = c(3, 5), sigma_c = 0.8
    ),
    data.frame(a_tau = c(2, 2, 2), b_tau = c(100, 9, 1)),
    by = NULL, sort = FALSE
  ),
  dbarts = expand.grid(
    trees = c(50L, 100L, 200L), base = c(0.95, 0.99),
    power = c(1, 2), k = c(1, 2)
  ),
  RF = expand.grid(mtry_fraction = c(0.25, 0.5, 1),
                   min_node_size = c(1L, 5L),
                   sample_fraction = 0.8,
                   num_trees = c(250L, 500L),
                   use_extratrees = c(FALSE, TRUE)),
  SVM = rbind(
    expand.grid(kernel = "radial", cost = c(0.1, 1, 10),
                gamma = c(0.01, 0.1, 1, 10), degree = 3L, coef0 = 0,
                stringsAsFactors = FALSE),
    expand.grid(kernel = "polynomial", cost = c(0.1, 1, 10),
                gamma = c(0.01, 0.1), degree = c(2L, 3L), coef0 = 0,
                stringsAsFactors = FALSE)
  ),
  XGBoost = expand.grid(nrounds = c(100L, 300L), max_depth = c(2L, 4L, 6L),
                        eta = c(0.03, 0.1), subsample = c(0.8, 1),
                        colsample_bytree = 0.8)
)

# Each replicate's hyperparameters are tuned using CV on that replicate's
# training set only. Its test set is excluded from tuning and final fitting.
# CV and final replicates share this worker pool; each model uses one thread.

# Run from the repository root, or supply benchmark_datasets before sourcing.
benchmark_datasets_loaded_here <- !exists("benchmark_datasets", inherits = FALSE)
if (benchmark_datasets_loaded_here) {
  source("Classification_testing/Benchmark_datasets", local = TRUE)
}
if (!is.list(benchmark_datasets) || !length(benchmark_datasets) ||
    is.null(names(benchmark_datasets)) ||
    anyNA(names(benchmark_datasets)) || any(!nzchar(names(benchmark_datasets))) ||
    anyDuplicated(names(benchmark_datasets))) {
  stop("benchmark_datasets must be a nonempty, uniquely named list.", call. = FALSE)
}
split_dataset <- function(dataset, name, seed, quiet = FALSE) {
  x <- dataset$X
  y <- dataset$Y
  if (!is.matrix(x) || !is.numeric(x) || ncol(x) < 1L ||
      !is.numeric(y) || length(y) != nrow(x) ||
      any(!is.finite(x)) || any(!is.finite(y))) {
    stop(name, " must have a finite numeric X matrix and matching numeric Y.", call. = FALSE)
  }
  y <- factor(y)
  if (nlevels(y) < 2L || any(table(y) < 2L)) {
    stop(name, " needs at least two observations per class.", call. = FALSE)
  }

  # Vowel is split by observation, so speakers can occur in both sets.
  set.seed(seed)
  test_indices <- unlist(lapply(split(seq_along(y), y), function(indices) {
    n_test <- max(1L, min(length(indices) - 1L, round(0.2 * length(indices))))
    indices[sample.int(length(indices), n_test)]
  }), use.names = FALSE)
  train_indices <- setdiff(seq_along(y), test_indices)
  train_indices <- train_indices[sample.int(length(train_indices))]
  test_indices <- test_indices[sample.int(length(test_indices))]

  keep <- apply(x[train_indices, , drop = FALSE], 2L, function(column) {
    min(column) < max(column)
  })
  if (!any(keep)) {
    stop(name, " has no varying predictors in its training split.", call. = FALSE)
  }
  if (any(!keep) && !quiet) {
    message(name, ": removed ", sum(!keep), " constant training predictor(s).")
  }
  x <- x[, keep, drop = FALSE]
  colnames(x) <- paste0("x", seq_len(ncol(x)))
  list(
    x_train = x[train_indices, , drop = FALSE],
    y_train = y[train_indices],
    x_test = x[test_indices, , drop = FALSE],
    y_test = y[test_indices],
    class_levels = levels(y)
  )
}

score_probabilities <- function(probabilities, truth, method) {
  probabilities <- as.matrix(probabilities)
  n_classes <- nlevels(truth)
  if (n_classes != 2L) {
    stop("AUC requires exactly two response classes.", call. = FALSE)
  }
  if (nrow(probabilities) != length(truth) ||
      ncol(probabilities) != n_classes ||
      any(!is.finite(probabilities)) ||
      any(probabilities < -1e-8) ||
      any(abs(rowSums(probabilities) - 1) > 1e-4)) {
    stop(method, " returned invalid class probabilities.", call. = FALSE)
  }

  positive_probability <- probabilities[, 2L]
  probabilities <- pmax(probabilities, 1e-15)
  probabilities <- probabilities / rowSums(probabilities)
  predicted <- max.col(probabilities, ties.method = "first")
  truth_code <- as.integer(truth)
  confusion <- table(
    truth = factor(truth_code, levels = seq_len(n_classes)),
    predicted = factor(predicted, levels = seq_len(n_classes))
  )
  true_positive <- diag(confusion)
  false_negative <- rowSums(confusion) - true_positive
  false_positive <- colSums(confusion) - true_positive
  recalls <- vapply(seq_len(n_classes), function(class_id) {
    in_class <- truth_code == class_id
    if (!any(in_class)) {
      stop("The test data is missing class ", levels(truth)[class_id], ".", call. = FALSE)
    }
    true_positive[class_id] / (true_positive[class_id] + false_negative[class_id])
  }, numeric(1))
  precisions <- true_positive / pmax(true_positive + false_positive, 1)
  f1 <- 2 * precisions * recalls / pmax(precisions + recalls, .Machine$double.eps)
  observed_probability <- probabilities[cbind(seq_along(truth_code), truth_code)]
  one_hot <- matrix(0, nrow(probabilities), n_classes)
  one_hot[cbind(seq_along(truth_code), truth_code)] <- 1
  positive <- truth_code == 2L
  n_positive <- sum(positive)
  n_negative <- sum(!positive)
  auc <- (sum(rank(positive_probability, ties.method = "average")[positive]) -
            n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)
  c(
    accuracy = mean(predicted == truth_code),
    balanced_accuracy = mean(recalls),
    macro_precision = mean(precisions),
    macro_f1 = mean(f1),
    log_loss = -mean(log(observed_probability)),
    brier_score = mean(rowSums((probabilities - one_hot)^2)),
    auc = auc
  )
}

fit_thiessen <- function(data, seed, parameters = NULL, cv = FALSE,
                         estimate_intercept = FALSE,
                         adaptive_shrinkage = FALSE,
                         parallel_worker = FALSE) {
  set.seed(seed)
  control <- thiessen::thiessen_control(
    outcome = thiessen::probit_outcome(
      estimate_intercept = estimate_intercept,
      adaptive_shrinkage = adaptive_shrinkage,
      a_tau = if (!is.null(parameters$a_tau)) parameters$a_tau else 2,
      b_tau = if (!is.null(parameters$b_tau)) parameters$b_tau else 1
    ),
    mean_params = if (is.null(parameters)) {
      thiessen::term_params(tessellations = 200L)
    } else {
      thiessen::term_params(
        tessellations = parameters$tessellations,
        k = if (!is.null(parameters$k)) parameters$k else 3,
        lambda_c = parameters$lambda_c,
        geometry = thiessen::geometry_params(sigma_c = parameters$sigma_c),
        structure = thiessen::structure_params(omega = parameters$omega)
      )
    },
    general_params = thiessen::general_params(
      burn_in = if (cv) cv_thiessen_burn_in else thiessen_burn_in,
      draws = if (cv) cv_thiessen_draws else thiessen_draws
    )
  )
  fit_model <- function() {
    thiessen::thiessen(
      x = data$x_train,
      y = data$y_train,
      control = control,
      seed = seed,
      chains = if (cv) 1L else thiessen_chains,
      threads = if (cv || parallel_worker) 1L else getOption("mc.cores", 1L),
      x_test = data$x_test
    )
  }
  probability <- if (cv || parallel_worker) {
    fit_model()
  } else {
    progressr::with_progress(
      fit_model(),
      handlers = progressr::handler_txtprogressbar(enable = TRUE, clear = FALSE),
      enable = TRUE
    )
  }
  probabilities <- cbind(1 - probability, probability)
  colnames(probabilities) <- data$class_levels
  probabilities[, data$class_levels, drop = FALSE]
}

fit_thiessen_no_intercept <- function(data, seed, parameters = NULL, cv = FALSE,
                                      parallel_worker = FALSE) {
  fit_thiessen(data, seed, parameters, cv,
               estimate_intercept = FALSE, adaptive_shrinkage = FALSE,
               parallel_worker = parallel_worker)
}

fit_thiessen_no_intercept_tau <- function(data, seed, parameters = NULL, cv = FALSE,
                                          parallel_worker = FALSE) {
  fit_thiessen(data, seed, parameters, cv,
               estimate_intercept = FALSE, adaptive_shrinkage = TRUE,
               parallel_worker = parallel_worker)
}

fit_thiessen_intercept_tau <- function(data, seed, parameters = NULL, cv = FALSE,
                                       parallel_worker = FALSE) {
  fit_thiessen(data, seed, parameters, cv,
               estimate_intercept = TRUE, adaptive_shrinkage = TRUE,
               parallel_worker = parallel_worker)
}

fit_dbarts <- function(data, seed, parameters = NULL, cv = FALSE,
                       parallel_worker = FALSE) {
  if (!requireNamespace("dbarts", quietly = TRUE)) {
    stop("Install the dbarts package before running the benchmark.", call. = FALSE)
  }
  y_train <- as.integer(data$y_train) - 1L
  ndpost <- if (cv) cv_dbarts_draws else dbarts_draws
  ntree <- if (is.null(parameters)) 200L else parameters$trees
  k <- if (is.null(parameters)) 2 else parameters$k
  base <- if (is.null(parameters)) 0.95 else parameters$base
  power <- if (is.null(parameters)) 2 else parameters$power
  fit <- dbarts::bart(
    x.train = data$x_train,
    y.train = y_train,
    x.test = data$x_test,
    ntree = ntree,
    nskip = if (cv) cv_dbarts_burn_in else dbarts_burn_in,
    ndpost = ndpost,
    keepevery = 1L,
    k = k,
    base = base,
    power = power,
    binaryOffset = 0,
    keeptrainfits = FALSE,
    verbose = FALSE,
    nchain = if (cv) 1L else dbarts_chains,
    nthread = 1L,
    combinechains = TRUE,
    seed = seed
  )
  latent_draws <- fit$yhat.test
  if (!is.matrix(latent_draws) ||
      ncol(latent_draws) != nrow(data$x_test) ||
      nrow(latent_draws) < 1L ||
      any(!is.finite(latent_draws))) {
    stop("dbarts returned unexpected binary prediction draws.", call. = FALSE)
  }
  probability <- colMeans(stats::pnorm(latent_draws))
  probabilities <- cbind(1 - probability, probability)
  colnames(probabilities) <- data$class_levels
  result <- probabilities
  rm(fit, latent_draws, probability, probabilities)
  gc()
  result
}

fit_random_forest <- function(data, seed, parameters = NULL, cv = FALSE,
                              parallel_worker = FALSE) {
  set.seed(seed)
  predictor_names <- paste0("x", seq_len(ncol(data$x_train)))
  train <- as.data.frame(data$x_train)
  names(train) <- predictor_names
  train$y <- data$y_train
  fit <- ranger::ranger(
    stats::reformulate(predictor_names, response = "y"),
    data = train, probability = TRUE, seed = seed,
    mtry = if (is.null(parameters)) NULL else
      max(1L, min(ncol(data$x_train),
                   as.integer(floor(parameters$mtry_fraction * ncol(data$x_train))))),
    min.node.size = if (is.null(parameters)) NULL else parameters$min_node_size,
    sample.fraction = if (is.null(parameters)) 1 else parameters$sample_fraction,
    num.trees = if (is.null(parameters)) 500L else parameters$num_trees,
    replace = if (is.null(parameters) || is.null(parameters$replace)) {
      TRUE
    } else {
      parameters$replace
    },
    splitrule = if (is.null(parameters) || !parameters$use_extratrees) "gini" else "extratrees",
    num.threads = if (cv || parallel_worker) 1L else NULL
  )
  test <- as.data.frame(data$x_test)
  names(test) <- predictor_names
  probabilities <- predict(
    fit, data = test,
    num.threads = if (cv || parallel_worker) 1L else NULL
  )$predictions
  result <- probabilities[, data$class_levels, drop = FALSE]
  rm(fit, train, test, probabilities)
  gc()
  result
}

fit_svm <- function(data, seed, parameters = NULL, cv = FALSE,
                    parallel_worker = FALSE) {
  set.seed(seed)
  cost <- if (is.null(parameters)) 1 else parameters$cost
  gamma <- if (is.null(parameters)) 1 / ncol(data$x_train) else parameters$gamma
  fit <- e1071::svm(
    data$x_train, data$y_train,
    kernel = if (is.null(parameters)) "radial" else parameters$kernel,
    probability = TRUE, cost = cost, gamma = gamma,
    degree = if (is.null(parameters)) 3L else parameters$degree,
    coef0 = if (is.null(parameters)) 0 else parameters$coef0, scale = TRUE
  )
  probabilities <- attr(predict(fit, data$x_test, probability = TRUE), "probabilities")
  if (!is.matrix(probabilities) ||
      !setequal(colnames(probabilities), data$class_levels)) {
    stop("SVM returned unexpected probability columns.", call. = FALSE)
  }
  probabilities[, data$class_levels, drop = FALSE]
}

fit_xgboost <- function(data, seed, parameters = NULL, cv = FALSE,
                        parallel_worker = FALSE) {
  set.seed(seed)
  if (is.null(parameters)) {
    parameters <- list(max_depth = 4L, eta = 0.1, nrounds = 100L,
                       subsample = 1, colsample_bytree = 1)
  }
  fit <- xgboost::xgb.train(
    params = list(
      objective = "binary:logistic",
      max_depth = parameters$max_depth, eta = parameters$eta,
      subsample = parameters$subsample, colsample_bytree = parameters$colsample_bytree,
      tree_method = "hist",
      nthread = 1L, seed = seed
    ),
    data = xgboost::xgb.DMatrix(data$x_train, label = as.integer(data$y_train) - 1L),
    nrounds = parameters$nrounds, verbose = 0
  )
  raw <- predict(fit, xgboost::xgb.DMatrix(data$x_test))
  if (!is.numeric(raw) || length(raw) != nrow(data$x_test) ||
      any(!is.finite(raw)) || any(raw < 0 | raw > 1)) {
    stop("XGBoost returned unexpected binary probabilities.", call. = FALSE)
  }
  probabilities <- cbind(1 - raw, raw)
  colnames(probabilities) <- data$class_levels
  result <- probabilities
  rm(fit, raw, probabilities)
  gc()
  result
}

# Folds are built from the outer training set only, with every class in each fold.
make_cv_folds <- function(y, n_folds, seed) {
  set.seed(seed)
  folds <- integer(length(y))
  for (indices in split(seq_along(y), y)) {
    indices <- sample(indices, length(indices))
    start <- sample.int(n_folds, 1L) - 1L
    folds[indices] <- (seq_along(indices) - 1L + start) %% n_folds + 1L
  }
  folds
}

methods <- list(
  Thiessen_No_Intercept = fit_thiessen_no_intercept,
  Thiessen_No_Intercept_Tau = fit_thiessen_no_intercept_tau,
  Thiessen_Intercept_Tau = fit_thiessen_intercept_tau,
  dbarts = fit_dbarts,
  RandomForest = fit_random_forest,
  SVM = fit_svm,
  XGBoost = fit_xgboost
)
thiessen_methods <- c(
  "Thiessen_No_Intercept", "Thiessen_No_Intercept_Tau",
  "Thiessen_Intercept_Tau"
)

# Results are updated after each dataset completes.
result_rows <- list()
prevalence_rows <- list()
cv_rows <- list()
mean_rows <- list()
results_summary_full <- data.frame(Dataset = character())
for (method_name in names(methods)) {
  results_summary_full[[method_name]] <- numeric()
}
binary_dataset <- vapply(benchmark_datasets, function(dataset) {
  if (!is.list(dataset) || !is.numeric(dataset$Y) ||
      any(!is.finite(dataset$Y))) {
    return(FALSE)
  }
  class_counts <- table(dataset$Y)
  length(class_counts) == 2L && all(class_counts >= 2L)
}, logical(1))
if (any(!binary_dataset)) {
  message(
    "Skipping datasets without two numeric classes and at least two ",
    "observations per class: ",
    paste(names(benchmark_datasets)[!binary_dataset], collapse = ", ")
  )
}
dataset_names <- names(benchmark_datasets)[binary_dataset]
if (!length(dataset_names)) {
  stop(
    "No datasets with exactly two numeric response classes and at least two ",
    "observations per class were supplied.",
    call. = FALSE
  )
}
empty_cv_results <- data.frame(
  dataset = character(), replicate = integer(), method = character(), folds = integer(),
  k = numeric(), a_tau = numeric(), b_tau = numeric(),
  omega = numeric(), lambda_c = numeric(), sigma_c = numeric(),
  tessellations = integer(),
  trees = integer(), base = numeric(), power = numeric(),
  mtry_fraction = numeric(), min_node_size = integer(), sample_fraction = numeric(),
  num_trees = integer(), replace = logical(), use_extratrees = logical(),
  kernel = character(), cost = numeric(), gamma = numeric(), degree = integer(),
  coef0 = numeric(), max_depth = integer(), eta = numeric(), nrounds = integer(),
  subsample = numeric(), colsample_bytree = numeric(),
  cv_log_loss = numeric(), cv_brier_score = numeric(), cv_accuracy = numeric(),
  cv_balanced_accuracy = numeric(), cv_macro_precision = numeric(),
  cv_macro_f1 = numeric(), selected = logical()
)
if (!is.character(results_file) || length(results_file) != 1L ||
    is.na(results_file) || !nzchar(results_file)) {
  stop("results_file must be a nonempty file path.", call. = FALSE)
}
if (!dir.exists(dirname(results_file))) {
  stop("The results_file directory does not exist: ", dirname(results_file), call. = FALSE)
}
if (file.access(dirname(results_file), 2L) != 0L) {
  stop("The results_file directory is not writable: ", dirname(results_file), call. = FALSE)
}
if (file.exists(results_file)) {
  stop("results_file already exists; choose a new path to avoid overwriting it: ",
       results_file, call. = FALSE)
}
message("Completed datasets will be saved to: ", results_file)

# Parallel setup and main benchmark loop.
cluster <- parallel::makeCluster(num_cores, type = "PSOCK")
tryCatch({
  parallel::clusterExport(
    cluster,
    c(
      "fit_thiessen", "fit_thiessen_no_intercept",
      "fit_thiessen_no_intercept_tau", "fit_thiessen_intercept_tau",
      "fit_random_forest", "fit_dbarts", "fit_svm", "fit_xgboost",
      "score_probabilities", "split_dataset", "thiessen_methods",
      "thiessen_burn_in", "thiessen_draws",
      "thiessen_chains", "cv_thiessen_burn_in", "cv_thiessen_draws",
      "dbarts_chains", "dbarts_burn_in", "dbarts_draws",
      "cv_dbarts_burn_in", "cv_dbarts_draws"
    ),
    envir = environment()
  )
  parallel::clusterEvalQ(cluster, options(mc.cores = 1L))

  message("Hyperparameters are tuned separately on each replicate's training set.")
  for (dataset_name in dataset_names) {
    message("Dataset: ", dataset_name)
    dataset <- benchmark_datasets[[dataset_name]]
    selections_by_replicate <- vector("list", num_iterations)
    names(selections_by_replicate) <- as.character(seq_len(num_iterations))
    for (replicate in seq_len(num_iterations)) {
      message("  Tuning replicate ", replicate, "/", num_iterations)
      data <- split_dataset(dataset, dataset_name, 10000L + replicate, quiet = TRUE)
      n_folds <- min(cv_folds, min(table(data$y_train)))
      folds <- if (n_folds >= 2L) {
        make_cv_folds(data$y_train, n_folds, 10001L + replicate)
      } else {
        NULL
      }
      if (is.null(folds)) {
        message("  CV skipped: a class has fewer than two training observations.")
      } else if (n_folds < cv_folds) {
        message("  Using ", n_folds, " CV folds because of rare classes.")
      }
      cv_data <- if (is.null(folds)) NULL else data[c("x_train", "y_train", "class_levels")]
      if (!is.null(cv_data)) {
        parallel::clusterExport(
          cluster, c("cv_data", "folds"),
          envir = environment()
        )
        parallel::clusterEvalQ(cluster, {
          benchmark_cv_data <- cv_data
          benchmark_cv_folds <- folds
          rm(cv_data, folds)
          NULL
        })
      }

      selections <- list()
      for (method_name in names(methods)) {
      message("  Method: ", method_name)
      parameters <- NULL
      cv_log_loss <- NA_real_
      cv_accuracy <- NA_real_
      cv_seconds <- 0
      cv_status <- "not_tuned"
      if (method_name %in% names(methods)) {
        cv_status <- if (is.null(folds)) "skipped_rare_class" else "tuned"
        if (!is.null(folds)) {
          cv_seconds <- system.time({
            grid_name <- switch(
              method_name,
              Thiessen_No_Intercept = "Thiessen_No_Intercept",
              Thiessen_No_Intercept_Tau = "Thiessen_Tau",
              Thiessen_Intercept_Tau = "Thiessen_Tau",
              dbarts = "dbarts", RandomForest = "RF",
              SVM = "SVM", XGBoost = "XGBoost"
            )
            grid <- study_grids[[grid_name]]
            if (method_name %in% thiessen_methods) {
              fold_predictors <- vapply(seq_len(n_folds), function(fold) {
                x <- cv_data$x_train[folds != fold, , drop = FALSE]
                sum(apply(x, 2L, function(column) min(column) < max(column)))
              }, integer(1))
              available <- min(fold_predictors, ncol(cv_data$x_train))
              if (available < 1L) {
                stop("A CV fold has no varying predictors.", call. = FALSE)
              }
              excluded <- unique(grid$omega[grid$omega > available])
              if (length(excluded)) {
                message("  Excluding omega = ", paste(excluded, collapse = ", "),
                        ": a fold or replicate has only ", available,
                        " varying predictor(s).")
                grid <- grid[grid$omega <= available, , drop = FALSE]
              }
            }
            selection <- NULL
            if (!nrow(grid)) {
              message("  No Thiessen grid value is valid; using the package defaults.")
            } else {
              parameter_names <- names(grid)
              task_grid <- expand.grid(fold = seq_len(n_folds),
                                       candidate = seq_len(nrow(grid)))
              tasks <- lapply(seq_len(nrow(task_grid)), function(i) {
                task_fold <- task_grid$fold[i]
                list(
                  candidate = task_grid$candidate[i], fold = task_fold,
                  seed = as.integer(
                    (30000 + (as.double(replicate) - 1) * cv_folds + task_fold) %%
                      (.Machine$integer.max - 1) + 1
                  ),
                  parameters = as.list(grid[task_grid$candidate[i], , drop = FALSE])
                )
              })
              fold_scores <- parallel::parLapplyLB(
                cluster, tasks, function(task, method) {
                  on.exit(invisible(gc()), add = TRUE)
                  data <- get("benchmark_cv_data", envir = .GlobalEnv,
                              inherits = FALSE)
                  folds <- get("benchmark_cv_folds", envir = .GlobalEnv,
                               inherits = FALSE)
                  tryCatch({
                    train <- which(folds != task$fold)
                    validation <- which(folds == task$fold)
                    x <- data$x_train[train, , drop = FALSE]
                    keep <- apply(x, 2L, function(column) min(column) < max(column))
                    if (!any(keep)) {
                      stop("No predictors vary in the fold training set.", call. = FALSE)
                    }
                    fold_data <- list(
                      x_train = data$x_train[train, keep, drop = FALSE],
                      y_train = data$y_train[train],
                      x_test = data$x_train[validation, keep, drop = FALSE],
                      y_test = data$y_train[validation],
                      class_levels = data$class_levels
                    )
                    fit <- switch(
                      method,
                      Thiessen_No_Intercept = fit_thiessen_no_intercept,
                      Thiessen_No_Intercept_Tau = fit_thiessen_no_intercept_tau,
                      Thiessen_Intercept_Tau = fit_thiessen_intercept_tau,
                      dbarts = fit_dbarts, RandomForest = fit_random_forest,
                      SVM = fit_svm, XGBoost = fit_xgboost
                    )
                    probabilities <- fit(fold_data, task$seed,
                                         task$parameters, cv = TRUE)
                    scores <- score_probabilities(probabilities, fold_data$y_test, method)
                    c(
                      log_loss_sum = unname(scores["log_loss"]) * length(validation),
                      brier_score_sum = unname(scores["brier_score"]) * length(validation),
                      accuracy_sum = unname(scores["accuracy"]) * length(validation),
                      balanced_accuracy_sum =
                        unname(scores["balanced_accuracy"]) * length(validation),
                      macro_precision_sum =
                        unname(scores["macro_precision"]) * length(validation),
                      macro_f1_sum = unname(scores["macro_f1"]) * length(validation),
                      n = length(validation)
                    )
                  }, error = function(error) {
                    stop(method, " CV candidate ", task$candidate, ", fold ", task$fold,
                         " failed: ", conditionMessage(error), call. = FALSE)
                  })
                }, method_name
              )
              totals <- do.call(rbind, fold_scores)
              candidate_totals <- lapply(seq_len(nrow(grid)), function(i) {
                rows <- totals[task_grid$candidate == i, , drop = FALSE]
                denominator <- sum(rows[, "n"])
                c(
                  cv_log_loss = sum(rows[, "log_loss_sum"]) / denominator,
                  cv_brier_score = sum(rows[, "brier_score_sum"]) / denominator,
                  cv_accuracy = sum(rows[, "accuracy_sum"]) / denominator,
                  cv_balanced_accuracy =
                    sum(rows[, "balanced_accuracy_sum"]) / denominator,
                  cv_macro_precision =
                    sum(rows[, "macro_precision_sum"]) / denominator,
                  cv_macro_f1 = sum(rows[, "macro_f1_sum"]) / denominator
                )
              })
              candidate_metrics <- do.call(rbind, candidate_totals)
              grid <- cbind(grid, as.data.frame(candidate_metrics))
              best <- which.min(grid$cv_log_loss)
              grid$selected <- seq_len(nrow(grid)) == best
              selection <- list(
                parameters = as.list(grid[best, parameter_names, drop = FALSE]),
                scores = grid
              )
            }
          })[["elapsed"]]
          if (is.null(selection)) {
            cv_status <- "skipped_invalid_omega"
          } else {
            parameters <- selection$parameters
            cv_log_loss <- selection$scores$cv_log_loss[selection$scores$selected]
            cv_accuracy <- selection$scores$cv_accuracy[selection$scores$selected]
            message(sprintf(
              "  Best CV log loss: %.4f (accuracy %.4f); tuning time: %.1f seconds.",
              cv_log_loss, cv_accuracy, cv_seconds
            ))
            print(selection$scores[selection$scores$selected, , drop = FALSE],
                  row.names = FALSE)
            cv_table <- data.frame(
              dataset = rep(dataset_name, nrow(grid)),
              replicate = rep(replicate, nrow(grid)),
              method = rep(method_name, nrow(grid)), folds = rep(n_folds, nrow(grid))
            )
            columns <- list(
              k = NA_real_, a_tau = NA_real_, b_tau = NA_real_,
              omega = NA_real_, lambda_c = NA_real_, sigma_c = NA_real_,
              tessellations = NA_integer_,
              trees = NA_integer_, base = NA_real_,
              power = NA_real_, mtry_fraction = NA_real_, min_node_size = NA_integer_,
              sample_fraction = NA_real_, num_trees = NA_integer_, replace = NA,
              use_extratrees = NA, kernel = NA_character_, cost = NA_real_,
              gamma = NA_real_, degree = NA_integer_, coef0 = NA_real_,
              max_depth = NA_integer_, eta = NA_real_, nrounds = NA_integer_,
              subsample = NA_real_, colsample_bytree = NA_real_
            )
            for (column in names(columns)) {
              cv_table[[column]] <- if (column %in% names(grid)) grid[[column]] else
                rep(columns[[column]], nrow(grid))
            }
            cv_table$cv_accuracy <- grid$cv_accuracy
            cv_table$cv_log_loss <- grid$cv_log_loss
            cv_table$cv_brier_score <- grid$cv_brier_score
            cv_table$cv_balanced_accuracy <- grid$cv_balanced_accuracy
            cv_table$cv_macro_precision <- grid$cv_macro_precision
            cv_table$cv_macro_f1 <- grid$cv_macro_f1
            cv_table$selected <- grid$selected
            cv_rows[[length(cv_rows) + 1L]] <- cv_table
          }
        }
      }
      selections[[method_name]] <- list(
        parameters = parameters, status = cv_status,
        folds = if (cv_status == "tuned") n_folds else NA_integer_,
        log_loss = cv_log_loss, accuracy = cv_accuracy, seconds = cv_seconds
      )
      }
      selections_by_replicate[[as.character(replicate)]] <- selections
      if (!is.null(cv_data)) {
        invisible(parallel::clusterEvalQ(cluster, {
          rm(benchmark_cv_data, benchmark_cv_folds)
          gc()
        }))
      }
      cv_data <- NULL
    }
    data <- NULL
    parallel::clusterCall(cluster, gc)
    message("  Running ", num_iterations, " train/test replicates across ",
            length(methods), " methods in parallel.")
    final_grid <- expand.grid(method = names(methods), replicate = seq_len(num_iterations),
                              stringsAsFactors = FALSE)
    tasks <- lapply(seq_len(nrow(final_grid)), function(i) {
      task <- as.list(final_grid[i, , drop = FALSE])
      task$selection <- selections_by_replicate[[as.character(task$replicate)]][[task$method]]
      task
    })
    parallel::clusterExport(
      cluster, c("dataset", "dataset_name"),
      envir = environment()
    )
    parallel::clusterEvalQ(cluster, {
      benchmark_dataset <- dataset
      benchmark_dataset_name <- dataset_name
      rm(dataset, dataset_name)
      NULL
    })
    runs <- parallel::parLapplyLB(
      cluster, tasks, function(task, methods) {
        on.exit(invisible(gc()), add = TRUE)
        dataset <- get("benchmark_dataset", envir = .GlobalEnv,
                       inherits = FALSE)
        dataset_name <- get("benchmark_dataset_name", envir = .GlobalEnv,
                            inherits = FALSE)
        replicate <- task$replicate
        method_name <- task$method
        tryCatch({
          data <- split_dataset(dataset, dataset_name, 10000L + replicate, quiet = TRUE)
          counts <- table(data$y_test)
          prevalence <- data.frame(
            dataset = dataset_name, replicate = replicate,
            class = data$class_levels, test_count = as.integer(counts),
            test_proportion = as.numeric(prop.table(counts))
          )
          selection <- task$selection
          parameters <- selection$parameters
          elapsed <- system.time({
            probabilities <- methods[[method_name]](
              data, 20000L + replicate, parameters, parallel_worker = TRUE
            )
          })[["elapsed"]]
          scores <- score_probabilities(probabilities, data$y_test, method_name)
          result <- data.frame(
            dataset = dataset_name, replicate = replicate, method = method_name,
            n_train = nrow(data$x_train), n_test = nrow(data$x_test),
            n_classes = length(data$class_levels),
            n_chains = if (method_name %in% thiessen_methods) thiessen_chains else
              if (method_name == "dbarts") dbarts_chains else NA_integer_,
            cv_status = selection$status, cv_folds = selection$folds,
            cv_log_loss = selection$log_loss,
            cv_accuracy = selection$accuracy, cv_seconds = selection$seconds,
            k = if (!is.null(parameters$k)) parameters$k else NA_real_,
            a_tau = if (!is.null(parameters$a_tau)) parameters$a_tau else NA_real_,
            b_tau = if (!is.null(parameters$b_tau)) parameters$b_tau else NA_real_,
            omega = if (!is.null(parameters$omega)) parameters$omega else NA_real_,
            lambda_c = if (!is.null(parameters$lambda_c)) parameters$lambda_c else NA_real_,
            sigma_c = if (!is.null(parameters$sigma_c)) parameters$sigma_c else NA_real_,
            tessellations = if (!is.null(parameters$tessellations)) parameters$tessellations else NA_integer_,
            trees = if (!is.null(parameters$trees)) parameters$trees else NA_integer_,
            base = if (!is.null(parameters$base)) parameters$base else NA_real_,
            power = if (!is.null(parameters$power)) parameters$power else NA_real_,
            mtry_fraction = if (!is.null(parameters$mtry_fraction)) parameters$mtry_fraction else NA_real_,
            effective_mtry = if (!is.null(parameters$mtry_fraction)) {
              max(1L, min(ncol(data$x_train),
                          as.integer(floor(parameters$mtry_fraction * ncol(data$x_train)))))
            } else NA_integer_,
            min_node_size = if (!is.null(parameters$min_node_size)) parameters$min_node_size else NA_integer_,
            sample_fraction = if (!is.null(parameters$sample_fraction)) parameters$sample_fraction else NA_real_,
            num_trees = if (!is.null(parameters$num_trees)) parameters$num_trees else NA_integer_,
            replace = if (!is.null(parameters$replace)) parameters$replace else NA,
            use_extratrees = if (!is.null(parameters$use_extratrees)) parameters$use_extratrees else NA,
            kernel = if (!is.null(parameters$kernel)) parameters$kernel else NA_character_,
            cost = if (!is.null(parameters$cost)) parameters$cost else NA_real_,
            gamma = if (!is.null(parameters$gamma)) parameters$gamma else NA_real_,
            degree = if (!is.null(parameters$degree)) parameters$degree else NA_integer_,
            coef0 = if (!is.null(parameters$coef0)) parameters$coef0 else NA_real_,
            max_depth = if (!is.null(parameters$max_depth)) parameters$max_depth else NA_integer_,
            eta = if (!is.null(parameters$eta)) parameters$eta else NA_real_,
            nrounds = if (!is.null(parameters$nrounds)) parameters$nrounds else NA_integer_,
            subsample = if (!is.null(parameters$subsample)) parameters$subsample else NA_real_,
            colsample_bytree = if (!is.null(parameters$colsample_bytree)) parameters$colsample_bytree else NA_real_,
            fit_predict_seconds = elapsed,
            accuracy = unname(scores["accuracy"]),
            balanced_accuracy = unname(scores["balanced_accuracy"]),
            macro_precision = unname(scores["macro_precision"]),
            macro_f1 = unname(scores["macro_f1"]),
            log_loss = unname(scores["log_loss"]),
            brier_score = unname(scores["brier_score"]),
            auc = unname(scores["auc"])
          )
          list(results = result, prevalence = prevalence)
        }, error = function(error) {
          stop(dataset_name, ", replicate ", replicate, ": ", method_name,
               " failed: ", conditionMessage(error), call. = FALSE)
        })
      }, methods
    )
    invisible(parallel::clusterEvalQ(cluster, {
      rm(benchmark_dataset, benchmark_dataset_name)
      gc()
    }))
    parallel::clusterCall(cluster, gc)
    dataset_results <- do.call(rbind, lapply(runs, `[[`, "results"))
    result_rows[[dataset_name]] <- dataset_results
    prevalence_rows[[dataset_name]] <- do.call(
      rbind, lapply(runs[final_grid$method == names(methods)[1L]], `[[`, "prevalence")
    )
    means <- do.call(rbind, lapply(names(methods), function(method_name) {
      rows <- dataset_results[dataset_results$method == method_name, , drop = FALSE]
      data.frame(
        dataset = dataset_name, method = method_name, replicates = nrow(rows),
        mean_accuracy = mean(rows$accuracy),
        sd_accuracy = stats::sd(rows$accuracy),
        mean_balanced_accuracy = mean(rows$balanced_accuracy),
        sd_balanced_accuracy = stats::sd(rows$balanced_accuracy),
        mean_macro_precision = mean(rows$macro_precision),
        sd_macro_precision = stats::sd(rows$macro_precision),
        mean_macro_f1 = mean(rows$macro_f1),
        sd_macro_f1 = stats::sd(rows$macro_f1),
        mean_log_loss = mean(rows$log_loss),
        sd_log_loss = stats::sd(rows$log_loss),
        mean_brier_score = mean(rows$brier_score),
        sd_brier_score = stats::sd(rows$brier_score),
        mean_auc = mean(rows$auc),
        sd_auc = stats::sd(rows$auc),
        mean_fit_predict_seconds = mean(rows$fit_predict_seconds),
        total_fit_predict_seconds = sum(rows$fit_predict_seconds)
      )
    }))
    mean_rows[[dataset_name]] <- means
    accuracy_row <- data.frame(
      Dataset = dataset_name,
      as.list(stats::setNames(means$mean_accuracy, means$method)),
      check.names = FALSE
    )
    results_summary_full <- rbind(results_summary_full, accuracy_row)
    mean_summary <- do.call(rbind, mean_rows)
    rownames(mean_summary) <- NULL
    mean_results <- as.matrix(results_summary_full[, -1L, drop = FALSE])
    rownames(mean_results) <- results_summary_full$Dataset
    checkpoint <- list(
      completed_datasets = names(result_rows),
      results = do.call(rbind, result_rows),
      mean_results = mean_results,
      mean_summary = mean_summary,
      results_summary_full = results_summary_full,
      test_prevalence = do.call(rbind, prevalence_rows),
      cv_results = if (length(cv_rows)) do.call(rbind, cv_rows) else empty_cv_results
    )
    rownames(checkpoint$results) <- NULL
    rownames(checkpoint$test_prevalence) <- NULL
    rownames(checkpoint$cv_results) <- NULL
    checkpoint_temp <- tempfile(
      pattern = paste0(".", basename(results_file), "_"),
      tmpdir = dirname(results_file)
    )
    tryCatch({
      saveRDS(checkpoint, checkpoint_temp)
      if (!file.rename(checkpoint_temp, results_file)) {
        stop("Could not save benchmark results to ", results_file, call. = FALSE)
      }
    }, finally = {
      if (file.exists(checkpoint_temp)) unlink(checkpoint_temp)
    })
    # Keep the input available if writing the checkpoint fails.
    benchmark_datasets[[dataset_name]] <- NULL
    rm(dataset, data)
    invisible(gc())
    benchmark <- checkpoint
    results <- benchmark$results
    test_prevalence <- benchmark$test_prevalence
    cv_results <- benchmark$cv_results
    message("  Saved completed datasets to: ", results_file)
    message("  Average test metrics over ", num_iterations, " replicates:")
    print(means, row.names = FALSE)
    flush.console()
  }
}, finally = parallel::stopCluster(cluster))

benchmark <- checkpoint
results <- benchmark$results
mean_results <- benchmark$mean_results
mean_summary <- benchmark$mean_summary
test_prevalence <- benchmark$test_prevalence
cv_results <- benchmark$cv_results
rownames(results) <- NULL
rownames(test_prevalence) <- NULL
rownames(cv_results) <- NULL
print(results)
print(round(100*mean_results, 1))
balanced_accuracy_index <- cbind(
  match(mean_summary$dataset, rownames(mean_results)),
  match(mean_summary$method, colnames(mean_results))
)
if (anyNA(balanced_accuracy_index) || anyDuplicated(balanced_accuracy_index) ||
    nrow(balanced_accuracy_index) != length(mean_results)) {
  stop("Missing, unexpected or duplicate balanced-accuracy results.", call. = FALSE)
}
mean_balanced_accuracy <- matrix(
  NA_real_, nrow = nrow(mean_results), ncol = ncol(mean_results),
  dimnames = dimnames(mean_results)
)
mean_balanced_accuracy[balanced_accuracy_index] <- mean_summary$mean_balanced_accuracy
cat("\nMean balanced accuracy (%):\n")
print(round(100 * mean_balanced_accuracy, 1))
mean_log_loss_results <- matrix(
  NA_real_, nrow = nrow(mean_results), ncol = ncol(mean_results),
  dimnames = dimnames(mean_results)
)
mean_log_loss_results[balanced_accuracy_index] <- mean_summary$mean_log_loss
cat("\nMean log loss:\n")
print(round(mean_log_loss_results, 4))
mean_brier_score_results <- matrix(
  NA_real_, nrow = nrow(mean_results), ncol = ncol(mean_results),
  dimnames = dimnames(mean_results)
)
mean_brier_score_results[balanced_accuracy_index] <- mean_summary$mean_brier_score
cat("\nMean Brier score (multiplied by 100):\n")
print(round(100 * mean_brier_score_results, 1))
print(test_prevalence)
print(cv_results[
  cv_results$method %in% thiessen_methods & cv_results$selected,
  , drop = FALSE
])
cat("\nMean final metrics across datasets (each dataset weighted equally):\n")
metric_summary <- aggregate(
  cbind(mean_accuracy, mean_balanced_accuracy, mean_macro_precision,
        mean_macro_f1, mean_log_loss, mean_brier_score, mean_auc) ~ method,
  data = mean_summary,
  FUN = mean
)
print(metric_summary, row.names = FALSE)

# Classification ranks use higher accuracy as better, unlike regression RMSE.
if (any(!is.finite(mean_results))) {
  stop("Cannot rank methods with non-finite dataset accuracies.")
}
average_ranks <- rowMeans(apply(-mean_results, 1L, rank, ties.method = "average"))
cat("\nAverage method ranks (1 = best):\n")
print(average_ranks)

print(mean_results)
print(colMeans(mean_results))
print(lapply(as.data.frame(mean_results), function(x) median(x, na.rm = TRUE)))

# Exclude datasets with missing or non-finite accuracy values.
valid <- apply(mean_results, 1, function(x) all(is.finite(x)))
scores <- mean_results[valid, , drop = FALSE]

# Ties count as a best result for every tied method.
best_counts <- colSums(scores == apply(scores, 1, max))
print(best_counts)

cat("Datasets excluded:", sum(!valid), "\n")

times <- aggregate(
  fit_predict_seconds ~ dataset + method,
  data = results,
  FUN = mean
)

timing_methods <- names(methods)
timing_matrix <- matrix(
  NA_real_, nrow = nrow(mean_results), ncol = length(timing_methods),
  dimnames = list(rownames(mean_results), paste0(timing_methods, "_seconds"))
)
timing_matrix[cbind(match(times$dataset, rownames(mean_results)),
                    match(times$method, timing_methods))] <- times$fit_predict_seconds
if (anyNA(timing_matrix)) {
  stop("Missing timing results for some datasets or methods.")
}

combined <- cbind(
  mean_results,
  timing_matrix
)

print(round(combined, 4))

observation_counts <- unique(data.frame(
  dataset = results$dataset,
  n_observations = results$n_train + results$n_test
))

if (anyDuplicated(observation_counts$dataset)) {
  stop("Observation counts differ across replicates.")
}

position <- match(rownames(combined), observation_counts$dataset)
if (anyNA(position)) {
  stop("Missing observation counts for some datasets.")
}

combined <- cbind(
  combined,
  n_observations = observation_counts$n_observations[position]
)

log_loss_methods <- setdiff(names(methods), "Thiessen_No_Intercept_Tau")
log_loss_labels <- c(
  Thiessen_No_Intercept = "AV-Std",
  Thiessen_Intercept_Tau = "AV-Tau",
  dbarts = "BART",
  RandomForest = "RF"
)
plot_labels <- ifelse(
  log_loss_methods %in% names(log_loss_labels),
  log_loss_labels[log_loss_methods], log_loss_methods
)
accuracy <- mean_results[, log_loss_methods, drop = FALSE]
dataset_best <- apply(accuracy, 1L, mean, na.rm = TRUE)

valid <- rowSums(!is.finite(accuracy)) == 0 &
  is.finite(dataset_best) & dataset_best > 0

if (!any(valid)) {
  stop("No datasets have valid accuracies and a positive best accuracy.")
}

relative_accuracy <- sweep(
  accuracy[valid, , drop = FALSE],
  1,
  dataset_best[valid],
  "/"
)
colnames(relative_accuracy) <- plot_labels

cat("Datasets excluded:", sum(!valid), "\n")
cat("Valid datasets:", sum(valid), "\n")

cat("Datasets excluded:", sum(!valid), "\n")
cat("Relative accuracy summary (min, 1st Qu., median, mean, 3rd Qu., max):\n")
print(summary(relative_accuracy))

log_loss_summary <- mean_summary[
  mean_summary$method %in% log_loss_methods, , drop = FALSE
]
log_loss_index <- cbind(
  match(log_loss_summary$dataset, rownames(mean_results)),
  match(log_loss_summary$method, log_loss_methods)
)
if (anyNA(log_loss_index) || anyDuplicated(log_loss_index)) {
  stop("Unexpected or duplicate dataset/method log-loss results.", call. = FALSE)
}
mean_log_loss <- matrix(
  NA_real_, nrow = nrow(mean_results), ncol = length(log_loss_methods),
  dimnames = list(rownames(mean_results), log_loss_methods)
)
mean_log_loss[log_loss_index] <- log_loss_summary$mean_log_loss
valid_log_loss <- rowSums(!is.finite(mean_log_loss) | mean_log_loss < 0) == 0
dataset_log_loss <- rowMeans(mean_log_loss)
valid_log_loss <- valid_log_loss & is.finite(dataset_log_loss) & dataset_log_loss > 0
if (!any(valid_log_loss)) {
  stop("No datasets have valid log losses and a positive mean log loss.", call. = FALSE)
}
relative_log_loss <- sweep(
  mean_log_loss[valid_log_loss, , drop = FALSE],
  1L, dataset_log_loss[valid_log_loss], "/"
)
colnames(relative_log_loss) <- plot_labels
cat("Datasets excluded from relative log loss:", sum(!valid_log_loss), "\n")
print(summary(relative_log_loss))

balanced_accuracy_plot <- mean_balanced_accuracy[, log_loss_methods, drop = FALSE]
dataset_balanced_accuracy <- rowMeans(balanced_accuracy_plot)
valid_balanced_accuracy <- rowSums(
  !is.finite(balanced_accuracy_plot) |
    balanced_accuracy_plot < 0 | balanced_accuracy_plot > 1
) == 0 & is.finite(dataset_balanced_accuracy) & dataset_balanced_accuracy > 0
if (!any(valid_balanced_accuracy)) {
  stop("No datasets have valid balanced accuracies and a positive mean.", call. = FALSE)
}
relative_balanced_accuracy <- sweep(
  balanced_accuracy_plot[valid_balanced_accuracy, , drop = FALSE],
  1L, dataset_balanced_accuracy[valid_balanced_accuracy], "/"
)
colnames(relative_balanced_accuracy) <- colnames(relative_log_loss)
cat("Datasets excluded from relative balanced accuracy:",
    sum(!valid_balanced_accuracy), "\n")
print(summary(relative_balanced_accuracy))

mean_brier_score <- matrix(
  NA_real_, nrow = nrow(mean_results), ncol = length(log_loss_methods),
  dimnames = list(rownames(mean_results), log_loss_methods)
)
mean_brier_score[log_loss_index] <- log_loss_summary$mean_brier_score
dataset_brier_score <- rowMeans(mean_brier_score)
valid_brier_score <- rowSums(
  !is.finite(mean_brier_score) | mean_brier_score < 0
) == 0 & is.finite(dataset_brier_score) & dataset_brier_score > 0
if (!any(valid_brier_score)) {
  stop("No datasets have valid Brier scores and a positive mean.", call. = FALSE)
}
relative_brier_score <- sweep(
  mean_brier_score[valid_brier_score, , drop = FALSE],
  1L, dataset_brier_score[valid_brier_score], "/"
)
colnames(relative_brier_score) <- colnames(relative_log_loss)
cat("Datasets excluded from relative Brier score:", sum(!valid_brier_score), "\n")
print(summary(relative_brier_score))

mean_auc <- matrix(
  NA_real_, nrow = nrow(mean_results), ncol = length(log_loss_methods),
  dimnames = list(rownames(mean_results), log_loss_methods)
)
mean_auc[log_loss_index] <- log_loss_summary$mean_auc
dataset_auc <- rowMeans(mean_auc)
valid_auc <- rowSums(!is.finite(mean_auc) | mean_auc < 0 | mean_auc > 1) == 0 &
  is.finite(dataset_auc) & dataset_auc > 0
if (!any(valid_auc)) {
  stop("No datasets have valid AUCs and a positive mean.", call. = FALSE)
}
relative_auc <- sweep(
  mean_auc[valid_auc, , drop = FALSE], 1L, dataset_auc[valid_auc], "/"
)
colnames(relative_auc) <- colnames(relative_log_loss)
cat("Datasets excluded from relative ROC AUC:", sum(!valid_auc), "\n")
print(summary(relative_auc))

# When plotting results from an existing session, the setup above may not
# have run. Create a separate directory without moving the old checkpoint.
if (!exists("results_dir", inherits = FALSE)) {
  results_root <- file.path(getwd(), "Binary_Classification_Real_World_Results")
  if (!dir.exists(results_root) &&
      !dir.create(results_root, recursive = TRUE, showWarnings = FALSE)) {
    stop("Could not create results directory: ", results_root, call. = FALSE)
  }
  results_dir <- tempfile("run_", tmpdir = results_root)
  if (!dir.create(results_dir, showWarnings = FALSE)) {
    stop("Could not create run directory: ", results_dir, call. = FALSE)
  }
}

save_boxplots <- function(path, plots, labels, relative = TRUE) {
  grDevices::pdf(path, width = 6, height = 5.5)
  on.exit(grDevices::dev.off(), add = TRUE)
  graphics::par(mfrow = c(1L, length(plots)), mar = c(4.5, 4.5, 0.5, 0.5),
                las = 1, cex.axis = 0.75, cex.lab = 0.85)
  for (i in seq_along(plots)) {
    boxplot(plots[[i]], xlab = labels[[i]], horizontal = TRUE)
    if (relative) abline(v = 1, lty = 2, lwd = 2, col = "red")
  }
}

save_boxplots(
  file.path(results_dir, "accuracy_balanced_accuracy.pdf"),
  list(relative_accuracy, relative_balanced_accuracy),
  c("Relative accuracy", "Relative balanced accuracy")
)
save_boxplots(
  file.path(results_dir, "log_loss_brier_score.pdf"),
  list(relative_log_loss, relative_brier_score),
  c("Relative log loss", "Relative Brier score")
)
save_boxplots(file.path(results_dir, "auc.pdf"), list(relative_auc), "Relative ROC AUC")
mean_accuracy_plot <- mean_results
mean_accuracy_labels <- c(log_loss_labels, Thiessen_No_Intercept_Tau = "AV-Tau (no int.)")
colnames(mean_accuracy_plot) <- ifelse(
  colnames(mean_results) %in% names(mean_accuracy_labels),
  mean_accuracy_labels[colnames(mean_results)], colnames(mean_results)
)
save_boxplots(file.path(results_dir, "mean_accuracy.pdf"), list(mean_accuracy_plot),
              "Mean accuracy", relative = FALSE)
message("Plots saved to: ", results_dir)
