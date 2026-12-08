# HMDA mortgage approval prediction: Binary AddiVortes and classifiers
# Run in RStudio, or source this file. No other scripts are required.
# Uses the original, unmodified HMDA CSV file(s).
# RF uses package defaults; XGBoost uses default tree parameters
# with binary logistic output and 100 boosting rounds. No model is tuned.

# ============================================================
# 1. Settings
# ============================================================
data_file <- "Home_mortgage_prediction/state_CA-FL-TX.csv"
# Independent 2025 test CSV
test_file <- "Home_mortgage_prediction/Home_mortgage_2025.csv"

train_year <- 2024L
test_year <- 2025L
# TRUE permits a disjoint random holdout when only ONE year is available.
# Set FALSE to require a genuine 2024 -> 2025 temporal experiment.
allow_single_year_split <- FALSE
n_train <- 20000L
n_test <- 20000L
single_applicant <- FALSE
states <- c("CA", "FL", "TX")
seed <- 2026L
m <- 200L
burn_in <- 2000L
draws <- 500L
chains <- 8L
# Exclude predictors with a difference in missingness by outcome greater
# than this threshold (training data only). This is a conservative screen,
# not a guarantee against leakage. Set Inf to flag without excluding.
max_missingness_gap <- 0.20
output_dir <- file.path(dirname(data_file), "HMDA_Benchmark_Results")

if (!requireNamespace("data.table", quietly = TRUE)) {
  install.packages("data.table", repos = "https://cloud.r-project.org")
}
if (!requireNamespace("thiessen", quietly = TRUE)) {
  stop("Install your modified thiessen package with binary probit, intercept and hierarchical shrinkage support.")
}
for (package in c("ranger", "xgboost")) {
  if (!requireNamespace(package, quietly = TRUE)) {
    stop("Install the ", package, " package before running the experiment.", call. = FALSE)
  }
}
library(data.table)
set.seed(seed)

# ============================================================
# 2. Predictor whitelist and import
# ============================================================
# No outcome-dependent pricing, denial reasons, purchaser type, HOEPA,
# or demographic attributes are used as predictors.
# ============================================================
# Numerical predictors
# ============================================================

numeric_candidates <- c(

  # Applicant financial information
  "income",
  "loan_amount",
  "loan_term",

  # Property characteristics
  "total_units",

  # Neighbourhood characteristics
  "tract_population",
  "tract_minority_population_percent",
  "ffiec_msa_md_median_family_income",
  "tract_to_msa_income_percentage",
  "tract_owner_occupied_units",
  "tract_one_to_four_family_homes",
  "tract_median_age_of_housing_units"

)

# ============================================================
# Categorical predictors
# ============================================================

categorical_candidates <- c(

  # Applicant demographics
  "applicant_age",
  "co_applicant_age",
  "derived_race",
  "derived_ethnicity",
  "derived_sex",

  # Mortgage characteristics
  "loan_type",
  "loan_purpose",
  "preapproval",
  "conforming_loan_limit",
  "lien_status",
  "reverse_mortgage",
  "open_end_line_of_credit",
  "business_or_commercial_purpose",

  # Property characteristics
  "occupancy_type",
  "construction_method",
  "derived_dwelling_category",
  "manufactured_home_secured_property_type",
  "manufactured_home_land_property_interest",

  # Geographic information
  "state_code",
  "county_code",
  "derived_msa_md",

  # Application characteristics
  "submission_of_application"

)

# ============================================================
# Required filters
# ============================================================

required_filters <- c(
  "activity_year",
  "state_code",
  "action_taken",
  "loan_purpose",
  "lien_status",
  "reverse_mortgage",
  "open_end_line_of_credit",
  "business_or_commercial_purpose",
  "loan_type"
)

# ============================================================
# Optional filters
# ============================================================

optional_filters <- c(
  "occupancy_type",
  "derived_dwelling_category",
  "construction_method",
  "total_units",
  "co_applicant_age"
)
if (single_applicant) required_filters <- c(required_filters, "co_applicant_age")
# Read only relevant fields to reduce memory use for large HMDA files.
read_hmda <- function(path) {
  if (!file.exists(path)) stop("CSV not found: ", path)
  header <- names(fread(path, nrows = 0L, check.names = FALSE, showProgress = FALSE))
  normal <- gsub("-", "_", trimws(header), fixed = TRUE)
  if (anyDuplicated(normal)) stop("Duplicate columns in ", path, ". Use the original unmodified HMDA CSV.")
  absent <- setdiff(required_filters, normal)
  if (length(absent)) stop("Required HMDA fields missing: ", paste(absent, collapse = ", "))
  wanted <- unique(c(required_filters, optional_filters, numeric_candidates, categorical_candidates))
  selected <- header[normal %in% wanted]
  dt <- fread(path, select = selected, colClasses = "character", na.strings = c("", "NA", "Exempt"), check.names = FALSE)
  setnames(dt, gsub("-", "_", trimws(names(dt)), fixed = TRUE))
  for (v in names(dt)) {
    x <- trimws(dt[[v]])
    x[x %in% c("", "NA", "Exempt")] <- NA_character_
    set(dt, j = v, value = x)
  }
  if (any(!is.na(dt$action_taken) & !dt$action_taken %in% as.character(1:8))) {
    stop("Invalid action_taken values. Check for spreadsheet autofill or corruption in ", path)
  }
  message("Read ", format(nrow(dt), big.mark = ","), " rows from ", basename(path))
  print(dt[, .N, by = .(activity_year, action_taken)][order(activity_year, action_taken)])
  dt
}

# ============================================================
# 3. Define the study population and response
# ============================================================
prepare_hmda <- function(dt) {
  dt <- dt[
    state_code %in% states & action_taken %in% c("1", "2", "3") &
    loan_purpose == "1" & lien_status == "1" & reverse_mortgage == "2" &
    open_end_line_of_credit == "2" & business_or_commercial_purpose == "2" &
    loan_type %in% as.character(1:4)
  ]
  if ("occupancy_type" %in% names(dt)) {
    dt <- dt[occupancy_type == "1"]
  } else warning("occupancy_type unavailable: principal-residence restriction not applied.")
  if ("derived_dwelling_category" %in% names(dt)) {
    dt <- dt[derived_dwelling_category == "Single Family (1-4 Units):Site-Built"]
  } else if (all(c("construction_method", "total_units") %in% names(dt))) {
    dt <- dt[construction_method == "1" & total_units %in% as.character(1:4)]
  } else warning("Dwelling classification unavailable: site-built 1-4 unit restriction not applied.")
  if (single_applicant) dt <- dt[co_applicant_age == "9999"]
  dt[, Y := as.integer(action_taken %in% c("1", "2"))]
  dt[, activity_year := suppressWarnings(as.integer(activity_year))]
  if (!nrow(dt)) stop("No applications remain after filtering.")
  if (anyNA(dt$activity_year)) stop("Missing or invalid activity_year after filtering.")
  dt
}

raw <- read_hmda(data_file)
if (!is.null(test_file)) {
  if (identical(normalizePath(data_file, mustWork = TRUE), normalizePath(test_file, mustWork = TRUE))) stop("Training and test paths point to the same file.")
  raw_test <- read_hmda(test_file)
  if (!nrow(raw) || anyNA(raw$activity_year) || any(raw$activity_year != as.character(train_year))) stop("Training CSV must contain only the specified training year: ", train_year)
  if (!nrow(raw_test) || anyNA(raw_test$activity_year) || any(raw_test$activity_year != as.character(test_year))) stop("Testing CSV must contain only the specified testing year: ", test_year)
  # Common fields only, ensuring the same cohort restrictions in both years.
  common <- intersect(names(raw), names(raw_test))
  raw <- rbindlist(list(raw[, ..common], raw_test[, ..common]), use.names = TRUE)
  rm(raw_test)
}
data <- prepare_hmda(raw)
rm(raw)
invisible(gc())
cat("\nFiltered application counts:\n")
print(data[, .(n = .N, approval_rate = mean(Y)), by = activity_year][order(activity_year)])

# ============================================================
# 4. Select disjoint training and testing observations
# ============================================================
years <- sort(unique(data$activity_year))
if (all(c(train_year, test_year) %in% years)) {
  split_type <- sprintf("Temporal: %d training, %d testing", train_year, test_year)
  train_idx <- which(data$activity_year == train_year)
  test_idx <- which(data$activity_year == test_year)
  train_idx <- train_idx[sample.int(length(train_idx), min(n_train, length(train_idx)))]
  test_idx <- test_idx[sample.int(length(test_idx), min(n_test, length(test_idx)))]
} else if (length(years) == 1L && allow_single_year_split) {
  split_type <- sprintf("Within-year random holdout: %d (NOT temporal)", years[1L])
  warning(split_type, ". Supply both years for the temporal experiment.")
  N <- nrow(data)
  if (N < 4L) stop("Too few applications for training and testing.")
  # If insufficient for the requested sample sizes, divide approximately
  # in the requested ratio; otherwise sample n_train + n_test distinct rows.
  ntr <- if (N >= n_train + n_test) n_train else max(2L, min(n_train, floor(N * n_train / (n_train + n_test))))
  nte <- min(n_test, N - ntr)
  idx <- sample.int(N, ntr + nte)
  train_idx <- idx[seq_len(ntr)]
  test_idx <- idx[ntr + seq_len(nte)]
} else {
  stop("Requested temporal years unavailable. Found: ", paste(years, collapse = ", "), ". Set test_file to the other year's CSV.")
}
stopifnot(length(intersect(train_idx, test_idx)) == 0L)
train_sample <- data[train_idx]
test_sample <- data[test_idx]
rm(data)
invisible(gc())
if (length(unique(train_sample$Y)) != 2L || length(unique(test_sample$Y)) != 2L) stop("Both partitions must contain approved and denied applications.")
cat("\n", split_type, "\n", sep = "")
print(rbind(Training = c(n = nrow(train_sample), approval_rate = mean(train_sample$Y)), Testing = c(n = nrow(test_sample), approval_rate = mean(test_sample$Y))))

# ============================================================
# 5. Convert numerical fields and audit missingness
# ============================================================
convert_numeric <- function(x, variable) {
  x <- trimws(as.character(x))
  if (variable == "debt_to_income_ratio") {
    # HMDA interval midpoints; open intervals use representative values.
    x <- gsub("[[:space:]]", "", x)
    bins <- c("<20%" = 10, "20%-<30%" = 25, "30%-<36%" = 33, "50%-60%" = 55, ">60%" = 65)
    z <- suppressWarnings(as.numeric(gsub("%", "", x, fixed = TRUE)))
    hit <- !is.na(x) & x %in% names(bins)
    z[hit] <- unname(bins[x[hit]])
  } else {
    z <- suppressWarnings(as.numeric(x))
  }
  z[!is.finite(z)] <- NA_real_
  z
}
common_columns <- intersect(names(train_sample), names(test_sample))
numeric_predictors <- intersect(numeric_candidates, common_columns)
categorical_predictors <- intersect(categorical_candidates, common_columns)
if ("combined_loan_to_value_ratio" %in% numeric_predictors) numeric_predictors <- setdiff(numeric_predictors, "loan_to_value_ratio")
if ("loan_to_value_ratio" %in% numeric_predictors) warning("Using loan_to_value_ratio as supplied; verify its definition against the source.")
for (v in numeric_predictors) {
  set(train_sample, j = v, value = convert_numeric(train_sample[[v]], v))
  set(test_sample, j = v, value = convert_numeric(test_sample[[v]], v))
}
for (v in categorical_predictors) {
  for (d in list(train_sample, test_sample)) {
    x <- as.character(d[[v]])
    x[x %in% c("", "NA", "Exempt", "1111")] <- NA_character_
    set(d, j = v, value = x)
  }
}
all_predictors <- c(numeric_predictors, categorical_predictors)
if (!length(all_predictors)) stop("No candidate predictors available.")
missingness <- rbindlist(lapply(all_predictors, function(v) {
  x <- train_sample[[v]]
  a <- mean(is.na(x[train_sample$Y == 1L]))
  b <- mean(is.na(x[train_sample$Y == 0L]))
  data.table(Predictor = v, Missing_Approved = a, Missing_Denied = b,
             Gap = abs(a - b), All_Missing = all(is.na(x)))
}))
missingness[, Excluded := All_Missing | Gap > max_missingness_gap]
print(missingness)
excluded <- missingness[Excluded == TRUE, Predictor]
if (length(excluded)) warning("Excluding predictors by training missingness screen: ", paste(excluded, collapse = ", "))
numeric_predictors <- setdiff(numeric_predictors, excluded)
categorical_predictors <- setdiff(categorical_predictors, excluded)

# ============================================================
# 6. Train-only preprocessing and matched numeric matrices
# ============================================================
construct_matrices <- function(train, test, num, cat_vars) {
  tr <- list(); te <- list(); preprocess <- list()
  for (v in num) {
    a <- train[[v]]; b <- test[[v]]
    med <- median(a, na.rm = TRUE)
    if (!is.finite(med)) next
    a[is.na(a)] <- med; b[is.na(b)] <- med
    tr[[v]] <- a; te[[v]] <- b
    preprocess[[v]] <- list(type = "numeric", median = med)
  }
  for (v in cat_vars) {
    a <- as.character(train[[v]]); b <- as.character(test[[v]])
    counts <- table(a)
    if (!length(counts)) next
    lev <- names(counts); mode <- names(which.max(counts))
    a[is.na(a)] <- mode
    b[is.na(b) | !b %in% lev] <- mode
    preprocess[[v]] <- list(type = "nominal", levels = lev, mode = mode)
    for (level in lev) {
      nm <- paste0(v, "_", level)
      tr[[nm]] <- as.numeric(a == level); te[[nm]] <- as.numeric(b == level)
    }
  }
  if (!length(tr)) stop("No usable predictors remain.")
  Xtr <- do.call(cbind, tr); Xte <- do.call(cbind, te)
  colnames(Xtr) <- colnames(Xte) <- make.names(names(tr), unique = TRUE)
  keep <- apply(Xtr, 2L, function(x) length(unique(x)) > 1L)
  Xtr <- Xtr[, keep, drop = FALSE]; Xte <- Xte[, keep, drop = FALSE]
  stopifnot(ncol(Xtr) > 0L, identical(colnames(Xtr), colnames(Xte)), all(is.finite(Xtr)), all(is.finite(Xte)))
  list(X_train = Xtr, X_test = Xte, y_train = train$Y, y_test = test$Y, preprocessing = preprocess)
}
mortgage_data <- construct_matrices(train_sample, test_sample, numeric_predictors, categorical_predictors)
X_train <- mortgage_data$X_train; X_test <- mortgage_data$X_test
y_train <- mortgage_data$y_train; y_test <- mortgage_data$y_test
mortgage_data$split_type <- split_type
mortgage_data$train_year <- unique(train_sample$activity_year)
mortgage_data$test_year <- unique(test_sample$activity_year)
mortgage_data$predictors <- colnames(X_train)
cat("\nTraining matrix:"); print(dim(X_train))
cat("Testing matrix:"); print(dim(X_test))
print(colnames(X_train))
print(table(y_train)); print(table(y_test))
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
fwrite(missingness, file.path(output_dir, "Missingness_Audit.csv"))
saveRDS(mortgage_data, file.path(output_dir, "HMDA_Mortgage_Benchmark.rds"))
writeLines(c(split_type, paste("Training rows:", nrow(X_train)), paste("Testing rows:", nrow(X_test)), paste("Predictors:", paste(colnames(X_train), collapse = ", "))), file.path(output_dir, "Study_Design.txt"))

# ============================================================
# 7. Fit classifiers (one fit each)
# ============================================================
Y_train <- factor(y_train, levels = c(0, 1), labels = c("denied", "approved"))
make_control <- function(intercept, tau_prior) {
  thiessen::thiessen_control(
    outcome = thiessen::probit_outcome(estimate_intercept = intercept, sigma_beta = 1, adaptive_shrinkage = tau_prior),
    tessellations = m,
    general_params = thiessen::general_params(burn_in = burn_in, draws = draws)
  )
}
control_std <- make_control(FALSE, FALSE)
control_tau <- make_control(TRUE, TRUE)
message("Fitting AV-Std")
time_std <- system.time({
  Model_AV_Std <- thiessen::thiessen(X_train, Y_train, control = control_std, seed = seed, chains = chains)
})
message("Fitting AV-Tau")
time_tau <- system.time({
  Model_AV_Tau <- thiessen::thiessen(X_train, Y_train, control = control_tau, seed = seed, chains = chains)
})
message("Fitting random forest")
time_rf <- system.time({
  Model_RF <- ranger::ranger(
    x = X_train, y = Y_train, probability = TRUE, seed = seed, num.threads = 1L
  )
})
message("Fitting XGBoost")
time_xgboost <- system.time({
  Model_XGBoost <- xgboost::xgb.train(
    params = list(objective = "binary:logistic", seed = seed, nthread = 1L),
    data = xgboost::xgb.DMatrix(X_train, label = y_train),
    nrounds = 100L, verbose = 0
  )
})
# message("Fitting SVM")
# time_svm <- system.time({
#   set.seed(seed)
#   Model_SVM <- e1071::svm(X_train, Y_train, probability = TRUE)
# })

# ============================================================
# 8. Predict and evaluate
# ============================================================
validate_approval <- function(p, newdata, method) {
  if (!is.numeric(p) || !is.null(dim(p)) || length(p) != nrow(newdata) ||
      any(!is.finite(p)) || any(p < 0 | p > 1)) {
    stop(method, " returned invalid approval probabilities.", call. = FALSE)
  }
  p
}
predict_approval <- function(fit, newdata) {
  validate_approval(predict(fit, newdata = newdata, type = "mean"),
                    newdata, "Thiessen")
}
approved_column <- function(probabilities, newdata, method) {
  if (!is.matrix(probabilities) ||
      is.null(colnames(probabilities)) ||
      !identical(sort(colnames(probabilities)), sort(levels(Y_train)))) {
    stop(method, " returned unexpected probability columns.", call. = FALSE)
  }
  validate_approval(probabilities[, "approved"], newdata, method)
}
p_std <- predict_approval(Model_AV_Std, X_test)
p_tau <- predict_approval(Model_AV_Tau, X_test)
p_rf <- approved_column(predict(Model_RF, data = X_test, num.threads = 1L)$predictions,
                        X_test, "Random forest")
p_xgboost <- validate_approval(
  predict(Model_XGBoost, xgboost::xgb.DMatrix(X_test)), X_test, "XGBoost"
)
# p_svm <- approved_column(
#   attr(predict(Model_SVM, X_test, probability = TRUE), "probabilities"),
#   X_test, "SVM"
# )
predictions <- list("AV-Std" = p_std, "AV-Tau" = p_tau, RF = p_rf,
                    XGBoost = p_xgboost)
# predictions$SVM <- p_svm
fit_times <- c("AV-Std" = time_std[["elapsed"]], "AV-Tau" = time_tau[["elapsed"]],
               RF = time_rf[["elapsed"]], XGBoost = time_xgboost[["elapsed"]])
# fit_times["SVM"] <- time_svm[["elapsed"]]
metrics <- function(p, y, elapsed) {
  pred <- as.integer(p > 0.5)
  q <- pmin(pmax(p, 1e-15), 1 - 1e-15)
  n1 <- sum(y == 1L); n0 <- sum(y == 0L)
  auc <- (sum(rank(p, ties.method = "average")[y == 1L]) - n1 * (n1 + 1) / 2) / (n1 * n0)
  c(Accuracy = 100 * mean(pred == y),
    Balanced_Accuracy = 50 * (mean(pred[y == 1L] == 1L) + mean(pred[y == 0L] == 0L)),
    AUC = auc,
    Log_Loss = -mean(y * log(q) + (1 - y) * log1p(-q)),
    Brier_x100 = 200 * mean((p - y)^2),
    Predicted_Prevalence = mean(p), Observed_Prevalence = mean(y),
    Runtime_Seconds = elapsed)
}
mortgage_results <- do.call(rbind, lapply(names(predictions), function(method) {
  metrics(predictions[[method]], y_test, fit_times[[method]])
}))
rownames(mortgage_results) <- names(predictions)
cat("\nBenchmark results (Brier = sum over both classes, multiplied by 100):\n")
print(round(mortgage_results, 4))
fwrite(as.data.table(mortgage_results, keep.rownames = "Method"), file.path(output_dir, "Benchmark_Results.csv"))
test_predictions <- data.table(Y = y_test, AV_Std = p_std, AV_Tau = p_tau, RF = p_rf,
                               XGBoost = p_xgboost)
# test_predictions[, SVM := p_svm]
fwrite(test_predictions, file.path(output_dir, "Test_Predictions.csv"))

# ============================================================
# 9. Calibration and comparison plots
# ============================================================
calibration <- function(p, y, method) {
  dt <- data.table(p = p, y = y)
  dt[, bin := cut(p, breaks = seq(0, 1, by = 0.1), include.lowest = TRUE)]
  out <- dt[, .(Predicted = mean(p), Observed = mean(y), n = .N), by = bin][order(bin)]
  out[, Method := method]
  out
}
cal <- rbindlist(lapply(names(predictions), function(method) {
  calibration(predictions[[method]], y_test, method)
}))
fwrite(cal, file.path(output_dir, "Calibration.csv"))
pdf(file.path(output_dir, "Mortgage_Calibration.pdf"), width = 6, height = 6)
plot(NA, xlim = c(0, 1), ylim = c(0, 1), asp = 1, xlab = "Mean predicted approval probability", ylab = "Observed approval proportion", main = "Mortgage approval calibration")
abline(0, 1, lty = 2, col = "grey50")
plot_colours <- c("firebrick", "steelblue", "darkgreen", "darkorange3")
plot_symbols <- c(16, 17, 15, 18)
# plot_colours <- c(plot_colours, "purple"); plot_symbols <- c(plot_symbols, 8)
for (i in seq_along(predictions)) {
  lab <- names(predictions)[i]
  d <- cal[Method == lab]
  lines(d$Predicted, d$Observed, type = "b", pch = plot_symbols[i],
        col = plot_colours[i], lwd = 2)
}
legend("topleft", legend = names(predictions), col = plot_colours,
       pch = plot_symbols, lty = 1, bty = "n")
dev.off()
pdf(file.path(output_dir, "Mortgage_Performance.pdf"), width = 10, height = 7)
par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))
for (metric in c("Accuracy", "Balanced_Accuracy", "Log_Loss", "Brier_x100")) {
  v <- mortgage_results[, metric]
  b <- barplot(v, ylim = c(0, max(v, 1e-8) * 1.2), col = plot_colours, main = gsub("_", " ", metric), ylab = "Score")
  text(b, v, labels = format(round(v, 4), trim = TRUE), pos = 3)
}
dev.off()
cat("\nResults saved in:\n", output_dir, "\n", sep = "")
