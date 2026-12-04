# Binary classification benchmark datasets
# 23 datasets: 20 from UCI and 3 from mlbench.
# Run this script directly or source it from any working directory.
# Output: benchmark_datasets, a named list of numeric X matrices and Y codes 1/2.
# UCI data are downloaded at run time; internet access is required.
# Complete cases are used, and listed identifier columns are excluded.
# Musk contains repeated molecules; grouped splits are recommended for
# evaluating generalisation to previously unseen molecules.

if (!requireNamespace("mlbench", quietly = TRUE)) {
  install.packages("mlbench", repos = "https://cloud.r-project.org")
}
if (!requireNamespace("mlbench", quietly = TRUE)) {
  stop("The mlbench package is required and could not be installed.", call. = FALSE)
}

benchmark_datasets <- local({
  # Download and parse a remote file, retrying transient network failures.
  read_benchmark_remote <- function(url, reader, attempts = 3L) {
    old_options <- options(timeout = max(120, getOption("timeout", 60)))
    on.exit(options(old_options), add = TRUE)
    path <- tempfile(fileext = ".csv")
    on.exit(unlink(path), add = TRUE)
    last_error <- NULL
    for (attempt in seq_len(attempts)) {
      unlink(path)
      result <- tryCatch({
        status <- utils::download.file(url, destfile = path,
                                      mode = "wb", quiet = TRUE)
        if (status != 0L || !file.exists(path) || file.size(path) == 0) {
          stop("Download failed.")
        }
        list(ok = TRUE, data = reader(path))
      }, error = function(e) list(ok = FALSE, error = conditionMessage(e)))
      if (result$ok) return(result$data)
      last_error <- result$error
      if (attempt < attempts) {
        message("Retrying download (", attempt + 1L, "/", attempts, "): ", url)
        Sys.sleep(2^(attempt - 1L))
      }
    }
    stop("Unable to load ", url, ": ", last_error, call. = FALSE)
  }

  spec <- function(name, source, id, target, rows, classes, drop = character()) {
    list(
      name = name, source = source, id = id, target = target,
      rows = rows, classes = classes, drop = drop
    )
  }

  # Counts are after complete-case removal, and describe the downloaded files.
  datasets <- list(
    spec("BreastCancerRecurrence", "UCI", 14, "Class", 277, 2),
    spec("BreastCancerDiagnostic", "UCI", 17, "Diagnosis", 569, 2, "ID"),
    spec("CreditApproval", "UCI", 27, "A16", 653, 2),
    spec("HabermanSurvival", "UCI", 43, "survival_status", 306, 2),
    spec("Musk", "UCI", 74, "class", 476, 2,
         c("molecule_name", "conformation_name")),
    spec("SpectfHeart", "UCI", 96, "diagnosis", 267, 2),
    spec("CongressionalVoting", "UCI", 105, "Class", 232, 2),
    spec("GermanCredit", "UCI", 144, "class", 1000, 2),
    spec("MammographicMass", "UCI", 161, "Severity", 830, 2),
    spec("BloodTransfusion", "UCI", 176, "Donated_Blood", 748, 2),
    spec("IndianLiver", "UCI", 225, "Selector", 579, 2),
    spec("Banknote", "UCI", 267, "class", 1372, 2),
    spec("ThoracicSurgery", "UCI", 277, "Risk1Yr", 470, 2),
    spec("DiabeticRetinopathy", "UCI", 329, "Class", 1151, 2),
    spec("ChronicKidney", "UCI", 336, "class", 158, 2),
    spec("HeartFailure", "UCI", 519, "death_event", 299, 2),
    spec("EarlyDiabetes", "UCI", 529, "class", 520, 2),
    spec("RiceVarieties", "UCI", 545, "Class", 3810, 2),
    spec("AlgerianForestFires", "UCI", 547, "Classes", 243, 2),
    spec("IranianChurn", "UCI", 563, "Churn", 3150, 2)
  )

  load_csv <- function(entry) {
    url <- sprintf("https://archive.ics.uci.edu/static/public/%s/data.csv", entry$id)
    read_data <- function(connection) {
      read.csv(
        connection, check.names = FALSE, strip.white = TRUE,
        na.strings = c("", "?", "NA", "NaN")
      )
    }
    data <- read_benchmark_remote(url, read_data)
    names(data) <- trimws(names(data))
    required_columns <- c(entry$target, entry$drop)
    if (any(vapply(required_columns, function(column) {
      sum(names(data) == column) != 1L
    }, logical(1)))) {
      stop(entry$name, ": unexpected source columns at ", url, call. = FALSE)
    }
    names(data) <- make.unique(names(data))
    if (nrow(data) < 150L || nrow(data) > 4000L) {
      stop(entry$name, ": source row count is outside 150-4000.", call. = FALSE)
    }
    for (column in names(data)) {
      if (is.character(data[[column]])) {
        data[[column]] <- trimws(data[[column]])
        data[[column]][data[[column]] %in% c("", "?", "NA", "NaN")] <- NA
      }
    }
    data <- data[, !names(data) %in% entry$drop, drop = FALSE]
    data <- data[complete.cases(data), , drop = FALSE]
    y <- factor(data[[entry$target]])
    if (nrow(data) != entry$rows || nlevels(y) != 2L || nlevels(y) != entry$classes ||
        any(table(y) < 2L)) {
      stop(
        entry$name, ": unexpected complete-case row or class counts; ",
        "check the source at ", url, call. = FALSE
      )
    }
    predictors <- data[, names(data) != entry$target, drop = FALSE]
    for (column in names(predictors)) {
      if (is.character(predictors[[column]])) {
        predictors[[column]] <- factor(predictors[[column]])
      }
    }
    varying <- vapply(predictors, function(column) length(unique(column)) > 1L, logical(1))
    predictors <- predictors[, varying, drop = FALSE]
    if (!ncol(predictors)) {
      stop(entry$name, ": no varying predictors remain.", call. = FALSE)
    }
    names(predictors) <- paste0("x", seq_len(ncol(predictors)))
    x <- model.matrix(~ . - 1, data = predictors)
    if (!is.numeric(x) || any(!is.finite(x))) {
      stop(entry$name, ": predictors must be finite numeric values.", call. = FALSE)
    }
    message(entry$name, ": ", nrow(x), " observations, ", nlevels(y), " classes.")
    list(X = x, Y = as.numeric(y))
  }

  stopifnot(all(vapply(datasets, function(entry) entry$classes == 2L, logical(1))))
  dataset_names <- vapply(datasets, `[[`, character(1), "name")
  message("Loading ", length(datasets), " UCI benchmark datasets.")
  result <- lapply(datasets, load_csv)
  names(result) <- dataset_names

  # Sonar (mlbench): 208 observations, 60 predictors, 2 classes.
  # https://doi.org/10.24432/C5T01Q
  result$Sonar <- local({
    data(Sonar, package = "mlbench", envir = environment())
    Sonar <- droplevels(na.omit(Sonar))
    list(
      X = model.matrix(Class ~ . - 1, data = Sonar),
      Y = as.numeric(Sonar$Class)
    )
  })

  # Ionosphere (mlbench): 351 observations, 33 predictors after removing V2.
  # https://archive.ics.uci.edu/dataset/52/ionosphere
  result$Ionosphere <- local({
    data(Ionosphere, package = "mlbench", envir = environment())
    Ionosphere <- droplevels(na.omit(Ionosphere))
    Ionosphere$V2 <- NULL
    list(
      X = model.matrix(Class ~ . - 1, data = Ionosphere),
      Y = as.numeric(Ionosphere$Class)
    )
  })

  # Wisconsin breast cancer (original): 683 complete cases, 9 predictors.
  # The identifier is excluded and ordinal scores are converted to numbers.
  # https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original
  result$BreastCancer <- local({
    data(BreastCancer, package = "mlbench", envir = environment())
    BreastCancer <- droplevels(na.omit(BreastCancer))
    predictors <- BreastCancer[, !names(BreastCancer) %in% c("Id", "Class"), drop = FALSE]
    X <- do.call(cbind, lapply(predictors, function(x) as.numeric(as.character(x))))
    list(X = X, Y = as.numeric(BreastCancer$Class))
  })

  # Validate every benchmark dataset.
  for (name in names(result)) {
    dataset <- result[[name]]
    if (!is.matrix(dataset$X) || !is.numeric(dataset$X) ||
        any(!is.finite(dataset$X)) || !is.numeric(dataset$Y) ||
        nrow(dataset$X) != length(dataset$Y) ||
        any(!is.finite(dataset$Y)) ||
        !identical(sort(unique(as.numeric(dataset$Y))), c(1, 2)) ||
        any(table(dataset$Y) < 2L)) {
      stop(name, ": invalid binary benchmark data.", call. = FALSE)
    }
  }
  message("Loaded ", length(result), " binary classification datasets.")
  result
})


# Summarise the benchmark datasets and class imbalance.
benchmark_summary <- do.call(rbind, lapply(names(benchmark_datasets), function(name) {
  dataset <- benchmark_datasets[[name]]
  counts <- table(factor(dataset$Y, levels = c(1, 2)))
  proportions <- as.numeric(counts) / sum(counts)
  data.frame(
    Dataset = name,
    n = nrow(dataset$X),
    P = ncol(dataset$X),
    Classes = length(counts),
    Class_1 = as.integer(counts[1]),
    Class_2 = as.integer(counts[2]),
    Minority_Prevalence = round(100 * min(proportions), 2),
    Imbalance_Ratio = round(max(proportions) / min(proportions), 2),
    row.names = NULL
  )
}))
print(benchmark_summary, row.names = FALSE)
