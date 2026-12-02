#!/usr/bin/env Rscript

if (!requireNamespace("thiessen", quietly = TRUE)) {
  stop("Install the thiessen R package before running these simulations.")
}

parse_args <- function(args) {
  defaults <- list(
    replicates = 5L,
    n = 1000L,
    burn_in = 200L,
    draws = 1000L,
    tessellations = 200L,
    seed = 2025L,
    out = file.path("Binary_Classification_testing", "results")
  )
  names_map <- c(
    replicates = "replicates",
    n = "n",
    `burn-in` = "burn_in",
    draws = "draws",
    tessellations = "tessellations",
    seed = "seed",
    out = "out"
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
    if (!key %in% names(names_map)) stop("Unknown argument --", key, ".")
    field <- unname(names_map[[key]])
    if (field == "out") {
      defaults[[field]] <- value
    } else {
      number <- suppressWarnings(as.numeric(value))
      if (length(number) != 1L || is.na(number) || !is.finite(number) ||
          number < 1 || number != floor(number)) {
        stop("--", key, " must be a positive whole number.")
      }
      defaults[[field]] <- as.integer(number)
    }
  }
  defaults
}

options <- parse_args(commandArgs(trailingOnly = TRUE))
dir.create(options$out, recursive = TRUE, showWarnings = FALSE)

draw_data <- function(n, boundary, parameter) {
  x <- cbind(x1 = stats::runif(n), x2 = stats::runif(n))
  if (boundary == "rotated_axes") {
    angle <- parameter * pi / 180
    x1_rotated <- cos(angle) * (x[, 1L] - 0.5) +
      sin(angle) * (x[, 2L] - 0.5)
    x2_rotated <- -sin(angle) * (x[, 1L] - 0.5) +
      cos(angle) * (x[, 2L] - 0.5)
    positive <- x1_rotated * x2_rotated > 0
  } else {
    positive <- x[, 2L] > parameter * sin(10 * x[, 1L])
  }
  list(x = x, y = as.integer(positive))
}

fit_classifier <- function(training, seed) {
  control <- thiessen::thiessen_control(
    outcome = thiessen::probit_outcome(),
    tessellations = options$tessellations,
    general_params = thiessen::general_params(
      burn_in = options$burn_in,
      draws = options$draws
    )
  )
  thiessen::thiessen(
    training$x,
    factor(training$y, levels = c(0, 1), labels = c("negative", "positive")),
    control = control,
    seed = seed,
    chains = 1
  )
}

parameter_grids <- list(
  rotated_axes = seq(0, 90, length.out = 5L),
  sinusoidal = seq(0.1, 0.5, length.out = 5L)
)
parameter_names <- c(rotated_axes = "theta_degrees", sinusoidal = "alpha")
surface_parameters <- c(rotated_axes = 45, sinusoidal = 0.3)
grid <- seq(0, 1, length.out = 101L)
surface_x <- as.matrix(expand.grid(x1 = grid, x2 = grid))
surface_colors <- grDevices::colorRampPalette(c("#313695", "#ffffbf", "#a50026"))(100L)

accuracies <- list()
surface_predictions <- list()
row_index <- 0L

for (boundary in names(parameter_grids)) {
  parameter_values <- parameter_grids[[boundary]]
  reference_index <- which.min(abs(parameter_values - surface_parameters[[boundary]]))
  for (parameter_index in seq_along(parameter_values)) {
    parameter <- parameter_values[[parameter_index]]
    for (replicate in seq_len(options$replicates)) {
      seed <- options$seed + match(boundary, names(parameter_grids)) * 100000L +
        parameter_index * 1000L + replicate
      set.seed(seed)
      training <- draw_data(options$n, boundary, parameter)
      testing <- draw_data(options$n, boundary, parameter)
      fit <- fit_classifier(training, seed)
      probability <- predict(fit, testing$x)
      row_index <- row_index + 1L
      accuracies[[row_index]] <- data.frame(
        study = boundary,
        parameter = parameter,
        parameter_name = parameter_names[[boundary]],
        replicate = replicate,
        accuracy = mean((probability >= 0.5) == (testing$y == 1L))
      )

      if (parameter_index == reference_index && replicate == 1L) {
        surface_predictions[[boundary]] <- predict(fit, surface_x)
      }
    }
  }
}

accuracy_data <- do.call(rbind, accuracies)
utils::write.csv(
  accuracy_data,
  file = file.path(options$out, "accuracy_by_replicate.csv"),
  row.names = FALSE
)

plot_accuracy <- function(study, filename, x_label) {
  rows <- accuracy_data[accuracy_data$study == study, , drop = FALSE]
  by_parameter <- split(rows$accuracy, rows$parameter)
  parameters <- as.numeric(names(by_parameter))
  means <- vapply(by_parameter, mean, numeric(1L))
  errors <- vapply(
    by_parameter,
    function(value) if (length(value) > 1L) stats::sd(value) /
      sqrt(length(value)) else 0,
    numeric(1L)
  )
  grDevices::pdf(file.path(options$out, filename), width = 6, height = 5)
  on.exit(grDevices::dev.off())
  graphics::plot(
    parameters,
    means,
    type = "b",
    pch = 19,
    ylim = c(0, 1),
    xlab = x_label,
    ylab = "Held-out accuracy",
    main = "Thiessen Binary"
  )
  graphics::segments(
    parameters,
    pmax(0, means - errors),
    parameters,
    pmin(1, means + errors)
  )
}

plot_surface <- function(study, filename, parameter, title) {
  probabilities <- matrix(
    surface_predictions[[study]],
    nrow = length(grid),
    ncol = length(grid)
  )
  grDevices::pdf(file.path(options$out, filename), width = 6, height = 5)
  on.exit(grDevices::dev.off())
  graphics::image(
    grid,
    grid,
    probabilities,
    col = surface_colors,
    zlim = c(0, 1),
    xlab = expression(x[1]),
    ylab = expression(x[2]),
    main = title,
    useRaster = TRUE
  )
  graphics::contour(
    grid,
    grid,
    probabilities,
    levels = 0.5,
    add = TRUE,
    drawlabels = FALSE,
    lwd = 2
  )
  if (study == "rotated_axes") {
    angle <- parameter * pi / 180
    x1_centered <- outer(grid - 0.5, rep(1, length(grid)))
    x2_centered <- outer(rep(1, length(grid)), grid - 0.5)
    x1_rotated <- cos(angle) * x1_centered + sin(angle) * x2_centered
    x2_rotated <- -sin(angle) * x1_centered + cos(angle) * x2_centered
    true_boundary <- x1_rotated * x2_rotated
    graphics::contour(
      grid,
      grid,
      true_boundary,
      levels = 0,
      add = TRUE,
      drawlabels = FALSE,
      lty = 2,
      lwd = 1.5
    )
  } else {
    graphics::lines(grid, parameter * sin(10 * grid), lty = 2, lwd = 1.5)
  }
  graphics::legend(
    "topleft",
    legend = c("Estimated P(positive) = 0.5", "True boundary"),
    lty = c(1, 2),
    lwd = c(2, 1.5),
    bty = "n"
  )
}

plot_accuracy(
  "rotated_axes",
  "rotated_axes_accuracy.pdf",
  expression(theta ~ "(degrees)")
)
plot_accuracy("sinusoidal", "sinusoidal_accuracy.pdf", expression(alpha))
plot_surface(
  "rotated_axes",
  "rotated_axes_surface.pdf",
  surface_parameters[["rotated_axes"]],
  expression("Rotated axes: " * theta == 45 * degree)
)
plot_surface(
  "sinusoidal",
  "sinusoidal_surface.pdf",
  surface_parameters[["sinusoidal"]],
  expression("Sinusoidal boundary: " * alpha == 0.3)
)

message("Simulation results written to ", normalizePath(options$out))
