# Rebuild a standalone case study using only R, the fitted package and a template.
library(KLR.IVM)
source("scripts/simulate.R")
set.seed(615)
train <- simulate_xy("Rings", 64)
test <- simulate_xy("Rings", 400)
full <- KLR(train$y, train$x, "RBF", sigma2 = 0.45, lambda = 0.005)
sizes <- c(2L, 4L, 8L, 16L)
sparse <- lapply(sizes, function(k)
  IVM(train$y, train$x, "RBF", sigma2 = 0.45, lambda = 0.005,
      max_vectors = k, min_gain = 0))
models <- c(sparse, list(full))
lim <- 2.5
axis <- seq(-lim, lim, length.out = 141)
grid <- as.matrix(expand.grid(x1 = axis, x2 = axis))
# Save the boundary coordinates directly from the fitted probability surface.
pos <- function(x) 250 + 100 * x
points_svg <- function(dat) {
  px <- pos(dat$x[, 1])
  py <- pos(-dat$x[, 2])
  paste(ifelse(dat$y == 0,
    sprintf('<circle class="inner" cx="%.2f" cy="%.2f" r="5"/>', px, py),
    sprintf('<path class="outer" transform="translate(%.2f %.2f)" d="M0,-6 L5.8,4.5 H-5.8 Z"/>', px, py)),
    collapse = "")
}
rings_svg <- function(dat, ids, kind) {
  paste(sprintf('<circle class="%s" cx="%.2f" cy="%.2f" r="9"/>',
                kind, pos(dat$x[ids, 1]), pos(-dat$x[ids, 2])), collapse = "")
}
model_svg <- function(model) {
  prob <- matrix(predict(model, grid), nrow = length(axis))
  lines <- contourLines(axis, axis, prob, levels = 0.5)
  curves <- vapply(lines, function(curve)
    paste0('<polyline class="line" points="',
           paste(sprintf("%.2f,%.2f", pos(curve$x), pos(-curve$y)), collapse = " "),
           '"/>'), character(1))
  p <- drop(predict(model, test$x))
  errors <- which((p >= 0.5) != test$y)
  k <- length(model$alpha)
  selected <- if (inherits(model, "IVM")) rings_svg(train, model$S_ind, "center") else ""
  message(k, " centers / ", length(errors), " errors / ", round(mean((p-test$y)^2), 4))
  sprintf(paste0('<g id="m%d" class="model" data-errors="%d" data-brier="%.4f">',
                 '%s<g class="train">%s</g><g class="test">%s</g></g>'),
          k, length(errors), mean((p - test$y)^2), paste(curves, collapse = ""),
          selected, rings_svg(test, errors, "miss"))
}
stopifnot(max(abs(train$x)) < lim, max(abs(test$x)) < lim)
html <- paste(readLines("scripts/page-template.html", warn = FALSE, encoding = "UTF-8"), collapse = "\n")
html <- sub("TRAIN_POINTS", points_svg(train), html, fixed = TRUE)
html <- sub("TEST_POINTS", points_svg(test), html, fixed = TRUE)
html <- sub("MODEL_PATHS", paste(vapply(models, model_svg, character(1)), collapse = "\n"), html, fixed = TRUE)
dir.create("docs", showWarnings = FALSE)
writeLines(enc2utf8(html), "docs/index.html", useBytes = TRUE)
