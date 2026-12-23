plot_comparison <- function(results, path) {
  if (requireNamespace("ragg", quietly = TRUE)) {
    ragg::agg_png(path, width = 1800, height = 1260, res = 160)
  } else {
    png(path, width = 1800, height = 1260, res = 160)
  }
  on.exit(dev.off())
  ink <- "#132E42"
  muted <- "#486070"
  blue <- "#12668A"
  orange <- "#B34C19"
  par(mar = rep(0, 4), family = "sans", xaxs = "i", yaxs = "i", fg = ink)
  plot.new()
  plot.window(c(0, 15), c(0, 10.5))
  label <- function(x, y, s, size = 1, bold = FALSE, color = ink, align = 0)
    text(x, y, s, col = color, cex = size, font = if (bold) 2 else 1,
         adj = c(align, 0.5))
  label(0.48, 9.95, "When does a nonlinear boundary help?", 1.68, TRUE)
  label(0.50, 9.37, "Test error across 10 independent draws per shape. Each model sees the same split within a draw.", 1, color = muted)
  scale_x <- function(p) 4.52 + 15.30 * p
  ticks <- seq(0, 0.5, 0.1)
  label(0.50, 8.68, "TRAINING DATA", 0.83, TRUE, muted)
  label(2.67, 8.68, "MODEL", 0.83, TRUE, muted)
  label(14.40, 8.68, "MEAN", 0.83, TRUE, muted, 1)
  label(scale_x(ticks), 8.68, sprintf("%.0f%%", ticks * 100), 0.91, color = muted, align = 0.5)
  for (i in 1:3) {
    shape <- c("Clouds", "Moons", "Rings")[i]
    y0 <- 7.21 - (i - 1) * 2.49
    segments(0.48, y0 + 1.23, 14.43, y0 + 1.23, col = "#C5D5DD", lwd = 1.25)
    segments(scale_x(ticks), y0 - 1.03, scale_x(ticks), y0 + 1.03, col = "#DDE6EA", lwd = 1.2)
    set.seed(615)
    demo <- simulate_xy(shape, 64)
    xy <- sweep(demo$x, 2L, apply(demo$x, 2L, function(v) mean(range(v))))
    xy <- xy / max(abs(xy)) * 0.81
    points(xy[, 1] + 1.35, xy[, 2] + y0 + 0.18, pch = ifelse(demo$y == 0, 16, 17),
           col = ifelse(demo$y == 0, blue, orange), cex = 0.59)
    label(1.35, y0 - 0.88, shape, 1.00, TRUE, align = 0.5)
    for (j in 1:4) {
      model <- c("Logistic", "SVM", "KLR", "IVM")[j]
      col <- c("#516B7B", "#736598", blue, orange)[j]
      v <- results$error_rate[results$shape == shape & results$model == model]
      y <- y0 + (2.5 - j) * 0.54
      label(2.67, y, model, 0.97, j > 2, col)
      points(scale_x(v), y + seq(-0.108, 0.108, length.out = length(v)), pch = 16,
             col = adjustcolor(col, 0.42), cex = 0.72)
      points(scale_x(mean(v)), y, pch = 23, bg = col, col = "white", cex = 1.48, lwd = 1.05)
      label(14.40, y, sprintf("%.2f%%", 100 * mean(v)), 1, TRUE, col, 1)
    }
  }
  segments(0.48, 0.97, 14.43, 0.97, col = "#C5D5DD")
  points(c(0.65, 3.24), c(0.52, 0.52), pch = c(16, 18), col = c("#95A9B6", ink), cex = c(0.8, 1.3))
  label(0.89, 0.52, "One draw", 0.95, color = muted)
  label(3.50, 0.52, "Mean", 0.95, color = muted)
  label(14.4, 0.52, "64 training and 400 test observations per draw    /    Lower is better", 0.93, color = muted, align = 1)
}
