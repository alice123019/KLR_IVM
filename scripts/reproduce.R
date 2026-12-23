# Run from the KLR_IVM repository root.
library(KLR.IVM)
if (packageVersion("KLR.IVM") < "0.2.0") stop("Install the revised package first.")
if (!requireNamespace("e1071", quietly = TRUE)) stop("Install e1071 before running.")
source("scripts/simulate.R")
shapes <- c("Clouds", "Moons", "Rings")
seeds <- 615:624
results <- do.call(rbind, lapply(shapes, function(shape) {
  do.call(rbind, lapply(seeds, function(s) trial(shape, s)))
}))
stopifnot(nrow(results) == length(shapes) * length(seeds) * 4,
          all(table(results$shape, results$seed, results$model) == 1L),
          all(results$error_rate >= 0 & results$error_rate <= 1))
summary_table <- do.call(rbind, lapply(shapes, function(shape) {
  do.call(rbind, lapply(unique(results$model), function(model) {
    v <- results$error_rate[results$shape == shape & results$model == model]
    data.frame(shape, model, mean_error = mean(v), sd_error = sd(v))
  }))
}))
dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
write.csv(results, "results/trials.csv", row.names = FALSE)
write.csv(summary_table, "results/summary.csv", row.names = FALSE)
print(summary_table, row.names = FALSE, digits = 4)
source("scripts/plot.R")
plot_comparison(results, "figures/test-error.png")
