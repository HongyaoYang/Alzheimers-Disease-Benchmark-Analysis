# Run from the repository root. Uses the recorded hold-out leaderboard.
metrics <- read.csv("results/leaderboard_test_final.csv")
metrics <- metrics[order(metrics$AUC, decreasing = TRUE), ]
labels <- c(RandomForest = "Random forest", NaiveBayes = "Naive Bayes",
            ElasticNet = "Elastic net", Logistic = "Logistic regression")
model_names <- ifelse(metrics$Model %in% names(labels),
                      labels[metrics$Model], metrics$Model)
scores <- t(as.matrix(metrics[c("AUC", "PRC")]))
dir.create("figures", showWarnings = FALSE)
png("figures/holdout_benchmark.png", width = 1400, height = 850, res = 145)
par(mar = c(4.4, 11, 5.2, 2), family = "sans", las = 1)
palette <- c("#21688E", "#2D947A")
positions <- barplot(scores[, ncol(scores):1], beside = TRUE, horiz = TRUE,
                     names.arg = rev(model_names), col = palette, border = NA,
                     xlim = c(0, 1), axes = FALSE, xlab = "Score", cex.names = .88)
axis(1, at = seq(0, 1, .2))
title("Performance on the hold-out test split", adj = 0, line = 2.6)
legend("topright", legend = c("AUROC", "AUPRC"), fill = palette,
       bty = "n", horiz = TRUE, xpd = NA, inset = c(0, -.09), cex = .88)
values <- as.vector(scores[, ncol(scores):1])
text(values + .012, as.vector(positions), sprintf("%.3f", values),
     adj = 0, cex = .74)
dev.off()
