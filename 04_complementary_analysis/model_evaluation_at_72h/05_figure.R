filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
results = file.path (folder, "results")

by_sample = read.csv (file.path (results, "metrics_by_sample.csv"))
df_summary = read.csv (file.path (results, "summary.csv"))
df_summary = df_summary[order(df_summary$MAE_78h), ]

# Keep the same trials and test sets for the two endpoints.
stopifnot (nrow(df_summary) == 7, !anyDuplicated(df_summary$model),
           setequal(by_sample$model, df_summary$model), setequal(by_sample$sample, 1:15),
           all(table(by_sample$model, by_sample$sample) == 1), all(by_sample$n_trials == 74),
           all(abs(by_sample$difference - (by_sample$MAE_78h - by_sample$MAE_original)) < 1e-8))

for (metric in c("MAE_78h", "MAE_original", "difference")) {
    averages = tapply (by_sample[[metric]], by_sample$model, mean)
    stopifnot (all(abs(averages[df_summary$model] - df_summary[[metric]]) < 1e-8))
}


plot_mae = function () {

    blue = "#15638a"
    orange = "#b64b24"
    rows = rev (seq_len(nrow(df_summary)))
    par (las = 1, mgp = c(2.1, 0.6, 0), tcl = -0.25, yaxs = "i", xaxs = "i",
         cex.axis = 0.9, cex.lab = 0.95)

    par (mar = c(5.55, 7.5, 0.6, 1.2))
    plot.new ()
    plot.window (xlim = c(4, 6), ylim = c(0.5, 7.5))
    abline (h = 1:7, col = "grey90")
    axis (2, at = rows, labels = df_summary$model, tick = FALSE)
    axis (1, at = seq(4, 6, 0.5))
    title (xlab = "MAE (kg N/ha)")

    segments (df_summary$MAE_78h, rows, df_summary$MAE_original, rows, col = "grey60", lwd = 1.5)
    points (df_summary$MAE_78h, rows, pch = 16, col = blue, cex = 1.2)
    points (df_summary$MAE_original, rows, pch = 15, col = orange, cex = 1.1)
    text (df_summary$MAE_78h, rows, sprintf("%.2f", df_summary$MAE_78h),
          pos = 2, col = blue, cex = 0.85)
    text (df_summary$MAE_original, rows, sprintf("%.2f", df_summary$MAE_original),
          pos = 4, col = orange, cex = 0.85)

    legend (mean(par("usr")[1:2]), grconvertY(0.045, "ndc"), xjust = 0.5, yjust = 0.5,
            xpd = NA, horiz = TRUE, bty = "n", legend = c("~72 h", "Original endpoint"),
            col = c(blue, orange), pch = c(16, 15), cex = 0.95, x.intersp = 0.7,
            text.width = NA)
}


cairo_pdf (file.path (results, "mae_comparison.pdf"), width = 6.4, height = 4.8)
plot_mae ()
dev.off ()

png (file.path (results, "mae_comparison.png"), width = 6.4, height = 4.8, units = "in", res = 300)
plot_mae ()
dev.off ()
