library(ggplot2)

filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
scripts = file.path (folder, "../../02_scripts")
output = Sys.getenv ("LOIO_PREVIEW", unset = folder)
preview = output != folder
results = file.path (output, "results")
samples = read.csv (file.path (output, "samples.csv"))
trials = subset (samples, subset == "test", select = c(inst, pmid, test_inst))
stopifnot (!anyDuplicated(trials$pmid), all(trials$inst == trials$test_inst))

models = c ("static_rf", "static_nn_12", "dynamic_rf_2", "rnn_9_data_a")
labels = c ("static rf", "static nn 12", "dynamic rf - 2", "rnn 9 - data a.")


final_emissions = function (x) {

    x = x[order(x$pmid, x$ct), ]
    x = x[!duplicated(x$pmid, fromLast = TRUE), c("pmid", "ct", "e.cum", "prediction_ecum")]
    stopifnot (all(is.finite(x$prediction_ecum)), all(is.finite(x$e.cum)))
    return (x)
}


# Original repeated holdout: one final prediction per trial within each test set.
original_mae = function () {

    rf = file.path (scripts, "02_random_forest/results")
    load (file.path (rf, "statique/df_res_random_forest_statique.Rdata"))
    static = df_res_random_forest_statique
    static$prediction_ecum = static$e.cum_hat

    all_mae = NULL
    for (k in 1:15) {

        load (file.path (rf, "dynamique", paste0 ("df_res_sample_", k, ".Rdata")))
        dynamic = subset (df_res, dt == 2)
        dynamic$prediction_ecum = dynamic$e.cum_hat

        # The Python notebooks number the samples from 0 to 14.
        nn = read.csv (file.path (scripts, "03_static_nn/results/02_model_comparison/df_res",
                                  paste0 ("df_res_sample_", k - 1, "_model_12.csv")))
        rnn = read.csv (file.path (scripts, "04_rnn/results/05_3_model_comparison_with_data_augmentation/df_res",
                                   paste0 ("df_res_sample_", k - 1, "_model_1.csv")))

        predictions = list (subset(static, sample == paste0("sample_", k)), nn, dynamic, rnn)
        for (j in seq_along(models)) {
            tmp = final_emissions (predictions[[j]])
            stopifnot (nrow(tmp) == 74, setequal(tmp$pmid, nn$pmid))
            all_mae = rbind (all_mae, data.frame(model = models[j], sample = k,
                                                 MAE = mean(abs(tmp$e.cum - tmp$prediction_ecum))))
        }
    }

    return (aggregate (MAE ~ model, all_mae, mean))
}


if (preview) {
    # Only show institutes with predictions from all four models.
    institutes = as.integer (commandArgs (trailingOnly = TRUE))
    stopifnot (length(institutes) > 0, all(institutes %in% trials$inst))
    trials = subset (trials, inst %in% institutes)
}

# Leave one institute out: each trial is tested once per model.
df_predictions = NULL
for (model in models) {

    for (i in sort(unique(trials$inst))) {

        file = file.path (results, paste0 (model, "_", i, ".csv"))
        if (!file.exists(file)) stop (paste ("Missing predictions:", file))

        tmp = read.csv (file)
        stopifnot (all(tmp$inst == i), setequal(tmp$pmid, trials$pmid[trials$inst == i]))
        tmp = final_emissions (tmp)
        tmp$inst = i
        tmp$model = model
        df_predictions = rbind (df_predictions, tmp)
    }
}

# Check that the four models were scored at the same time and on the same response.
stopifnot (all(table(df_predictions$pmid, df_predictions$model) == 1))
for (variable in c("ct", "e.cum")) {
    differences = tapply (df_predictions[[variable]], df_predictions$pmid, function (x) diff(range(x)))
    stopifnot (all(differences < 1e-6))
}

df_predictions$absolute_error = abs (df_predictions$e.cum - df_predictions$prediction_ecum)
df_mae = aggregate (absolute_error ~ inst + model, df_predictions, mean)
names(df_mae)[3] = "MAE"
sizes = table (trials$inst)
df_mae$n = as.integer (sizes[as.character(df_mae$inst)])

if (preview) {
    df_summary = data.frame (model = models)
} else {
    df_summary = original_mae()
    names(df_summary)[2] = "MAE_original_holdout"
}
trial_mean = aggregate (absolute_error ~ model, df_predictions, mean)
institute_mean = aggregate (MAE ~ model, df_mae, mean)
df_summary$MAE_by_trial = trial_mean$absolute_error[match(df_summary$model, trial_mean$model)]
df_summary$MAE_by_institute = institute_mean$MAE[match(df_summary$model, institute_mean$model)]

write.csv (df_predictions, file.path (results, "final_predictions.csv"), row.names = FALSE)
write.csv (df_mae, file.path (results, "mae_by_institute.csv"), row.names = FALSE)
write.csv (df_summary, file.path (results, "summary.csv"), row.names = FALSE)
print (df_summary)

df_mae$model = factor (df_mae$model, levels = models, labels = labels)
df_mae$institute = factor (df_mae$inst, levels = rev(names(sizes)),
                           labels = rev(paste0(names(sizes), " (", as.integer(sizes), ")")))

colors = c("#436480", "#bc6426", "#268467", "#8d487f")
figure = ggplot (df_mae, aes (x = institute, y = MAE, color = model, shape = model)) +
    geom_point (size = 2.6, position = position_dodge (width = 0.65)) +
    scale_color_manual (values = colors) +
    scale_y_continuous (limits = c(0, NA)) +
    coord_flip () +
    labs (y = "MAE of final cumulative emissions (kg N/ha)", x = "Held-out institute (trials)",
          color = NULL, shape = NULL) +
    theme_bw () +
    theme (legend.position = "top", panel.grid.minor = element_blank())

if (preview) {
    figure = figure + labs (title = "Preview only - reduced training",
                            subtitle = "10 epochs for the static NN, 2 for the RNN and 20 trees per forest")
}

# Keep the last complete figure if the next update reaches the time limit.
pdf_file = file.path (results, "mae_by_institute.pdf")
tmp_file = tempfile (tmpdir = results, fileext = ".pdf")
height = max(3, 1.8 + 0.4 * length(sizes))
ggsave (tmp_file, figure, device = cairo_pdf, width = 8, height = height)
stopifnot (file.rename (tmp_file, pdf_file))

if (!preview) {
    ggsave (file.path (results, "mae_by_institute.png"), figure, width = 8, height = height, dpi = 300)

    # Each institute contributes one MAE per model regardless of its trial count.
    # Overlay all observations, including those beyond the whiskers.
    boxplots = ggplot (df_mae, aes (x = as.numeric(model), y = MAE, group = model)) +
        geom_boxplot (aes (fill = model), width = 0.38, alpha = 0.35, outlier.shape = NA) +
        geom_point (aes (color = model), shape = 16, size = 2.2,
                    position = position_jitter (width = 0.13, height = 0, seed = 123)) +
        scale_color_manual (values = colors) +
        scale_fill_manual (values = colors) +
        scale_x_continuous (breaks = seq_along(labels), labels = labels, limits = c(0.5, 4.5)) +
        scale_y_continuous (limits = c(0, NA), breaks = seq(0, 25, 5),
                            expand = expansion (mult = c(0, 0.06))) +
        labs (x = NULL, y = "MAE of final cumulative emissions (kg N/ha)") +
        theme_classic (base_size = 11) +
        theme (legend.position = "none", axis.text = element_text (color = "black"),
               panel.grid.major.y = element_line (color = "grey90", linewidth = 0.3))

    ggsave (file.path (results, "mae_boxplots.pdf"), boxplots, device = cairo_pdf, width = 7.2, height = 4.5)
    ggsave (file.path (results, "mae_boxplots.png"), boxplots, width = 7.2, height = 4.5, dpi = 300)
}
