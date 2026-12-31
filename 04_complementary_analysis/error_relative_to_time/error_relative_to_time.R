library(dplyr)
library(ggplot2)

filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
scripts = file.path (folder, "../../02_scripts")
load (file.path (scripts, "00_data_preparation/processed_data/list_test_pmids.Rdata"))

models = c ("rnn 9 - data a.", "dynamic rf - 2")
breaks = c (0, 6, 24, 48, 96, 178)
periods = paste (head(breaks, -1), tail(breaks, -1), sep = "–")


read_rnn = function (sample_id) {

    # Python numbers the test sets from 0 to 14.
    file = paste0 ("df_res_sample_", sample_id - 1, "_model_1.csv")
    directory = "05_3_model_comparison_with_data_augmentation"
    tmp = read.csv (file.path (scripts, "04_rnn/results", directory, "df_res", file))

    # Accumulate interval predictions before assigning observations to time classes.
    tmp %>%
        arrange (pmid, ct) %>%
        mutate (prediction = cumsum(prediction_delta_ecum), .by = pmid) %>%
        select (pmid, ct, e.cum, prediction)
}


read_predictions = function (k) {

    file = paste0 ("df_res_sample_", k, ".Rdata")
    load (file.path (scripts, "02_random_forest/results/dynamique", file))

    # The forest predictions are already interpolated to the observed times.
    rf = df_res %>%
        filter (dt == 2) %>%
        arrange (pmid, ct) %>%
        select (pmid, ct, e.cum, tan.app, prediction = e.cum_hat)

    augmented = read_rnn (k)

    stopifnot (setequal(rf$pmid, list_test_pmids[[k]]), !anyDuplicated(rf[c("pmid", "ct")]),
               all(rf$tan.app > 0), all(rf$ct > 0 & rf$ct <= max(breaks)))

    predictions = list (augmented, rf)
    for (i in seq_along(predictions)) {
        tmp = predictions[[i]]
        stopifnot (nrow(tmp) == nrow(rf), all(tmp$pmid == rf$pmid),
                   all(abs(tmp$ct - rf$ct) < 1e-5), all(abs(tmp$e.cum - rf$e.cum) < 1e-5),
                   all(is.finite(tmp$prediction)))
        predictions[[i]] = data.frame (sample = k, pmid = rf$pmid, ct = rf$ct, model = models[i],
                                       tan = rf$tan.app,
                                       error = abs(tmp$prediction - rf$e.cum))
    }

    return (bind_rows (predictions))
}


observations = bind_rows (lapply (seq_along(list_test_pmids), read_predictions)) %>%
    mutate (period = cut(ct, breaks, labels = periods, right = TRUE))

# Count each trial only once in each period, even if it appears in several test sets.
sizes = observations %>% distinct (period, pmid) %>% count (period, name = "n_trials")

# Panels A and B give equal weight to all observation times within a test set.
errors = observations %>%
    summarise (mae = mean(error), mae_tan = mean(100 * error / tan),
               n_observations = n(), .by = c(sample, period, model))

# Average the 15 test-set estimates with equal weights, as in the manuscript.
df_plot = errors %>%
    summarise (mae = mean(mae), mae_tan = mean(mae_tan),
               n_observations = sum(n_observations), n_test_sets = n(), .by = c(period, model)) %>%
    left_join (sizes, by = "period") %>%
    mutate (model = factor(model, levels = models)) %>%
    arrange (period, model)

stopifnot (all(df_plot$n_test_sets == 15), all(is.finite(df_plot$mae)), all(is.finite(df_plot$mae_tan)))
write.csv (df_plot, file.path (folder, "error_relative_to_time.csv"), row.names = FALSE)


# Use the same horizontal positions for both metrics.
panels = c ("(a)  MAE (kg N/ha)",
            "(b)  MAE as a share of applied TAN (percentage points)")

df_long = bind_rows (mutate(df_plot, panel = panels[1], value = mae),
                     mutate(df_plot, panel = panels[2], value = mae_tan))

axis_labels = paste0 (sizes$period, " h\n(n = ", sizes$n_trials, ")")
names(axis_labels) = as.character (sizes$period)

figure = ggplot (df_long, aes (x = period, y = value, colour = model, shape = model)) +
    facet_wrap (~ panel, ncol = 1, scales = "free_y") +
    geom_point (size = 2.9, position = position_dodge (width = 0.45)) +
    scale_colour_manual (values = c("#15638a", "#247454")) +
    scale_shape_manual (values = c(16, 15)) +
    scale_x_discrete (labels = axis_labels) +
    scale_y_continuous (limits = c(0, NA), expand = expansion (mult = c(0, 0.09))) +
    labs (x = "Time since application (number of distinct trials)", y = NULL,
          shape = NULL, colour = NULL) +
    theme_classic (base_size = 11) +
    theme (legend.position = "bottom", legend.box.spacing = unit (3, "pt"),
           legend.margin = margin (0, 0, 0, 0),
           legend.text = element_text (size = 10.5),
           axis.title.x = element_text (margin = margin (t = 9)),
           strip.background = element_blank (),
           strip.text = element_text (hjust = 0, face = "bold", size = 10.5),
           panel.grid.major.y = element_line (colour = "grey90", linewidth = 0.3),
           panel.spacing = unit (0.7, "lines"), axis.text = element_text (colour = "black"))

ggsave (file.path (folder, "error_relative_to_time.pdf"), figure, device = cairo_pdf, width = 7.2, height = 5.3)
ggsave (file.path (folder, "error_relative_to_time.png"), figure, width = 7.2, height = 5.3, dpi = 300)
