library(dplyr)
library(ggplot2)

filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
original = file.path (folder, "../../02_scripts/04_rnn/results/04_hidden_size_choice/df_res")
results = file.path (folder, "results")


# Read only the original grid and the 30 completed runs of the extension.
samples = 0:14
sizes = c (16, 64, 128, 256, 512, 1024)
files_original = file.path (original, paste0 ("df_res_sample_", samples, ".csv"))
files_1024 = file.path (results, paste0 ("rnn_", rep(7:8, each = 15), "_sample_", samples, ".csv"))

missing_files = c (files_original, files_1024)
missing_files = missing_files[!file.exists(missing_files)]
if (length(missing_files) > 0) {
    stop (paste ("Missing results:", paste (basename(missing_files), collapse = ", ")))
}

df_original = bind_rows (lapply (files_original, read.csv))
df_1024 = bind_rows (lapply (files_1024, read.csv))

stopifnot (nrow(df_original) == 150, nrow(df_1024) == 30, all(df_1024$hidden_size == 1024),
           all(df_1024$best_epoch %in% 1:2000), all(df_original$hidden_size < 1024))

# The model column of the grid is a configuration index, not the RNN number in Table A6.
df_res = bind_rows (df_original, df_1024) %>%
    mutate (with_embeddings = as.logical(with_embeddings),
            architecture = ifelse(with_embeddings, "rnn 7", "rnn 8")) %>%
    arrange (architecture, hidden_size, sample)

stopifnot (!anyNA(df_res$with_embeddings), setequal(df_res$sample, samples),
           setequal(df_res$hidden_size, sizes), all(is.finite(df_res$min_mae_eval)),
           all(df_res$min_mae_eval >= 0), all(table(df_res$architecture, df_res$hidden_size, df_res$sample) == 1))


# Average the 15 minimum validation MAEs for each architecture and hidden size.
df_summary = df_res %>%
    summarise (mean_mae = mean(min_mae_eval), median_mae = median(min_mae_eval),
               n_validation_sets = n(), mean_minutes = mean(running_time),
               .by = c(architecture, hidden_size)) %>%
    arrange (architecture, hidden_size)

# Use the same validation split on both sides of the comparison.
df_paired = df_res %>%
    filter (hidden_size %in% c(512, 1024)) %>%
    summarise (mae_512 = min_mae_eval[hidden_size == 512],
               mae_1024 = min_mae_eval[hidden_size == 1024],
               best_epoch_1024 = best_epoch[hidden_size == 1024],
               .by = c(architecture, sample)) %>%
    mutate (difference = mae_1024 - mae_512)

df_comparison = df_paired %>%
    summarise (mean_mae_512 = mean(mae_512), mean_mae_1024 = mean(mae_1024),
               mean_difference = mean(difference), n_better_1024 = sum(difference < 0),
               .by = architecture)

write.csv (df_res, file.path (results, "all_hidden_sizes.csv"), row.names = FALSE)
write.csv (df_summary, file.path (results, "summary.csv"), row.names = FALSE)
write.csv (df_paired, file.path (results, "paired_differences.csv"), row.names = FALSE)
write.csv (df_comparison, file.path (results, "comparison_512_1024.csv"), row.names = FALSE)
print (df_summary)
print (df_comparison)


# Figure A1: the median is the central line, the mean is the selection criterion.
df_plot = df_res %>%
    mutate (panel = ifelse(with_embeddings, "rnn 7 (with embeddings)", "rnn 8 (without embeddings)"))

figure_choice_of_h = ggplot (df_plot, aes (x = factor(hidden_size), y = min_mae_eval)) +
    geom_boxplot (width = 0.6, fill = "#c8dfec", outlier.size = 1.4) +
    stat_summary (fun = mean, geom = "point", shape = 18, size = 3, colour = "black") +
    facet_wrap (~ panel, nrow = 1) +
    labs (x = "Hidden size", y = "Minimum validation MAE (kg N/ha)") +
    theme_bw (base_size = 11) +
    theme (panel.grid.minor = element_blank (), panel.grid.major.x = element_blank (),
           axis.text = element_text (colour = "black"),
           axis.title.x = element_text (margin = margin (t = 8)))

ggsave (file.path (results, "figure_choice_of_h.pdf"), figure_choice_of_h,
        device = cairo_pdf, width = 8, height = 4)
ggsave (file.path (results, "figure_choice_of_h.png"), figure_choice_of_h,
        width = 8, height = 4, dpi = 300)
