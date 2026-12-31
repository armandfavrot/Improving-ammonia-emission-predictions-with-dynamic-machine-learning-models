library(dplyr)

filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
scripts = file.path (folder, "../../02_scripts")
processed_data = file.path (scripts, "00_data_preparation/processed_data")
results = file.path (folder, "results")
rf = file.path (scripts, "02_random_forest/results")

load (file.path (processed_data, "data.Rdata"))
load (file.path (processed_data, "list_test_pmids.Rdata"))
load (file.path (folder, "data_static_rf.Rdata"))
load (file.path (scripts, "01_ALFAM2/results/df_res_ALFAM2.Rdata"))
load (file.path (rf, "statique/df_res_random_forest_statique.Rdata"))

static_rf = read.csv (file.path (results, "static_rf.csv"))
static_rf_original = df_res_random_forest_statique %>%
    mutate (sample = as.integer(sub ("sample_", "", sample)), prediction_ecum = e.cum_hat)

# Both endpoints refer to observed times on the original prepared trajectories.
endpoints = data %>%
    filter (ct == max(ct), .by = pmid) %>%
    select (pmid, time_original = ct, observed_original = e.cum) %>%
    inner_join (select(data_static_rf, pmid, time_78h = ct, observed_78h = e.cum),
                by = "pmid", relationship = "one-to-one") %>%
    arrange (pmid)

stopifnot (nrow(endpoints) == 699, all(is.finite(endpoints$time_78h)),
           all(endpoints$time_78h <= 78), length(list_test_pmids) == 15)


read_rnn = function (k, directory, model) {

    # Python numbers the test sets from 0 to 14.
    filename = paste0 ("df_res_sample_", k - 1, "_model_", model, ".csv")
    tmp = read.csv (file.path (scripts, "04_rnn/results", directory, "df_res", filename))
    stopifnot (all(tmp$sample == k - 1), all(tmp$model == model))

    return (arrange (tmp, pmid, ct))
}


at_time = function (predictions, trials, times) {

    # Match each trial at the requested time, never at the nearest grid point.
    tmp = predictions %>%
        inner_join (data.frame(pmid = trials$pmid, target = times), by = "pmid") %>%
        filter (abs(ct - target) < 1e-5) %>%
        arrange (pmid)

    stopifnot (nrow(tmp) == nrow(trials), all(tmp$pmid == trials$pmid),
               !anyDuplicated(tmp$pmid), all(is.finite(tmp$prediction_ecum)))
    return (tmp$prediction_ecum)
}


interpolate_rnn = function (predictions, trials) {

    # Follow results.ipynb: anchor at zero and interpolate the saved 2-hour trajectory.
    profiles = split (predictions, predictions$pmid)
    curves = vector ("list", nrow(trials))
    for (i in seq_len(nrow(trials))) {

        trial = trials[i, ]
        profile = profiles[[as.character(trial$pmid)]]
        times = c(trial$time_78h, trial$time_original)
        stopifnot (nrow(profile) > 0, all(profile$dt == 2), !anyDuplicated(profile$ct))

        prediction = approx (c(0, profile$ct), c(0, profile$prediction_ecum), xout = times)
        curves[[i]] = data.frame (pmid = trial$pmid, ct = times, prediction_ecum = prediction$y)
    }

    return (distinct (bind_rows (curves)))
}


compare_predictions = function (k) {

    trials = endpoints %>% filter (pmid %in% list_test_pmids[[k]])
    stopifnot (nrow(trials) == 74, setequal(trials$pmid, list_test_pmids[[k]]))

    # Use the saved test trajectories, including the original bidirectional context.
    load (file.path (rf, "dynamique", paste0 ("df_res_sample_", k, ".Rdata")))
    dynamic_rf = df_res %>% filter (dt == 2) %>% mutate (prediction_ecum = e.cum_hat)
    alfam = df_res_ALFAM2 %>% filter (sample == k)

    rnn = read_rnn (k, "05_1_model_comparison", 9) %>%
        mutate (prediction_ecum = cumsum(prediction_delta_ecum), .by = pmid)
    rnn_2 = read_rnn (k, "05_2_model_comparison_with_interpolation", 1)
    rnn_2 = interpolate_rnn (rnn_2, trials)
    augmented = read_rnn (k, "05_3_model_comparison_with_data_augmentation", 1)

    dynamic = list ("ALFAM2" = alfam, "dynamic rf - 2" = dynamic_rf, "rnn 9" = rnn,
                    "rnn 9 - 2" = rnn_2, "rnn 9 - data a." = augmented)

    # Static models are fitted separately for the two endpoints.
    nn = read.csv (file.path (results, paste0 ("static_nn_12_", k, ".csv")))
    nn_original = read.csv (file.path (scripts, "03_static_nn/results/02_model_comparison/df_res",
                                       paste0 ("df_res_sample_", k - 1, "_model_12.csv")))

    stopifnot (all(nn$sample == k), all(nn_original$sample == k - 1),
               setequal(nn$pmid, trials$pmid), setequal(nn_original$pmid, trials$pmid))

    predictions_78h = c (dynamic, list ("static rf" = filter (static_rf, sample == k),
                                      "static nn 12" = nn))
    predictions_original = c (dynamic, list ("static rf" = filter (static_rf_original, sample == k),
                                           "static nn 12" = nn_original))

    comparisons = list()
    for (model in names(predictions_78h)) {
        tmp = trials
        tmp$sample = k
        tmp$model = model
        tmp$prediction_78h = at_time (predictions_78h[[model]], trials, trials$time_78h)
        tmp$prediction_original = at_time (predictions_original[[model]], trials, trials$time_original)
        comparisons[[model]] = tmp
    }

    return (bind_rows (comparisons))
}


# Compute the paired change in MAE within each test set, then average the 15 changes.
predictions = bind_rows (lapply (seq_along(list_test_pmids), compare_predictions)) %>%
    mutate (error_78h = abs(observed_78h - prediction_78h),
            error_original = abs(observed_original - prediction_original))

stopifnot (nrow(predictions) == 15 * 74 * 7, !anyDuplicated(predictions[c("sample", "pmid", "model")]))

# Use the same definitions as Table A8, including prediction-based R squared.
metrics = function (observed, predicted) {

    residuals = predicted - observed
    data.frame (MAE = mean(abs(residuals)), MSE = mean(residuals^2),
                RMSE = sqrt(mean(residuals^2)), Pearsons_r = cor(observed, predicted),
                R2 = 1 - sum(residuals^2) / sum((observed - mean(observed))^2),
                MBE = mean(residuals))
}


by_sample = predictions %>%
    summarise (metrics(observed_78h, prediction_78h),
               MAE_original = mean(error_original),
               n_trials = n(), .by = c(model, sample)) %>%
    rename (MAE_78h = MAE) %>%
    mutate (difference = MAE_78h - MAE_original)

stopifnot (all(by_sample$n_trials == 74), all(is.finite(by_sample$MAE_78h)),
           all(is.finite(by_sample$MAE_original)))

df_summary = by_sample %>%
    summarise (across (c(MAE_78h, MAE_original, difference, MSE, RMSE, Pearsons_r, R2, MBE), mean),
               .by = model) %>%
    arrange (MAE_78h)

write.csv (predictions, file.path (results, "predictions.csv"), row.names = FALSE)
write.csv (by_sample, file.path (results, "metrics_by_sample.csv"), row.names = FALSE)
write.csv (df_summary, file.path (results, "summary.csv"), row.names = FALSE)
print (df_summary)
