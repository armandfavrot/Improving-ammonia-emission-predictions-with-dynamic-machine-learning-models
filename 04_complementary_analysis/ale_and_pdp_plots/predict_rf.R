library(randomForest)

# Run from the ale_and_pdp_plots directory.
load ("../../02_scripts/00_data_preparation/processed_data/data_random_forest_dynamique.Rdata")
model = readRDS ("../../02_scripts/02_random_forest/results/dynamic_random_forest_model.rds")

data_rf = subset (data_random_forest_dynamique, dt == 2)
data_rf = data_rf[order(data_rf$ct, data_rf$pmid), ]
profiles = split (data_rf, data_rf$ct)

files = commandArgs (trailingOnly = TRUE)
trials = read.csv (files[1])
stopifnot (setequal(trials$pmid, data_rf$pmid))

# Use the same category codes as in data_rnn_3.csv.
trials$app.mthd = factor (c("bc", "bsth", "os", "ts", "cs")[trials$app.mthd + 1])
trials$incorp = factor (c("none", "shallow", "deep")[trials$incorp + 1])
trials$man.source = factor (c("pig", "cat")[trials$man.source + 1])

# A short rain event could disappear when the profile is interpolated.
rain_max = tapply (data_rf$rain.rate, data_rf$pmid, max)
wet_trials = trials$pmid[trials$variable == "rain.rate"]
stopifnot (all(rain_max[as.character(wet_trials)] > 0))

# Predict all active trials together at each time step.
prediction = rep (0, nrow(trials))
final_prediction = rep (NA_real_, nrow(trials))

for (profile in profiles) {

    ct = profile$ct[1]
    active = which (trials$end_time > ct - 2)
    if (length(active) == 0) next

    rows = match (trials$pmid[active], profile$pmid)
    stopifnot (!anyNA(rows))

    newdata = trials[active, c("tan.app", "app.mthd", "app.rate", "man.dm", "man.ph",
                               "man.source", "incorp", "t.incorp")]
    newdata$ct = ct
    newdata$air.temp = profile$air.temp[rows] + trials$temp_shift[active]
    newdata$wind.2m = profile$wind.2m[rows] * trials$wind_factor[active]
    newdata$rain.rate = profile$rain.rate[rows] * trials$rain_factor[active]
    newdata$e.cum_shift = prediction[active]

    prediction[active] = predict (model, newdata = newdata)

    # Interpolate the predicted cumulative emission at the last observed time.
    last = trials$end_time[active] <= ct
    weight = (trials$end_time[active[last]] - (ct - 2)) / 2
    final_prediction[active[last]] = (1 - weight) * newdata$e.cum_shift[last] +
                                     weight * prediction[active[last]]
}

stopifnot (all(is.finite(final_prediction)))
write.csv (data.frame(id = trials$id, dynamic_rf_2 = final_prediction),
           files[2], row.names = FALSE)
