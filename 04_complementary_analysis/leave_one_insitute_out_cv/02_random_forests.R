library(randomForest)

# Run with Rscript from any directory.
filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
processed_data = file.path (folder, "../../02_scripts/00_data_preparation/processed_data")
output = Sys.getenv ("LOIO_PREVIEW", unset = folder)
n_trees = if (output == folder) 500 else 20
results = file.path (output, "results")
dir.create (results, showWarnings = FALSE)

samples = read.csv (file.path (output, "samples.csv"))
load (file.path (processed_data, "data_random_forest_statique.Rdata"))
load (file.path (processed_data, "data_random_forest_dynamique.Rdata"))
load (file.path (processed_data, "data.Rdata"))

data_static = data_random_forest_statique
data_dynamic = subset (data_random_forest_dynamique, dt == 2)
data_dynamic = data_dynamic[order(data_dynamic$ct, data_dynamic$pmid), ]
data = data[order(data$pmid, data$ct), ]

stopifnot (setequal(data$pmid, data_static$pmid), setequal(data$pmid, data_dynamic$pmid))


predict_dynamic_rf = function (model, data_test, observations) {

    # Feed back the predicted cumulative emission, starting from zero.
    predictions = setNames (rep (0, length(unique(data_test$pmid))), unique(data_test$pmid))
    data_test$e.cum_hat = NA_real_

    for (time in unique(data_test$ct)) {

        rows = which (data_test$ct == time)
        pmids = as.character (data_test$pmid[rows])

        newdata = data_test[rows, ]
        newdata$e.cum_shift = predictions[pmids]
        predictions[pmids] = predict (model, newdata = newdata)
        data_test$e.cum_hat[rows] = predictions[pmids]
    }

    # Interpolate from the 2-hour grid to the original observation times.
    observations$prediction_ecum = NA_real_

    for (pmid in unique(observations$pmid)) {

        tmp = data_test[data_test$pmid == pmid, ]
        rows = observations$pmid == pmid
        observations$prediction_ecum[rows] = approx (c(0, tmp$ct), c(0, tmp$e.cum_hat),
                                                     xout = observations$ct[rows])$y
    }

    return (observations)
}


institutes = sort (unique(samples$test_inst))
args = commandArgs (trailingOnly = TRUE)
if (length(args) > 0) {
    institutes = as.integer (args)
    stopifnot (all(institutes %in% samples$test_inst))
}

for (i in institutes) {

    print (paste ("Test institute", i))
    sample_i = subset (samples, test_inst == i)
    stopifnot (!anyDuplicated(sample_i$pmid), setequal(sample_i$pmid, data$pmid),
               setequal(sample_i$pmid[sample_i$subset == "test"], data$pmid[data$inst == i]))

    # As in the original comparison, both forests use training and validation trials.
    pmids_train = sample_i$pmid[sample_i$subset != "test"]
    pmids_test = sample_i$pmid[sample_i$subset == "test"]

    # Static rf
    set.seed (123 + i)
    data_train = subset (data_static, pmid %in% pmids_train,
                         select = -c(pmid, country, meas.tech, inst, e.rel))
    data_test = subset (data_static, pmid %in% pmids_test)

    model = randomForest (e.cum ~ ., data = data_train, ntree = n_trees,
                          mtry = 15, nodesize = 4, replace = FALSE)

    df_res = data_test[c("inst", "pmid", "ct", "e.cum")]
    df_res$prediction_ecum = predict (model, newdata = data_test)
    write.csv (df_res, file.path (results, paste0 ("static_rf_", i, ".csv")), row.names = FALSE)

    # Dynamic rf - 2. The model selection notebook gives mtry = 3 for dt = 2.
    set.seed (123 + i)
    data_train = subset (data_dynamic, pmid %in% pmids_train,
                         select = -c(pmid, country, meas.tech, inst, dt))
    data_test = subset (data_dynamic, pmid %in% pmids_test)
    observations = subset (data, pmid %in% pmids_test, select = c(inst, pmid, ct, e.cum))

    model = randomForest (e.cum ~ ., data = data_train, ntree = n_trees,
                          mtry = 3, nodesize = 5, importance = TRUE)

    df_res = predict_dynamic_rf (model, data_test, observations)
    stopifnot (all(is.finite(df_res$prediction_ecum)))
    write.csv (df_res, file.path (results, paste0 ("dynamic_rf_2_", i, ".csv")), row.names = FALSE)
}
