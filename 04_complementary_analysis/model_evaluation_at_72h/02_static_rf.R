library(randomForest)

filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
processed_data = file.path (folder, "../../02_scripts/00_data_preparation/processed_data")
results = file.path (folder, "results")
dir.create (results, showWarnings = FALSE)

load (file.path (folder, "data_static_rf.Rdata"))
load (file.path (processed_data, "list_test_pmids.Rdata"))

set.seed (123)
df_res = NULL

for (k in seq_along(list_test_pmids)) {

    print (paste ("Static rf - sample", k))
    pmids_test = list_test_pmids[[k]]

    # The original static forest was fitted on all non-test trials.
    data_train = subset (data_static_rf, !pmid %in% pmids_test, select = -pmid)
    data_test = subset (data_static_rf, pmid %in% pmids_test)
    stopifnot (setequal(data_test$pmid, pmids_test), nrow(data_test) == 74)

    # Keep the effective sampling settings of the randomForest notebook.
    model = randomForest (e.cum ~ ., data = data_train, ntree = 500,
                          mtry = 15, nodesize = 4, replace = FALSE)

    tmp = data_test[c("pmid", "ct", "e.cum")]
    tmp$sample = k
    tmp$prediction_ecum = predict (model, newdata = data_test)
    stopifnot (all(is.finite(tmp$prediction_ecum)))
    df_res = rbind (df_res, tmp)
}

write.csv (df_res, file.path (results, "static_rf.csv"), row.names = FALSE)
