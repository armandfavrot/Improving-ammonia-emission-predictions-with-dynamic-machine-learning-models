library(dplyr)
library(tidyr)

filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
processed_data = file.path (folder, "../../02_scripts/00_data_preparation/processed_data")
load (file.path (processed_data, "data.Rdata"))

# Start after the original reduction to 50 points. Keep short trials as well.
data = data %>%
    filter (ct <= 78) %>%
    arrange (pmid, ct)

stopifnot (n_distinct(data$pmid) == 699, !anyDuplicated(data[c("pmid", "ct")]))


# Reproduce the hourly weather interpolation in data_preparation_2.
# The last hourly value is held constant if the observed end time is fractional.
prepare_weather = function (tmp) {

    times = seq (1, max(tmp$ct) - 1e-8 + 1, by = 1)
    stopifnot (max(tmp$ct) > 20)

    data.frame (
        pmid = tmp$pmid[1],
        air_temp = approx (tmp$ct, tmp$air.temp, xout = times, rule = 2)$y,
        wind.2m = approx (tmp$ct, tmp$wind.2m, xout = times, rule = 2)$y,
        rain.rate = approx (tmp$ct, tmp$rain.rate, xout = times, rule = 2)$y,
        group = pmin (ceiling(times / 4), 6)
    )
}


# Five 4-hour windows, then one window from 20 h to the selected endpoint.
data_meteo = bind_rows (lapply (split(data, data$pmid), prepare_weather)) %>%
    summarise (air_temp = mean(air_temp), wind.2m = mean(wind.2m), rain.rate = mean(rain.rate),
               .by = c(pmid, group)) %>%
    pivot_wider (names_from = group, values_from = c(air_temp, wind.2m, rain.rate))

data_static_rf = data %>%
    filter (ct == max(ct), .by = pmid) %>%
    select (e.cum, pmid, ct, tan.app, app.rate, man.dm, man.ph, man.source,
            t.incorp, app.mthd, incorp) %>%
    left_join (data_meteo, by = "pmid", relationship = "one-to-one")

# Reuse only the three category codes from the original embedding data.
categories = read.csv (file.path (processed_data, "data_static_nn_2.csv")) %>%
    select (pmid, app.mthd, incorp, man.source)

data_static_nn = data_static_rf %>%
    select (-app.mthd, -incorp, -man.source) %>%
    left_join (categories, by = "pmid", relationship = "one-to-one")

stopifnot (nrow(data_static_rf) == 699, !anyNA(data_static_rf), !anyNA(data_static_nn))
save (data_static_rf, file = file.path (folder, "data_static_rf.Rdata"))
write.csv (data_static_nn, file.path (folder, "data_static_nn.csv"), row.names = FALSE)
