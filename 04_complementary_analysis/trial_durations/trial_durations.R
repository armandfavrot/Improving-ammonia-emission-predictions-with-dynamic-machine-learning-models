filename = sub ("^--file=", "", grep ("^--file=", commandArgs(), value = TRUE))
folder = dirname (normalizePath (filename))
project = file.path (folder, "../..")

# Use the prepared data only to identify the trials retained in the paper.
# Their time series have already been truncated at 178 h.
load (file.path (project, "02_scripts/00_data_preparation/processed_data/data.Rdata"))
pmids = unique (data$pmid)
intervals = read.csv (file.path (project, "00_data/ALFAM2_interval.csv"))
intervals = subset (intervals, pmid %in% pmids)

# As in data_preparation_1, use elapsed time since application when available.
intervals$time = ifelse (is.na(intervals$cta), intervals$ct, intervals$cta)
durations = tapply (intervals$time, intervals$pmid, max)
stopifnot (setequal(names(durations), as.character(pmids)), all(is.finite(durations)))

cutoff = 178
long = durations > cutoff
print (summary(durations))
print (sum(long))

# Put a bin boundary at the cutoff.
bin_width = 12
breaks = seq (cutoff %% bin_width, max(durations) + bin_width, by = bin_width)
distribution = hist (durations, breaks = breaks, plot = FALSE)
tail_bins = distribution$mids > cutoff
stopifnot (sum(distribution$counts[tail_bins]) == sum(long))


plot_durations = function () {

    blue = "#15638a"
    par (mar = c(3.6, 4.1, 0.8, 0.8), mgp = c(2.3, 0.6, 0), las = 1,
         tcl = -0.25, xaxs = "i", yaxs = "i", cex.axis = 0.95)

    stopifnot (max(distribution$counts) <= 250)
    plot.new ()
    plot.window (xlim = c(0, 672), ylim = c(0, 250))
    abline (h = seq(50, 250, 50), col = "grey90")
    rect (head(breaks, -1), 0, tail(breaks, -1), distribution$counts,
          col = blue, border = "white", lwd = 0.6)
    abline (v = cutoff, lty = 2, lwd = 1.4)
    text (cutoff + 8, 230, "178 h", adj = 0, font = 2)
    axis (1, at = seq(0, 672, 96))
    axis (2, at = seq(0, 250, 50))
    title (xlab = "Trial duration (h)", ylab = "Number of trials")
}


pdf (file.path (folder, "trial_durations.pdf"), width = 7.2, height = 4, useDingbats = FALSE)
plot_durations ()
dev.off ()

png (file.path (folder, "trial_durations.png"), width = 7.2, height = 4, units = "in", res = 300)
plot_durations ()
dev.off ()
