#!/usr/bin/env Rscript
# Fit the epinowcast model to one exported reporting triangle and write
# posterior samples of the final counts per reference date.
#
# Usage: Rscript run_epinowcast.R <in_csv> <out_csv> [chains] [iter_warmup] [iter_sampling]
#   in_csv : rows = reference dates (oldest first), cols = delays 0..D, values
#            are incremental counts. Cells with reference + delay beyond the
#            last row are treated as unobserved.
#   out_csv: long table ref_index,draw,value (value = final count for that
#            reference date). ref_index is 1-based in the input row order.
suppressPackageStartupMessages({
  library(epinowcast)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
in_csv <- args[[1]]
out_csv <- args[[2]]
chains <- if (length(args) >= 3) as.integer(args[[3]]) else 2L
iter_warmup <- if (length(args) >= 4) as.integer(args[[4]]) else 500L
iter_sampling <- if (length(args) >= 5) as.integer(args[[5]]) else 500L

m <- as.matrix(read.csv(in_csv, header = FALSE))
storage.mode(m) <- "double"
n <- nrow(m)
D <- ncol(m)

base_date <- as.Date("1900-01-01")

rows <- vector("list", n)
for (t in seq_len(n)) {
  # cumulative counts by report date, truncated at the as-of row n
  cum <- cumsum(m[t, ])
  max_d <- min(D - 1, n - t)
  if (max_d < 0) next
  d_idx <- 0:max_d
  rows[[t]] <- data.table(
    reference_date = base_date + (t - 1),
    report_date = base_date + (t - 1) + d_idx,
    confirm = cum[d_idx + 1],
    location = "x",
    age_group = "00+"
  )
}
obs <- rbindlist(rows)
obs <- obs[confirm >= 0]

pobs <- enw_preprocess_data(obs, max_delay = D - 1, timestep = "day")

fit_opts <- enw_fit_opts(
  save_warmup = FALSE,
  pp = TRUE,
  chains = chains,
  iter_warmup = iter_warmup,
  iter_sampling = iter_sampling,
  adapt_delta = 0.95,
  max_treedepth = 12,
  seed = 20261201L,
  parallel_chains = min(chains, 2L),
  show_messages = FALSE,
  show_exceptions = FALSE
)

# Reuse one compiled Stan model across sessions instead of compiling per
# call (the default cache is a per-session temporary directory).
enw_set_cache(Sys.getenv("ENW_CACHE", "D:/tmp/enw_cache"))
fit <- epinowcast(data = pobs, fit = fit_opts, model = enw_model())

samples <- as.data.table(summary(fit, type = "nowcast_samples"))
samples[, ref_index := as.integer(as.Date(reference_date) - base_date) + 1L]
out <- samples[, .(ref_index, value = sample)]
setorder(out, ref_index)
out[, draw := seq_len(.N), by = ref_index]
out[, `:=`(engine = "epinowcast", target = "nowcast", converged = TRUE)]
fwrite(out, out_csv)
