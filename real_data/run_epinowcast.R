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
#
# A diagnostics sidecar is written next to the samples, replacing ".csv" with
# "_diagnostics.json". It records the convergence quantities and the rule used
# to set the `converged` column, so that no fit is labelled converged without
# evidence. The Stan model cache is read from ENW_CACHE when set and otherwise
# kept under the user cache directory.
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
enw_cache <- Sys.getenv("ENW_CACHE", "")
if (!nzchar(enw_cache)) {
  enw_cache <- file.path(
    Sys.getenv("XDG_CACHE_HOME", file.path(Sys.getenv("HOME", tempdir()), ".cache")),
    "enw_stan"
  )
}
dir.create(enw_cache, recursive = TRUE, showWarnings = FALSE)
enw_set_cache(enw_cache)
fit <- epinowcast(data = pobs, fit = fit_opts, model = enw_model())

# --- Convergence diagnostics -------------------------------------------------
# Rule: converged iff max Rhat <= 1.05, min bulk ESS >= 100 and no divergent
# transition. Rhat and ESS are computed over the model parameters only: the
# generated quantities (pp_*) and lp__ are excluded. Treedepth counts are
# written to the sidecar for transparency but do not enter the flag. Every
# component is recorded so that a reader can apply a different rule.
fit_obj <- if (length(fit$fit) >= 1) fit$fit[[1]] else NULL
diag <- if (!is.null(fit_obj)) {
  tryCatch(as.data.frame(fit_obj$diagnostic_summary()), error = function(e) NULL)
} else NULL
summ <- if (!is.null(fit_obj)) {
  vars <- tryCatch(fit_obj$stan_variables(), error = function(e) NULL)
  if (!is.null(vars) && length(vars) > 0) {
    vars <- vars[!grepl("^pp_", vars) & vars != "lp__"]
    tryCatch(as.data.frame(fit_obj$summary(variables = vars)), error = function(e) NULL)
  } else {
    tryCatch(as.data.frame(fit_obj$summary()), error = function(e) NULL)
  }
} else NULL

num_divergent <- NA_integer_
num_max_treedepth <- NA_integer_
min_ebfmi <- NA_real_
if (!is.null(diag) && nrow(diag) > 0) {
  if ("num_divergent" %in% names(diag)) {
    num_divergent <- sum(diag$num_divergent, na.rm = TRUE)
  }
  if ("num_max_treedepth" %in% names(diag)) {
    num_max_treedepth <- sum(diag$num_max_treedepth, na.rm = TRUE)
  }
  if ("ebfmi" %in% names(diag)) {
    eb <- diag$ebfmi[is.finite(diag$ebfmi)]
    if (length(eb) > 0) min_ebfmi <- min(eb)
  }
}
max_rhat <- NA_real_
min_ess_bulk <- NA_real_
min_ess_tail <- NA_real_
if (!is.null(summ) && nrow(summ) > 0) {
  if ("variable" %in% names(summ)) {
    keep <- !grepl("^pp_", summ$variable) & summ$variable != "lp__"
    summ <- summ[keep, , drop = FALSE]
  }
  if ("rhat" %in% names(summ)) {
    rh <- summ$rhat[is.finite(summ$rhat)]
    if (length(rh) > 0) max_rhat <- max(rh)
  }
  if ("ess_bulk" %in% names(summ)) {
    es <- summ$ess_bulk[is.finite(summ$ess_bulk)]
    if (length(es) > 0) min_ess_bulk <- min(es)
  }
  if ("ess_tail" %in% names(summ)) {
    et <- summ$ess_tail[is.finite(summ$ess_tail)]
    if (length(et) > 0) min_ess_tail <- min(et)
  }
}

converged <- isTRUE(
  !is.na(max_rhat) && !is.na(min_ess_bulk) && !is.na(num_divergent) &&
  max_rhat <= 1.05 && min_ess_bulk >= 100 && num_divergent == 0
)

num_or_null <- function(x) if (is.na(x)) "null" else as.character(x)
fmt_or_null <- function(x) if (is.na(x)) "null" else sprintf("%.4f", x)
diag_path <- sub("\\.csv$", "_diagnostics.json", out_csv)
writeLines(
  paste0(
    "{",
    sprintf('"converged": %s, ', if (isTRUE(converged)) "true" else "false"),
    sprintf('"max_rhat": %s, ', fmt_or_null(max_rhat)),
    sprintf('"min_ess_bulk": %s, ', fmt_or_null(min_ess_bulk)),
    sprintf('"min_ess_tail": %s, ', fmt_or_null(min_ess_tail)),
    sprintf('"min_ebfmi": %s, ', fmt_or_null(min_ebfmi)),
    sprintf('"num_divergent": %s, ', num_or_null(num_divergent)),
    sprintf('"num_max_treedepth": %s, ', num_or_null(num_max_treedepth)),
    sprintf('"chains": %d, "iter_warmup": %d, "iter_sampling": %d, ', chains, iter_warmup, iter_sampling),
    '"rule": "max_rhat <= 1.05 and min_ess_bulk >= 100 and num_divergent == 0; Rhat/ESS over parameters excluding pp_* and lp__; treedepth reported separately"',
    "}"
  ),
  diag_path
)
message(sprintf(
  "diagnostics: converged=%s max_rhat=%s min_ess_bulk=%s divergent=%s maxtd=%s",
  converged, fmt_or_null(max_rhat), fmt_or_null(min_ess_bulk),
  num_or_null(num_divergent), num_or_null(num_max_treedepth)
))

samples <- as.data.table(summary(fit, type = "nowcast_samples"))
samples[, ref_index := as.integer(as.Date(reference_date) - base_date) + 1L]
out <- samples[, .(ref_index, value = sample)]
setorder(out, ref_index)
out[, draw := seq_len(.N), by = ref_index]
out[, `:=`(engine = "epinowcast", target = "nowcast", converged = converged)]
fwrite(out, out_csv)
