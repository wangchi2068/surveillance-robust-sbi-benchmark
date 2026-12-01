#!/usr/bin/env Rscript
# Run the official baselinenowcast implementation on exported reporting
# triangles and write posterior samples for the final counts.
#
# Usage: Rscript run_baselinenowcast.R <in_csv> <out_csv> [draws] [scale_factor]
#   in_csv : rows = reference dates (oldest first), cols = delays 0..D.
#            Cells with reference + delay beyond the last row are treated as
#            unobserved, whatever the file contains.
#   out_csv: long table: ref_index,draw,value  (value = final count for that
#            reference date)
suppressPackageStartupMessages(library(baselinenowcast))

args <- commandArgs(trailingOnly = TRUE)
in_csv <- args[[1]]
out_csv <- args[[2]]
draws <- if (length(args) >= 3) as.integer(args[[3]]) else 1000L
scale_factor <- if (length(args) >= 4) as.numeric(args[[4]]) else 3

m <- as.matrix(read.csv(in_csv, header = FALSE))
storage.mode(m) <- "double"
n <- nrow(m)
D <- ncol(m)

# Mask the unobserved lower-right triangle.
for (i in seq_len(n)) {
  for (j in seq_len(D)) {
    if ((i - 1) + (j - 1) > (n - 1)) m[i, j] <- NA_real_
  }
}

tri <- as_reporting_triangle(m)
res <- baselinenowcast(tri, output_type = "samples", draws = draws,
                       scale_factor = scale_factor)

df <- as.data.frame(res)
# The returned frame carries reference dates; map them back to row indices.
idx <- match(as.character(df[["reference_date"]]), rownames(tri))
keep <- df[["nowcast"]] %in% c(TRUE, "TRUE")
out <- data.frame(ref_index = idx[keep], draw = df[["draw"]][keep],
                  value = df[["pred_count"]][keep])
write.csv(out, out_csv, row.names = FALSE)
