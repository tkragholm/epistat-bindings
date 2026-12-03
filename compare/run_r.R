# The R side of python_r.py: runs risk_difference under each draw on each
# dataset the Python side wrote and writes the result beside it, all as Arrow
# IPC streams.
#
#   Rscript compare/run_r.R DIR NAME...

library(epistat)
library(nanoarrow)

args <- commandArgs(trailingOnly = TRUE)
dir <- args[[1]]
for (name in args[-1]) {
  frame <- as.data.frame(read_nanoarrow(file.path(dir, paste0(name, ".arrows"))))
  p <- as.data.frame(read_nanoarrow(file.path(dir, paste0(name, ".params.arrows"))))
  draws <- list(
    shared = list(),
    per_cell = list(draw = "per_cell", slice = "compare:{axis}:outcome")
  )
  for (draw in names(draws)) {
    seconds <- system.time(result <- do.call(risk_difference, c(list(
      frame,
      ages = p$ages[[1]], replicates = p$replicates, seed = p$seed,
      cause = p$cause, level = p$level, by = p$by[[1]], draws = TRUE
    ), draws[[draw]])))[["elapsed"]]
    write_nanoarrow(result, file.path(dir, paste0(name, ".", draw, ".r.arrows")))
    cat(sprintf("%s %s: R %.2f s\n", name, draw, seconds))
  }
}
