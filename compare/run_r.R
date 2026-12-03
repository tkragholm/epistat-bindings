# The R side of python_r.py: runs risk_difference under each draw and
# weights_recomputed, rank_sets, prevalence_rank_sets, risk_ratio, e_value
# and heterogeneity on each dataset the Python side wrote, state_occupation
# on each stay dataset, concordance and outcome_gap on each validation
# dataset and mean_difference by age and by group on each income panel, and
# writes the result beside it, all as Arrow IPC streams.
#
#   Rscript compare/run_r.R DIR NAME...

library(epistat)
library(nanoarrow)

# The package returns a list column as a plain list, and nanoarrow infers its
# Arrow type only from a vctrs list_of.
write_result <- function(result, path) {
  for (name in names(result)) {
    if (is.list(result[[name]])) {
      result[[name]] <- vctrs::as_list_of(result[[name]], .ptype = double())
    }
  }
  write_nanoarrow(result, path)
}

args <- commandArgs(trailingOnly = TRUE)
dir <- args[[1]]
for (name in args[-1]) {
  frame <- as.data.frame(read_nanoarrow(file.path(dir, paste0(name, ".arrows"))))
  if (startsWith(name, "income")) {
    seconds <- system.time({
      result <- mean_difference(frame, values = "amount", ages = 18:30,
                                replicates = 200, seed = 299792,
                                quantiles = c(0.25, 0.5, 0.75),
                                cumulative = TRUE, slice = "compare:income",
                                draws = TRUE)
      write_result(result, file.path(dir, paste0(name, ".means.r.arrows")))
      result <- mean_difference(frame, values = "amount", replicates = 200,
                                seed = 299792, by = "group",
                                slice = "compare:cells", draws = TRUE)
      write_result(result, file.path(dir, paste0(name, ".cells.r.arrows")))
    })[["elapsed"]]
    cat(sprintf("%s: R %.2f s\n", name, seconds))
    next
  }
  if (startsWith(name, "validation")) {
    classifications <- c("lookback_4", "lookback_8", "lookback_12")
    seconds <- system.time({
      result <- concordance(frame, classifications = classifications,
                            replicates = 200, seed = 161803, by = "group",
                            slice = "compare:concordance", draws = TRUE)
      write_result(result, file.path(dir, paste0(name, ".agreement.r.arrows")))
      result <- outcome_gap(frame, classifications = classifications,
                            replicates = 200, seed = 161803,
                            slice = "compare:gap", draws = TRUE)
      write_result(result, file.path(dir, paste0(name, ".gap.r.arrows")))
    })[["elapsed"]]
    cat(sprintf("%s: R %.2f s\n", name, seconds))
    next
  }
  if (startsWith(name, "stays_")) {
    p <- as.data.frame(read_nanoarrow(file.path(dir, paste0(name, ".params.arrows"))))
    seconds <- system.time(result <- estimate("state_occupation", frame, list(
      ages = as.list(p$ages[[1]]), states = as.list(p$states[[1]]),
      replicates = p$replicates, seed = p$seed, level = p$level,
      slice = p$slice, time_in_state = TRUE, origin = p$origin, draws = TRUE
    )))[["elapsed"]]
    write_result(result, file.path(dir, paste0(name, ".r.arrows")))
    cat(sprintf("%s: R %.2f s\n", name, seconds))
    next
  }
  p <- as.data.frame(read_nanoarrow(file.path(dir, paste0(name, ".params.arrows"))))
  draws <- list(
    shared = list(),
    per_cell = list(draw = "per_cell", slice = "compare:{axis}:outcome"),
    strata = list(draw = "per_cell", slice = "compare:{axis}:outcome",
                  stratum = c("entry_cohort", "sex"))
  )
  for (draw in names(draws)) {
    seconds <- system.time(result <- do.call(risk_difference, c(list(
      frame,
      ages = p$ages[[1]], replicates = p$replicates, seed = p$seed,
      cause = p$cause, level = p$level, by = p$by[[1]], draws = TRUE
    ), draws[[draw]])))[["elapsed"]]
    write_result(result, file.path(dir, paste0(name, ".", draw, ".r.arrows")))
    cat(sprintf("%s %s: R %.2f s\n", name, draw, seconds))
  }
  seconds <- system.time(result <- weights_recomputed(
    frame,
    ages = p$ages[[1]], stratum = c("entry_cohort", "sex"),
    replicates = p$replicates, seed = p$seed, cause = p$cause,
    level = p$level, slice = "compare:weights", draws = TRUE
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".weights.r.arrows")))
  cat(sprintf("%s weights: R %.2f s\n", name, seconds))
  seconds <- system.time(result <- rank_sets(
    frame,
    ages = p$ages[[1]], axis = "diagnosis_group",
    replicates = p$replicates, seed = p$seed, cause = p$cause,
    level = p$level, slice = "compare:ranks",
    stratum = c("entry_cohort", "sex")
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".ranks.r.arrows")))
  cat(sprintf("%s ranks: R %.2f s\n", name, seconds))
  people <- frame
  people$state <- people$time <= 7
  seconds <- system.time(result <- prevalence_rank_sets(
    people,
    value = "state", axis = "diagnosis_group",
    replicates = p$replicates, seed = p$seed, level = p$level,
    slice = "compare:prevalence", stratum = c("entry_cohort", "sex")
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".prevalence.r.arrows")))
  cat(sprintf("%s prevalence: R %.2f s\n", name, seconds))
  seconds <- system.time(result <- risk_ratio(
    frame,
    ages = p$ages[[1]], replicates = p$replicates, seed = p$seed,
    cause = p$cause, level = p$level, by = p$by[[1]],
    slice = "compare:ratio", draws = TRUE
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".ratio.r.arrows")))
  cat(sprintf("%s ratio: R %.2f s\n", name, seconds))
  plain <- result[!vapply(result, is.list, logical(1))]
  write_result(e_value(plain), file.path(dir, paste0(name, ".evalue.r.arrows")))
  seconds <- system.time(result <- heterogeneity(
    frame,
    ages = p$ages[[1]], replicates = p$replicates, seed = p$seed,
    cause = p$cause, level = p$level, axis = "sex", low = "female",
    high = "male", slice = "compare:heterogeneity", draws = TRUE
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".heterogeneity.r.arrows")))
  cat(sprintf("%s heterogeneity: R %.2f s\n", name, seconds))
}
