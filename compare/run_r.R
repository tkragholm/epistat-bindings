# The R side of python_r.py: runs risk_difference under each draw and
# weights_recomputed, rank_sets, prevalence_rank_sets, risk_ratio, e_value
# heterogeneity and equity on each dataset the Python side wrote,
# state_occupation and markov_test on each stay dataset, concordance and
# outcome_gap on each validation dataset, mean_difference by age and by group,
# kitagawa, within_family and negative_control on each income panel, and
# sequence_typology with its checks on each sequence dataset, and writes the result beside
# it, all as Arrow IPC streams.
#
#   Rscript compare/run_r.R DIR NAME...

library(epistat)
library(nanoarrow)

# Runs the estimator `.kind` on `.frame` with the parameters given, leaving out those
# given as NULL. `shares` may be a named vector, `pools` a list from a pool's
# name to its levels and `contrasts` one from a contrast's name to its two
# pools.
call_kind <- function(.kind, .frame, ...) {
  params <- Filter(Negate(is.null), list(...))
  if (!is.null(params$shares)) params$shares <- as.list(params$shares)
  if (!is.null(params$pools)) {
    params$pools <- unname(Map(function(name, levels) {
      list(name = name, levels = as.list(as.character(levels)))
    }, names(params$pools), params$pools))
  }
  if (!is.null(params$contrasts)) {
    params$contrasts <- unname(Map(function(name, pair) {
      list(name = name, first = pair[[1]], second = pair[[2]])
    }, names(params$contrasts), params$contrasts))
  }
  estimate(.kind, .frame, params)
}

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
      result <- call_kind("mean_difference", frame, values = "amount", ages = 18:30,
                                replicates = 200, seed = 299792,
                                quantiles = c(0.25, 0.5, 0.75),
                                cumulative = TRUE, slice = "compare:income",
                                draws = TRUE)
      write_result(result, file.path(dir, paste0(name, ".means.r.arrows")))
      result <- call_kind("mean_difference", frame, values = "amount", replicates = 200,
                                seed = 299792, by = "group",
                                slice = "compare:cells", draws = TRUE)
      write_result(result, file.path(dir, paste0(name, ".cells.r.arrows")))
      labelled <- transform(frame, family = paste0("household-", family))
      result <- call_kind("mean_difference", labelled,
                                values = c("amount_zero", "amount", "amount_positive"),
                                ages = c(25, 30), replicates = 200, seed = 299792,
                                margins = "amount", slice = "compare:margins",
                                draws = TRUE)
      write_result(result, file.path(dir, paste0(name, ".margins.r.arrows")))
      result <- call_kind("kitagawa", frame, value = "amount", by = "group",
                         replicates = 200, seed = 299792,
                         slice = "compare:kitagawa")
      write_result(result, file.path(dir, paste0(name, ".kitagawa.r.arrows")))
      result <- call_kind("within_family", frame, value = "amount",
                              terms = c("exposed", "age"), replicates = 200,
                              seed = 299792, slice = "compare:within")
      write_result(result, file.path(dir, paste0(name, ".within.r.arrows")))
      result <- call_kind("negative_control", frame, value = "amount", by = "group",
                                 stratum = "age",
                                 shares = c(a = 0.5, b = 0.3, c = 0.2),
                                 pools = list(ab = c("a", "b")),
                                 contrasts = list(ab_minus_all = c("ab", "standardised")),
                                 replicates = 200, seed = 299792,
                                 slice = "compare:negative")
      write_result(result, file.path(dir, paste0(name, ".negative.r.arrows")))
    })[["elapsed"]]
    cat(sprintf("%s: R %.2f s\n", name, seconds))
    next
  }
  if (startsWith(name, "sequences")) {
    seconds <- system.time({
      result <- call_kind("sequence_typology", frame, k = 5, distance = "dhd",
                                  replicates = 200, seed = 299792,
                                  slice = "compare:typology",
                                  stability_replicates = 20)
      write_result(result, file.path(dir, paste0(name, ".typology.r.arrows")))
      reference <- as.data.frame(read_nanoarrow(
        file.path(dir, paste0(name, ".reference.arrows"))
      ))
      # nanoarrow reads a 64-bit integer column as double; a group is integer.
      reference$reference <- as.integer(reference$reference)
      result <- call_kind("sequence_typology", reference, k = 4, distance = "dhd",
                                  replicates = 0, seed = 299792,
                                  null_replicates = 20,
                                  quality_types = 2:6,
                                  sensitivity_distance = "om",
                                  assignments = TRUE)
      write_result(result, file.path(dir, paste0(name, ".checks.r.arrows")))
    })[["elapsed"]]
    cat(sprintf("%s: R %.2f s\n", name, seconds))
    next
  }
  if (startsWith(name, "validation")) {
    classifications <- c("lookback_4", "lookback_8", "lookback_12")
    seconds <- system.time({
      result <- call_kind("concordance", frame, classifications = classifications,
                            replicates = 200, seed = 161803, by = "group",
                            slice = "compare:concordance", draws = TRUE,
                            min_sensitivity = 0.9, min_kappa = 0.8)
      write_result(result, file.path(dir, paste0(name, ".agreement.r.arrows")))
      result <- call_kind("outcome_gap", frame, classifications = classifications,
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
      slice = p$slice, time_in_state = TRUE, origin = p$origin, draws = TRUE,
      gaps = p$gaps
    )))[["elapsed"]]
    write_result(result, file.path(dir, paste0(name, ".r.arrows")))
    result <- call_kind("markov_test", frame, states = p$states[[1]],
                          transitions = list(c("other", "working"),
                                             c("working", "other"),
                                             c("studying", "working")),
                          landmarks = c(20, 22, 25), replicates = 200,
                          seed = 271828, slice = "compare:markov")
    write_result(result, file.path(dir, paste0(name, ".markov.r.arrows")))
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
    seconds <- system.time(result <- do.call(call_kind, c(list("risk_difference", 
      frame,
      ages = p$ages[[1]], replicates = p$replicates, seed = p$seed,
      cause = p$cause, level = p$level, by = p$by[[1]], draws = TRUE
    ), draws[[draw]])))[["elapsed"]]
    write_result(result, file.path(dir, paste0(name, ".", draw, ".r.arrows")))
    cat(sprintf("%s %s: R %.2f s\n", name, draw, seconds))
  }
  seconds <- system.time(result <- call_kind("weights_recomputed",
    frame,
    ages = p$ages[[1]], stratum = c("entry_cohort", "sex"),
    replicates = p$replicates, seed = p$seed, cause = p$cause,
    level = p$level, slice = "compare:weights", draws = TRUE
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".weights.r.arrows")))
  cat(sprintf("%s weights: R %.2f s\n", name, seconds))
  seconds <- system.time(result <- call_kind("rank_sets",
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
  seconds <- system.time(result <- call_kind("prevalence_rank_sets",
    people,
    value = "state", axis = "diagnosis_group",
    replicates = p$replicates, seed = p$seed, level = p$level,
    slice = "compare:prevalence", stratum = c("entry_cohort", "sex")
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".prevalence.r.arrows")))
  cat(sprintf("%s prevalence: R %.2f s\n", name, seconds))
  seconds <- system.time(result <- call_kind("risk_ratio",
    frame,
    ages = p$ages[[1]], replicates = p$replicates, seed = p$seed,
    cause = p$cause, level = p$level, by = p$by[[1]],
    slice = "compare:ratio", draws = TRUE
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".ratio.r.arrows")))
  cat(sprintf("%s ratio: R %.2f s\n", name, seconds))
  plain <- result[!vapply(result, is.list, logical(1))]
  write_result(call_kind("e_value", plain), file.path(dir, paste0(name, ".evalue.r.arrows")))
  seconds <- system.time(result <- call_kind("heterogeneity",
    frame,
    ages = p$ages[[1]], replicates = p$replicates, seed = p$seed,
    cause = p$cause, level = p$level, axis = "sex", low = "female",
    high = "male", slice = "compare:heterogeneity", draws = TRUE
  ))[["elapsed"]]
  write_result(result, file.path(dir, paste0(name, ".heterogeneity.r.arrows")))
  cat(sprintf("%s heterogeneity: R %.2f s\n", name, seconds))
  result <- call_kind("equity", frame, ages = p$ages[[1]], replicates = 200,
                   seed = 314159, axis = "sex", mix = "diagnosis_group",
                   min_level_exposed = 20, min_group_exposed = 3,
                   stratum = "entry_cohort", slice = "compare:equity")
  write_result(result, file.path(dir, paste0(name, ".equity.r.arrows")))
}
