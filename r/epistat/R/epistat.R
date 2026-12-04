#' Read and check a study specification
#'
#' @param source A path to the specification's TOML file, or its text.
#' @param arm Optional name of an arm: return the study's specification with
#'   the arm's keys changed.
#' @return The checked specification as a nested list.
#' @details A specification that is not valid raises an error of class
#'   `epistat_spec_error` whose message starts with the dotted path of the
#'   key, such as `exposure.window.start_age`.
#' @export
read_spec <- function(source, arm = NULL) {
  result <- raise_if_refused(spec_json(spec_text(source), arm))
  jsonlite::fromJSON(result$value, simplifyVector = FALSE)
}

#' List the calls a study specification implies
#'
#' Each call is a list with the `estimand` it belongs to, its `kind`, the
#' `outcome` whose frame it reads, the outcome's `label` in its reporting
#' set, the `reporting_age` to which the frame's cohorts are observed in full
#' (`NULL` for every cohort), the subgroup `axis` of a call per axis, the
#' `columns` the frame must have, its `params`, whether it `runs` in this
#' version, and a `note`. The parameters come from the specification: ages
#' from the outcome's `reported_at`, replicates, seed and level from
#' `[inference]`, and a `slice` that names the call's seeds.
#'
#' @param source A path to the specification's TOML file, or its text.
#' @param arm Optional name of an arm: plan the estimands it runs, on the
#'   arm's specification.
#' @return A list with one entry per call, in the order of the estimands'
#'   names. Run a call with `estimate(call$kind, frame, call$params)`.
#' @export
plan <- function(source, arm = NULL) {
  result <- raise_if_refused(plan_json(spec_text(source), arm))
  jsonlite::fromJSON(result$value, simplifyVector = FALSE)
}

spec_text <- function(source) {
  stopifnot(is.character(source), length(source) == 1L)
  if (!grepl("\n", source, fixed = TRUE) && file.exists(source)) {
    paste(readLines(source, encoding = "UTF-8", warn = FALSE), collapse = "\n")
  } else {
    source
  }
}

#' Run one coarse call
#'
#' @param kind The call, named as the estimand kind of the specification,
#'   such as `"risk_difference"`.
#' @param frame A data frame, or anything
#'   [nanoarrow::as_nanoarrow_array_stream()] accepts.
#' @param params A named list of the call's parameters. A value of length
#'   one is a single value; a list is an array.
#' @return A data frame. Undefined values are `NA`.
#' @details A frame or parameter the call refuses raises an error of class
#'   `epistat_input_error`, and a call this version does not run one of class
#'   `epistat_unsupported_error`. Both inherit from `epistat_error`.
#' @export
estimate <- function(kind, frame, params) {
  stream <- nanoarrow::as_nanoarrow_array_stream(frame)
  out <- nanoarrow::nanoarrow_allocate_array_stream()
  raise_if_refused(estimate_stream(kind, stream, toml(params), out))
  convert_result(out)
}

#' Agreement of classifications with a reference
#'
#' The 2 x 2 table of each classification against the reference, with
#' sensitivity, specificity, the predictive values and Cohen's kappa, for all
#' rows and for each group of `by`, with a pairs cluster bootstrap.
#'
#' The frame has one row per person: `reference` (logical), each of
#' `classifications` (logical), `family` (the bootstrap's cluster, a code)
#' and, with `by`, a grouping column whose `NA` puts a row in no group. Each
#' slice, all rows and then each group, is its own bootstrap over its own
#' clusters, and a slice without a reference case gives no row.
#'
#' @param frame A data frame.
#' @param classifications The columns compared with `reference`.
#' @param replicates Bootstrap replicates, 0 for none.
#' @param seed Root seed of the draws.
#' @param level Coverage of the intervals.
#' @param by Optional grouping column.
#' @param slice Optional: name the seeds by this slice of `seed`. All rows
#'   take `"{slice}:overall"` and a group `"{slice}:{level}"`.
#' @param draws Also return the defined replicates in `sensitivity_draws` and
#'   `kappa_draws`.
#' @param min_sensitivity Optional: the least sensitivity of an adequate
#'   classification, from 0 to 1.
#' @param min_kappa Optional: the least kappa of an adequate classification,
#'   from -1 to 1.
#' @return A data frame with one row per slice and classification: `level`
#'   (`"overall"` for all rows), `classification`, the cells
#'   `true_positives`, `false_negatives`, `false_positives` and
#'   `true_negatives`, `sensitivity`, `specificity`,
#'   `positive_predictive_value`, `negative_predictive_value` and `kappa`,
#'   each `NA` where undefined, and the percentile intervals of the
#'   sensitivity and kappa in `_lower` and `_upper` columns. With
#'   `min_sensitivity` or `min_kappa`, `adequate` follows: whether the
#'   sensitivity and kappa are at least those thresholds, `FALSE` where a
#'   measure checked is `NA`.
#' @examples
#' people <- data.frame(
#'   reference = rep(c(TRUE, TRUE, FALSE), 10),
#'   short = rep(c(TRUE, FALSE, FALSE), 10),
#'   family = 0:29 %/% 2
#' )
#' concordance(people, classifications = "short", replicates = 50, seed = 1)
#' @export
concordance <- function(frame, classifications, replicates, seed,
                        level = 0.95, by = NULL, slice = NULL,
                        draws = FALSE, min_sensitivity = NULL,
                        min_kappa = NULL) {
  params <- list(
    classifications = as.list(as.character(classifications)),
    replicates = replicates,
    seed = seed,
    level = level,
    draws = draws
  )
  if (!is.null(by)) params$by <- by
  if (!is.null(slice)) params$slice <- slice
  if (!is.null(min_sensitivity)) params$min_sensitivity <- min_sensitivity
  if (!is.null(min_kappa)) params$min_kappa <- min_kappa
  estimate("concordance", frame, params)
}

#' Weighted mean and quantile differences between the arms, by cell and age
#'
#' For each value, cell and age, the weighted mean among the exposed minus
#' that among the comparators, and the same for each quantile, with the
#' fractional random weight cluster bootstrap; with `cumulative`, also the
#' mean differences summed over the ages at which both arms have a mean.
#'
#' The frame has one row per person, or per person and age: each of
#' `values` (double, integer or logical, `NA` where not observed), `age`
#' (with `ages`), `weight` (optional, 1 when absent), `exposed`, `family`
#' (the bootstrap's cluster: a code from 0, or a label) and the `by` and
#' `stratum` columns. A cell is the whole frame or a level of a `by` column,
#' formed as in [risk_difference()]. The rows of a cell at one of `ages` form
#' its window, or all its rows without `ages`. Every cell and statistic reads the
#' same replicate weights, and a row whose value is not observed still has
#' its cluster drawn.
#'
#' @param frame A data frame.
#' @param values The value columns.
#' @param ages The ages, each a window of each cell; none for one window per
#'   cell.
#' @param replicates Bootstrap replicates, 0 for none.
#' @param seed Root seed of the draws.
#' @param level Coverage of the intervals.
#' @param quantiles Probabilities of the quantiles compared.
#' @param cumulative Also sum the mean differences over the ages.
#' @param by Subgroup axes, each a column.
#' @param overall Include the whole frame as a cell.
#' @param stratum Stratum columns of a standardised comparison.
#' @param slice Optional: seed the draws with this slice of `seed`.
#' @param draws Also return the defined draws in `draws`.
#' @param margins Optional: the amount `y` whose mean difference is split
#'   into its parts. Its columns `y_zero` (1 where `y` is 0 or less, else 0)
#'   and `y_positive` (`y` where above 0, else `NA`) are among `values`.
#' @return A data frame with, per value, cell and age at which both arms
#'   have an observed value, a row for the mean and one per quantile, and
#'   with `cumulative` a row per cell for the sum: `axis` and `level`
#'   (`"overall"` for the whole frame), `value`, `statistic` (`"mean"`,
#'   `"quantile"` or `"cumulative_mean"`), `probability`, `age`, `n_exposed`,
#'   `n_comparator`, `exposed` and `comparator` (each arm's statistic),
#'   `estimate`, `lower`, `upper`, `replicates` (the defined draws) and `ages`
#'   (the ages a sum covers). With `margins`, rows with `value` `y` and
#'   `statistic` `"extensive"` (the difference in the share with any times
#'   the comparators' mean among those with some) and `"intensive"` (the
#'   exposed share with any times the difference in that mean), whose
#'   intervals are those of the mean difference each scales, times the
#'   factor.
#' @examples
#' panel <- data.frame(
#'   pay = c(10, 12, 9, 15, 11, 14, 8, 13),
#'   age = rep(c(20, 21), each = 4),
#'   exposed = rep(c(TRUE, FALSE), 4),
#'   family = rep(0:3, 2)
#' )
#' mean_difference(panel, values = "pay", ages = c(20, 21), replicates = 50,
#'                 seed = 1, cumulative = TRUE)
#' @export
mean_difference <- function(frame, values, ages = numeric(), replicates,
                            seed, level = 0.95, quantiles = numeric(),
                            cumulative = FALSE, by = character(),
                            overall = TRUE, stratum = character(),
                            slice = NULL, draws = FALSE, margins = NULL) {
  params <- list(
    values = as.list(as.character(values)),
    ages = as.list(as.double(ages)),
    replicates = replicates,
    seed = seed,
    level = level,
    quantiles = as.list(as.double(quantiles)),
    cumulative = cumulative,
    by = as.list(as.character(by)),
    overall = overall,
    stratum = as.list(as.character(stratum)),
    draws = draws
  )
  if (!is.null(slice)) params$slice <- slice
  if (!is.null(margins)) params$margins <- margins
  estimate("mean_difference", frame, params)
}

#' The effect at each level of an axis, at its own and a reference mix
#'
#' For each level of `axis` the comparators are weighted to the level's
#' exposed within each stratum, and the weighted Aalen-Johansen incidences
#' of `cause` give the risk difference and ratio at each age. Within the
#' groups of `mix` the same estimator gives the group differences, and with
#' the shares of the level's exposed in each group the effect at the
#' level's own mix and at the reference level's. The gap to the reference
#' splits into a case-mix part and a part within groups. A level with fewer
#' than `min_level_exposed` exposed or comparators has its own difference
#' and ratio only, and a group with fewer than `min_group_exposed` exposed
#' in a standardised level is pooled. Every estimate comes from one shared
#' draw of fractional random cluster weights over `family`.
#'
#' The share of people in a status at one age is the same call on a frame
#' with that age as `time` and `event` 1 where the status holds.
#'
#' The frame has one row per person: `time`, `event` (0 censored),
#' `exposed`, `family`, the `axis` and `mix` columns (`NA` is no level or
#' group) and the `stratum` columns.
#'
#' @inheritParams risk_difference
#' @param axis The column of the levels.
#' @param mix The column of the groups.
#' @param min_level_exposed,min_group_exposed The thresholds of
#'   standardisation and pooling.
#' @param reference The reference level; the first level with an exposed
#'   person when `NULL`.
#' @param stratum The columns of the strata the comparators are weighted
#'   within.
#' @return A data frame with one row per level and age, the reference
#'   first: `level`, `reference`, `age`, `status` (`"reference"`,
#'   `"standardised"`, `"level_too_small"` or `"reference_too_small"`), the
#'   counts, the arm incidences `exposed` and `comparator`, `mix_groups`,
#'   and each estimate with `_lower` and `_upper`: `difference`,
#'   `risk_ratio`, `own_mix_difference`, `standardised_difference`,
#'   `standardised_risk_ratio`, `gap`, `case_mix`, `within_group`,
#'   `case_mix_share`, `ratio_to_reference` and
#'   `standardised_ratio_to_reference`; then `replicates`.
#' @examples
#' set.seed(1)
#' n <- 120
#' people <- data.frame(
#'   time = runif(n, 1, 6),
#'   event = rbinom(n, 1, 0.7),
#'   exposed = rep(c(TRUE, FALSE, FALSE), n / 3),
#'   family = seq_len(n) - 1L,
#'   region = rep(c("east", "west"), each = n / 2),
#'   condition = rep(c("heart", "lung"), n / 2)
#' )
#' equity(people, ages = 4, replicates = 20, seed = 1, axis = "region",
#'        mix = "condition", min_level_exposed = 5, min_group_exposed = 2)
#' @export
equity <- function(frame, ages, replicates, seed, axis, mix,
                   min_level_exposed, min_group_exposed, reference = NULL,
                   cause = 1L, level = 0.95, stratum = character(),
                   slice = NULL) {
  params <- list(
    ages = as.list(as.double(ages)),
    cause = as.integer(cause),
    replicates = replicates,
    seed = seed,
    level = level,
    axis = axis,
    mix = mix,
    min_level_exposed = as.integer(min_level_exposed),
    min_group_exposed = as.integer(min_group_exposed),
    stratum = as.list(as.character(stratum))
  )
  if (!is.null(reference)) params$reference <- reference
  if (!is.null(slice)) params$slice <- slice
  estimate("equity", frame, params)
}

#' Whether the effect differs between two levels of an axis
#'
#' The difference of two levels' risk differences, low minus high, and the
#' ratio of their risk ratios, low over high, at each age. The levels' arms
#' are those of [risk_ratio()] under the shared draw, and each replicate's
#' contrasts are formed from that replicate's four incidences.
#'
#' @inheritParams risk_difference
#' @param axis The column whose levels are compared.
#' @param low The level whose effect comes first.
#' @param high The level it is compared with.
#' @param scales The scales of the comparison: `"difference"`, `"ratio"` or
#'   both.
#' @param draws Also return the defined draws in `difference_draws` and
#'   `ratio_draws`.
#' @return A data frame with one row per age: `age`; for the difference
#'   scale `low_difference`, `high_difference`, `difference`,
#'   `difference_lower`, `difference_upper` and `difference_p_value`; for
#'   the ratio scale `low_ratio` and `high_ratio` with their intervals,
#'   `ratio`, `ratio_lower`, `ratio_upper` and `ratio_p_value`; then
#'   `horizon` and `replicates`. A p-value is the two-sided bootstrap p-value
#'   against no difference or a ratio of one.
#' @examples
#' frame <- data.frame(
#'   time = c(1, 2, 3, 4, 5, 6, 2.5, 3.5, 1.5, 2.2, 4.4, 5.1),
#'   event = c(1L, 0L, 1L, 1L, 0L, 1L, 1L, 0L, 1L, 1L, 0L, 1L),
#'   exposed = rep(c(TRUE, FALSE), 6),
#'   family = 0:11,
#'   sex = rep(c("girls", "boys"), each = 6)
#' )
#' heterogeneity(frame, ages = 4, replicates = 50, seed = 1, axis = "sex",
#'               low = "girls", high = "boys")
#' @export
heterogeneity <- function(frame, ages, replicates, seed, axis, low, high,
                          cause = 1L, level = 0.95,
                          scales = c("difference", "ratio"),
                          stratum = character(), slice = NULL,
                          draws = FALSE) {
  params <- list(
    ages = as.list(as.double(ages)),
    cause = as.integer(cause),
    replicates = replicates,
    seed = seed,
    level = level,
    axis = axis,
    low = low,
    high = high,
    scales = as.list(as.character(scales)),
    stratum = as.list(as.character(stratum)),
    draws = draws
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("heterogeneity", frame, params)
}

#' The gap between the arms in a mean, split by the levels of a variable
#'
#' The Kitagawa decomposition: the exposed-minus-comparator gap in the
#' weighted mean of `value` splits, over the levels of `by` both arms hold,
#' into a composition part (the arms' different shares of the levels) and a
#' rate part (their different means within levels), once at the
#' comparators' means and once at the exposed means. The levels one arm
#' holds alone are the unmatched part, so the parts add to the gap. A pairs
#' cluster bootstrap over `family` gives the intervals, each replicate
#' splitting the gap of its own draw.
#'
#' The frame has one row per person: `value` (`NA` is not observed), `by`
#' (`NA` is no level), `exposed`, `family` and, optionally, `weight`. The
#' clusters drawn are the families of the rows with a value, a level and a
#' positive weight.
#'
#' @inheritParams risk_difference
#' @param value The column whose mean is compared.
#' @param by The column of the levels.
#' @param cancellation The composition share is withheld when the gap is at
#'   most this fraction of `|composition| + |rate|`.
#' @param places Decimals of the fixed-point sums of the point.
#' @return A data frame with a row per reference, `"comparator"` and
#'   `"exposed"`: `gap`, `composition`, `rate`, `unmatched`,
#'   `composition_share`, `levels` and `unmatched_levels` (the levels both
#'   arms hold and those one arm holds alone), `n_exposed` and
#'   `n_comparator`, the intervals `gap_lower` to `rate_upper` and
#'   `replicates` (those with a decomposition). No row when an arm has no
#'   weight.
#' @examples
#' people <- data.frame(
#'   value = c(1, 0, 1, 1, 0, 0, 1, 0, 0, 1),
#'   school = rep(c("short", "long"), 5),
#'   exposed = rep(c(TRUE, FALSE), each = 5),
#'   family = 0:9
#' )
#' kitagawa(people, value = "value", by = "school", replicates = 50, seed = 1)
#' @export
kitagawa <- function(frame, value, by, replicates, seed, level = 0.95,
                     slice = NULL, cancellation = 0.01, places = 15L) {
  params <- list(
    value = value,
    by = by,
    replicates = replicates,
    seed = seed,
    level = level,
    cancellation = as.double(cancellation),
    places = as.integer(places)
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("kitagawa", frame, params)
}

#' The Titman-Putter test of the Markov property, in each arm
#'
#' Whether the intensity of a transition depends on the state a person
#' occupied at an earlier landmark, which the Markov property rules out
#' (Titman and Putter, 2022). For each transition and arm the qualifying
#' states are its origin and every state a stay of the arm ends in the origin
#' from. A wild bootstrap with standard normal multipliers gives the p-value,
#' `(1 + c) / (1 + B)` with `c` of `B` replicates at or above the observed
#' statistic.
#'
#' The frame has one row per person and stay: `id`, `start` and `stop`,
#' `from` (the state of the stay, one of `states`), `to` (the state entered
#' at `stop`; any other value ends follow-up) and `exposed`. The test is
#' unweighted. A stay of no length is joined to the stay it ends, and a
#' return in another state after a gap is a new entry.
#'
#' @param frame A data frame, or any object `nanoarrow` reads as a stream.
#' @param states The state space.
#' @param transitions A list of transitions, each `c(from, to)`.
#' @param landmarks Landmark times, on the time axis of the stays.
#' @param replicates Wild bootstrap replicates, 0 for none.
#' @param seed Root seed of the multipliers.
#' @param slice Optional: name the seeds by this slice of `seed`; a
#'   transition in an arm takes `"{slice}|{from}|{to}|True"` for the exposed
#'   and `"...|False"` for the comparators.
#' @return A data frame with one row per transition, arm, landmark and
#'   qualifying state: `trace`, `variance`, `normalised_trace` (`NA` where
#'   the variance is 0), `events_after`, `occupied`, and the state's
#'   `statistic` and `p_value`. A transition has no rows in an arm where it
#'   never happens.
#' @examples
#' stays <- data.frame(
#'   id = c(0L, 0L, 1L, 1L, 2L, 3L, 3L, 4L),
#'   start = c(0, 2, 0, 1, 0, 0, 3, 0),
#'   stop = c(2, 5, 1, 4, 6, 3, 6, 5),
#'   from = c("a", "b", "a", "b", "a", "a", "b", "b"),
#'   to = c("b", "gone", "b", "gone", "gone", "b", "gone", "gone"),
#'   exposed = TRUE
#' )
#' markov_test(stays, states = c("a", "b"), transitions = list(c("a", "b")),
#'             landmarks = c(0.5, 1.5), replicates = 20, seed = 1)
#' @export
markov_test <- function(frame, states, transitions, landmarks, replicates,
                        seed, slice = NULL) {
  params <- list(
    states = as.list(as.character(states)),
    transitions = lapply(transitions, function(pair) as.list(as.character(pair))),
    landmarks = as.list(as.double(landmarks)),
    replicates = replicates,
    seed = seed
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("markov_test", frame, params)
}

#' E-values of risk ratios
#'
#' The E-value of each risk ratio, and of the limit of its interval nearer
#' one: the smallest strength of association, on the risk ratio scale, that
#' an unmeasured confounder would need with both the exposure and the
#' outcome to move it to one (VanderWeele and Ding, 2017).
#'
#' The frame is the result of [risk_ratio()], or any frame with `ratio`,
#' `ratio_lower` and `ratio_upper`, optionally `exposed` and `comparator`
#' (each arm's incidence), `age`, `axis` and `level`. An `NA` is an
#' undefined estimate.
#'
#' @param frame A data frame.
#' @param ages Optional: keep only the rows at these ages.
#' @return A data frame with a row per row of the frame, or per row at one
#'   of `ages`: the cell and age columns the frame has, `ratio` with its
#'   limits, `e_value`, `e_value_limit` (1 when the interval holds one,
#'   otherwise the E-value of the limit nearer one), and with the arms
#'   `complement_ratio` (the ratio of not having the outcome) and
#'   `e_value_complement`.
#' @examples
#' ratios <- data.frame(ratio = c(1.8, 0.7), ratio_lower = c(1.2, 0.4),
#'                      ratio_upper = c(2.6, 1.1))
#' e_value(ratios)
#' @export
e_value <- function(frame, ages = numeric()) {
  estimate("e_value", frame, list(ages = as.list(as.double(ages))))
}

#' The outcome gap between the cases a classification misses and finds
#'
#' The mean outcome of the reference cases a classification misses minus
#' that of those it finds, with a pairs cluster bootstrap over every cluster
#' of the frame, one bootstrap per classification.
#'
#' The frame is that of [concordance()] with `outcome`, logical or double,
#' `NA` where it is not observed. Only reference cases with an observed
#' outcome enter the means.
#'
#' @inheritParams concordance
#' @param slice Optional: name the seeds by this slice of `seed`. Each
#'   classification takes `"{slice}:{classification}"`.
#' @param draws Also return the defined replicates in `draws`.
#' @return A data frame with one row per classification that misses one such
#'   case and finds another: `classification`, `n_missed` and `n_found`,
#'   `missed` and `found` (each group's mean), `estimate` (their difference),
#'   `lower` and `upper` (its percentile interval) and `replicates`, the
#'   replicates in which both groups are drawn.
#' @examples
#' people <- data.frame(
#'   reference = rep(c(TRUE, TRUE, FALSE), 10),
#'   short = rep(c(TRUE, FALSE, FALSE), 10),
#'   family = 0:29 %/% 2,
#'   outcome = rep(c(TRUE, FALSE, NA, TRUE, TRUE), 6)
#' )
#' outcome_gap(people, classifications = "short", replicates = 50, seed = 1)
#' @export
outcome_gap <- function(frame, classifications, replicates, seed,
                        level = 0.95, slice = NULL, draws = FALSE) {
  params <- list(
    classifications = as.list(as.character(classifications)),
    replicates = replicates,
    seed = seed,
    level = level,
    draws = draws
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("outcome_gap", frame, params)
}

#' Rank sets of an axis's levels by a weighted mean difference
#'
#' Joint confidence sets for the ranks of the levels of `axis` by the
#' difference between the arms in the weighted mean of `value`, such as the
#' share in a state at one age.
#'
#' The frame has one row per person: `value` (double, integer or logical,
#' `NA` where not observed), `weight` (optional), `exposed`, `family`, the
#' `axis` column and the `stratum` columns. The cells of the levels are those
#' of [rank_sets()], and each level's difference and draws those of
#' [mean_difference()] with the cell as its window, every level under one
#' draw. A level is ranked when both arms have a mean and its difference is
#' defined in every replicate.
#'
#' @param frame A data frame.
#' @param value The value column.
#' @param axis The column whose levels are ranked.
#' @param replicates Bootstrap replicates; fewer than 3 give no ranking.
#' @param seed Root seed of the draw.
#' @param level Coverage of the sets and the intervals.
#' @param stratum The strata of a standardised comparison.
#' @param slice Optional: seed the draw with this slice of `seed`.
#' @return The result of [rank_sets()] without `age`, with `n_exposed` and
#'   `n_comparator` counting the rows with an observed value and
#'   `sum_exposed` and `sum_comparator` their unweighted sums.
#' @examples
#' people <- data.frame(
#'   state = rep(c(TRUE, FALSE, FALSE, TRUE, FALSE, TRUE), 10),
#'   exposed = rep(c(TRUE, FALSE, FALSE), 20),
#'   family = (0:59) %/% 3,
#'   group = rep(c("a", "b", "c"), each = 2, length.out = 60)
#' )
#' prevalence_rank_sets(people, value = "state", axis = "group",
#'                      replicates = 50, seed = 1)
#' @export
prevalence_rank_sets <- function(frame, value, axis, replicates, seed,
                                 level = 0.95, stratum = character(),
                                 slice = NULL) {
  params <- list(
    value = value,
    axis = axis,
    replicates = replicates,
    seed = seed,
    level = level,
    stratum = as.list(as.character(stratum))
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("prevalence_rank_sets", frame, params)
}

#' Aalen-Johansen risk difference with a clustered bootstrap
#'
#' The risk difference in the cumulative incidence of `cause`, exposed minus
#' comparator, for the whole frame and for each level of each `by` column,
#' at each of `ages`.
#'
#' The frame has one row per person: `time` (exit time from a common
#' origin), `event` (cause of exit, 0 for censoring), `exposed` (logical),
#' `family` (the bootstrap's cluster: a code from 0, or a label) and,
#' optionally, `weight`. Missing values are refused, not dropped.
#'
#' Under the `"shared"` draw one weight per cluster of the whole frame is
#' drawn in each replicate and applied to every cell, so the draws of
#' different cells depend on each other through the clusters they share.
#' Under `"per_cell"` each cell is bootstrapped on its own rows, over its own
#' clusters, from its own seed.
#'
#' @param frame A data frame.
#' @param ages Times at which the incidence is read.
#' @param replicates Bootstrap replicates, 0 for none.
#' @param seed Root seed of the draws: a whole number, or a string of digits
#'   for a seed above 2^53.
#' @param cause The cause whose incidence is estimated. Other positive codes
#'   compete.
#' @param level Coverage of the interval.
#' @param by Subgroup axes, columns of the frame. A factor keeps the order of
#'   its levels.
#' @param draws Also return each cell's bootstrap differences in a list
#'   column.
#' @param draw How the cluster weights are drawn for the cells, `"shared"` or
#'   `"per_cell"`.
#' @param slice Optional: name the seeds by this slice of `seed`, the root
#'   seed. The seed is the first 48 bits of SHA-256 of `"{seed}|{slice}|0"`.
#'   Under `"per_cell"` each cell takes `slice` with `{axis}` replaced by its
#'   axis, then `:` and its level; the whole frame is `all`. [plan()] writes
#'   the slices a specification implies.
#' @param overall Whether the whole frame is a cell of the result.
#' @param stratum The stratum keys of a standardised comparison. The cell of
#'   a level of a `by` column then holds the exposed at that level and every
#'   comparator in the strata they occupy, and the column is not read on
#'   comparator rows.
#' @return A data frame with one row per cell and age: `axis` and `level`
#'   (`"overall"` for the whole frame), `age`, `estimate`, `lower` and
#'   `upper` (the percentile interval at `level`) and `horizon` (the last time
#'   both arms are observed). The estimate and its interval are `NA` past the
#'   horizon.
#' @examples
#' frame <- data.frame(
#'   time = c(1, 2, 3, 4, 5, 6, 2.5, 3.5),
#'   event = c(1L, 0L, 2L, 1L, 0L, 1L, 1L, 0L),
#'   exposed = rep(c(TRUE, FALSE), each = 4),
#'   family = c(0L, 1L, 2L, 3L, 4L, 5L, 6L, 6L)
#' )
#' risk_difference(frame, ages = c(2, 4), replicates = 50, seed = 1)
#' @export
risk_difference <- function(frame, ages, replicates, seed, cause = 1L,
                            level = 0.95, by = character(), draws = FALSE,
                            draw = "shared", slice = NULL, overall = TRUE,
                            stratum = character()) {
  params <- list(
    ages = as.list(as.double(ages)),
    cause = cause,
    replicates = replicates,
    seed = seed,
    level = level,
    by = as.list(as.character(by)),
    draws = draws,
    draw = draw,
    overall = overall,
    stratum = as.list(as.character(stratum))
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("risk_difference", frame, params)
}

#' Each arm's Aalen-Johansen cumulative incidence and their ratio
#'
#' The ratio scale of [risk_difference()], with its frame, cells, draws,
#' seeds and parameters. A replicate's ratio is formed from the two arms of
#' that replicate, so the interval is that of the ratio.
#'
#' @inheritParams risk_difference
#' @param draws Also return the replicates in `exposed_draws`,
#'   `comparator_draws` and `ratio_draws`, the last holding only the
#'   replicates whose ratio is defined.
#' @return A data frame with one row per cell and age: `axis`, `level`,
#'   `age`, `exposed` and `comparator` (each arm's incidence) and `ratio`
#'   (exposed over comparator), each with its percentile interval in
#'   `_lower` and `_upper` columns, and `horizon`. The arms are `NA` past the
#'   horizon, and the ratio also where the comparator's incidence is not
#'   positive.
#' @examples
#' frame <- data.frame(
#'   time = c(1, 2, 3, 4, 5, 6, 2.5, 3.5),
#'   event = c(1L, 0L, 2L, 1L, 0L, 1L, 1L, 0L),
#'   exposed = rep(c(TRUE, FALSE), each = 4),
#'   family = c(0L, 1L, 2L, 3L, 4L, 5L, 6L, 6L)
#' )
#' risk_ratio(frame, ages = c(2, 4), replicates = 50, seed = 1)
#' @export
risk_ratio <- function(frame, ages, replicates, seed, cause = 1L,
                       level = 0.95, by = character(), draws = FALSE,
                       draw = "shared", slice = NULL, overall = TRUE,
                       stratum = character()) {
  params <- list(
    ages = as.list(as.double(ages)),
    cause = as.integer(cause),
    replicates = replicates,
    seed = seed,
    level = level,
    by = as.list(as.character(by)),
    draws = draws,
    draw = draw,
    overall = overall,
    stratum = as.list(as.character(stratum))
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("risk_ratio", frame, params)
}

#' Joint confidence sets for the ranks of the levels of an axis
#'
#' The levels are the cells of [risk_difference()] with `by = axis` and
#' `stratum`, drawn under one shared draw, so their draws are dependent as
#' their estimates are. Rank 1 is the lowest risk difference.
#'
#' @param frame A data frame, that of [risk_difference()] with the `axis`
#'   column.
#' @param ages Ages at which the levels are ranked.
#' @param axis The column whose levels are ranked.
#' @param replicates Bootstrap replicates.
#' @param seed Seed of the draw.
#' @param cause The cause whose incidence is compared.
#' @param level Coverage of the sets and intervals.
#' @param slice Optional: seed the draw with this slice of `seed`.
#' @param stratum The stratum keys of a standardised comparison, as in
#'   [risk_difference()].
#' @return A data frame with, at each age, one row per level whose estimate
#'   is defined and that has a draw in every replicate, when there are at
#'   least two such levels and three replicates: `level`, `age`, `estimate`,
#'   `lower` and `upper` (the level's percentile interval), `shrunk` (the
#'   empirical Bayes estimate), `rank`, `rank_low` and `rank_high`, `groups`,
#'   `critical` (the critical value of the joint set), and the unweighted
#'   counts `n_exposed`, `n_comparator`, `events_exposed` and
#'   `events_comparator`.
#' @examples
#' frame <- data.frame(
#'   time = 1 + (0:59 * 37) %% 70 / 10,
#'   event = rep(c(1L, 0L, 2L, 1L, 1L, 0L), 10),
#'   exposed = 0:59 %% 3 != 0,
#'   family = 0:59 %/% 3,
#'   group = rep(rep(c("a", "b", "c"), each = 3), length.out = 60)
#' )
#' rank_sets(frame, ages = 4, axis = "group", replicates = 50, seed = 1)
#' @export
rank_sets <- function(frame, ages, axis, replicates, seed, cause = 1L,
                      level = 0.95, slice = NULL, stratum = character()) {
  params <- list(
    ages = as.list(as.double(ages)),
    cause = as.integer(cause),
    replicates = replicates,
    seed = seed,
    level = level,
    axis = axis,
    stratum = as.list(as.character(stratum))
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("rank_sets", frame, params)
}

#' Aalen-Johansen state occupation probabilities with a clustered bootstrap
#'
#' The probability of each state at each of `ages`, in each arm, and
#' optionally the restricted mean time in each state from `origin` to each
#' age.
#'
#' The frame has one row per person and stay: `id` (the person), `start` and
#' `stop` (the interval), `from` (the state of the stay, one of `states`),
#' `to` (the state entered at `stop`; any other value ends follow-up),
#' `exposed` (logical), `family` (the bootstrap's cluster) and, optionally,
#' `weight`. A stay has positive length and a person's stays do not overlap.
#' A person who returns after a gap in another state than the one left is
#' refused, or with `gaps = "delayed_entry"` enters the risk set of that
#' state again at the return. Missing values are refused.
#'
#' Each arm is its own analysis, on its own rows and clusters, with its own
#' seed.
#'
#' @param frame A data frame.
#' @param ages Times at which the occupation is read.
#' @param states The state space, in the order of the result.
#' @param replicates Bootstrap replicates, 0 for none.
#' @param seed Root seed of the draws.
#' @param level Coverage of the interval.
#' @param slice Optional: name the seeds by this slice of `seed`. Each arm's
#'   occupation takes `"{slice}:{arm}"` and its time in state
#'   `"{slice}:expectancy:{arm}"`.
#' @param time_in_state Also return the restricted mean time in each state.
#' @param origin Where the time in state starts; needed with
#'   `time_in_state`.
#' @param draws Also return the replicates in a list column.
#' @param gaps How a return after a gap in another state is read:
#'   `"refuse"` or `"delayed_entry"`.
#' @return A data frame with one row per arm, measure (`"occupation"` or
#'   `"time_in_state"`), age and state: `estimate`, `lower` and `upper` (the
#'   percentile interval at `level`) and `at_risk` (the weight at risk at the
#'   stop time read). The occupation at an age is that after the last stop
#'   time at or before it, and `NA` past the arm's last stop.
#' @examples
#' stays <- data.frame(
#'   id = c(0L, 0L, 1L, 2L, 3L, 3L),
#'   start = c(0, 1, 0, 0, 0, 2),
#'   stop = c(1, 3, 2, 3, 2, 4),
#'   from = c("a", "b", "a", "b", "a", "b"),
#'   to = c("b", "dead", "gone", "a", "b", "gone"),
#'   exposed = c(TRUE, TRUE, TRUE, FALSE, FALSE, FALSE),
#'   family = c(0L, 0L, 1L, 2L, 3L, 3L)
#' )
#' state_occupation(stays, ages = c(1, 2), states = c("a", "b", "dead"),
#'                  replicates = 20, seed = 1)
#' @export
state_occupation <- function(frame, ages, states, replicates, seed,
                             level = 0.95, slice = NULL,
                             time_in_state = FALSE, origin = NULL,
                             draws = FALSE, gaps = "refuse") {
  params <- list(
    ages = as.list(as.double(ages)),
    states = as.list(as.character(states)),
    gaps = gaps,
    replicates = replicates,
    seed = seed,
    level = level,
    time_in_state = time_in_state,
    draws = draws
  )
  if (!is.null(slice)) params$slice <- slice
  if (!is.null(origin)) params$origin <- as.double(origin)
  estimate("state_occupation", frame, params)
}

#' The risk difference's interval with the standardisation weights fixed and
#' recomputed
#'
#' Each replicate of a clustered bootstrap reads the difference twice: with
#' each row's weight as given, and with a comparator's weight recomputed as
#' the ratio of exposed to comparator in its stratum from the replicate's
#' cluster weights. The frame is that of [risk_difference()] with the
#' `stratum` columns the weights were built on.
#'
#' @param frame A data frame.
#' @param ages Ages at which the difference is read.
#' @param stratum The columns of the strata.
#' @param replicates Bootstrap replicates.
#' @param seed Seed of the draw.
#' @param cause The cause whose incidence is compared.
#' @param level Coverage of the intervals.
#' @param slice Optional: seed the draw with this slice of `seed`.
#' @param places Decimals each term of the stratum counts is rounded to
#'   before the terms are added exactly.
#' @param draws Also return the replicates in `fixed_draws` and
#'   `recomputed_draws`.
#' @return A data frame with one row per age: `estimate` and `horizon` as in
#'   [risk_difference()], `fixed_lower`, `fixed_upper` and `fixed_se`,
#'   `recomputed_lower`, `recomputed_upper` and `recomputed_se`, and
#'   `replicates`, the replicates in which both differences are defined.
#' @examples
#' frame <- data.frame(
#'   time = c(1, 2, 3, 4, 5, 6, 2.5, 3.5),
#'   event = c(1L, 0L, 1L, 1L, 0L, 0L, 1L, 0L),
#'   weight = c(1, 1, 1, 1, 2, 2, 0.5, 0.5),
#'   exposed = rep(c(TRUE, FALSE), each = 4),
#'   family = 0:7,
#'   sex = rep(c("m", "f"), 4)
#' )
#' weights_recomputed(frame, ages = c(2, 4), stratum = "sex",
#'                    replicates = 50, seed = 1)
#' @export
weights_recomputed <- function(frame, ages, stratum, replicates, seed,
                               cause = 1L, level = 0.95, slice = NULL,
                               places = 15L, draws = FALSE) {
  params <- list(
    ages = as.list(as.double(ages)),
    cause = as.integer(cause),
    replicates = replicates,
    seed = seed,
    level = level,
    stratum = as.list(as.character(stratum)),
    places = as.integer(places),
    draws = draws
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("weights_recomputed", frame, params)
}

# Converts a result stream to a data frame. nanoarrow converts a list column
# through vctrs, which the package does not depend on, so a stream with list
# columns is converted column by column and each list column is cut from its
# values at its offsets.
convert_result <- function(stream) {
  formats <- vapply(stream$get_schema()$children, function(x) x$format, "")
  if (!any(formats %in% c("+l", "+L"))) {
    return(nanoarrow::convert_array_stream(stream))
  }
  batches <- nanoarrow::collect_array_stream(stream, validate = FALSE)
  columns <- lapply(seq_along(formats), function(i) {
    pieces <- lapply(batches, function(batch) {
      column <- batch$children[[i]]
      if (formats[[i]] %in% c("+l", "+L")) convert_list(column) else
        nanoarrow::convert_array(column)
    })
    if (formats[[i]] %in% c("+l", "+L")) {
      unlist(pieces, recursive = FALSE)
    } else {
      do.call(c, pieces)
    }
  })
  names(columns) <- names(stream$get_schema()$children)
  structure(columns, class = "data.frame",
            row.names = .set_row_names(length(columns[[1L]])))
}

# A list array as an R list of vectors, NULL where the list is missing.
convert_list <- function(array) {
  offsets <- nanoarrow::convert_buffer(array$buffers[[2L]])
  length <- array$length
  start <- array$offset
  values <- nanoarrow::convert_array(array$children[[1L]])
  present <- rep(TRUE, length)
  if (array$null_count != 0L) {
    # nanoarrow reads a validity bitmap as one logical per bit.
    bits <- nanoarrow::convert_buffer(array$buffers[[1L]])
    present <- as.logical(bits[start + seq_len(length)])
  }
  lapply(seq_len(length), function(i) {
    if (!present[[i]]) return(NULL)
    values[seq.int(offsets[[start + i]] + 1L, length.out =
      offsets[[start + i + 1L]] - offsets[[start + i]])]
  })
}

raise_if_refused <- function(result) {
  if (!is.null(result$error)) {
    stop(structure(
      class = c(paste0("epistat_", result$kind, "_error"), "epistat_error",
                "error", "condition"),
      list(message = result$error, call = NULL)
    ))
  }
  result
}

# The parameters as a TOML table. Doubles are written with 17 significant
# digits, which read back as the same double.
toml <- function(params) {
  stopifnot(is.list(params))
  if (length(params) == 0L) return("")
  stopifnot(!is.null(names(params)), all(nzchar(names(params))))
  values <- vapply(params, toml_value, character(1))
  paste0(names(params), " = ", values, "\n", collapse = "")
}

toml_value <- function(x) {
  if (is.list(x) && length(x) > 0L && !is.null(names(x)) && all(nzchar(names(x)))) {
    keys <- vapply(names(x), function(k) as.character(jsonlite::toJSON(k, auto_unbox = TRUE)),
                   character(1))
    values <- vapply(x, toml_value, character(1))
    return(paste0("{", paste(keys, "=", values, collapse = ", "), "}"))
  }
  if (is.list(x)) {
    return(paste0("[", paste(vapply(x, toml_value, character(1)), collapse = ", "), "]"))
  }
  if (length(x) != 1L) {
    stop("a parameter is one value; give a list for several", call. = FALSE)
  }
  if (is.na(x) && !is.nan(x)) stop("a parameter cannot be NA", call. = FALSE)
  if (is.logical(x)) return(if (x) "true" else "false")
  if (is.integer(x)) return(as.character(x))
  if (is.double(x)) {
    if (is.nan(x)) return("nan")
    if (is.infinite(x)) return(if (x > 0) "inf" else "-inf")
    return(sprintf("%.17g", x))
  }
  if (is.character(x)) return(as.character(jsonlite::toJSON(x, auto_unbox = TRUE)))
  stop(sprintf("a parameter cannot be of type %s", typeof(x)), call. = FALSE)
}

#' The within-family linear model
#'
#' Each column is centred at its weighted family mean, or with `pooled` at
#' its weighted sample mean, and the coefficients of `value` on `terms`
#' solve the normal equations of the centred columns. A pairs cluster
#' bootstrap over `family` gives the intervals. With a binary value and
#' `exposed` as the first term this is the sibling comparison of a risk
#' difference.
#'
#' A row with `NA` in the value or a term is left out. Of the rest, only the
#' people of families with at least two of them enter the model, under
#' either centre. The rows are used in the frame's order.
#'
#' The frame has one row per person: `value`, the `terms`, `family` and,
#' optionally, `weight`.
#'
#' @inheritParams risk_difference
#' @param value The outcome column.
#' @param terms The regressor columns, the term of interest first.
#' @param pooled One common intercept instead of one per family.
#' @param places Decimals of the fixed-point sums.
#' @param tolerance A pivot at most this share of a term's sum of squares
#'   leaves the term out.
#' @return A data frame with one row per term: `term`, `estimate` (`NA` where
#'   the term was left out as aliased), `lower`, `upper`, `people`,
#'   `families`, `discordant_families` (families in which the first term
#'   varies), `dropped` and `replicates`.
#' @examples
#' siblings <- data.frame(
#'   value = c(1, 0, 0, 1, 1, 0, 0, 0),
#'   exposed = c(TRUE, FALSE, TRUE, FALSE, TRUE, FALSE, FALSE, TRUE),
#'   family = c(0L, 0L, 1L, 1L, 2L, 2L, 3L, 3L)
#' )
#' within_family(siblings, value = "value", terms = "exposed",
#'               replicates = 50, seed = 1)
#' @export
within_family <- function(frame, value, terms, replicates, seed,
                          pooled = FALSE, level = 0.95, slice = NULL,
                          places = 6L, tolerance = 1e-9) {
  params <- list(
    value = value,
    terms = as.list(as.character(terms)),
    pooled = pooled,
    replicates = replicates,
    seed = seed,
    level = level,
    places = as.integer(places),
    tolerance = as.double(tolerance)
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("within_family", frame, params)
}

#' The difference between the arms in a mean, per level and standardised
#'
#' Each level of `by` is a window: its exposed and the comparators in the
#' strata its exposed occupy. The call weights the rows with a value, in the
#' strata holding both arms: a comparator `n_E(s) / n_C(s)` and an exposed
#' person at level `L` `n_E(s) / n_E,L(s)`. In each window the difference
#' of the weighted arm means is formed, and a pool averages the differences
#' of its levels with the `shares` of a reference mix, renormalised over the
#' levels with a difference. `"standardised"` pools every level; `pools`
#' names others, and `contrasts` the difference of two pools. One draw of
#' fractional random weights over `family` serves every estimate.
#'
#' The frame has one row per person: `value` (`NA` leaves the person out),
#' `by` (the level of an exposed person), `exposed`, `family` and the
#' `stratum` columns.
#'
#' @inheritParams risk_difference
#' @param value The column whose mean is compared.
#' @param by The column of the levels.
#' @param stratum The columns of the strata.
#' @param shares A named vector: the share of each level in the reference
#'   mix, 0 for a level not named.
#' @param pools A named list of pools besides `"standardised"`, each the
#'   levels it averages over, in the order of their rows.
#' @param contrasts A named list of contrasts, each `c(first, second)`: the
#'   first pool minus the second.
#' @param places Decimals of the fixed-point sums.
#' @return A data frame with rows of kind `"level"`, then `"pool"`, then
#'   `"contrast"`: `scope`, `kind`, `difference`, `lower`, `upper`, the arm
#'   means `exposed` and `comparator` of a level, `n_exposed`,
#'   `n_comparator`, `reference_share`, `unsupported_share` and
#'   `replicates`.
#' @examples
#' set.seed(1)
#' n <- 200
#' people <- data.frame(
#'   value = rbinom(n, 1, 0.3),
#'   group = ifelse(seq_len(n) %% 4 == 0, c("a", "b")[seq_len(n) %% 2 + 1], NA),
#'   exposed = seq_len(n) %% 4 == 0,
#'   family = seq_len(n) - 1L,
#'   sex = rep(c("f", "m"), n / 2)
#' )
#' negative_control(people, value = "value", by = "group", replicates = 50,
#'                  seed = 1, stratum = "sex", shares = c(a = 0.4, b = 0.6))
#' @export
negative_control <- function(frame, value, by, replicates, seed,
                             stratum = character(), shares = NULL,
                             pools = NULL, contrasts = NULL, level = 0.95,
                             slice = NULL, places = 6L) {
  params <- list(
    value = value,
    by = by,
    stratum = as.list(as.character(stratum)),
    replicates = replicates,
    seed = seed,
    level = level,
    places = as.integer(places)
  )
  if (length(shares) > 0L) params$shares <- as.list(vapply(shares, as.double, double(1)))
  if (length(pools) > 0L) {
    params$pools <- unname(Map(function(name, levels) {
      list(name = name, levels = as.list(as.character(levels)))
    }, names(pools), pools))
  }
  if (length(contrasts) > 0L) {
    params$contrasts <- unname(Map(function(name, pair) {
      list(name = name, first = pair[[1]], second = pair[[2]])
    }, names(contrasts), contrasts))
  }
  if (!is.null(slice)) params$slice <- slice
  estimate("negative_control", frame, params)
}

#' A typology of sequences of states, with each arm's share of each type
#'
#' The people are collapsed to their distinct sequences with summed weights
#' and fitted into `k` types by k-medoids under `distance` (`"hamming"`,
#' `"dhd"` for dynamic Hamming or `"om"` for optimal matching, the costs
#' derived from the weights). The share of an arm in a type is its weight in
#' the type over its total weight, in percent. The share bootstrap resamples
#' families with the typology fixed. The stability check gives the families
#' random weights, refits at each number of types and compares each refit
#' with the fit under the full weights. The null models compare the
#' silhouette with those of typologies fitted to null data drawn row by row
#' under four models. `k` is lowered to the number of distinct sequences,
#' and `stability_types` and `null_types` default to `k - 1` (at least 2),
#' `k` and `k + 1`.
#'
#' The frame has one row per person: `sequence` (text, one character per
#' position), `exposed`, `family` and, optionally, `weight` and
#' `reference`, another partition of the people, `NA` for a person outside
#' it.
#'
#' @inheritParams risk_difference
#' @param k The number of types.
#' @param distance `"hamming"`, `"dhd"` or `"om"`.
#' @param replicates Replicates of the share bootstrap, 0 for none.
#' @param seed Root seed. The fit's restarts draw from it directly.
#' @param stability_replicates Replicates of the stability check.
#' @param stability_slice Stability replicate `r` takes the seed of this
#'   slice with number `r`.
#' @param stability_types The numbers of types whose stability is checked.
#' @param null_replicates Replicates of each null model, 0 for none.
#' @param null_types The numbers of types the null models are fitted at.
#' @param null_slice Seed the null models with this slice of `seed`; `seed`
#'   itself when `NULL`. Null replicate `r` draws from its replicate seed.
#' @param quality_types The numbers of types whose fit quality is reported.
#' @param sensitivity_distance A second distance to refit the typology
#'   under, or `NULL`.
#' @param assignments Whether the result gives the type of each row.
#' @param restarts,max_iterations The restarts of each fit and the cap on
#'   their iterations.
#' @param places Decimals of the fixed-point sums of weights.
#' @return A data frame with rows of part `"type"`, one per type, with
#'   `type`, `medoid`, `weight`, `exposed_weight`, `comparator_weight`,
#'   `exposed_share`, `comparator_share`, `difference`, `lower`, `upper`,
#'   `replicates` and the fit's `k`, `silhouette`, `iterations` and
#'   `converged`; then rows of part `"stability"`, one per number of types
#'   checked, with `k`, `replicates`, `degenerate`, `mean_adjusted_rand`,
#'   `min_adjusted_rand` and `mean_share_agreeing`; rows of part `"null"`,
#'   one per number of types and null model, with `null_model`, the observed
#'   `silhouette`, `null_mean`, `null_sd`, `null_max`, `p_value`,
#'   `replicates`, `degenerate` and `exceeds_every_replicate`; rows of part
#'   `"quality"` with each number of types' `silhouette` and
#'   `smallest_share`; a `"distance"` row with the refit under
#'   `sensitivity_distance` and its `adjusted_rand` and `share_agreeing`
#'   with the typology; an `"agreement"` row comparing the typology with
#'   `reference` over the `people` that have one; and with `assignments` one
#'   `"assignment"` row per row of the frame, its `row` and `type`. No rows
#'   with fewer than two distinct sequences.
#' @examples
#' courses <- c("aaabbb", "aaaaab", "accccc", "abbbbb", "cccccc")
#' people <- data.frame(
#'   sequence = courses[(0:59) %% 5 + 1],
#'   exposed = (0:59) %% 3 == 0,
#'   family = (0:59) %/% 2
#' )
#' sequence_typology(people, k = 3, distance = "hamming", replicates = 20,
#'                   seed = 1, stability_replicates = 5)
#' @export
sequence_typology <- function(frame, k, distance, replicates, seed,
                              level = 0.95, slice = NULL,
                              stability_replicates = 0L,
                              stability_slice = "typology_stability",
                              stability_types = integer(),
                              null_replicates = 0L, null_types = integer(),
                              null_slice = NULL, quality_types = integer(),
                              sensitivity_distance = NULL,
                              assignments = FALSE,
                              restarts = 10L, max_iterations = 25L,
                              places = 15L) {
  params <- list(
    k = as.integer(k),
    distance = distance,
    replicates = replicates,
    seed = seed,
    level = level,
    stability_replicates = as.integer(stability_replicates),
    stability_slice = stability_slice,
    stability_types = as.list(as.integer(stability_types)),
    null_replicates = as.integer(null_replicates),
    null_types = as.list(as.integer(null_types)),
    quality_types = as.list(as.integer(quality_types)),
    assignments = isTRUE(assignments),
    restarts = as.integer(restarts),
    max_iterations = as.integer(max_iterations),
    places = as.integer(places)
  )
  if (!is.null(slice)) params$slice <- slice
  if (!is.null(null_slice)) params$null_slice <- null_slice
  if (!is.null(sensitivity_distance)) {
    params$sensitivity_distance <- sensitivity_distance
  }
  estimate("sequence_typology", frame, params)
}
