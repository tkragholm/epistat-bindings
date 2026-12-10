frame <- data.frame(
  time = c(1, 2, 3, 4, 5, 6, 2.5, 3.5),
  event = c(1L, 0L, 2L, 1L, 0L, 1L, 1L, 0L),
  exposed = rep(c(TRUE, FALSE), each = 4),
  family = c(0L, 1L, 2L, 3L, 4L, 5L, 6L, 6L),
  sex = c("m", "f", "m", "f", "m", "f", "m", "f")
)

test_that("the result has a row per cell and age", {
  result <- call_kind("risk_difference", frame, ages = c(2, 4, 10), replicates = 50, seed = 1,
                            by = "sex")
  expect_named(result, c("axis", "level", "age", "estimate", "lower", "upper",
                         "horizon", "exposed", "comparator", "n_exposed",
                         "n_comparator", "events_exposed", "events_comparator",
                         "replicates"))
  expect_equal(result$level, rep(c("overall", "f", "m"), each = 3))
  male <- result[result$level == "m" & result$age == 10, ]
  expect_equal(male$horizon, 5)
  expect_true(is.na(male$estimate) && is.na(male$lower) && is.na(male$upper))
})

test_that("a factor keeps the order of its levels", {
  sexed <- transform(frame, sex = factor(sex, levels = c("m", "f")))
  result <- call_kind("risk_difference", sexed, ages = 2, replicates = 0, seed = 1, by = "sex")
  expect_equal(result$level, c("overall", "m", "f"))
})

test_that("events held as doubles give the same numbers as integers", {
  as_double <- transform(frame, event = as.double(event))
  expect_identical(
    call_kind("risk_difference", as_double, ages = c(2, 4), replicates = 20, seed = 9),
    call_kind("risk_difference", frame, ages = c(2, 4), replicates = 20, seed = 9)
  )
})

test_that("a seed above 2^53 can be given as digits", {
  result <- call_kind("risk_difference", frame, ages = 2, replicates = 5, seed = "18446744073709551615",
                            draws = TRUE)
  expect_length(result$draws[[1]], 5)
})

test_that("refusals are conditions of the package's classes", {
  missing <- transform(frame, time = replace(time, 3, NA))
  expect_error(call_kind("risk_difference", missing, ages = 2, replicates = 0, seed = 1),
               "column time has a null in row 2", class = "epistat_input_error")
  expect_error(estimate("cox", frame, list()), class = "epistat_unsupported_error")
  expect_error(read_spec("[spec]\nversion = \"1\"\n"), "^spec.version: ",
               class = "epistat_spec_error")
})

test_that("an error from epistat has the classes of its kind and concept and its code", {
  siblings <- function(weight) {
    data.frame(value = c(1, 2, 3, 4, 5, 6), exposed = c(1, 0, 1, 0, 1, 0),
               weight = c(weight, 1, 1, 1, 1), family = c(0L, 0L, 1L, 1L, 2L, 2L))
  }
  within <- function(frame, ...) {
    call_kind("within_family", frame, value = "value", terms = "exposed",
              replicates = 0, seed = 1, ...)
  }
  undefined <- expect_error(within(siblings(c(0, 0))), "weights sum to zero",
                            class = "epistat_fit_undefined")
  expect_s3_class(undefined, c("epistat_undefined_error", "epistat_undefined",
                               "epistat_error"))
  expect_equal(undefined$code, "fit.undefined")
  input <- expect_error(within(siblings(c(1, 1)), level = 2), "parameter level",
                        class = "epistat_input_domain")
  expect_s3_class(input, c("epistat_input_error", "epistat_input", "epistat_error"))
  expect_equal(input$code, "input.domain")
  own <- expect_error(within(siblings(c(1, 1)), cells = 1), "unknown field",
                      class = "epistat_input")
  expect_null(own$code)
})

test_that("a nanoarrow stream gives what its data frame gives", {
  stream <- nanoarrow::as_nanoarrow_array_stream(frame)
  expect_identical(
    call_kind("risk_difference", stream, ages = c(2, 4), replicates = 20, seed = 9),
    call_kind("risk_difference", frame, ages = c(2, 4), replicates = 20, seed = 9)
  )
})

test_that("a list column is converted without vctrs", {
  skip_if("vctrs" %in% loadedNamespaces())
  result <- call_kind("risk_difference", frame, ages = 2, replicates = 5, seed = 1, draws = TRUE)
  expect_type(result$draws, "list")
  expect_length(result$draws[[1]], 5)
  expect_false("vctrs" %in% loadedNamespaces())
})

example <- file.path(
  testthat::test_path(), "..", "..", "..", "..",
  "crates", "epistat-bindings", "tests", "data", "example.toml"
)

test_that("a per-cell draw and a slice move the draws only", {
  args <- list(frame, ages = c(2, 4, 10), replicates = 50, seed = 1,
               by = "sex", draws = TRUE)
  shared <- do.call(call_kind, c(list("risk_difference"), args))
  per_cell <- do.call(call_kind, c(list("risk_difference"), args, draw = "per_cell"))
  sliced <- do.call(call_kind,
                    c(list("risk_difference"), args, draw = "per_cell", slice = "study:{axis}:outcome"))
  expect_identical(shared$estimate, per_cell$estimate)
  expect_false(identical(shared$draws, per_cell$draws))
  expect_false(identical(per_cell$draws, sliced$draws))
})

test_that("the plan lists each call with its parameters", {
  skip_if_not(file.exists(example))
  calls <- plan(example)
  main <- Filter(function(c) c$estimand == "main_risk" &&
                   c$kind == "risk_difference", calls)
  expect_equal(vapply(main, `[[`, "", "outcome"),
               c("school_completion", "first_idle_year"))
  expect_equal(main[[1]]$params$slice, "primary:school_completion")
  expect_equal(main[[1]]$params$seed, 99)
  weighted <- transform(frame, weight = 1)
  call <- Filter(function(c) c$estimand == "by_group", calls)[[1]]
  result <- estimate(call$kind, weighted, call$params)
  expect_equal(unique(result$axis), "sex")
  expect_error(plan(example, arm = "nonesuch"), class = "epistat_spec_error")
})

stays <- data.frame(
  id = c(0L, 0L, 1L, 2L, 3L, 3L),
  start = c(0, 1, 0, 0, 0, 2),
  stop = c(1, 3, 2, 3, 2, 4),
  from = c("a", "b", "a", "b", "a", "b"),
  to = c("b", "dead", "gone", "a", "b", "gone"),
  exposed = c(TRUE, TRUE, TRUE, FALSE, FALSE, FALSE),
  family = c(0L, 0L, 1L, 2L, 3L, 3L)
)

test_that("the state occupation reads each arm at each age", {
  result <- call_kind("state_occupation", stays, ages = c(1, 2, 9), states = c("a", "b", "dead"),
                             replicates = 20, seed = 1, time_in_state = TRUE,
                             origin = 0)
  occupation <- result[result$measure == "occupation", ]
  expect_equal(nrow(occupation), 18)
  first <- occupation[occupation$arm == "exposed" & occupation$age == 1, ]
  expect_equal(first$estimate, c(0.5, 0.5, 0))
  expect_true(all(is.na(occupation$estimate[occupation$age == 9])))
  factored <- transform(stays, from = factor(from), to = factor(to))
  expect_identical(
    call_kind("state_occupation", factored, ages = 2, states = c("a", "b", "dead"),
                     replicates = 20, seed = 1),
    call_kind("state_occupation", stays, ages = 2, states = c("a", "b", "dead"),
                     replicates = 20, seed = 1)
  )
  expect_error(call_kind("state_occupation", stays, ages = 1, states = c("b", "dead"),
                                replicates = 0, seed = 1),
               "column from", class = "epistat_input_error")
})

test_that("a return in another state is a delayed entry on request", {
  gap <- rbind(stays, data.frame(id = 1L, start = 3, stop = 4, from = "b",
                                 to = "gone", exposed = TRUE, family = 1L))
  expect_error(call_kind("state_occupation", gap, ages = c(1, 3.5), states = c("a", "b", "dead"),
                                replicates = 20, seed = 1),
               class = "epistat_input_error")
  result <- call_kind("state_occupation", gap, ages = c(1, 3.5), states = c("a", "b", "dead"),
                             replicates = 20, seed = 1, gaps = "delayed_entry")
  expect_equal(nrow(result), 12)
  expect_false(anyNA(result$estimate))
})

test_that("the weights recomputed read both intervals from one draw", {
  frame <- data.frame(
    time = c(1, 2, 3, 4, 5, 6, 2.5, 3.5),
    event = c(1L, 0L, 1L, 1L, 0L, 0L, 1L, 0L),
    weight = c(1, 1, 1, 1, 2, 2, 0.5, 0.5),
    exposed = rep(c(TRUE, FALSE), each = 4),
    family = 0:7,
    sex = rep(c("m", "f"), 4)
  )
  result <- call_kind("weights_recomputed", frame, ages = c(2, 4), stratum = "sex",
                               replicates = 50, seed = 1, draws = TRUE)
  expect_equal(result$replicates, c(50, 50))
  expect_equal(lengths(result$fixed_draws), c(50L, 50L))
  difference <- call_kind("risk_difference", frame, ages = c(2, 4), replicates = 0, seed = 1)
  expect_identical(result$estimate, difference$estimate)
  expect_error(call_kind("weights_recomputed", frame, ages = 2, stratum = character(),
                                  replicates = 5, seed = 1),
               "stratum", class = "epistat_input_error")
})

test_that("a standardised level takes the comparators of its strata", {
  frame <- data.frame(
    time = c(1, 2, 3, 4, 5, 6),
    event = c(1L, 0L, 1L, 1L, 0L, 1L),
    exposed = c(TRUE, TRUE, FALSE, FALSE, FALSE, FALSE),
    family = 0:5,
    key = c("a", "b", "a", "b", "b", "c"),
    group = c("x", "y", NA, NA, NA, NA)
  )
  result <- call_kind("risk_difference", frame, ages = 3, replicates = 0, seed = 1,
                            by = "group", overall = FALSE, stratum = "key")
  alone <- call_kind("risk_difference", frame[c(1, 3), ], ages = 3, replicates = 0, seed = 1)
  expect_equal(result$level, c("x", "y"))
  expect_identical(result$estimate[1], alone$estimate[1])
})

test_that("the rank sets rank each level at each age", {
  frame <- data.frame(
    time = 1 + (0:89 * 37) %% 70 / 10,
    event = rep(c(1L, 0L, 2L, 1L, 1L, 0L), 15),
    exposed = 0:89 %% 3 != 0,
    family = 0:89 %/% 3,
    group = rep(rep(c("a", "b", "c"), each = 3), length.out = 90)
  )
  result <- call_kind("rank_sets", frame, ages = c(3, 6), axis = "group", replicates = 60,
                      seed = 11)
  expect_equal(nrow(result), 6)
  expect_equal(sort(result$rank[result$age == 3]), c(1, 2, 3))
  expect_true(all(result$rank_low <= result$rank & result$rank <= result$rank_high))
})

test_that("the ratio scale holds both arms and their ratio", {
  result <- call_kind("risk_ratio", frame, ages = c(2, 4), replicates = 40, seed = 3)
  difference <- call_kind("risk_difference", frame, ages = c(2, 4), replicates = 40, seed = 3)
  expect_identical(result$exposed - result$comparator, difference$estimate)
  positive <- result$comparator > 0
  expect_identical(result$ratio[positive], (result$exposed / result$comparator)[positive])
  expect_true(all(is.na(result$ratio[!positive])))
  expect_identical(result$horizon, difference$horizon)
})

test_that("an empty list in a list column stays empty", {
  early <- call_kind("risk_ratio", frame, ages = 0.5, replicates = 5, seed = 1, draws = TRUE)
  expect_identical(early$ratio_draws[[1]], numeric(0))
  expect_length(early$exposed_draws[[1]], 5)
})

people <- data.frame(
  reference = (0:29) %% 3 != 2,
  short = (0:29) %% 3 == 0,
  family = (0:29) %/% 2,
  group = ifelse((0:29) %% 3 != 2, ifelse((0:29) %% 4 < 2, "a", "b"), NA),
  outcome = ifelse((0:29) %% 5 == 2, NA, (0:29) %% 2 == 0)
)

test_that("the concordance has a row per slice and classification", {
  result <- call_kind("concordance", people, classifications = "short", replicates = 30,
                        seed = 1, by = "group")
  expect_equal(result$level, c("overall", "a", "b"))
  expect_equal(result$sensitivity[[1]], 0.5)
  expect_true(all(is.na(result$kappa[2:3])))
})

test_that("a classification is adequate at its thresholds", {
  met <- call_kind("concordance", people, classifications = "short", replicates = 30,
                     seed = 1, min_sensitivity = 0.5)
  expect_identical(met$adequate, TRUE)
  grouped <- call_kind("concordance", people, classifications = "short", replicates = 30,
                         seed = 1, by = "group", min_sensitivity = 0.5,
                         min_kappa = -1)
  # Kappa is undefined within a group, so no group is adequate.
  expect_identical(grouped$adequate, c(TRUE, FALSE, FALSE))
})

test_that("the outcome gap leaves out unobserved outcomes", {
  result <- call_kind("outcome_gap", people, classifications = "short", replicates = 30, seed = 1)
  expect_equal(result$n_missed + result$n_found,
               sum(people$reference & !is.na(people$outcome)))
  expect_identical(result$estimate, result$missed - result$found)
})

panel <- data.frame(
  pay = ifelse(0:23 == 23, NA, ((0:23) * 7) %% 11),
  age = ifelse(0:23 < 12, 20, 21),
  weight = ifelse(((0:23) %% 12) %% 3 == 0, 1, 0.5),
  exposed = ((0:23) %% 12) %% 3 == 0,
  family = ((0:23) %% 12) %/% 2
)

test_that("the mean difference sums over the ages", {
  result <- call_kind("mean_difference", panel, values = "pay", ages = c(20, 21),
                            replicates = 30, seed = 1, quantiles = 0.5,
                            cumulative = TRUE)
  expect_equal(result$statistic,
               c("mean", "quantile", "mean", "quantile", "cumulative_mean"))
  means <- result[result$statistic == "mean", ]
  expect_equal(means$n_comparator, c(8, 7))
  expect_equal(result$estimate[[5]], sum(means$estimate))
  expect_equal(result$exposed[[2]], 8)
})

test_that("the margins split the mean difference", {
  parted <- transform(panel, pay_zero = as.numeric(pay <= 0),
                      pay_positive = ifelse(pay > 0, pay, NA))
  result <- call_kind("mean_difference", parted, values = c("pay_zero", "pay", "pay_positive"),
                            ages = c(20, 21), replicates = 30, seed = 1,
                            margins = "pay")
  parts <- result[result$statistic %in% c("extensive", "intensive"), ]
  expect_equal(parts$value, rep("pay", 4))
  means <- result$estimate[result$value == "pay" & result$statistic == "mean"]
  expect_equal(as.vector(tapply(parts$estimate, parts$age, sum)), means)
})

test_that("cluster labels are numbered in the order they first appear", {
  codes <- call_kind("mean_difference", panel, values = "pay", ages = 20, replicates = 30,
                           seed = 1, draws = TRUE)
  labels <- sprintf("f%02d", panel$family)
  # A factor whose levels run the other way is read by its labels.
  factored <- transform(panel, family = factor(labels, levels = rev(unique(labels))))
  expect_identical(call_kind("mean_difference", transform(panel, family = labels), values = "pay",
                                   ages = 20, replicates = 30, seed = 1,
                                   draws = TRUE), codes)
  expect_identical(call_kind("mean_difference", factored, values = "pay", ages = 20,
                                   replicates = 30, seed = 1, draws = TRUE), codes)
})

test_that("prevalence rank sets count the observed values", {
  i <- 0:89
  people <- data.frame(
    state = ifelse(i %% 11 == 5, NA, (i * 7) %% 5 < 2 + (i %% 3) %/% 2),
    weight = ifelse(i %% 3 == 0, 1, 0.5),
    exposed = i %% 3 == 0,
    family = i %/% 3,
    group = c("a", "b", "c")[(i %/% 5) %% 3 + 1]
  )
  result <- call_kind("prevalence_rank_sets", people, value = "state", axis = "group",
                                 replicates = 40, seed = 1)
  expect_equal(result$level, c("a", "b", "c"))
  expect_equal(result$n_exposed[[1]],
               sum(i %% 3 == 0 & i %% 11 != 5 & (i %/% 5) %% 3 == 0))
  expect_false("age" %in% names(result))
})

cohort <- local({
  i <- 0:59
  data.frame(
    time = 1 + ((i * 37) %% 70) / 10,
    event = c(1L, 0L, 2L, 1L, 1L, 0L)[i %% 6 + 1],
    exposed = i %% 3 != 0,
    family = i %/% 3,
    group = c("a", "b")[(i %/% 5) %% 2 + 1]
  )
})

test_that("the heterogeneity compares the levels' effects", {
  args <- list(ages = c(4, 5), replicates = 40, seed = 5, slice = "h")
  result <- do.call(call_kind, c(list("heterogeneity", cohort, axis = "group", low = "a",
                                          high = "b"), args))
  levels <- do.call(call_kind, c(list("risk_ratio", cohort, by = "group",
                                       overall = FALSE), args))
  gap <- levels$exposed - levels$comparator
  expect_identical(result$difference, c(gap[1] - gap[3], gap[2] - gap[4]))
  expect_identical(result$low_ratio, levels$ratio[1:2])
  only <- do.call(call_kind, c(list("heterogeneity", cohort, axis = "group", low = "a",
                                        high = "b", scales = "ratio"), args))
  expect_false("difference" %in% names(only))
})

test_that("a list column keeps its missing rows where they are", {
  drawn <- call_kind("heterogeneity", cohort, ages = c(0.5, 4, 5), replicates = 20,
                         seed = 5, axis = "group", low = "a", high = "b",
                         draws = TRUE)
  expect_null(drawn$ratio_draws[[1]])
  expect_length(drawn$ratio_draws[[2]], 20)
  expect_length(drawn$difference_draws[[3]], 20)
})

test_that("the E-values read a risk ratio result", {
  ratios <- call_kind("risk_ratio", cohort, ages = c(4, 5), replicates = 40, seed = 5)
  result <- call_kind("e_value", ratios, ages = 5)
  expect_equal(result$age, 5)
  rr <- result$ratio
  rr <- if (rr < 1) 1 / rr else rr
  expect_equal(result$e_value, rr + sqrt(rr * (rr - 1)), tolerance = 1e-14)
  expect_true(all(c("e_value_limit", "complement_ratio") %in% names(result)))
})

test_that("the mean difference has a cell per level", {
  panel <- data.frame(
    pay = c(10, 12, 9, 15, 11, 14, 8, 13),
    exposed = rep(c(TRUE, FALSE), 4),
    family = 0:7,
    half = rep(c("a", "b"), each = 4)
  )
  result <- call_kind("mean_difference", panel, values = "pay", replicates = 30, seed = 1,
                            by = "half", overall = FALSE)
  expect_equal(result$level, c("a", "b"))
  expect_true(all(is.na(result$age)))
})

test_that("the Markov test has a row per landmark and qualifying state", {
  moves <- data.frame(
    id = c(0L, 0L, 1L, 1L, 2L, 3L, 3L, 4L, 4L, 5L, 6L, 6L, 7L),
    start = c(0, 2, 0, 1, 0, 0, 4, 0, 1.5, 0, 0, 3, 0),
    stop = c(2, 5, 1, 4, 6, 3, 6, 1.5, 5, 6, 2.5, 6, 5),
    from = c("a", "b", "a", "b", "a", "a", "b", "a", "b", "a", "a", "b", "b"),
    to = c("b", "a", "b", "gone", "gone", "gone", "gone", "b", "gone", "gone",
           "b", "gone", "gone"),
    exposed = rep(c(TRUE, FALSE), c(7, 6))
  )
  result <- call_kind("markov_test", moves, states = c("a", "b"),
                        transitions = list(c("a", "b"), c("b", "a")),
                        landmarks = c(0.5, 1.5), replicates = 20, seed = 1,
                        slice = "m")
  exposed <- result[result$arm == "exposed" & result$from == "a", ]
  expect_equal(exposed$qualifying, c("a", "b", "a", "b"))
  expect_equal(unique(result$arm[result$from == "b"]), "exposed")
  expect_error(call_kind("markov_test", moves, states = c("a", "b"),
                           transitions = list(c("a", "a")), landmarks = 1,
                           replicates = 0, seed = 1),
               "to itself", class = "epistat_input_error")
})

test_that("the Kitagawa parts add to the gap", {
  people <- data.frame(
    value = c(1, 1, 0, 0, 1, 1, 0, 0, 1),
    school = c("short", "short", "short", "long", "short", "long", "long",
               "long", "rare"),
    exposed = rep(c(TRUE, FALSE), c(4, 5)),
    family = c(0L, 0L, 1L, 2L, 3L, 4L, 4L, 5L, 6L)
  )
  result <- call_kind("kitagawa", people, value = "value", by = "school", replicates = 50,
                     seed = 1)
  expect_equal(result$reference, c("comparator", "exposed"))
  expect_equal(result$composition + result$rate + result$unmatched,
               result$gap)
  expect_error(call_kind("kitagawa", people, value = "value", by = "school",
                        replicates = 0, seed = 1, cancellation = -1),
               "cancellation", class = "epistat_input_error")
})

test_that("the equity puts the reference first", {
  i <- 0:119
  people <- data.frame(
    time = 1 + (i * 7 %% 11) * 0.5 - ifelse(i %% 3 == 0, 0.6, 0),
    event = as.integer(i %% 4 != 1),
    exposed = i %% 3 == 0,
    family = i %/% 2L,
    region = ifelse(i < 60, "east", "west"),
    condition = ifelse(i %% 3 == 0, c("heart", "lung")[i %% 2 + 1], NA)
  )
  result <- call_kind("equity", people, ages = 4, replicates = 20, seed = 1,
                   axis = "region", mix = "condition", min_level_exposed = 5,
                   min_group_exposed = 2, reference = "west")
  expect_equal(result$level, c("west", "east"))
  expect_equal(result$status, c("reference", "standardised"))
  expect_true(is.na(result$gap[1]))
  expect_error(call_kind("equity", people, ages = 4, replicates = 0, seed = 1,
                      axis = "region", mix = "region", min_level_exposed = 5,
                      min_group_exposed = 2),
               "also the axis", class = "epistat_input_error")
})

test_that("the within-family model keeps families of two", {
  siblings <- data.frame(
    value = c(1, 0, 0, 1, 1, 0, 0, 0, 1),
    exposed = c(TRUE, FALSE, TRUE, FALSE, TRUE, FALSE, FALSE, TRUE, TRUE),
    year = c(1990, 1992, 1991, NA, 1993, 1995, 1990, 1994, 1999),
    family = c(0L, 0L, 1L, 1L, 2L, 2L, 3L, 3L, 4L)
  )
  result <- call_kind("within_family", siblings, value = "value",
                          terms = c("exposed", "year"), replicates = 20,
                          seed = 1)
  expect_equal(result$term, c("exposed", "year"))
  expect_equal(result$people, c(6, 6))
  expect_equal(result$dropped, c(1, 1))
  expect_error(call_kind("within_family", siblings, value = "value", terms = "value",
                             replicates = 0, seed = 1),
               "also the value", class = "epistat_input_error")
})

test_that("the negative control writes levels, then pools, then contrasts", {
  people <- data.frame(
    value = c(1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0),
    group = c("a", "a", "a", "b", "b", "c", rep(NA, 6)),
    exposed = rep(c(TRUE, FALSE), each = 6),
    family = 0:11,
    sex = rep(c("f", "m"), 6)
  )
  result <- call_kind("negative_control", people, value = "value", by = "group",
                             stratum = "sex",
                             shares = c(a = 0.5, b = 0.3, c = 0.2),
                             pools = list(ab = c("a", "b")),
                             contrasts = list(ab_minus_all = c("ab", "standardised")),
                             replicates = 20, seed = 1)
  expect_equal(result$kind, c(rep("level", 3), "pool", "pool", "contrast"))
  expect_equal(result$scope, c("a", "b", "c", "standardised", "ab",
                               "ab_minus_all"))
  expect_error(call_kind("negative_control", people, value = "value", by = "group",
                                replicates = 0, seed = 1,
                                contrasts = list(x = c("ab", "standardised"))),
               "is not a pool", class = "epistat_input_error")
})

test_that("the sequence typology writes types, then stability", {
  courses <- c("aaabbb", "aaaaab", "accccc", "abbbbb", "cccccc")
  people <- data.frame(
    sequence = courses[(0:59) %% 5 + 1],
    exposed = (0:59) %% 3 == 0,
    family = (0:59) %/% 2
  )
  result <- call_kind("sequence_typology", people, k = 3, distance = "hamming",
                              replicates = 20, seed = 1,
                              stability_replicates = 5)
  expect_equal(result$part, c(rep("type", 3), rep("stability", 3)))
  expect_equal(result$k[result$part == "stability"], c(2, 3, 4))
  expect_error(call_kind("sequence_typology", people, k = 3, distance = "lcs",
                                 replicates = 0, seed = 1),
               "parameter distance", class = "epistat_input_error")
})

test_that("the typology checks null models, refits and a reference", {
  courses <- c("aaabbb", "aaaaab", "accccc", "abbbbb", "cccccc")
  people <- data.frame(
    sequence = courses[((0:59) * 7) %/% 3 %% 5 + 1],
    exposed = (0:59) %% 3 == 0,
    family = (0:59) %/% 2
  )
  result <- call_kind("sequence_typology", people, k = 3, distance = "dhd",
                              replicates = 0, seed = 1,
                              null_replicates = 10, null_types = 3,
                              quality_types = 2:3,
                              sensitivity_distance = "om",
                              assignments = TRUE)
  expect_equal(result$part, c(rep("type", 3), rep("null", 4),
                              rep("quality", 2), "distance",
                              rep("assignment", 60)))
  nulls <- result[result$part == "null", ]
  expect_equal(nulls$null_model, c("state_independence", "first_order_markov",
                                   "randomised_sequencing",
                                   "randomised_duration"))
  expect_equal(nulls$replicates + nulls$degenerate, rep(10, 4))
  types <- result$type[result$part == "assignment"]
  people$reference <- ifelse((0:59) %% 6 == 0, NA_integer_, as.integer(types))
  agreement <- call_kind("sequence_typology", people, k = 3, distance = "dhd",
                                 replicates = 0, seed = 1)
  agreement <- agreement[agreement$part == "agreement", ]
  expect_equal(c(agreement$adjusted_rand, agreement$share_agreeing,
                 agreement$people), c(1, 1, 50))
  expect_error(call_kind("sequence_typology", people, k = 3, distance = "dhd",
                                 replicates = 0, seed = 1, null_types = 1),
               "null_types", class = "epistat_input_error")
})

test_that("every kind is described", {
  expect_true("combine" %in% kinds())
  for (kind in kinds()) {
    description <- describe(kind)
    expect_identical(description$kind, kind)
    expect_gt(length(description$params), 0L)
  }
  expect_error(describe("no_such_kind"), class = "epistat_unsupported_error")
})

test_that("frames pass by name", {
  earlier <- data.frame(key = c("a", "b"), estimate = c(0.25, 0.05))
  earlier$draws <- list(c(0.1, 0.2, 0.3, 0.4), c(0, 0.1, NA, 0.1))
  earlier <- nanoarrow::as_nanoarrow_array_stream(
    earlier,
    schema = nanoarrow::na_struct(list(
      key = nanoarrow::na_string(), estimate = nanoarrow::na_double(),
      draws = nanoarrow::na_list(nanoarrow::na_double())
    ))
  )
  params <- list(combinations = list(list(key = "a-b", rule = "difference",
                                          of = c("a", "b"))))
  result <- estimate("combine", list(estimates = earlier), params)
  expect_identical(result$estimate, 0.25 - 0.05)
  expect_identical(result$draws[[1]], c(0.1 - 0, 0.2 - 0.1, NA, 0.4 - 0.1))
  expect_identical(result$replicates, 3)
})
