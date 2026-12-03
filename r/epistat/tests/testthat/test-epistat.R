frame <- data.frame(
  time = c(1, 2, 3, 4, 5, 6, 2.5, 3.5),
  event = c(1L, 0L, 2L, 1L, 0L, 1L, 1L, 0L),
  exposed = rep(c(TRUE, FALSE), each = 4),
  family = c(0L, 1L, 2L, 3L, 4L, 5L, 6L, 6L),
  sex = c("m", "f", "m", "f", "m", "f", "m", "f")
)

test_that("the result has a row per cell and age", {
  result <- risk_difference(frame, ages = c(2, 4, 10), replicates = 50, seed = 1,
                            by = "sex")
  expect_named(result, c("axis", "level", "age", "estimate", "lower", "upper",
                         "horizon"))
  expect_equal(result$level, rep(c("overall", "f", "m"), each = 3))
  male <- result[result$level == "m" & result$age == 10, ]
  expect_equal(male$horizon, 5)
  expect_true(is.na(male$estimate) && is.na(male$lower) && is.na(male$upper))
})

test_that("a factor keeps the order of its levels", {
  sexed <- transform(frame, sex = factor(sex, levels = c("m", "f")))
  result <- risk_difference(sexed, ages = 2, replicates = 0, seed = 1, by = "sex")
  expect_equal(result$level, c("overall", "m", "f"))
})

test_that("events held as doubles give the same numbers as integers", {
  as_double <- transform(frame, event = as.double(event))
  expect_identical(
    risk_difference(as_double, ages = c(2, 4), replicates = 20, seed = 9),
    risk_difference(frame, ages = c(2, 4), replicates = 20, seed = 9)
  )
})

test_that("a seed above 2^53 can be given as digits", {
  result <- risk_difference(frame, ages = 2, replicates = 5, seed = "18446744073709551615",
                            draws = TRUE)
  expect_length(result$draws[[1]], 5)
})

test_that("refusals are conditions of the package's classes", {
  missing <- transform(frame, time = replace(time, 3, NA))
  expect_error(risk_difference(missing, ages = 2, replicates = 0, seed = 1),
               "column time has a null in row 2", class = "epistat_input_error")
  expect_error(estimate("cox", frame, list()), class = "epistat_unsupported_error")
  expect_error(read_spec("[spec]\nversion = \"1\"\n"), "^spec.version: ",
               class = "epistat_spec_error")
})

test_that("a nanoarrow stream gives what its data frame gives", {
  stream <- nanoarrow::as_nanoarrow_array_stream(frame)
  expect_identical(
    risk_difference(stream, ages = c(2, 4), replicates = 20, seed = 9),
    risk_difference(frame, ages = c(2, 4), replicates = 20, seed = 9)
  )
})

example <- file.path(
  testthat::test_path(), "..", "..", "..", "..",
  "crates", "epistat-bindings", "tests", "data", "example.toml"
)

test_that("a per-cell draw and a slice move the draws only", {
  args <- list(frame, ages = c(2, 4, 10), replicates = 50, seed = 1,
               by = "sex", draws = TRUE)
  shared <- do.call(risk_difference, args)
  per_cell <- do.call(risk_difference, c(args, draw = "per_cell"))
  sliced <- do.call(risk_difference,
                    c(args, draw = "per_cell", slice = "study:{axis}:outcome"))
  expect_identical(shared$estimate, per_cell$estimate)
  expect_false(identical(shared$draws, per_cell$draws))
  expect_false(identical(per_cell$draws, sliced$draws))
})

test_that("the plan lists each call with its parameters", {
  skip_if_not(file.exists(example))
  calls <- plan(example)
  main <- Filter(function(c) c$estimand == "main_risk", calls)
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
