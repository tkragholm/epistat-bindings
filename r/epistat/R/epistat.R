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
  nanoarrow::convert_array_stream(out)
}

#' Aalen-Johansen risk difference with a clustered bootstrap
#'
#' The risk difference in the cumulative incidence of `cause`, exposed minus
#' comparator, for the whole frame and for each level of each `by` column,
#' at each of `ages`.
#'
#' The frame has one row per person: `time` (exit time from a common
#' origin), `event` (cause of exit, 0 for censoring), `exposed` (logical),
#' `family` (the bootstrap's cluster, a code from 0) and, optionally,
#' `weight`. Missing values are refused, not dropped.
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
                            draw = "shared", slice = NULL, overall = TRUE) {
  params <- list(
    ages = as.list(as.double(ages)),
    cause = cause,
    replicates = replicates,
    seed = seed,
    level = level,
    by = as.list(as.character(by)),
    draws = draws,
    draw = draw,
    overall = overall
  )
  if (!is.null(slice)) params$slice <- slice
  estimate("risk_difference", frame, params)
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
