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
  stopifnot(is.character(source), length(source) == 1L)
  text <- if (!grepl("\n", source, fixed = TRUE) && file.exists(source)) {
    paste(readLines(source, encoding = "UTF-8", warn = FALSE), collapse = "\n")
  } else {
    source
  }
  result <- raise_if_refused(spec_json(text, arm))
  jsonlite::fromJSON(result$value, simplifyVector = FALSE)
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
#' In each replicate one weight per cluster of the whole frame is drawn and
#' applied to every cell, so the draws of different cells depend on each
#' other through the clusters they share.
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
                            level = 0.95, by = character(), draws = FALSE) {
  estimate("risk_difference", frame, list(
    ages = as.list(as.double(ages)),
    cause = cause,
    replicates = replicates,
    seed = seed,
    level = level,
    by = as.list(as.character(by)),
    draws = draws
  ))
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
    bits <- as.integer(nanoarrow::convert_buffer(array$buffers[[1L]]))
    index <- start + seq_len(length) - 1L
    present <- bitwAnd(bits[index %/% 8L + 1L], bitwShiftL(1L, index %% 8L)) != 0L
  }
  lapply(seq_len(length), function(i) {
    if (!present[[i]]) return(NULL)
    values[(offsets[[start + i]] + 1L):offsets[[start + i + 1L]]]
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
