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

#' Run one estimator
#'
#' @param kind The estimator, one of [kinds()], named as the estimand kind of
#'   the specification.
#' @param frames The frames the estimator reads: a named list of frames, by
#'   the names [describe()] gives them, or one frame, which is passed as the
#'   estimator's first frame. A frame is a data frame, or anything
#'   [nanoarrow::as_nanoarrow_array_stream()] accepts.
#' @param params A named list of the estimator's parameters. A vector or a
#'   list given where the parameters' schema in [describe()] has an array is
#'   an array, even of length one; any other value of length one is a single
#'   value. A parameter left out takes its default, where it has one.
#' @return A data frame. Undefined values are `NA`.
#' @details A frame or parameter the estimator refuses raises an error of
#'   class `epistat_input_error`, and a kind this version does not run one of
#'   class `epistat_unsupported_error`. A fit whose result cannot be trusted
#'   raises one of class `epistat_refused_error`, an estimand the frame leaves
#'   undefined one of class `epistat_undefined_error`, and a computation that
#'   failed on the frame one of class `epistat_numerical_error`. Each also has
#'   the class `epistat_<kind>`, such as `epistat_refused`, and, when the
#'   error comes from epistat, the class of its concept, such as
#'   `epistat_fit_not_converged`, with the concept's code, such as
#'   `"fit.not_converged"`, as its `code`. All inherit from `epistat_error`.
#' @examples
#' kind <- kinds()[[1]]
#' vapply(describe(kind)$inputs[[1]]$columns, function(x) x$name, "")
#' @export
estimate <- function(kind, frames, params = list()) {
  single <- is.data.frame(frames) || !is.list(frames) ||
    inherits(frames, "nanoarrow_array_stream")
  if (single) {
    first <- describe(kind)$inputs[[1L]]$name
    frames <- list(frames)
    names(frames) <- first
  }
  stopifnot(!is.null(names(frames)), all(nzchar(names(frames))))
  streams <- lapply(frames, nanoarrow::as_nanoarrow_array_stream)
  out <- nanoarrow::nanoarrow_allocate_array_stream()
  raise_if_refused(estimate_streams(kind, names(frames), unname(streams),
                                    toml(as_arrays(kind, params)), out))
  convert_result(out)
}

# The parameters with each value the parameters' JSON schema declares an
# array made a list, in nested tables too, so that a vector of length one is
# written as an array.
as_arrays <- function(kind, params) {
  stopifnot(is.list(params))
  if (length(params) == 0L) return(params)
  schema <- describe(kind)$schema
  as_schema(params, schema, schema[["$defs"]])
}

as_schema <- function(x, node, defs) {
  if (is.null(x) || is.null(node)) return(x)
  if (!is.null(node[["$ref"]])) {
    node <- defs[[sub(".*/", "", node[["$ref"]])]]
  }
  options <- c(node$anyOf, node$oneOf)
  if (length(options) > 0L) {
    typed <- Filter(function(o) !identical(o$type, "null"), options)
    if (length(typed) == 1L) return(as_schema(x, typed[[1L]], defs))
    return(x)
  }
  if ("array" %in% unlist(node$type)) {
    items <- if (is.list(x)) x else as.list(x)
    return(lapply(items, as_schema, node = node$items, defs = defs))
  }
  if (is.list(x) && !is.null(names(x)) && !is.null(node$properties)) {
    for (name in intersect(names(x), names(node$properties))) {
      x[[name]] <- as_schema(x[[name]], node$properties[[name]], defs)
    }
  }
  x
}

#' The estimators
#'
#' @return A character vector of the kinds [estimate()] runs.
#' @export
kinds <- function() {
  kinds_list()
}

#' What an estimator reads and returns
#'
#' @param kind The estimator, one of [kinds()].
#' @return A list: `kind` and `summary`; `inputs`, the frames it reads, each
#'   with its `name`, what a `row` is and its `columns`; `params`, each with
#'   its `name`, `type`, whether it is `required`, its `default` and `doc`;
#'   `schema`, the JSON schema of the parameters; `result`, the columns of
#'   the result; and `convention`, `"long"` for a result of identity columns,
#'   `estimate`, `lower`, `upper`, counts and `draws`. A column name in angle
#'   brackets, such as `<by>`, stands for the columns a parameter names.
#' @examples
#' str(describe(kinds()[[1]])$params)
#' @export
describe <- function(kind) {
  result <- raise_if_refused(describe_json(kind))
  jsonlite::fromJSON(result$value, simplifyVector = FALSE)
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

# A refusal as a condition with the class of its concept, such as
# `epistat_fit_not_converged`, when it has one, then those of its kind,
# `epistat_<kind>_error` and `epistat_<kind>`, and `epistat_error`. The
# condition's `code` is the concept's code, or NULL.
raise_if_refused <- function(result) {
  if (!is.null(result$error)) {
    concept <- if (is.null(result$code)) {
      character()
    } else {
      paste0("epistat_", gsub(".", "_", result$code, fixed = TRUE))
    }
    stop(structure(
      class = c(concept, paste0("epistat_", result$kind, "_error"),
                paste0("epistat_", result$kind), "epistat_error",
                "error", "condition"),
      list(message = result$error, call = NULL, code = result$code)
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
