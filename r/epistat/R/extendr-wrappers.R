# The .Call wrappers of the Rust functions in src/rust/src/lib.rs, written by
# hand so that an install builds the crate once.

#' @usage NULL
#' @useDynLib epistat, .registration = TRUE
NULL

spec_json <- function(text, arm) .Call(wrap__spec_json, text, arm)

plan_json <- function(text, arm) .Call(wrap__plan_json, text, arm)

estimate_streams <- function(kind, names, frames, params, out) {
  .Call(wrap__estimate_streams, kind, names, frames, params, out)
}

kinds_list <- function() .Call(wrap__kinds_list)

describe_json <- function(kind) .Call(wrap__describe_json, kind)
