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
