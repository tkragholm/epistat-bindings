"""Epidemiological methods from the epistat Rust crates.

Each estimator is one call: a whole frame in and one frame out. A frame is
any object of the Arrow PyCapsule interface, such as a Polars, pyarrow or
DuckDB frame, read without a copy. The result is an :class:`ArrowFrame`, an
object of the same interface, which the caller hands to the library it uses:
``polars.DataFrame(result)`` or ``pyarrow.table(result)``. The package
depends on no frame library.

The R package ``epistat`` makes the same calls through the same Rust code, so
the same frame gives the same numbers in both.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from epistat._native import KINDS, ArrowFrame, InputError, SpecError, UnsupportedError
from epistat._native import call as _call
from epistat._native import plan_spec as _plan_spec
from epistat._native import read_spec as _read_spec

__all__ = [
    "KINDS",
    "ArrowFrame",
    "InputError",
    "SpecError",
    "UnsupportedError",
    "concordance",
    "e_value",
    "equity",
    "estimate",
    "heterogeneity",
    "kitagawa",
    "markov_test",
    "mean_difference",
    "negative_control",
    "outcome_gap",
    "prevalence_rank_sets",
    "plan",
    "rank_sets",
    "read_spec",
    "risk_difference",
    "risk_ratio",
    "sequence_typology",
    "state_occupation",
    "weights_recomputed",
    "within_family",
]


def read_spec(source: str | Path, *, arm: str | None = None) -> dict[str, Any]:
    """Read and check a study specification.

    Parameters
    ----------
    source : str or Path
        A path to the specification's TOML file, or its text.
    arm : str, optional
        Return the specification of this arm: the study's specification with
        the arm's keys changed.

    Returns
    -------
    dict
        The checked specification.

    Raises
    ------
    SpecError
        Naming the dotted path of the key that is not valid.
    """
    text = Path(source).read_text(encoding="utf-8") if _is_path(source) else str(source)
    return json.loads(_read_spec(text, arm))


def plan(source: str | Path, *, arm: str | None = None) -> list[dict[str, Any]]:
    """List the calls a study specification implies.

    Each call is a dict with the ``estimand`` it belongs to, its ``kind``, the
    ``outcome`` whose frame it reads, the outcome's ``label`` in its reporting
    set, the ``reporting_age`` to which the frame's cohorts are observed in
    full (None for every cohort), the subgroup ``axis`` of a call per axis,
    the ``columns`` the frame must have, its ``params``, whether it ``runs``
    in this version, and a ``note``. The parameters come from the
    specification: ages from the outcome's ``reported_at``, replicates, seed
    and level from ``[inference]``, and a ``slice`` that names the call's
    seeds. Run a call with ``estimate(call["kind"], frame, call["params"])``.

    Parameters
    ----------
    source : str or Path
        A path to the specification's TOML file, or its text.
    arm : str, optional
        Plan the estimands this arm runs, on the arm's specification.

    Returns
    -------
    list of dict
        One entry per call, in the order of the estimands' names. An estimand
        of a kind this version does not run is listed with ``runs`` false.

    Raises
    ------
    SpecError
        When the specification is not valid or names no such arm.
    """
    text = Path(source).read_text(encoding="utf-8") if _is_path(source) else str(source)
    return json.loads(_plan_spec(text, arm))


def _is_path(source: str | Path) -> bool:
    return isinstance(source, Path) or ("\n" not in source and Path(source).is_file())


def estimate(kind: str, frame: Any, params: Mapping[str, Any]) -> ArrowFrame:
    """Run one coarse call.

    Parameters
    ----------
    kind : str
        The call, one of ``KINDS``, named as the estimand kind of the
        specification.
    frame : frame
        Any object with ``__arrow_c_stream__``, or ``__arrow_c_array__`` for
        a single batch.
    params : mapping
        The call's parameters.

    Returns
    -------
    ArrowFrame
        The result, for ``polars.DataFrame(result)``, ``pyarrow.table(result)``
        or any other Arrow library. Undefined values are null.
    """
    return _call(kind, frame, _toml(params))


def concordance(
    frame: Any,
    *,
    classifications: Sequence[str],
    replicates: int,
    seed: int,
    level: float = 0.95,
    by: str | None = None,
    slice: str | None = None,
    draws: bool = False,
    min_sensitivity: float | None = None,
    min_kappa: float | None = None,
) -> ArrowFrame:
    """Agreement of classifications with a reference, with a pairs cluster bootstrap.

    The frame has one row per person: ``reference`` (Boolean), each of
    ``classifications`` (Boolean), ``family`` (the bootstrap's cluster, a
    code) and, with ``by``, a grouping column whose null puts a row in no
    group. Each slice, all rows and then each group, is its own bootstrap
    over its own clusters, and a slice without a reference case gives no row.

    The result has one row per slice and classification: ``level``
    (``"overall"`` for all rows), ``classification``, the cells
    ``true_positives``, ``false_negatives``, ``false_positives`` and
    ``true_negatives``, ``sensitivity``, ``specificity``,
    ``positive_predictive_value``, ``negative_predictive_value`` and
    ``kappa``, each null where undefined, and the percentile intervals of the
    sensitivity and kappa in ``_lower`` and ``_upper`` columns, over the
    replicates in which each is defined. With ``min_sensitivity`` or
    ``min_kappa``, ``adequate`` follows: whether the sensitivity and kappa
    are at least those thresholds, false where a measure checked is null.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    classifications : sequence of str
        The columns compared with ``reference``.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draws.
    level : float, default 0.95
        Coverage of the intervals.
    by : str, optional
        The grouping column.
    slice : str, optional
        Name the seeds by this slice of ``seed``: all rows take
        ``"{slice}:overall"`` and a group ``"{slice}:{level}"``.
    draws : bool, default False
        Also return the defined replicates in ``sensitivity_draws`` and
        ``kappa_draws``.
    min_sensitivity : float, optional
        The least sensitivity of an adequate classification, from 0 to 1.
    min_kappa : float, optional
        The least kappa of an adequate classification, from -1 to 1.
    """
    params: dict[str, Any] = {
        "classifications": list(classifications),
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "draws": draws,
    }
    if by is not None:
        params["by"] = by
    if slice is not None:
        params["slice"] = slice
    if min_sensitivity is not None:
        params["min_sensitivity"] = min_sensitivity
    if min_kappa is not None:
        params["min_kappa"] = min_kappa
    return estimate("concordance", frame, params)


def kitagawa(
    frame: Any,
    *,
    value: str,
    by: str,
    replicates: int,
    seed: int,
    level: float = 0.95,
    slice: str | None = None,
    cancellation: float = 0.01,
    places: int = 15,
) -> ArrowFrame:
    """The gap between the arms in a weighted mean, split by the levels of a variable.

    The Kitagawa decomposition: the exposed-minus-comparator gap in the mean
    of ``value`` splits, over the levels of ``by`` both arms hold, into a
    composition part (the arms' different shares of the levels) and a rate
    part (their different means within levels), once at the comparators'
    means and once at the exposed means. The levels one arm holds alone are
    the unmatched part, so the parts add to the gap. A pairs cluster
    bootstrap over ``family`` gives the intervals, each replicate splitting
    the gap of its own draw.

    The frame has one row per person: ``value`` (a null is not observed),
    ``by`` (a null is no level), ``exposed``, ``family`` and, optionally,
    ``weight``.

    The result has a row per reference, ``comparator`` and ``exposed``:
    ``gap``, ``composition``, ``rate``, ``unmatched``, ``composition_share``,
    the level and arm counts, the intervals ``gap_lower`` to ``rate_upper``
    and ``replicates``. No row when an arm has no weight.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    value : str
        The column whose mean is compared.
    by : str
        The column of the levels.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draws.
    level : float, default 0.95
        Coverage of the intervals.
    slice : str, optional
        Seed the draws with this slice of ``seed``.
    cancellation : float, default 0.01
        The composition share is withheld when the gap is at most this
        fraction of ``|composition| + |rate|``.
    places : int, default 15
        Decimals of the fixed-point sums of the point.
    """
    params: dict[str, Any] = {
        "value": value,
        "by": by,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "cancellation": float(cancellation),
        "places": places,
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("kitagawa", frame, params)


def markov_test(
    frame: Any,
    *,
    states: Sequence[str],
    transitions: Sequence[tuple[str, str]],
    landmarks: Sequence[float],
    replicates: int,
    seed: int,
    slice: str | None = None,
) -> ArrowFrame:
    """The Titman-Putter test of the Markov property for transitions, in each arm.

    The frame has one row per person and stay: ``id``, ``start`` and
    ``stop``, ``from`` (the state of the stay, one of ``states``), ``to`` (the
    state entered at ``stop``; any other value ends follow-up) and
    ``exposed``. The test is unweighted. A stay of no length is joined to the
    stay it ends, and a return in another state after a gap is a new entry.

    For each transition and arm the qualifying states are its origin and
    every state a stay of the arm ends in the origin from. The result has one
    row per transition, arm, landmark and qualifying state: ``trace``,
    ``variance``, ``normalised_trace`` (null where the variance is 0),
    ``events_after``, ``occupied``, and the state's ``statistic`` and
    ``p_value`` from a wild bootstrap. A transition has no rows in an arm
    where it never happens.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    states : sequence of str
        The state space.
    transitions : sequence of (str, str)
        The transitions tested, as (from, to).
    landmarks : sequence of float
        Landmark times, on the time axis of the stays.
    replicates : int
        Wild bootstrap replicates, 0 for none.
    seed : int
        Root seed of the multipliers.
    slice : str, optional
        Name the seeds by this slice of ``seed``: a transition in an arm takes
        ``"{slice}|{from}|{to}|True"`` for the exposed and ``...|False`` for
        the comparators.
    """
    params: dict[str, Any] = {
        "states": list(states),
        "transitions": [[str(a), str(b)] for a, b in transitions],
        "landmarks": [float(landmark) for landmark in landmarks],
        "replicates": replicates,
        "seed": seed,
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("markov_test", frame, params)


def mean_difference(
    frame: Any,
    *,
    values: Sequence[str],
    replicates: int,
    seed: int,
    ages: Sequence[float] = (),
    level: float = 0.95,
    quantiles: Sequence[float] = (),
    cumulative: bool = False,
    by: Sequence[str] = (),
    overall: bool = True,
    stratum: Sequence[str] = (),
    slice: str | None = None,
    draws: bool = False,
    margins: str | None = None,
) -> ArrowFrame:
    """Weighted mean and quantile differences between the arms, by cell and age.

    The frame has one row per person, or per person and age: each of
    ``values`` (double, integer or Boolean, null where not observed),
    ``age`` (with ``ages``), ``weight`` (optional, 1 when absent),
    ``exposed``, ``family`` (the bootstrap's cluster: a code from 0, or a
    label) and the ``by`` and ``stratum`` columns. A cell is the whole frame
    or a level of a ``by`` column, formed as in :func:`risk_difference`. The
    rows of a cell at one of ``ages`` form its window, or all its rows
    without ``ages``.
    The draws reweight the clusters of the whole frame with fractional
    random weights, the same in every cell and statistic, and a row whose
    value is not observed still has its cluster drawn.

    The result has, per value, cell and age at which both arms have an
    observed value, a row for the mean and one per quantile, and with
    ``cumulative`` a row per cell for the mean differences summed over those
    ages: ``axis`` and ``level`` (``"overall"`` for the whole frame), ``value``,
    ``statistic`` (``"mean"``, ``"quantile"`` or ``"cumulative_mean"``),
    ``probability``, ``age``, ``n_exposed``, ``n_comparator``, ``exposed``
    and ``comparator`` (each arm's statistic), ``estimate``, ``lower``,
    ``upper``, ``replicates`` (the defined draws) and ``ages`` (the ages a
    sum covers).

    With ``margins`` naming an amount ``y``, whose columns ``y_zero`` (1
    where ``y`` is 0 or less, else 0) and ``y_positive`` (``y`` where above
    0, else null) are among ``values``, the result also splits the mean
    difference of ``y`` at each cell and age into the extensive part, the
    difference in the share with any times the comparators' mean among
    those with some, and the intensive part, the exposed share with any
    times the difference in that mean: rows with ``value`` ``y`` and
    ``statistic`` ``"extensive"`` or ``"intensive"``. Each part's interval
    is that of the mean difference it scales, times the factor.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    values : sequence of str
        The value columns.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draws.
    ages : sequence of float, default ()
        The ages, each a window of each cell; none for one window per cell.
    level : float, default 0.95
        Coverage of the intervals.
    quantiles : sequence of float, default ()
        Probabilities of the quantiles compared, each in [0, 1].
    cumulative : bool, default False
        Also sum the mean differences over the ages.
    by : sequence of str, default ()
        Subgroup axes, each a column.
    overall : bool, default True
        Include the whole frame as a cell.
    stratum : sequence of str, default ()
        Stratum columns of a standardised comparison.
    slice : str, optional
        Seed the draws with this slice of ``seed``.
    draws : bool, default False
        Also return the defined draws in ``draws``.
    margins : str, optional
        The amount whose mean difference is split into its parts.
    """
    params: dict[str, Any] = {
        "values": list(values),
        "ages": [float(age) for age in ages],
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "quantiles": [float(p) for p in quantiles],
        "cumulative": cumulative,
        "by": list(by),
        "overall": overall,
        "stratum": list(stratum),
        "draws": draws,
    }
    if slice is not None:
        params["slice"] = slice
    if margins is not None:
        params["margins"] = margins
    return estimate("mean_difference", frame, params)


def equity(
    frame: Any,
    *,
    ages: Sequence[float],
    replicates: int,
    seed: int,
    axis: str,
    mix: str,
    min_level_exposed: int,
    min_group_exposed: int,
    reference: str | None = None,
    cause: int = 1,
    level: float = 0.95,
    stratum: Sequence[str] = (),
    slice: str | None = None,
) -> ArrowFrame:
    """The effect at each level of an axis, at its own and at a reference level's mix of groups.

    For each level of ``axis`` the comparators are weighted to the level's
    exposed within each stratum, and the weighted Aalen-Johansen incidences
    of ``cause`` give the risk difference and ratio at each age. Within the
    groups of ``mix`` the same estimator gives the group differences, and
    with the shares of the level's exposed in each group the effect at the
    level's own mix and at the reference level's. The gap to the reference
    splits into a case-mix part and a part within groups. A level with fewer
    than ``min_level_exposed`` exposed or comparators has its own difference
    and ratio only, and a group with fewer than ``min_group_exposed`` exposed
    in a standardised level is pooled. Every estimate comes from one shared
    draw of fractional random cluster weights over ``family``.

    The share of people in a status at one age is the same call on a frame
    with that age as ``time`` and ``event`` 1 where the status holds.

    The frame has one row per person: ``time``, ``event`` (0 censored),
    ``exposed``, ``family``, the ``axis`` and ``mix`` columns (a null is no
    level or group) and the ``stratum`` columns.

    The result has one row per level and age, the reference first: the
    level, the reference, the age, the status of the standardisation, the
    counts, the arm incidences ``exposed`` and ``comparator``,
    ``mix_groups``, and each estimate with ``_lower`` and ``_upper``:
    ``difference``, ``risk_ratio``, ``own_mix_difference``,
    ``standardised_difference``, ``standardised_risk_ratio``, ``gap``,
    ``case_mix``, ``within_group``, ``case_mix_share``,
    ``ratio_to_reference`` and ``standardised_ratio_to_reference``; then
    ``replicates``.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    ages : sequence of float
        The ages the incidences are read at.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draw.
    axis : str
        The column of the levels.
    mix : str
        The column of the groups.
    min_level_exposed, min_group_exposed : int
        The thresholds of standardisation and pooling.
    reference : str, optional
        The reference level; the first level with an exposed person when
        absent.
    cause : int, default 1
        The cause whose incidence is estimated.
    level : float, default 0.95
        Coverage of the intervals.
    stratum : sequence of str
        The columns of the strata the comparators are weighted within.
    slice : str, optional
        Seed the draw with this slice of ``seed``.
    """
    params: dict[str, Any] = {
        "ages": [float(age) for age in ages],
        "cause": cause,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "axis": axis,
        "mix": mix,
        "min_level_exposed": min_level_exposed,
        "min_group_exposed": min_group_exposed,
        "stratum": list(stratum),
    }
    if reference is not None:
        params["reference"] = reference
    if slice is not None:
        params["slice"] = slice
    return estimate("equity", frame, params)


def heterogeneity(
    frame: Any,
    *,
    ages: Sequence[float],
    replicates: int,
    seed: int,
    axis: str,
    low: str,
    high: str,
    cause: int = 1,
    level: float = 0.95,
    scales: Sequence[str] = ("difference", "ratio"),
    stratum: Sequence[str] = (),
    slice: str | None = None,
    draws: bool = False,
) -> ArrowFrame:
    """Whether the effect differs between two levels of an axis.

    The frame is that of :func:`risk_difference` with the ``axis`` column.
    The two levels' arms are those of :func:`risk_ratio` under the shared
    draw, and each replicate's contrasts are formed from that replicate's
    four incidences: the difference of the levels' risk differences, low
    minus high, and the ratio of their risk ratios, low over high.

    The result has one row per age: ``age``; for the difference scale
    ``low_difference``, ``high_difference``, ``difference``,
    ``difference_lower``, ``difference_upper`` and ``difference_p_value``;
    for the ratio scale ``low_ratio`` and ``high_ratio`` with their
    intervals, ``ratio``, ``ratio_lower``, ``ratio_upper`` and
    ``ratio_p_value``; then ``horizon`` and ``replicates``. A p-value is the
    two-sided bootstrap p-value against no difference or a ratio of one.
    With ``draws`` the defined draws follow in ``difference_draws`` and
    ``ratio_draws``.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    ages : sequence of float
        Ages at which the incidences are read.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draw.
    axis : str
        The column whose levels are compared.
    low, high : str
        The level whose effect comes first, and the one it is compared with.
    cause : int, default 1
        The event code whose incidence is estimated.
    level : float, default 0.95
        Coverage of the intervals.
    scales : sequence of str, default ("difference", "ratio")
        The scales of the comparison.
    stratum : sequence of str, default ()
        Stratum columns of a standardised comparison.
    slice : str, optional
        Seed the draw with this slice of ``seed``.
    draws : bool, default False
        Also return the defined draws.
    """
    params: dict[str, Any] = {
        "ages": [float(age) for age in ages],
        "cause": cause,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "axis": axis,
        "low": low,
        "high": high,
        "scales": list(scales),
        "stratum": list(stratum),
        "draws": draws,
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("heterogeneity", frame, params)


def e_value(frame: Any, *, ages: Sequence[float] = ()) -> ArrowFrame:
    """E-values of risk ratios and of the limits of their intervals.

    The frame is the result of :func:`risk_ratio`, or any frame with
    ``ratio``, ``ratio_lower`` and ``ratio_upper``, optionally ``exposed``
    and ``comparator`` (each arm's incidence), ``age``, ``axis`` and
    ``level``. A null is an undefined estimate.

    The result has a row per row of the frame, or per row at one of
    ``ages``: the cell and age columns the frame has, ``ratio`` with its
    limits, ``e_value``, ``e_value_limit`` (1 when the interval holds one,
    otherwise the E-value of the limit nearer one), and with the arms
    ``complement_ratio`` (the ratio of not having the outcome) and
    ``e_value_complement``.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    ages : sequence of float, default ()
        Keep only the rows at these ages.
    """
    return estimate("e_value", frame, {"ages": [float(age) for age in ages]})


def outcome_gap(
    frame: Any,
    *,
    classifications: Sequence[str],
    replicates: int,
    seed: int,
    level: float = 0.95,
    slice: str | None = None,
    draws: bool = False,
) -> ArrowFrame:
    """The mean outcome of the reference cases a classification misses minus those it finds.

    The frame is that of :func:`concordance` with ``outcome``, Boolean or
    double, null where it is not observed. Only reference cases with an
    observed outcome enter the means; every cluster of the frame is drawn.
    Each classification is its own pairs cluster bootstrap.

    The result has one row per classification that misses one such case and
    finds another: ``classification``, ``n_missed`` and ``n_found``,
    ``missed`` and ``found`` (each group's mean), ``estimate`` (their
    difference), ``lower`` and ``upper`` (its percentile interval) and
    ``replicates``, the replicates in which both groups are drawn.

    Parameters are those of :func:`concordance` without ``by``; with
    ``slice`` each classification takes ``"{slice}:{classification}"``.
    """
    params: dict[str, Any] = {
        "classifications": list(classifications),
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "draws": draws,
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("outcome_gap", frame, params)


def prevalence_rank_sets(
    frame: Any,
    *,
    value: str,
    axis: str,
    replicates: int,
    seed: int,
    level: float = 0.95,
    stratum: Sequence[str] = (),
    slice: str | None = None,
) -> ArrowFrame:
    """Joint confidence sets for the ranks of an axis's levels by a weighted mean difference.

    The frame has one row per person: ``value`` (double, integer or Boolean,
    such as being in a state at one age, null where not observed),
    ``weight`` (optional), ``exposed``, ``family``, the ``axis`` column and
    the ``stratum`` columns. The cells of the levels are those of
    :func:`rank_sets`, and each level's difference and draws those of
    :func:`mean_difference` with the cell as its window, every level under
    one draw. A level is ranked when both arms have a mean and its
    difference is defined in every replicate.

    The result is that of :func:`rank_sets` without ``age``, with
    ``n_exposed`` and ``n_comparator`` counting the rows with an observed
    value and ``sum_exposed`` and ``sum_comparator`` their unweighted sums.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    value : str
        The value column.
    axis : str
        The column whose levels are ranked.
    replicates : int
        Bootstrap replicates; fewer than 3 give no ranking.
    seed : int
        Root seed of the draw.
    level : float, default 0.95
        Coverage of the sets and the intervals.
    stratum : sequence of str, default ()
        The strata of a standardised comparison.
    slice : str, optional
        Seed the draw with this slice of ``seed``.
    """
    params: dict[str, Any] = {
        "value": value,
        "axis": axis,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "stratum": list(stratum),
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("prevalence_rank_sets", frame, params)


def risk_difference(
    frame: Any,
    *,
    ages: Sequence[float],
    replicates: int,
    seed: int,
    cause: int = 1,
    level: float = 0.95,
    by: Sequence[str] = (),
    draws: bool = False,
    draw: str = "shared",
    slice: str | None = None,
    overall: bool = True,
    stratum: Sequence[str] = (),
) -> ArrowFrame:
    """Aalen-Johansen risk difference, exposed minus comparator, with a clustered bootstrap.

    The frame has one row per person: ``time`` (exit time from a common
    origin), ``event`` (cause of exit, 0 for censoring), ``exposed``
    (Boolean), ``family`` (the bootstrap's cluster: a code from 0, or a
    label) and, optionally, ``weight``. Nulls are refused, not dropped.

    The result has one row for the whole frame (axis and level ``overall``)
    and for each level of each ``by`` column, at each age: ``estimate``,
    ``lower`` and ``upper`` (the percentile interval at ``level``) and
    ``horizon`` (the last time both arms are observed). The estimate and its
    interval are null past the horizon.

    Under the ``shared`` draw one weight per cluster of the whole frame is
    drawn in each replicate and applied to every cell. Under ``per_cell``
    each cell is bootstrapped on its own rows, over its own clusters, from
    its own seed.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    ages : sequence of float
        Times at which the incidence is read.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draws.
    cause : int, default 1
        The cause whose incidence is estimated. Other positive codes compete.
    level : float, default 0.95
        Coverage of the interval.
    by : sequence of str
        Subgroup axes, columns of the frame.
    draws : bool, default False
        Also return each cell's bootstrap differences in a list column.
    draw : {"shared", "per_cell"}, default "shared"
        How the cluster weights are drawn for the cells.
    slice : str, optional
        Name the seeds by this slice of ``seed``, the root seed: the seed is
        the first 48 bits of SHA-256 of ``"{seed}|{slice}|0"``. Under
        ``per_cell`` each cell takes the slice ``slice`` with ``{axis}``
        replaced by its axis, then ``:`` and its level; the whole frame is
        ``all``. :func:`plan` writes the slices a specification implies.
    overall : bool, default True
        Whether the whole frame is a cell of the result.
    stratum : sequence of str, optional
        The stratum keys of a standardised comparison. The cell of a level of
        a ``by`` column then holds the exposed at that level and every
        comparator in the strata they occupy, and the column is not read on
        comparator rows.
    """
    params: dict[str, Any] = {
        "ages": [float(age) for age in ages],
        "cause": cause,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "by": list(by),
        "draws": draws,
        "draw": draw,
        "overall": overall,
        "stratum": list(stratum),
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("risk_difference", frame, params)


def risk_ratio(
    frame: Any,
    *,
    ages: Sequence[float],
    replicates: int,
    seed: int,
    cause: int = 1,
    level: float = 0.95,
    by: Sequence[str] = (),
    draws: bool = False,
    draw: str = "shared",
    slice: str | None = None,
    overall: bool = True,
    stratum: Sequence[str] = (),
) -> ArrowFrame:
    """Each arm's Aalen-Johansen cumulative incidence and their ratio, with a clustered bootstrap.

    The ratio scale of :func:`risk_difference`, with its frame, cells, draws,
    seeds and parameters. A replicate's ratio is formed from the two arms of
    that replicate, so the interval is that of the ratio.

    The result has one row per cell and age: ``exposed`` and ``comparator``
    (each arm's incidence) and ``ratio`` (exposed over comparator), each with
    its percentile interval in ``_lower`` and ``_upper`` columns, and
    ``horizon``. The arms are null past the horizon, and the ratio also where
    the comparator's incidence is not positive. With ``draws`` the replicates
    follow in ``exposed_draws``, ``comparator_draws`` and ``ratio_draws``, the
    last holding only the replicates whose ratio is defined.

    Parameters are those of :func:`risk_difference`.
    """
    params: dict[str, Any] = {
        "ages": [float(age) for age in ages],
        "cause": cause,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "by": list(by),
        "draws": draws,
        "draw": draw,
        "overall": overall,
        "stratum": list(stratum),
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("risk_ratio", frame, params)


def rank_sets(
    frame: Any,
    *,
    ages: Sequence[float],
    axis: str,
    replicates: int,
    seed: int,
    cause: int = 1,
    level: float = 0.95,
    slice: str | None = None,
    stratum: Sequence[str] = (),
) -> ArrowFrame:
    """Joint confidence sets for the ranks of the levels of ``axis`` by their risk differences.

    The levels are the cells of :func:`risk_difference` with ``by=[axis]``
    and ``stratum``, drawn under one shared draw, so their draws are
    dependent as their estimates are. Rank 1 is the lowest difference. At
    each age the result has one row per level whose estimate is defined and
    that has a draw in every replicate, when there are at least two such
    levels and three replicates: ``level``, ``age``, ``estimate``, ``lower``
    and ``upper`` (the level's percentile interval), ``shrunk`` (the
    empirical Bayes estimate), ``rank``, ``rank_low`` and ``rank_high``,
    ``groups``, ``critical`` (the critical value of the joint set), and the
    unweighted counts ``n_exposed``, ``n_comparator``, ``events_exposed`` and
    ``events_comparator``.

    Parameters
    ----------
    frame : frame
        That of :func:`risk_difference`, with the ``axis`` column.
    ages : sequence of float
        Ages at which the levels are ranked.
    axis : str
        The column whose levels are ranked.
    replicates : int
        Bootstrap replicates.
    seed : int
        Seed of the draw.
    cause : int, default 1
        The cause whose incidence is compared.
    level : float, default 0.95
        Coverage of the sets and intervals.
    slice : str, optional
        Seed the draw with this slice of ``seed``.
    stratum : sequence of str, optional
        The stratum keys of a standardised comparison, as in
        :func:`risk_difference`.
    """
    params: dict[str, Any] = {
        "ages": [float(age) for age in ages],
        "cause": cause,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "axis": axis,
        "stratum": list(stratum),
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("rank_sets", frame, params)


def state_occupation(
    frame: Any,
    *,
    ages: Sequence[float],
    states: Sequence[str],
    replicates: int,
    seed: int,
    level: float = 0.95,
    slice: str | None = None,
    time_in_state: bool = False,
    origin: float | None = None,
    draws: bool = False,
    gaps: str = "refuse",
) -> ArrowFrame:
    """Aalen-Johansen state occupation probabilities in each arm, with a clustered bootstrap.

    The frame has one row per person and stay: ``id`` (the person), ``start``
    and ``stop`` (the interval), ``from`` (the state of the stay, one of
    ``states``), ``to`` (the state entered at ``stop``; any other value ends
    follow-up), ``exposed`` (Boolean), ``family`` (the bootstrap's cluster)
    and, optionally, ``weight``. A stay has positive length and a person's
    stays do not overlap. A person who returns after a gap in another state
    than the one left is refused, or with ``gaps="delayed_entry"`` enters the
    risk set of that state again at the return.

    Each arm is its own analysis, on its own rows and clusters. The result
    has one row per arm, measure, age and state: ``estimate``, ``lower`` and
    ``upper`` (the percentile interval at ``level``) and ``at_risk`` (the
    weight at risk at the stop time read). The occupation at an age is that
    after the last stop time at or before it, null past the arm's last stop.
    With ``time_in_state`` the result also holds the restricted mean time in
    each state from ``origin`` to each age.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    ages : sequence of float
        Times at which the occupation is read.
    states : sequence of str
        The state space, in the order of the result.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draws.
    level : float, default 0.95
        Coverage of the interval.
    slice : str, optional
        Name the seeds by this slice of ``seed``: each arm's occupation takes
        ``"{slice}:{arm}"`` and its time in state ``"{slice}:expectancy:{arm}"``.
    time_in_state : bool, default False
        Also return the restricted mean time in each state.
    origin : float, optional
        Where the time in state starts; needed with ``time_in_state``.
    draws : bool, default False
        Also return the replicates in a list column.
    gaps : str, default "refuse"
        How a return after a gap in another state is read: ``"refuse"`` or
        ``"delayed_entry"``.
    """
    params: dict[str, Any] = {
        "ages": [float(age) for age in ages],
        "states": list(states),
        "gaps": gaps,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "time_in_state": time_in_state,
        "draws": draws,
    }
    if slice is not None:
        params["slice"] = slice
    if origin is not None:
        params["origin"] = float(origin)
    return estimate("state_occupation", frame, params)


def weights_recomputed(
    frame: Any,
    *,
    ages: Sequence[float],
    stratum: Sequence[str],
    replicates: int,
    seed: int,
    cause: int = 1,
    level: float = 0.95,
    slice: str | None = None,
    places: int = 15,
    draws: bool = False,
) -> ArrowFrame:
    """The risk difference's interval with the standardisation weights fixed and recomputed.

    Each replicate of a clustered bootstrap reads the difference twice: with
    each row's weight as given, and with a comparator's weight recomputed as
    the ratio of exposed to comparator in its stratum from the replicate's
    cluster weights. The frame is that of :func:`risk_difference` with the
    ``stratum`` columns the weights were built on.

    The result has one row per age: ``estimate`` and ``horizon`` as in
    :func:`risk_difference`, ``fixed_lower``, ``fixed_upper`` and
    ``fixed_se``, ``recomputed_lower``, ``recomputed_upper`` and
    ``recomputed_se``, and ``replicates``, the replicates in which both
    differences are defined.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    ages : sequence of float
        Ages at which the difference is read.
    stratum : sequence of str
        The columns of the strata.
    replicates : int
        Bootstrap replicates.
    seed : int
        Seed of the draw.
    cause : int, default 1
        The cause whose incidence is compared.
    level : float, default 0.95
        Coverage of the intervals.
    slice : str, optional
        Seed the draw with this slice of ``seed``.
    places : int, default 15
        Decimals each term of the stratum counts is rounded to before the
        terms are added exactly.
    draws : bool, default False
        Also return the replicates in ``fixed_draws`` and ``recomputed_draws``.
    """
    params: dict[str, Any] = {
        "ages": [float(age) for age in ages],
        "cause": cause,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "stratum": list(stratum),
        "places": places,
        "draws": draws,
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("weights_recomputed", frame, params)


def _toml(params: Mapping[str, Any]) -> str:
    """Write the parameters as a TOML table, numbers in a form that reads back exactly."""
    return "".join(f"{key} = {_toml_value(value)}\n" for key, value in params.items())


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        # A TOML integer has 64 bits with a sign; a larger one goes as digits.
        return str(value) if -(2**63) <= value < 2**63 else f'"{value}"'
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, Mapping):
        items = ", ".join(f"{json.dumps(str(key))} = {_toml_value(item)}" for key, item in value.items())
        return "{" + items + "}"
    if isinstance(value, Sequence):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"a parameter cannot be {type(value).__name__}")


def within_family(
    frame: Any,
    *,
    value: str,
    terms: Sequence[str],
    replicates: int,
    seed: int,
    pooled: bool = False,
    level: float = 0.95,
    slice: str | None = None,
    places: int = 6,
    tolerance: float = 1e-9,
) -> ArrowFrame:
    """The within-family linear model of ``value`` on ``terms``.

    Each column is centred at its weighted family mean, or with ``pooled``
    at its weighted sample mean, and the coefficients solve the normal
    equations of the centred columns. A pairs cluster bootstrap over
    ``family`` gives the intervals. With a binary value and ``exposed`` as
    the first term this is the sibling comparison of a risk difference.

    A row with a null value or term is left out. Of the rest, only the
    people of families with at least two of them enter the model, under
    either centre. The rows are used in the frame's order.

    The frame has one row per person: ``value``, the ``terms``, ``family``
    and, optionally, ``weight``.

    The result has one row per term: ``term``, ``estimate`` (null where the
    term was left out as aliased), ``lower``, ``upper``, ``people``,
    ``families``, ``discordant_families`` (families in which the first term
    varies), ``dropped`` and ``replicates``.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    value : str
        The outcome column.
    terms : sequence of str
        The regressor columns, the term of interest first.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draws.
    pooled : bool, default False
        One common intercept instead of one per family.
    level : float, default 0.95
        Coverage of the intervals.
    slice : str, optional
        Seed the draws with this slice of ``seed``.
    places : int, default 6
        Decimals of the fixed-point sums.
    tolerance : float, default 1e-9
        A pivot at most this share of a term's sum of squares leaves it out.
    """
    params: dict[str, Any] = {
        "value": value,
        "terms": list(terms),
        "pooled": pooled,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "places": places,
        "tolerance": float(tolerance),
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("within_family", frame, params)


def negative_control(
    frame: Any,
    *,
    value: str,
    by: str,
    replicates: int,
    seed: int,
    stratum: Sequence[str] = (),
    shares: Mapping[str, float] | None = None,
    pools: Mapping[str, Sequence[str]] | None = None,
    contrasts: Mapping[str, tuple[str, str]] | None = None,
    level: float = 0.95,
    slice: str | None = None,
    places: int = 6,
) -> ArrowFrame:
    """The difference between the arms in a mean, per level and standardised to a reference mix.

    Each level of ``by`` is a window: its exposed and the comparators in the
    strata its exposed occupy. The call weights the rows with a value, in the
    strata holding both arms: a comparator ``n_E(s) / n_C(s)`` and an exposed
    person at level ``L`` ``n_E(s) / n_E,L(s)``. In each window the
    difference of the weighted arm means is formed, and a pool averages the
    differences of its levels with the ``shares`` of a reference mix,
    renormalised over the levels with a difference. ``standardised`` pools
    every level; ``pools`` names others, and ``contrasts`` the difference of
    two pools. One draw of fractional random weights over ``family`` serves
    every estimate.

    The frame has one row per person: ``value`` (a null leaves the person
    out), ``by`` (the level of an exposed person), ``exposed``, ``family``
    and the ``stratum`` columns.

    The result has rows of kind ``level``, then ``pool``, then
    ``contrast``: ``scope``, ``kind``, ``difference``, ``lower``,
    ``upper``, the arm means ``exposed`` and ``comparator`` of a level, the
    counts, ``reference_share``, ``unsupported_share`` and ``replicates``.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    value : str
        The column whose mean is compared.
    by : str
        The column of the levels.
    replicates : int
        Bootstrap replicates, 0 for none.
    seed : int
        Root seed of the draws.
    stratum : sequence of str
        The columns of the strata.
    shares : mapping of str to float, optional
        The share of each level in the reference mix; 0 for a level not
        named.
    pools : mapping of str to sequence of str, optional
        Pools of levels besides ``standardised``, in the order of their rows.
    contrasts : mapping of str to (str, str), optional
        Each contrast's first pool and the pool subtracted from it.
    level : float, default 0.95
        Coverage of the intervals.
    slice : str, optional
        Seed the draws with this slice of ``seed``.
    places : int, default 6
        Decimals of the fixed-point sums.
    """
    params: dict[str, Any] = {
        "value": value,
        "by": by,
        "stratum": list(stratum),
        "shares": {key: float(share) for key, share in (shares or {}).items()},
        "pools": [{"name": name, "levels": list(levels)} for name, levels in (pools or {}).items()],
        "contrasts": [
            {"name": name, "first": first, "second": second}
            for name, (first, second) in (contrasts or {}).items()
        ],
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "places": places,
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("negative_control", frame, params)


def sequence_typology(
    frame: Any,
    *,
    k: int,
    distance: str,
    replicates: int,
    seed: int,
    level: float = 0.95,
    slice: str | None = None,
    stability_replicates: int = 0,
    stability_slice: str = "typology_stability",
    stability_types: Sequence[int] = (),
    null_replicates: int = 0,
    null_types: Sequence[int] = (),
    null_slice: str | None = None,
    quality_types: Sequence[int] = (),
    sensitivity_distance: str | None = None,
    assignments: bool = False,
    restarts: int = 10,
    max_iterations: int = 25,
    places: int = 15,
) -> ArrowFrame:
    """A typology of sequences of states, with each arm's share of each type and its checks.

    The people are collapsed to their distinct sequences with summed weights
    and fitted into ``k`` types by k-medoids under ``distance``
    (``hamming``, ``dhd`` or ``om``, with costs derived from the weights).
    The share of an arm in a type is its weight in the type over its total
    weight, in percent. The share bootstrap resamples families with the
    typology fixed. The stability check gives the families random weights,
    refits at each number of types and compares each refit with the fit
    under the full weights. The null models compare the silhouette with
    those of typologies fitted to null data drawn row by row under four
    models. ``k`` is lowered to the number of distinct sequences;
    ``stability_types`` and ``null_types`` default to ``k - 1`` (at least
    2), ``k`` and ``k + 1``.

    The frame has one row per person: ``sequence`` (text, one character per
    position), ``exposed``, ``family`` and, optionally, ``weight`` and
    ``reference``, another partition of the people, null for a person
    outside it.

    The result has ``type`` rows, one per type, with the medoid, the
    weights, the shares, ``difference`` with ``lower`` and ``upper``,
    ``replicates`` and the fit's ``k``, ``silhouette``, ``iterations`` and
    ``converged``; then ``stability`` rows, one per number of types checked,
    with ``k``, ``replicates``, ``degenerate``, ``mean_adjusted_rand``,
    ``min_adjusted_rand`` and ``mean_share_agreeing``; ``null`` rows, one
    per number of types and null model, with ``null_model``, the observed
    ``silhouette``, ``null_mean``, ``null_sd``, ``null_max``, ``p_value``,
    ``replicates``, ``degenerate`` and ``exceeds_every_replicate``;
    ``quality`` rows with each number of types' ``silhouette`` and
    ``smallest_share``; a ``distance`` row with the refit under
    ``sensitivity_distance`` and its ``adjusted_rand`` and
    ``share_agreeing`` with the typology; an ``agreement`` row comparing the
    typology with ``reference`` over the ``people`` that have one; and with
    ``assignments`` one ``assignment`` row per row of the frame, its ``row``
    and ``type``. The column ``part`` tells them apart. No rows with fewer
    than two distinct sequences.

    Parameters
    ----------
    frame : frame
        Any object of the Arrow PyCapsule interface.
    k : int
        The number of types.
    distance : str
        ``hamming``, ``dhd`` or ``om``.
    replicates : int
        Replicates of the share bootstrap, 0 for none.
    seed : int
        Root seed. The fit's restarts draw from it directly.
    level : float, default 0.95
        Coverage of the intervals.
    slice : str, optional
        Seed the share bootstrap with this slice of ``seed``.
    stability_replicates : int, default 0
        Replicates of the stability check.
    stability_slice : str, default "typology_stability"
        Stability replicate ``r`` takes the seed of this slice with number ``r``.
    stability_types : sequence of int
        The numbers of types whose stability is checked.
    null_replicates : int, default 0
        Replicates of each null model, 0 for none.
    null_types : sequence of int
        The numbers of types the null models are fitted at.
    null_slice : str, optional
        Seed the null models with this slice of ``seed``; ``seed`` itself
        without one. Null replicate ``r`` draws from its replicate seed.
    quality_types : sequence of int
        The numbers of types whose fit quality is reported.
    sensitivity_distance : str, optional
        A second distance to refit the typology under.
    assignments : bool, default False
        Whether the result gives the type of each row.
    restarts, max_iterations : int
        The restarts of each fit and the cap on their iterations.
    places : int, default 15
        Decimals of the fixed-point sums of weights.
    """
    params: dict[str, Any] = {
        "k": k,
        "distance": distance,
        "replicates": replicates,
        "seed": seed,
        "level": level,
        "stability_replicates": stability_replicates,
        "stability_slice": stability_slice,
        "stability_types": list(stability_types),
        "null_replicates": null_replicates,
        "null_types": list(null_types),
        "quality_types": list(quality_types),
        "assignments": assignments,
        "restarts": restarts,
        "max_iterations": max_iterations,
        "places": places,
    }
    if slice is not None:
        params["slice"] = slice
    if null_slice is not None:
        params["null_slice"] = null_slice
    if sensitivity_distance is not None:
        params["sensitivity_distance"] = sensitivity_distance
    return estimate("sequence_typology", frame, params)
