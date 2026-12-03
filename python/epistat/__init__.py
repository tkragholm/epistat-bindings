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
    "estimate",
    "plan",
    "read_spec",
    "risk_difference",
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
) -> ArrowFrame:
    """Aalen-Johansen risk difference, exposed minus comparator, with a clustered bootstrap.

    The frame has one row per person: ``time`` (exit time from a common
    origin), ``event`` (cause of exit, 0 for censoring), ``exposed``
    (Boolean), ``family`` (the bootstrap's cluster, a code from 0) and,
    optionally, ``weight``. Nulls are refused, not dropped.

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
    }
    if slice is not None:
        params["slice"] = slice
    return estimate("risk_difference", frame, params)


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
    if isinstance(value, Sequence):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"a parameter cannot be {type(value).__name__}")
