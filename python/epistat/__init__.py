"""Epidemiological methods from the epistat Rust crates.

Each estimator is one call, ``estimate(kind, frames, params)``: whole frames
in and one frame out. A frame is any object of the Arrow PyCapsule interface,
such as a Polars, pyarrow or DuckDB frame, read without a copy. The result is
an :class:`ArrowFrame`, an object of the same interface, which the caller
hands to the library it uses: ``polars.DataFrame(result)`` or
``pyarrow.table(result)``. The package depends on no frame library.

:func:`kinds` lists the estimators and :func:`describe` says what one reads
and returns: its frames and their columns, its parameters with their types,
defaults and meaning, and the columns of its result. A study specification
names estimators by kind; :func:`read_spec` reads one and :func:`plan` lists
the calls it implies, each ready for :func:`estimate`.

The R package ``epistat`` makes the same calls through the same Rust code, so
the same frames give the same numbers in both.

An error has a class by what went wrong: :class:`SpecError` for a
specification, :class:`InputError` for a frame or parameter a call refuses,
:class:`UnsupportedError` for what this version does not do,
:class:`RefusedFit` and its subclasses for a fit whose result cannot be
trusted, such as :class:`NotConverged`, :class:`UndefinedError` for an
estimand the data leave undefined, and :class:`NumericalError` for a
computation that failed on accepted data. Each has ``code``, the epistat
concept such as ``"fit.not_converged"``, or None for an error of the package's
own.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from epistat._native import (
    AlmostSolved,
    ArrowFrame,
    CellsFailed,
    InputError,
    LimitReached,
    NotConverged,
    NumericalError,
    OffTable,
    RefusedFit,
    Separation,
    SpecError,
    UndefinedError,
    UnsupportedError,
)
from epistat._native import describe as _describe
from epistat._native import estimate as _estimate
from epistat._native import kinds as _kinds
from epistat._native import plan_spec as _plan_spec
from epistat._native import read_spec as _read_spec

__all__ = [
    "AlmostSolved",
    "ArrowFrame",
    "CellsFailed",
    "InputError",
    "LimitReached",
    "NotConverged",
    "NumericalError",
    "OffTable",
    "RefusedFit",
    "Separation",
    "SpecError",
    "UndefinedError",
    "UnsupportedError",
    "describe",
    "estimate",
    "kinds",
    "plan",
    "read_spec",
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


def estimate(kind: str, frames: Any, params: Mapping[str, Any] | str | None = None) -> ArrowFrame:
    """Run one estimator.

    Parameters
    ----------
    kind : str
        The estimator, one of :func:`kinds`, named as the estimand kind of
        the specification.
    frames : frame or mapping of str to frame
        The frames the estimator reads, by the names :func:`describe` gives
        them. A single frame is passed as the estimator's first frame. A
        frame is any object with ``__arrow_c_stream__``, or
        ``__arrow_c_array__`` for a single batch.
    params : mapping or str, optional
        The parameters, as a mapping or as the text of a TOML table. A
        parameter left out takes its default, where it has one.

    Returns
    -------
    ArrowFrame
        The result, for ``polars.DataFrame(result)``, ``pyarrow.table(result)``
        or any other Arrow library. Undefined values are null.

    Raises
    ------
    InputError
        For a frame or parameter the estimator refuses.
    UnsupportedError
        For a kind this version does not run.
    RefusedFit
        For a fit the estimator refuses to report, by a subclass that names
        the concern, such as :class:`NotConverged`.
    UndefinedError
        For an estimand the frame leaves undefined.
    NumericalError
        For a computation that failed on the frame.
    """
    text = params if isinstance(params, str) else _toml(params or {})
    named = dict(frames) if isinstance(frames, Mapping) else frames
    return _estimate(kind, named, text)


def kinds() -> list[str]:
    """The estimators :func:`estimate` runs."""
    return list(_kinds())


def describe(kind: str) -> dict[str, Any]:
    """What an estimator reads and returns.

    Returns
    -------
    dict
        ``kind`` and ``summary``; ``inputs``, the frames it reads, each with
        its ``name``, what a ``row`` is and its ``columns``; ``params``, each
        with its ``name``, ``type``, whether it is ``required``, its
        ``default`` and ``doc``; ``schema``, the JSON schema of the
        parameters; ``result``, the columns of the result; and
        ``convention``, ``"long"`` for a result of identity columns,
        ``estimate``, ``lower``, ``upper``, counts and ``draws``. A column
        name in angle brackets, such as ``<by>``, stands for the columns a
        parameter names.

    Raises
    ------
    UnsupportedError
        For a kind this version does not run.
    """
    return json.loads(_describe(kind))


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
