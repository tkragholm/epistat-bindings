"""Python and R on the same frames: every result column compared bit for bit.

Writes the datasets of ``data.py``, runs ``risk_difference`` with the draws
under each draw of ``data.DRAWS``, ``weights_recomputed`` with the draws,
``rank_sets`` and ``prevalence_rank_sets`` of the diagnosis groups,
``risk_ratio`` with the draws, ``e_value`` of its result and
``heterogeneity`` with the draws and ``equity`` on the same frames,
``state_occupation`` with the draws and ``markov_test`` on the stay
datasets, ``concordance`` with the draws and the adequacy thresholds and
``outcome_gap`` with the draws on the validation datasets, ``mean_difference`` with the draws on the income
panels, by age, by group and split into its parts with the families as
labels, and ``kitagawa``, ``within_family`` and
``negative_control`` on them, and ``sequence_typology`` with its checks on
the sequence datasets, from Python and, through ``run_r.R``, from R, and compares every value of every column, nulls
included. Inputs reach R and results come back as Arrow IPC streams, so no
number passes through text.

    python compare/python_r.py [OUT_DIR]

R must find the installed ``epistat`` and ``nanoarrow`` packages, for
example through ``R_LIBS``.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

import epistat

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402


def run_kind(kind: str, frame, **params):
    """Run the estimator ``kind`` with the parameters given, leaving out those given as None.

    ``pools`` and ``contrasts`` may be given as mappings, from a pool's name to its
    levels and from a contrast's name to its two pools.
    """
    params = {key: value for key, value in params.items() if value is not None}
    if isinstance(params.get("pools"), dict):
        params["pools"] = [{"name": name, "levels": list(levels)} for name, levels in params["pools"].items()]
    if isinstance(params.get("contrasts"), dict):
        params["contrasts"] = [
            {"name": name, "first": first, "second": second}
            for name, (first, second) in params["contrasts"].items()
        ]
    return epistat.estimate(kind, frame, params)


def bits(value: float | None) -> bytes | None:
    return None if value is None else struct.pack("<d", value)


def same(a: pa.Table, b: pa.Table) -> list[str]:
    """The columns in which the two results differ."""
    differ = []
    if a.column_names != b.column_names or a.num_rows != b.num_rows:
        return [f"shape {a.column_names} {a.num_rows} against {b.column_names} {b.num_rows}"]
    for name in a.column_names:
        x, y = a.column(name).to_pylist(), b.column(name).to_pylist()
        if pa.types.is_string(a.schema.field(name).type):
            ok = x == y
        elif pa.types.is_list(a.schema.field(name).type):
            ok = all(
                (u is None and v is None)
                or (u is not None and v is not None and [bits(t) for t in u] == [bits(t) for t in v])
                for u, v in zip(x, y, strict=True)
            )
        else:
            ok = [bits(v) for v in x] == [bits(v) for v in y]
        if not ok:
            differ.append(name)
    return differ


def main(out: Path) -> int:
    data.main(out)
    names = list(data.DATASETS)
    for name in names:
        frame = data.read(out / f"{name}.arrows")
        p = data.read(out / f"{name}.params.arrows").to_pylist()[0]
        for draw, extra in data.DRAWS.items():
            start = time.perf_counter()
            result = run_kind("risk_difference",
                frame,
                ages=p["ages"],
                replicates=p["replicates"],
                seed=int(p["seed"]),
                cause=p["cause"],
                level=p["level"],
                by=p["by"],
                draws=True,
                **extra,
            )
            print(f"{name} {draw}: Python {time.perf_counter() - start:.2f} s")
            data.write(pa.table(result), out / f"{name}.{draw}.python.arrows")
        start = time.perf_counter()
        result = run_kind("weights_recomputed",
            frame,
            ages=p["ages"],
            stratum=data.STRATUM,
            replicates=p["replicates"],
            seed=int(p["seed"]),
            cause=p["cause"],
            level=p["level"],
            slice="compare:weights",
            draws=True,
        )
        print(f"{name} weights: Python {time.perf_counter() - start:.2f} s")
        data.write(pa.table(result), out / f"{name}.weights.python.arrows")
        start = time.perf_counter()
        result = run_kind("rank_sets",
            frame,
            ages=p["ages"],
            axis="diagnosis_group",
            replicates=p["replicates"],
            seed=int(p["seed"]),
            cause=p["cause"],
            level=p["level"],
            slice="compare:ranks",
            stratum=data.STRATUM,
        )
        print(f"{name} ranks: Python {time.perf_counter() - start:.2f} s")
        data.write(pa.table(result), out / f"{name}.ranks.python.arrows")
        start = time.perf_counter()
        result = run_kind("prevalence_rank_sets",
            frame.append_column("state", pc.less_equal(frame["time"], 7.0)),
            value="state",
            axis="diagnosis_group",
            replicates=p["replicates"],
            seed=int(p["seed"]),
            level=p["level"],
            slice="compare:prevalence",
            stratum=data.STRATUM,
        )
        print(f"{name} prevalence: Python {time.perf_counter() - start:.2f} s")
        data.write(pa.table(result), out / f"{name}.prevalence.python.arrows")
        start = time.perf_counter()
        result = run_kind("risk_ratio",
            frame,
            ages=p["ages"],
            replicates=p["replicates"],
            seed=int(p["seed"]),
            cause=p["cause"],
            level=p["level"],
            by=p["by"],
            slice="compare:ratio",
            draws=True,
        )
        print(f"{name} ratio: Python {time.perf_counter() - start:.2f} s")
        data.write(pa.table(result), out / f"{name}.ratio.python.arrows")
        data.write(pa.table(run_kind("e_value", result)), out / f"{name}.evalue.python.arrows")
        start = time.perf_counter()
        result = run_kind("heterogeneity",
            frame,
            ages=p["ages"],
            replicates=p["replicates"],
            seed=int(p["seed"]),
            cause=p["cause"],
            level=p["level"],
            slice="compare:heterogeneity",
            **data.HETEROGENEITY_PARAMS,
        )
        print(f"{name} heterogeneity: Python {time.perf_counter() - start:.2f} s")
        data.write(pa.table(result), out / f"{name}.heterogeneity.python.arrows")
        result = run_kind("equity", frame, ages=p["ages"], **data.EQUITY_PARAMS)
        data.write(pa.table(result), out / f"{name}.equity.python.arrows")
    for name, (_, ages) in data.STAY_DATASETS.items():
        frame = data.read(out / f"{name}.arrows")
        start = time.perf_counter()
        result = epistat.estimate("state_occupation", frame,
                                  {**data.STAY_PARAMS, "ages": ages, "gaps": data.STAY_GAPS[name]})
        print(f"{name}: Python {time.perf_counter() - start:.2f} s")
        data.write(pa.table(result), out / f"{name}.python.arrows")
        result = run_kind("markov_test", frame, **data.MARKOV_PARAMS)
        data.write(pa.table(result), out / f"{name}.markov.python.arrows")
        p = data.STAY_PARAMS
        data.write(
            pa.table(
                {
                    "ages": pa.array([ages], pa.list_(pa.float64())),
                    "states": pa.array([p["states"]], pa.list_(pa.string())),
                    "replicates": pa.array([p["replicates"]], pa.int32()),
                    "seed": pa.array([p["seed"]], pa.float64()),
                    "level": pa.array([p["level"]], pa.float64()),
                    "slice": pa.array([p["slice"]], pa.string()),
                    "origin": pa.array([p["origin"]], pa.float64()),
                    "gaps": pa.array([data.STAY_GAPS[name]], pa.string()),
                }
            ),
            out / f"{name}.params.arrows",
        )
    for name in data.VALIDATION_DATASETS:
        frame = data.read(out / f"{name}.arrows")
        p = data.VALIDATION_PARAMS
        start = time.perf_counter()
        result = run_kind("concordance",
            frame, **p, by="group", slice="compare:concordance", min_sensitivity=0.9, min_kappa=0.8
        )
        data.write(pa.table(result), out / f"{name}.agreement.python.arrows")
        result = run_kind("outcome_gap", frame, **p, slice="compare:gap")
        data.write(pa.table(result), out / f"{name}.gap.python.arrows")
        print(f"{name}: Python {time.perf_counter() - start:.2f} s")
    for name in data.INCOME_DATASETS:
        frame = data.read(out / f"{name}.arrows")
        start = time.perf_counter()
        result = run_kind("mean_difference", frame, **data.INCOME_PARAMS, slice="compare:income")
        data.write(pa.table(result), out / f"{name}.means.python.arrows")
        result = run_kind("mean_difference", frame, **data.CELL_PARAMS, slice="compare:cells")
        data.write(pa.table(result), out / f"{name}.cells.python.arrows")
        labelled = frame.set_column(
            frame.schema.get_field_index("family"), "family",
            pa.array([f"household-{f}" for f in frame.column("family").to_pylist()], pa.string()),
        )
        result = run_kind("mean_difference", labelled, **data.MARGIN_PARAMS, slice="compare:margins")
        data.write(pa.table(result), out / f"{name}.margins.python.arrows")
        result = run_kind("kitagawa", frame, **data.KITAGAWA_PARAMS)
        data.write(pa.table(result), out / f"{name}.kitagawa.python.arrows")
        result = run_kind("within_family", frame, **data.WITHIN_PARAMS)
        data.write(pa.table(result), out / f"{name}.within.python.arrows")
        result = run_kind("negative_control", frame, **data.NEGATIVE_PARAMS)
        data.write(pa.table(result), out / f"{name}.negative.python.arrows")
        print(f"{name}: Python {time.perf_counter() - start:.2f} s")
    for name in data.SEQUENCE_DATASETS:
        frame = data.read(out / f"{name}.arrows")
        start = time.perf_counter()
        result = run_kind("sequence_typology", frame, **data.TYPOLOGY_PARAMS)
        data.write(pa.table(result), out / f"{name}.typology.python.arrows")
        reference = data.read(out / f"{name}.reference.arrows")
        result = run_kind("sequence_typology", reference, **data.TYPOLOGY_CHECKS)
        data.write(pa.table(result), out / f"{name}.checks.python.arrows")
        print(f"{name}: Python {time.perf_counter() - start:.2f} s")
    subprocess.run(
        ["Rscript", str(Path(__file__).parent / "run_r.R"), str(out), *names, *data.STAY_DATASETS,
         *data.VALIDATION_DATASETS, *data.INCOME_DATASETS, *data.SEQUENCE_DATASETS],
        check=True,
    )
    failed = 0
    print(f"{'dataset':<18}{'draw':<10}{'rows in':>9}{'rows out':>10}{'estimates':>11}  Python and R")
    for name in names:
        for draw in [*data.DRAWS, "weights", "ranks", "prevalence", "ratio", "evalue", "heterogeneity"]:
            py = data.read(out / f"{name}.{draw}.python.arrows")
            r = data.read(out / f"{name}.{draw}.r.arrows")
            # R returns the list column as list<double> under its own field name.
            r = r.cast(py.schema) if r.schema != py.schema else r
            differ = same(py, r)
            failed += bool(differ)
            rows_in = data.read(out / f"{name}.arrows").num_rows
            column = {"ratio": "ratio", "evalue": "e_value", "heterogeneity": "difference"}.get(draw, "estimate")
            defined = py.num_rows - py.column(column).null_count
            verdict = "identical" if not differ else "differ in " + ", ".join(differ)
            print(f"{name:<18}{draw:<10}{rows_in:>9,}{py.num_rows:>10}{defined:>11}  {verdict}")
        failed += compare_one(out, name, "equity", "difference_lower")
    for name in data.STAY_DATASETS:
        py = data.read(out / f"{name}.python.arrows")
        r = data.read(out / f"{name}.r.arrows")
        r = r.cast(py.schema) if r.schema != py.schema else r
        differ = same(py, r)
        failed += bool(differ)
        rows_in = data.read(out / f"{name}.arrows").num_rows
        defined = py.num_rows - py.column("estimate").null_count
        verdict = "identical" if not differ else "differ in " + ", ".join(differ)
        print(f"{name:<18}{'':<10}{rows_in:>9,}{py.num_rows:>10}{defined:>11}  {verdict}")
        failed += compare_one(out, name, "markov", "p_value")
    for name in data.VALIDATION_DATASETS:
        for call, column in (("agreement", "sensitivity"), ("gap", "estimate")):
            failed += compare_one(out, name, call, column)
    for name in data.INCOME_DATASETS:
        failed += compare_one(out, name, "means", "estimate")
        failed += compare_one(out, name, "cells", "estimate")
        failed += compare_one(out, name, "margins", "estimate")
        failed += compare_one(out, name, "kitagawa", "composition_lower")
        failed += compare_one(out, name, "within", "lower")
        failed += compare_one(out, name, "negative", "lower")
    for name in data.SEQUENCE_DATASETS:
        failed += compare_one(out, name, "typology", "lower")
        failed += compare_one(out, name, "checks", "null_mean")
    return failed


def compare_one(out: Path, name: str, call: str, column: str) -> int:
    """Compares one call's Python and R results, prints a line, and returns 1 if they differ."""
    py = data.read(out / f"{name}.{call}.python.arrows")
    r = data.read(out / f"{name}.{call}.r.arrows")
    r = r.cast(py.schema) if r.schema != py.schema else r
    differ = same(py, r)
    rows_in = data.read(out / f"{name}.arrows").num_rows
    defined = py.num_rows - py.column(column).null_count
    verdict = "identical" if not differ else "differ in " + ", ".join(differ)
    print(f"{name:<18}{call:<10}{rows_in:>9,}{py.num_rows:>10}{defined:>11}  {verdict}")
    return int(bool(differ))


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    sys.exit(main(target))
