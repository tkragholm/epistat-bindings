"""Generated register-shaped frames for the comparisons, written as Arrow IPC streams.

Each dataset is one row per person with the columns of the risk difference
call and three subgroup axes. The parameters of the call go in a one-row
frame beside it, so that no number passes through text on its way to R.

    python compare/data.py OUT_DIR
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pyarrow as pa

GROUPS = [f"group_{i}" for i in range(8)]


def cohort(n: int, seed: int, *, ulps: bool = False, weighted: bool = True) -> pa.Table:
    """A cohort followed from 18, with families of one to three people.

    Exit times fall on a daily grid, so many are tied. With ``ulps`` each
    time moves a few units in the last place, which the estimator's tie rule
    must make equal again.
    """
    rng = random.Random(seed)
    time, event, weight, exposed, family = [], [], [], [], []
    sex, group, cohort_year = [], [], []
    code = 0
    while len(time) < n:
        size = rng.choice((1, 1, 1, 2, 2, 3))
        for _ in range(min(size, n - len(time))):
            days = rng.randrange(1, 12 * 365)
            t = 18.0 + days / 365.25
            if ulps:
                for _ in range(rng.randrange(0, 4)):
                    t = math.nextafter(t, math.inf if rng.random() < 0.5 else -math.inf)
            time.append(t)
            u = rng.random()
            event.append(1 if u < 0.3 else 2 if u < 0.32 else 0)
            is_exposed = rng.random() < 0.15
            exposed.append(is_exposed)
            if not weighted or is_exposed:
                weight.append(1.0)
            else:
                m = rng.randrange(1, 5)
                weight.append(0.0 if rng.random() < 0.02 else 1.0 / m)
            family.append(code)
            sex.append(rng.choice(("female", "male")))
            group.append(rng.choice(GROUPS))
            cohort_year.append(rng.randrange(2004, 2012))
        code += 1
    return pa.table(
        {
            "time": pa.array(time, pa.float64()),
            "event": pa.array(event, pa.int32()),
            "weight": pa.array(weight, pa.float64()),
            "exposed": pa.array(exposed, pa.bool_()),
            "family": pa.array(family, pa.int32()),
            "sex": pa.array(sex, pa.string()),
            "diagnosis_group": pa.array(group, pa.string()),
            "entry_cohort": pa.array(cohort_year, pa.int32()),
        }
    )


def small() -> pa.Table:
    """Twenty people with ties, a competing event and a censored last exit."""
    rng = random.Random(7)
    rows = 20
    return pa.table(
        {
            "time": pa.array([float(rng.randrange(1, 8)) for _ in range(rows)], pa.float64()),
            "event": pa.array([rng.choice((0, 1, 1, 2)) for _ in range(rows)], pa.int32()),
            "weight": pa.array([1.0] * rows, pa.float64()),
            "exposed": pa.array([i % 2 == 0 for i in range(rows)], pa.bool_()),
            "family": pa.array([i // 2 for i in range(rows)], pa.int32()),
            "sex": pa.array([rng.choice(("female", "male")) for _ in range(rows)], pa.string()),
            "diagnosis_group": pa.array(["group_0"] * rows, pa.string()),
            "entry_cohort": pa.array([2004] * rows, pa.int32()),
        }
    )


DATASETS = {
    "small": (small, {"ages": [2.0, 4.0, 6.0, 9.0]}),
    "register": (lambda: cohort(100_000, 1), {"ages": [20.0, 25.0, 30.0]}),
    "register_ulps": (lambda: cohort(50_000, 2, ulps=True), {"ages": [20.0, 25.0, 30.0]}),
    "unweighted": (lambda: cohort(50_000, 3, weighted=False), {"ages": [19.5, 22.0, 29.99]}),
}

#: The draws compared, with the parameters each adds: the shared draw, and
#: each cell on its own seeded by its slice.
DRAWS = {
    "shared": {},
    "per_cell": {"draw": "per_cell", "slice": "compare:{axis}:outcome"},
}

#: The call's other parameters, the same for every dataset.
COMMON = {
    "cause": 1,
    "replicates": 200,
    "seed": 314159,
    "level": 0.95,
    "by": ["sex", "diagnosis_group", "entry_cohort"],
}


def params_table(ages: list[float]) -> pa.Table:
    return pa.table(
        {
            "ages": pa.array([ages], pa.list_(pa.float64())),
            "cause": pa.array([COMMON["cause"]], pa.int32()),
            "replicates": pa.array([COMMON["replicates"]], pa.int32()),
            "seed": pa.array([COMMON["seed"]], pa.float64()),
            "level": pa.array([COMMON["level"]], pa.float64()),
            "by": pa.array([COMMON["by"]], pa.list_(pa.string())),
        }
    )


def write(table: pa.Table, path: Path) -> None:
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)


def read(path: Path) -> pa.Table:
    with pa.OSFile(str(path), "rb") as source:
        return pa.ipc.open_stream(source).read_all()


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (make, extra) in DATASETS.items():
        write(make(), out / f"{name}.arrows")
        write(params_table(extra["ages"]), out / f"{name}.params.arrows")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
