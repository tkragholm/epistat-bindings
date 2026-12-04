"""Generated register-shaped frames for the comparisons, written as Arrow IPC streams.

Each risk difference dataset is one row per person with the columns of the
call and three subgroup axes. Each state occupation dataset is one row per
person and stay, with the columns of that call. The parameters of the call go in a one-row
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
    "strata": {"draw": "per_cell", "slice": "compare:{axis}:outcome", "stratum": ["entry_cohort", "sex"]},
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


STATES = ["studying", "working", "sick", "pension", "other", "death"]


def stays(people: int, seed: int, *, daily: bool = False) -> pa.Table:
    """Yearly stays from 18 in five recurrent states and death, which absorbs.

    Each person stays a year, or with ``daily`` a whole number of days, in a
    state and moves at its end, or leaves follow-up at a random age through
    a stay that ends in ``censored``. Families of one to three people share
    a cluster; comparators carry weights of one over one to four.
    """
    rng = random.Random(seed)
    columns: dict[str, list] = {k: [] for k in ("id", "start", "stop", "from", "to", "weight", "exposed", "family")}
    person = family = 0
    while person < people:
        for _ in range(rng.choice((1, 1, 2, 3))):
            is_exposed = rng.random() < 0.2
            weight = 1.0 if is_exposed else 1.0 / rng.randrange(1, 5)
            age, state = 18.0, rng.choice(STATES[:2] if rng.random() < 0.9 else STATES[2:5])
            end = 18.0 + rng.randrange(1, 13) * (1.0 if not daily else rng.uniform(0.9, 1.0))
            while age < end:
                step = 1.0 if not daily else rng.randrange(200, 500) / 365.25
                stop = min(age + step, end)
                if stop >= end:
                    to = "censored"
                elif rng.random() < 0.01 * (1 + STATES.index(state)):
                    to = "death"
                elif rng.random() < 0.3:
                    to = rng.choice([s for s in STATES[:5] if s != state])
                else:
                    to = state
                if to == state:
                    # A stay that continues is one row until the state changes.
                    age = stop
                    if age < end:
                        continue
                    to = "censored"
                for key, value in zip(
                    columns,
                    (person, 18.0 if not columns["id"] or columns["id"][-1] != person else columns["stop"][-1],
                     stop, state, to, weight, is_exposed, family),
                    strict=True,
                ):
                    columns[key].append(value)
                if to in ("censored", "death"):
                    break
                age, state = stop, to
            person += 1
        family += 1
    return pa.table(
        {
            "id": pa.array(columns["id"], pa.int32()),
            "start": pa.array(columns["start"], pa.float64()),
            "stop": pa.array(columns["stop"], pa.float64()),
            "from": pa.array(columns["from"], pa.string()),
            "to": pa.array(columns["to"], pa.string()),
            "weight": pa.array(columns["weight"], pa.float64()),
            "exposed": pa.array(columns["exposed"], pa.bool_()),
            "family": pa.array(columns["family"], pa.int32()),
        }
    )


def with_returns(table: pa.Table, seed: int) -> pa.Table:
    """The stays with returns after a gap, and the families as text labels.

    A third of the people whose follow-up ends in ``censored`` before 27 come
    back one to three years later, in another living state, for one to
    three years. The families are labels, ``household-<code>``.
    """
    rng = random.Random(seed)
    columns = table.to_pydict()
    last: dict[int, int] = {person: row for row, person in enumerate(columns["id"])}
    for person, row in last.items():
        if columns["to"][row] != "censored" or columns["stop"][row] >= 27.0 or rng.random() > 1 / 3:
            continue
        start = columns["stop"][row] + rng.randint(1, 3)
        state = rng.choice([s for s in STATES[:5] if s != columns["from"][row]])
        for key, value in (("id", person), ("start", start), ("stop", start + rng.randint(1, 3)),
                           ("from", state), ("to", "censored"), ("weight", columns["weight"][row]),
                           ("exposed", columns["exposed"][row]), ("family", columns["family"][row])):
            columns[key].append(value)
    columns["family"] = [f"household-{f}" for f in columns["family"]]
    return pa.table(columns, schema=table.schema.set(
        table.schema.get_field_index("family"), pa.field("family", pa.string())))


#: The strata of the weights_recomputed call on the risk difference datasets.
STRATUM = ["entry_cohort", "sex"]

#: The state occupation datasets, with the ages they are read at.
STAY_DATASETS = {
    "stays_yearly": (lambda: stays(30_000, 21), [20.0, 25.0, 30.0]),
    "stays_daily": (lambda: stays(20_000, 22, daily=True), [19.5, 24.0, 29.0]),
    "stays_gaps": (lambda: with_returns(stays(20_000, 23), 24), [20.0, 25.0, 30.0]),
}

#: How each state occupation dataset reads a return after a gap.
STAY_GAPS = {"stays_yearly": "refuse", "stays_daily": "refuse", "stays_gaps": "delayed_entry"}

#: The parameters of the state occupation call besides the ages.
STAY_PARAMS = {
    "states": STATES,
    "replicates": 200,
    "seed": 271828,
    "level": 0.95,
    "slice": "compare:stays",
    "time_in_state": True,
    "origin": 18.0,
    "draws": True,
}


def validation(people: int, seed: int) -> pa.Table:
    """A look-back validation cohort: a reference case status, three shorter
    look-backs that each miss some cases, a group on the cases only, and a
    Boolean outcome missing for one in ten. Families of one to three people
    are coded with gaps, as codes of a larger frame are.
    """
    rng = random.Random(seed)
    columns: dict[str, list] = {k: [] for k in ("reference", *CLASSIFICATIONS, "family", "group", "outcome")}
    family = 0
    while len(columns["reference"]) < people:
        for _ in range(rng.choice((1, 1, 2, 3))):
            case = rng.random() < 0.2
            columns["reference"].append(case)
            for name, miss in zip(CLASSIFICATIONS, (0.3, 0.15, 0.05), strict=True):
                columns[name].append(case and rng.random() >= miss)
            columns["family"].append(3 * family)
            columns["group"].append(rng.choice(GROUPS[:4]) if case else None)
            columns["outcome"].append(None if rng.random() < 0.1 else rng.random() < 0.6)
        family += 1
    return pa.table(
        {
            **{k: pa.array(columns[k], pa.bool_()) for k in ("reference", *CLASSIFICATIONS)},
            "family": pa.array(columns["family"], pa.int32()),
            "group": pa.array(columns["group"], pa.string()),
            "outcome": pa.array(columns["outcome"], pa.bool_()),
        }
    )


#: The classifications of the validation datasets.
CLASSIFICATIONS = ["lookback_4", "lookback_8", "lookback_12"]

#: The validation datasets, for concordance and outcome_gap.
VALIDATION_DATASETS = {
    "validation_small": lambda: validation(200, 31),
    "validation": lambda: validation(100_000, 32),
}

#: The parameters of the concordance and outcome_gap calls.
VALIDATION_PARAMS = {"classifications": CLASSIFICATIONS, "replicates": 200, "seed": 161803, "level": 0.95,
                     "draws": True}


def income_panel(people: int, seed: int) -> pa.Table:
    """A person-age panel of an amount: families of one to three people, an
    exposed share, comparator weights below 1, each person followed over a
    stretch of ages from 18 to 30, and the amount zero for some and missing
    for one in twenty. Families are coded with gaps. A family's ``group``, one
    of three, follows from its code.
    """
    rng = random.Random(seed)
    columns: dict[str, list] = {k: [] for k in ("amount", "age", "weight", "exposed", "family")}
    person = family = 0
    while person < people:
        for _ in range(rng.choice((1, 1, 2, 3))):
            exposed = rng.random() < 0.3
            weight = 1.0 if exposed else rng.choice((0.25, 0.5, 1 / 3, 0.2))
            start = rng.randint(18, 24)
            for age in range(start, rng.randint(start, 30) + 1):
                u = rng.random()
                amount = None if u < 0.05 else 0.0 if u < 0.2 else round(rng.lognormvariate(12, 0.6), 2)
                columns["amount"].append(amount)
                columns["age"].append(age)
                columns["weight"].append(weight)
                columns["exposed"].append(exposed)
                columns["family"].append(family)
            person += 1
        family += 1
    return pa.table(
        {
            "amount": pa.array(columns["amount"], pa.float64()),
            "age": pa.array(columns["age"], pa.int32()),
            "weight": pa.array(columns["weight"], pa.float64()),
            "exposed": pa.array(columns["exposed"], pa.bool_()),
            "family": pa.array(columns["family"], pa.int32()),
            "group": pa.array([("a", "b", "c")[f % 3] for f in columns["family"]], pa.string()),
            "amount_zero": pa.array([None if a is None else float(a <= 0) for a in columns["amount"]],
                                    pa.float64()),
            "amount_positive": pa.array([a if a is not None and a > 0 else None for a in columns["amount"]],
                                        pa.float64()),
        }
    )


#: The income panels, for mean_difference.
INCOME_DATASETS = {
    "income_small": lambda: income_panel(60, 41),
    "income": lambda: income_panel(50_000, 42),
}

#: The parameters of the mean_difference call.
INCOME_PARAMS = {"values": ["amount"], "ages": list(range(18, 31)), "replicates": 200, "seed": 299792,
                 "level": 0.95, "quantiles": [0.25, 0.5, 0.75], "cumulative": True, "draws": True}

#: The parameters of the mean_difference call that splits the amount into its
#: parts, run with the families as text labels.
MARGIN_PARAMS = {"values": ["amount_zero", "amount", "amount_positive"], "ages": [25.0, 30.0],
                 "replicates": 200, "seed": 299792, "level": 0.95, "margins": "amount", "draws": True}

#: The parameters of the mean_difference call by group, one window per cell.
CELL_PARAMS = {"values": ["amount"], "replicates": 200, "seed": 299792, "level": 0.95, "by": ["group"],
               "draws": True}

#: The parameters of the heterogeneity call on the cohorts.
HETEROGENEITY_PARAMS = {"axis": "sex", "low": "female", "high": "male", "draws": True}


#: The parameters of the Markov test on the stay datasets.
MARKOV_PARAMS = {"states": STATES, "transitions": [["other", "working"], ["working", "other"],
                 ["studying", "working"]], "landmarks": [20.0, 22.0, 25.0], "replicates": 200,
                 "seed": 271828, "slice": "compare:markov"}

#: The parameters of the Kitagawa decomposition on the income panels.
KITAGAWA_PARAMS = {"value": "amount", "by": "group", "replicates": 200, "seed": 299792, "level": 0.95,
                   "slice": "compare:kitagawa"}


#: The parameters of the equity call on the cohorts, with the dataset's ages.
EQUITY_PARAMS = {"axis": "sex", "mix": "diagnosis_group", "min_level_exposed": 20, "min_group_exposed": 3,
                 "stratum": ["entry_cohort"], "replicates": 200, "seed": 314159, "slice": "compare:equity"}

#: The parameters of the within-family model on the income panels.
WITHIN_PARAMS = {"value": "amount", "terms": ["exposed", "age"], "replicates": 200, "seed": 299792,
                 "slice": "compare:within"}

#: The parameters of the negative control on the income panels.
NEGATIVE_PARAMS = {"value": "amount", "by": "group", "stratum": ["age"], "shares": {"a": 0.5, "b": 0.3, "c": 0.2},
                   "pools": {"ab": ["a", "b"]}, "contrasts": {"ab_minus_all": ("ab", "standardised")},
                   "replicates": 200, "seed": 299792, "slice": "compare:negative"}


def sequences(people: int, seed: int) -> pa.Table:
    """One row per person: a sequence of eight yearly states drawn from five
    courses, each position changed with probability 0.08, families of one to
    three, and comparator weights below 1.
    """
    rng = random.Random(seed)
    courses = ["SSSSEEEE", "SSSSSSEE", "SSNNNNUU", "SSSEEUEE", "NNNNNNNN"]
    columns: dict[str, list] = {k: [] for k in ("sequence", "weight", "exposed", "family")}
    family = 0
    while len(columns["sequence"]) < people:
        for _ in range(rng.choice((1, 1, 2, 3))):
            exposed = rng.random() < 0.3
            course = list(rng.choices(courses, weights=(5, 4, 2 + 2 * exposed, 3, 1 + exposed))[0])
            for at in range(len(course)):
                if rng.random() < 0.08:
                    course[at] = rng.choice("SENU")
            columns["sequence"].append("".join(course))
            columns["weight"].append(1.0 if exposed else rng.choice((0.25, 0.5, 1 / 3, 0.2)))
            columns["exposed"].append(exposed)
            columns["family"].append(family)
        family += 1
    return pa.table(
        {
            "sequence": pa.array(columns["sequence"], pa.string()),
            "weight": pa.array(columns["weight"], pa.float64()),
            "exposed": pa.array(columns["exposed"], pa.bool_()),
            "family": pa.array(columns["family"], pa.int32()),
        }
    )


#: The sequence datasets, for sequence_typology.
SEQUENCE_DATASETS = {
    "sequences_small": lambda: sequences(60, 51),
    "sequences": lambda: sequences(5_000, 52),
}

#: The parameters of the sequence typology.
TYPOLOGY_PARAMS = {"k": 5, "distance": "dhd", "replicates": 200, "seed": 299792, "slice": "compare:typology",
                   "stability_replicates": 20}

#: The parameters of the typology's checks, on the frames with a reference.
TYPOLOGY_CHECKS = {"k": 4, "distance": "dhd", "replicates": 0, "seed": 299792, "null_replicates": 20,
                   "quality_types": [2, 3, 4, 5, 6], "sensitivity_distance": "om", "assignments": True}


def with_reference(table: pa.Table) -> pa.Table:
    """The sequence frame with ``reference``, a partition of the people by
    family, null for every fifth family.
    """
    families = table.column("family").to_pylist()
    reference = [None if f % 5 == 0 else f % 3 for f in families]
    return table.append_column("reference", pa.array(reference, pa.int64()))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (make, extra) in DATASETS.items():
        write(make(), out / f"{name}.arrows")
        write(params_table(extra["ages"]), out / f"{name}.params.arrows")
    for name, (make, _) in STAY_DATASETS.items():
        write(make(), out / f"{name}.arrows")
    for name, make in VALIDATION_DATASETS.items():
        write(make(), out / f"{name}.arrows")
    for name, make in INCOME_DATASETS.items():
        write(make(), out / f"{name}.arrows")
    for name, make in SEQUENCE_DATASETS.items():
        frame = make()
        write(frame, out / f"{name}.arrows")
        write(with_reference(frame), out / f"{name}.reference.arrows")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
