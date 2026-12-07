"""The Python package: Arrow frames in, an Arrow frame out, and what it refuses.

Polars, pyarrow, pandas and DuckDB are used here only to show that frames
from each give the same result; the package itself imports none of them.
"""

from pathlib import Path

import pytest

import epistat

pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")


def call(kind: str, frame, **params):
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

EXAMPLE = Path(__file__).parents[2] / "crates/epistat-bindings/tests/data/example.toml"
ARGS = {"ages": [2, 4, 10], "replicates": 50, "seed": 1, "by": ["sex"], "draws": True}


def frame() -> pa.Table:
    return pa.table(
        {
            "time": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.5, 3.5],
            "event": pa.array([1, 0, 2, 1, 0, 1, 1, 0], pa.int32()),
            "exposed": [True] * 4 + [False] * 4,
            "family": [0, 1, 2, 3, 4, 5, 6, 6],
            "sex": ["m", "f", "m", "f", "m", "f", "m", "f"],
        }
    )


class ArrayOnly:
    """An object with only ``__arrow_c_array__``, as some libraries export one batch."""

    def __init__(self, batch):
        self.batch = batch

    def __arrow_c_array__(self, requested_schema=None):
        return self.batch.__arrow_c_array__(requested_schema)


def test_the_package_imports_no_frame_library():
    source = Path(epistat.__file__).read_text()
    assert "import polars" not in source and "import pyarrow" not in source


def test_frames_from_each_library_give_the_same_result():
    reference = pa.table(call("risk_difference", frame(), **ARGS))
    others = {
        "polars": pl.from_arrow(frame()),
        "pyarrow batch": frame().to_batches()[0],
        "array only": ArrayOnly(frame().to_batches()[0]),
    }
    pandas = pytest.importorskip("pandas")
    others["pandas"] = pandas.DataFrame(frame().to_pydict()).astype({"event": "int32"})
    duckdb = pytest.importorskip("duckdb")
    cohort = frame()  # noqa: F841, read by name in the query
    others["duckdb"] = duckdb.sql("select * from cohort")
    for name, other in others.items():
        assert pa.table(call("risk_difference", other, **ARGS)).equals(reference), name


def test_the_result_is_an_arrow_frame_any_library_takes():
    result = call("risk_difference", frame(), ages=[2, 4, 10], replicates=50, seed=1, by=["sex"])
    assert isinstance(result, epistat.ArrowFrame)
    assert len(result) == 9
    assert result.column_names == [
        *["axis", "level", "age", "estimate", "lower", "upper", "horizon", "exposed", "comparator"],
        *["n_exposed", "n_comparator", "events_exposed", "events_comparator", "replicates"],
    ]
    # Each import shares the same buffers, so the result can be taken more than once.
    as_polars = pl.DataFrame(result)
    as_table = pa.table(result)
    as_batch = pa.record_batch(result)
    assert as_polars.equals(pl.from_arrow(as_table))
    assert as_batch.equals(as_table.to_batches()[0])
    assert as_polars.get_column("level").to_list()[3:] == ["f", "f", "f", "m", "m", "m"]


def test_undefined_values_are_null():
    result = pl.DataFrame(call("risk_difference", frame(), ages=[10], replicates=50, seed=1, by=["sex"]))
    male = result.filter(pl.col("level") == "m").row(0, named=True)
    assert male["horizon"] == 5.0
    assert male["estimate"] is None and male["lower"] is None and male["upper"] is None


def test_draws_come_as_a_list_column():
    result = pa.table(call("risk_difference", frame(), ages=[2, 4], replicates=7, seed=3, draws=True))
    assert result.schema.field("draws").type == pa.list_(pa.float64())
    assert [len(d) for d in result.column("draws").to_pylist()] == [7, 7]


def test_a_seed_beyond_a_toml_integer_goes_as_digits():
    result = pa.table(call("risk_difference", frame(), ages=[2], replicates=3, seed=2**64 - 1, draws=True))
    assert len(result.column("draws").to_pylist()[0]) == 3


def test_refusals_raise_the_package_errors():
    times = pa.array([1.0, 2.0, None, 4.0, 5.0, 6.0, 2.5, 3.5])
    with pytest.raises(epistat.InputError, match="column time has a null in row 2"):
        call("risk_difference", frame().set_column(0, "time", times), ages=[2], replicates=0, seed=1)
    with pytest.raises(epistat.InputError, match="unknown field `cells`"):
        epistat.estimate(
            "risk_difference",
            frame(),
            {"ages": [2.0], "cause": 1, "replicates": 0, "seed": 1, "level": 0.95, "cells": 1},
        )
    with pytest.raises(epistat.UnsupportedError):
        epistat.estimate("cox", frame(), {})
    with pytest.raises(TypeError, match="Arrow PyCapsule interface"):
        call("risk_difference", {"time": [1.0]}, ages=[1], replicates=0, seed=1)


def test_the_specification_reads_with_its_arms():
    spec = epistat.read_spec(EXAMPLE)
    assert spec["study"]["name"] == "example_study"
    assert spec["headline"] == ["main_risk", "occupancy"]
    assert len(spec["arms"]) == 5
    arm = epistat.read_spec(EXAMPLE, arm="any_age")
    assert arm["arm"] == "any_age"
    assert arm["exposure"]["window"]["start_age"] == "any"
    text = EXAMPLE.read_text().replace("start_age = 6", 'start_age = "anytime"')
    with pytest.raises(epistat.SpecError, match=r"^exposure\.window\.start_age: "):
        epistat.read_spec(text)


def test_a_per_cell_draw_and_a_slice_move_the_draws_only():
    shared = pl.DataFrame(call("risk_difference", frame(), **ARGS))
    per_cell = pl.DataFrame(call("risk_difference", frame(), **ARGS, draw="per_cell"))
    sliced = pl.DataFrame(
        call("risk_difference", frame(), **ARGS, draw="per_cell", slice="study:{axis}:outcome")
    )
    assert shared["estimate"].to_list() == per_cell["estimate"].to_list()
    assert shared["draws"].to_list() != per_cell["draws"].to_list()
    assert per_cell["draws"].to_list() != sliced["draws"].to_list()
    levels = pl.DataFrame(
        call("risk_difference",
            frame(), **ARGS, draw="per_cell", slice="study:{axis}:outcome", overall=False
        )
    )
    assert levels["draws"].to_list() == sliced["draws"].to_list()[3:]


def test_the_plan_lists_each_call_with_its_parameters():
    calls = epistat.plan(EXAMPLE)
    main = [c for c in calls if c["estimand"] == "main_risk" and c["kind"] == "risk_difference"]
    assert [c["outcome"] for c in main] == ["school_completion", "first_idle_year"]
    params = main[0]["params"]
    assert params["ages"] == [16.0, 18.0, 20.0, 22.0, 24.0, 26.0]
    e_value = next(c for c in calls if c["kind"] == "e_value")
    assert e_value["reads"] == "bands:school_completion"
    assert (params["replicates"], params["seed"], params["level"]) == (199, 99, 0.9)
    assert params["slice"] == "primary:school_completion"
    typology = [c for c in calls if c["estimand"] == "sequences"]
    assert [c["runs"] for c in typology] == [True, True]
    assert typology[0]["params"]["assignments"] is True
    assert typology[1]["reads"] == "trajectory_types"
    arm = epistat.plan(EXAMPLE, arm="inpatient_only")
    assert {c["estimand"] for c in arm} == {"main_risk", "occupancy"}
    with pytest.raises(epistat.SpecError, match="no arm"):
        epistat.plan(EXAMPLE, arm="nonesuch")


def test_a_planned_call_runs_on_its_frame():
    call = next(c for c in epistat.plan(EXAMPLE) if c["estimand"] == "by_group")
    events = frame().append_column("weight", pa.array([1.0] * 8))
    result = pl.DataFrame(epistat.estimate(call["kind"], events, call["params"]))
    assert result["axis"].unique().to_list() == ["sex"]


def stays() -> pa.Table:
    return pa.table(
        {
            "id": [0, 0, 1, 2, 3, 3],
            "start": [0.0, 1.0, 0.0, 0.0, 0.0, 2.0],
            "stop": [1.0, 3.0, 2.0, 3.0, 2.0, 4.0],
            "from": ["a", "b", "a", "b", "a", "b"],
            "to": ["b", "dead", "gone", "a", "b", "gone"],
            "exposed": [True, True, True, False, False, False],
            "family": [0, 0, 1, 2, 3, 3],
        }
    )


def test_the_state_occupation_reads_each_arm_at_each_age():
    result = pl.DataFrame(
        call("state_occupation",
            stays(), ages=[1, 2, 9], states=["a", "b", "dead"], replicates=20, seed=1,
            time_in_state=True, origin=0,
        )
    )
    occupation = result.filter(pl.col("measure") == "occupation")
    assert occupation.height == 2 * 3 * 3
    exposed = occupation.filter((pl.col("arm") == "exposed") & (pl.col("age") == 1.0))
    assert exposed["estimate"].to_list() == [0.5, 0.5, 0.0]
    assert occupation.filter(pl.col("age") == 9.0)["estimate"].null_count() == 6
    with pytest.raises(epistat.InputError, match="origin"):
        call("state_occupation", stays(), ages=[1], states=["a", "b"], replicates=0, seed=1,
                                 time_in_state=True)


def test_a_return_in_another_state_is_a_delayed_entry_on_request():
    gap = stays().to_pydict()
    # Person 1 comes back in b at 3 after leaving a at 2.
    for column, value in [("id", 1), ("start", 3.0), ("stop", 4.0), ("from", "b"), ("to", "gone"),
                          ("exposed", True), ("family", 1)]:
        gap[column].append(value)
    gap = pa.table(gap)
    args = {"ages": [1, 3.5], "states": ["a", "b", "dead"], "replicates": 20, "seed": 1}
    with pytest.raises(epistat.InputError):
        call("state_occupation", gap, **args)
    result = pl.DataFrame(call("state_occupation", gap, gaps="delayed_entry", **args))
    assert result.height == 2 * 2 * 3
    assert result["estimate"].null_count() == 0


def test_the_weights_recomputed_read_both_intervals_from_one_draw():
    frame = pa.table(
        {
            "time": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.5, 3.5],
            "event": pa.array([1, 0, 1, 1, 0, 0, 1, 0], pa.int32()),
            "weight": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 0.5, 0.5],
            "exposed": [True] * 4 + [False] * 4,
            "family": pa.array(range(8), pa.int32()),
            "sex": ["m", "f"] * 4,
        }
    )
    result = pl.DataFrame(
        call("weights_recomputed", frame, ages=[2, 4], stratum=["sex"], replicates=50, seed=1, draws=True)
    )
    assert result["replicates"].to_list() == [50, 50]
    assert result["fixed_draws"].list.len().to_list() == [50, 50]
    difference = pl.DataFrame(call("risk_difference", frame, ages=[2, 4], replicates=0, seed=1))
    assert result["estimate"].to_list() == difference["estimate"].to_list()
    with pytest.raises(epistat.InputError, match="stratum"):
        call("weights_recomputed", frame, ages=[2], stratum=[], replicates=5, seed=1)


def test_a_standardised_level_takes_the_comparators_of_its_strata():
    frame = pa.table(
        {
            "time": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "event": pa.array([1, 0, 1, 1, 0, 1], pa.int32()),
            "exposed": [True, True, False, False, False, False],
            "family": pa.array(range(6), pa.int32()),
            "key": ["a", "b", "a", "b", "b", "c"],
            "group": ["x", "y", None, None, None, None],
        }
    )
    result = pl.DataFrame(
        call("risk_difference",
            frame, ages=[3], replicates=0, seed=1, by=["group"], overall=False, stratum=["key"]
        )
    )
    alone = pl.DataFrame(call("risk_difference", frame.take([0, 2]), ages=[3], replicates=0, seed=1))
    assert result["level"].to_list() == ["x", "y"]
    assert result["estimate"][0] == alone["estimate"][0]


def test_the_rank_sets_rank_each_level_at_each_age():
    n = 90
    frame = pa.table(
        {
            "time": [1.0 + ((i * 37) % 70) / 10 for i in range(n)],
            "event": pa.array([[1, 0, 2, 1, 1, 0][i % 6] for i in range(n)], pa.int32()),
            "exposed": [i % 3 != 0 for i in range(n)],
            "family": pa.array([i // 3 for i in range(n)], pa.int32()),
            "group": [["a", "b", "c"][(i // 3) % 3] for i in range(n)],
        }
    )
    result = pl.DataFrame(call("rank_sets", frame, ages=[3, 6], axis="group", replicates=60, seed=11))
    assert result.height == 6
    assert sorted(result.filter(pl.col("age") == 3.0)["rank"].to_list()) == [1, 2, 3]
    assert (result["rank_low"] <= result["rank"]).all() and (result["rank"] <= result["rank_high"]).all()


def test_the_ratio_scale_holds_both_arms_and_their_ratio():
    result = pl.DataFrame(call("risk_ratio", frame(), ages=[2, 4], replicates=40, seed=3, draws=True))
    difference = pl.DataFrame(call("risk_difference", frame(), ages=[2, 4], replicates=40, seed=3))
    assert result.columns[:4] == ["axis", "level", "age", "exposed"]
    for row, other in zip(result.iter_rows(named=True), difference.iter_rows(named=True), strict=True):
        assert row["exposed"] - row["comparator"] == other["estimate"]
        if row["comparator"] > 0:
            assert row["ratio"] == row["exposed"] / row["comparator"]
        else:
            assert row["ratio"] is None
        assert len(row["exposed_draws"]) == 40


def validation() -> pa.Table:
    n = 30
    return pa.table(
        {
            "reference": [i % 3 != 2 for i in range(n)],
            "short": [i % 3 == 0 for i in range(n)],
            "family": pa.array([i // 2 for i in range(n)], pa.int32()),
            "group": [("a" if i % 4 < 2 else "b") if i % 3 != 2 else None for i in range(n)],
            "outcome": [None if i % 5 == 2 else i % 2 == 0 for i in range(n)],
        }
    )


def test_the_concordance_has_a_row_per_slice_and_classification():
    result = pl.DataFrame(
        call("concordance", validation(), classifications=["short"], replicates=30, seed=1, by="group")
    )
    assert result["level"].to_list() == ["overall", "a", "b"]
    overall = result.row(0, named=True)
    assert (overall["true_positives"], overall["false_negatives"]) == (10, 10)
    assert overall["sensitivity"] == 0.5
    # Within a group everyone is a reference case, so kappa is undefined.
    assert result["kappa"].to_list()[1:] == [None, None]


def test_a_classification_is_adequate_at_its_thresholds():
    frame = validation()
    met = pl.DataFrame(
        call("concordance", frame, classifications=["short"], replicates=30, seed=1, min_sensitivity=0.5)
    )
    assert met["adequate"].to_list() == [True]
    grouped = pl.DataFrame(
        call("concordance",
            frame,
            classifications=["short"],
            replicates=30,
            seed=1,
            by="group",
            min_sensitivity=0.5,
            min_kappa=-1.0,
        )
    )
    # Kappa is undefined within a group, so no group is adequate.
    assert grouped["adequate"].to_list() == [True, False, False]


def test_the_outcome_gap_leaves_out_unobserved_outcomes():
    result = pl.DataFrame(call("outcome_gap", validation(), classifications=["short"], replicates=30, seed=1))
    row = result.row(0, named=True)
    cases = [i for i in range(30) if i % 3 != 2 and i % 5 != 2]
    assert row["n_missed"] + row["n_found"] == len(cases)
    assert row["estimate"] == row["missed"] - row["found"]


def panel() -> pa.Table:
    n = 24
    return pa.table(
        {
            "pay": [None if i == n - 1 else float((i * 7) % 11) for i in range(n)],
            "age": [20.0 if i < 12 else 21.0 for i in range(n)],
            "weight": [1.0 if (i % 12) % 3 == 0 else 0.5 for i in range(n)],
            "exposed": [(i % 12) % 3 == 0 for i in range(n)],
            "family": pa.array([(i % 12) // 2 for i in range(n)], pa.int32()),
        }
    )


def test_the_mean_difference_sums_over_the_ages():
    result = pl.DataFrame(
        call("mean_difference",
            panel(), values=["pay"], ages=[20, 21], replicates=30, seed=1, quantiles=[0.5], cumulative=True
        )
    )
    assert result["statistic"].to_list() == ["mean", "quantile", "mean", "quantile", "cumulative_mean"]
    means = result.filter(pl.col("statistic") == "mean")
    assert means["n_comparator"].to_list() == [8, 7]
    assert result["estimate"][-1] == sum(means["estimate"])
    assert result["exposed"][1] == 8.0


def test_the_margins_split_the_mean_difference():
    base = pl.DataFrame(panel()).with_columns(
        (pl.col("pay") <= 0).cast(pl.Float64).alias("pay_zero"),
        pl.when(pl.col("pay") > 0).then(pl.col("pay")).alias("pay_positive"),
    )
    result = pl.DataFrame(
        call("mean_difference",
            base, values=["pay_zero", "pay", "pay_positive"], ages=[20, 21], replicates=30, seed=1,
            margins="pay",
        )
    )
    parts = result.filter(pl.col("statistic").is_in(["extensive", "intensive"]))
    assert parts["value"].to_list() == ["pay"] * 4
    means = result.filter(pl.col("value") == "pay")["estimate"].head(2).to_list()
    by_age = parts.group_by("age", maintain_order=True).agg(pl.col("estimate").sum())
    assert by_age["estimate"].to_list() == pytest.approx(means)


def test_cluster_labels_are_numbered_in_order_of_first_appearance():
    labels = [f"f{(i % 12) // 2:02d}" for i in range(24)]
    codes = pl.DataFrame(panel())
    text = codes.with_columns(pl.Series("family", labels))
    categorical = codes.with_columns(pl.Series("family", labels, dtype=pl.Categorical))
    expected = pl.DataFrame(call("mean_difference", codes, values=["pay"], ages=[20], replicates=30, seed=1,
                                                    draws=True))
    for frame in (text, categorical):
        got = pl.DataFrame(call("mean_difference", frame, values=["pay"], ages=[20], replicates=30, seed=1,
                                                   draws=True))
        assert got.equals(expected)


def test_prevalence_rank_sets_count_the_observed_values():
    n = 90
    people = pa.table(
        {
            "state": [None if i % 11 == 5 else (i * 7) % 5 < 2 + (i % 3) // 2 for i in range(n)],
            "weight": [1.0 if i % 3 == 0 else 0.5 for i in range(n)],
            "exposed": [i % 3 == 0 for i in range(n)],
            "family": pa.array([i // 3 for i in range(n)], pa.int32()),
            "group": [("a", "b", "c")[(i // 5) % 3] for i in range(n)],
        }
    )
    result = pl.DataFrame(
        call("prevalence_rank_sets", people, value="state", axis="group", replicates=40, seed=1)
    )
    assert result["level"].to_list() == ["a", "b", "c"]
    observed = [i for i in range(n) if i % 3 == 0 and i % 11 != 5 and (i // 5) % 3 == 0]
    assert result["n_exposed"][0] == len(observed)
    assert "age" not in result.columns


def test_the_mean_difference_has_a_cell_per_level():
    halves = panel().append_column("half", pa.array(["a" if (i % 12) < 6 else "b" for i in range(24)]))
    result = pl.DataFrame(
        call("mean_difference", halves, values=["pay"], replicates=30, seed=1, by=["half"], overall=False)
    )
    assert result["level"].to_list() == ["a", "b"]
    assert result["age"].null_count() == 2


def cohort() -> pa.Table:
    n = 60
    return pa.table(
        {
            "time": [1.0 + ((i * 37) % 70) / 10.0 for i in range(n)],
            "event": pa.array([(1, 0, 2, 1, 1, 0)[i % 6] for i in range(n)], pa.int32()),
            "exposed": [i % 3 != 0 for i in range(n)],
            "family": pa.array([i // 3 for i in range(n)], pa.int32()),
            "group": [("a", "b")[(i // 5) % 2] for i in range(n)],
        }
    )


def test_the_heterogeneity_compares_the_levels_effects():
    args = {"ages": [4, 5], "replicates": 40, "seed": 5, "slice": "h"}
    result = pl.DataFrame(call("heterogeneity", cohort(), axis="group", low="a", high="b", **args))
    levels = pl.DataFrame(call("risk_ratio", cohort(), by=["group"], overall=False, **args))
    gap = (levels["exposed"] - levels["comparator"]).to_list()
    assert result["difference"].to_list() == [gap[0] - gap[2], gap[1] - gap[3]]
    assert result["low_ratio"].to_list() == levels["ratio"].to_list()[:2]
    only = call("heterogeneity", cohort(), axis="group", low="a", high="b", scales=["ratio"], **args)
    assert "difference" not in only.column_names


def test_the_e_values_read_a_risk_ratio_result():
    ratios = call("risk_ratio", cohort(), ages=[4, 5], replicates=40, seed=5)
    result = pl.DataFrame(call("e_value", ratios, ages=[5]))
    assert result["age"].to_list() == [5.0]
    ratio = result["ratio"][0]
    rr = 1 / ratio if ratio < 1 else ratio
    assert result["e_value"][0] == pytest.approx(rr + (rr * (rr - 1)) ** 0.5, rel=1e-14)
    assert set(result.columns) >= {"e_value_limit", "complement_ratio", "e_value_complement"}


def markov_stays() -> pa.Table:
    """Two arms of four people moving between a and b, one returning after a gap."""
    return pa.table(
        {
            "id": pa.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 6, 6, 7], pa.int32()),
            "start": [0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 1.5, 0.0, 0.0, 3.0, 0.0],
            "stop": [2.0, 5.0, 1.0, 4.0, 6.0, 3.0, 6.0, 1.5, 5.0, 6.0, 2.5, 6.0, 5.0],
            "from": ["a", "b", "a", "b", "a", "a", "b", "a", "b", "a", "a", "b", "b"],
            "to": ["b", "a", "b", "gone", "gone", "gone", "gone", "b", "gone", "gone", "b", "gone", "gone"],
            "exposed": [True] * 7 + [False] * 6,
        }
    )


def test_the_markov_test_has_a_row_per_landmark_and_qualifying_state():
    result = pl.DataFrame(
        call("markov_test",
            markov_stays(), states=["a", "b"], transitions=[("a", "b"), ("b", "a")],
            landmarks=[0.5, 1.5], replicates=20, seed=1, slice="m",
        )
    )
    exposed = result.filter((pl.col("arm") == "exposed") & (pl.col("from") == "a"))
    assert exposed["qualifying"].to_list() == ["a", "b", "a", "b"]
    assert exposed["landmark"].to_list() == [0.5, 0.5, 1.5, 1.5]
    # Only the exposed move from b to a.
    assert result.filter(pl.col("from") == "b")["arm"].unique().to_list() == ["exposed"]
    with pytest.raises(epistat.InputError, match="to itself"):
        call("markov_test", markov_stays(), states=["a", "b"], transitions=[("a", "a")],
                            landmarks=[1.0], replicates=0, seed=1)


def test_the_kitagawa_parts_add_to_the_gap():
    people = pa.table(
        {
            "value": [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            "school": ["short", "short", "short", "long", "short", "long", "long", "long", "rare"],
            "exposed": [True] * 4 + [False] * 5,
            "family": pa.array([0, 0, 1, 2, 3, 4, 4, 5, 6], pa.int32()),
        }
    )
    result = pl.DataFrame(call("kitagawa", people, value="value", by="school", replicates=50, seed=1))
    assert result["reference"].to_list() == ["comparator", "exposed"]
    parts = result["composition"] + result["rate"] + result["unmatched"]
    assert all(abs(a - b) < 1e-12 for a, b in zip(parts, result["gap"], strict=True))
    assert result["unmatched_levels"].to_list() == [1, 1]
    with pytest.raises(epistat.InputError, match="cancellation"):
        call("kitagawa", people, value="value", by="school", replicates=0, seed=1, cancellation=-1)


def equity_people() -> pa.Table:
    n = 120
    return pa.table(
        {
            "time": [1.0 + (i * 7 % 11) * 0.5 - (0.6 if i % 3 == 0 else 0.0) for i in range(n)],
            "event": pa.array([int(i % 4 != 1) for i in range(n)], pa.int32()),
            "exposed": [i % 3 == 0 for i in range(n)],
            "family": pa.array([i // 2 for i in range(n)], pa.int32()),
            "region": ["east" if i < n // 2 else "west" for i in range(n)],
            "condition": [("heart", "lung")[i % 2] if i % 3 == 0 else None for i in range(n)],
        }
    )


def test_the_equity_puts_the_reference_first():
    result = pl.DataFrame(
        call("equity", equity_people(), ages=[4.0], replicates=20, seed=1, axis="region",
                       mix="condition", min_level_exposed=5, min_group_exposed=2, reference="west")
    )
    assert result["level"].to_list() == ["west", "east"]
    assert result["status"].to_list() == ["reference", "standardised"]
    assert result["gap"][0] is None
    with pytest.raises(epistat.InputError, match="also the axis"):
        call("equity", equity_people(), ages=[4.0], replicates=0, seed=1, axis="region",
                       mix="region", min_level_exposed=5, min_group_exposed=2)


def test_the_within_family_model_keeps_families_of_two():
    siblings = pa.table(
        {
            "value": [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "exposed": [True, False, True, False, True, False, False, True, True],
            "year": [1990.0, 1992.0, 1991.0, None, 1993.0, 1995.0, 1990.0, 1994.0, 1999.0],
            "family": pa.array([0, 0, 1, 1, 2, 2, 3, 3, 4], pa.int32()),
        }
    )
    result = pl.DataFrame(
        call("within_family", siblings, value="value", terms=["exposed", "year"], replicates=20, seed=1)
    )
    assert result["term"].to_list() == ["exposed", "year"]
    assert result["people"].to_list() == [6, 6]
    assert result["dropped"].to_list() == [1, 1]
    with pytest.raises(epistat.InputError, match="also the value"):
        call("within_family", siblings, value="value", terms=["value"], replicates=0, seed=1)


def test_the_negative_control_writes_levels_then_pools_then_contrasts():
    people = pa.table(
        {
            "value": [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            "group": ["a", "a", "a", "b", "b", "c", None, None, None, None, None, None],
            "exposed": [True] * 6 + [False] * 6,
            "family": pa.array(range(12), pa.int32()),
            "sex": ["f", "m"] * 6,
        }
    )
    result = pl.DataFrame(
        call("negative_control",
            people, value="value", by="group", stratum=["sex"], shares={"a": 0.5, "b": 0.3, "c": 0.2},
            pools={"ab": ["a", "b"]}, contrasts={"ab_minus_all": ("ab", "standardised")},
            replicates=20, seed=1,
        )
    )
    assert result["kind"].to_list() == ["level"] * 3 + ["pool"] * 2 + ["contrast"]
    assert result["scope"].to_list() == ["a", "b", "c", "standardised", "ab", "ab_minus_all"]
    with pytest.raises(epistat.InputError, match="is not a pool"):
        call("negative_control", people, value="value", by="group", replicates=0, seed=1,
                                 contrasts={"x": ("ab", "standardised")})


def test_the_sequence_typology_writes_types_then_stability():
    courses = ["aaabbb", "aaaaab", "accccc", "abbbbb", "cccccc"]
    people = pa.table(
        {
            "sequence": [courses[i % 5] for i in range(60)],
            "exposed": [i % 3 == 0 for i in range(60)],
            "family": pa.array([i // 2 for i in range(60)], pa.int32()),
        }
    )
    result = pl.DataFrame(
        call("sequence_typology", people, k=3, distance="hamming", replicates=20, seed=1,
                                  stability_replicates=5)
    )
    assert result["part"].to_list() == ["type"] * 3 + ["stability"] * 3
    assert result.filter(pl.col("part") == "stability")["k"].to_list() == [2, 3, 4]
    assert result["medoid"].drop_nulls().n_unique() == 3
    with pytest.raises(epistat.InputError, match="parameter distance"):
        call("sequence_typology", people, k=3, distance="lcs", replicates=0, seed=1)


def test_the_typology_checks_null_models_refits_and_a_reference():
    courses = ["aaabbb", "aaaaab", "accccc", "abbbbb", "cccccc"]
    people = pa.table(
        {
            "sequence": [courses[(i * 7 // 3) % 5] for i in range(60)],
            "exposed": [i % 3 == 0 for i in range(60)],
            "family": pa.array([i // 2 for i in range(60)], pa.int32()),
        }
    )
    result = pl.DataFrame(
        call("sequence_typology", people, k=3, distance="dhd", replicates=0, seed=1,
                                  null_replicates=10, null_types=[3], quality_types=[2, 3],
                                  sensitivity_distance="om", assignments=True)
    )
    parts = result["part"].to_list()
    assert parts == ["type"] * 3 + ["null"] * 4 + ["quality"] * 2 + ["distance"] + ["assignment"] * 60
    nulls = result.filter(pl.col("part") == "null")
    assert nulls["null_model"].to_list() == [
        "state_independence", "first_order_markov", "randomised_sequencing", "randomised_duration",
    ]
    assert (nulls["replicates"] + nulls["degenerate"]).to_list() == [10] * 4
    observed = result.filter(pl.col("part") == "type")["silhouette"][0]
    assert nulls["silhouette"].to_list() == [observed] * 4
    quality = result.filter(pl.col("part") == "quality")
    assert quality.filter(pl.col("k") == 3)["silhouette"].item() == observed
    types = result.filter(pl.col("part") == "assignment")["type"].to_list()
    with_reference = people.append_column(
        "reference", pa.array([None if i % 6 == 0 else t for i, t in enumerate(types)], pa.int64())
    )
    agreement = pl.DataFrame(
        call("sequence_typology", with_reference, k=3, distance="dhd", replicates=0, seed=1)
    ).filter(pl.col("part") == "agreement")
    assert agreement.select("adjusted_rand", "share_agreeing", "people").row(0) == (1.0, 1.0, 50)
    with pytest.raises(epistat.InputError, match="null_types"):
        call("sequence_typology", people, k=3, distance="dhd", replicates=0, seed=1, null_types=[1])


def test_every_kind_is_described():
    assert "combine" in epistat.kinds()
    for kind in epistat.kinds():
        description = epistat.describe(kind)
        assert description["kind"] == kind
        assert description["inputs"] and description["params"] and description["result"]
    with pytest.raises(epistat.UnsupportedError):
        epistat.describe("no_such_kind")


def test_frames_pass_by_name():
    draws = pa.array([[0.1, 0.2, 0.3, 0.4], [0.0, 0.1, None, 0.1]], pa.list_(pa.float64()))
    earlier = pa.table({"key": ["a", "b"], "estimate": [0.25, 0.05], "draws": draws})
    params = {"combinations": [{"key": "a-b", "rule": "difference", "of": ["a", "b"]}]}
    by_name = pa.table(epistat.estimate("combine", {"estimates": earlier}, params))
    single = pa.table(epistat.estimate("combine", pl.from_arrow(earlier), params))
    assert by_name.equals(single)
    row = by_name.to_pylist()[0]
    assert row["estimate"] == 0.25 - 0.05
    assert row["draws"] == [0.1 - 0.0, 0.2 - 0.1, None, 0.4 - 0.1]
    assert row["replicates"] == 3
    with pytest.raises(epistat.InputError, match="reads no frame named"):
        epistat.estimate("combine", {"rows": earlier}, params)


def test_parameters_may_come_as_toml_text():
    text = "ages = [2.0, 4.0, 10.0]\nreplicates = 50\nseed = 1\nby = [\"sex\"]\n"
    assert pa.table(epistat.estimate("risk_difference", frame(), text)).equals(
        pa.table(epistat.estimate("risk_difference", frame(), {"ages": [2, 4, 10], "replicates": 50, "seed": 1, "by": ["sex"]}))
    )
