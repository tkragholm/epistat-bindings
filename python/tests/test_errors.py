"""The error classes: one per kind of failure, the refused fits by concern, and the concept code."""

import pytest

import epistat

pa = pytest.importorskip("pyarrow")


def siblings(weight: list[float]) -> pa.Table:
    """Three families of two, the first with the weights of its first two rows from ``weight``."""
    return pa.table(
        {
            "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "exposed": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            "weight": weight + [1.0, 1.0, 1.0, 1.0],
            "family": pa.array([0, 0, 1, 1, 2, 2], pa.int32()),
        }
    )


def within(frame: pa.Table, **params):
    return epistat.estimate(
        "within_family", frame, {"value": "value", "terms": ["exposed"], "replicates": 0, "seed": 1, **params}
    )


def test_an_input_error_carries_the_concept_of_the_epistat_error():
    with pytest.raises(epistat.InputError, match="parameter level") as raised:
        within(siblings([1.0, 1.0]), level=2.0)
    assert isinstance(raised.value, ValueError)
    assert raised.value.code == "input.domain"


def test_an_error_of_the_package_has_no_code():
    with pytest.raises(epistat.InputError, match="unknown field `cells`") as raised:
        within(siblings([1.0, 1.0]), cells=1)
    assert raised.value.code is None
    with pytest.raises(epistat.UnsupportedError) as raised:
        epistat.estimate("cox", siblings([1.0, 1.0]), {})
    assert raised.value.code is None


def test_an_undefined_estimand_is_its_own_class():
    with pytest.raises(epistat.UndefinedError, match="weights sum to zero") as raised:
        within(siblings([0.0, 0.0]))
    assert isinstance(raised.value, RuntimeError)
    assert not isinstance(raised.value, ValueError)
    assert raised.value.code == "fit.undefined"


@pytest.mark.parametrize(
    "concern",
    [
        epistat.NotConverged,
        epistat.Separation,
        epistat.CellsFailed,
        epistat.AlmostSolved,
        epistat.LimitReached,
        epistat.OffTable,
    ],
)
def test_each_refusal_is_a_refused_fit(concern):
    assert issubclass(concern, epistat.RefusedFit)
    assert issubclass(concern, RuntimeError)
    assert not issubclass(concern, ValueError)


def test_the_classes_of_failed_computations_are_runtime_errors():
    for failure in (epistat.RefusedFit, epistat.UndefinedError, epistat.NumericalError):
        assert issubclass(failure, RuntimeError)
    assert issubclass(epistat.InputError, ValueError)
    assert issubclass(epistat.UnsupportedError, NotImplementedError)
