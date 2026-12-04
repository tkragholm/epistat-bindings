"""One estimate through an installed wheel: the check of a built wheel.

Needs only the installed ``epistat`` and ``pyarrow``::

    python tools/smoke_estimate.py
"""

from importlib.metadata import version

import pyarrow as pa

import epistat

frame = pa.table(
    {
        "time": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.5, 3.5],
        "event": pa.array([1, 0, 2, 1, 0, 1, 1, 0], pa.int32()),
        "exposed": [True] * 4 + [False] * 4,
        "family": [0, 1, 2, 3, 4, 5, 6, 6],
    }
)
params = {"ages": [2.0, 4.0], "replicates": 200, "seed": 1, "draws": True}
result = pa.table(epistat.estimate("risk_difference", frame, params))
assert result.num_rows == 2, result
assert result.column("estimate").to_pylist()[0] is not None, result
earlier = pa.table(
    {
        "key": ["a", "b"],
        "estimate": result.column("estimate").to_pylist(),
        "draws": result.column("draws").combine_chunks(),
    }
)
combined = pa.table(
    epistat.estimate(
        "combine", earlier, {"combinations": [{"key": "b-a", "rule": "difference", "of": ["b", "a"]}]}
    )
)
assert combined.column("replicates").to_pylist() == [200], combined
print(f"epistat {version('epistat')}: {len(epistat.kinds())} kinds, one estimate and one combination ran")
