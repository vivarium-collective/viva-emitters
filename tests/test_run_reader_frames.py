"""RunReader.frames(observable) -> (times, ndarray[t, ...]) across the three backends.

The array-aware companion to series(): series() returns a scalar `value` column and so cannot
represent a vector/array observable without losing it; frames() returns the whole per-tick
array stacked time-major. This is the public replacement for reaching into the private
_sqlite_rows to read array observables (the evaluator's old workaround).
"""
import numpy as np
import polars as pl
import pytest

from viva_emitters.run_reader import RunReader


# ---------------------------------------------------------------- sqlite

def _make_sqlite_array(tmp_path):
    """2-generation sqlite store via the real SQLiteEmitter, with an ARRAY observable."""
    from bigraph_schema import allocate_core

    from viva_emitters.sqlite_emitter import SQLiteEmitter

    e1 = SQLiteEmitter(
        {"emit": {"listeners": "node", "global_time": "node"},
         "file_path": str(tmp_path), "simulation_id": "sim_gen=1", "db_file": "h.db"},
        core=allocate_core())
    e1.update({"listeners": {"counts": [1.0, 2.0, 3.0]}, "global_time": 0.0})
    e1.update({"listeners": {"counts": [4.0, 5.0, 6.0]}, "global_time": 5.0})
    e1.close()
    e2 = SQLiteEmitter(
        {"emit": {"listeners": "node", "global_time": "node"},
         "file_path": str(tmp_path), "simulation_id": "sim_gen=2", "db_file": "h.db"},
        core=allocate_core())
    e2.update({"listeners": {"counts": [7.0, 8.0, 9.0]}, "global_time": 0.0})
    e2.close()
    return tmp_path / "h.db"


def test_sqlite_frames_array(tmp_path):
    r = RunReader.open(str(_make_sqlite_array(tmp_path)))
    times, values = r.frames("listeners.counts")
    assert times.tolist() == [0.0, 5.0, 6.0]           # abs_time stitched across generations
    assert values.shape == (3, 3)
    assert values.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]


def test_sqlite_frames_scalar_matches_series(tmp_path):
    """Done-when parity: frames() on a scalar observable yields the same values + times as
    series() — so a consumer can move off series/_sqlite_rows onto one public API."""
    from bigraph_schema import allocate_core

    from viva_emitters.sqlite_emitter import SQLiteEmitter
    e = SQLiteEmitter(
        {"emit": {"listeners": "node", "global_time": "node"},
         "file_path": str(tmp_path), "simulation_id": "sim_gen=1", "db_file": "s.db"},
        core=allocate_core())
    e.update({"listeners": {"mass": {"cell_mass": 100.0}}, "global_time": 0.0})
    e.update({"listeners": {"mass": {"cell_mass": 150.0}}, "global_time": 5.0})
    e.close()
    r = RunReader.open(str(tmp_path / "s.db"))
    times, values = r.frames("listeners.mass.cell_mass")
    s = r.series("listeners.mass.cell_mass")
    assert values.shape == (2,)                         # scalar observable → 1-D over time
    assert values.tolist() == s["value"].to_list()
    assert times.tolist() == s["abs_time"].to_list()


def test_sqlite_frames_unknown_observable_raises(tmp_path):
    r = RunReader.open(str(_make_sqlite_array(tmp_path)))
    with pytest.raises(KeyError):
        r.frames("nonexistent.path")


def test_sqlite_frames_empty_run(tmp_path):
    import sqlite3
    db = tmp_path / "empty.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE history (simulation_id TEXT, step INT, global_time REAL, state TEXT)")
    con.commit()
    con.close()
    times, values = RunReader.open(str(db)).frames("anything")
    assert times.shape == (0,) and values.shape == (0,)


# ---------------------------------------------------------------- parquet

try:
    import duckdb  # noqa: F401
    _HAS_PARQUET = True
except ImportError:
    _HAS_PARQUET = False

_parquet_skip = pytest.mark.skipif(not _HAS_PARQUET, reason="parquet extra not installed")


def _make_parquet_array(tmp_path):
    out, exp = tmp_path / "runs", "exp"
    for gen, times, vals in [(1, [0.0, 5.0], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                             (2, [0.0], [[7.0, 8.0, 9.0]])]:
        d = (out / exp / "history" / f"experiment_id={exp}" / "variant=0"
             / "lineage_seed=0" / f"generation={gen}" / "agent_id=0")
        d.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"global_time": times, "listeners__counts": vals}).write_parquet(str(d / "0.pq"))
    return out / exp


@_parquet_skip
def test_parquet_frames_array(tmp_path):
    r = RunReader.open(str(_make_parquet_array(tmp_path)))
    assert r.kind == "parquet"
    times, values = r.frames("listeners.counts")
    assert times.tolist() == [0.0, 5.0, 6.0]
    assert values.shape == (3, 3)
    assert values.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]


@_parquet_skip
def test_parquet_frames_unknown_observable_raises(tmp_path):
    r = RunReader.open(str(_make_parquet_array(tmp_path)))
    with pytest.raises(KeyError):
        r.frames("nonexistent.obs")


# ---------------------------------------------------------------- xarray

try:
    import xarray  # noqa: F401
    import zarr  # noqa: F401
    _HAS_XARRAY = True
except ImportError:
    _HAS_XARRAY = False

_xarray_skip = pytest.mark.skipif(not _HAS_XARRAY, reason="xarray/zarr extra not installed")


def _make_xarray_array(tmp_path):
    import xarray as xr
    store_path = str(tmp_path / "run.zarr")
    root = xr.Dataset(
        data_vars={"time_gen=1": (["emitstep_gen=1"], np.array([0.0, 5.0], dtype=np.float32)),
                   "time_gen=2": (["emitstep_gen=2"], np.array([0.0], dtype=np.float32))},
        coords={"emitstep_gen=1": np.array([0, 1], dtype=np.uint32),
                "emitstep_gen=2": np.array([2], dtype=np.uint32)})
    child = xr.Dataset(data_vars={
        "generation=1": (["emitstep_gen=1", "el"], np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])),
        "generation=2": (["emitstep_gen=2", "el"], np.array([[7.0, 8.0, 9.0]]))})
    xr.DataTree.from_dict({"/": root, "/listeners/counts": child}).to_zarr(store_path)
    return store_path


@_xarray_skip
def test_xarray_frames_array(tmp_path):
    r = RunReader.open(_make_xarray_array(tmp_path))
    assert r.kind == "xarray"
    times, values = r.frames("listeners.counts")
    assert times.tolist() == [0.0, 5.0, 6.0]
    assert values.shape == (3, 3)
    assert values.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]


@_xarray_skip
def test_xarray_frames_unknown_observable_raises(tmp_path):
    r = RunReader.open(_make_xarray_array(tmp_path))
    with pytest.raises(KeyError):
        r.frames("nonexistent.obs")
