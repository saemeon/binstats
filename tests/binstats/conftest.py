"""Shared fixtures: small synthetic distributions with a spike at 0; a local Spark session.

The session is built with ``pyspark`` directly (``local[1]``), never through a cluster
helper; tests that need Spark are skipped when it cannot start (e.g. no Java), except in
CI, where they fail.
"""

import os
import sys
import time

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

# Spark 3 (without Arrow) passes naive timestamps between pandas and Spark in this
# process's local time zone, not the session's: make both UTC
os.environ["TZ"] = "UTC"
time.tzset()

ZERO_TOL = 1e-4


@pytest.fixture
def samples() -> pd.DataFrame:
    """Raw values for three months and two groups; 30% are 0 up to tiny noise."""
    rng = np.random.default_rng(0)
    rows = []
    for month in pd.date_range("2024-01-01", periods=3, freq="MS"):
        for group, n in (("a", 2000), ("b", 1500)):
            n = n - 100 * (month.month - 1)  # attrition
            g = rng.normal(0.02, 0.03, n)
            g[: int(0.3 * n)] = rng.uniform(-ZERO_TOL / 2, ZERO_TOL / 2, int(0.3 * n))
            g[-10:] = rng.choice([-0.6, 0.7], 10)  # heavy tails beyond the fine grid
            rows.append(pd.DataFrame({"month": month, "grp": group, "g": g}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def edges() -> np.ndarray:
    """Fine grid with a zero bucket [-tol, tol) (no edge at 0 itself)."""
    e = np.unique(
        np.round(
            np.concatenate(
                [
                    [-np.inf],
                    np.linspace(-0.2, 0.2, 161),
                    [-ZERO_TOL, ZERO_TOL],
                    [np.inf],
                ]
            ),
            6,
        )
    )
    return e[e != 0]


@pytest.fixture
def binned(samples: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    """Aggregate the samples like a Spark Bucketizer job: ``time, group, lo, hi, weight``."""
    bucket = np.searchsorted(edges, samples["g"].to_numpy(), side="right") - 1
    agg = (
        samples.assign(lo=edges[bucket], hi=edges[bucket + 1])
        .groupby(["month", "grp", "lo", "hi"], as_index=False)
        .size()
    )
    return agg.rename(columns={"month": "time", "grp": "group", "size": "weight"})


@pytest.fixture(scope="session")
def spark():
    """Start a local Spark session, shared by all tests of the run."""
    if sys.version_info >= (3, 14):
        pytest.skip("pyspark 3.5.4 does not support Python 3.14")
    pyspark_sql = pytest.importorskip("pyspark.sql")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    try:
        session = (
            pyspark_sql.SparkSession.builder.master("local[1]")
            .appName("binstats-tests")
            .config("spark.sql.shuffle.partitions", "1")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.session.timeZone", "UTC")
            # pandas frames arrive as Spark 4 brings them: NaN as null (Spark 3: off)
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .getOrCreate()
        )
    except Exception as exc:
        if os.environ.get("CI"):  # a skip there would hide every Spark test
            raise
        pytest.skip(f"no local Spark: {exc}")
    yield session
    session.stop()
