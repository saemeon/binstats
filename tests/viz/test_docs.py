"""The documentation of the viewer: its code runs, and it names every view, setting and statistic."""

import base64
import dataclasses
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dash")

import binstats
from binstats.viz import VIEWS, build, spec, statistics
from binstats.viz.backend import backend

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
GUIDE = (DOCS / "viewer.md").read_text(encoding="utf-8")


def _numbers(values: list | dict) -> list[float]:
    """Return a trace's values, decoded where plotly stored them as base64."""
    if isinstance(values, dict):
        values = np.frombuffer(base64.b64decode(values["bdata"]), values["dtype"])
    return [float(v) for v in values]


def _section(name: str) -> str:
    """Return the guide's table of a class or function."""
    return GUIDE.split(f"### `{name}`\n", 1)[1].split("\n#", 1)[0]


@pytest.mark.parametrize("name", ["index.md", "viewer.md"])
def test_the_code_of_a_page_runs(name):
    blocks = re.findall(
        r"^```python\n(.*?)^```", (DOCS / name).read_text(encoding="utf-8"), re.M | re.S
    )
    assert blocks
    names = {}
    for block in blocks:
        exec(block, names)  # one block builds on the one before
    assert names["app"].layout is not None


def test_the_guides_own_parts_draw():
    names = {}
    for block in re.findall(r"^```python\n(.*?)^```", GUIDE, re.M | re.S):
        exec(block, names)
    page = names["page"]
    content = dataclasses.replace(
        page.content, statistics={"midmean": names["midmean"]}, cards=names["cards"]
    )
    views = {"chart": {"total": names["total_view"]}}
    found = backend(
        dataclasses.replace(page, content=content),
        views=views,
        steps={"rounding": names["rounding"]},
    )["views"]["chart"]["run"]

    def drawn(**values):
        return found(values, {})[0]["data"]["data"]

    total = drawn(**{"view:chart": "total"})
    assert sum(total[0]["y"]) == 60_000
    midmean = drawn(**{"view:chart": "lines", "card:0:stat": ["midmean"], "by": []})
    # the mean of the middle half of a log-normal(1, 0.6) is near its median, exp(1)
    assert 2.5 < _numbers(midmean[0]["y"])[0] < 3.1
    series = {trace["name"] for trace in drawn(**{"view:chart": "lines", "by": []})}
    assert len(series) == 2
    rounded = drawn(
        **{
            "view:chart": "lines",
            "card:0:stat": ["midmean"],
            "card:0:post": ["rounded"],
            "by": [],
        }
    )
    y = _numbers(rounded[0]["y"])
    assert y == [round(v, 2) for v in y]
    assert y != _numbers(midmean[0]["y"])


def test_every_view_has_a_section_and_a_picture():
    page = (DOCS / "views.md").read_text(encoding="utf-8")
    for slot, views in VIEWS.items():
        for key, view in views.items():
            assert f"### {view.label}\n\n`{key}` · Needs" in page, (slot, key)
            assert f"(images/views/{slot}-{key}.webp)" in page
    pictures = {p.stem for p in (DOCS / "images" / "views").iterdir()}
    assert pictures == {f"{s}-{k}" for s, views in VIEWS.items() for k in views}
    assert f"has {len(pictures)} views" in page


@pytest.mark.parametrize("cls", ["Page", "Distribution", "Contributions", "TimeAxis"])
def test_every_setting_is_in_the_guide(cls):
    fields = {f.name for f in dataclasses.fields(getattr(spec, cls))}
    rows = re.findall(r"^\| (`.*?) \|", _section(cls), re.M)
    assert {n for row in rows for n in re.findall(r"`(\w+)`", row)} == fields


def test_every_argument_of_build_is_in_the_guide():
    rows = re.findall(r"^\| (`.*?) \|", _section("build"), re.M)
    named = {n for row in rows for n in re.findall(r"`(\w+)`", row)}
    assert named == set(inspect.signature(build).parameters)


def test_every_statistic_is_in_the_guide():
    missing = [k for k in statistics.standard() if f"`{k}`" not in GUIDE]
    makers = [
        n
        for n, f in vars(statistics).items()
        if inspect.isfunction(f)
        and f.__module__ == statistics.__name__
        and inspect.signature(f).return_annotation in ("Statistic", spec.Statistic)
    ]
    assert len(makers) > 15
    missing += [n for n in makers if not n.startswith("_") and f"`{n}(" not in GUIDE]
    assert missing == []


def test_every_public_function_is_in_the_reference():
    page = (DOCS / "reference" / "binstats.md").read_text(encoding="utf-8")
    listed = re.findall(r"^        - (\w+)$", page, re.M)
    # a function named like its module is listed by its full path
    listed += re.findall(r"^::: binstats\.\w+\.(\w+)$", page, re.M)
    assert sorted(listed) == sorted(binstats.__all__)
