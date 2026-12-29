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
#: The viewer's guide, in reading order: the code of a page goes on from the one before.
PAGES = ["start/viewer.md", *(f"viewer/{n}.md" for n in ("describe", "use", "extend"))]
GUIDE = "\n".join((DOCS / name).read_text(encoding="utf-8") for name in PAGES)
SETTINGS = (DOCS / "viewer" / "settings.md").read_text(encoding="utf-8")
#: The pages whose code runs on its own.
ALONE = {
    "home": (DOCS / "index.md").read_text(encoding="utf-8"),
    "first histogram": (DOCS / "start" / "histogram.md").read_text(encoding="utf-8"),
    "histogram": (DOCS / "concepts" / "histogram.md").read_text(encoding="utf-8"),
    "charts": (DOCS / "reference" / "charts.md").read_text(encoding="utf-8"),
    "readme": (ROOT / "README.md").read_text(encoding="utf-8"),
    "viewer": GUIDE,
}


def _numbers(values: list | dict) -> list[float]:
    """Return a trace's values, decoded where plotly stored them as base64."""
    if isinstance(values, dict):
        values = np.frombuffer(base64.b64decode(values["bdata"]), values["dtype"])
    return [float(v) for v in values]


def _section(name: str) -> str:
    """Return the guide's table of a class or function."""
    return SETTINGS.split(f"## `{name}`\n", 1)[1].split("\n#", 1)[0]


@pytest.mark.parametrize("name", ALONE)
def test_the_code_of_a_page_runs(name):
    blocks = re.findall(r"^```python\n(.*?)^```", ALONE[name], re.M | re.S)
    assert blocks
    names = {}
    for block in blocks:
        exec(block, names)  # one block builds on the one before
    assert "app" not in names or names["app"].layout is not None
    assert "app" in names or name != "viewer"


def test_the_chain_gives_the_truncated_mean_the_page_says():
    names = {}
    for block in re.findall(r"^```python\n(.*?)^```", ALONE["histogram"], re.M | re.S):
        exec(block, names)
    # midpoints 5 and 20, two trains each
    assert names["truncated"]["mean"].tolist() == [12.5]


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
    # the mean of the middle half of a Gumbel(3, 5) is a little above its median, 4.8
    assert 4.7 < _numbers(midmean[0]["y"])[0] < 5.7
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
    page = (DOCS / "viewer" / "views.md").read_text(encoding="utf-8")
    for slot, views in VIEWS.items():
        for key, view in views.items():
            assert f"### {view.label}\n\n`{key}` · Needs" in page, (slot, key)
            assert f"(../images/views/{slot}-{key}.webp)" in page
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
    # a function named like its module is listed by its full path
    listed = re.findall(r"^::: binstats\.(?:\w+\.)?(\w+)$", page, re.M)
    assert sorted(listed) == sorted(binstats.__all__)


def test_which_function_names_only_functions_there_are():
    page = (DOCS / "howto" / "which_function.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`(\w+)`", page))
    assert len(named) > 30
    assert named <= set(binstats.__all__)


@pytest.mark.parametrize("name", binstats.__all__)
def test_the_first_choice_in_a_docstring_is_the_default(name):
    # the reference reads the default of a parameter ``{'a', 'b'}`` from its first choice
    func = getattr(binstats, name)
    if not inspect.isfunction(func):
        return
    parameters = inspect.signature(func).parameters
    found = re.findall(r"^(\w+) : \{(.*?)[,}]", inspect.getdoc(func), re.M)
    for parameter, first in found:
        default = parameters[parameter].default
        if default is not inspect.Parameter.empty:
            assert first == repr(default), parameter
