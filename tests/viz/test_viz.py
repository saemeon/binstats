"""binstats.viz on the demo's synthetic pages: page descriptions, statistics, selection, views.

Skipped without ``dash`` (the ``viz`` extra); the pages are ``examples/viz_demo``'s.
"""

import ast
import dataclasses
import datetime
import functools
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

pytest.importorskip("dash")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "viz_demo"))

import pages
import synthetic

import binstats
from binstats import _chart_numbers
from binstats.viz import (
    compute,
    data,
    export,
    figures,
    keys,
    spec,
    state,
    statistics,
    steps,
    views,
)
from binstats.viz.spec import (
    Band,
    Card,
    Context,
    Distribution,
    Facet,
    Page,
    Preset,
    Reference,
)

SYNTHETIC = pages.PAGES


def _histogram(months: int = 30) -> pl.DataFrame:
    """Return a histogram of two groups over ``months`` months: yoy growth in two bins."""
    dates = [datetime.date(2020 + m // 12, m % 12 + 1, 1) for m in range(months)]
    rows = []
    for date, group in itertools.product(dates, ["a", "b"]):
        rows.append((date, group, 0.0, 0.01, 60 if group == "a" else 30, 0.3))
        rows.append((date, group, 0.01, 0.02, 40 if group == "a" else 90, 0.6))
    h = pl.DataFrame(
        rows,
        schema=["date", "group", "yoy_lo", "yoy_hi", "count", "sum_yoy"],
        orient="row",
    )
    return h


SPEC = Page(
    name="test",
    path="/test",
    title="Test",
    load=_histogram,
    unit="units",
    seasonal_adjustment=pages.seasonal_adjustment,
    facets={"group": Facet("Group", labels={"a": "A", "b": "B"})},
    content=Distribution(
        axis="yoy",
        axis_label="growth",
        bins=(-np.inf, 0.0, 0.01, 0.02, np.inf),
        bin_width="1 pp",
        display_range=(0.0, 0.02),
        statistics={"mean": statistics.average("yoy")},
        bands={"low": Band("Share below 1%", -np.inf, 0.01)},
    ),
)


def _prepared(page: Page) -> pl.DataFrame:
    """Return a test page's histogram, prepared without presets or grids."""
    return data.preparer(page, data.load(page))((), ())


# ---------------------------------------------------------------------------
# Page descriptions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("page", pages.PAGES, ids=lambda p: p.name)
def test_every_page_description_is_valid(page):
    assert spec.validate(page) == []


@pytest.mark.parametrize("page", SYNTHETIC, ids=lambda p: p.name)
def test_every_synthetic_page_fits_its_histogram(page):
    assert spec.check(page, data.load(page)) == []


def test_validate_lists_every_problem():
    content = dataclasses.replace(
        SPEC.content, bands={"bad": Band("Inverted", 1.0, 0.0)}, stat="nothing"
    )
    page = dataclasses.replace(
        SPEC,
        content=content,
        by=("colour",),
        facets={"group": Facet("Group")},
        presets={"p": Preset("P", {"x": None}, "y")},
        time=None,
    )
    problems = "\n".join(spec.validate(page))
    for text in (
        "labels or grids",
        "'colour' is not a facet",
        "no option 'y'",
        "lower is not below upper",
        "no statistic 'nothing'",
        "no seasonal adjustment",
    ):
        assert text in problems


def test_check_finds_what_the_histogram_lacks():
    assert spec.check(SPEC, _histogram()) == []
    h = _histogram().with_columns(pl.col("group").replace({"b": "c"})).drop("sum_yoy")
    problems = "\n".join(spec.check(SPEC, h))
    assert "without a label: ['c']" in problems
    assert "needs the measure 'sum_yoy'" in problems
    misaligned = dataclasses.replace(
        SPEC, content=dataclasses.replace(SPEC.content, bins=(-np.inf, 0.005, np.inf))
    )
    assert "cut filled bins at [0.005]" in "\n".join(
        spec.check(misaligned, _histogram())
    )


def test_decode_ignores_values_of_another_grid():
    fine = spec.Grid((0.0, 11.0, 22.0, np.inf), {0.0: "low", 11.0: "mid", 22.0: "high"})
    coarse = spec.Grid((0.0, 15.0, np.inf), {0.0: "below 15", 15.0: "15 and more"})
    page = dataclasses.replace(
        SPEC,
        facets={
            **SPEC.facets,
            "level": Facet("Level", grids={"coarse": coarse, "fine": fine}),
        },
    )
    grids = {"level": "fine"}
    checked = [
        state.encode(11.0),
        state.encode(15.0),
    ]  # 15 is an edge of the coarse grid only
    assert state.decode(page, "level", grids, checked) == [11.0]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_time_series_filters_groups_and_drops_small_points():
    h = _prepared(SPEC)
    only_a = data.select(h, SPEC, {"group": ["a"]})
    table, raw = compute.time_series(
        only_a, SPEC, "low", ["group"], {}, {}, min_count=0
    )
    assert table["value"].unique().to_list() == [0.6]
    assert table["series"].unique().to_list() == ["A"]
    assert raw == 0
    both, _ = compute.time_series(h, SPEC, "mean", ["group"], {}, {}, min_count=101)
    assert both["series"].unique().to_list() == ["B"]  # a has 100 units a month, b 120
    assert both["value"][0] == pytest.approx(0.9 / 120)


def test_the_slider_quantile_and_the_standard_statistics():
    h = _prepared(SPEC)
    median, _ = compute.time_series(h, SPEC, "median", [], {}, {})
    slider, _ = compute.time_series(
        h, SPEC, "quantile", [], {}, {}, params={"q": (0.5,)}
    )
    assert slider["value"].to_list() == pytest.approx(median["value"].to_list())
    low, _ = compute.time_series(h, SPEC, "quantile", [], {}, {}, params={"q": (0.1,)})
    assert (low["value"] < median["value"]).all()
    several, _ = compute.time_series(
        h,
        SPEC,
        "quantile",
        ["group"],
        {},
        {},
        params={"q": (0.9, 0.1, 0.5)},
        single=False,
    )
    assert several["series"].unique(maintain_order=True).to_list() == [
        "P10 · A",
        "P10 · B",
        "P50 · A",
        "P50 · B",
        "P90 · A",
        "P90 · B",
    ]
    middle, _ = compute.time_series(
        h, SPEC, "quantile", [], {}, {}, params={"q": (0.1, 0.5, 0.9)}
    )  # one value: the middle handle
    assert middle["value"].to_list() == pytest.approx(median["value"].to_list())
    assert state.spread_handles(3) == [0.1, 0.5, 0.9]
    for key in statistics.standard():
        table, _ = compute.time_series(h, SPEC, key, ["group"], {}, {})
        assert table.height == 60 and table["value"].null_count() == 0, key


def test_several_statistics_with_their_parameters_and_marks():
    page = pages.RIDES
    h, _, chosen = _selected(page)
    params = {"huber": {"c": 0.5}, "between": {"range": (1.0, 8.0)}}
    table, _ = compute.series(
        h,
        page,
        [Card(stats=("median", "huber", "between", "gini"), params=params, by=())],
        chosen,
        {},
    )
    assert set(table["series"].unique()) == {
        "Median",
        "Huber centre (c = 0.5)",
        "Mean within [1, 8)",
        "Gini coefficient",
    }
    assert (
        dict(table.select("statistic", "unit").unique().iter_rows())["Gini coefficient"]
        == "gini"
    )
    # a parameter changes the value: c towards zero moves Huber's centre towards the median
    default, _ = compute.time_series(h, page, "huber", [], chosen, {})
    assert not np.allclose(
        default["value"].to_numpy(),
        table.filter(pl.col("statistic") == "Huber centre (c = 0.5)")[
            "value"
        ].to_numpy(),
    )
    # the truncated mean is the mean of the bins in its range
    latest = data.in_period(h, page, data.periods(h, page)[0])
    inside = latest.filter((pl.col("distance_lo") >= 1) & (pl.col("distance_hi") <= 8))
    between = compute.statistic(latest, page, "between", [], chosen, params["between"])
    assert between["value"][0] == pytest.approx(
        binstats.mean(inside, "distance", tail="edge")["mean"][0]
    )
    marks = compute.marks(
        h,
        page,
        data.periods(h, page)[0],
        (Card(stats=("huber", "core", "spread", "gini"), params=params),),
        chosen,
    )
    assert marks["statistic"].to_list() == [
        "Huber centre (c = 0.5)",
        "Core mean (mode ± 2 sd)",
        "Spread: 90% less 10% quantile",
    ]  # Gini marks nothing
    centres = marks.filter(pl.col("location"))
    assert (
        (centres["lower"] <= centres["value"]) & (centres["value"] <= centres["upper"])
    ).all()


def test_a_quantile_in_an_open_bin_is_its_edge():
    h = pl.DataFrame(
        {
            "date": [datetime.date(2020, 1, 1)] * 2,
            "yoy_lo": [0.0, 0.02],
            "yoy_hi": [0.02, np.inf],
            "count": [10, 90],
        }
    )
    page = dataclasses.replace(SPEC, facets={}, load=lambda: h)
    table, _ = compute.time_series(_prepared(page), page, "q90", [], {}, {})
    assert table["value"].to_list() == [0.02]  # null without tail="edge"


def test_seasonal_adjustment_leaves_short_series_raw():
    h = data.preparer(
        SPEC, data.load(dataclasses.replace(SPEC, load=lambda: _histogram(months=18)))
    )((), ())
    table, raw = compute.time_series(
        h, SPEC, "median", ["group"], {}, {}, post=_seasonal(SPEC), min_count=0
    )
    assert raw == 2
    assert table.height == 36


def test_distribution_shares_add_up_per_group_and_merge_bins():
    h = _prepared(SPEC)
    table = compute.distribution(h, SPEC, "2021-06-01", ["group"], {}, min_count=0)
    assert table.group_by("group").agg(pl.col("share").sum())[
        "share"
    ].to_list() == pytest.approx([1.0, 1.0])
    assert compute.coarsen((-np.inf, 0.0, 0.01, 0.02, 0.03, np.inf), 2) == (
        -np.inf,
        0.0,
        0.02,
        0.03,
        np.inf,
    )
    merged = compute.distribution(
        h, SPEC, "2021-06-01", [], {}, merge=compute.Merge(outside=2)
    )
    assert merged.height == 1 and merged["share"][0] == pytest.approx(1.0)
    edges = (-np.inf, *(n / 100 for n in range(-10, 11)), np.inf)
    zoned = compute.coarsen_zones(
        edges, compute.Merge(inside=1, outside=4, lower=-0.03, upper=0.03)
    )
    assert zoned == (
        -np.inf,
        -0.1,
        -0.06,
        -0.03,
        -0.02,
        -0.01,
        0.0,
        0.01,
        0.02,
        0.03,
        0.07,
        0.1,
        np.inf,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _defaults(page: Page) -> tuple[tuple, dict, dict]:
    """Return a page's default presets and grids, and every facet value chosen."""
    grids = page.default_grids()
    presets = tuple((k, p.default) for k, p in page.presets.items())
    chosen = {a: list(page.values(a, grids)) for a in page.facets}
    return presets, grids, chosen


def _selected(page: Page) -> tuple[pl.DataFrame, dict, dict]:
    """Return a page's histogram on its default presets and grids, every facet value chosen."""
    presets, grids, chosen = _defaults(page)
    h = data.preparer(page, data.load(page))(presets, tuple(sorted(grids.items())))
    return data.select(h, page, chosen), grids, chosen


def _seasonal(page: Page) -> list:
    """Return the page's seasonal adjustment as the post-steps of a statistic."""
    return [(steps.seasonal(page)[steps.SEASONAL], {})]


def _last(series: pl.Series, n: int = 2) -> list[float]:
    return series.tail(n).to_list()


# ---------------------------------------------------------------------------
# Regions, flows, decompositions (synthetic)
# ---------------------------------------------------------------------------


def test_the_synthetic_regions_have_one_square_each():
    assert len(synthetic.shapes()["features"]) == len(synthetic.TILES)
    assert set(synthetic.names()) == set(synthetic.TILES)
    for (lon, lat), (column, row) in zip(
        synthetic.centres().values(), synthetic.TILES.values(), strict=True
    ):
        assert column < lon < column + 1 and -row - 1 < lat < -row


def test_regional_tables_on_the_synthetic_regions():
    page = pages.DELAYS
    h, grids, chosen = _selected(page)
    latest = compute.regional(h, page, Card(stats=("median",)), "2025-12-01", chosen)
    assert latest.height == len(synthetic.TILES) and latest["value"].null_count() == 0
    flows = compute.flows(h, page, "2025-12-01")
    assert (flows["origin"] != flows["destination"]).all()
    net = compute.net_flows(flows, list(page.values("region", grids)))
    assert net["net"].sum() == 0  # every flow leaves one region and enters another
    bands = compute.regional_bands(h, page, "2025-12-01")
    assert bands.group_by("region").agg(pl.col("share").sum())[
        "share"
    ].to_list() == pytest.approx([1.0] * len(synthetic.TILES))
    assert (
        compute.regional_distance(h, page, "2025-12-01")["value"].is_between(0, 1).all()
    )


def test_a_click_selects_toggles_and_resets_regions():
    everything = ["'A'", "'B'", "'C'"]
    click = {"points": [{"location": "B", "customdata": "B"}]}
    assert state.clicked_region(everything, everything, click) == ["'B'"]
    assert state.clicked_region(
        ["'B'"], everything, {"points": [{"customdata": "C"}]}
    ) == ["'B'", "'C'"]
    assert state.clicked_region(["'B'"], everything, click) == everything


def test_two_or_more_selected_regions_are_compared_with_all():
    page = pages.DELAYS
    _, grids, chosen = _defaults(page)
    assert compute.compare_regions(page, ["trip"], chosen, grids) == (["trip"], False)
    chosen["region"] = ["A"]
    assert compute.compare_regions(page, [], chosen, grids) == (
        ["region"],
        True,
    )  # its own line and the reference
    chosen["region"] = ["A", "B"]
    assert compute.compare_regions(page, ["trip"], chosen, grids) == (
        ["region", "trip"],
        True,
    )


def _totals(table: pl.DataFrame) -> list[float]:
    return (
        table.group_by("date")
        .agg(pl.col("contribution").sum())
        .sort("date")["contribution"]
        .to_list()
    )


def test_contributions_by_region_add_up_to_the_total():
    page = pages.POWER
    h, _, _ = _selected(page)
    parts, _ = compute.contributions(h, page, [], {})
    by_region, _ = compute.contributions(h, page, ["region"], {})
    groups = compute.top_groups(by_region, page, ["region"], {}, top=5)
    assert groups["series"].n_unique() == 6  # the five largest and the others
    assert _totals(groups) == pytest.approx(_totals(parts), abs=1e-12)


def test_the_mean_per_unit_decomposes_into_its_growth():
    page = pages.POWER
    h, _, _ = _selected(page)
    table = compute.mean_parts(h, page, "region")
    mean = h.group_by("date").agg(
        growth=(pl.col("sum_output_t").sum() / pl.col("sum_n_t").sum())
        / (pl.col("sum_output_b").sum() / pl.col("sum_n_b").sum())
        - 1
    )
    assert _totals(table) == pytest.approx(
        mean.sort("date")["growth"].to_list(), abs=1e-12
    )


def test_parts_within_groups_are_limited_to_the_largest():
    page = pages.POWER
    h, _, _ = _selected(page)
    table, _ = compute.contributions_within(h, page, ["region"], {}, max_panels=4)
    assert table["panel"].n_unique() == 4


@pytest.mark.parametrize("shapley", [False, True], ids=["oaxaca", "shapley"])
@pytest.mark.parametrize("stat", ["median", "mean"])
def test_a_decomposition_adds_up_to_the_change(stat, shapley):
    page = pages.RIDES
    h, _, chosen = _selected(page)
    parts = compute.decomposition(h, page, stat, "bike", chosen, shapley=shapley)
    series, _ = compute.time_series(h, page, stat, [], chosen, {})
    levels = dict(zip(series["date"].to_list(), series["value"].to_list(), strict=True))
    for date, total in zip(
        *(lambda t: (t["date"].to_list(), t["contribution"].to_list()))(
            parts.group_by("date").agg(pl.col("contribution").sum()).sort("date")
        ),
        strict=True,
    ):
        before = date.replace(year=date.year - 1)
        assert total == pytest.approx(levels[date] - levels[before], rel=1e-6, abs=1e-6)


def test_fixed_composition_matches_the_actual_series_in_the_first_period():
    page = pages.RIDES
    h, _, chosen = _selected(page)
    table = compute.fixed_composition(h, page, "median", "bike", chosen)
    first = table.filter(pl.col("date") == pl.col("date").min())
    assert first["value"][0] == pytest.approx(first["value"][1])


def test_a_cross_section_page_has_no_time_but_its_views():
    page = pages.RIDES_CROSS_SECTION
    h = data.load(page)
    assert data.periods(h, page) == []
    have = views.facts(page, h)
    assert "time" not in have
    chart = views.offered(views.VIEWS["chart"], have)
    assert set(chart) == {"group_bars"}
    assert "lorenz" in views.offered(views.VIEWS["distribution"], have)
    assert "quantile_curves" not in views.offered(views.VIEWS["distribution"], have)


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------


def _view(page: Page, **controls: object) -> state.ViewState:
    """Return a page's view state on its default presets and grids, every facet value chosen."""
    presets, grids, chosen = _defaults(page)
    prepare = data.preparer(page, data.load(page))
    periods = data.periods(data.load(page), page)
    view_state = state.ViewState(
        page=page,
        h=prepare(presets, tuple(sorted(grids.items()))),
        on_grids=lambda other: prepare(presets, tuple(sorted(other.items()))),
        chosen=chosen,
        grids=grids,
        by=(*page.always_by, *page.by),
        cards=(Card(stats=(page.content.stat,), by=(*page.always_by, *page.by)),)
        if page.kind == "distribution"
        else (),
        steps=steps.offered(page),
        period=periods[0] if periods else "",
        sa=False,
        min_count=100,
    )
    return dataclasses.replace(view_state, **controls)


def _offered(pages_: list[Page]) -> list:
    params = []
    for page in pages_:
        have = views.facts(page, data.load(page))
        params += [
            pytest.param(page, slot, key, id=f"{page.name}-{slot}-{key}")
            for slot, registry in views.VIEWS.items()
            for key in views.offered(registry, have)
        ]
    return params


@pytest.mark.parametrize(("page", "slot", "key"), _offered(SYNTHETIC))
def test_every_view_draws_on_the_synthetic_pages(page, slot, key):
    first = next(a for a in page.facets if a not in page.always_by)
    figure = views.VIEWS[slot][key].draw(_view(page, by=(*page.always_by, first)))
    assert (
        figure.data or figure.layout.annotations
    )  # traces, or a note on what to choose


def test_pages_offer_the_views_their_descriptions_and_histograms_support():
    def offers(page: Page, slot: str) -> dict:
        return views.offered(views.VIEWS[slot], views.facts(page, data.load(page)))

    assert "by_percentile" in offers(pages.DELAYS, "chart")
    assert "lorenz" not in offers(
        pages.DELAYS, "distribution"
    )  # growth can be negative
    assert {"variance", "inequality"} <= set(offers(pages.RIDES, "chart"))
    assert "variance" not in offers(pages.DELAYS, "chart")  # no stored squares
    assert "shift" in offers(pages.POWER, "chart")
    assert offers(pages.POWER, "distribution") == {}
    assert set(offers(pages.DELAYS, "flows")) == {"matrix", "sankey"}
    assert "arrows" in offers(pages.DELAYS, "map") and "arrows" not in offers(
        pages.RIDES, "map"
    )


def test_selection_after_loading_links_chips_and_clear():
    page = pages.DELAYS
    keys = [state.slot_key(a, g) for a, g in state.slots(page)]
    everything = state.everything(page)
    loaded = state.selection_after(page, None, False, [None] * len(keys))
    assert loaded == [everything[k] for k in keys]
    size = state.slot_key("trip", "trip classes")
    none = state.selection_after(page, {"role": "none", "key": size}, True, loaded)
    assert none[keys.index(size)] == [] and none[0] == loaded[0]
    drawn = state.selection_after(
        page, {"role": "none", "key": size}, False, loaded
    )  # a button drawn, not clicked
    assert drawn == loaded
    assert (
        state.selection_after(page, {"role": "chip", "key": size}, True, none) == loaded
    )
    assert (
        state.selection_after(page, {"role": "clear", "key": ""}, True, none) == loaded
    )
    clicked = state.selection_after(
        page,
        {"role": "graph", "key": "map"},
        True,
        loaded,
        {"points": [{"customdata": "A"}]},
    )
    assert clicked[keys.index(state.slot_key("region", None))] == ["'A'"]


def test_an_empty_selection_or_a_failing_view_draws_a_note():
    from binstats.viz import callbacks

    empty = _view(pages.DELAYS, chosen={**_defaults(pages.DELAYS)[2], "region": []})
    figure = callbacks.draw(views.VIEWS["chart"]["lines"], empty)
    assert not figure.data and figure.layout.annotations

    def broken(view_state: state.ViewState) -> None:
        raise ValueError("no")

    figure = callbacks.draw(
        views.View("Broken", frozenset(), broken), _view(pages.DELAYS)
    )
    assert "Broken" in figure.layout.annotations[0].text


def _setting(page: Page, cards: int = 4):
    from binstats.viz import controls

    have = views.facts(page, data.load(page))
    offered = {
        slot: views.offered(registry, have) for slot, registry in views.VIEWS.items()
    }
    return controls.Setting(
        page, ["2025-12-01"], offered, views.VIEWS, steps.offered(page), cards
    )


def test_controls_are_coerced_shown_and_routed():
    from binstats.viz import callbacks, controls

    setting = _setting(pages.DELAYS)
    found = controls.collect(setting, controls.GROUPS)
    found_keys = [c.key for c in found]
    slider, stat = keys.param(0, "quantile", "q"), keys.card(0, "stat")
    assert {
        stat,
        slider,
        keys.param(0, "quantile", "handles"),
        keys.param(0, "huber", "c"),
        keys.param(3, "core", "k"),
    } <= set(found_keys)
    assert {
        keys.card(1, "on"),
        keys.card(0, "own:by"),
        keys.card(0, "pre"),
        keys.step(0, "region", "of"),
        keys.step(0, "region", "core.k"),
    } <= set(found_keys)
    assert {
        "by",
        "sa",
        "view:chart",
        "distribution.ridges.smooth",
        "period",
        "k",
        "zone",
        "min_count",
    } <= set(found_keys)
    values, notes = controls.coerce(
        found, {"min_count": -5, slider: [0.9, 0.1], stat: ["nothing"], "k": "3"}
    )
    assert (
        values["min_count"] == 0
        and values[slider] == (0.1, 0.9)
        and values[stat] == ("median",)
        and values["k"] == 3
    )
    assert (
        len(notes) == 1
    )  # the minimum clamped; an unknown statistic is dropped, none left: the default
    shown = controls.visible(found, values)
    assert (
        not shown[slider]
        and not shown[keys.param(0, "huber", "c")]
        and not shown["distribution.ridges.smooth"]
    )
    shown = controls.visible(
        found,
        {
            **values,
            stat: ("median", "quantile", "huber"),
            "view:distribution": "ridges",
        },
    )
    assert (
        shown[slider]
        and shown[keys.param(0, "huber", "c")]
        and not shown[keys.param(0, "core", "k")]
        and shown["distribution.ridges.smooth"]
    )
    # a step's sub-parameter: shown while the step is chosen and its statistic is the one
    core_k = keys.step(0, "region", "core.k")
    assert not shown[core_k]
    assert controls.visible(
        found,
        {
            **values,
            keys.card(0, "pre"): ("region",),
            keys.step(0, "region", "of"): "core",
        },
    )[core_k]
    # routing by key: a chart's own settings redraw that chart; anything else every chart
    assert (
        callbacks.concerns("chart", [stat])
        and callbacks.concerns("chart", ["by"])
        and callbacks.concerns("chart", None)
    )
    assert not callbacks.concerns("chart", ["view:map"]) and not callbacks.concerns(
        "chart", [keys.plot("map", "own:period")]
    )
    assert not callbacks.concerns(
        "chart", ["distribution.ridges.smooth"]
    ) and callbacks.concerns("distribution", ["distribution.ridges.smooth"])
    assert (
        keys.changes_histogram(keys.preset("scenario"))
        and keys.changes_histogram(keys.grid("trip"))
        and not keys.changes_histogram("by")
    )
    # a dropped group: the state takes the page's defaults
    without = controls.collect(
        setting,
        {k: v for k, v in controls.GROUPS.items() if k not in ("bins", "cards")},
    )
    assert not {"k", "zone", stat, slider} & {c.key for c in without}
    prepare = data.preparer(pages.DELAYS, data.load(pages.DELAYS))
    view_state = state.view_state(
        pages.DELAYS, prepare, {}, [None] * len(state.slots(pages.DELAYS))
    )
    assert view_state.stat == "median" and view_state.merge == compute.NO_MERGE


def test_cards_compose_and_inherit_the_page_settings():
    from binstats.viz import controls

    page = pages.DELAYS
    offered = steps.offered(page)
    start = controls.defaults(controls.collect(_setting(page), controls.GROUPS))
    raw = {
        **start,
        keys.card(0, "stat"): ["median"],
        keys.card(0, "pre"): ["region"],
        keys.card(1, "stat"): ["gini"],
    }
    # add shows the first card that is off, at its first values; duplicate copies a card into it
    added = controls.compose(raw, "add", None, 4, start)
    assert (
        added[keys.card(1, "on")] is True
        and added[keys.card(1, "stat")] == start[keys.card(1, "stat")]
    )
    copied = controls.compose(raw, "duplicate", 0, 4, start)
    assert (
        copied[keys.card(1, "stat")] == ["median"]
        and copied[keys.card(1, "pre")] == ["region"]
        and copied[keys.card(1, "on")] is True
    )
    assert (
        controls.compose(
            {**raw, **{keys.card(i, "on"): True for i in (1, 2, 3)}},
            "add",
            None,
            4,
            start,
        )
        == {}
    )
    # a copy compared with the card it lands in is compared with nothing
    selfish = controls.compose(
        {**raw, keys.card(0, "against"): "card:1"}, "duplicate", 0, 4, start
    )
    assert selfish[keys.card(1, "against")] == ""
    # values to cards: card 1 on with its own grouping; the page's grouping and seasonal adjustment cascade into card 0
    values = {keys.card(0, "stat"): ("median", "mean"), keys.card(1, "on"): True, keys.card(1, "stat"): ("huber",),
              keys.card(1, "own:by"): True, keys.card(1, "by"): ("trip",), keys.param(1, "huber", "c"): 0.5,
              keys.card(1, "post"): ("rolling",), keys.step(1, "rolling", "window"): 6}  # fmt: skip
    cards = state.cards_of(page, values, offered, 4)
    assert (
        [c.stats for c in cards] == [("median", "mean"), ("huber",)]
        and cards[0].by is None
        and cards[1].params["huber"] == {"c": 0.5}
    )
    resolved = [
        state.cascade(page, card, {"by": ("region",), "sa": True}, offered)
        for card in cards
    ]
    assert resolved[0].by == ("region",) and resolved[1].by == ("trip",)
    assert resolved[0].post == ("sa",) and resolved[1].post == ("sa", "rolling")


def test_steps_before_and_after_a_statistic():
    page = pages.RIDES
    h, grids, chosen = _selected(page)
    offered = steps.offered(page)
    order = list(offered)
    assert (
        order.index("only:bike")
        < order.index("region")
        < order.index("reweight")
        < order.index("rolling")
        and offered["rolling"].stage == "post"
    )
    plain, _ = compute.series(
        h, page, [Card(stats=("median",), by=())], chosen, grids, steps=offered
    )
    # pre: the median of the core is within the core
    cored = Card(
        stats=("median",),
        by=(),
        pre=("region",),
        step_params={"region": {"of": "core"}},
    )
    within, _ = compute.series(h, page, [cored], chosen, grids, steps=offered)
    edges = statistics._core_edges(
        h,
        ["date"],
        compute.context(page, chosen),
        2.0,
        smooth=None,
        above=None,
        floor=None,
        grid=None,
    )
    joined = within.join(edges, on="date")
    assert (
        (joined["value"] >= joined["lower"]) & (joined["value"] <= joined["upper"])
    ).all()
    assert within["series"][
        0
    ] == "all" and "within the range of: core mean" in compute.kind_name(
        page, cored, "median", offered
    )
    # a population of the card's own: one group, as the facet would select it
    one = Card(
        stats=("median",),
        by=(),
        pre=("only:bike",),
        step_params={"only:bike": {"values": (next(iter(synthetic.BIKES)),)}},
    )
    only, _ = compute.series(h, page, [one], chosen, grids, steps=offered)
    facet, _ = compute.time_series(
        h.filter(pl.col("bike") == next(iter(synthetic.BIKES))),
        page,
        "median",
        [],
        chosen,
        grids,
    )
    assert only["value"].to_list() == pytest.approx(facet["value"].to_list())
    # post: change, growth, index, moving mean against the plain series
    levels = dict(zip(plain["date"], plain["value"], strict=True))
    for how, check in (
        (
            "change",
            lambda d, v: (
                v == pytest.approx(levels[d] - levels[d.replace(year=d.year - 1)])
            ),
        ),
        (
            "growth",
            lambda d, v: (
                v == pytest.approx(levels[d] / levels[d.replace(year=d.year - 1)] - 1)
            ),
        ),
        (
            "index",
            lambda d, v: v == pytest.approx(100 * levels[d] / levels[min(levels)]),
        ),
    ):
        table, _ = compute.series(
            h, page, [_compared(how)], chosen, grids, steps=offered
        )
        for date, value in zip(table["date"], table["value"], strict=True):
            if value is not None:
                assert check(date, value), how
    rolled, _ = compute.series(
        h,
        page,
        [
            Card(
                stats=("median",),
                by=(),
                post=("rolling",),
                step_params={"rolling": {"window": 3}},
            )
        ],
        chosen,
        grids,
        steps=offered,
    )
    dates = sorted(levels)
    assert rolled.sort("date")["value"][2] == pytest.approx(
        sum(levels[d] for d in dates[:3]) / 3
    )
    # units: growth in percent; a change keeps the format in a unit of its own
    growth, _ = compute.series(
        h, page, [_compared("growth")], chosen, grids, steps=offered
    )
    assert growth["unit"][0] == "relative" and growth["fmt"][0] == ".1%"
    change, _ = compute.series(
        h, page, [_compared("change")], chosen, grids, steps=offered
    )
    assert change["unit"][0] == "axis change" and change["fmt"][0] == plain_fmt(page)


#: Comparisons over time as comparers: a change, a growth rate, an index.
_YEAR = Reference("earlier", offset=pd.DateOffset(months=12), label="12 months earlier")
_OVER_TIME = {
    "change": ("difference", _YEAR),
    "growth": ("ratio", _YEAR),
    "index": ("index", Reference("base")),
}


def _compared(how: str, **card: object) -> Card:
    """Return a card of the median compared over time as ``how`` says (``_OVER_TIME``)."""
    compare, against = _OVER_TIME[how]
    return Card(
        **{
            "stats": ("median",),
            "by": (),
            "compare": compare,
            "against": against,
            **card,
        }
    )


def plain_fmt(page: Page) -> str:
    """Return the number format of a statistic in the page's axis units."""
    return page.content.format


def test_post_steps_follow_the_calendar_and_compare_once():
    page = SPEC
    h = _histogram(30)
    gap = h.filter(pl.col("date") != datetime.date(2021, 3, 1))
    chosen, grids = {"group": ["a", "b"]}, {}
    offered = steps.offered(page)
    assert not {"compare", "change", "growth", "index"} & set(offered)
    # a missing month leaves the windows over it empty, not stretched over it
    card = Card(
        stats=("median",),
        by=("group",),
        post=("rolling",),
        step_params={"rolling": {"window": 3}},
    )
    rolled, _ = compute.series(gap, page, [card], chosen, grids, steps=offered)
    after = rolled.filter(
        pl.col("date").is_in([datetime.date(2021, 4, 1), datetime.date(2021, 5, 1)])
    )
    assert (
        after["value"].is_null().all()
        and rolled.filter(pl.col("date") == datetime.date(2021, 6, 1))["value"]
        .is_not_null()
        .all()
    )
    # the index: one base period for every series; a series without it has none
    late = pl.concat(
        [
            h.filter(pl.col("group") == "a"),
            h.filter(
                (pl.col("group") == "b") & (pl.col("date") >= datetime.date(2021, 1, 1))
            ),
        ]
    )
    indexed, _ = compute.series(
        late, page, [_compared("index", by=("group",))], chosen, grids, steps=offered
    )
    first = indexed.filter(pl.col("date") == datetime.date(2020, 1, 1))
    assert (
        first["value"].to_list() == [100.0]
        and indexed.filter(pl.col("series") == "B")["value"].is_null().all()
    )
    # growth needs a positive base: none on a negative one
    negative = h.with_columns(pl.col("yoy_lo", "yoy_hi") - 0.05)
    grown, _ = compute.series(
        negative, page, [_compared("growth")], chosen, grids, steps=offered
    )
    assert grown["value"].is_null().all()


def test_card_views_apply_post_steps_and_survive_an_empty_card():
    page = pages.RIDES
    h, grids, chosen = _selected(page)
    offered = steps.offered(page)
    period = str(h["date"].max())
    # bars by group: the change, not the level
    card = _compared("change", by=("bike",))
    bars = compute.cards_by_group(h, page, [card], period, chosen, grids, steps=offered)
    over_time, _ = compute.series(h, page, [card], chosen, grids, steps=offered)
    expected = (
        over_time.filter(pl.col("date") == h["date"].max())
        .sort("series")["value"]
        .to_list()
    )
    assert (
        bars.sort("series")["value"].to_list() == pytest.approx(expected)
        and bars["unit"][0] == "axis change"
    )
    # a population that leaves nothing: that card has no rows, the others draw
    empty = Card(
        stats=("core",),
        by=(),
        pre=("only:bike",),
        step_params={"only:bike": {"values": ()}},
    )
    table, _ = compute.series(
        h, page, [Card(stats=("median",), by=()), empty], chosen, grids, steps=offered
    )
    assert set(table["card"].unique()) == {0}
    marks = compute.marks(h, page, period, [empty], chosen, offered)
    assert marks.is_empty()


def test_regions_are_whole_bins_shaded_as_the_step_keeps_them():
    page = pages.RIDES
    h, _grids, chosen = _selected(page)
    period = h["date"].max()
    in_period = h.filter(pl.col("date") == period)
    edges = set(in_period["distance_lo"].to_list()) | set(
        in_period["distance_hi"].to_list()
    )
    for stat in ("trimmed", "huber", "core", "mad"):
        bounds = compute.region(in_period, page, stat, [], chosen)
        assert {bounds["lower"][0], bounds["upper"][0]} <= edges, stat


def test_slots_share_one_selection_and_one_period_is_taken_first():
    page = pages.RIDES
    prepare = data.preparer(page, data.load(page))
    every = state.everything(page)
    memo, checked = (
        data.memo(),
        [every[state.slot_key(a, g)] for a, g in state.slots(page)],
    )
    one = state.view_state(
        page, prepare, {}, checked, steps=steps.offered(page), memo=memo
    )
    other = state.view_state(
        page, prepare, {}, checked, steps=steps.offered(page), memo=memo
    )
    assert (
        one.selection is other.selection
        and one.series(one.cards)[0] is other.series(other.cards)[0]
    )
    # a pre-step of one period gives the same histogram taken first; one needing history after
    h, period = one.selection, str(one.selection["date"].max())
    offered = steps.offered(page)
    for key, params in (("region", {"of": "core"}), ("reweight", {"group": "bike"})):
        card = Card(stats=("median",), by=(), pre=(key,), step_params={key: params})
        early = compute.card_histogram(
            h, page, card, one.chosen, offered, period=period
        )
        late = data.in_period(
            compute.card_histogram(h, page, card, one.chosen, offered), page, period
        )
        assert early.sort(early.columns).equals(late.sort(late.columns)), key


def test_comparers_set_a_series_against_another_series_a_group_or_a_period():
    from binstats.viz import comparers

    page = pages.RIDES
    h, grids, chosen = _selected(page)
    offered = steps.offered(page)
    plain = functools.partial(
        compute.series, h, page, chosen=chosen, grids=grids, steps=offered
    )

    def values(table: pl.DataFrame) -> dict:
        keys = [c for c in ("date", "bike") if c in table.columns]
        return {
            tuple(row[:-1]): row[-1] for row in table.select(*keys, "value").iter_rows()
        }

    median, mean = (
        Card(stats=("median",), by=(), number=0),
        Card(stats=("mean",), by=(), number=1),
    )
    # method against method: the mean minus the median, card 1 against card 0
    gap, _ = plain(
        [
            median,
            dataclasses.replace(
                mean, compare="difference", against=Reference("card", card=0)
            ),
        ]
    )
    one, _ = plain([median, mean])
    both = (
        values(one.filter(pl.col("card") == 1)),
        values(one.filter(pl.col("card") == 0)),
    )
    got = values(gap.filter(pl.col("card") == 1))
    assert (
        all(got[k] == pytest.approx(both[0][k] - both[1][k]) for k in got)
        and "minus series 1" in gap.filter(pl.col("card") == 1)["statistic"][0]
    )
    # a group against all groups pooled, the others, one group: the same statistic on binstats.pair's reference
    by_group, _ = plain([Card(stats=("median",), by=("bike",))])
    pooled, _ = plain([Card(stats=("median",), by=())])
    against = dataclasses.replace(
        median, compare="difference", against=Reference("pooled", axis="bike")
    )
    vs_all, _ = plain(
        [dataclasses.replace(against, by=())]
    )  # grouped by the facet it runs along
    groups, overall = values(by_group), {k[0]: v for k, v in values(pooled).items()}
    assert all(
        v == pytest.approx(groups[k] - overall[k[0]])
        for k, v in values(vs_all).items()
        if v is not None
    )
    group = next(iter(synthetic.BIKES))
    others, _ = plain(
        [dataclasses.replace(against, against=Reference("others", axis="bike"))]
    )
    rest, _ = compute.time_series(
        h.filter(pl.col("bike") != group), page, "median", [], chosen, grids
    )
    expected = {k[0]: v for k, v in values(rest).items()}
    assert all(
        v == pytest.approx(groups[k] - expected[k[0]])
        for k, v in values(others).items()
        if k[1] == group and v is not None
    )
    level, _ = plain(
        [
            dataclasses.replace(
                against, against=Reference("level", axis="bike", level=group)
            )
        ]
    )
    assert (
        level.filter(pl.col("bike") == group)["value"].is_null().all()
        and level.filter(pl.col("bike") != group)["value"].is_not_null().any()
    )
    # a group comparison in the bars by group: the period's values of the series
    period = str(h["date"].max())
    bars = compute.cards_by_group(
        h,
        page,
        [dataclasses.replace(against, by=("bike",))],
        period,
        chosen,
        grids,
        steps=offered,
    )
    latest = {k[1]: v for k, v in values(vs_all).items() if k[0] == h["date"].max()}
    assert dict(zip(bars["bike"], bars["value"], strict=True)) == pytest.approx(latest)
    # the references a card offers, and their keys
    options = comparers.options(page, 3, 0)
    assert {"card:1", "card:2", "pooled", "others", "level", "base", "earlier"} <= set(
        options
    ) and "card:0" not in options
    # "earlier": the reference period in force, the page's or the chart's
    assert comparers.reference(
        state.with_reference(page, "1 month earlier"), "earlier"
    ).offset == pd.DateOffset(months=1)
    assert comparers.key_of(comparers.reference(page, "card:2")) == "card:2"


def test_a_card_weighs_its_own_way_and_views_of_one_value_show_the_chosen_card():
    from binstats.viz import controls

    page = pages.RIDES
    h, grids, chosen = _selected(page)
    weighted, _ = compute.series(
        h, page, [Card(stats=("median",), by=(), weight="sum_distance")], chosen, grids
    )
    expected = binstats.quantile(
        h, "distance", 0.5, by=["date"], weight="sum_distance", tail="edge"
    ).sort("date")
    assert weighted.sort("date")["value"].to_list() == pytest.approx(
        expected["quantile"].to_list()
        if "quantile" in expected.columns
        else expected["value"].to_list()
    )
    assert "weighted by distance" in weighted["statistic"][0]
    found = {c.key for c in controls.collect(_setting(page), controls.GROUPS)}
    assert {
        keys.card(0, "weight"),
        keys.card(1, "against"),
        keys.card(1, "compare"),
        keys.card(1, "along"),
        "show",
        "ref",
    } <= found
    # card 1 drawn by the views of one value; another reference period for the page
    values = {
        keys.card(1, "on"): True,
        keys.card(1, "stat"): ("mean",),
        "show": 1,
        "ref": "1 month earlier",
    }
    prepare = data.preparer(page, data.load(page))
    every = state.everything(page)
    view_state = state.view_state(
        page,
        prepare,
        values,
        [every[state.slot_key(a, g)] for a, g in state.slots(page)],
        steps=steps.offered(page),
    )
    assert view_state.first.number == 1 and view_state.stat == "mean"
    assert (
        view_state.page.time.ref == pd.DateOffset(months=1)
        and view_state.page.time.ref_label == "1 month earlier"
    )


def test_only_some_values_of_an_interval_facet():
    grid = spec.Grid((0.0, 1.0, 2.0, np.inf), {0.0: "low", 1.0: "mid", 2.0: "high"})
    page = dataclasses.replace(
        SPEC, facets={**SPEC.facets, "level": Facet("Level", grids={"fine": grid})}
    )
    coarse = spec.Grid((0.0, 2.0, np.inf), {0.0: "below 2", 2.0: "2 and more"})
    page = dataclasses.replace(
        page,
        facets={
            **page.facets,
            "level": Facet("Level", grids={"fine": grid, "coarse": coarse}),
        },
    )
    step = steps.only(page)["only:level"]
    # the histogram is on the chosen grid: that grid's checklist applies
    context = Context(
        axis="yoy",
        weight="count",
        tail="edge",
        spread="uniform",
        chosen={},
        params={"values:fine": ("0.0", "2.0"), "values:coarse": ("0.0",)},
    )
    fine = pl.DataFrame(
        {
            "level_lo": [0.0, 1.0, 2.0],
            "level_hi": [1.0, 2.0, np.inf],
            "count": [1, 3, 4],
        }
    )
    on_coarse = pl.DataFrame(
        {"level_lo": [0.0, 2.0], "level_hi": [2.0, np.inf], "count": [4, 4]}
    )
    assert step.apply(fine, context)["count"].to_list() == [1, 4] and step.apply(
        on_coarse, context
    )["count"].to_list() == [4]
    assert step.title(context) == "level: low, high; below 2"
    # each grid's checklist is shown while its grid is chosen
    assert [c.when for c in step.controls] == [
        ("grid:level", ("fine",)),
        ("grid:level", ("coarse",)),
    ]


# ---------------------------------------------------------------------------
# The second review: numbers under the labels
# ---------------------------------------------------------------------------


def _year() -> Reference:
    return Reference(
        "earlier", offset=pd.DateOffset(months=12), label="12 months earlier"
    )


def test_a_weight_is_claimed_only_where_it_applies_and_decompositions_say_what_they_draw():
    page = pages.RIDES
    h, grids, chosen = _selected(page)
    by_amount = Card(stats=("median", "mean"), by=(), weight="sum_distance")
    table, _ = compute.series(h, page, [by_amount], chosen, grids)
    names = dict(zip(table["statistic"], table["value"], strict=False))
    assert (
        any("Median, weighted by distance" in n for n in names) and "Mean" in names
    )  # the mean from stored sums takes no weight
    plain, _ = compute.series(h, page, [Card(stats=("mean",), by=())], chosen, grids)
    assert table.filter(pl.col("statistic") == "Mean")[
        "value"
    ].to_list() == pytest.approx(plain["value"].to_list())
    # fixed composition of a amount-weighted, seasonally adjusted, compared median: pre-steps and weight only, and its title says so
    card = Card(
        stats=("median",),
        by=(),
        weight="sum_distance",
        post=("rolling",),
        compare="difference",
        against=_year(),
        number=0,
    )
    view_state = dataclasses.replace(_view(page), cards=(card,), by=("bike",))
    figure = views.fixed(view_state)
    weighted, _ = compute.series(
        h, page, [Card(stats=("median",), by=(), weight="sum_distance")], chosen, grids
    )
    assert list(figure.data[0].y)[-1] == pytest.approx(
        weighted.sort("date")["value"][-1]
    )
    assert (
        "weighted by distance" in figure.layout.title.text
        and "mean" not in figure.layout.title.text.split(":")[0]
        and "minus" not in figure.layout.title.text
    )


def test_only_the_range_keeps_what_is_shaded_with_the_cards_own_parameters():
    page = pages.RIDES
    h, _grids, chosen = _selected(page)
    offered = steps.offered(page)
    period = h["date"].max()
    card = Card(
        stats=("trimmed",),
        params={"trimmed": {"trim": 0.3}},
        by=(),
        pre=("region",),
        step_params={"region": {"of": "trimmed"}},
    )
    kept = compute.card_histogram(
        h.filter(pl.col("date") == period), page, card, chosen, offered
    )
    shaded = compute.region(
        h.filter(pl.col("date") == period), page, "trimmed", [], chosen, {"trim": 0.3}
    )
    assert (
        kept["distance_lo"].min() == shaded["lower"][0]
        and kept["distance_hi"].max() == shaded["upper"][0]
    )


def test_maps_show_one_value_per_region_or_say_why_not():
    page = pages.RIDES
    view_state = _view(page)
    along_group = Card(
        stats=("median",),
        by=(),
        compare="difference",
        against=Reference("pooled", axis="bike"),
        number=0,
    )
    note = views.colour(dataclasses.replace(view_state, cards=(along_group,)))
    assert not note.data and "along bike" in note.layout.annotations[0].text
    # along the map's facet, or the middle of several quantiles: one row per region
    along_region = dataclasses.replace(
        along_group, against=Reference("pooled", axis="region")
    )
    quantiles = Card(
        stats=("quantile",),
        params={"quantile": {"q": (0.1, 0.5, 0.9)}},
        by=(),
        compare="difference",
        against=Reference("base"),
        number=0,
    )
    for card in (along_region, quantiles):
        table = dataclasses.replace(view_state, cards=(card,)).regional(card)
        assert (
            table.height
            == table["region"].n_unique()
            == len(page.facets["region"].labels)
        )
    # the diverging map's reference is all regions together, compared the same way
    compared = Card(
        stats=("median",), by=(), compare="difference", against=_year(), number=0
    )
    figure = views.diverging(dataclasses.replace(view_state, cards=(compared,)))
    assert figure.data


def test_references_that_find_nothing_say_so_and_group_references_use_the_whole_population():
    page = pages.RIDES
    h, grids, chosen = _selected(page)
    off = Card(
        stats=("median",),
        by=(),
        compare="difference",
        against=Reference("card", card=2),
        number=0,
    )
    table, _ = compute.series(h, page, [off], chosen, grids)
    assert table["value"].is_null().all() and "series 3 is off" in table["statistic"][0]
    # one group selected: compared with all groups together, from the population before the facet
    group = next(iter(synthetic.BIKES))
    selected = h.filter(pl.col("bike") == group)
    card = Card(
        stats=("median",),
        by=(),
        compare="difference",
        against=Reference("pooled", axis="bike"),
    )
    table, _ = compute.series(
        selected, page, [card], chosen, grids, population=lambda axis: h
    )
    own, _ = compute.time_series(selected, page, "median", [], chosen, grids)
    everyone, _ = compute.time_series(h, page, "median", [], chosen, grids)
    expected = [
        a - b
        for a, b in zip(
            own.sort("date")["value"], everyone.sort("date")["value"], strict=True
        )
    ]
    assert (
        table.sort("date")["value"].to_list() == pytest.approx(expected)
        and table["value"].abs().max() > 0
    )
    # an empty card with seasonal adjustment and a grouping leaves the other cards drawn
    regions = pages.DELAYS
    h, grids, chosen = _selected(regions)
    empty = Card(
        stats=("median",),
        by=("region",),
        pre=("only:region",),
        post=(steps.SEASONAL,),
        step_params={"only:region": {"values": ()}},
    )
    table, _ = compute.series(
        h,
        regions,
        [Card(stats=("median",), by=()), empty],
        chosen,
        grids,
        steps=steps.offered(regions),
    )
    assert set(table["card"].unique()) == {0}


def test_month_end_dates_compare_and_smooth_by_month():
    page = SPEC
    month_end = _histogram(30).with_columns(pl.col("date").dt.month_end())
    chosen, grids, offered = {"group": ["a", "b"]}, {}, steps.offered(page)
    changed, _ = compute.series(
        month_end,
        page,
        [Card(stats=("median",), by=(), compare="difference", against=_year())],
        chosen,
        grids,
        steps=offered,
    )
    assert changed["value"].drop_nulls().len() == 30 - 12
    gap = month_end.filter(pl.col("date").dt.month() != 3)
    card = Card(
        stats=("median",),
        by=(),
        post=("rolling",),
        step_params={"rolling": {"window": 2}},
    )
    rolled, _ = compute.series(gap, page, [card], chosen, grids, steps=offered)
    april = rolled.filter(pl.col("date").dt.month() == 4)["value"]
    assert april.is_null().all()


def test_reweight_holds_the_shares_within_each_group_of_the_view():
    page = pages.RIDES
    h, _grids, chosen = _selected(page)
    offered = steps.offered(page)
    card = Card(
        stats=("median",),
        by=("bike",),
        pre=("reweight",),
        step_params={"reweight": {"group": "region"}},
    )
    held = compute.card_histogram(h, page, card, chosen, offered)
    shares = (
        held.group_by("date", "bike", "region")
        .agg(pl.col("count").sum())
        .with_columns(
            share=pl.col("count") / pl.col("count").sum().over("date", "bike")
        )
    )
    spread = shares.group_by("bike", "region").agg(
        pl.col("share").max() - pl.col("share").min()
    )
    assert spread["share"].max() < 1e-9


def test_controls_after_the_review_nothing_sticks_the_picker_and_the_routing():
    from binstats.viz import callbacks, controls

    setting = _setting(pages.RIDES)
    found = controls.collect(setting, controls.GROUPS)
    values, _ = controls.coerce(found, {keys.card(0, "against"): ""})
    assert values[keys.card(0, "against")] == ""
    shown = controls.visible(found, {**values, keys.card(2, "on"): True})
    assert shown["show"] and not controls.visible(found, values)["show"]
    # a page's own card starts with its reference's facet and group
    group = next(iter(synthetic.BIKES))
    page = dataclasses.replace(
        pages.RIDES,
        content=dataclasses.replace(
            pages.RIDES.content,
            cards=(
                Card(
                    stats=("median",),
                    compare="difference",
                    against=Reference("level", axis="bike", level=group),
                ),
            ),
        ),
    )
    defaults = {
        c.key: c.default for c in controls.collect(_setting(page), controls.GROUPS)
    }
    assert (
        defaults[keys.card(0, "against")] == "level"
        and defaults[keys.card(0, "along")] == "bike"
        and defaults[keys.level(0, "bike")] == group
    )
    # a chart's own setting redraws that chart only
    assert callbacks.concerns(
        "chart", [keys.plot("chart", "period")]
    ) and not callbacks.concerns("distribution", [keys.plot("chart", "period")])


#: The views that draw the cards.
CARD_VIEWS = {
    "chart": (
        "lines",
        "panels",
        "time_by_group",
        "scatter",
        "group_bars",
        "by_percentile",
        "decomposition",
        "shapley",
        "fixed",
    ),
    "distribution": ("shares", "histogram", "cdf"),
    "map": ("colour", "diverging", "circles", "tiles"),
}


def test_every_card_view_draws_numbers_with_steps_a_comparison_and_a_weight():
    page = pages.RIDES
    card = Card(stats=("median",), by=("bike",), weight="sum_distance", pre=("region",), post=("rolling",), compare="ratio", against=_year(), number=0,
                step_params={"region": {"of": "core"}, "rolling": {"window": 3}})  # fmt: skip
    view_state = dataclasses.replace(_view(page), cards=(card,), by=("bike",))
    lines = views.lines(view_state)
    table, _ = view_state.series((card,))
    drawn = sum(
        int(np.isfinite(np.asarray(trace.y, dtype=float)).sum()) for trace in lines.data
    )  # missing points are NaN
    assert lines.data and drawn == table["value"].drop_nulls().len()
    for slot, registry in views.VIEWS.items():
        for key, view in registry.items():
            if key not in CARD_VIEWS.get(slot, ()) or not view.needs <= views.facts(
                page, data.load(page)
            ):
                continue
            figure = view.draw(view_state)
            values = []
            for trace in (
                figure.data
            ):  # the numbers drawn: on y, z (a heatmap, a map) or x (horizontal bars)
                for drawn in (getattr(trace, a, None) for a in ("y", "z", "x")):
                    values += [
                        v
                        for v in np.ravel(
                            np.asarray(drawn if drawn is not None else (), dtype=object)
                        )
                        if isinstance(v, int | float)
                    ]
            numbers = np.asarray(values, dtype=float)
            assert figure.data and np.isfinite(numbers).any(), (slot, key)


def test_null_facet_values_stay_while_everything_is_checked_and_the_core_share_has_no_nan():
    h = _histogram(14).with_columns(
        pl.when(pl.col("group") == "b")
        .then(None)
        .otherwise(pl.col("group"))
        .alias("group")
    )
    every = data.select(h, SPEC, {"group": ["a", "b"]})
    assert (
        every.height == h.height
        and data.select(h, SPEC, {"group": ["a"]}).height < h.height
    )
    context = Context(
        axis="yoy", weight="count", tail="edge", spread="uniform", chosen={}
    )
    share = statistics.core(2.0, measure="share").func(
        h.filter(pl.col("group") == "a").with_columns(pl.lit(0).alias("count")),
        ["group"],
        context,
    )
    assert not share["value"].is_nan().any()


def test_a_chart_and_a_card_set_their_own_settings():
    from binstats.viz import controls, levels

    # a chart's own settings: a switch and a copy each, where its views use them
    setting = _setting(pages.RIDES)
    found = {c.key: c for c in controls.collect(setting, controls.GROUPS)}
    assert {
        keys.plot("chart", "own:by"),
        keys.plot("chart", "by"),
        keys.plot("map", "period"),
    } <= set(found)
    assert keys.plot("map", "by") not in found  # a map is grouped by its regions
    assert keys.card(1, "own:by") in found and keys.card(1, "own:period") not in found
    copy = found[keys.plot("chart", "by")]
    assert copy.section == "plot:chart" and copy.when == (
        keys.plot("chart", "own:by"),
        (True,),
    )
    assert levels.overrides(
        {
            "by": ("a",),
            "plot:chart:own:by": True,
            "plot:chart:by": ("b",),
            "plot:chart:own:sa": False,
            "plot:chart:sa": True,
        },
        "plot:chart:",
    ) == {"by": ("b",)}
    # the chart's own grouping: only its slot groups otherwise
    prepare, every = (
        data.preparer(pages.RIDES, data.load(pages.RIDES)),
        state.everything(pages.RIDES),
    )
    checked = [every[state.slot_key(a, g)] for a, g in state.slots(pages.RIDES)]
    values = {
        "by": ("bike",),
        keys.plot("chart", "own:by"): True,
        keys.plot("chart", "by"): ("region",),
    }
    chart = state.view_state(
        pages.RIDES,
        prepare,
        values,
        checked,
        steps=steps.offered(pages.RIDES),
        slot="chart",
    )
    other = state.view_state(
        pages.RIDES,
        prepare,
        values,
        checked,
        steps=steps.offered(pages.RIDES),
        slot="distribution",
    )
    assert (
        chart.by == ("region",)
        and chart.cards[0].by == ("region",)
        and other.by == ("bike",)
    )
    # a card's own grouping over the chart's
    values = {**values, keys.card(0, "own:by"): True, keys.card(0, "by"): ()}
    assert (
        state.view_state(
            pages.RIDES,
            prepare,
            values,
            checked,
            steps=steps.offered(pages.RIDES),
            slot="chart",
        )
        .cards[0]
        .by
        == ()
    )


def test_the_state_is_data_stored_shared_and_kept_in_step():
    from binstats.viz import callbacks, controls

    found = controls.collect(_setting(pages.RIDES), controls.GROUPS)
    by_key = {c.key: c for c in found}
    start = controls.defaults(found)
    # the store holds coerced values; the components hold them their way
    assert controls.coerce(found, start)[0] == {
        c.key: controls.default(c) for c in found
    }
    assert start[keys.card(1, "on")] is False and controls.to_component(
        by_key[keys.card(1, "on")], True
    ) == [True]
    # a link carries what differs from the defaults and the facets, for its page only, coerced
    changed = {**start, "by": ["bike", "region"], keys.card(1, "on"): True}
    search = controls.encode("rides", changed, found, {"bike|": ["city"]})
    assert controls.decode("rides", search, found) == (
        {"by": ["bike", "region"], keys.card(1, "on"): True},
        {"bike|": ["city"]},
    )
    assert controls.decode("growth", search, found) == ({}, {}) and controls.decode(
        "rides", "?s=nonsense", found
    ) == ({}, {})
    assert controls.encode("rides", start, found) == ""
    # a link of another version: values of the wrong kind take their defaults
    stale = controls.encode(
        "rides", {**start, keys.card(0, "stat"): 3, "zone": 5, "by": "bike"}, found
    )
    values, _ = controls.decode("rides", stale, found)
    assert values[keys.card(0, "stat")] == list(
        controls.default(by_key[keys.card(0, "stat")])
    ) and values["zone"] == list(controls.default(by_key["zone"]))
    assert values["by"] == ["bike"]
    # the store in step: a changed control, a slider following its number of handles
    handles = callbacks.handles_of(by_key)
    count = keys.param(0, "quantile", "handles")
    stored, keys_changed, pushed = callbacks.synced(
        start, {count: 5, "by": ["bike"]}, by_key, handles
    )
    assert keys_changed == [count, keys.param(0, "quantile", "q")] and pushed == {
        keys.param(0, "quantile", "q"): state.spread_handles(5)
    }
    assert (
        stored[count] == 5
        and callbacks.synced(stored, {count: 5}, by_key, handles)[1] == []
    )
    # a switch "Own: …" turned on starts its copy from the page's value, not the default
    page_by = {**start, "by": ["region"]}
    stored, keys_changed, pushed = callbacks.synced(
        page_by, {keys.plot("chart", "own:by"): [True]}, by_key, handles
    )
    assert pushed == {keys.plot("chart", "by"): ["region"]} and stored[
        keys.plot("chart", "by")
    ] == ["region"]


def test_the_cockpit_frames_every_chart_and_draws_a_section_when_opened():
    from binstats.viz import controls, layout

    page = pages.RIDES
    setting = _setting(page)
    found = controls.collect(setting, controls.GROUPS)
    tree = layout.cockpit_layout(
        page, [page], found, setting.offered, layout.COMPONENTS
    )
    text = str(tree)
    assert (
        text.count("'role': 'gear'")
        == len({keys.plot_of(c.section) for c in found if keys.plot_of(c.section)})
        > 0
    )
    assert (
        "'role': 'panel'" in text and "'key': 'card:0:stat'}" not in text
    )  # a series' controls are drawn only when opened
    stored = {**controls.defaults(found), "by": ["region"]}
    title, body = layout.opened_section(
        page, found, layout.COMPONENTS, keys.plot_section("chart"), stored
    )
    assert (
        title == "Chart: settings"
        and keys.view("chart") in str(body)
        and keys.plot("chart", "own:by") in str(body)
    )
    title, body = layout.opened_section(
        page, found, layout.COMPONENTS, keys.section(0), stored
    )
    assert title == "Series 1" and keys.card(0, "stat") in str(body)


def test_contributions_by_group_add_up_to_the_level_and_the_change():
    page = pages.RIDES
    h, grids, chosen = _selected(page)
    for stat, of in (
        ("mean", "level"),
        ("mean", "change"),
        ("median", "change"),
        ("short", "level"),
        ("short", "change"),
    ):
        table, gap = compute.contributions_by_group(
            h, page, stat, "bike", chosen, grids, of=of
        )
        assert gap < 1e-9 and set(table["series"]) <= {
            b.capitalize() for b in synthetic.BIKES
        }, (stat, of)
    # a level: the parts add up to the statistic in each period
    table, _ = compute.contributions_by_group(
        h, page, "mean", "bike", chosen, grids, of="level"
    )
    mean, _ = compute.time_series(h, page, "mean", [], chosen, grids)
    summed = table.group_by("date").agg(pl.col("contribution").sum()).sort("date")
    assert summed["contribution"].to_list() == pytest.approx(
        mean.sort("date")["value"].to_list()
    )
    # one part of the change: no longer the whole change
    composition, gap = compute.contributions_by_group(
        h, page, "median", "bike", chosen, grids, of="change", part="composition"
    )
    assert (
        gap != gap
        and composition["contribution"].abs().max() < table["contribution"].abs().max()
    )
    # the view: grouped, and a note for a statistic that does not split
    view_state = dataclasses.replace(_view(page), by=("bike",))
    assert views.contributions(view_state).data
    gini = dataclasses.replace(
        view_state, cards=(Card(stats=("gini",), by=("bike",), number=0),)
    )
    assert "does not split" in views.contributions(gini).layout.annotations[0].text
    assert (
        "choose a grouping"
        in views.contributions(dataclasses.replace(view_state, by=()))
        .layout.annotations[0]
        .text
    )


def test_build_rejects_a_page_that_does_not_fit_its_histogram():
    from binstats.viz import PageError, build

    bad = dataclasses.replace(SPEC, facets={"group": Facet("Group", labels={"a": "A"})})
    with pytest.raises(PageError, match="without a label"):
        build([bad], "Test")
    extra = {
        "extra": {
            "one": views.View(
                "One",
                frozenset(),
                lambda s: views.figures.message("one"),
                (spec.Control("colour", "Colour", "swatch", "red"),),
            )
        }
    }
    with pytest.raises(PageError, match="kind without a component"):
        build([SPEC], "Test", views=extra)
    assert (
        build(
            [SPEC],
            "Test",
            views={
                "extra": {
                    "one": views.View(
                        "One", frozenset(), lambda s: views.figures.message("one")
                    )
                }
            },
        )
        is not None
    )
    # another arrangement, one card, no steps of a group: the choices at build
    assert (
        build(
            [pages.RIDES],
            "Test",
            arrangement="cockpit",
            cards=1,
            steps={"smoothing": None},
        )
        is not None
    )
    assert (
        build([pages.RIDES], "Test", arrangement="cockpit") is not None
        and build([pages.RIDES], "Test", arrangement="cockpit-docked") is not None
    )
    # statistics: a registry of build too, resolved once per page
    extra = {"geomean": statistics.binned_mean(), "skewness": None}
    page = statistics.resolved(pages.RIDES, extra)
    assert (
        "geomean" in page.statistics()
        and "skewness" not in page.statistics()
        and "median" in page.statistics()
    )
    assert (
        page.statistics() is page.statistics()
        and "skewness" in pages.RIDES.statistics()
    )
    assert build([pages.RIDES], "Test", statistics=extra) is not None


# ---------------------------------------------------------------------------
# The package stays generic
# ---------------------------------------------------------------------------

#: What ``binstats.viz`` may import: the standard library, its own and its parent's modules (relatively), and these.
ALLOWED = {"numpy", "pandas", "polars", "plotly", "dash"}
#: Its modules that may use Dash: the components, the callbacks, the app.
DASH_MODULES = {"layout", "callbacks", "app"}
PACKAGE = Path(__file__).resolve().parents[2] / "src" / "binstats" / "viz"


def _imports(path: Path) -> set[str]:
    """Return the top-level packages a module imports (relative imports left out)."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("module", sorted(PACKAGE.rglob("*.py")), ids=lambda p: p.stem)
def test_viz_is_generic(module):
    """Nothing but its allowed libraries (not the demo's pages); Dash only in its UI modules."""
    imported = _imports(module) - set(sys.stdlib_module_names)
    assert imported <= ALLOWED, f"{module.name} imports {sorted(imported - ALLOWED)}"
    if module.stem not in DASH_MODULES:
        assert "dash" not in imported, f"{module.name} uses Dash"


def test_importing_the_package_does_not_import_dash():
    import subprocess

    code = "import sys; import binstats.viz; print('dash' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().splitlines()[-1] == "False"


def test_distribution_views_draw_the_numbers_of_the_charts():
    pytest.importorskip("matplotlib")
    page = pages.DELAYS
    view = _view(page, by=())
    h, axis, time = view.selection, page.content.axis, page.time.name
    options = {"x": time, "weight": page.weight}
    edges = compute.band_edges(page)
    pairs = [
        (compute.fan(h, page), _chart_numbers.fan(h, axis, **options)),
        (
            compute.shares(h, page, pivot=0.0),
            _chart_numbers.shares(h, axis, edges, interpolate=True, **options),
        ),
    ]
    for drawing, direct in pairs:
        assert drawing.numbers.keys() == direct.keys()
        for key, (_, values) in drawing.numbers.items():
            assert values == pytest.approx(direct[key][1], nan_ok=True)
        assert drawing.looks["percent"] is False  # the delays are in minutes
    assert pairs[1][0].looks["pivot"] == 0.0
    ridges = compute.ridge(h, page, freq="Q")
    assert ridges.table["label"].n_unique() == len(
        binstats.rebin(h, time, freq="Q")[time].unique()
    )


def test_boxes_of_several_groups_stand_side_by_side():
    # a group named by a number is a name too, not a position
    row = {"Q1": 1.0, "Q2": 2.0, "Q3": 3.0, "whislo": 0.0, "whishi": 4.0, "mean": 2.5}
    table = pl.DataFrame([{"series": "7", **row}, {"series": "3", **row}])
    figure = figures.boxes(table, "Title", "amount")
    assert figure.layout.xaxis.type == "category"
    box = next(t for t in figure.data if t.type == "box")
    assert list(box.x) == ["7", "3"]
    read = (box.lowerfence, box.q1, box.median, box.q3, box.upperfence, box.mean)
    assert [v[0] for v in read] == [0.0, 1.0, 2.0, 3.0, 4.0, 2.5]
    texts = next(t for t in figure.data if t.type == "bar").hovertemplate
    assert "Mean" in texts and "Median" in texts


CONTRIBUTIONS = pl.DataFrame(
    [
        (datetime.date(2025, month, 1), name, value)
        for month, values in ((1, (0.03, -0.01)), (2, (0.02, None)))
        for name, value in zip(("Wind", "Gas"), values, strict=True)
        if value is not None
    ],
    schema=["date", "series", "contribution"],
    orient="row",
)


def test_contributions_stack_and_their_total_is_the_sum():
    figure = figures.contributions(CONTRIBUTIONS, "Title")
    drawn = {t.name: t for t in figure.data}
    assert list(drawn["Wind"].y) == [0.03, 0.02]
    assert list(drawn["Total"].y) == pytest.approx([0.02, 0.02])
    assert figure.layout.barmode == "relative"
    assert figure.layout.yaxis.tickformat == ".1%"


def test_the_saved_contributions_are_the_ones_of_the_table():
    # a part that a period lacks is empty, not zero
    _, saved = export.traces_table(figures.contributions(CONTRIBUTIONS, "Title"))
    parts = saved.filter(pl.col("series") != "Total")
    rows = [(s, x[:10], y) for s, x, y in parts.rows() if np.isfinite(y)]
    expected = [(n, str(d), v) for d, n, v in CONTRIBUTIONS.iter_rows()]
    assert sorted(rows) == sorted(expected)


def test_contributions_within_groups_have_a_chart_each_on_one_scale():
    table = pl.concat(
        CONTRIBUTIONS.with_columns(panel=pl.lit(name)) for name in ("North", "South")
    )
    figure = figures.contributions(table, "Title")
    assert {a.text for a in figure.layout.annotations} == {"North", "South"}
    assert figure.layout.yaxis2.matches == "y"
    assert figure.data[-1].xaxis == "x2"
    named = [t.name for t in figure.data if t.showlegend is not False]
    assert sorted(named) == ["Gas", "Wind"]  # once in the legend, not once per chart
    assert figure.layout.yaxis2.tickformat == ".1%"


def test_a_waterfall_ends_at_the_sum_of_its_parts():
    parts = pl.DataFrame({"part": ["wind", "gas"], "contribution": [0.03, -0.01]})
    figure = figures.waterfall(parts, {"wind": "Wind"}, "Title")
    (steps,) = figure.data
    assert list(steps.x) == ["Wind", "gas", "Total"]
    assert list(steps.y) == pytest.approx([0.03, -0.01, 0.02])
    assert list(steps.measure) == ["relative", "relative", "absolute"]
    assert steps.texttemplate == "%{text:+.1%}"


def test_ridges_mark_the_mode_of_each_density():
    curve = pl.DataFrame(
        [(s, x, y) for s, top in (("a", 1.0), ("b", 2.0)) for x, y in ((0.0, 0.0), (1.0, top), (2.0, 0.0))],
        schema=["series", "x", "density"], orient="row",
    )  # fmt: skip
    peaks = pl.DataFrame({"series": ["a", "b"], "mode": [1.0, 2.0]})
    figure = figures.ridges(curve, peaks, "Title", "delay", fmt=".1f")
    hills = {t.name: t for t in figure.data if t.fill}
    foot = dict(
        zip(figure.layout.yaxis.ticktext, figure.layout.yaxis.tickvals, strict=True)
    )
    assert max(hills["b"].y) - foot["b"] == pytest.approx(1.5)  # fills the overlap
    assert max(hills["a"].y) - foot["a"] == pytest.approx(0.75)
    marks = [(t.x[0], t.y[0]) for t in figure.data if t.mode == "markers"]
    assert sorted(marks) == [(1.0, foot["a"]), (2.0, foot["b"])]


def test_a_grid_of_whole_numbers_selects_the_histograms_bins():
    grid = spec.Grid((0, 10, np.inf), {0: "small", 10: "large"})
    page = spec.Page(
        name="p", path="/", title="P", load=lambda: None, unit="units", time=None,
        facets={"size": spec.Facet("Size", grids={"g": grid})},
        content=spec.Distribution(axis="x", axis_label="x"),
    )  # fmt: skip
    h = pl.DataFrame(
        {"size_lo": [0.0, 10.0], "size_hi": [10.0, np.inf], "count": [1, 2]}
    )
    kept = data.select(h, page, {"size": [next(iter(grid.labels))]})
    assert kept["count"].to_list() == [1]


def test_densities_reach_the_last_closed_bin_but_not_the_open_one():
    # the drawn range ends at the last finite edge, where the open bin starts
    page = pages.RIDES
    h, grids, _ = _selected(page)
    assert page.content.display_range[1] == max(
        e for e in h["distance_hi"].unique() if e != np.inf
    )
    for smooth in (0.0, 0.3):
        assert not compute.ridge(h, page, smooth=smooth).table.is_empty()
    # both outer bins open
    trains, _, _ = _selected(pages.DELAYS)
    assert not compute.ridge(trains, pages.DELAYS).table.is_empty()
    curve, _ = compute.density(h, page, "2025-12-01", [], grids)
    last = curve.sort("x")["density"].to_list()[-3:]
    assert last[-1] <= 2 * last[0]  # the open bin's weight is no spike at the end


def test_share_labels_are_in_percent_only_for_a_percent_axis():
    page = pages.DELAYS
    h, _, _ = _selected(page)
    names = compute.shares(h, page).table["label"].unique().to_list()
    assert "4 to 10" in names and not any("%" in n for n in names)
