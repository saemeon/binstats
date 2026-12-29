"""Decorators that let a function take any frame and return the input's library."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import pandas as pd

from ._axes import axes as axes_of
from ._axes import measures as measures_of

if TYPE_CHECKING:
    from narwhals.typing import Frame, IntoFrame


def native(func: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``func`` so that it takes and returns native frames.

    A pandas result gets a fresh ``RangeIndex``, whatever row order the engine left.

    Parameters
    ----------
    func : callable
        Function that takes and returns Narwhals frames.
    """
    wrapped = nw.narwhalify(func)

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        out = wrapped(*args, **kwargs)
        return out.reset_index(drop=True) if isinstance(out, pd.DataFrame) else out

    return wrapper


def frame_of(h: IntoFrame | Frame) -> Frame:
    """Return a native or Narwhals frame as a Narwhals frame."""
    # the overloads of from_native do not resolve for a type variable of frames
    out: Any = nw.from_native(cast("Any", h))
    return out


#: Integer types a sum can overflow; their measures are summed as Int64.
_NARROW = (nw.Int8, nw.Int16, nw.Int32, nw.UInt8, nw.UInt16, nw.UInt32)


def _widened(frame: Any) -> Any:
    """Return `frame` with its narrow integer measures cast to Int64.

    Polars and pandas sum an Int32 column in 32 bits, and a large count wraps around;
    Spark sums it as a long. Anything that is not a frame is returned unchanged.
    """
    inner = isinstance(frame, (nw.DataFrame, nw.LazyFrame))
    f = frame if inner else nw.from_native(frame, pass_through=True)
    if not isinstance(f, (nw.DataFrame, nw.LazyFrame)):
        return frame
    schema = f.collect_schema()
    narrow = [m for m in measures_of(schema.names()) if schema[m] in _NARROW]
    if not narrow:
        return frame
    out = f.with_columns(nw.col(*narrow).cast(nw.Int64))
    return out if inner else out.to_native()


def _source(args: tuple, kwargs: dict) -> IntoFrame | Frame:
    """Return the input frame of a call: the first argument (or its first value)."""
    source = args[0] if args else next(iter(kwargs.values()))
    return next(iter(source.values())) if isinstance(source, Mapping) else source


def _in_library_of(out: IntoFrame, source: IntoFrame) -> IntoFrame:
    """Return a pandas result ``out`` in the library and mode of ``source``."""
    if not isinstance(out, pd.DataFrame) or isinstance(source, pd.DataFrame):
        return out
    frame = nw.from_native(source)
    impl = frame.implementation
    if impl.is_polars():
        import polars as pl

        eager = pl.from_pandas(out)
        return eager.lazy() if isinstance(frame, nw.LazyFrame) else eager
    if impl.is_pyspark():
        import pyarrow as pa
        from pyspark.sql.pandas.types import from_arrow_schema

        # the input's session; the schema from the frame, so an empty result works
        spark = cast("Any", source).sparkSession
        schema = from_arrow_schema(pa.Schema.from_pandas(out, preserve_index=False))
        # missing values as None: without Arrow (Spark 3's default) a NaN would arrive
        # as a NaN value, not as null
        out = out.astype(object).where(out.notna(), None)
        return spark.createDataFrame(out, schema=schema)
    return out


def _result_keys(schema: nw.Schema, source_columns: list[str]) -> list[str]:
    """Return the key columns of a result: the input's axes, references, levels."""
    columns = schema.names()
    found = axes_of(source_columns)
    axis_columns = {c for cols in found.values() for c in cols} | set(found)
    # an interval axis sorts by its edges, not by its text label; a numeric column
    # named after it holds points (``cdf``, ``share_above``) and is a key
    labels = {
        a
        for a, cols in found.items()
        if f"{a}_lo" in cols and not (a in columns and schema[a].is_numeric())
    }
    return [
        c
        for c in columns
        if c not in labels
        and (
            c in axis_columns
            or c in ("q", "bin")
            or (c.endswith("_ref") and c.removesuffix("_ref") in axis_columns)
        )
    ]


def output(*, sort: bool) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Return a decorator: results in the input's library, sorted on request.

    The decorated function gets the keyword-only parameter ``sort``. If True, the
    result is sorted by its keys (the input's axes, their references, ``q``,
    ``bin``); on a lazy frame, the sort is added to the plan.

    Parameters
    ----------
    sort : bool
        Default of the added parameter: True for statistics, False for histograms.
    """

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        first = next(iter(inspect.signature(func).parameters.values()))
        # a positional-only frame leaves its name free for an axis (``filter``)
        frame_name = None if first.kind is first.POSITIONAL_ONLY else first.name

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            ordered = kwargs.pop("sort", sort)
            if not args and frame_name in kwargs:
                args = (kwargs.pop(frame_name),)
            if args:
                args = (_widened(args[0]), *args[1:])
            source = _source(args, kwargs)
            # called inside the package on Narwhals frames: stay Narwhals
            inner = isinstance(source, (nw.DataFrame, nw.LazyFrame))
            native_source = source.to_native() if inner else source
            out = func(*args, **kwargs)
            if isinstance(out, (nw.DataFrame, nw.LazyFrame)):
                out = out.to_native()
            if ordered:
                # a pandas result is sorted before it is converted: no sort on a
                # lazy engine (on Spark a global sort)
                frame = nw.from_native(out)
                names = nw.from_native(native_source).collect_schema().names()
                keys = _result_keys(frame.collect_schema(), names)
                if keys and frame.implementation.is_pyspark():
                    # a result of group size: one partition, not a global range sort
                    out = out.repartition(1).sortWithinPartitions(
                        *(frame.to_native()[k].asc_nulls_last() for k in keys)
                    )
                elif keys:
                    out = frame.sort(keys, nulls_last=True).to_native()
            out = _in_library_of(out, native_source)
            if isinstance(out, pd.DataFrame):
                out = out.reset_index(drop=True)
                # labels left from a pivot over levels are typed object: give them
                # the type pandas infers for the result's own names (str on pandas 3)
                out.columns = pd.Index(list(out.columns))
            return nw.from_native(out) if inner else out

        signature = inspect.signature(func)
        parameter = inspect.Parameter(
            "sort", inspect.Parameter.KEYWORD_ONLY, default=sort, annotation=bool
        )
        params = list(signature.parameters.values())
        # before a ``**kwargs``, which must come last
        at = next(
            (i for i, p in enumerate(params) if p.kind is p.VAR_KEYWORD), len(params)
        )
        params.insert(at, parameter)
        # read by inspect.signature and the docs; not declared on a wrapper
        cast("Any", wrapper).__signature__ = signature.replace(parameters=params)
        return wrapper

    return decorate
