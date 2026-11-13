# Histogram API: functions, objects, proxies, accessors

Design note on whether `binstats` should offer a method-based API
(`h.quantile("yoy", by="date")`) next to, or in place of, the function API
(`binstats.quantile(h, "yoy", by="date")`). The package and its conventions are
described in [histogram.md](histogram.md).

Versions checked (`.venv`): pandas 2.3.3, Polars 2.0.0, Narwhals 2.26.0, PySpark 4.2.0,
Kedro 1.7.0. `wrapt` is not installed in `.venv`; see §3.1 for how its
behaviour was established.

## 1. Current state: functions on plain frames

- A histogram is a plain native frame (pandas, Polars `DataFrame` / `LazyFrame`,
  PySpark). Axes and measures are recognised from column names
  (`axes.axes(columns)`, `axes.measures(columns)`); `binstats.schema(h)` returns them as
  a frozen `Schema` value (axes with kind and columns, measures with how they combine),
  from names and dtypes only, no edges.
- Every public function takes the frame as its first argument `h`. Operations,
  representations and the `@native` measures work on the input engine through
  `_native.native` (`nw.narwhalify`); every result is returned in the input's library
  and mode by `_native.output`.

Why plain frames:

| Constraint | Consequence for the API |
|---|---|
| Three engines, one implementation (Narwhals) | The input type is the engine's own; no project type has to be accepted by Narwhals. |
| Datasets (a Kedro-style dataset layer) | `ParquetDataset` loads a Polars `LazyFrame`, `SparkDataset` a Spark frame, `MemoryDataset(load_as="pandas")` collects to pandas. Every load returns a native frame; no wrapping step exists or is needed. |
| Kedro nodes | A node is a library function; inputs and outputs are native frames. Intermediates not in the catalog go through Kedro's default `MemoryDataset`, whose copy mode is inferred from the type (§3.6). |
| a `to_pandas` helper | Dispatches by `isinstance(frame, pd.DataFrame)` and `hasattr` probes (`toPandas`, `collect` + `explain`, `df`). |
| Tests | Every operation is parametrised over the engines with plain frames (`tests/binstats/test_binstats*.py`). |
| `binstats.prep_*_plot` | Takes the histogram frame directly. |
| Spark memory on a cluster | Nothing may trigger a computation implicitly (schema resolution aside). |

Chaining is already available without new code through each engine's `pipe`:

```python
h.pipe(binstats.project, "date", "yoy").pipe(binstats.quantile, "yoy", by="date")
```

`pipe` exists on pandas and Polars (eager and lazy) frames and on Narwhals frames; PySpark
has `DataFrame.transform(func, *args, **kwargs)`.

## 2. Option A: a `Histogram` class holding the frame

A value object with the native frame in a slot, explicit metadata, and one method per
function.

```python
@dataclass(frozen=True, slots=True)
class Histogram:
    frame: Any                       # native frame of any engine
    axes: dict[str, list[str]]       # from the schema: interval, time, category
    measures: tuple[str, ...]

    @classmethod
    def of(cls, frame, *, check=False):
        cols = nw.from_native(frame).collect_schema().names()
        if check:
            binstats.check(frame)   # one aggregation; a Spark job on Spark
        return cls(frame, binstats.axes(cols), tuple(binstats.measures(cols)))

    def project(self, *keep):        # an operation: returns a Histogram
        return Histogram.of(binstats.project(self.frame, *keep))

    def quantile(self, axis, q=0.5, *, by=None, **kw):   # a measure: returns a frame
        return binstats.quantile(self.frame, axis, q, by=by, **kw)
```

- **Metadata.** Axis names and kinds and the measures come from the schema
  (`collect_schema`, no data read for `scan_parquet`; a schema resolution on a lazy query).
  Grid edges are data: on a `LazyFrame` or Spark frame they cost a scan (`unique` of
  every `<x>_lo`), so they must be computed on request, not at construction.
  `binstats.check` is one aggregation and on Spark one job; "validated once" is
  affordable on load from Parquet, not on every derived histogram.
- **Engines.** Unchanged: the frame stays native; the methods call the functions.
- **Chaining.** `h.project(...).rebin(...).quantile(...)`; operations re-wrap, so the
  object is not lost. Frame methods are not available: `h.frame.filter(...)`, then
  `Histogram.of(...)` again.
- **Boundaries.** Datasets, Kedro nodes, `to_pandas`, the charts and the tests take native
  frames: either every boundary unwraps (`h.frame`), or every one of them is taught the
  class. Kedro's default `MemoryDataset` deep-copies an unknown type
  (§3.6); the class needs `__copy__` / `__deepcopy__` returning a new wrapper around the
  same frame (a Spark frame cannot be deep-copied).
- **Precedent.** Narwhals' own `nw.DataFrame` is this pattern (`from_native`,
  `to_native`).
- **Cost.** About 60 public names; each method duplicates a signature and must be kept
  in step with its function (testable: §6).

## 3. Option B: a `wrapt.ObjectProxy` subclass

```python
class Histogram(wrapt.BaseObjectProxy):        # ObjectProxy in wrapt < 2.0
    def __init__(self, frame):
        super().__init__(frame)
        self._self_axes = binstats.axes(nw.from_native(frame).collect_schema().names())

    def hquantile(self, axis, q=0.5, *, by=None, **kw):
        return binstats.quantile(self.__wrapped__, axis, q, by=by, **kw)

h = Histogram(pl.scan_parquet(path))
h.hquantile("yoy", by="date")   # histogram method
h.collect_schema()              # forwarded to the LazyFrame
```

### 3.1 How the findings were obtained

- From the wrapt documentation (*Proxies and Wrappers*) and its source
  (`src/wrapt/wrappers.py`, branch `develop`).
- `wrapt` is not installed in `.venv` and was not installed. The experiments used a
  stand-in class with the same mechanics as the pure-Python `ObjectProxy`: `__class__`
  as a property returning the wrapped object's class, `__getattr__` falling through to
  the wrapped object, `__setattr__` forwarding everything except `_self_*`, explicit
  forwarding dunders, and `__copy__`, `__deepcopy__`, `__reduce__` raising
  `NotImplementedError` as in wrapt. Results that depend only on these mechanics
  (isinstance, Narwhals, pandas, Polars, Spark, Kedro, datasets) carry over; timings do
  not (wrapt's C extension forwards in C).

### 3.2 Identity and type checks

| Check | Result |
|---|---|
| `isinstance(h, pl.LazyFrame)` (etc.) | `True`: `proxy.__class__` returns the wrapped class (documented, *Type Comparison*). |
| `type(h)` | the proxy class; `type(h) is pl.LazyFrame` is `False`. |
| `h.__class__ = ...` | assigns on the wrapped object (source). |
| `__module__`, `__doc__` | delegate to the wrapped object; `__doc__` can be overridden by a property, `__module__` cannot (documented). |
| pandas ABC checks (`ABCDataFrame`, via the `_typ` attribute) | pass, through forwarding. |

Code that dispatches on `type(x)` or `type(x).__name__` sees the proxy class. One such
place is in the stack: Kedro's copy-mode inference (§3.6).

### 3.3 Operators and dunder methods

- `BaseObjectProxy` forwards comparison, arithmetic (including reflected and in-place),
  `__len__`, `__contains__`, `__getitem__`, `__setitem__`, `__delitem__`, `__bool__`,
  `__hash__`, `__str__`, `__repr__`, `__format__`, `__enter__` / `__exit__`. Operands that
  are proxies are unwrapped (`_unwrap_operand`).
- Not forwarded by default: `__call__`, descriptor and iterator protocols (`__iter__` only
  on `ObjectProxy`, which the documentation calls a bug kept for compatibility).
  `AutoObjectProxy` adds them by creating a class per instance (higher memory).
- Results are the wrapped object's results: `h + 1`, `h == x`, `h[cols]` return raw frames
  or series.
- `len(h)` on a `LazyFrame` raises as on the frame itself.
- In-place operators apply the wrapped object's `__iadd__` etc. and return the proxy;
  without them, a new proxy around the result is returned (source).

### 3.4 Methods that return a new frame

Forwarded methods return what the frame returns, i.e. a raw frame; the proxy and its
metadata are lost after the first frame method.

| Call | Returns |
|---|---|
| `h.filter(...)`, `h.head(2)`, `h.loc[...]`, `h.collect()` | raw frame |
| `pd.concat([h, h])`, `pl.concat([h, h])`, `pdf.merge(h)`, `sdf.join(h)` | raw frame (proxies accepted as inputs) |
| `binstats.project(h, ...)` | raw frame (Narwhals unwraps on output) |

Name collisions are a correctness risk, not only a usability one. A proxy method named
like a frame method (`quantile`, `mean`, `std`, `mode`, `count`, `sum`, `describe`,
`select`, `filter`, `hist`) shadows the frame method while the proxy is held, and the
frame method silently takes over once the proxy is lost. Observed:
`h.head(2).quantile("yoy")` raises a `UFuncTypeError` on pandas, a
`ColumnNotFoundError` on Polars, and on a `LazyFrame` returns a new `LazyFrame` from
Polars' own `LazyFrame.quantile`, with no error until it is collected. Proxy methods
would therefore need non-colliding names (`hquantile`), which removes most of the
readability gain.

Options to re-wrap:

| Option | Mechanism | Problem |
|---|---|---|
| explicit | `Histogram(h.filter(...))` | verbose; the user must know which results are still histograms |
| per-method overrides | define `filter`, `head`, `sort`, ... on the proxy, each re-wrapping | a list to maintain per engine (method names differ: `filter`/`where`/`loc`) |
| generic | `__getattr__` wraps callables so that a result of a frame type is re-wrapped | wrong whenever the result is a frame that is not a histogram (`select("count")`, `with_columns`, `group_by().agg()`), with stale metadata; a closure per attribute access |
| operations only | histogram operations re-wrap, frame methods do not | the proxy behaves like Option A with forwarding added; forwarding then only saves writing `.frame` |

### 3.5 Lazy Polars, Spark, Narwhals

- `nw.from_native(h)` accepts the proxy on all three engines (Narwhals detects by
  `isinstance`) and returns `nw.DataFrame` (pandas, Polars eager) or `nw.LazyFrame`
  (Polars lazy, PySpark). `nw.to_native` of an unchanged Narwhals frame returns the
  proxy itself; any Narwhals operation returns a raw native frame.
- All package functions tried (`project`, `quantile`) run on a proxy of each engine and
  return raw frames.
- Lazy frames: forwarding never triggers execution by itself, but any attribute that
  resolves the schema does so through the proxy as on the frame (`h.columns` on a
  `LazyFrame` emits Polars' `PerformanceWarning`). Metadata held by the proxy must come
  from `collect_schema()`; edges need a scan (as in Option A).
- Spark: `sdf.join(h)`, `h.filter(...)`, `h.write` (a `DataFrameWriter`),
  `spark.createDataFrame(Histogram(pdf))` work and return raw objects.

### 3.6 Datasets, Kedro, `to_pandas`

| Path | Behaviour with a proxy |
|---|---|
| `to_pandas(h)` | works on all engines (`isinstance` and `hasattr` both pass); returns raw pandas |
| `ParquetDataset.save` → `_write_parquet` | `nw.from_native(h)` accepts the proxy |
| `SparkDataset.save` | `h.write` is forwarded |
| `PandasDataset.save`, `MemoryDataset(load_as="pandas")` | through `to_pandas`: the proxy is dropped |
| `MemoryDataset(load_as="polars-lazy")` | converts to a Polars `LazyFrame`: the proxy is dropped |
| every `load` | returns a raw frame; wrapping is a separate step at every reader |
| Kedro default `MemoryDataset` (uncatalogued intermediates) | `_infer_copy_mode`: `isinstance(data, pd.DataFrame)` → `"copy"`, so a pandas proxy is replaced by `data.copy()`, a raw frame; otherwise `type(data).__name__ == "DataFrame"` → `"assign"`, else `"deepcopy"`. A proxy of Polars, a `LazyFrame`, or Spark has type name `Histogram` and is deep-copied: `NotImplementedError: object proxy must define __deepcopy__()`, wrapped in a `DatasetError` (observed). |
| `RunHook.after_node_run` (`isinstance(data, sparkDF)`, then `.cache()`) | passes; `cache()` is forwarded |

### 3.7 Pickling and copying

- `ObjectProxy.__reduce__`, `__copy__` and `__deepcopy__` raise `NotImplementedError`
  (source). `pickle.dumps(h)`, `copy.copy(h)` and `copy.deepcopy(h)` fail (observed with
  the stand-in, all engines). Affected: Kedro `ParallelRunner`, multiprocessing, joblib,
  cloudpickle (Spark closures), Kedro's `"deepcopy"` copy mode.
- A subclass must define them, e.g.
  `__reduce_ex__ = lambda self, p: (type(self), (self.__wrapped__,))` and
  `__copy__ = lambda self: type(self)(self.__wrapped__)`. A Spark frame stays
  unpicklable regardless.
- `h.copy()` (pandas) is a forwarded method and returns a raw frame.

### 3.8 pandas internals and attribute writes

- pandas functions accept the proxy (`pd.concat`, `merge`, `np.asarray(h)`), since they
  check `isinstance` / ABCs and read attributes.
- `h.x = ...` sets the attribute on the wrapped frame (pandas warns on new attributes;
  `h.attrs` is the frame's). State of the proxy must use the `_self_` prefix.
- `__dict__` is the wrapped object's.

### 3.9 Overhead

- Stand-in (pure Python): attribute access 0.03 µs raw, 0.08 µs through the proxy;
  `binstats.quantile` on a 6-row pandas histogram 5.2 ms raw, 5.9 ms on the proxy (one
  run each). The functions cost milliseconds and the per-call overhead is fixed, so
  overhead is not a criterion. wrapt's C extension forwards in C; it was not timed.
- `AutoObjectProxy` / `LazyObjectProxy` create a class per instance (documented memory
  cost).

### 3.10 Further points

- Static type checkers see the proxy class, not the forwarded frame methods.
- A new runtime dependency where the package is deployed (wrapt is a C extension with a pure-Python
  fallback).
- Debugging: `repr(h)` is the frame's unless overridden; `type(h)` differs from what is
  printed.

## 4. Option C: registered accessors and namespaces

The histogram methods live under one attribute of the native frame, e.g. `histo`. The
frame stays the frame; nothing has to be wrapped or unwrapped.

```python
class HistogramNamespace:
    def __init__(self, frame):
        self._frame = frame

    def project(self, *keep):
        return binstats.project(self._frame, *keep)

    def quantile(self, axis, q=0.5, *, by=None, **kw):
        return binstats.quantile(self._frame, axis, q, by=by, **kw)

pd.api.extensions.register_dataframe_accessor("histo")(HistogramNamespace)
pl.api.register_dataframe_namespace("histo")(HistogramNamespace)
pl.api.register_lazyframe_namespace("histo")(HistogramNamespace)

h.histo.project("date", "yoy").histo.quantile("yoy", by="date")
```

| Engine | Registration API | Notes (observed) |
|---|---|---|
| pandas | `pd.api.extensions.register_dataframe_accessor(name)` | the accessor is cached per object; `hist` collides with `DataFrame.hist` (plotting): pandas warns and overrides, so another name is needed |
| Polars `DataFrame` / `LazyFrame` | `pl.api.register_dataframe_namespace`, `register_lazyframe_namespace` | a name that shadows a frame attribute is refused (`AttributeError: cannot override DataFrame.filter`); the lazy namespace keeps results lazy |
| PySpark `pyspark.sql.DataFrame` | none | `pyspark.pandas.extensions.register_dataframe_accessor` exists only for pandas-on-Spark frames. Assigning a property to `pyspark.sql.DataFrame` works (observed) but patches a third-party class globally; Spark Connect uses a separate class (`pyspark.sql.connect.dataframe.DataFrame`). |
| Narwhals | none | no public namespace registration; not needed, since the namespace calls the functions |

- Name collisions cannot occur: `h.histo.quantile` and `h.quantile` are distinct. Losing the
  namespace is impossible because nothing is wrapped: every frame of a registered engine
  has it.
- Datasets, Kedro, `to_pandas`, pickling, the charts and the tests are unaffected.
- No metadata is held: the namespace is constructed per frame (cached on pandas) and reads
  the schema when a function does. Explicit metadata would be a function
  (`binstats.describe(h)` exists, and the schema-only `binstats.schema(h)`).
- Registration is a global side effect at import; it should happen in one opt-in module.

## 5. Comparison

| Criterion | Functions (current) | A: `Histogram` class | B: wrapt proxy | C: accessors |
|---|---|---|---|---|
| Discoverability | `histogram.<Tab>`; one namespace | `h.<Tab>`: histogram methods only | `h.<Tab>`: frame and histogram methods mixed; collisions | `h.histo.<Tab>`: histogram methods only |
| Chaining | `pipe` / `transform` | yes, operations re-wrap | until the first frame method; then lost | yes, on pandas and Polars |
| Metadata (axes, kinds, measures, edges) | inferred per call from names | explicit, validated at construction | explicit in `_self_*`; stale or lost after frame methods | none held; a function on demand |
| Engines | all three | all three | all three (forwarding); type checks by `type()` fail | pandas, Polars eager and lazy; Spark only by monkeypatching |
| Lazy frames | unchanged | unchanged; edges need a scan | unchanged; edges need a scan | unchanged |
| Datasets / Kedro | native frames throughout | unwrap or teach every boundary; `__deepcopy__` needed | Kedro deep-copy fails for non-pandas; pandas proxies silently unwrapped; loads return raw frames | unchanged |
| Pickling | native | define `__copy__`/`__deepcopy__`/`__reduce__` (or a dataclass) | raises unless the subclass defines them | native |
| Maintenance | one implementation | about 60 methods mirroring functions | the same, plus re-wrap rules and dunder edge cases per engine | about 60 one-line methods mirroring functions |
| Risk | none new | low; boundary friction | high: silent fallback to the frame's own `quantile`/`mean`, type-name dispatch in libraries, new dependency | low; global registration, pandas `hist` name |

## 6. Recommendation

Do not adopt the wrapt proxy. Keep the functions as the single implementation and the
documented API; add accessors for pandas and Polars as an optional, thin layer.

Reasons:

- The proxy is lost after the first frame method, and a lost proxy falls back to the
  frame's own method of the same name without an error (observed on a `LazyFrame`).
  Avoiding this needs non-colliding method names, which cancels the benefit.
- It breaks in the existing stack: Kedro's copy-mode inference deep-copies proxies of
  Polars and Spark frames and fails; pandas proxies are silently replaced by raw copies;
  pickling fails unless overridden.
- Metadata in a proxy is only as good as the re-wrapping, which cannot be decided
  generically (a frame result is not necessarily a histogram).
- Accessors give method syntax and discoverability without wrapping, for the engines
  the products use after loading (Polars lazy from `ParquetDataset`, pandas after
  collecting), and leave datasets, Kedro, tests and pickling untouched.
- A `Histogram` class (Option A) is the sound choice if explicit, validated metadata
  becomes a requirement; it is not one now (axes and measures follow from column names,
  `check` and `describe` exist). The class would remain a boundary type for which every
  dataset and node must decide wrap or unwrap.

Migration path (each step optional and independent):

1. Use `pipe` for chaining where it reads better; no code change.
2. Add `binstats/accessor.py`: one `HistogramNamespace` class, one explicit
   method per public function that takes `h` first, each a one-line call of the function
   with `functools.wraps` for the docstring. Register it for pandas `DataFrame`, Polars
   `DataFrame` and `LazyFrame` under a name that collides with nothing (`histo`, not
   `hist`). Importing the module is the opt-in; `binstats/__init__.py` does not import it.
3. A test checks that every method's signature equals its function's without `h`
   (`inspect.signature`) and that every public function taking `h` has a method, so the
   two cannot drift; and runs a few methods on pandas, Polars eager and lazy.
4. Spark stays on the functions (or `transform` / nesting); no class patching.
5. Library code, scripts, Kedro nodes and tests keep calling `binstats.<name>`
   (module-qualified, as the project convention requires); the accessor is for notebooks
   and `analysis/`.
6. Revisit Option A only if explicit metadata is needed (e.g. grid edges carried with the
   histogram); start from the schema value object `binstats.schema(h)` (exists: axes,
   kinds, measures; no edges yet) rather than a frame wrapper, so that the frames stay
   native.

## 7. References

- wrapt, *Proxies and Wrappers*: <https://wrapt.readthedocs.io/en/latest/wrappers.html>
- wrapt source, `ObjectProxy`: <https://github.com/GrahamDumpleton/wrapt/blob/develop/src/wrapt/wrappers.py>
- pandas, *Extending pandas*: <https://pandas.pydata.org/docs/development/extending.html>
- pandas, `register_dataframe_accessor`: <https://pandas.pydata.org/docs/reference/api/pandas.api.extensions.register_dataframe_accessor.html>
- Polars, *Extending the API* (`register_dataframe_namespace`, `register_lazyframe_namespace`): <https://docs.pola.rs/api/python/stable/reference/api.html>
- pandas API on Spark, extensions: <https://spark.apache.org/docs/latest/api/python/reference/pyspark.pandas/extensions.html>
- PySpark, `DataFrame.transform`: <https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.transform.html>
- Narwhals, `from_native`: <https://narwhals-dev.github.io/narwhals/api-reference/narwhals/#narwhals.from_native>
- Kedro, `MemoryDataset` (`copy_mode`): <https://docs.kedro.org/en/stable/api/io/kedro.io.MemoryDataset.html>
