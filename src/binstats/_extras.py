"""The optional dependencies: a missing one is named with the extra that installs it."""

from importlib.util import find_spec


def require(extra: str, *modules: str) -> None:
    """Raise ``ModuleNotFoundError`` naming the extra, if one of `modules` is not installed."""
    missing = [m for m in modules if find_spec(m) is None]
    if missing:
        names = " and ".join(missing)
        msg = f'{names} not installed: pip install "binstats[{extra}]"'
        raise ModuleNotFoundError(msg, name=missing[0])
