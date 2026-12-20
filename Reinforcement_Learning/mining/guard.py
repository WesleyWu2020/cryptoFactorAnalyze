"""2026 seal: refuse any evaluation window that reaches past 2025-12-31.

The 2026 stages of ``runs/dfq_2026_four_stage`` are registered but sealed for
this task. Reading them would turn a mining/verification study into an
out-of-sample contamination event, so the guard is enforced at the two places
where a window can enter the code base:

* ``factor_common.data_provider.DataProvider(as_of=...)`` — the point-in-time
  cutoff; and
* ``Reinforcement_Learning.market.Stage(path, config, name, cutoff=...)`` — the
  maturity of a stage defined by its config.

``sealed_guard()`` installs both checks for the duration of a ``with`` block
and restores the original callables afterwards. Nothing outside the guard is
changed, so historical replays keep their exact behaviour.
"""
from __future__ import annotations

import functools
from contextlib import contextmanager

import pandas as pd

SEALED_END = pd.Timestamp("2025-12-31")
_depth = 0
_originals: dict = {}


class SealedDataError(RuntimeError):
    """Raised when a 2026 (or later) window is requested."""


def _naive_utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def assert_unsealed(value, what: str = "maturity") -> None:
    """Raise :class:`SealedDataError` when ``value`` is after the sealed end."""
    if value is None:
        return
    stamp = _naive_utc(value)
    if stamp.normalize() > SEALED_END:
        raise SealedDataError(
            f"{what}={stamp.date().isoformat()} exceeds the sealed window end "
            f"{SEALED_END.date().isoformat()}; 2026 data is sealed for this task")


def _guarded_data_provider(original):
    @functools.wraps(original)
    def wrapper(self, path, *args, **kwargs):
        assert_unsealed(kwargs.get("as_of"), "DataProvider.as_of")
        return original(self, path, *args, **kwargs)

    wrapper._sealed_guard = True
    return wrapper


def _guarded_stage(original):
    @functools.wraps(original)
    def wrapper(self, path, config, name, *args, **kwargs):
        window = config.get("stages", {}).get(name)
        if window is None:
            raise SealedDataError(f"stage {name!r} is not registered in the config")
        assert_unsealed(window[1], f"Stage[{name}].maturity")
        assert_unsealed(kwargs.get("cutoff"), f"Stage[{name}].cutoff")
        return original(self, path, config, name, *args, **kwargs)

    wrapper._sealed_guard = True
    return wrapper


@contextmanager
def sealed_guard():
    """Install the 2026 seal on DataProvider and Stage for the block's duration."""
    from factor_common.data_provider import DataProvider
    from Reinforcement_Learning.market import Stage

    global _depth, _originals
    if _depth == 0:
        _originals = {"DataProvider": DataProvider.__init__, "Stage": Stage.__init__}
        DataProvider.__init__ = _guarded_data_provider(DataProvider.__init__)
        Stage.__init__ = _guarded_stage(Stage.__init__)
    _depth += 1
    try:
        yield
    finally:
        _depth -= 1
        if _depth == 0:
            DataProvider.__init__ = _originals["DataProvider"]
            Stage.__init__ = _originals["Stage"]
            _originals = {}
