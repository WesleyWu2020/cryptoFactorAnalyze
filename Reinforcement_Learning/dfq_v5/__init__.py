"""DFQ v5: baseline-weight measurement repair (Block 0).

Read-only with respect to every earlier round: the frozen v3 pools are read, the
v4 ledger semantics are reused, and nothing in ``factor_common`` or ``dfq_v1..v4``
is written. 2026 is not read.
"""
from . import baseline, common, permute, prereg, replay, verify  # noqa: F401

__all__ = ["baseline", "common", "permute", "prereg", "replay", "verify"]
