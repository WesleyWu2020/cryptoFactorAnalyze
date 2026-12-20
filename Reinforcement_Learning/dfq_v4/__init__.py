"""DFQ v4 round: paired fold ledgers, reward-mask repair, label negative control.

Nothing in v1/v2/v3 is written. Every artefact of this round lands under
``runs/dfq_v4_2026-12-09`` or ``audits/dfq_v4_2026-12-09``. The 2026 window is
never constructed: no code path here builds a ``Stage`` named ``test``.
"""
from __future__ import annotations

import hashlib as _hashlib

#: ``runner.digest`` calls ``hashlib.file_digest``, which exists from CPython 3.11.
#: The repository venv is 3.14 and has it; this session's analysis interpreter is
#: 3.10. Rather than touch the frozen runner, provide the missing function with the
#: same signature and semantics when it is absent.
if not hasattr(_hashlib, "file_digest"):  # pragma: no cover - interpreter shim
    def _file_digest(fileobj, digest_name="sha256", /, *, _bufsize=1 << 18):
        digest = _hashlib.new(digest_name)
        for chunk in iter(lambda: fileobj.read(_bufsize), b""):
            digest.update(chunk)
        return digest

    _hashlib.file_digest = _file_digest  # type: ignore[attr-defined]

ROUND = "dfq_v4_2026-12-09"
SOURCE_FROZEN = "Reinforcement_Learning/runs/dfq_v3_2026-12-09"

__all__ = ["ROUND", "SOURCE_FROZEN"]
