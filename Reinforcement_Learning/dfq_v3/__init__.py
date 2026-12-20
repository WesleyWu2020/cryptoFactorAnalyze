"""DFQ v3: residual incremental reward, 2024-only replay and pre-registered tests.

Independent entry point (``python -m Reinforcement_Learning.dfq_v3``). Nothing in
this package writes into a v1 or v2 run directory; every artefact lands under an
explicitly passed ``--run``/``--out`` path.
"""
from __future__ import annotations

__all__ = ["reward", "pool3", "run3", "anchor_replay", "env3"]
