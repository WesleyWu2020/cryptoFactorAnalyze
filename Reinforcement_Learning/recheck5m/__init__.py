"""Recheck of the registered 5m "sell pressure then recovery" candidate.

This package re-verifies exactly one already-registered candidate against the
same baseline that produced it. It does not search, retrain or re-register the
PPO policy, and it never builds the 2026 test stage. Every return stops at
2024-12-31; 2025 and 2026 stay sealed.

Layout
------
``common``     paths, digests, strict-JSON writing
``data5m``     the 5m store -> per (symbol, UTC day) statistics + audit columns
``signal``     the registered candidate, explicit masks, and the 90/10 blend
``evaluate``   four-fold full-cost ledgers, three reconciliations, paired power
``audit``      coverage denominators, placeholder-bar location, vintage receipt
``verify``     static look-ahead scan + dynamic cutoff on the 5m signal itself
"""
