"""Round 2 of the candidate-space study: corrections computed from archived ledgers only.

This package never reads a market label. Every number it produces comes from the
CSV ledgers written by ``candspace_2026_12_10`` in the previous round, so the
whole of it runs without spending a single ``label_look``.

What it fixes
-------------
1. The previous reality check was fed each candidate's *account return* while the
   primary comparison is ``candidate - base``. It also resampled rows of one
   concatenated frame, so blocks crossed the four fold seams and the real gaps
   between folds were compressed away.
2. ``mechanism_contrast`` picked the control with ``mean_bp or 1e9`` — an exact
   zero mean is falsy and became ``+inf`` — and compared each control on its own
   (different) date set, then treated the winner's ordinary paired interval as if
   the control had been fixed in advance.
3. The scorer audit drew its random baseline from the finite subset without
   stating the denominator, and never verified that the frozen Top-K only
   contains eligible candidates.

Nothing here overwrites a previous artifact. Outputs go to
``Reinforcement_Learning/runs/candspace_fix_2026-12-10/``.
"""
