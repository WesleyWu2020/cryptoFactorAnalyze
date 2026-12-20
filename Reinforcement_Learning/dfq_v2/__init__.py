"""DFQ v2: incremental-reward, anchored-weight, budget-aware factor search.

This package is a *separate* research entry point. It never imports a mutable
copy of the v1 training loop: it reuses ``grammar``/``market``/``ppo``/``pool``
unchanged and adds, in its own modules, the four registered ablations

``weight_mode``      ``refit_all`` (v1) vs ``anchor_fit`` / ``anchor_scale``
``reward_mode``      ``level`` (v1) vs ``delta`` / ``delta_relu``
``window_copies``    ``10`` (v1) vs ``1``
``completion_mask``  ``False`` (v1) vs ``True``

Nothing here is on the frozen v1 code path: the v1 artifact fingerprints in
``Reinforcement_Learning/*.py``, ``dfq_2026/*.py``, ``factor_common/*`` and
``data/crypto_quant/*`` are untouched, so archived runs keep their receipts.
"""
