"""Delisting / forced-settlement registry — a side table over immutable klines.

This module never rewrites price rows.  ``klines_daily`` keeps the raw
provider rows (including the zero-volume placeholder bars that Binance keeps
emitting after a contract is delisted).  Instead a small, auditable JSON
manifest records, per symbol, the last genuinely traded day, the price used
for the forced settlement, the effective date and the provenance of that
price.

Conventions
-----------
``last_valid_date``
    Last UTC day with a real trade (``volume > 0`` and ``open > 0``).
``effective_date``
    First UTC day on which the instrument may neither be opened nor held.
    Always ``last_valid_date + 1 day``.
``settlement_price_basis``
    ``"exchange_settlement"`` when an exchange-published settlement price is
    available, otherwise ``"last_close_proxy"``.  A proxy is *never* reported
    as an exchange settlement price.
``decision_cutoff``
    Point-in-time boundary of the delisting decision.  Every field that
    affects money (``last_valid_date``, ``settlement_price``,
    ``effective_date``) must be reproducible from rows ``<= decision_cutoff``
    alone.  Placeholder rows *after* the cutoff are recorded only as
    independent corroboration and are flagged ``used_for_pricing: false``.

The manifest is a plain JSON file so that it can be fingerprinted, diffed and
reviewed without opening the HDF5 store.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

from .universe import HISTORICAL_CONTRACT_END_DATES

SCHEMA_VERSION = 1
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "delistings.json"
DEFAULT_DATABASE = Path(__file__).resolve().parents[1] / "crypto_quant.h5"

BEHAVIOUR_EXCHANGE = "exchange_settlement"
BEHAVIOUR_PROXY = "last_close_proxy"
SUPPORTED_BASIS = (BEHAVIOUR_EXCHANGE, BEHAVIOUR_PROXY)

#: Declared corporate actions.  A declaration is externally known information
#: (exchange delisting notice); the kline evidence is verification only.
DECLARATIONS: tuple[dict, ...] = (
    {
        "symbol": "FTMUSDT",
        "settlement_price": 0.7702,
        "settlement_price_basis": BEHAVIOUR_PROXY,
        "effective_date": "2025-01-07",
        "source": "binance_futures_delisting_notice",
        "reason": "contract_delisted",
    },
    {
        "symbol": "EOSUSDT",
        "settlement_price_basis": BEHAVIOUR_PROXY,
        "effective_date": (HISTORICAL_CONTRACT_END_DATES["EOSUSDT"] + pd.Timedelta(days=1))
        .date().isoformat(),
        "source": "universe.HISTORICAL_CONTRACT_END_DATES",
        "reason": "contract_delisted",
    },
    {
        # Polygon (MATIC) -> Polygon (POL) migration. Binance stopped new MATICUSDT
        # USDⓈ-M positions at 2024-09-04 08:30 UTC and auto-settled the contract the
        # same day; the store corroborates it with a half-length final session on
        # 2024-09-04 (53.6M vs ~110M on the two prior days) followed by flat
        # zero-volume placeholder rows from 2024-09-05.
        # Source: https://www.binance.com/en/support/announcement/detail/6a6de383727f4659a3050f7982e1620f
        # The settlement price stays a last-close proxy, exactly like the other two
        # records: settlement_price_is_exchange_published is recorded as false.
        "symbol": "MATICUSDT",
        "settlement_price_basis": BEHAVIOUR_PROXY,
        "effective_date": "2024-09-05",
        "source": "binance_announcement_6a6de383727f4659a3050f7982e1620f",
        "reason": "contract_migrated_to_pol",
    },
)


class DelistingError(ValueError):
    """Raised when the registry cannot be verified against the kline store."""


def _iso(day) -> str:
    return pd.Timestamp(day).date().isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Delisting:
    """One forced-settlement record."""

    symbol: str
    last_valid_date: str
    last_valid_open: float
    last_valid_close: float
    last_valid_volume: float
    settlement_price: float
    settlement_price_basis: str
    effective_date: str
    decision_cutoff: str
    source: str
    reason: str
    placeholder_rows_after: int = 0
    placeholder_first_date: str | None = None
    placeholder_last_date: str | None = None
    placeholder_ohlc_unique: tuple = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.settlement_price_basis not in SUPPORTED_BASIS:
            raise DelistingError(f"unsupported settlement basis: {self.settlement_price_basis!r}")
        if not (isinstance(self.settlement_price, float)
                and math.isfinite(self.settlement_price) and self.settlement_price > 0):
            raise DelistingError(f"{self.symbol}: settlement price must be a positive float")
        if self.decision_cutoff != self.last_valid_date:
            raise DelistingError(
                f"{self.symbol}: decision cutoff must equal the last valid trading day")
        expected = (pd.Timestamp(self.last_valid_date) + pd.Timedelta(days=1)).date().isoformat()
        if self.effective_date != expected:
            raise DelistingError(
                f"{self.symbol}: effective date {self.effective_date} != {expected}")

    @property
    def is_proxy(self) -> bool:
        return self.settlement_price_basis == BEHAVIOUR_PROXY

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["placeholder_ohlc_unique"] = list(self.placeholder_ohlc_unique)
        payload["settlement_price_is_exchange_published"] = not self.is_proxy
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping) -> "Delisting":
        data = dict(payload)
        data.pop("settlement_price_is_exchange_published", None)
        data["placeholder_ohlc_unique"] = tuple(data.get("placeholder_ohlc_unique") or ())
        return cls(**data)


def _symbol_klines(klines: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if symbol not in set(klines["symbol"]):
        raise DelistingError(f"{symbol}: not present in klines_daily")
    frame = klines.loc[klines["symbol"] == symbol].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    return frame.set_index("date").sort_index()


def _real_rows(frame: pd.DataFrame) -> pd.DataFrame:
    inputs = frame[["volume", "open", "close"]]
    traded = (inputs.gt(0) & inputs.lt(float("inf"))).all(axis=1)
    return frame.loc[traded]


def _placeholder_rows(frame: pd.DataFrame, after: pd.Timestamp) -> pd.DataFrame:
    tail = frame.loc[frame.index > after]
    if tail.empty:
        return tail
    flat = tail[["open", "high", "low", "close"]].nunique(axis=1).eq(1)
    zero_volume = tail["volume"].fillna(0).eq(0)
    return tail.loc[flat & zero_volume]


def build_record(declaration: Mapping, frame: pd.DataFrame) -> tuple[Delisting, dict]:
    """Verify one declaration against the raw kline series (read-only)."""
    cutoff = pd.Timestamp(declaration["effective_date"]) - pd.Timedelta(days=1)
    real = _real_rows(frame.loc[:cutoff])
    boundary = real.loc[real.index == cutoff]
    if len(boundary) != 1:
        raise DelistingError(f"{declaration['symbol']}: need one real kline at declared cutoff {_iso(cutoff)}")
    last = boundary.iloc[0]
    price = declaration.get("settlement_price")
    if price is None and declaration["settlement_price_basis"] == BEHAVIOUR_PROXY:
        price = last["close"]
    if price is None:
        raise DelistingError(f"{declaration['symbol']}: exchange settlement price missing")
    placeholder = _placeholder_rows(frame, cutoff)
    ohlc = tuple(sorted({round(float(v), 12) for v in
                         placeholder[["open", "close"]].to_numpy().ravel()})) if len(placeholder) else ()
    record = Delisting(
        symbol=declaration["symbol"],
        last_valid_date=_iso(cutoff),
        last_valid_open=float(last["open"]),
        last_valid_close=float(last["close"]),
        last_valid_volume=float(last["volume"]),
        settlement_price=float(price),
        settlement_price_basis=declaration["settlement_price_basis"],
        effective_date=declaration["effective_date"],
        decision_cutoff=_iso(cutoff),
        source=declaration["source"],
        reason=declaration["reason"],
        placeholder_rows_after=int(len(placeholder)),
        placeholder_first_date=_iso(placeholder.index[0]) if len(placeholder) else None,
        placeholder_last_date=_iso(placeholder.index[-1]) if len(placeholder) else None,
        placeholder_ohlc_unique=ohlc,
    )
    if record.settlement_price_basis == BEHAVIOUR_PROXY:
        if abs(record.settlement_price - record.last_valid_close) > 1e-12:
            raise DelistingError(
                f"{record.symbol}: last-close proxy must equal the final traded close "
                f"({record.last_valid_close}) not {record.settlement_price}")
    evidence = {
        "symbol": record.symbol,
        "traded_rows": int(len(real)),
        "traded_first_date": _iso(real.index[0]),
        "traded_last_date": _iso(real.index[-1]),
        "placeholder_rows_after_effective": int(len(placeholder)),
        "placeholder_ohlc_unique": list(ohlc),
        "used_for_pricing": False,
        "used_for_effective_date": False,
        "note": ("Placeholder bars only corroborate the delisting; the settlement price and "
                 "effective date are reproduced from data at or before the decision cutoff."),
    }
    return record, evidence


def pit_audit(frame: pd.DataFrame, record: Delisting) -> dict:
    """Prove the money-bearing fields do not depend on post-cutoff rows.

    Recompute ``last_valid_date`` / settlement price from a series truncated at
    the decision cutoff and compare with the registered values.
    """
    cutoff = pd.Timestamp(record.decision_cutoff)
    truncated = frame.loc[:cutoff]
    real = _real_rows(truncated)
    if real.empty:
        raise DelistingError(f"{record.symbol}: no traded rows at or before the cutoff")
    implied_date = _iso(real.index[-1])
    implied_close = float(truncated.loc[real.index[-1], "close"])
    implied_effective = (pd.Timestamp(implied_date) + pd.Timedelta(days=1)).date().isoformat()
    implied_price = implied_close if record.is_proxy else None
    checks = {
        "cutoff": record.decision_cutoff,
        "declared_last_valid_date": record.last_valid_date,
        "truncated_last_valid_date": implied_date,
        "last_valid_date_matches": implied_date == record.last_valid_date,
        "truncated_last_close": implied_close,
        "settlement_price_matches_truncated_close": (
            implied_price is None or abs(implied_price - record.settlement_price) <= 1e-12),
        "effective_date_matches": implied_effective == record.effective_date,
        "post_cutoff_rows_used": 0,
    }
    if not (checks["last_valid_date_matches"] and checks["settlement_price_matches_truncated_close"]
            and checks["effective_date_matches"]):
        raise DelistingError(f"{record.symbol}: point-in-time audit failed: {checks}")
    return checks


def build_manifest(database: Path = DEFAULT_DATABASE,
                   declarations: Iterable[Mapping] = DECLARATIONS) -> dict:
    """Read the store read-only and return a fresh manifest payload."""
    from .store import CryptoQuantStore

    store = CryptoQuantStore(Path(database))
    records, evidence = [], []
    rows = 0
    for declaration in declarations:
        symbol = declaration["symbol"]
        cutoff = _iso(pd.Timestamp(declaration["effective_date"]) - pd.Timedelta(days=1))
        klines = store.read("klines_daily", where=f"symbol == {symbol!r} & date <= '{cutoff}'")
        frame = _symbol_klines(klines, symbol)
        rows += len(frame)
        record, proof = build_record(declaration, frame)
        proof["pit"] = pit_audit(frame, record)
        records.append(record.to_dict())
        evidence.append(proof)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "database": str(Path(database)),
        "database_sha256": file_sha256(Path(database)),
        "klines_rows": rows,
        "rule": {
            "last_valid_date": "declared effective_date less one UTC day, verified against a real kline",
            "read_scope": "each declared symbol, through its decision cutoff inclusive",
            "effective_date": "last_valid_date + 1 UTC day",
            "no_open_or_hold": "weight forced to 0 on and after effective_date",
            "settlement_booking": ("forced settlement is booked on the last boundary with a real, "
                                   "non-placeholder open, at the settlement price"),
            "price_priority": ["exchange_settlement", "last_close_proxy"],
        },
        "records": records,
        "evidence": evidence,
    }
    payload["content_sha256"] = _sha256_bytes(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())
    return payload


def write_manifest(path: Path = DEFAULT_MANIFEST, **kwargs) -> dict:
    payload = build_manifest(**kwargs)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise DelistingError(f"unexpected manifest schema: {raw.get('schema_version')!r}")
    registry = {item["symbol"]: Delisting.from_dict(item) for item in raw["records"]}
    for symbol, record in registry.items():
        if record.symbol != symbol:
            raise DelistingError(f"registry key mismatch: {symbol} != {record.symbol}")
    return registry


def verify_manifest(path: Path = DEFAULT_MANIFEST, database: Path = DEFAULT_DATABASE) -> dict:
    """Rebuild from the store and compare with the committed manifest."""
    committed = json.loads(Path(path).read_text(encoding="utf-8"))
    fresh = build_manifest(database)
    if committed["records"] != fresh["records"]:
        raise DelistingError("manifest records differ from a fresh rebuild of the store")
    if committed.get("content_sha256") != fresh["content_sha256"]:
        raise DelistingError("manifest content fingerprint differs from a fresh rebuild")
    return {"records": len(fresh["records"]), "content_sha256": fresh["content_sha256"],
            "database_sha256": fresh["database_sha256"], "matches_rebuild": True}


def settlement_panel(index: pd.DatetimeIndex, columns: Iterable[str],
                     registry: Mapping[str, Delisting]) -> pd.DataFrame:
    """Terminal-price panel consumed by ``run_target_backtest(settlement_prices=...)``.

    The price is stamped on ``last_valid_date`` — the last boundary whose open
    is a real, non-placeholder quote — so the forced settlement never needs a
    price from a placeholder bar.  Every other cell stays NaN.
    """
    panel = pd.DataFrame(float("nan"), index=pd.DatetimeIndex(index), columns=list(columns))
    for symbol, record in registry.items():
        if symbol not in panel.columns:
            continue
        stamp = pd.Timestamp(record.last_valid_date)
        if stamp in panel.index:
            panel.loc[stamp, symbol] = record.settlement_price
    return panel


def frozen_symbols(registry: Mapping[str, Delisting]) -> dict:
    """``symbol -> effective_date`` for the execution adapter."""
    return {symbol: record.effective_date for symbol, record in registry.items()}


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage the crypto delisting registry")
    parser.add_argument("action", choices=["build", "verify", "show"])
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    if args.action == "build":
        payload = write_manifest(args.manifest, database=args.database)
        print(json.dumps({"records": len(payload["records"]),
                          "content_sha256": payload["content_sha256"]}, indent=2))
    elif args.action == "verify":
        print(json.dumps(verify_manifest(args.manifest, args.database), indent=2))
    else:
        print(Path(args.manifest).read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "DECLARATIONS", "DEFAULT_DATABASE", "DEFAULT_MANIFEST", "Delisting", "DelistingError",
    "SCHEMA_VERSION", "build_manifest", "build_record", "frozen_symbols", "load_manifest",
    "pit_audit", "settlement_panel", "verify_manifest", "write_manifest",
]
