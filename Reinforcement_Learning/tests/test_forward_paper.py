from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.crypto_quant.schemas import TABLE_SPECS
from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.research.forward_paper import accounting
from Reinforcement_Learning.research.forward_paper.bundle import HERE, ROUTES, read_json, source_bundle
from Reinforcement_Learning.research.forward_paper.market_data import DAY, capture, pack, unpack
from Reinforcement_Learning.research.forward_paper.paper import (
    Book, certified_decision, check_authorization, decision_payload, signal, timetable, utc, warmup_scope,
)


def manifest_member(formula, weight):
    node = Grammar().parse_formula(formula)
    return {"formula": formula, "rpn": node.rpn(), "ast": node.record(), "weight": weight}


def paper_config():
    p = read_json(HERE / "protocol.json")
    p.update(observation_slots=2, liquidation_utc="2027-01-09T00:00:00Z",
             score_utc="2027-01-11T12:00:00Z", minimum_eligible_names=5)
    return p


def toy_routes(active=True):
    seeds = [41, 42, 43, 44, 45]
    a = {
        "route": "A", "grammar": {"max_tokens": 20, "window_copies": 10}, "seeds": seeds,
        "signal": {"new_mix": 0.1, "overlay_min_raw_union_names": 3},
        "initial_members": [manifest_member("Neg(close)", 1.0)], "max_lag_days": 0,
    }
    out = {"A": a}
    for route in ("C", "D"):
        out[route] = {
            **a, "route": route, "selected_subpools": [
                {"seed": seed, "new_members": [manifest_member("Neg(high)", 1.0)]
                 if active and (seed in (41, 45) if route == "C" else seed == 45) else []}
                for seed in seeds
            ],
        }
    return out


def market_rows(start, end):
    days = pd.date_range(start, end)
    keys = [f"COIN{i}USDT" for i in range(10)]
    bars, quality, events = [], [], []
    for d in days:
        for i, symbol in enumerate(keys):
            opening = 100 + i * 0.67 + (d.day - 1) * (i + 1) / 30
            close = 100 + i - 0.2 * d.day
            candle = {"date": d, "close_time": utc(d + DAY) - pd.Timedelta(milliseconds=1),
                      "open": opening, "close": close, "high": 140 - i, "low": min(opening, close) - 0.1,
                      "volume": 1000., "quote_volume": 100000., "trade_count": 25,
                      "taker_buy_base_volume": 500., "taker_buy_quote_volume": 50000.}
            bars.append({**candle, "symbol": symbol})
            quality.append({
                **candle, "decision_date": pd.Timestamp("2027-01-01"),
                "universe_effective_date": pd.Timestamp("2027-01-01"),
                "binance_symbol": symbol, "market_cap_rank": i + 1, "cmc_weight_at_decision": 0.1,
                "funding_rate_sum": 0.0001, "funding_rate_mean": 0.0001, "funding_rate_last": 0.0001,
                "funding_event_count": 1, "has_complete_kline": True, "has_complete_funding": True,
                "has_placeholder_kline": False, "funding_coverage_status": "complete", "funding_invalid_price_count": 0,
            })
            time = utc(d) + pd.Timedelta(hours=8)
            events.append({"funding_time": time, "symbol": symbol,
                           "funding_rate": 0.0001, "mark_price": opening + 1., "rate_type": "Regular"})
    memberships = [
        {"decision_date": pd.Timestamp("2027-01-01"), "effective_date": pd.Timestamp("2027-01-01"),
         "effective_end_date": pd.Timestamp("2027-02-01"), "binance_symbol": symbol, "cmc_id": i + 1,
         "cmc_symbol": f"COIN{i}", "market_cap_rank": i + 1, "cmc_weight": 0.1}
        for i, symbol in enumerate(keys)
    ]
    return {"klines_daily": pd.DataFrame(bars), "research_panel_daily": pd.DataFrame(quality),
            "universe_monthly": pd.DataFrame(memberships), "funding_events": pd.DataFrame(events)}


@pytest.fixture
def paper_market(tmp_path):
    path = tmp_path / "synthetic.h5"
    with pd.HDFStore(path, mode="w") as store:
        for key, frame in market_rows("2027-01-01", "2027-01-11").items():
            store.put(key, frame, format="table", data_columns=list(TABLE_SPECS[key].data_columns))
    return path


def clock_at(time):
    stamp = pd.Timestamp(time)
    return lambda: stamp


def test_frozen_checkpoint_provenance_and_actual_lags():
    p = read_json(HERE / "protocol.json")
    routes = source_bundle(p)
    assert [routes[r]["max_lag_days"] for r in ROUTES] == [59, 278, 279]
    assert [len(slot["new_members"]) for slot in routes["C"]["selected_subpools"]] == [6, 0, 0, 0, 10]
    assert [len(slot["new_members"]) for slot in routes["D"]["selected_subpools"]] == [8, 0, 0, 0, 36]
    scope = warmup_scope(p, routes)
    assert (scope["first"], scope["last"]) == ("2026-03-28", "2026-12-31")
    assert "funding_events" not in scope["fields"]


def test_mask_mixing_and_cutoff():
    day = pd.Timestamp("2027-01-01")
    tables = market_rows(day, day + DAY)
    p = paper_config()
    first = decision_payload(tables, day, day, p, toy_routes())
    assert first["seed_availability"]["C"]["nominal_new_mix"] == 0.04
    assert first["seed_availability"]["D"]["nominal_new_mix"] == 0.02
    assert any(first["scores"]["C"][s] != first["scores"]["A"][s] for s in first["eligible"])
    no_additions = decision_payload(tables, day, day, p, toy_routes(False))
    for route in ("C", "D"):
        assert no_additions["scores"][route] == no_additions["scores"]["A"]
        assert no_additions["targets"][route] == no_additions["targets"]["A"]
    tables["klines_daily"].loc[tables["klines_daily"]["date"] > day, "close"] += 10**12
    tables["universe_monthly"].loc[len(tables["universe_monthly"])] = [
        day + DAY, day, day + DAY, "COIN999USDT", 1000, "COIN999", 49, 0.01]
    assert decision_payload(tables, day, day, p, toy_routes()) == first


def test_no_2026_market_read_before_permission(tmp_path):
    p = paper_config()
    products = source_bundle(p)
    first = timetable(p)[0]
    with pytest.raises(PermissionError):
        check_authorization(None, p, products, pd.Timestamp("2026-03-28"), first.signal)
    spy = lambda *args, **kwargs: pytest.fail("source must not be touched")
    with pytest.raises(PermissionError):
        signal(Book(tmp_path), first, p, products, Path("sealed"), None,
               clock=clock_at("2027-01-02T09:00:00Z"), capture_fn=spy)


def test_commit_before_execution_and_revisions(paper_market, tmp_path):
    p, routes = paper_config(), toy_routes()
    first, _ = timetable(p)
    book = Book(tmp_path / "book")
    clock = clock_at("2027-01-02T10:00:00Z")
    with book.lock("test"):
        summary = signal(book, first, p, routes, paper_market, None, clock=clock)
        assert not summary["idempotent"]
        pick = certified_decision(book, first)
        assert pd.Timestamp(pick["observed_utc"]) < utc(first.execution)
        assert len(unpack(book.blob(pick["input_sha256"]))["klines_daily"]) == 10
        assert signal(book, first, p, routes, paper_market, None, clock=clock)["idempotent"]
        def changed(*args, **kwargs):
            tables, meta = capture(*args, **kwargs)
            tables["klines_daily"].loc[0, "close"] += 0.7
            return tables, meta
        late = clock_at("2027-01-03T10:00:00Z")
        assert signal(book, first, p, routes, paper_market, None, revision=True,
                      clock=late, capture_fn=changed)["status"] == "revision_non_executable"
        assert signal(book, first, p, routes, paper_market, None, revision=True,
                      clock=late, capture_fn=changed)["idempotent"]
        assert certified_decision(book, first) == pick


def test_late_capture_or_missed_call_cannot_be_backfilled(tmp_path, paper_market):
    p, routes = paper_config(), toy_routes()
    first, second = timetable(p)
    book = Book(tmp_path / "book")
    with book.lock("test"):
        late = signal(book, first, p, routes, paper_market, None, clock=clock_at("2027-01-03T01:00:00Z"))
        assert late["status"] == "missed"
        assert certified_decision(book, first) is None
        time = iter(map(pd.Timestamp, ["2027-01-05T19:59:59Z", "2027-01-05T20:00:01Z"]))
        rc = signal(book, second, p, routes, paper_market, None, clock=lambda: next(time))
        assert rc["status"] == "missed"
        assert signal(book, first, p, routes, paper_market, None,
                      clock=clock_at("2027-01-02T19:00:00Z")) == late


def test_settle_continuous_once_and_score_only_on_fixed_day(tmp_path, paper_market):
    p, routes = paper_config(), toy_routes()
    book = Book(tmp_path / "book")
    with book.lock("test"):
        for slot in timetable(p):
            assert signal(book, slot, p, routes, paper_market, None,
                          clock=clock_at(utc(slot.signal + DAY) + pd.Timedelta(hours=9)))["status"] == "committed"
        early = accounting.settle(book, p, paper_market, clock=clock_at("2027-01-06T12:00:00Z"))
        assert early["new_settlements"] == 0
        first = accounting.settle(book, p, paper_market, clock=clock_at("2027-01-07T12:00:00Z"))
        assert first["new_settlements"] == 1
        row = book.get("settlements/001.json")
        assert row["all_accounts_ok"]
        repeat = accounting.settle(book, p, paper_market, clock=clock_at("2027-01-07T12:00:00Z"))
        assert repeat["new_settlements"] == 0
        end = accounting.settle(book, p, paper_market, clock=clock_at("2027-01-10T13:00:00Z"))
        assert end["new_settlements"] == 1
        assert book.get("settlements/001.json") == row
        prior = accounting.score(book, p, clock=clock_at("2027-01-11T11:59:59Z"))
        assert prior["status"] == "before_frozen_scoring_time"
        final = accounting.score(book, p, clock=clock_at("2027-01-11T12:00:00Z"))
        assert final["state"] == "insufficient_information"
        assert final["committed_slots"] == 2 and final["settled_slots"] == 2 and final["days"] == 7
        assert final["paired_comparisons"]["C-A"]["different_executed_position_slots"] == 0
        assert accounting.score(book, p, clock=clock_at("2027-01-13T00:00:00Z")) == final


def test_failed_funding_retains_cycle_and_blocks_score(tmp_path, paper_market):
    p, routes = paper_config(), toy_routes()
    book = Book(tmp_path / "book")
    first = timetable(p)[0]
    with book.lock("test"):
        signal(book, first, p, routes, paper_market, None, clock=clock_at("2027-01-02T10:00:00Z"))
        def bad_event(*args, **kwargs):
            tables, meta = capture(*args, **kwargs)
            tables["funding_events"]["mark_price"] = np.nan
            return tables, meta
        done = accounting.settle(book, p, paper_market, clock=clock_at("2027-01-07T20:00:00Z"),
                                  capture_fn=bad_event)
        assert done["status"] == "account_halted"
        row = book.get("settlements/001.json")
        assert row["signal_sha256"] is not None
        assert {v["halt_reason"] for v in row["account_status"].values()} == {"unresolved_funding"}
        result = accounting.score(book, p, clock=clock_at("2027-01-11T12:00:00Z"))
        assert result["reason"] == "incomplete_or_halted_account"
        assert "metrics" not in result


def test_missing_raw_funding_with_stale_complete_panel_fails(tmp_path, paper_market):
    p, routes = paper_config(), toy_routes()
    book = Book(tmp_path / "book")
    first = timetable(p)[0]
    with book.lock("test"):
        signal(book, first, p, routes, paper_market, None, clock=clock_at("2027-01-02T10:00:00Z"))
        def lost_event(*args, **kwargs):
            tables, meta = capture(*args, **kwargs)
            table = tables["funding_events"]
            tables["funding_events"] = table[table["funding_time"].ne(pd.Timestamp("2027-01-04T08:00:00Z"))]
            return tables, meta
        done = accounting.settle(book, p, paper_market, clock=clock_at("2027-01-07T20:00:00Z"),
                                  capture_fn=lost_event)
        assert done["status"] == "account_halted"
        row = book.get("settlements/001.json")
        assert {v["halt_reason"] for v in row["account_status"].values()} == {"unresolved_funding_coverage"}


def test_missed_second_slot_goes_flat_on_all_routes(tmp_path, paper_market):
    p, routes = paper_config(), toy_routes()
    book = Book(tmp_path / "book")
    first, second = timetable(p)
    with book.lock("test"):
        signal(book, first, p, routes, paper_market, None, clock=clock_at("2027-01-02T10:00:00Z"))
        row = accounting.settle(book, p, paper_market, clock=clock_at("2027-01-10T13:00:00Z"))
        assert row["new_settlements"] == 2
        assert certified_decision(book, second) is None
        lost = book.get("settlements/002.json")
        assert lost["all_accounts_ok"] and lost["signal_sha256"] is None
        assert lost["actual_position_changes"]["actual_entry_weights"] == {r: {} for r in ROUTES}


def test_target_without_in_time_durable_confirmation_is_not_executable(tmp_path, paper_market):
    p, routes = paper_config(), toy_routes()
    slot = timetable(p)[0]
    book = Book(tmp_path / "paper")
    times = iter(map(pd.Timestamp, [
        "2027-01-02T19:00:00Z", "2027-01-02T19:10:00Z",
        "2027-01-02T21:59:59Z", "2027-01-02T22:00:01Z",
    ]))
    with book.lock("test"):
        reason = signal(book, slot, p, routes, paper_market, None, clock=lambda: next(times))
        assert reason["reason"] == "target_not_durable_by_decision_deadline"
        assert book.get("signals/2027-01-01/first.json") is not None
        assert certified_decision(book, slot) is None


def test_settlement_collection_closes_at_score_time(tmp_path):
    p = paper_config()
    book = Book(tmp_path / "paper")
    with book.lock("test"):
        final = accounting.settle(book, p, Path("unavailable"),
                                  clock=clock_at("2027-01-11T12:00:00Z"))
        assert final["status"] == "settlement_collection_closed"
        assert final["new_settlements"] == 0


def test_missing_open_on_held_asset_preserves_an_account_failure(tmp_path, paper_market):
    p, routes = paper_config(), toy_routes()
    book = Book(tmp_path / "book")
    first = timetable(p)[0]
    with book.lock("test"):
        signal(book, first, p, routes, paper_market, None, clock=clock_at("2027-01-02T10:00:00Z"))
        def bad_open(*args, **kwargs):
            tables, meta = capture(*args, **kwargs)
            bars = tables["klines_daily"]
            mask = bars["date"].eq(pd.Timestamp("2027-01-04")) & bars["symbol"].eq("COIN0USDT")
            bars.loc[mask, "open"] = np.nan
            return tables, meta
        out = accounting.settle(book, p, paper_market, clock=clock_at("2027-01-07T20:00:00Z"),
                                capture_fn=bad_open)
        assert out["status"] == "account_halted"
        row = book.get("settlements/001.json")
        assert row["all_accounts_ok"] is False
        assert {v["halt_reason"] for v in row["account_status"].values()} == {"unpriceable_held_position"}
