"""Durable reservations: every query is charged before accessing return labels."""
import json
from pathlib import Path
import sqlite3
from datetime import datetime, timezone


class BudgetExhausted(RuntimeError):
    pass


class ResearchLedger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS studies (
                    research TEXT PRIMARY KEY, limits TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS lineages (
                    formula TEXT PRIMARY KEY, lineage TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS shared_oos_budget (
                    scope TEXT PRIMARY KEY, ceiling INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS batches (
                    research TEXT NOT NULL, batch TEXT NOT NULL, plan TEXT NOT NULL,
                    limits TEXT NOT NULL, PRIMARY KEY(research,batch));
                CREATE TABLE IF NOT EXISTS queries (
                    id INTEGER PRIMARY KEY, research TEXT NOT NULL, batch TEXT NOT NULL,
                    query TEXT NOT NULL, lineage TEXT NOT NULL, phase TEXT NOT NULL,
                    formal_is INTEGER NOT NULL, label_looks INTEGER NOT NULL,
                    oos INTEGER NOT NULL, state TEXT NOT NULL, payload TEXT NOT NULL,
                    created_at TEXT NOT NULL, UNIQUE(research,query));
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def register(self, research, batch, plan, limits):
        if (set(limits) != {"formal_is", "label_looks", "oos"}
                or any(type(v) is not int or v < 0 for v in limits.values())):
            raise ValueError("invalid finite budgets")
        encoded = json.dumps(limits, sort_keys=True)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO studies VALUES (?,?)", (research, encoded))
            if limits["oos"]:
                db.execute("INSERT OR IGNORE INTO shared_oos_budget VALUES ('2026',?)", (limits["oos"],))
            old = db.execute("SELECT * FROM batches WHERE research=? AND batch=?", (research, batch)).fetchone()
            if old and (old["plan"] != plan or old["limits"] != encoded):
                raise ValueError("batch plan or budgets changed")
            db.execute("INSERT OR IGNORE INTO batches VALUES (?,?,?,?)", (research, batch, plan, encoded))

    @staticmethod
    def _counts(db, research, batch=None):
        sql = "SELECT COALESCE(SUM(formal_is),0),COALESCE(SUM(label_looks),0),COALESCE(SUM(oos),0) FROM queries WHERE research=?"
        args = [research]
        if batch is not None:
            sql += " AND batch=?"
            args.append(batch)
        return dict(zip(("formal_is", "label_looks", "oos"), db.execute(sql, args).fetchone()))

    def counts(self, research, batch=None):
        with self._connect() as db:
            return self._counts(db, research, batch)

    def total_oos(self):
        with self._connect() as db:
            return db.execute("SELECT COALESCE(SUM(oos),0) FROM queries").fetchone()[0]

    def global_oos_limit(self):
        with self._connect() as db:
            row = db.execute("SELECT ceiling FROM shared_oos_budget WHERE scope='2026'").fetchone()
            return row[0] if row else None

    def bind_lineage(self, formula_identity, proposed_lineage):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO lineages VALUES (?,?)", (formula_identity, proposed_lineage))
            return db.execute("SELECT lineage FROM lineages WHERE formula=?", (formula_identity,)).fetchone()[0]

    def lookup(self, research, query):
        with self._connect() as db:
            row = db.execute("SELECT * FROM queries WHERE research=? AND query=?", (research, query)).fetchone()
            return {**dict(row), "payload": json.loads(row["payload"])} if row else None

    def reserve(self, research, batch, query, lineage, phase, *, formal_is=0, label_looks=0, oos=0):
        charge = {"formal_is": formal_is, "label_looks": label_looks, "oos": oos}
        if any(type(v) is not int or v < 0 for v in charge.values()) or not any(charge.values()):
            raise ValueError("query must have a positive finite charge")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM queries WHERE research=? AND query=?", (research, query)).fetchone():
                raise ValueError("query already reserved; reuse its artifact or register a new attempt")
            row = db.execute("SELECT * FROM batches WHERE research=? AND batch=?", (research, batch)).fetchone()
            if row is None:
                raise ValueError("plan not registered")
            study = db.execute("SELECT limits FROM studies WHERE research=?", (research,)).fetchone()
            for scope, limits in ((None, json.loads(study[0])), (batch, json.loads(row["limits"]))):
                used = self._counts(db, research, scope)
                if any(used[k] + charge[k] > limits[k] for k in charge):
                    raise BudgetExhausted("research or batch query budget exhausted")
            rejected = db.execute(
                "SELECT COUNT(*) FROM queries WHERE lineage=? AND state='OOS_REJECT'",
                (lineage,)).fetchone()[0]
            if oos and rejected >= 3:
                raise BudgetExhausted("lineage frozen after three OOS rejections")
            shared_oos = db.execute("SELECT COALESCE(SUM(oos),0) FROM queries").fetchone()[0]
            ceiling = db.execute("SELECT ceiling FROM shared_oos_budget WHERE scope='2026'").fetchone()
            if oos and (ceiling is None or shared_oos + oos > ceiling[0]):
                raise BudgetExhausted("shared-test global query ceiling exhausted")
            cursor = db.execute("INSERT INTO queries VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?)",
                (research, batch, query, lineage, phase, formal_is, label_looks, oos,
                 "RESERVED", "{}", datetime.now(timezone.utc).isoformat()))
            return cursor.lastrowid

    def finish(self, query_id, state, payload):
        if state == "RESERVED":
            raise ValueError("terminal state required")
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,payload FROM queries WHERE id=?", (query_id,)).fetchone()
            if row is None:
                raise ValueError("unknown query")
            if row["state"] != "RESERVED":
                if row["state"] == state and row["payload"] == encoded:
                    return
                raise ValueError("query outcome is immutable")
            db.execute("UPDATE queries SET state=?,payload=? WHERE id=?", (state, encoded, query_id))

    def records(self, research):
        with self._connect() as db:
            return [{**dict(r), "payload": json.loads(r["payload"])}
                    for r in db.execute("SELECT * FROM queries WHERE research=? ORDER BY id", (research,))]
