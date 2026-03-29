"""
RiskLens v2.0 - Database Layer
SQLite for local dev, PostgreSQL + TimescaleDB for production.
"""
import sqlite3
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path


DB_PATH = Path(__file__).parent.parent / "data" / "risklens.db"


class Database:
    def __init__(self):
        DB_PATH.parent.mkdir(exist_ok=True)
        self.conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_sample_data()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE,
                country TEXT,
                consent INTEGER DEFAULT 0,
                persona TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS portfolios (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                name TEXT,
                currency TEXT DEFAULT 'USD',
                data_json TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS positions (
                id TEXT PRIMARY KEY,
                portfolio_id TEXT,
                ticker TEXT,
                weight REAL,
                shares REAL,
                price REAL,
                instrument_type TEXT,
                FOREIGN KEY (portfolio_id) REFERENCES portfolios(id)
            );

            CREATE TABLE IF NOT EXISTS risk_metrics (
                id TEXT PRIMARY KEY,
                portfolio_id TEXT,
                ts TEXT DEFAULT CURRENT_TIMESTAMP,
                var_95 REAL,
                cvar_95 REAL,
                var_99 REAL,
                cvar_99 REAL,
                max_drawdown REAL,
                sharpe REAL,
                volatility REAL,
                json_details TEXT,
                FOREIGN KEY (portfolio_id) REFERENCES portfolios(id)
            );

            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                name TEXT,
                description TEXT,
                arms_json TEXT,
                status TEXT DEFAULT 'active',
                start_at TEXT DEFAULT CURRENT_TIMESTAMP,
                end_at TEXT
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                portfolio_id TEXT,
                experiment_id TEXT,
                arm TEXT,
                started_at TEXT DEFAULT CURRENT_TIMESTAMP,
                ended_at TEXT
            );

            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                user_id TEXT,
                portfolio_id TEXT,
                experiment_id TEXT,
                event_type TEXT,
                payload_json TEXT,
                ts TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS prepost_responses (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                question_id TEXT,
                arm TEXT,
                before_value REAL,
                after_value REAL,
                delta REAL,
                pre_mae REAL,
                post_mae REAL,
                ts TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        self.conn.commit()

    def _seed_sample_data(self):
        """Insert demo data if DB is empty."""
        count = self.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count > 0:
            return

        # Demo user
        user_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO users (id, email, country, consent, persona) VALUES (?,?,?,?,?)",
            (user_id, "demo@risklens.io", "US", 1, "informed")
        )

        # Demo portfolio
        portfolio_id = str(uuid.uuid4())
        positions = [
            {"ticker": "AAPL", "weight": 0.18, "shares": 47, "price": 189.5, "instrument_type": "equity"},
            {"ticker": "MSFT", "weight": 0.15, "shares": 18, "price": 415.2, "instrument_type": "equity"},
            {"ticker": "BND", "weight": 0.20, "shares": 136, "price": 73.4, "instrument_type": "bond"},
            {"ticker": "GLD", "weight": 0.08, "shares": 21, "price": 192.3, "instrument_type": "commodity"},
            {"ticker": "SPY", "weight": 0.22, "shares": 22, "price": 502.1, "instrument_type": "etf"},
            {"ticker": "QQQ", "weight": 0.10, "shares": 11, "price": 441.3, "instrument_type": "etf"},
            {"ticker": "VNQ", "weight": 0.07, "shares": 42, "price": 82.5, "instrument_type": "reit"},
        ]
        self.conn.execute(
            "INSERT INTO portfolios (id, user_id, name, currency, data_json) VALUES (?,?,?,?,?)",
            (portfolio_id, user_id, "Demo Portfolio $50k", "USD", json.dumps({"positions": positions}))
        )

        # Demo experiment
        exp_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO experiments (id, name, description, arms_json) VALUES (?,?,?,?)",
            (exp_id, "Visualization Impact Study 2024",
             "Tests effect of risk visualization on investor calibration",
             json.dumps(["control", "intervention_a", "intervention_b"]))
        )

        # Demo pre/post responses
        import random
        random.seed(42)
        for arm in ["control", "intervention_a", "intervention_b"]:
            for _ in range(30):
                session_id = str(uuid.uuid4())
                before = random.gauss(45, 15)
                if arm == "control":
                    after = before + random.gauss(-2, 8)
                elif arm == "intervention_a":
                    after = before + random.gauss(-5, 6)
                else:
                    after = before + random.gauss(-12, 5)
                true_val = 3.2
                self.conn.execute(
                    "INSERT INTO prepost_responses (id, session_id, question_id, arm, before_value, after_value, delta, pre_mae, post_mae) VALUES (?,?,?,?,?,?,?,?,?)",
                    (str(uuid.uuid4()), session_id, "var95_pct", arm, before, after,
                     after - before, abs(before - true_val), abs(after - true_val))
                )

        self.conn.commit()
        print("✓ Demo data seeded")

    # ── CRUD ─────────────────────────────────────────────────────────────────

    def create_portfolio(self, data: Dict) -> str:
        pid = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO portfolios (id, user_id, name, currency, data_json) VALUES (?,?,?,?,?)",
            (pid, data.get("user_id"), data.get("name"), data.get("currency", "USD"), json.dumps(data))
        )
        self.conn.commit()
        return pid

    def get_portfolio(self, portfolio_id: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT * FROM portfolios WHERE id=?", (portfolio_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["positions"] = json.loads(d.get("data_json") or "{}")
        return d

    def get_user_portfolios(self, user_id: str) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT * FROM portfolios WHERE user_id=? ORDER BY created_at DESC", (user_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def store_risk_metrics(self, portfolio_id: str, metrics: Dict):
        self.conn.execute(
            """INSERT INTO risk_metrics (id, portfolio_id, var_95, cvar_95, var_99, cvar_99, json_details)
               VALUES (?,?,?,?,?,?,?)""",
            (str(uuid.uuid4()), portfolio_id,
             metrics.get("historical_simulation", {}).get("var_95"),
             metrics.get("historical_simulation", {}).get("cvar_95"),
             metrics.get("historical_simulation", {}).get("var_99"),
             metrics.get("historical_simulation", {}).get("cvar_99"),
             json.dumps(metrics))
        )
        self.conn.commit()

    def get_latest_risk_metrics(self, portfolio_id: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT * FROM risk_metrics WHERE portfolio_id=? ORDER BY ts DESC LIMIT 1",
            (portfolio_id,)
        ).fetchone()
        return dict(row) if row else None

    def log_event(self, event: Dict) -> str:
        eid = str(uuid.uuid4())
        self.conn.execute(
            """INSERT INTO events (id, session_id, user_id, portfolio_id, experiment_id, event_type, payload_json)
               VALUES (?,?,?,?,?,?,?)""",
            (eid, event.get("session_id"), event.get("user_id"), event.get("portfolio_id"),
             event.get("experiment_id"), event.get("event_type"), json.dumps(event.get("payload", {})))
        )
        self.conn.commit()
        return eid

    def get_session_events(self, session_id: str) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT * FROM events WHERE session_id=? ORDER BY ts", (session_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def store_prepost(self, response: Dict):
        self.conn.execute(
            """INSERT INTO prepost_responses (id, session_id, question_id, arm, before_value, after_value, delta)
               VALUES (?,?,?,?,?,?,?)""",
            (str(uuid.uuid4()), response.get("session_id"), response.get("question_id"),
             response.get("arm"), response.get("before_value"), response.get("after_value"),
             response.get("after_value", 0) - response.get("before_value", 0))
        )
        self.conn.commit()

    def create_experiment(self, data: Dict) -> str:
        eid = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO experiments (id, name, description, arms_json) VALUES (?,?,?,?)",
            (eid, data.get("name"), data.get("description"), json.dumps(data.get("arms", [])))
        )
        self.conn.commit()
        return eid

    def list_experiments(self) -> List[Dict]:
        rows = self.conn.execute("SELECT * FROM experiments ORDER BY start_at DESC").fetchall()
        return [dict(r) for r in rows]
