"""
Database layer. Works with BOTH:
  - PostgreSQL  if DATABASE_URL is set in backend/.env   (the proposal's database)
  - SQLite      otherwise (a single file, handy for quick tests)

Every other file only uses connect(), save_activities(), save_labels(),
save_drift() and conn.execute(...), so they never need to know which one is used.
"""
import json
import sqlite3

from component2.config import DATABASE_URL, DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS activities (
    activity_id TEXT PRIMARY KEY,
    team_id     TEXT NOT NULL,
    source      TEXT NOT NULL,
    member_id   TEXT,
    ts          TEXT NOT NULL,
    text        TEXT NOT NULL,
    meta        TEXT
);

CREATE TABLE IF NOT EXISTS stage_labels (
    activity_id TEXT NOT NULL,
    labeller    TEXT NOT NULL,
    stage       TEXT NOT NULL,
    confidence  REAL,
    PRIMARY KEY (activity_id, labeller)
);

CREATE TABLE IF NOT EXISTS drift_results (
    team_id     TEXT NOT NULL,
    window_end  TEXT NOT NULL,
    dimension   TEXT NOT NULL,
    planned     TEXT,
    seen_top    TEXT,
    drift_score REAL,
    severity    TEXT NOT NULL,
    explanation TEXT,
    state       TEXT,
    departed_at TEXT,
    state_reason TEXT,
    PRIMARY KEY (team_id, window_end, dimension)
);

CREATE INDEX IF NOT EXISTS ix_activities_team_ts ON activities (team_id, ts);

CREATE TABLE IF NOT EXISTS role_trends (
    team_id        TEXT NOT NULL,
    member_id      TEXT NOT NULL,
    week           TEXT NOT NULL,
    stage_mix      TEXT,
    chat           TEXT,
    dominant_stage TEXT,
    PRIMARY KEY (team_id, member_id, week)
);

CREATE TABLE IF NOT EXISTS stage_task_marks (
    team_id   TEXT NOT NULL,
    task_id   TEXT NOT NULL,
    mark      TEXT NOT NULL,
    marked_by TEXT,
    marked_at TEXT NOT NULL,
    PRIMARY KEY (team_id, task_id)
);

CREATE TABLE IF NOT EXISTS label_versions (
    team_id TEXT PRIMARY KEY,
    version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage_custom_tasks (
    task_id    TEXT PRIMARY KEY,
    team_id    TEXT NOT NULL,
    stage      TEXT NOT NULL,
    label      TEXT NOT NULL,
    done       INTEGER NOT NULL DEFAULT 0,
    created_by TEXT,
    created_at TEXT NOT NULL,
    updated_by TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_stage_custom_tasks_team ON stage_custom_tasks (team_id);

CREATE TABLE IF NOT EXISTS decision_extractions (
    activity_id TEXT NOT NULL,
    extractor   TEXT NOT NULL,
    dimension   TEXT NOT NULL,
    value       TEXT NOT NULL,
    raw         TEXT,
    line_no     INTEGER,
    confidence  REAL,
    evidence    TEXT,
    n           INTEGER,
    PRIMARY KEY (activity_id, extractor, dimension, value)
);

CREATE TABLE IF NOT EXISTS decision_runs (
    activity_id TEXT NOT NULL,
    extractor   TEXT NOT NULL,
    status      TEXT NOT NULL,
    PRIMARY KEY (activity_id, extractor)
);

CREATE TABLE IF NOT EXISTS extraction_gold_items (
    activity_id TEXT PRIMARY KEY,
    item_no     INTEGER NOT NULL,
    team_id     TEXT NOT NULL,
    stratum     TEXT NOT NULL,
    weight      REAL NOT NULL,
    overlap     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS extraction_labels (
    activity_id TEXT NOT NULL,
    rater       TEXT NOT NULL,
    dimension   TEXT NOT NULL,
    vals        TEXT NOT NULL,
    PRIMARY KEY (activity_id, rater, dimension)
);

"""

_warned_sqlite = False          # print the "using SQLite" note only once per run


class Connection:
    """Gives SQLite and PostgreSQL the same methods, so no other file needs to care."""

    def __init__(self, url=DATABASE_URL):
        url = url.strip()
        self.is_postgres = url.startswith(("postgresql://", "postgres://"))
        if url and not self.is_postgres:
            # A typo here used to fall back to the old local SQLite file without any warning
            raise ValueError("DATABASE_URL in backend/.env must start with postgresql:// or postgres:// "
                             "(leave it empty to use the local SQLite file).")
        if self.is_postgres:
            import psycopg                      # pip install "psycopg[binary]"
            self.raw = psycopg.connect(url, connect_timeout=50, prepare_threshold=None)
        else:
            global _warned_sqlite
            if not _warned_sqlite:
                print(f"NOTE: DATABASE_URL is empty - using local SQLite file {DB_PATH}")
                _warned_sqlite = True
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            # FastAPI may run one request's dependencies on different worker threads; the connection
            # is still used by one request at a time, so sharing it across threads is safe
            self.raw = sqlite3.connect(DB_PATH, check_same_thread=False)

    def _sql(self, sql):
        # SQLite writes placeholders as ?, PostgreSQL (psycopg) as %s
        return sql.replace("?", "%s") if self.is_postgres else sql

    def execute(self, sql, params=()):
        cur = self.raw.cursor()
        cur.execute(self._sql(sql), params)
        return cur

    def executemany(self, sql, rows):
        cur = self.raw.cursor()
        cur.executemany(self._sql(sql), rows)
        return cur

    def commit(self):
        self.raw.commit()

    def close(self):
        self.raw.close()


ADDED_COLUMNS = {"drift_results": ("state", "departed_at", "state_reason")}      # added after the table was first created


def _add_missing_columns(conn):
    """CREATE TABLE IF NOT EXISTS leaves an older table as it is, so newer columns are added here."""
    for table, columns in ADDED_COLUMNS.items():
        have = {c[0] for c in conn.execute(f"SELECT * FROM {table} LIMIT 0").description}
        for column in columns:
            if column not in have:
                guard = "IF NOT EXISTS " if conn.is_postgres else ""       # SQLite has no such option
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {guard}{column} TEXT")


def connect(create_tables=True):
    """create_tables=False skips the CREATE TABLE step (faster for the API, tables already exist)."""
    conn = Connection()
    if create_tables:
        for statement in SCHEMA.split(";"):
            if statement.strip():
                conn.execute(statement)
        _add_missing_columns(conn)
        conn.commit()
    return conn


def count_rows(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def save_activities(conn, rows):
    """Adds new activities; ones already saved are updated (e.g. re-dated notebook cells).
    Returns how many were new."""
    before = count_rows(conn, "activities")
    conn.executemany(
        "INSERT INTO activities VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (activity_id) DO UPDATE "
        "SET member_id = excluded.member_id, ts = excluded.ts, "
        "text = excluded.text, meta = excluded.meta",
        [(r["activity_id"], r["team_id"], r["source"], r["member_id"],
          r["ts"], r["text"], json.dumps(r["meta"])) for r in rows],
    )
    conn.commit()
    return count_rows(conn, "activities") - before


def save_labels(conn, labeller, labels):
    """labels: list of (activity_id, stage, confidence). Re-running replaces old labels."""
    conn.executemany(
        "INSERT INTO stage_labels VALUES (?, ?, ?, ?) "
        "ON CONFLICT (activity_id, labeller) DO UPDATE "
        "SET stage = excluded.stage, confidence = excluded.confidence",
        [(aid, labeller, str(stage), None if conf is None else float(conf)) for aid, stage, conf in labels],
    )
    conn.commit()


def save_drift(conn, results):
    """results: list of dicts from detect_drift. Re-running replaces old results."""
    conn.executemany(
        "INSERT INTO drift_results (team_id, window_end, dimension, planned, seen_top, drift_score, severity, "
        "explanation, state, departed_at, state_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (team_id, window_end, dimension) DO UPDATE "
        "SET planned = excluded.planned, seen_top = excluded.seen_top, "
        "drift_score = excluded.drift_score, severity = excluded.severity, "
        "explanation = excluded.explanation, state = excluded.state, departed_at = excluded.departed_at, "
        "state_reason = excluded.state_reason",
        [(r["team_id"], r["window_end"], r["dimension"], r["planned"], r["seen_top"], r["drift_score"],
          r["severity"], r["explanation"], r.get("state"), r.get("departed_at"), r.get("state_reason")) for r in results],
    )
    conn.commit()

def save_roles(conn, rows):
    """rows: list of dicts from role_tracker. Re-running replaces old results."""
    conn.executemany(
        "INSERT INTO role_trends VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (team_id, member_id, week) DO UPDATE "
        "SET stage_mix = excluded.stage_mix, chat = excluded.chat, dominant_stage = excluded.dominant_stage",
        [(r["team_id"], r["member_id"], r["week"], json.dumps(r["stage_mix"]), json.dumps(r["chat"]),
          r["dominant_stage"]) for r in rows],
    )
    conn.commit()


def save_decisions(conn, extractor, results, chunk=500):
    """Part A: what an extractor found in each activity (target / algorithm / metric).
    results: [(activity_id, status, [{"field", "value", "raw", "line", "confidence", "evidence", "count"}, ...])].
    An activity with no decisions still gets its status row, so "ran, found nothing" differs from "never ran".
    Re-running replaces that extractor's earlier rows for those activities."""
    for i in range(0, len(results), chunk):
        part = results[i:i + chunk]
        conn.executemany("DELETE FROM decision_extractions WHERE activity_id = ? AND extractor = ?",
                         [(aid, extractor) for aid, _, _ in part])
        conn.executemany(
            "INSERT INTO decision_runs VALUES (?, ?, ?) ON CONFLICT (activity_id, extractor) "
            "DO UPDATE SET status = excluded.status",
            [(aid, extractor, status) for aid, status, _ in part])
        conn.executemany(
            "INSERT INTO decision_extractions (activity_id, extractor, dimension, value, raw, line_no, confidence, "
            "evidence, n) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (activity_id, extractor, dimension, value) "
            "DO UPDATE SET raw = excluded.raw, line_no = excluded.line_no, confidence = excluded.confidence, "
            "evidence = excluded.evidence, n = excluded.n",
            [(aid, extractor, d["field"], d["value"], d.get("raw"), d.get("line"), d.get("confidence"),
              d.get("evidence"), d.get("count", 1)) for aid, _, ds in part for d in ds])
        conn.commit()


def save_gold_items(conn, items):
    """The extractor gold sample (extractor_gold.py make): replaces any earlier sample.
    items: [{"activity_id", "item_no", "team_id", "stratum", "weight", "overlap"}]"""
    conn.execute("DELETE FROM extraction_gold_items")
    conn.executemany("INSERT INTO extraction_gold_items VALUES (?, ?, ?, ?, ?, ?)",
                     [(i["activity_id"], i["item_no"], i["team_id"], i["stratum"], i["weight"], int(i["overlap"]))
                      for i in items])
    conn.commit()


def save_extraction_labels(conn, rater, labels):
    """Human labels for the extractor gold set. rater: rater1 | rater2 | gold.
    labels: {activity_id: {dimension: set of values}}; an empty set = "the rater found none" (stored as []).
    Replaces everything saved earlier for that rater."""
    conn.execute("DELETE FROM extraction_labels WHERE rater = ?", (rater,))
    conn.executemany("INSERT INTO extraction_labels VALUES (?, ?, ?, ?)",
                     [(aid, rater, dim, json.dumps(sorted(values)))
                      for aid, fields in labels.items() for dim, values in fields.items()])
    conn.commit()


def load_extraction_labels(conn, rater):
    """-> {activity_id: {dimension: frozenset}} as saved by save_extraction_labels."""
    out = {}
    for aid, dim, vals in conn.execute("SELECT activity_id, dimension, vals FROM extraction_labels WHERE rater = ?",
                                       (rater,)).fetchall():
        out.setdefault(aid, {})[dim] = frozenset(json.loads(vals))
    return out
