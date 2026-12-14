"""Single-file SQLite state: a work queue and a design leaderboard.

Why SQLite: zero infrastructure, survives restarts, good enough for the
concurrency of one campaign. WAL + a long busy_timeout handle multiple workers.

SCALE-UP NOTE (for the coding agent): SQLite locking is flaky on networked
parallel filesystems (GPFS/NFS) under heavy concurrency. Keep the DB on the
burst buffer or node-shared storage if you can, and if you push past ~a few
dozen concurrent workers, swap this module for Redis (same method surface).
"""
from __future__ import annotations
import json
import sqlite3
import time
from pathlib import Path

QUEUED, CLAIMED, DONE, FAILED, FILTERED = "queued", "claimed", "done", "failed", "filtered"
PHASE1_DONE  = "phase1_done"   # passed all phase1 gates; waiting for orchestrator to inject phase2
PHASE2_QUEUED = "phase2_queued"  # orchestrator has enqueued the phase2 task; not yet claimed
PHASE2_FAILED = "phase2_failed"  # phase2 lost this design more than max_retries times; given up


class TaskDB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA busy_timeout=60000")
        c.row_factory = sqlite3.Row
        return c

    def _init(self):
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS tasks(
                id TEXT PRIMARY KEY, stage TEXT, payload TEXT, round INTEGER,
                status TEXT DEFAULT 'queued', worker TEXT, ts REAL,
                priority INTEGER DEFAULT 0)""")
            c.execute("""CREATE TABLE IF NOT EXISTS designs(
                id TEXT PRIMARY KEY, round INTEGER, parent TEXT, origin TEXT,
                seq TEXT, pdb TEXT, metrics TEXT, score REAL, phase1_score REAL,
                status TEXT, ts REAL)""")
            # Schema migrations: add new columns to existing databases gracefully.
            for stmt in [
                "ALTER TABLE tasks ADD COLUMN priority INTEGER DEFAULT 0",
                "ALTER TABLE designs ADD COLUMN phase1_score REAL",
            ]:
                try:
                    c.execute(stmt)
                except Exception:
                    pass  # column already exists
            c.execute("CREATE INDEX IF NOT EXISTS ix_task_status ON tasks(status, stage, round)")
            c.execute("CREATE INDEX IF NOT EXISTS ix_task_priority ON tasks(priority DESC, ts ASC)")
            c.execute("CREATE INDEX IF NOT EXISTS ix_design_score ON designs(score DESC)")
            c.execute("CREATE INDEX IF NOT EXISTS ix_design_phase1 ON designs(phase1_score DESC)")

    # ---- queue ----
    def enqueue(self, task_id: str, stage: str, payload: dict, rnd: int, priority: int = 0):
        with self._conn() as c:
            c.execute("INSERT OR IGNORE INTO tasks(id,stage,payload,round,status,priority,ts) "
                      "VALUES(?,?,?,?,?,?,?)",
                      (task_id, stage, json.dumps(payload), rnd, QUEUED, priority, time.time()))

    def claim(self, stages: list[str], worker: str):
        """Atomically grab one queued task whose stage is allowed.
        Priority DESC ensures high-priority refinement tasks are taken before
        exploration tasks from the phase1 pool."""
        ph = ",".join("?" * len(stages))
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                f"SELECT id FROM tasks WHERE status='{QUEUED}' AND stage IN ({ph}) "
                "ORDER BY priority DESC, round ASC, ts ASC LIMIT 1", stages).fetchone()
            if not row:
                c.execute("COMMIT")
                return None
            c.execute("UPDATE tasks SET status=?,worker=?,ts=? WHERE id=?",
                      (CLAIMED, worker, time.time(), row["id"]))
            c.execute("COMMIT")
            t = c.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone()
            return dict(t, payload=json.loads(t["payload"]))

    def finish(self, task_id: str, status: str = DONE):
        with self._conn() as c:
            c.execute("UPDATE tasks SET status=?,ts=? WHERE id=?", (status, time.time(), task_id))

    def requeue_stale(self, max_age_s: float) -> int:
        """Return tasks stuck in `claimed` for > max_age_s to the queue; returns how many.

        A pilot that dies mid-task (walltime kill, scancel, node failure) never calls
        finish(), so its task would stay `claimed` forever: open_tasks() would never reach 0
        (the round only ends at round_timeout_s) and the designs inside stay `phase2_queued`.
        claim() stamps `ts`, so age here = time since the task was claimed. Re-running is
        safe: task ids are content hashes and score/upsert_design are idempotent."""
        with self._conn() as c:
            cur = c.execute("UPDATE tasks SET status=?, worker=NULL WHERE status=? AND ts < ?",
                            (QUEUED, CLAIMED, time.time() - max_age_s))
            return cur.rowcount

    # ---- stuck-design detection ----
    def open_design_ids(self) -> set:
        """Ids of every design that a queued/claimed task will still act on.

        phase2_batch/phase2 tasks carry them in payload["variants"][*]["id"]; successor
        `score` tasks (and per-variant phase2) in payload["variant"]. A phase2_queued design
        that is in none of these will never be scored: its batch task failed, the variant
        was skipped (bad mutations) or the score task failed."""
        ids: set = set()
        with self._conn() as c:
            rows = c.execute("SELECT payload FROM tasks WHERE status IN (?,?)",
                             (QUEUED, CLAIMED)).fetchall()
        for r in rows:
            try:
                pl = json.loads(r["payload"])
            except Exception:
                continue
            if pl.get("variant"):
                ids.add(pl["variant"])
            for v in pl.get("variants") or []:
                if isinstance(v, dict) and v.get("id"):
                    ids.add(v["id"])
        return ids

    def stuck_designs(self, min_age_s: float = 1800.0) -> list[dict]:
        """phase2_queued designs older than min_age_s that no open task will process.

        The age grace only guards the hand-off window between stages; coverage by an open
        task is what decides, so a design waiting behind a long queue is never reported."""
        covered = self.open_design_ids()
        cutoff = time.time() - min_age_s
        with self._conn() as c:
            rows = c.execute("SELECT id, round, origin, seq, metrics, ts FROM designs "
                             "WHERE status=? AND ts < ?", (PHASE2_QUEUED, cutoff)).fetchall()
        out = []
        for r in rows:
            if r["id"] in covered:
                continue
            try:
                m = json.loads(r["metrics"] or "{}")
            except Exception:
                m = {}
            out.append({"id": r["id"], "round": r["round"], "origin": r["origin"],
                        "seq": r["seq"], "age_s": time.time() - (r["ts"] or 0),
                        "retries": int(m.get("p2_retries", 0))})
        return out

    def requeue_stuck_designs(self, ids: list[str], max_retries: int = 2) -> tuple[int, int]:
        """Send stuck designs back to the phase1_done pool (the orchestrator re-injects them
        into a fresh phase2_batch task). After max_retries attempts a design is marked
        phase2_failed instead -- a deterministic failure (bad mutation string, tool crash)
        would otherwise loop forever. Returns (requeued, given_up)."""
        requeued = gave_up = 0
        with self._conn() as c:
            for did in ids:
                row = c.execute("SELECT metrics FROM designs WHERE id=? AND status=?",
                                (did, PHASE2_QUEUED)).fetchone()
                if not row:
                    continue
                try:
                    m = json.loads(row["metrics"] or "{}")
                except Exception:
                    m = {}
                n = int(m.get("p2_retries", 0))
                if n >= max_retries:
                    c.execute("UPDATE designs SET status=?, ts=? WHERE id=?",
                              (PHASE2_FAILED, time.time(), did))
                    gave_up += 1
                else:
                    m["p2_retries"] = n + 1
                    c.execute("UPDATE designs SET status=?, metrics=?, ts=? WHERE id=?",
                              (PHASE1_DONE, json.dumps(m), time.time(), did))
                    requeued += 1
        return requeued, gave_up

    def health_report(self, min_age_s: float = 1800.0) -> dict:
        """Snapshot of queue/design health: counts, failed tasks, oldest claim, orphans."""
        now = time.time()
        with self._conn() as c:
            d_counts = {r["status"]: r["n"] for r in c.execute(
                "SELECT status, COUNT(*) n FROM designs GROUP BY status")}
            failed = {r["stage"]: r["n"] for r in c.execute(
                "SELECT stage, COUNT(*) n FROM tasks WHERE status=? GROUP BY stage", (FAILED,))}
            oldest = c.execute("SELECT MIN(ts) t FROM tasks WHERE status=?", (CLAIMED,)).fetchone()["t"]
        orphans = self.stuck_designs(min_age_s)
        return {"time": now, "designs": d_counts, "failed_tasks": failed,
                "oldest_claim_age_s": (now - oldest) if oldest else None,
                "n_stuck": len(orphans),
                "stuck_exhausted": sum(1 for o in orphans if o["retries"] >= 2),
                "stuck_sample": [o["id"] for o in orphans[:10]]}

    def open_tasks(self, rnd: int | None = None) -> int:
        q = f"SELECT COUNT(*) n FROM tasks WHERE status IN ('{QUEUED}','{CLAIMED}')"
        args = ()
        if rnd is not None:
            q += " AND round=?"
            args = (rnd,)
        with self._conn() as c:
            return c.execute(q, args).fetchone()["n"]

    def stage_counts(self) -> dict:
        with self._conn() as c:
            rows = c.execute("SELECT stage,status,COUNT(*) n FROM tasks GROUP BY stage,status")
            return {f"{r['stage']}/{r['status']}": r["n"] for r in rows}

    # ---- leaderboard ----
    def upsert_design(self, d: dict):
        with self._conn() as c:
            c.execute("""INSERT OR REPLACE INTO designs
                (id,round,parent,origin,seq,pdb,metrics,score,phase1_score,status,ts)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (d["id"], d.get("round", 0), d.get("parent"), d.get("origin"),
                 d.get("seq"), d.get("pdb"), json.dumps(d.get("metrics", {})),
                 d.get("score"), d.get("phase1_score"), d.get("status", "scored"), time.time()))

    def set_design_status(self, design_id: str, status: str):
        """Update a design's status without touching other fields."""
        with self._conn() as c:
            c.execute("UPDATE designs SET status=?, ts=? WHERE id=?",
                      (status, time.time(), design_id))

    def top(self, n: int, status: str = "scored") -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM designs WHERE status=? AND score IS NOT NULL "
                             "ORDER BY score DESC LIMIT ?", (status, n)).fetchall()
            return [dict(r, metrics=json.loads(r["metrics"])) for r in rows]

    def top_phase1_ready(self, n: int) -> list[dict]:
        """Top-N phase1-complete designs not yet sent to phase2, ranked by phase1_score DESC.
        The orchestrator calls this to fill the phase2 priority queue best-first."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM designs WHERE status=? "
                "ORDER BY phase1_score DESC LIMIT ?",
                (PHASE1_DONE, n)).fetchall()
            return [dict(r, metrics=json.loads(r["metrics"])) for r in rows]

    def phase1_done_count(self) -> int:
        """Number of designs awaiting phase2 scheduling."""
        with self._conn() as c:
            return c.execute(
                "SELECT COUNT(*) n FROM designs WHERE status=?",
                (PHASE1_DONE,)).fetchone()["n"]

    def n_designs(self, status: str | None = None) -> int:
        with self._conn() as c:
            if status:
                return c.execute("SELECT COUNT(*) n FROM designs WHERE status=?",
                                 (status,)).fetchone()["n"]
            return c.execute("SELECT COUNT(*) n FROM designs").fetchone()["n"]

    def has_heavy_score(self, seq: str) -> bool:
        """True if this mutation set is already fully scored (has ddg_bind present)."""
        if not seq:
            return False
        with self._conn() as c:
            row = c.execute(
                "SELECT metrics FROM designs WHERE seq=?", (seq,)).fetchone()
        if not row:
            return False
        try:
            return json.loads(row["metrics"]).get("ddg_bind") is not None
        except Exception:
            return False

    def export_csv(self, path: str | Path, n: int = 500):
        import csv
        rows = self.top(n)
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "id", "round", "origin", "score", "metrics", "seq"])
            for i, r in enumerate(rows, 1):
                w.writerow([i, r["id"], r["round"], r["origin"], f"{r['score']:.4f}",
                            json.dumps(r["metrics"]), r["seq"]])
