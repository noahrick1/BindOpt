#!/usr/bin/env python3
"""Parse worker logs and report phase2 per-task wall times for benchmarking.

Usage:
    python pipeline/bench_phase2.py <work_dir>

Reads all worker_*.log files in <work_dir>/logs/, extracts phase2 task
start/end timestamps, and prints a summary table.
"""
import re, sys, os
from datetime import datetime
from pathlib import Path

WORK_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("work_perf_test")
LOG_DIR  = WORK_DIR / "logs"

# Match log lines like: [2026-06-09 14:23:01] phase2 start task_id=abc123
START_RE = re.compile(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*phase2.*start.*task[_=](\S+)', re.I)
END_RE   = re.compile(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*phase2.*(?:done|complete|finish|scored).*task[_=](\S+)', re.I)

# Also match simpler patterns from stages.py log output
# e.g. "2026-06-09 14:23:01 [worker] phase2 task abc123 started"
START_RE2 = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*phase2.*start', re.I)
END_RE2   = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*(?:score|scored|phase2.*done)', re.I)

FMT = "%Y-%m-%d %H:%M:%S"

def parse_logs(log_dir: Path):
    starts: dict[str, datetime] = {}
    ends:   dict[str, datetime] = {}
    durations = []

    log_files = sorted(log_dir.glob("worker_*.log")) if log_dir.exists() else []
    if not log_files:
        # fall back: look for any .log in work_dir
        log_files = sorted(WORK_DIR.glob("*.log"))

    if not log_files:
        print(f"No log files found under {log_dir} or {WORK_DIR}")
        return durations

    for lf in log_files:
        task_start = task_end = None
        print(f"\n--- {lf.name} ---")
        with open(lf) as f:
            lines = f.readlines()

        i = 0
        while i < len(lines):
            line = lines[i]
            # Look for task boundary markers emitted by worker.py / stages.py
            # pattern: "phase2 | <task_id> | start" or similar
            m = re.search(r'phase2.*?\b([0-9a-f]{8,})\b.*start', line, re.I)
            if m:
                ts_m = re.search(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})', line)
                if ts_m:
                    tid = m.group(1)
                    starts[tid] = datetime.strptime(ts_m.group(1), FMT)

            m = re.search(r'(?:score|scored|phase2.*done|phase2.*finish).*?\b([0-9a-f]{8,})\b', line, re.I)
            if m:
                ts_m = re.search(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})', line)
                if ts_m:
                    tid = m.group(1)
                    ends[tid] = datetime.strptime(ts_m.group(1), FMT)
            i += 1

    for tid in starts:
        if tid in ends:
            dt = (ends[tid] - starts[tid]).total_seconds()
            durations.append((tid, dt))
            print(f"  task {tid[:8]}…  {dt:.0f}s")

    return durations


def main():
    print(f"Benchmarking phase2 wall times in {WORK_DIR}\n")

    # Also try to extract from taskdb directly (more reliable)
    db_path = WORK_DIR / "state" / "taskdb.sqlite"
    if db_path.exists():
        import sqlite3
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = con.execute("""
                SELECT id,
                       CAST(julianday(updated_at) * 86400 AS INTEGER)
                         - CAST(julianday(ts) * 86400 AS INTEGER) AS wall_s,
                       status
                FROM tasks
                WHERE stage = 'phase2' AND status IN ('scored','done','complete')
                ORDER BY ts
            """).fetchall()
            if rows:
                print(f"{'Task':12s}  {'Wall(s)':>8s}  Status")
                print("-" * 35)
                times = []
                for tid, ws, st in rows:
                    ws = ws or 0
                    print(f"  {tid[:12]}  {ws:>8.0f}s  {st}")
                    if ws > 0:
                        times.append(ws)
                if times:
                    print(f"\n  n={len(times)}  mean={sum(times)/len(times):.0f}s  "
                          f"min={min(times):.0f}s  max={max(times):.0f}s")
                    print(f"\n  Expected baseline (work_round2): ~480s/task (including ~25s×N ESM-IF loads)")
                    if times:
                        improvement = 480 / (sum(times)/len(times))
                        print(f"  Estimated speedup: {improvement:.1f}×")
                con.close()
                return
        except Exception as e:
            print(f"  DB query failed ({e}), falling back to log parsing")
        finally:
            try: con.close()
            except: pass

    durations = parse_logs(LOG_DIR)
    if durations:
        times = [d for _, d in durations]
        print(f"\nSummary: n={len(times)}  mean={sum(times)/len(times):.0f}s  "
              f"min={min(times):.0f}s  max={max(times):.0f}s")
    else:
        print("No completed phase2 tasks found yet — run again after the campaign finishes.")


if __name__ == "__main__":
    main()
