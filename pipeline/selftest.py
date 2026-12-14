#!/usr/bin/env python3
"""Hardened mock self-test (T-TEST0).

Asserts the loop ACTUALLY works -- not just that a leaderboard file exists. This
exists because a silent no-op (1 variant/round instead of the full budget) once
passed the old smoke test, which only checked "leaderboard non-empty". Every
check below is designed to FAIL if a stage produces nothing, produces a
constant, or collapses to a single item.

Loop-integrity checks (mock mode, no GPU / no weights):
  L1  round-0 phase1 fan-out == configured candidate budget
      (catches the task-id collision that silently gave 1 variant/round)
  L1b no round collapses to <=1 phase1 task; all configured rounds ran
  L2  every round produced scored designs (catches a stalled round)
  L3  >1 distinct score on the leaderboard (catches a constant-metric degeneracy)
  L4  >=1 variant scored AND >=1 filtered (catches "the filter never fires")

Model-layer unit checks (mock helpers, no weights) are appended by their
sub-tasks: U2 plausibility (T11-model), U1 embedding (T12-emb).

Run directly (`python pipeline/selftest.py`) or via pipeline/smoke_test.sh.
Exits non-zero on any failure.
"""
from __future__ import annotations
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
BUDGET = 24          # small + even: 2 propose methods -> 12 each -> 24 phase1 in round 0
ROUNDS = 3
FAILURES: list[str] = []


def _check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  --  {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def run_mock_loop(tmp: Path) -> Path:
    """Run the real orchestrator in mock mode in a temp work dir; return the DB path."""
    work = tmp / "binderloop"
    (work / "control").mkdir(parents=True, exist_ok=True)
    # Pre-seed the live control file so the overlay uses our small, deterministic
    # budget. (The orchestrator only copies the repo default if this is absent,
    # and that default's round_budget would otherwise override our test config.)
    (work / "control" / "priorities.yaml").write_text(
        f"round_budget: {BUDGET}\nexplore_fraction: 0.3\n")
    cfg = yaml.safe_load((REPO / "examples" / "egfr_scfv" / "campaign.yaml").read_text())
    cfg["paths"]["work_dir"] = str(work)
    cfg["round_budget"] = BUDGET
    cfgp = tmp / "campaign.yaml"
    cfgp.write_text(yaml.safe_dump(cfg))
    subprocess.run(
        [sys.executable, str(REPO / "pipeline" / "orchestrator.py"),
         "--config", str(cfgp), "--mock", "--rounds", str(ROUNDS), "--local-workers", "4"],
        check=True)
    return work / "state" / "taskdb.sqlite"


def loop_checks(db_path: Path):
    c = sqlite3.connect(str(db_path))
    c.row_factory = sqlite3.Row
    try:
        # L1: round-0 phase1 fan-out == budget (the bug made this 1)
        r0 = c.execute("SELECT COUNT(*) n FROM tasks WHERE stage='phase1' AND round=0").fetchone()["n"]
        _check("L1 round-0 phase1 fan-out == budget", r0 == BUDGET, f"phase1@round0={r0}, budget={BUDGET}")

        # L1b: no round collapsed to <=1 phase1 task, and all rounds ran
        per_round = c.execute(
            "SELECT round, COUNT(*) n FROM tasks WHERE stage='phase1' GROUP BY round ORDER BY round").fetchall()
        _check("L1b no round collapses to <=1 phase1; all rounds ran",
               len(per_round) == ROUNDS and all(row["n"] > 1 for row in per_round),
               ", ".join(f"r{row['round']}={row['n']}" for row in per_round))

        # L2: every round produced scored designs
        scored_by_round = {row["round"]: row["n"] for row in c.execute(
            "SELECT round, COUNT(*) n FROM designs WHERE status='scored' GROUP BY round").fetchall()}
        _check("L2 every round produced scored designs",
               all(scored_by_round.get(r, 0) > 0 for r in range(ROUNDS)),
               f"scored/round={scored_by_round}")

        # L3: >1 distinct score (a constant metric would collapse this to 1)
        distinct = c.execute("SELECT COUNT(DISTINCT score) n FROM designs "
                             "WHERE status='scored' AND score IS NOT NULL").fetchone()["n"]
        _check("L3 >1 distinct score (no constant-metric degeneracy)", distinct > 1,
               f"distinct scores={distinct}")

        # L4: filtering fires AND the loop produces survivors.
        # In landscape mode (plausibility_min_percentile=0.0) no quality filtering
        # is intentional — only the mutation-count floor applies, so n_filt may be 0.
        n_scored = c.execute("SELECT COUNT(*) n FROM designs WHERE status='scored'").fetchone()["n"]
        n_filt = c.execute("SELECT COUNT(*) n FROM designs WHERE status='filtered'").fetchone()["n"]
        _cfg = yaml.safe_load((REPO / "examples" / "egfr_scfv" / "campaign.yaml").read_text())
        landscape = float(_cfg.get("objectives", {}).get("filters", {}).get(
            "plausibility_min_percentile", 0.10)) <= 0.0
        l4_ok = n_scored > 0 and (n_filt > 0 or landscape)
        _check("L4 >=1 scored AND >=1 filtered", l4_ok,
               f"scored={n_scored}, filtered={n_filt}" +
               (" (landscape mode: 0 filtered expected)" if landscape else ""))

        # L5 (B1 logging): raw per-signal disagreement + provenance are persisted,
        # so every Phase-C transform is post-hoc on this table (no re-runs).
        import json as _json
        row = c.execute("SELECT metrics FROM designs WHERE status='scored' "
                        "AND metrics IS NOT NULL LIMIT 1").fetchone()
        md = _json.loads(row["metrics"]) if row else {}
        _check("L5 B1 logging: ensemble_spread + generation persisted",
               "ensemble_spread" in md and "generation" in md, f"keys={sorted(md)[:9]}")

        # L6 (review tooling): review.py surfaces the per-stage products the wet-lab
        # team reviews (sequences/scores/signals + the structure-file field).
        import review
        data = review.gather(db_path)
        _check("L6 review.py surfaces scored products (signals + structure) + proposed list",
               len(data["scored"]) > 0 and "ensemble_spread" in data["scored"][0]
               and "structure" in data["scored"][0] and len(data["proposed"]) > 0,
               f"scored={len(data['scored'])}, filtered={len(data['filtered'])}, "
               f"proposed={len(data['proposed'])}")
    finally:
        c.close()


def unit_checks():
    """Model-layer unit checks (mock helpers, no weights). Each fails on a stub
    that returns a constant / zeros / a non-varying value."""
    import math
    import statistics
    import models
    import scoring

    print("-- model-layer units --")

    # U2 (T11-model): antibody plausibility varies across sequences and is
    # deterministic per sequence.
    seqs = ["EVQLVESGGGLVQPGGSLRLSCAAS", "DIQMTQSPSSLSASVGDRVTITCRAS",
            "QVQLQQSGAELARPGASVKMSCKAS"]
    vals = [models.antibody_plausibility(s, {}, mock=True) for s in seqs]
    _check("U2 plausibility varies across sequences (std>0)",
           statistics.pstdev(vals) > 0, f"vals={vals}")
    _check("U2 plausibility deterministic per sequence",
           models.antibody_plausibility(seqs[0], {}, mock=True) == vals[0])

    # U1 (T12-emb): AntiBERTa2 embedding is deterministic per sequence, differs
    # across sequences, and has constant non-zero dimension (catches a stub that
    # returns zeros / a constant vector).
    e0a = models.antiberta2_embedding(seqs[0], {}, mock=True)
    e0b = models.antiberta2_embedding(seqs[0], {}, mock=True)
    e1 = models.antiberta2_embedding(seqs[1], {}, mock=True)
    _check("U1 embedding deterministic per sequence", e0a == e0b)
    _check("U1 embedding differs across sequences", e0a != e1)
    _check("U1 embedding constant non-zero dim", len(e0a) == len(e1) > 0
           and any(v != 0 for v in e0a), f"dim={len(e0a)}")

    # U9 (ensemble finite-safety): a missing/failed/unwired signal must be EXCLUDED
    # from the score -- never folded in as data. Guards the two leaks this fix closes:
    #   (1) NaN was scored as a PERFECT vote (_norm(nan)->1.0): a tool that fails to
    #       read the complex would rank a variant ABOVE one where it succeeded;
    #   (2) unwired tools (FoldX/dSASA) returned a deterministic-RANDOM mock
    #       number in real mode, swinging the composite and misdirecting refinement.
    real = {"esmif_ll": -1.2, "proteinmpnn_ll": -1.3, "plausibility": -0.6}
    s_real = scoring.score(real)
    s_nan  = scoring.score({**real, "proteinmpnn_ll_s492r": float("nan")})
    s_none = scoring.score({**real, "ddg_bind": None, "epitope_dsasa": None})
    _check("U9 NaN signal excluded (not scored as a perfect vote)", s_nan == s_real,
           f"real={s_real} nan={s_nan}")
    _check("U9 None/unwired signal excluded (no mock contamination)", s_none == s_real,
           f"real={s_real} none={s_none}")
    _check("U9 score over real signals is finite", math.isfinite(s_real) and s_real > 0, f"s={s_real}")

    # U10: ESM-2 PLL varies, is deterministic, and finite
    pll_vals = [models.esm2_pll(s, {}, mock=True) for s in seqs]
    _check("U10 esm2_pll varies across sequences", statistics.pstdev(pll_vals) > 0, f"vals={pll_vals}")
    _check("U10 esm2_pll deterministic per sequence",
           models.esm2_pll(seqs[0], {}, mock=True) == pll_vals[0])
    _check("U10 esm2_pll contributes to expression score",
           scoring.score({"esmif_ll": -1.2, "plm_ll": -1.5}) !=
           scoring.score({"esmif_ll": -1.2}),
           "plm_ll should change the expression axis")

    # U11: ThermoMPNN stability varies, is deterministic, enters stability axis
    stab_vals = [models.thermompnn_stability("x.pdb", ["A5V"], {}, mock=True) for s in seqs[:2]]
    _check("U11 thermompnn_stability varies (not constant)",
           models.thermompnn_stability("x.pdb", ["A5V"], {}, mock=True) !=
           models.thermompnn_stability("x.pdb", ["K7R"], {}, mock=True))
    s_no_stab = scoring.score({"esmif_ll": -1.2, "plausibility": -0.6})
    s_stab    = scoring.score({"esmif_ll": -1.2, "plausibility": -0.6, "ddg_stab": -1.5})
    _check("U11 ddg_stab activates stability axis (score changes)",
           s_stab != s_no_stab, f"no_stab={s_no_stab} stab={s_stab}")

    # U12: AbNatiV nativeness is in [0,1], varies, enters developability axis
    nat_vals = [models.ab_nativeness(s, {}, mock=True) for s in seqs]
    _check("U12 ab_nativeness in [0,1]", all(0.0 <= v <= 1.0 for v in nat_vals), f"vals={nat_vals}")
    _check("U12 ab_nativeness varies across sequences", statistics.pstdev(nat_vals) > 0)
    s_no_dev = scoring.score({"esmif_ll": -1.2})
    s_dev    = scoring.score({"esmif_ll": -1.2, "ab_nativeness": 0.8})
    _check("U12 ab_nativeness activates developability axis", s_dev != s_no_dev,
           f"no_dev={s_no_dev} dev={s_dev}")

    # U13: Boltz mock returns (iptm, pae) tuple with plausible ranges
    iptm_mock, pae_mock = models.boltz_iptm("QVQL", "LEEKKVC", "/tmp/boltz_test", {}, mock=True)
    _check("U13 boltz_iptm mock iptm in [0,1]",
           iptm_mock is not None and 0.0 <= iptm_mock <= 1.0, f"iptm={iptm_mock}")
    _check("U13 boltz_iptm mock pae > 0",
           pae_mock is not None and pae_mock > 0, f"pae={pae_mock}")
    _check("U13 boltz iptm enters affinity score",
           scoring.score({"esmif_ll": -1.2, "iptm": 0.85}) !=
           scoring.score({"esmif_ll": -1.2}), "iptm should change affinity axis")

    # U15: rosetta_relax_window mock returns the input path unchanged (no subprocess)
    relaxed = models.rosetta_relax_window("x.pdb", ["A5V", "K7R"], {}, mock=True)
    _check("U15 rosetta_relax_window mock returns input path", relaxed == "x.pdb",
           f"got={relaxed!r}")

    # U14: FoldX mock returns (ddg_bind, ddg_stab_foldx) and both enter scoring
    fb, fs, _ = models.foldx_scores("x.pdb", ["A5V", "K7R"], {}, mock=True)
    _check("U14 foldx_scores mock returns two finite floats",
           fb is not None and fs is not None and math.isfinite(fb) and math.isfinite(fs),
           f"ddg_bind={fb} ddg_stab_foldx={fs}")
    s_no_fx  = scoring.score({"esmif_ll": -1.2, "plausibility": -0.6})
    s_with_stab = scoring.score({"esmif_ll": -1.2, "plausibility": -0.6, "ddg_stab_foldx": -1.5})
    _check("U14 ddg_stab_foldx activates stability axis", s_with_stab != s_no_fx,
           f"no_foldx={s_no_fx} with_foldx={s_with_stab}")
    s_both_stab = scoring.score({"esmif_ll": -1.2, "plausibility": -0.6,
                                 "ddg_stab": -1.0, "ddg_stab_foldx": -2.0})
    _check("U14 ThermoMPNN + FoldX stability averaged when both present",
           s_both_stab != scoring.score({"esmif_ll": -1.2, "plausibility": -0.6, "ddg_stab": -1.0}),
           f"thermompnn_only vs both={s_both_stab}")

    # U16: foldx_scores_batch mock — one call, two variants, distinct results
    variants_b = [{"id": "v1", "muts": ["A5V", "K7R"]}, {"id": "v2", "muts": ["N9D"]}]
    batch_fx = models.foldx_scores_batch("x.pdb", variants_b, {}, mock=True)
    _check("U16 foldx_scores_batch mock returns entry for each variant",
           set(batch_fx.keys()) == {"v1", "v2"}, f"keys={set(batch_fx.keys())}")
    b1, b2 = batch_fx["v1"], batch_fx["v2"]
    _check("U16 foldx_scores_batch mock entries are 3-tuples with finite ddg_bind",
           len(b1) == 3 and b1[0] is not None and math.isfinite(b1[0]),
           f"v1={b1}")

    # U17: thermompnn_stability_batch mock — deduplication path, distinct results
    batch_th = models.thermompnn_stability_batch("x.pdb", variants_b, {}, mock=True)
    _check("U17 thermompnn_stability_batch mock returns entry for each variant",
           set(batch_th.keys()) == {"v1", "v2"}, f"keys={set(batch_th.keys())}")
    _check("U17 thermompnn_stability_batch results are finite",
           all(v is not None and math.isfinite(v) for v in batch_th.values()),
           f"values={batch_th}")

    # U18: phase2_batch mock returns one score task per variant
    import stages
    fake_task_b = {
        "id": "tbatch0",
        "stage": "phase2_batch",
        "round": 0,
        "payload": {
            "variants": [
                {"id": "vb1", "muts": ["A5V", "K7R"], "seq": "A5V,K7R",
                 "metrics": {"n_mut": 2}, "round": 0, "parent": None, "origin": "extend_seed"},
                {"id": "vb2", "muts": ["N9D", "E10Q"], "seq": "N9D,E10Q",
                 "metrics": {"n_mut": 2}, "round": 0, "parent": None, "origin": "extend_seed"},
            ]
        },
    }
    successors_b = stages.phase2_batch(fake_task_b, {"parent": {"heavy_chain": "F",
                                                                   "vh_length": 120}},
                                        None, mock=True)
    _check("U18 phase2_batch mock yields one score task per variant",
           len(successors_b) == 2 and all(s == "score" for s, _ in successors_b),
           f"got={[(s, p.get('variant')) for s, p in successors_b]}")
    _check("U18 phase2_batch mock attaches esmif_ll to each variant",
           all("esmif_ll" in p["metrics"] for _, p in successors_b),
           f"metrics keys={[list(p['metrics'].keys()) for _, p in successors_b]}")

    # U19: tool wiring (core models share one interpreter, no per-tool envs, no hardcoded paths; containers only via pipeline/containers.py)
    import common, models
    _old = {k: os.environ.pop(k, None) for k in ("BL_PYTHON", "BL_OFFLINE")}
    try:
        _check("U19 tool_python defaults to the running interpreter",
               common.tool_python() == sys.executable, common.tool_python())
        _check("U19 all model tools share ONE interpreter (only rosetta/boltz may differ)",
               len({v for k, v in models._TOOL_PYTHON.items() if k not in ("rosetta", "boltz")}) == 1,
               {k: v for k, v in models._TOOL_PYTHON.items()})
        _env = common.tool_env()
        _check("U19 tool_env puts the env bin dir first on PATH (hmmscan for AbNatiV)",
               _env["PATH"].split(os.pathsep)[0] == os.path.dirname(sys.executable), _env["PATH"][:80])
        _lib = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "lib")
        _check("U19 tool_env puts the env lib/ first on LD_LIBRARY_PATH (system libstdc++ shadowing)",
               (not os.path.isdir(_lib)) or _env.get("LD_LIBRARY_PATH", "").split(os.pathsep)[0] == _lib,
               _env.get("LD_LIBRARY_PATH", "")[:80])
        _check("U19 tool_env exports tool checkouts",
               _env["THERMOMPNN_DIR"] == str(common.THERMOMPNN_DIR)
               and _env["BL_PROTEINMPNN_DIR"] == str(common.PROTEINMPNN_DIR))
        _check("U19 offline flags are off by default", "TRANSFORMERS_OFFLINE" not in _env
               or os.environ.get("TRANSFORMERS_OFFLINE") == _env["TRANSFORMERS_OFFLINE"])
        os.environ["BL_OFFLINE"] = "1"
        _check("U19 BL_OFFLINE=1 sets offline flags", common.tool_env().get("HF_HUB_OFFLINE") == "1")
        os.environ["BL_PYTHON"] = "/opt/x/bin/python"
        _check("U19 BL_PYTHON overrides the interpreter", common.tool_python() == "/opt/x/bin/python")
    finally:
        for k, v in _old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    _check("U19 site_cfg: explicit `site`, legacy `rosa`, else first entry",
           common.site_cfg({"site": "a", "sites": {"a": {"x": 1}, "rosa": {"x": 2}}})["x"] == 1
           and common.site_cfg({"sites": {"rosa": {"x": 2}, "b": {"x": 3}}})["x"] == 2
           and common.site_cfg({"sites": {"default": {"x": 4}}})["x"] == 4
           and common.site_cfg({}) == {})
    import glob as _glob, re as _re
    # Personal / cluster-specific paths must not appear in code, scripts, configs or job templates.
    _root = str(common.REPO_ROOT)
    _scan = []
    for _pat in ("pipeline/*.py", "pipeline/*.sh", "tools/scripts/*.py", "slurm/*.sbatch",
                 "config/*.yaml", "examples/*/*.yaml", "control/*.yaml", "tests/*.py"):
        _scan += _glob.glob(os.path.join(_root, _pat))
    _pat_bad = _re.compile(r"/fs/[a-z0-9]+/|/user/[a-z]|/cm/shared|/home/[a-z]|/proj/"
                           r"|singularity exec|BL_CONTAINERS|CONTAINERS_DIR|singularity_binds")
    _bad = []
    for _f in _scan:
        if os.path.basename(_f) == "selftest.py":
            continue
        _m = _pat_bad.search(open(_f).read())
        if _m:
            _bad.append(f"{os.path.relpath(_f, _root)}: {_m.group(0)}")
    _check("U19 no hardcoded personal/cluster paths or singularity left (code, scripts, configs, sbatch)",
           not _bad, _bad)

    # U20: stale-claim recovery (a dead pilot must not wedge the round forever)
    from taskdb import TaskDB as _TDB
    with tempfile.TemporaryDirectory() as _td:
        _db = _TDB(Path(_td) / "t.sqlite")
        _db.enqueue("t_old", "phase2_batch", {"variants": []}, 0)
        _db.enqueue("t_new", "phase2_batch", {"variants": []}, 0)
        _db.claim(["phase2_batch"], "w1"); _db.claim(["phase2_batch"], "w2")
        with _db._conn() as _c:   # back-date one claim by 10 h (simulates a pilot killed at walltime)
            _c.execute("UPDATE tasks SET ts=ts-36000 WHERE id='t_old'")
        _check("U20 requeue_stale returns only the orphaned claim", _db.requeue_stale(6 * 3600) == 1)
        _check("U20 requeued task is claimable again, fresh claim untouched",
               (_db.claim(["phase2_batch"], "w3") or {}).get("id") == "t_old"
               and _db.stage_counts().get("phase2_batch/claimed") == 2
               and _db.requeue_stale(6 * 3600) == 0)

    # U21: an ABSENT axis is dropped (weights renormalize); a genuine 0.0 stays a vote
    _base = {"esmif_ll": -1.0, "proteinmpnn_ll": -1.0, "ddg_stab": -1.0}
    _check("U21 no expression signal -> axis absent, not a zero vote",
           scoring._expression(_base) is None
           and scoring.score(_base) == round(
               (0.50 * scoring._affinity_wt(_base) + 0.15 * scoring._stability(_base)) / 0.65, 4))
    _check("U21 worst-case nativeness (0.0 axis) is penalized, not silently dropped",
           scoring._developability({"ab_nativeness": 0.4}) == 0.0
           and scoring.score({**_base, "ab_nativeness": 0.4}) < scoring.score({**_base, "ab_nativeness": 0.9}))

    # U22: stuck-design detection -- a phase2_queued design with no live task is recovered
    # (bounded retries), one still covered by a queued/claimed task is left alone
    import orchestrator as _orch
    import common
    from taskdb import PHASE2_QUEUED as _PQ, PHASE1_DONE as _P1, PHASE2_FAILED as _PF
    with tempfile.TemporaryDirectory() as _td:
        _db = _TDB(Path(_td) / "s.sqlite")
        for _i in ("live", "dead", "scoreq"):
            _db.upsert_design({"id": _i, "round": 0, "seq": "A1V", "metrics": {}, "status": _PQ})
        _db.enqueue("b1", "phase2_batch", {"variants": [{"id": "live"}]}, 0)
        _db.enqueue("sc", "score", {"variant": "scoreq"}, 0)
        _db.enqueue("b0", "phase2_batch", {"variants": [{"id": "dead"}]}, 0)
        with _db._conn() as _c:   # b0 failed (its design is orphaned); age every design past the grace
            _c.execute("UPDATE tasks SET status='failed' WHERE id='b0'")
            _c.execute("UPDATE designs SET ts=ts-7200")
        _ids = [o["id"] for o in _db.stuck_designs(1800)]
        _check("U22 only the design with no live task is stuck", _ids == ["dead"], _ids)
        _check("U22 age grace: a fresh orphan is not reported", _db.stuck_designs(10 * 3600) == [])
        _check("U22 requeue -> back in pool with retry counted",
               _db.requeue_stuck_designs(["dead"], 2) == (1, 0)
               and _db.top_phase1_ready(5)[0]["metrics"].get("p2_retries") == 1)
        for _ in range(2):   # simulate the orchestrator re-injecting it and the batch dying again
            _db.set_design_status("dead", _PQ)
            with _db._conn() as _c:
                _c.execute("UPDATE designs SET ts=ts-7200 WHERE id='dead'")
            _r = _db.requeue_stuck_designs(["dead"], 2)
        _check("U22 gives up after max_retries (phase2_failed, no infinite loop)",
               _r == (0, 1) and _db.n_designs(_PF) == 1)
        # orchestrator hook: warn mode leaves state alone, requeue mode recovers; report is written
        _db.upsert_design({"id": "d2", "round": 0, "seq": "A1V", "metrics": {}, "status": _PQ})
        with _db._conn() as _c:
            _c.execute("UPDATE designs SET ts=ts-7200 WHERE id='d2'")
        _cfg = {"paths": {"work_dir": _td}, "stuck_action": "warn", "stuck_design_age_s": 1800}
        _check("U22 warn mode reports but changes nothing",
               _orch._check_stuck(_db, _cfg, 0, force=True) == 0 and _db.n_designs(_PQ) == 3)
        _cfg["stuck_action"] = "requeue"
        _check("U22 requeue mode recovers the orphan + writes stuck_report.json",
               _orch._check_stuck(_db, _cfg, 0, force=True) == 1
               and _db.n_designs(_PQ) == 2 and (Path(_td) / "stuck_report.json").exists())
        # batch ids must not repeat when the same designs are re-batched after a retry
        _t0 = common.design_id("phase2_batch_inject", 0, "x")
        _t1 = common.design_id("phase2_batch_inject", 1, "x")
        _check("U22 retry batch gets a fresh task id (not swallowed by INSERT OR IGNORE)", _t0 != _t1)

    # U23: per-site sbatch overrides reach submit_pilots.sh (no need to edit the .sbatch files)
    import orchestrator as _orch2
    _calls = []
    _orig_run = _orch2.subprocess.run
    _orch2.subprocess.run = lambda cmd, **kw: _calls.append((cmd[-2:], (kw.get("env") or {}).get("BL_SBATCH_ARGS")))
    try:
        _orch2.keep_pilots({"sites": {"x": {"max_gpu_pilots": 2, "max_cpu_pilots": 1,
                           "sbatch_args": {"gpu": "--partition=g --gres=gpu:1"}}}}, 0, False, 0, db=None)
    finally:
        _orch2.subprocess.run = _orig_run
    _check("U23 sbatch_args from the site config reach submit_pilots.sh (gpu set, cpu empty)",
           _calls == [(["gpu", "2"], "--partition=g --gres=gpu:1"), (["cpu", "1"], "")], _calls)

    # U24: pilots must read the orchestrator's config (else they poll the default config's work_dir)
    _envs = []
    _orch2.subprocess.run = lambda cmd, **kw: _envs.append((kw.get("env") or {}).get("BL_CONFIG"))
    try:
        _orch2.keep_pilots({"_config_path": "config/e2e.yaml",
                            "sites": {"x": {"max_gpu_pilots": 1, "max_cpu_pilots": 1}}}, 0, False, 0, db=None)
    finally:
        _orch2.subprocess.run = _orig_run
    _want = str(Path("config/e2e.yaml").resolve())
    _check("U24 orchestrator passes its own config to pilots as absolute BL_CONFIG",
           _envs == [_want, _want], _envs)

    # U25: config validation catches real mistakes up front (and does not cry wolf on the shipped config)
    import copy
    import config_check
    _base = common.load_yaml(common.DEFAULT_CONFIG)

    def _cc(mut=None, mock=False):
        c = copy.deepcopy(_base)
        if mut:
            mut(c)
        return config_check.validate_config(c, mock=mock)

    _e, _w = _cc()
    _check("U25 shipped examples/egfr_scfv/campaign.yaml validates with no errors", not _e, _e)
    _e, _ = _cc(lambda c: c["parent"].update(heavy_chain="Z"))
    _check("U25 wrong antibody chain is an error that lists the available chains",
           any("'Z'" in m and "available" in m for m in _e), _e)
    _e, _ = _cc(lambda c: c["target"].update(antigen_chain=c["parent"]["heavy_chain"]))
    _check("U25 antibody chain == antigen chain is an error", any("different chains" in m for m in _e), _e)
    _e, _ = _cc(lambda c: c["parent"].update(vh_length=9999))
    _check("U25 vh_length longer than the chain is an error", any("vh_length" in m for m in _e), _e)
    _e, _ = _cc(lambda c: c["constraints"].update(min_mutations=9, max_mutations=3))
    _check("U25 min_mutations > max_mutations is an error", any("min_mutations" in m for m in _e), _e)
    _e, _ = _cc(lambda c: c["objectives"]["weights"].update(binding_wt=-1))
    _check("U25 negative objective weight is an error", any("weights" in m for m in _e), _e)
    _e, _w = _cc(lambda c: c["objectives"]["weights"].update(binding_wt=0.4))
    _check("U25 weights not summing to 1 only warn (scorer renormalizes)",
           not _e and any("sum to" in m for m in _w), (_e, _w))
    _e, _w = _cc(lambda c: c["target"].update(complex_pdb="input/does_not_exist.pdb"))
    _em, _wm = _cc(lambda c: c["target"].update(complex_pdb="input/does_not_exist.pdb"), mock=True)
    _check("U25 missing PDB: error in real mode, only a warning in mock mode",
           any("not found" in m for m in _e) and not _em and any("not found" in m for m in _wm), (_e, _em))
    _e, _ = _cc(lambda c: next(iter(c["sites"].values())).update(foldx_binary="/nonexistent/foldx"))
    _check("U25 FoldX path that is not an executable file is an error",
           any("FoldX" in m for m in _e), _e)
    _, _w = _cc(lambda c: c["pipeline"]["propose"]["esmif_dms"].update(exclude_positions=[9001, 9002]))
    _check("U25 exclude_positions outside the chain warn", any("exclude_positions" in m for m in _w), _w)
    _e, _ = _cc(lambda c: c["paths"].pop("work_dir"))
    _check("U25 missing paths.work_dir is reported (not a KeyError)", any("work_dir" in m for m in _e), _e)
    _e, _ = _cc(lambda c: next(iter(c["sites"].values())).update(scheduler="local", gpus=["a"]))
    _check("U25 local scheduler: gpus must be a list of indices", any("gpus" in m for m in _e), _e)
    _e, _ = _cc(lambda c: next(iter(c["sites"].values())).update(scheduler="local", gpus=[0, 1], max_gpu_pilots=None))
    _check("U25 local scheduler does not require the SLURM pilot caps", not _e, _e)

    # U26: local (non-SLURM) scheduler -- worker pool, GPU pinning, restart, cleanup (fake Popen, no processes)
    _spawned = []

    class _FakeProc:
        pid = None                                   # not an int -> cleanup uses terminate()/kill()

        def __init__(self, cmd, env=None, **kw):
            self.cmd, self.env, self.returncode = cmd, env, None
            _spawned.append(self)

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        kill = terminate

    def _local_cfg(site, tmp):
        return {"_config_path": "config/x.yaml", "paths": {"work_dir": tmp}, "sites": {"s": site}}

    _real_popen = _orch2.subprocess.Popen
    _orch2.subprocess.Popen = _FakeProc
    try:
        _tmp = tempfile.mkdtemp()
        _orch2._LOCAL_SLOTS.clear()
        _c = _local_cfg({"scheduler": "local", "gpus": [0, 1]}, _tmp)
        _orch2.keep_pilots(_c, 0, False, 0, db=None)
        _roles = [p.cmd[p.cmd.index("--role") + 1] for p in _spawned]
        _check("U26 2 GPUs -> two gpu workers + one cpu worker, pinned via CUDA_VISIBLE_DEVICES",
               _roles == ["gpu", "gpu", "cpu"] and [p.env["CUDA_VISIBLE_DEVICES"] for p in _spawned] == ["0", "1", ""],
               (_roles, [p.env["CUDA_VISIBLE_DEVICES"] for p in _spawned]))
        _check("U26 workers get the orchestrator's config as an absolute --config and run in real mode",
               all(p.cmd[p.cmd.index("--config") + 1] == str(Path("config/x.yaml").resolve())
                   and "--mock" not in p.cmd for p in _spawned), [p.cmd for p in _spawned][:1])
        _orch2.keep_pilots(_c, 0, False, 0, db=None)
        _check("U26 a second top-up with all workers alive spawns nothing", len(_spawned) == 3, len(_spawned))
        _spawned[1].returncode = 1                   # worker on GPU 1 dies
        _orch2.keep_pilots(_c, 0, False, 0, db=None)
        _check("U26 a dead worker is restarted on the same GPU",
               len(_spawned) == 4 and _spawned[3].env["CUDA_VISIBLE_DEVICES"] == "1", len(_spawned))
        _orch2._stop_local_workers()
        _check("U26 stopping terminates every live worker", all(p.poll() is not None for p in _spawned))

        _spawned.clear(); _orch2._LOCAL_SLOTS.clear()
        _orch2.keep_pilots(_local_cfg({"scheduler": "local", "gpus": [3]}, _tmp), 0, False, 0, db=None)
        _roles1 = [p.cmd[p.cmd.index("--role") + 1] for p in _spawned]
        _check("U26 one GPU -> a gpu worker on it plus a separate cpu worker (so scoring is never starved)",
               _roles1 == ["gpu", "cpu"] and [p.env["CUDA_VISIBLE_DEVICES"] for p in _spawned] == ["3", ""],
               (_roles1, [p.env["CUDA_VISIBLE_DEVICES"] for p in _spawned]))
        _spawned.clear(); _orch2._LOCAL_SLOTS.clear()
        _orch2.keep_pilots(_local_cfg({"scheduler": "local", "gpus": []}, _tmp), 0, False, 0, db=None)
        _check("U26 no GPU -> one CPU-only `all` worker (CUDA hidden)",
               len(_spawned) == 1 and _spawned[0].env["CUDA_VISIBLE_DEVICES"] == "",
               [p.env["CUDA_VISIBLE_DEVICES"] for p in _spawned])

        _spawned.clear(); _orch2._LOCAL_SLOTS.clear()
        _c1 = _local_cfg({"scheduler": "local", "gpus": [0]}, _tmp)
        for _ in range(_orch2._MAX_LOCAL_RESTARTS + 4):  # a worker that dies instantly every time
            for _p in _spawned:
                _p.returncode = 1
            _orch2.keep_pilots(_c1, 0, False, 0, db=None)
        _check("U26 a crash-looping worker is restarted a bounded number of times (per worker slot)",
               len(_spawned) == 2 * (_orch2._MAX_LOCAL_RESTARTS + 1), len(_spawned))   # 2 slots: gpu + cpu

        _spawned.clear(); _orch2._LOCAL_SLOTS.clear()
        Path(_tmp, "control").mkdir(exist_ok=True)
        Path(_tmp, "control", "STOP").write_text("")
        _orch2.keep_pilots(_c1, 0, False, 0, db=None)
        _check("U26 no workers are started once STOP is requested", not _spawned, len(_spawned))
    finally:
        _orch2.subprocess.Popen = _real_popen
        _orch2._LOCAL_SLOTS.clear()
    _check("U26 scheduler resolution: --scheduler > site setting > slurm",
           _orch2._scheduler({"sites": {"s": {"scheduler": "local"}}}) == "local"
           and _orch2._scheduler({"sites": {"s": {}}}) == "slurm"
           and _orch2._scheduler({"_scheduler_override": "slurm", "sites": {"s": {"scheduler": "local"}}}) == "slurm")

    # U27: the `bindopt` CLI -- init writes a valid config, report/status read a campaign, steering files
    import contextlib
    import csv as _csv
    import io
    import shutil as _shutil
    import bindopt
    from taskdb import TaskDB as _TaskDB
    _ctmp = Path(tempfile.mkdtemp())
    _old_campaigns = bindopt.CAMPAIGNS
    bindopt.CAMPAIGNS = _ctmp / "campaigns"

    def _cli(*argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                rc = bindopt.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, buf.getvalue()

    try:
        _pdb = str(common.REPO_ROOT / "examples" / "egfr_scfv" / "complex_relaxed.pdb")
        _rc, _out = _cli("init", "--pdb", _pdb, "--antibody-chain", "F", "--antigen-chain", "A", "--name", "t")
        _cfgp = bindopt.CAMPAIGNS / "t" / "campaign.yaml"
        _gen = common.load_yaml(_cfgp) if _cfgp.exists() else {}
        _ex = _gen.get("pipeline", {}).get("propose", {}).get("esmif_dms", {}).get("exclude_positions")
        _check("U27 bindopt init: writes a config that validates, detects chain/VH/scFv linker",
               _rc == 0 and _gen.get("parent", {}).get("heavy_chain") == "F"
               and _gen["parent"]["vh_length"] == 119 and _ex == list(range(119, 136)),
               (_rc, _gen.get("parent"), _ex))
        _e, _ = config_check.validate_config(_gen)
        _check("U27 bindopt init: the generated config passes validate_config", not _e, _e)
        _rc2, _ = _cli("init", "--pdb", _pdb, "--antibody-chain", "Z", "--antigen-chain", "A", "--name", "t2")
        _check("U27 bindopt init: unknown chain is refused (nothing written)",
               _rc2 == 2 and not (bindopt.CAMPAIGNS / "t2").exists(), _rc2)
        _rc3, _ = _cli("init", "--pdb", _pdb, "--antibody-chain", "F", "--antigen-chain", "A", "--name", "t")
        _check("U27 bindopt init: refuses to overwrite an existing config without --force", _rc3 == 2, _rc3)

        _wd = common.work_dir(_gen)
        _by_num, _res = bindopt._parent_residues(_gen)
        _db = _TaskDB(_wd / "state" / "taskdb.sqlite")
        _wt5 = _by_num[5]
        _mut = "A" if _wt5 != "A" else "G"
        for _i, _sc in enumerate((0.9, 0.8, 0.7)):
            _db.upsert_design({"id": f"d{_i}", "round": 0, "origin": "esmif_dms", "seq": f"{_wt5}5{_mut}",
                               "metrics": {"n_mut": 1, "esmif_ll": -1.0}, "score": _sc, "status": "scored"})
        _rc, _out = _cli("status")
        _check("U27 bindopt status: shows designs and the best list (config found without --config)",
               _rc == 0 and "scored=3" in _out and "best designs" in _out, _out[-300:])
        _rc, _out = _cli("report", "--top", "5")
        _rep = _wd / "report"
        _fa = (_rep / "designs.fasta").read_text().split(">")[1:] if (_rep / "designs.fasta").exists() else []
        _rows = list(_csv.DictReader(open(_rep / "top_designs.csv"))) if (_rep / "top_designs.csv").exists() else []
        _pseq = _fa[0].split("\n")[1] if _fa else ""
        _dseq = _fa[1].split("\n")[1] if len(_fa) > 1 else ""
        _idx5 = [r[0] for r in _res].index(5)
        _check("U27 bindopt report: top_designs.csv + designs.fasta with the mutation applied to the parent",
               _rc == 0 and len(_rows) == 3 and len(_fa) == 4 and _rows[0]["mutations"] == f"{_wt5}5{_mut}"
               and _dseq[_idx5] == _mut and _dseq[:_idx5] == _pseq[:_idx5] and _dseq[_idx5 + 1:] == _pseq[_idx5 + 1:],
               (_rc, len(_rows), len(_fa)))
        _cli("stop"); _cli("pause")
        _ok = (_wd / "control" / "STOP").exists() and (_wd / "control" / "PAUSE").exists()
        _cli("resume")
        _check("U27 bindopt stop/pause/resume create and remove the control files",
               _ok and not (_wd / "control" / "PAUSE").exists() and (_wd / "control" / "STOP").exists())
    finally:
        bindopt.CAMPAIGNS = _old_campaigns
        _shutil.rmtree(_ctmp, ignore_errors=True)

    # U28: container runner (pipeline/containers.py) -- exercised with fake runtimes, no container tool needed
    import containers as _ct
    _fake = {"apptainer": "/x/apptainer", "docker": "/x/docker"}.get
    _check("U28 runtime order: apptainer before singularity/docker/podman",
           _ct.find_runtime({}, which=_fake) == "apptainer"
           and _ct.find_runtime({}, which={"docker": "d", "podman": "p"}.get) == "docker"
           and _ct.find_runtime({}, which=lambda _n: None) is None)
    _check("U28 BL_CONTAINER_RUNTIME forces a runtime",
           _ct.find_runtime({"BL_CONTAINER_RUNTIME": "docker"}, which=_fake) == "docker"
           and _ct.find_runtime({"BL_CONTAINER_RUNTIME": "podman"}, which=_fake) is None)
    try:
        _ct.find_runtime({"BL_CONTAINER_RUNTIME": "lxc"}, which=_fake)
        _bad_rt = False
    except _ct.ContainerError:
        _bad_rt = True
    _check("U28 unknown BL_CONTAINER_RUNTIME raises ContainerError", _bad_rt)
    _cache = Path("/c")
    _img = "docker://ghcr.io/o/tool:latest"
    _check("U28 sif path is derived from the image reference; a .sif path is used as is",
           _ct.sif_path(_img, _cache) == Path("/c/ghcr.io_o_tool_latest.sif")
           and _ct.sif_path("/data/t.sif", _cache) == Path("/data/t.sif"), _ct.sif_path(_img, _cache))
    _a = _ct.build_command("singularity", _img, ["boltz", "predict", "x.yaml"], gpu=True,
                           binds=["/w", "/w", "/ref:/ref:ro"], env={"BL_OFFLINE": "1"}, workdir="/w", cache=_cache)
    _check("U28 sif-runtime command: --nv, deduped identity binds, ro mode, env, pwd, sif, then the command",
           _a[:3] == ["singularity", "exec", "--cleanenv"] and "--nv" in _a
           and _a.count("--bind") == 2 and "/ref:/ref:ro" in _a and "BL_OFFLINE=1" in _a
           and _a[_a.index("--pwd") + 1] == "/w"
           and _a[-4:] == ["/c/ghcr.io_o_tool_latest.sif", "boltz", "predict", "x.yaml"], _a)
    _d = _ct.build_command("docker", _img, ["boltz", "predict"], gpu=True, binds=["/w"], cache=_cache)
    _check("U28 docker command: --rm, --gpus all, -v, entrypoint cleared, OCI ref without scheme",
           _d[:3] == ["docker", "run", "--rm"] and ["--gpus", "all"] == _d[3:5]
           and _d[_d.index("--entrypoint") + 1] == "boltz" and _d[-2:] == ["ghcr.io/o/tool:latest", "predict"], _d)
    try:
        _ct.build_command("docker", "/data/t.sif", ["x"])
        _sif_docker = False
    except _ct.ContainerError:
        _sif_docker = True
    _check("U28 docker refuses a .sif image", _sif_docker)
    _check("U28 pull command: sif runtimes pull to the cache path, docker pulls the ref",
           _ct.pull_command("apptainer", _img, _cache) == ["apptainer", "pull", "/c/ghcr.io_o_tool_latest.sif", _img]
           and _ct.pull_command("podman", _img, _cache) == ["podman", "pull", "ghcr.io/o/tool:latest"])
    _calls = []

    def _fake_run(argv, **_kw):
        _calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "ok", "")
    _cfg_t = {"paths": {"work_dir": "/tmp/_bl_selftest_work"},
              "tools": {"boltz2": {"image": _img, "gpu": True, "binds": ["/lic"], "env": {"A": "1"}}}}
    _r = _ct.run_tool(_cfg_t, "boltz2", ["boltz", "--version"], runner=_fake_run, which=_fake,
                      environ={"CUDA_VISIBLE_DEVICES": "1"})
    _check("U28 run_tool: config image/gpu/binds/env reach the command, CUDA_VISIBLE_DEVICES passed through",
           _r.stdout == "ok" and _calls and _calls[0][0] == "apptainer" and "--nv" in _calls[0]
           and "/lic:/lic" in _calls[0] and "A=1" in _calls[0] and "CUDA_VISIBLE_DEVICES=1" in _calls[0]
           and str(common.REPO_ROOT) + ":" + str(common.REPO_ROOT) in _calls[0], _calls)
    try:
        _ct.ensure_image(_cfg_t, "boltz2", pull=False, which=_fake, environ={"BL_CONTAINER_CACHE": "/nonexistent_c"})
        _miss = False
    except _ct.ContainerError as _e:
        _miss = "bindopt pull" in str(_e)
    _check("U28 missing image without pull=True gives an actionable error", _miss)
    try:
        _ct.run_tool({"tools": {}}, "nope", ["x"], runner=_fake_run, which=_fake)
        _undef = False
    except _ct.ContainerError as _e:
        _undef = "tools.nope.image" in str(_e)
    _check("U28 undefined tool gives an actionable error", _undef)

    # U29: bug fixes found by the SKEMPI / Boltz benchmarks
    _sd = str(Path(common.REPO_ROOT) / "tools" / "scripts")
    sys.path.insert(0, _sd)
    try:
        import pdbclean as _pc
        _tmp29 = Path(tempfile.mkdtemp())
        _pdb = _tmp29 / "m.pdb"
        _pdb.write_text(
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
            "HETATM    2  N   SEP A   2       1.000   0.000   0.000  1.00  0.00           N\n"
            "HETATM    3  CA  SEP A   2       2.000   0.000   0.000  1.00  0.00           C\n"
            "HETATM    4  O   HOH A 101       9.000   9.000   9.000  1.00  0.00           O\n"
            "END\n")
        _clean = Path(_pc.sanitized(str(_pdb), str(_tmp29)))
        _txt = _clean.read_text()
        _check("U29 pdbclean: modified residue renamed to its parent and written as ATOM, water dropped",
               _clean != _pdb and "ATOM      2  N   SER A   2" in _txt and "HOH" not in _txt and "SEP" not in _txt
               and "HETATM" not in _txt, _txt)
        _plain = _tmp29 / "p.pdb"
        _plain.write_text("ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\nEND\n")
        _check("U29 pdbclean: a PDB without HETATM is returned unchanged (same path)",
               _pc.sanitized(str(_plain), str(_tmp29)) == str(_plain))
        import seqmut as _bpm
        _check("U29 ProteinMPNN apply_muts: matching residue is mutated",
               _bpm.apply_muts("ACDEF", ["C2W"]) == "AWDEF")
        _check("U29 ProteinMPNN apply_muts: wrong original residue is REFUSED (None), not mutated",
               _bpm.apply_muts("ACDEF", ["D2W"]) is None and _bpm.apply_muts("ACDEF", ["C9W"]) is None)
        _check("U29 ProteinMPNN apply_muts: positions skip gaps (k-th non-gap residue)",
               _bpm.apply_muts("A-CDEF", ["C2W"]) == "A-WDEF")
    finally:
        sys.path.remove(_sd)
    _bt = Path(tempfile.mkdtemp())
    (_bt / "in").mkdir()
    (_bt / "msa").mkdir()
    (_bt / "msa" / "a.a3m").write_text(">q\nAAAA\n")
    (_bt / "in" / "x.yaml").write_text(f"version: 1\nsequences:\n  - protein:\n      msa: {_bt}/msa/a.a3m\n")
    _ab = _ct.auto_binds(["boltz", "predict", str(_bt / "in" / "x.yaml"), "--cache=/usr/share", "--n", "3"])
    _check("U29 container auto_binds: the input's folder AND folders named inside the YAML are bound; "
           "system paths and plain words are not",
           str(_bt / "in") in _ab and str(_bt / "msa") in _ab and not any(b.startswith("/usr") for b in _ab), _ab)
    _ab2 = _ct.auto_binds(["tool", str(_bt)])
    _check("U29 container auto_binds: nested folders collapse into the enclosing one", _ab2 == [str(_bt)], _ab2)

    # U30: the core container image (docker/Dockerfile) as the workers' interpreter -- fake runtimes only
    import shlex as _shlex
    _w30 = "/tmp/_bl_selftest_work"
    _site = lambda v: {"paths": {"work_dir": _w30}, "sites": {"d": {"container": v}}}
    _check("U30 core_spec: off unless enabled; true / image / mapping enable it; override beats the site; "
           "false beats $BL_CORE_IMAGE",
           _ct.core_spec(_site(None), {}) is None and _ct.core_spec(_site(False), {}) is None
           and _ct.core_spec(_site(True), {})["image"] == _ct.CORE_IMAGE
           and _ct.core_spec(_site("docker://r/i:1"), {})["image"] == "docker://r/i:1"
           and _ct.core_spec(_site({"binds": ["/b"]}), {})["image"] == _ct.CORE_IMAGE
           and _ct.core_spec(dict(_site(False), _container_override="x.sif"), {})["image"] == "x.sif"
           and _ct.core_spec(_site(None), {"BL_CORE_IMAGE": "e.sif"})["image"] == "e.sif"
           and _ct.core_spec(_site(False), {"BL_CORE_IMAGE": "e.sif"}) is None)
    _wk = ["python", "pipeline/worker.py", "--role", "gpu"]
    _cc = _ct.core_command(_site(True), _wk, gpu=True, env={"CUDA_VISIBLE_DEVICES": "1"},
                           runtime="singularity", environ={"BL_OFFLINE": "1", "BL_CACHE": "/wcache"})
    _check("U30 core_command: --cleanenv --nv, repo + work dir bound, offline/cache/GPU handed over, "
           "runs python from the image in the repo",
           _cc[:4] == ["singularity", "exec", "--cleanenv", "--nv"]
           and f"{common.REPO_ROOT}:{common.REPO_ROOT}" in _cc and f"{_w30}:{_w30}" in _cc
           and "BL_OFFLINE=1" in _cc and "BL_CACHE=/wcache" in _cc and "CUDA_VISIBLE_DEVICES=1" in _cc
           and "--pwd" in _cc and _cc[-4:] == _wk and _cc[-5].endswith(".sif"), _cc)
    _cpu = _ct.core_command(_site(True), _wk, gpu=False, runtime="apptainer", environ={})
    _check("U30 core_command: no --nv for CPU workers", "--nv" not in _cpu and _cpu[0] == "apptainer")
    _dk = _ct.core_command(_site("docker://r/i:1"), _wk, gpu=True, runtime="docker", environ={})
    _check("U30 core_command: docker form keeps the OCI ref and clears the entrypoint",
           _dk[:3] == ["docker", "run", "--rm"] and "--gpus" in _dk and "r/i:1" in _dk and "--entrypoint" in _dk)
    _tmpw = Path(tempfile.mkdtemp(prefix="bl sp "))      # a path with a space must survive the sbatch round trip
    _pf = _ct.core_prefix(_site({"binds": [str(_tmpw)]}), ["--config", str(_tmpw / "c.yaml")],
                          gpu=True, runtime="singularity", environ={})
    _check("U30 core_prefix: ends at the image; docker is refused for SLURM pilots",
           _pf[-1].endswith(".sif") and "--nv" in _pf, _pf)
    try:
        _ct.core_prefix(_site(True), [], runtime="docker", environ={})
        _dref = False
    except _ct.ContainerError:
        _dref = True
    _check("U30 core_prefix: docker is refused for SLURM pilots", _dref)
    _rt = subprocess.run(["bash", "-c", 'BL_WORKER_PREFIX="$1"; eval "RUN=($BL_WORKER_PREFIX python)"; printf "%s\\n" "${RUN[@]}"',
                          "_", _shlex.join(_pf)], capture_output=True, text=True)
    _check("U30 the prefix survives the sbatch template's eval token for token (spaces included)",
           _rt.returncode == 0 and _rt.stdout.splitlines() == _pf + ["python"], _rt.stderr or _rt.stdout[-300:])
    _shutil.rmtree(_tmpw, ignore_errors=True)
    _bad_sb = []
    for _sb in ("pilot_gpu", "pilot_cpu", "pilot_mpcg"):
        _f = Path(common.REPO_ROOT) / "slurm" / f"{_sb}.sbatch"
        _t = _f.read_text()
        if subprocess.run(["bash", "-n", str(_f)]).returncode != 0 or "BL_WORKER_PREFIX" not in _t \
                or 'BL_PYTHON:-${_DEFAULT_PYTHON}' not in _t:
            _bad_sb.append(_sb)
    _check("U30 pilot templates: valid bash, core-image launch present, conda launch kept", not _bad_sb, _bad_sb)

    import config_check as _cck
    _old_env = {k: os.environ.get(k) for k in ("BL_CONTAINER_RUNTIME", "BL_CONTAINER_CACHE", "PATH")}
    _cache30 = Path(tempfile.mkdtemp())
    _bin30 = Path(tempfile.mkdtemp())                    # fake runtime executables so the check needs no real one
    for _rtn in ("docker", "singularity"):
        (_bin30 / _rtn).write_text("#!/bin/sh\nexit 0\n")
        (_bin30 / _rtn).chmod(0o755)
    os.environ["PATH"] = f"{_bin30}{os.pathsep}{os.environ.get('PATH', '')}"
    try:
        _base = {"paths": {"work_dir": _w30}, "sites": {"d": {"container": True, "scheduler": "slurm",
                                                                "max_gpu_pilots": 1, "max_cpu_pilots": 1}}}
        _msgs = lambda c, sch: [m for m in _cck.validate_config(c, scheduler=sch)[0]
                                if "image" in m or "runtime" in m or "docker" in m]
        os.environ["BL_CONTAINER_CACHE"] = str(_cache30)
        os.environ["BL_CONTAINER_RUNTIME"] = "docker"
        _m1 = _msgs(_base, "slurm")
        os.environ["BL_CONTAINER_RUNTIME"] = "singularity"
        _m2 = _msgs(_base, "slurm")
        (_cache30 / "ghcr.io_noahrick1_bindopt_latest.sif").write_text("x")
        _m3 = _msgs(_base, "slurm")
        _m4 = _msgs(dict(_base, _container_override=False), "slurm")
    finally:
        for _k, _v in _old_env.items():
            os.environ.pop(_k, None) if _v is None else os.environ.__setitem__(_k, _v)
        _shutil.rmtree(_cache30, ignore_errors=True)
        _shutil.rmtree(_bin30, ignore_errors=True)
    _check("U30 validate_config: docker + SLURM refused; missing image says `bindopt pull`; present image passes; "
           "container off is silent",
           any("SLURM pilots need apptainer or singularity" in m for m in _m1)
           and any("bindopt pull" in m for m in _m2) and not _m3 and not _m4, (_m1, _m2, _m3, _m4))

    import io as _io
    import contextlib as _cl
    _subs = []
    for _cmd in ("pull", "weights", "run", "doctor", "demo"):
        _buf = _io.StringIO()
        try:
            with _cl.redirect_stdout(_buf):
                bindopt.main([_cmd, "--help"])
        except SystemExit:
            pass
        _subs.append(_cmd if ("--container" in _buf.getvalue() or "--container" in _buf.getvalue().replace("\n", " ")) else None)
    _check("U30 bindopt: pull, weights, run, doctor and demo all take --container", all(_subs), _subs)

    print("-- Phase A/C handling units --")

    # U4 (A1 calibrate): Spearman/AUROC plumbing on synthetic monotonic data.
    import calibrate
    try:
        calibrate._self_check()
        _check("U4 calibrate self-check (spearman/auroc on synthetic)", True)
    except Exception as e:  # noqa: BLE001
        _check("U4 calibrate self-check (spearman/auroc on synthetic)", False, str(e))

    # U5 (A3 evolve): population search improves toward a target set.
    import evolve
    pool = [f"A{i}V" for i in range(1, 60)]
    target = set(pool[:8])
    best, log = evolve.evolve([], lambda m: -len(target ^ set(m)), pool, n_gen=10, seed=3)
    _check("U5 evolve improves best score across generations",
           log[-1]["best"] >= log[0]["best"] and best[0][1] >= log[0]["best"],
           f"gen0={log[0]['best']} -> genN={log[-1]['best']}")

    # U6 (C1/C4 selection): robust_select drops disrupted + prefers low-disagreement;
    # portfolio splits gate-aware.
    import selection
    variants = [
        {"variant": "v1", "muts": ["A5V", "K7R", "N9D", "S11T", "R13K"], "score": 0.80,
         "metrics": {"ensemble_spread": 0.30, "af2_pae": 8, "iptm": 0.8, "af2_ptm": 0.85, "esm2_pll": -1.5}},
        {"variant": "v2", "muts": ["A5V", "K7R", "N9D", "S11T", "R13Q"], "score": 0.82,
         "metrics": {"ensemble_spread": 0.05, "af2_pae": 7, "iptm": 0.8, "af2_ptm": 0.80, "esm2_pll": -2.0}},
        {"variant": "v3", "muts": ["W2A", "L4P", "G6S", "T8A", "M10K"], "score": 0.90,
         "metrics": {"ensemble_spread": 0.10, "af2_pae": 30, "iptm": 0.2}},  # disrupted (PAE tanked)
    ]
    rs = selection.robust_select(variants, k=5)
    _check("U6 robust_select drops structurally-disrupted variants",
           all(v["variant"] != "v3" for v in rs), [v["variant"] for v in rs])
    _check("U6 robust_select prefers low-disagreement (v2 over v1)",
           rs and rs[0]["variant"] == "v2", [v["variant"] for v in rs])
    port = selection.portfolio_select(variants, k=2, gate_fraction=0.5)
    _check("U6 portfolio returns a gate-aware slate",
           len(port["slate"]) >= 1 and "gate_safe" in port and "affinity_best" in port)

    # U7 (C3 combiner): refuses the held-out 19; learns to rank on synthetic external data.
    import combiner
    forbidden = next(iter(combiner.forbidden_keys()), None)
    if forbidden:
        try:
            combiner.train([{"key": forbidden, "cluster": "c", "kd_nM": 1.0,
                             "metrics": {"esmif_ll": -1}}])
            _check("U7 combiner refuses the held-out 19 (leakage guard)", False)
        except ValueError:
            _check("U7 combiner refuses the held-out 19 (leakage guard)", True)
    # Pairwise-label construction is pure-Python and testable here; the sklearn fit
    # + LOCO accuracy are validated on Linux (sklearn's native libs abort under this
    # Windows conda env), not in the mock self-test.
    X, y = combiner._pairs([[-1.0], [-2.0]], [1.0, 9.0])  # variant0: better LL, lower KD (tighter)
    _check("U7 combiner pairwise labels rank tighter-KD variant as the winner",
           len(X) == 2 and y == [1, 0], (X, y))

    # U31: StaB-ddG binding-affinity signal (optional; real model call is covered by verify_real.py)
    import copy as _cp31
    import config_check as _cfgc31
    import models as _m31
    import scoring as _sc31
    sys.path.insert(0, str(Path(common.REPO_ROOT) / "tools" / "scripts"))
    import seqmut as _sm31
    _vs = [{"id": "a", "muts": ["A1V"]}, {"id": "b", "muts": ["A1V", "K5R"]}]
    _r1 = _m31.stabddg_batch("x.pdb", _vs, {}, mock=True)
    _r2 = _m31.stabddg_batch("x.pdb", _vs, {}, mock=True)
    _check("U31 stabddg_batch (mock): deterministic, one float per variant, empty input -> {}",
           _r1 == _r2 and set(_r1) == {"a", "b"} and all(isinstance(v, float) for v in _r1.values())
           and _m31.stabddg_batch("x.pdb", [], {}, mock=True) == {}, _r1)
    _good = _sc31.score({"esmif_ll": -1.5, "stabddg": -2.0})
    _bad = _sc31.score({"esmif_ll": -1.5, "stabddg": 2.0})
    _none = _sc31.score({"esmif_ll": -1.5})
    _check("U31 scoring: a tighter predicted binding ddG scores higher; an absent signal renormalizes",
           _good > _bad and 0.0 <= _none <= 1.0, (_good, _bad, _none))
    _cs = {"A": "MKV", "B": "GGS"}
    _check("U31 mutate_concat: applied on the named chain, other chains and order untouched",
           _sm31.mutate_concat(_cs, ["A", "B"], "A", ["K2R"]) == "MRVGGS"
           and _sm31.mutate_concat({"B": "GGS"}, ["B"], "A", ["K2R"]) == "GGS")
    _check("U31 mutate_concat: a wrong original residue gives None (variant left unscored, not mis-scored)",
           _sm31.mutate_concat(_cs, ["A", "B"], "A", ["L2R"]) is None
           and _sm31.mutate_concat(_cs, ["A", "B"], "A", ["K9R"]) is None)
    _check("U31 stabddg_chains: scFv -> antibody side is the one chain; Fab -> heavy + light",
           _m31.stabddg_chains({"parent": {"heavy_chain": "F", "light_chain": None}, "target": {"antigen_chain": "A"}})
           == ("F", "F", "A")
           and _m31.stabddg_chains({"parent": {"heavy_chain": "H", "light_chain": "L"}, "target": {"antigen_chain": "A"}})
           == ("H", "HL", "A"))
    _base31 = common.load_config(common.DEFAULT_CONFIG)
    _c31 = _cp31.deepcopy(_base31); _c31.setdefault("pipeline", {})["use_stabddg"] = "yes"
    _e31, _ = _cfgc31.validate_config(_c31, mock=False)
    _check("U31 config_check: pipeline.use_stabddg must be a boolean",
           any("use_stabddg must be true or false" in m for m in _e31), _e31)
    _check("U31 install: tools/StaB-ddG is a registered submodule and batch_stabddg.py ships",
           "tools/StaB-ddG" in (Path(common.REPO_ROOT) / ".gitmodules").read_text()
           and (common.SCRIPTS_DIR / "batch_stabddg.py").exists())

    # U8 (T14 structure): coupling graph finds the <cutoff contact, not the far pair.
    import os as _os
    import tempfile as _tf
    import structure
    pdb = ("ATOM      1  CB  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
           "ATOM      2  CB  ALA A  10       5.000   0.000   0.000  1.00  0.00           C\n"
           "ATOM      3  CB  ALA B   1      50.000   0.000   0.000  1.00  0.00           C\n")
    fp = _os.path.join(_tf.mkdtemp(), "mini.pdb")
    open(fp, "w").write(pdb)
    g = structure.coupling_graph(fp, cutoff=9.0)
    _check("U8 coupling_graph finds the <9A pair and not the 50A pair",
           len(g) == 1 and g[0][2] == 5.0, g)


def report_checks(tmp: Path):
    """U32: `bindopt report` on the mock campaign, and `bindopt --version` vs CITATION.cff."""
    import re as _re
    r = subprocess.run([sys.executable, str(REPO / "pipeline" / "bindopt.py"), "report",
                        "--config", str(tmp / "campaign.yaml")], capture_output=True, text=True)
    rep = tmp / "binderloop" / "report"
    md = (rep / "report.md").read_text() if (rep / "report.md").exists() else ""
    _check("U32 bindopt report exits 0 and writes report.md, top_designs.csv and designs.fasta",
           r.returncode == 0 and bool(md) and (rep / "top_designs.csv").exists() and (rep / "designs.fasta").exists(),
           (r.stdout + r.stderr)[-300:])
    _check("U32 report.md says it is a shortlist, offers a diverse slate and flags mock data",
           "not a ranking of binding strength" in md and "Suggested slate to test" in md and "MOCK" in md)
    _check("U32 top_designs.csv uses `position`, not `rank`",
           (rep / "top_designs.csv").read_text().startswith("position,") if (rep / "top_designs.csv").exists() else False)
    v = subprocess.run([sys.executable, str(REPO / "pipeline" / "bindopt.py"), "--version"],
                       capture_output=True, text=True).stdout.strip()
    cff = _re.search(r"^version:\s*(\S+)", (REPO / "CITATION.cff").read_text(), _re.M)
    _check("U32 `bindopt --version` matches CITATION.cff", bool(cff) and v == f"bindopt {cff.group(1)}", (v, cff and cff.group(1)))


def main():
    print("== binder-loop self-test (mock) ==")
    with tempfile.TemporaryDirectory() as td:
        db = run_mock_loop(Path(td))
        print("-- loop integrity --")
        loop_checks(db)
        print("-- report and version --")
        report_checks(Path(td))
    unit_checks()
    print()
    if FAILURES:
        print(f"SELFTEST FAIL ({len(FAILURES)}): " + ", ".join(FAILURES))
        sys.exit(1)
    print("SELFTEST PASS")


if __name__ == "__main__":
    main()
