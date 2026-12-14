#!/usr/bin/env python3
"""Model layer for affinity maturation -- antibody LM + affinity-ranker ensemble.

Model roles (see docs/PIPELINE.md, section "Models and Roles", before changing roles or weights):
  * Antibody LMs (AntiBERTa2 primary, AbLang2 secondary) -> PLAUSIBILITY /
    EXPRESSION / surrogate EMBEDDING only. NEVER for ranking affinity (AbBiBench:
    antibody-finetuned inverse folding ranked WORSE -- catastrophic forgetting).
  * Affinity ranking (phase2) = ESM-IF + ProteinMPNN complex log-likelihood
    (PRIMARY) + FoldX binding ddG as one more vote. Never rank on a single proxy (Graphinity: supervised ddG overfits --
    -63% under a sequence-identity cutoff, 0.02 on predicted structures).

Wiring (portable -- no hardcoded absolute paths):
  - ONE conda env ("bindopt", environment.yml) runs every model. The interpreter is
    common.tool_python() (BL_PYTHON or the running python); the subprocess environment
    comes from common.tool_env() (env bin dir on PATH for hmmscan, tool checkouts,
    caches, optional offline flags). Container tools: see containers.py.
  - Entrypoint scripts live in common.SCRIPTS_DIR (tools/scripts/ in the repo).
  - FoldX is a standalone binary (sites.<site>.foldx_binary). PyRosetta/Boltz are the only
    optional extras with their own interpreters (BL_ROSETTA_PYTHON / BL_BOLTZ_PYTHON).
"""
from __future__ import annotations
import hashlib
import json
import os
import random
import subprocess

import common

# Entrypoint scripts dir + interpreters, all derived from common (never hardcoded).
_SCRIPTS_DIR = str(common.SCRIPTS_DIR)

# Every tool runs in the single bindopt env; only the optional extras differ.
_TOOL_PYTHON = {k: common.tool_python(k) for k in
                ("esmif", "proteinmpnn", "antiberta2", "ablang2", "thermompnn", "stabddg",
                 "abnativ", "abnativ_score", "boltz", "rosetta")}

# Entrypoint scripts (in common.SCRIPTS_DIR)
_TOOL_SCRIPT = {
    "esmif_ll":              "complex_ll_esmif.py",
    "proteinmpnn_ll":        "complex_ll_proteinmpnn.py",
    "esmif_dms":             "dms_scan.py",
    "antiberta2":            "antibody_ll.py",
    "antiberta2_emb":        "embed_seq.py",
    "esm2_pll":              "esm2_pll.py",
    "batch_esm2_pll":        "batch_esm2_pll.py",
    "thermompnn_stability":  "thermompnn_stability.py",
    "batch_thermompnn":      "batch_thermompnn.py",
    "batch_stabddg":         "batch_stabddg.py",
    "abnativ_score":         "abnativ_score.py",
    "batch_abnativ":         "batch_abnativ.py",
    "boltz_iptm":            "boltz_iptm.py",
}


def _rng(*parts) -> random.Random:
    """Deterministic per-input RNG for mock stand-ins (stable across processes)."""
    h = hashlib.sha1("::".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(h[:12], 16))


# --------------------------------------------------------------------------
# Persistent ESM-IF model server (eliminates per-call model startup)
# --------------------------------------------------------------------------
# The first call to _esmif_server_score() starts a long-lived server process
# that keeps the ESM-IF model in GPU memory. All subsequent calls in the same worker
# process communicate via stdin/stdout (~0.2s per call vs ~25s cold start).
_ESMIF_SERVER: subprocess.Popen | None = None

# Persistent Rosetta relax server (eliminates per-call PyRosetta init ~10-30s)
# --------------------------------------------------------------------------
# Same pattern as ESM-IF server but CPU-only. The server loads
# PyRosetta once, then accepts relax requests via stdin/stdout. Lives for the
# full worker walltime alongside the ESM-IF server; no contention (different phases).
_ROSETTA_SERVER: subprocess.Popen | None = None


def _ensure_esmif_server(cfg: dict) -> subprocess.Popen:
    global _ESMIF_SERVER
    if _ESMIF_SERVER is not None and _ESMIF_SERVER.poll() is None:
        return _ESMIF_SERVER
    python_bin = _TOOL_PYTHON["esmif"]
    server_script = os.path.join(_SCRIPTS_DIR, "esmif_server.py")
    cmd = [python_bin, server_script]
    proc = subprocess.Popen(
        cmd, env=common.tool_env(python_bin),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1,
    )
    ready = proc.stdout.readline().strip()
    if ready != "READY":
        proc.kill()
        raise RuntimeError(f"ESM-IF server failed to start (got: {ready!r})")
    _ESMIF_SERVER = proc
    return proc


def _esmif_server_score(complex_pdb: str, muts: list[str], chain: str, cfg: dict) -> float:
    """Score one sequence via the persistent ESM-IF server process."""
    server = _ensure_esmif_server(cfg)
    request = json.dumps({"complex": complex_pdb, "chain": chain,
                          "mutations": ",".join(muts) if muts else ""})
    server.stdin.write(request + "\n")
    server.stdin.flush()
    response = server.stdout.readline().strip()
    if response.startswith("ERROR"):
        raise RuntimeError(f"ESM-IF server error: {response}")
    return float(response)


def _ensure_rosetta_server(cfg: dict) -> subprocess.Popen:
    global _ROSETTA_SERVER
    if _ROSETTA_SERVER is not None and _ROSETTA_SERVER.poll() is None:
        return _ROSETTA_SERVER
    python_bin = _TOOL_PYTHON["rosetta"]
    server_script = os.path.join(_SCRIPTS_DIR, "rosetta_relax_server.py")
    proc = subprocess.Popen(
        [python_bin, server_script], env=common.tool_env(python_bin),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1,
    )
    # PyRosetta prints its banner box to stdout before our "READY" line;
    # read until we see "READY" or the process dies.
    import time as _time
    deadline = _time.time() + 120
    while _time.time() < deadline:
        line = proc.stdout.readline().strip()
        if line == "READY":
            break
        if proc.poll() is not None:
            raise RuntimeError("Rosetta relax server exited before sending READY")
    else:
        proc.kill()
        raise RuntimeError("Rosetta relax server did not send READY within 120s")
    _ROSETTA_SERVER = proc
    return proc


def _rosetta_server_relax(input_pdb: str, output_pdb: str, muts: list,
                           chain: str, radius: float, nrepeats: int,
                           cfg: dict) -> str:
    """Relax one structure via the persistent Rosetta server process."""
    server = _ensure_rosetta_server(cfg)
    request = json.dumps({"input": input_pdb, "output": output_pdb,
                          "muts": ",".join(muts), "chain": chain,
                          "radius": radius, "nrepeats": nrepeats})
    server.stdin.write(request + "\n")
    server.stdin.flush()
    response = server.stdout.readline().strip()
    if response.startswith("ERROR"):
        raise RuntimeError(f"Rosetta server error: {response}")
    # response is "OK /path/to/relaxed.pdb"
    return response.split(" ", 1)[1]


def _run(cmd: str, env: dict | None = None) -> str:
    """Run a shell command with the tool environment (see common.tool_env)."""
    r = subprocess.run(cmd, shell=True, check=False, capture_output=True, text=True,
                       env=env or common.tool_env())
    if r.returncode != 0:
        raise subprocess.CalledProcessError(r.returncode, cmd, r.stdout, r.stderr)
    return r.stdout


def _tool_exec(tool_key: str, args: str) -> str:
    """Run one of the entrypoint scripts (_TOOL_SCRIPT) with the bindopt interpreter."""
    python_bin = _TOOL_PYTHON.get(tool_key, common.tool_python())
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT[tool_key])
    return _run(f"{python_bin} {script} {args}", env=common.tool_env(python_bin))


# --------------------------------------------------------------------------
# Sequence utilities (variant = parent scFv + a mutation set)
# --------------------------------------------------------------------------
def read_fasta(path: str) -> str:
    """Return the concatenated sequence from a FASTA (all records joined)."""
    seq = []
    for line in open(path):
        if not line.startswith(">"):
            seq.append(line.strip())
    return "".join(seq)



_THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "MSE": "M",
    # Histidine protonation variants
    "HSD": "H", "HSE": "H", "HSP": "H",   # CHARMM
    "HID": "H", "HIE": "H", "HIP": "H",   # Amber/GROMACS
    # Other common modified residues
    "CSO": "C", "CSS": "C", "CSD": "C",   # oxidised Cys
    "TPO": "T", "SEP": "S", "PTR": "Y",   # phosphorylated
    "MLY": "K", "M3L": "K",               # methylated Lys
}


def read_chain_seq_from_pdb(pdb_path: str, chain_id: str) -> str:
    """Extract the amino-acid sequence for one chain from ATOM records.

    Keys residues by (resnum, icode) so insertion codes (e.g. 10A, 10B) are
    preserved as distinct positions. Returns sequence in resnum order.

    Always use this as parent_seq for apply_mutations: the PDB is the canonical
    sequence reference (DMS scan, FoldX, ESM-IF all operate on the PDB).
    The FASTA may differ in length if the structure was modeled or renumbered.
    """
    seen: dict[tuple, str] = {}
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            if line[21] != chain_id:
                continue
            resnum = int(line[22:26])
            icode = line[26].strip()
            resname = line[17:20].strip()
            key = (resnum, icode)
            if key not in seen:
                seen[key] = _THREE2ONE.get(resname, "X")
    if not seen:
        raise ValueError(f"No ATOM records for chain {chain_id} in {pdb_path}")
    return "".join(seen[k] for k in sorted(seen.keys()))


def preflight_check(cfg: dict) -> None:
    """Fail fast with a readable message if the interpreter, an entrypoint script or a
    tool checkout is missing."""
    errors = []
    py = common.tool_python()
    if not os.path.exists(py):
        errors.append(f"  interpreter not found: {py} (set BL_PYTHON)")
    for script in ["dms_scan.py", "complex_ll_esmif.py", "complex_ll_proteinmpnn.py",
                   "antibody_ll.py", "embed_seq.py"]:
        full = os.path.join(_SCRIPTS_DIR, script)
        if not os.path.exists(full):
            errors.append(f"  entrypoint script missing: {full}")
    for name, d in (("ProteinMPNN", common.PROTEINMPNN_DIR),):
        if not (d / "protein_mpnn_run.py").exists():
            errors.append(f"  {name} checkout missing: {d} "
                          f"(run `git submodule update --init`, or set BL_PROTEINMPNN_DIR)")
    if errors:
        raise FileNotFoundError("Pre-flight check failed:\n" + "\n".join(errors))


def apply_mutations(parent_seq: str, muts: list[str]) -> str:
    """Apply mutations like 'A123V' (1-indexed position on the scFv) to the parent."""
    s = list(parent_seq)
    for mut in muts:
        wt, pos, new = mut[0], int(mut[1:-1]), mut[-1]
        i = pos - 1
        if not (0 <= i < len(s)):
            raise ValueError(f"mutation {mut} out of range (len {len(s)})")
        if s[i] != wt:
            raise ValueError(f"mutation {mut}: parent has {s[i]} at {pos}, not {wt}")
        s[i] = new
    return "".join(s)


# --------------------------------------------------------------------------
# Sequence liability screening (pure Python — no model, no subprocess)
# --------------------------------------------------------------------------
# References:
#   Raybould et al. (2019) "Five computational developability guidelines for
#     therapeutic antibody profiling." PNAS 116:4025-4030.
#   Jain et al. (2017) "Biophysical properties of the clinical-stage antibody
#     landscape." MAb 9:1115-1130.
#   Chennamsetty et al. (2009) "Design of therapeutic proteins with enhanced
#     stability." PNAS 106:11937-11942.  [aggregation-prone patches]
def sequence_liability_flags(seq: str) -> dict:
    """Check for common antibody sequence liabilities.

    Returns a dict of per-flag counts/booleans and a composite liability_score
    (higher = more concerning). Designed to be used as a soft filter: score
    rather than hard-veto, because many parent antibodies already carry some
    motifs and the relevant question is whether the mutation *increased* burden.

    Flags:
      deamidation_motifs  N[GS] high-risk; N[AT] lower-risk (Raybould et al. 2019)
      isomerization_motifs D[GSAT] (Jain et al. 2017)
      glycan_sites        N[^P][ST] — N-linked glycosylation sequon (Raybould 2019)
      unpaired_cys        True if Cys count is odd (unpaired disulfide risk)
      hydrophobic_patches Runs of ≥4 consecutive VILFWY residues (Chennamsetty 2009)
      net_charge          Rough charge at pH 7 (R+K+0.1H − D−E)
      liability_score     Weighted composite (higher = worse)
    """
    import re
    # Deamidation: NG/NS high-risk (×1.5), NA/NT lower-risk (×0.5)
    n_deamid_hi  = len(re.findall(r"N[GS]", seq))
    n_deamid_lo  = len(re.findall(r"N[AT]", seq))
    # Isomerization: DG, DS, DA, DT
    n_isom       = len(re.findall(r"D[GSAT]", seq))
    # N-glycosylation: NxT or NxS where x ≠ P
    n_glycan     = len(re.findall(r"N[^P][ST]", seq))
    # Free / unpaired cysteine
    n_cys        = seq.count("C")
    unpaired_cys = (n_cys % 2 != 0)
    # Aggregation-prone hydrophobic patches (≥4 consecutive VILFWY)
    n_patches    = len(re.findall(r"[VILFWY]{4,}", seq))
    # Net charge (pH 7 approximation)
    net_charge   = (seq.count("R") + seq.count("K") + 0.1 * seq.count("H")
                    - seq.count("D") - seq.count("E"))
    # Composite liability score
    liability_score = (
        n_deamid_hi  * 1.5 +
        n_deamid_lo  * 0.5 +
        n_isom       * 0.8 +
        n_glycan     * 2.0 +
        (3.0 if unpaired_cys else 0.0) +
        n_patches    * 1.5
    )
    return {
        "deamidation_motifs":  n_deamid_hi + n_deamid_lo,
        "isomerization_motifs": n_isom,
        "glycan_sites":        n_glycan,
        "unpaired_cys":        unpaired_cys,
        "hydrophobic_patches": n_patches,
        "net_charge":          round(net_charge, 1),
        "liability_score":     round(liability_score, 2),
    }


# --------------------------------------------------------------------------
# Batch AbNatiV and ESM-2 (one model load for whole propose batch)
# --------------------------------------------------------------------------
def batch_abnativ_scores(input_file: str, output_file: str, cfg: dict, mock: bool) -> dict:
    """Batch AbNatiV VH nativeness. Returns {id: score} for all scored variants."""
    if mock:
        scores = {}
        with open(input_file) as f:
            for line in f:
                r = json.loads(line.strip()) if line.strip() else None
                if r:
                    scores[r["id"]] = round(_rng("abnativ", r["seq"]).uniform(0.3, 0.95), 3)
        return scores
    python_bin = _TOOL_PYTHON["abnativ_score"]
    if not os.path.exists(python_bin):
        return {}
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["batch_abnativ"])
    cmd = f"{python_bin} {script} --input {input_file} --output {output_file}"
    try:
        _run(cmd)
    except Exception as e:
        import logging
        logging.getLogger("models").warning("batch_abnativ_scores failed: %s", e)
        return {}
    scores = {}
    with open(output_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("ab_nativeness") is not None:
                scores[r["id"]] = r["ab_nativeness"]
    return scores


def batch_esm2_pll_scores(input_file: str, output_file: str, cfg: dict, mock: bool) -> dict:
    """Batch ESM-2 PLL scoring. Returns {id: pll} for all scored variants."""
    if mock:
        scores = {}
        with open(input_file) as f:
            for line in f:
                r = json.loads(line.strip()) if line.strip() else None
                if r:
                    scores[r["id"]] = round(_rng("esm2_pll", r["seq"]).uniform(-3.5, -1.2), 3)
        return scores
    python_bin = _TOOL_PYTHON["esmif"]
    if not os.path.exists(python_bin):
        return {}
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["batch_esm2_pll"])
    cmd = f"{python_bin} {script} --input {input_file} --output {output_file}"
    try:
        _run(cmd)
    except Exception as e:
        import logging
        logging.getLogger("models").warning("batch_esm2_pll_scores failed: %s", e)
        return {}
    scores = {}
    with open(output_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("esm2_pll") is not None:
                scores[r["id"]] = r["esm2_pll"]
    return scores


# --------------------------------------------------------------------------
# Antibody-LM plausibility (NOT affinity).  CPU-viable.
# --------------------------------------------------------------------------
def antibody_plausibility(seq: str, cfg: dict, mock: bool, model: str = "antiberta2") -> float:
    """Antibody-LM pseudo-log-likelihood of an scFv (higher = more native-like):
    a PLAUSIBILITY / expression signal, never an affinity ranker."""
    if mock:
        return round(_rng("plausibility", model, seq).uniform(-1.0, -0.35), 4)
    out = _tool_exec("antiberta2", f"--seq {seq}")  # phase1 runs on GPU workers (~20x faster)
    return float(out.strip().splitlines()[-1])


# --------------------------------------------------------------------------
# AntiBERTa2 embedding for the surrogate.
# --------------------------------------------------------------------------
MOCK_EMBED_DIM = 64


def antiberta2_embedding(seq: str, cfg: dict, mock: bool) -> list[float]:
    """Per-variant AntiBERTa2 embedding (mean-pooled over residues)."""
    if mock:
        rng = _rng("antiberta2_embed", seq)
        return [round(rng.gauss(0.0, 1.0), 4) for _ in range(MOCK_EMBED_DIM)]
    out = _tool_exec("antiberta2_emb", f"--seq {seq}")
    vec = [float(x) for x in out.split()]
    if not vec:
        raise ValueError("antiberta2_embedding: empty embedding (check the container entrypoint)")
    return vec


# --------------------------------------------------------------------------
# Affinity ensemble on the FIXED Fv complex (needs the trimmed structure).
# --------------------------------------------------------------------------
def inverse_folding_ll(complex_pdb: str, muts: list[str], cfg: dict, mock: bool,
                       tool: str = "esmif", chain: str = None) -> float:
    """Complex inverse-folding log-likelihood (ESM-IF or ProteinMPNN). PRIMARY ranker."""
    if mock:
        return round(_rng("ifll", tool, complex_pdb, ",".join(muts)).uniform(-2.2, -0.8), 3)
    if chain is None:
        chain = cfg["parent"]["heavy_chain"]
    muts_arg = ",".join(muts) if muts else ""
    if tool == "proteinmpnn":
        # The scoring script calls the ProteinMPNN checkout ($BL_PROTEINMPNN_DIR) via subprocess.
        python_bin = _TOOL_PYTHON["proteinmpnn"]
        script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["proteinmpnn_ll"])
        out = _run(f"{python_bin} {script} --complex {complex_pdb} --chain {chain} --mutations '{muts_arg}'")
        return float(out.strip().splitlines()[-1])
    else:  # esmif — use persistent server to avoid per-call model reload (~25s cold start)
        return _esmif_server_score(complex_pdb, muts, chain, cfg)



def _foldx_binary(cfg: dict) -> str | None:
    """Return path to FoldX binary from sites.<site>.foldx_binary, or None."""
    path = common.site_cfg(cfg).get("foldx_binary", "") or os.environ.get("BL_FOLDX_BINARY", "")
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    return None


def _foldx_mut_str(muts: list[str], chain: str) -> str:
    """Convert ['A5V', 'K7R'] on chain D → FoldX individual_list line 'AD5V,KD7R;'"""
    parts = [f"{m[0]}{chain}{m[1:-1]}{m[-1]}" for m in muts if len(m) >= 3]
    return ",".join(parts) + ";"


def _foldx_repair(complex_pdb: str, cfg: dict, foldx_bin: str) -> str:
    """Run RepairPDB on the WT complex once; cache to {work_dir}/foldx/repaired/.
    Returns path to repaired PDB."""
    repair_dir = common.work_dir(cfg) / "foldx" / "repaired"
    repair_dir.mkdir(parents=True, exist_ok=True)
    pdb_stem = os.path.splitext(os.path.basename(complex_pdb))[0]
    repaired = repair_dir / f"{pdb_stem}_Repair.pdb"
    if repaired.exists():
        return str(repaired)
    mols = os.path.join(os.path.dirname(foldx_bin), "molecules")
    cmd = (
        f"{foldx_bin} --command RepairPDB "
        f"--pdb {os.path.basename(complex_pdb)} "
        f"--pdb-dir {os.path.dirname(complex_pdb)} "
        f"--output-dir {repair_dir} "
        f"--rotabaseLocation {mols}"
    )
    subprocess.run(cmd, shell=True, check=True, capture_output=True)
    if not repaired.exists():
        raise FileNotFoundError(f"RepairPDB did not produce {repaired}")
    return str(repaired)


def _foldx_wt_energy(repaired_pdb: str, cfg: dict, foldx_bin: str) -> float:
    """Run AnalyseComplex on repaired WT once; cache binding ΔG to a text file."""
    cache = common.work_dir(cfg) / "foldx" / "wt_interaction_energy.txt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return float(cache.read_text().strip())
    heavy = cfg["parent"]["heavy_chain"]
    ag    = cfg["target"].get("antigen_chain", "A")
    mols  = os.path.join(os.path.dirname(foldx_bin), "molecules")
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td:
        cmd = (
            f"{foldx_bin} --command AnalyseComplex "
            f"--pdb {os.path.basename(repaired_pdb)} "
            f"--pdb-dir {os.path.dirname(repaired_pdb)} "
            f"--analyseComplexChains {heavy},{ag} "
            f"--output-dir {td} "
            f"--rotabaseLocation {mols}"
        )
        subprocess.run(cmd, shell=True, check=True, capture_output=True)
        for fn in os.listdir(td):
            if fn.startswith("Interaction_") and fn.endswith(".fxout"):
                for line in open(os.path.join(td, fn)):
                    parts = line.strip().split("\t")
                    if len(parts) > 5 and parts[0].endswith(".pdb"):
                        wt_e = float(parts[5])
                        cache.write_text(str(wt_e))
                        return wt_e
    raise ValueError("Could not parse WT interaction energy from AnalyseComplex")


def foldx_scores(complex_pdb: str, muts: list[str], cfg: dict,
                 mock: bool) -> tuple[float | None, float | None]:
    """Run FoldX BuildModel + AnalyseComplex for one variant.
    Returns (ddg_bind, ddg_stab_foldx) — both None if FoldX is unavailable.
    ddg_bind: ΔΔG_binding (mut − WT interaction energy); negative = tighter.
    ddg_stab_foldx: ΔΔG_stability from the Dif file; negative = stabilizing.
    """
    if mock:
        rng = _rng("foldx_scores", complex_pdb, ",".join(muts))
        return (round(rng.uniform(2.0, -5.0), 2),
                round(_rng("foldx_stab", complex_pdb, ",".join(muts)).uniform(2.0, -2.5), 2),
                None)  # mutant_pdb not available in mock mode
    foldx_bin = _foldx_binary(cfg)
    if not foldx_bin:
        return None, None, None
    try:
        repaired  = _foldx_repair(complex_pdb, cfg, foldx_bin)
        wt_energy = _foldx_wt_energy(repaired, cfg, foldx_bin)
    except Exception as e:
        import logging
        logging.getLogger("models").warning("FoldX setup failed: %s", e)
        return None, None, None

    heavy   = cfg["parent"]["heavy_chain"]
    ag      = cfg["target"].get("antigen_chain", "A")
    mols    = os.path.join(os.path.dirname(foldx_bin), "molecules")
    pdb_dir = os.path.dirname(repaired)
    pdb_name = os.path.basename(repaired)
    pdb_stem = os.path.splitext(pdb_name)[0]

    import tempfile as _tf
    foldx_tmp = common.work_dir(cfg) / "foldx" / "tmp"
    foldx_tmp.mkdir(parents=True, exist_ok=True)

    with _tf.TemporaryDirectory(dir=str(foldx_tmp)) as td:
        with open(os.path.join(td, "individual_list.txt"), "w") as f:
            f.write(_foldx_mut_str(muts, heavy) + "\n")

        # BuildModel → mutant PDB + Dif file (ddg_stab_foldx)
        cmd = (
            f"{foldx_bin} --command BuildModel "
            f"--pdb {pdb_name} --pdb-dir {pdb_dir} "
            f"--mutant-file individual_list.txt "
            f"--output-dir {td} "
            f"--rotabaseLocation {mols} "
            f"--numberOfRuns 1 --out-pdb 1"
        )
        try:
            subprocess.run(cmd, shell=True, check=True, capture_output=True, cwd=td)
        except subprocess.CalledProcessError as e:
            import logging
            logging.getLogger("models").warning("FoldX BuildModel failed: %s", e.stderr[-500:])
            return None, None, None

        # Parse ddg_stab_foldx from Dif file (column 1 = total ΔΔG)
        ddg_stab = None
        dif = os.path.join(td, f"Dif_{pdb_stem}.fxout")
        if os.path.exists(dif):
            for line in open(dif):
                parts = line.strip().split("\t")
                if len(parts) > 1 and parts[0].endswith(".pdb"):
                    try:
                        ddg_stab = float(parts[1])
                    except ValueError:
                        pass
                    break

        # AnalyseComplex on mutant → ddg_bind
        ddg_bind = None
        mutant_pdb_tmp = os.path.join(td, f"{pdb_stem}_1.pdb")
        if os.path.exists(mutant_pdb_tmp):
            ac_cmd = (
                f"{foldx_bin} --command AnalyseComplex "
                f"--pdb {os.path.basename(mutant_pdb_tmp)} --pdb-dir {td} "
                f"--analyseComplexChains {heavy},{ag} "
                f"--output-dir {td} "
                f"--rotabaseLocation {mols}"
            )
            try:
                subprocess.run(ac_cmd, shell=True, check=True, capture_output=True, cwd=td)
                for fn in os.listdir(td):
                    if fn.startswith("Interaction_") and fn.endswith(".fxout"):
                        for line in open(os.path.join(td, fn)):
                            parts = line.strip().split("\t")
                            if len(parts) > 5 and parts[0].endswith("_1.pdb"):
                                try:
                                    ddg_bind = round(float(parts[5]) - wt_energy, 4)
                                except ValueError:
                                    pass
                                break
            except subprocess.CalledProcessError:
                pass

        # Persist mutant PDB for downstream tools — keyed by
        # content hash of (complex_pdb, muts) so it survives the temp dir cleanup.
        mutant_pdb_path = None
        if os.path.exists(mutant_pdb_tmp):
            import shutil as _shutil
            mutants_dir = common.work_dir(cfg) / "foldx" / "mutants"
            mutants_dir.mkdir(parents=True, exist_ok=True)
            mut_hash = common.design_id(complex_pdb, ",".join(sorted(muts)))
            mutant_pdb_path = str(mutants_dir / f"{mut_hash}.pdb")
            _shutil.copy2(mutant_pdb_tmp, mutant_pdb_path)

        return ddg_bind, ddg_stab, mutant_pdb_path


def foldx_ddg_bind(complex_pdb: str, muts: list[str], cfg: dict, mock: bool) -> float:
    """FoldX binding ΔΔG — thin wrapper kept for backwards compatibility.
    Prefer calling foldx_scores() once to avoid running BuildModel twice."""
    return foldx_scores(complex_pdb, muts, cfg, mock)[0]


def foldx_scores_batch(
    complex_pdb: str,
    variants: list[dict],   # [{"id": str, "muts": [str, ...]}, ...]
    cfg: dict,
    mock: bool,
) -> dict[str, tuple]:
    """Run FoldX BuildModel once for N variants; return {id: (ddg_bind, ddg_stab, mutant_pdb)}.

    A single BuildModel call with an N-line individual_list.txt amortizes the
    rotamer-optimization overhead that dominates per-variant runtime.
    AnalyseComplex (to extract ddg_bind) runs per-mutant in parallel threads —
    it is fast (~seconds each) and does not bottleneck the batch.
    """
    if not variants:
        return {}
    if mock:
        return {
            v["id"]: (
                round(_rng("foldx_scores", complex_pdb, ",".join(v["muts"])).uniform(2.0, -5.0), 2),
                round(_rng("foldx_stab",   complex_pdb, ",".join(v["muts"])).uniform(2.0, -2.5), 2),
                None,
            )
            for v in variants
        }
    foldx_bin = _foldx_binary(cfg)
    if not foldx_bin:
        return {v["id"]: (None, None, None) for v in variants}

    try:
        repaired  = _foldx_repair(complex_pdb, cfg, foldx_bin)
        wt_energy = _foldx_wt_energy(repaired, cfg, foldx_bin)
    except Exception as e:
        import logging
        logging.getLogger("models").warning("FoldX batch setup failed: %s", e)
        return {v["id"]: (None, None, None) for v in variants}

    heavy    = cfg["parent"]["heavy_chain"]
    ag       = cfg["target"].get("antigen_chain", "A")
    mols     = os.path.join(os.path.dirname(foldx_bin), "molecules")
    pdb_name = os.path.basename(repaired)
    pdb_stem = os.path.splitext(pdb_name)[0]
    pdb_dir  = os.path.dirname(repaired)

    import tempfile as _tf
    import threading
    foldx_tmp = common.work_dir(cfg) / "foldx" / "tmp"
    foldx_tmp.mkdir(parents=True, exist_ok=True)

    results = {v["id"]: (None, None, None) for v in variants}

    with _tf.TemporaryDirectory(dir=str(foldx_tmp)) as td:
        # Write individual_list.txt — one variant per line
        with open(os.path.join(td, "individual_list.txt"), "w") as f:
            for v in variants:
                f.write(_foldx_mut_str(v["muts"], heavy) + "\n")

        # BuildModel once for all N variants
        cmd = (
            f"{foldx_bin} --command BuildModel "
            f"--pdb {pdb_name} --pdb-dir {pdb_dir} "
            f"--mutant-file individual_list.txt "
            f"--output-dir {td} "
            f"--rotabaseLocation {mols} "
            f"--numberOfRuns 1 --out-pdb 1"
        )
        try:
            subprocess.run(cmd, shell=True, check=True, capture_output=True, cwd=td)
        except subprocess.CalledProcessError as e:
            import logging
            logging.getLogger("models").warning("FoldX batch BuildModel failed: %s",
                                                e.stderr[-500:] if e.stderr else "")
            return results

        # Parse ddg_stab from Dif file (one row per variant, in order)
        dif_path = os.path.join(td, f"Dif_{pdb_stem}.fxout")
        ddg_stabs: list[float | None] = [None] * len(variants)
        if os.path.exists(dif_path):
            idx = 0
            for line in open(dif_path):
                parts = line.strip().split("\t")
                if len(parts) > 1 and parts[0].endswith(".pdb") and idx < len(variants):
                    try:
                        ddg_stabs[idx] = float(parts[1])
                    except ValueError:
                        pass
                    idx += 1

        # Persist mutant PDBs and run AnalyseComplex in parallel
        mutants_dir = common.work_dir(cfg) / "foldx" / "mutants"
        mutants_dir.mkdir(parents=True, exist_ok=True)

        def _analyse_one(idx: int, variant: dict):
            mutant_tmp = os.path.join(td, f"{pdb_stem}_{idx + 1}.pdb")
            if not os.path.exists(mutant_tmp):
                return None, None
            # Persist mutant PDB keyed by content hash
            mut_hash = common.design_id(complex_pdb, ",".join(sorted(variant["muts"])))
            saved_pdb = str(mutants_dir / f"{mut_hash}.pdb")
            import shutil as _shutil
            _shutil.copy2(mutant_tmp, saved_pdb)

            # AnalyseComplex for ddg_bind
            ac_out_name = f"{pdb_stem}_{idx + 1}"
            ac_cmd = (
                f"{foldx_bin} --command AnalyseComplex "
                f"--pdb {os.path.basename(mutant_tmp)} --pdb-dir {td} "
                f"--analyseComplexChains {heavy},{ag} "
                f"--output-dir {td} "
                f"--rotabaseLocation {mols}"
            )
            ddg_bind = None
            try:
                subprocess.run(ac_cmd, shell=True, check=True, capture_output=True, cwd=td)
                for fn in os.listdir(td):
                    if fn.startswith(f"Interaction_{ac_out_name}") and fn.endswith(".fxout"):
                        for fline in open(os.path.join(td, fn)):
                            fparts = fline.strip().split("\t")
                            if len(fparts) > 5 and fparts[0].endswith(".pdb"):
                                try:
                                    ddg_bind = round(float(fparts[5]) - wt_energy, 4)
                                except ValueError:
                                    pass
                                break
                        break
            except subprocess.CalledProcessError:
                pass
            return ddg_bind, saved_pdb

        ac_results: list = [None] * len(variants)
        threads = [
            threading.Thread(target=lambda i=i, v=v: ac_results.__setitem__(
                i, _analyse_one(i, v)), daemon=True)
            for i, v in enumerate(variants)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for i, v in enumerate(variants):
            ddg_bind, saved_pdb = (ac_results[i] or (None, None))
            results[v["id"]] = (ddg_bind, ddg_stabs[i], saved_pdb)

    return results


def thermompnn_stability_batch(
    complex_pdb: str,
    variants: list[dict],   # [{"id": str, "muts": [str, ...]}, ...]
    cfg: dict,
    mock: bool,
    chain: str | None = None,
) -> dict[str, float | None]:
    """Batch ThermoMPNN: load model once, score all unique singles, sum per variant.
    Returns {id: ddg_stab}. Missing/failed variants return None."""
    if not variants:
        return {}
    if mock:
        return {
            v["id"]: round(_rng("thermo", complex_pdb, ",".join(v["muts"])).uniform(2.0, -2.5), 2)
            for v in variants
        }
    python_bin = _TOOL_PYTHON["thermompnn"]
    if not os.path.exists(python_bin):
        return {v["id"]: None for v in variants}

    chain_id = chain or cfg["parent"]["heavy_chain"]
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["batch_thermompnn"])

    import tempfile as _tf
    with _tf.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as inp:
        for v in variants:
            inp.write(json.dumps({"id": v["id"], "muts": v["muts"]}) + "\n")
        inp_path = inp.name
    out_path = inp_path.replace(".jsonl", "_out.jsonl")

    try:
        cmd = (
            f"{python_bin} {script} "
            f"--pdb {complex_pdb} --chain {chain_id} "
            f"--input {inp_path} --output {out_path}"
        )
        _run(cmd)
        scores = {}
        with open(out_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                val = r.get("ddg_stab")
                import math
                scores[r["id"]] = None if (val is None or math.isnan(val)) else val
        return scores
    except Exception as e:
        import logging, subprocess as _sp
        stderr = e.stderr[-2000:] if isinstance(e, _sp.CalledProcessError) and e.stderr else ""
        logging.getLogger("models").warning("thermompnn_stability_batch failed: %s%s",
                                            e, f"\n--- stderr ---\n{stderr}" if stderr else "")
        return {v["id"]: None for v in variants}
    finally:
        for p in (inp_path, out_path):
            try:
                os.unlink(p)
            except OSError:
                pass




def stabddg_chains(cfg: dict, chain: str | None = None) -> tuple[str, str, str]:
    """(mutated chain, antibody-side chains, antigen-side chains) for StaB-ddG, from the config.
    The antibody side is the optimised chain plus the Fab light chain when one is set."""
    parent = cfg["parent"]
    ab_chain = chain or parent["heavy_chain"]
    light = parent.get("light_chain")
    ab_side = ab_chain + (str(light) if light and str(light) not in (ab_chain, "~", "None") else "")
    return ab_chain, ab_side, str(cfg["target"].get("antigen_chain", "A"))


def stabddg_batch(
    complex_pdb: str,
    variants: list[dict],   # [{"id": str, "muts": [str, ...]}, ...]
    cfg: dict,
    mock: bool,
    chain: str | None = None,
) -> dict[str, float | None]:
    """Batch StaB-ddG binding ddG (kcal/mol; POSITIVE = weaker binding, like FoldX ddg_bind).
    Loads the model once and scores every variant from the wild-type complex (no mutant structure),
    multi-mutants included. Variants that fail return None, so the signal is absent, not faked."""
    if not variants:
        return {}
    if mock:
        return {
            v["id"]: round(_rng("stabddg", complex_pdb, ",".join(v["muts"])).uniform(-2.0, 3.0), 2)
            for v in variants
        }
    python_bin = _TOOL_PYTHON["stabddg"]
    ckpt = common.STABDDG_DIR / "model_ckpts" / "stabddg.pt"
    if not os.path.exists(python_bin) or not ckpt.exists():
        return {v["id"]: None for v in variants}

    import math
    import shlex
    import tempfile as _tf
    ab_chain, ab_side, ag_side = stabddg_chains(cfg, chain)
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["batch_stabddg"])
    with _tf.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as inp:
        for v in variants:
            inp.write(json.dumps({"id": v["id"], "muts": v["muts"]}) + "\n")
        inp_path = inp.name
    out_path = inp_path.replace(".jsonl", "_out.jsonl")
    try:
        cmd = (f"{shlex.quote(python_bin)} {shlex.quote(script)} --pdb {shlex.quote(complex_pdb)} "
               f"--chain {shlex.quote(ab_chain)} --antibody-chains {shlex.quote(ab_side)} "
               f"--antigen-chains {shlex.quote(ag_side)} "
               f"--input {shlex.quote(inp_path)} --output {shlex.quote(out_path)}")
        _run(cmd)
        scores = {}
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    val = r.get("stabddg")
                    scores[r["id"]] = None if (val is None or math.isnan(val)) else val
        return scores
    except Exception as e:
        import logging, subprocess as _sp
        stderr = e.stderr[-2000:] if isinstance(e, _sp.CalledProcessError) and e.stderr else ""
        logging.getLogger("models").warning("stabddg_batch failed: %s%s",
                                            e, f"\n--- stderr ---\n{stderr}" if stderr else "")
        return {v["id"]: None for v in variants}
    finally:
        for p in (inp_path, out_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def epitope_dsasa(complex_pdb: str, muts: list[str], cfg: dict, mock: bool) -> float:
    """Change in epitope SASA on binding (FreeSASA). NEGATIVE = tighter packing."""
    if mock:
        return round(_rng("dsasa", complex_pdb, ",".join(muts)).uniform(50.0, -150.0), 1)
    # FreeSASA/FoldX container not yet available. REAL mode -> ABSENT (None), never a
    # fake dSASA. Wire when the FreeSASA/FoldX container exists.
    return None


# --------------------------------------------------------------------------
# ESM-2 pseudo-log-likelihood (expression signal + external-screening proxy)
# --------------------------------------------------------------------------
def esm2_pll(seq: str, cfg: dict, mock: bool) -> float:
    """ESM-2 masked pseudo-log-likelihood. Expression signal (plm_ll) and
    external-screening proxy (esm2_pll) — both map to this single value."""
    if mock:
        return round(_rng("esm2_pll", seq).uniform(-3.5, -1.2), 3)
    python_bin = _TOOL_PYTHON["esmif"]
    if not os.path.exists(python_bin):
        return None
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["esm2_pll"])
    cmd = f"{python_bin} {script} --seq {seq}"
    try:
        out = _run(cmd)
        val = out.strip().splitlines()[-1]
        return float(val) if val else None
    except Exception:
        return None


# --------------------------------------------------------------------------
# T-THERMO: ThermoMPNN stability ΔΔG (ddg_stab, stability axis)
# --------------------------------------------------------------------------
def thermompnn_stability(complex_pdb: str, muts: list[str], cfg: dict, mock: bool,
                         chain: str | None = None) -> float:
    """ThermoMPNN summed ΔΔG_stability for a mutation set. NEGATIVE = stabilizing."""
    if mock:
        return round(_rng("thermo", complex_pdb, ",".join(muts)).uniform(2.0, -2.5), 2)
    python_bin = _TOOL_PYTHON["thermompnn"]
    if not os.path.exists(python_bin):
        return None
    chain_id = chain or cfg["parent"]["heavy_chain"]
    muts_arg = ",".join(muts) if muts else ""
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["thermompnn_stability"])
    cmd = (
        f"{python_bin} {script} "
        f"--pdb {complex_pdb} --chain {chain_id} --mutations {muts_arg}"
    )
    try:
        out = _run(cmd)
        val = out.strip().splitlines()[-1]
        return float(val) if val else None
    except Exception:
        return None


# --------------------------------------------------------------------------
# T-ABNATIV: AbNatiV antibody nativeness (ab_nativeness, developability axis)
# --------------------------------------------------------------------------
def ab_nativeness(seq: str, cfg: dict, mock: bool) -> float:
    """AbNatiV VH nativeness score (0..1, higher = more native-like)."""
    if mock:
        return round(_rng("abnativ", seq).uniform(0.3, 0.95), 3)
    python_bin = _TOOL_PYTHON["abnativ_score"]
    if not os.path.exists(python_bin):
        return None
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["abnativ_score"])
    # hmmscan comes from the bindopt env; common.tool_env() puts its bin dir on PATH
    cmd = f"{python_bin} {script} --seq {seq}"
    try:
        out = _run(cmd)
        val = out.strip().splitlines()[-1]
        return float(val) if val else None
    except Exception:
        return None


# --------------------------------------------------------------------------
# T-BOLTZ: Boltz complex prediction → ipTM + PAE (disruption gate)
# --------------------------------------------------------------------------
def rosetta_relax_window(mutant_pdb: str, muts: list[str], cfg: dict,
                         mock: bool) -> str | None:
    """Mobile-window Rosetta FastRelax around mutation sites on a FoldX mutant PDB.

    Returns path to the relaxed complex PDB (used for ESM-IF/ProteinMPNN rescoring),
    or None on failure (caller falls back to fixed-backbone scoring).
    Result is cached by mutation hash so repeated calls are free.
    Uses the persistent Rosetta server to avoid per-call PyRosetta init (~10-30s).
    """
    if mock:
        return mutant_pdb
    chain = cfg["parent"]["heavy_chain"]
    out_dir = common.work_dir(cfg) / "tmp" / "relaxed"
    out_dir.mkdir(parents=True, exist_ok=True)
    mut_hash = hashlib.md5(",".join(sorted(muts)).encode()).hexdigest()[:12]
    output_pdb = str(out_dir / f"mutant_{mut_hash}_relaxed.pdb")
    if os.path.exists(output_pdb):
        return output_pdb
    try:
        return _rosetta_server_relax(mutant_pdb, output_pdb, muts, chain,
                                     8.0, 3, cfg)
    except Exception as e:
        import logging
        logging.getLogger("models").warning("rosetta_relax_window failed: %s", e)
        return None


def boltz_fold_confidence(scfv_seq: str, out_dir: str,
                          cfg: dict, mock: bool) -> float | None:
    """Fold the scFv sequence alone with Boltz and return pTM as folding confidence.

    Used as a disruption gate: low pTM means the mutations broke the antibody fold.
    Single-chain prediction — no antigen — avoids co-folding artifacts from
    receptor context (Boltz with the full receptor folds nonsense onto domain III).
    Returns pTM in [0, 1] or None on failure.
    """
    if mock:
        return round(_rng("boltz_ptm", scfv_seq).uniform(0.70, 0.95), 3)
    import shutil as _shutil
    python_bin = _TOOL_PYTHON["boltz"]
    boltz_bin = os.path.join(os.path.dirname(python_bin), "boltz")
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["boltz_iptm"])
    accelerator = "gpu" if _shutil.which("nvidia-smi") else "cpu"
    cache = str(common.CACHE_DIR / "boltz")
    args = (
        f"--scfv_seq {scfv_seq} "
        f"--out_dir {out_dir} "
        f"--cache {cache} "
        f"--accelerator {accelerator} "
        f"--boltz_bin {boltz_bin}"
    )
    cmd = f"{python_bin} {script} {args}"
    try:
        out = _run(cmd)
        lines = [l for l in out.strip().splitlines() if l]
        return float(lines[0]) if lines else None
    except Exception as e:
        import logging
        logging.getLogger("models").warning("boltz_fold_confidence failed: %s", e)
        return None


def boltz_iptm(scfv_seq: str, antigen_seq: str, out_dir: str,
               cfg: dict, mock: bool) -> tuple[float | None, float | None]:
    """Run Boltz structure prediction; return (iptm, complex_ipde).
    iptm feeds the affinity ensemble; complex_ipde is the interface PAE proxy
    for the structural disruption gate in selection.is_disrupted()."""
    if mock:
        rng = _rng("boltz", scfv_seq)
        return round(rng.uniform(0.45, 0.90), 3), round(rng.uniform(3.0, 15.0), 2)
    import shutil as _shutil
    python_bin = _TOOL_PYTHON["boltz"]
    boltz_bin = os.path.join(os.path.dirname(python_bin), "boltz")
    script = os.path.join(_SCRIPTS_DIR, _TOOL_SCRIPT["boltz_iptm"])
    accelerator = "gpu" if _shutil.which("nvidia-smi") else "cpu"
    cache = str(common.CACHE_DIR / "boltz")
    args = (
        f"--scfv_seq {scfv_seq} "
        f"--antigen_seq {antigen_seq} "
        f"--out_dir {out_dir} "
        f"--cache {cache} "
        f"--accelerator {accelerator} "
        f"--boltz_bin {boltz_bin}"
    )
    cmd = f"{python_bin} {script} {args}"
    try:
        out = _run(cmd)
        lines = [l for l in out.strip().splitlines() if l]
        iptm = float(lines[0]) if len(lines) > 0 else None
        pae  = float(lines[1]) if len(lines) > 1 else None
        return iptm, pae
    except (subprocess.CalledProcessError, ValueError, IndexError) as e:
        import logging
        logging.getLogger("models").warning("boltz_iptm failed: %s", e)
        return None, None
