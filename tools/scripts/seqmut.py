"""Apply point mutations to a chain sequence, safely (pure stdlib).

Shared by the scorers so the check lives in one place.
"""


def apply_muts(seq, muts):
    """`seq` is the design-chain sequence AS PARSED by parse_multiple_chains, which
    may contain '-' gaps for residues the structure parser dropped (missing backbone
    atoms). The mutations are 1-indexed on the GAPLESS sequence -- the ESM-IF
    extract_coords indexing the DMS scan used (verified: parse_F.replace('-','')
    == ESM-IF chain F). So map each mut position to the k-th NON-GAP position before
    writing; a naive s[pos-1] silently misplaces every mut after a gap (e.g. the EGFR example
    chain F has gaps at parsed positions 35 & 168 -> +1/+2 offset). With no gaps this
    reduces to s[pos-1] (the old 1YY9 behaviour), so it is backward compatible."""
    s = list(seq)
    nongap = [i for i, c in enumerate(s) if c != "-"]   # gapless index -> parsed index
    for m in muts:
        wt, pos, new = m[0], int(m[1:-1]), m[-1]
        # The original residue must match, otherwise ProteinMPNN's parse numbers this chain
        # differently from the structure file and the mutation would land on the wrong residue
        # (found by the SKEMPI benchmark: 0.6 % of mutations). Refuse instead of scoring garbage.
        if not (1 <= pos <= len(nongap)) or s[nongap[pos - 1]] != wt:
            return None
        s[nongap[pos - 1]] = new
    return "".join(s)


def mutate_concat(chain_seqs, order, chain, muts):
    """Concatenated multi-chain sequence with `muts` applied to `chain` (pure stdlib).

    chain_seqs: {chain_id: parsed sequence of that chain}; order: chain ids in concatenation
    order (the order a structure parser concatenates them). Mutations use the pipeline numbering
    (1-indexed on the gapless chain sequence, see apply_muts). A structure that does not contain
    `chain` (e.g. the antigen alone) comes back unchanged. Returns None when a mutation does not
    match the structure's residue, so a caller can leave that variant unscored instead of wrong."""
    parts = []
    for c in order:
        s = chain_seqs[c]
        if c == chain:
            s = apply_muts(s, muts)
            if s is None:
                return None
        parts.append(s)
    return "".join(parts)
