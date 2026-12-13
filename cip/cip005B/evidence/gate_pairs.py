#!/usr/bin/env python3
"""Fail if paired E1 cases grow outside-CMatrix counts with size (CIP-005B Phase 5).

usage: gate_pairs.py OUTDIR PAIRS_FILE
Each PAIRS_FILE line is tag_a|tag_b (comments and blanks ignored).
Callgrind files: OUTDIR/cg/{tag}_r1.out and {tag}_r3.out from run_cases.sh.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parse_cg  # noqa: E402


def load_pairs(path):
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a, b = line.split("|", 1)
            pairs.append((a.strip(), b.strip()))
    return pairs


def outside(outdir, tag):
    p1 = Path(outdir) / "cg" / f"{tag}_r1.out"
    p3 = Path(outdir) / "cg" / f"{tag}_r3.out"
    if not p1.is_file() or not p3.is_file():
        raise FileNotFoundError(f"missing callgrind files for {tag} under {outdir}/cg")
    _, out = parse_cg.per_step(str(p1), str(p3))
    return int(round(out))


def main():
    if len(sys.argv) != 3:
        print("usage: gate_pairs.py OUTDIR PAIRS_FILE", file=sys.stderr)
        return 2
    outdir, pairs_file = sys.argv[1], sys.argv[2]
    failed = 0
    for a, b in load_pairs(pairs_file):
        ca, cb = outside(outdir, a), outside(outdir, b)
        ok = ca == cb
        status = "OK" if ok else "FAIL"
        print(f"GATE {a} vs {b}: {ca} {'==' if ok else '!='} {cb} {status}")
        if not ok:
            failed += 1
    if failed:
        print(f"{failed} E1 pair(s) grew with size (outside CMatrix)", file=sys.stderr)
        return 1
    print("E1 pairs: no size growth")
    return 0


if __name__ == "__main__":
    sys.exit(main())
