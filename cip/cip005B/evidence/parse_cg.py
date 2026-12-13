"""Per-step CMatrix element-access calls by calling function (CIP-005B evidence).

usage: python3 parse_cg.py RUN_REPS1.out RUN_REPS3.out [TOP]

Both files are callgrind profiles of the same -O0 benchGPc case, run with
--reps 1 and --reps 3. Setup cost is identical in both, so (reps3 - reps1) / 2
is the exact count for one timed step. Callers defined in CMatrix.{h,cpp} are
tagged [CMatrix]: element access inside CMatrix is the backend's business, so
the "outside CMatrix" total is the CIP-005B metric.
"""
import collections
import re
import subprocess
import sys

ACCESS = re.compile(r"CMatrix::(getVal|setVal|addVal)\(")
CALLER = re.compile(r"^\s*[\d,]+ \(\s*[\d.]+%\)\s+<\s+(\S+?):(.+?) \(([\d,]+)x\)")
CALLEE = re.compile(r"^\s*[\d,]+ \(\s*[\d.]+%\)\s+\*\s+(\S+?):(.+?)(?: \[|$)")


def short(fn):
    fn = fn.replace("(anonymous namespace)::", "")
    fn = re.sub(r"\(.*", "", fn)
    return fn.strip()


def counts(path):
    txt = subprocess.run(
        ["callgrind_annotate", "--tree=caller", "--threshold=100", "--inclusive=yes", path],
        capture_output=True, text=True, check=True,
    ).stdout
    by_caller = collections.Counter()
    block = []
    for line in txt.splitlines():
        m = CALLER.match(line)
        if m:
            block.append((("[CMatrix] " if "CMatrix." in m.group(1) else "") + short(m.group(2)), int(m.group(3).replace(",", ""))))
            continue
        m = CALLEE.match(line)
        if m:
            callee = m.group(2)
            if ACCESS.search(callee):
                for c, n in block:
                    by_caller[c] += n
            block = []
            continue
        if not line.strip():
            block = []
    return by_caller


def per_step(p1, p3):
    c1, c3 = counts(p1), counts(p3)
    d = collections.Counter({k: (c3[k] - c1.get(k, 0)) / 2 for k in set(c3) | set(c1)})
    d = collections.Counter({k: v for k, v in d.items() if v > 0})
    out = sum(v for k, v in d.items() if not k.startswith("[CMatrix]"))
    return d, out


def main(p1, p3, top=12):
    d, out = per_step(p1, p3)
    print(f"# {p3}: element accesses per step: {sum(d.values()):,.0f}; outside CMatrix: {out:,.0f}")
    for c, n in d.most_common(top):
        print(f"{n:12,.0f}  {c}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
