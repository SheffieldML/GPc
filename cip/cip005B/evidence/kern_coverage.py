"""CIP-005B evidence: which CKern subclasses override the bulk (whole-matrix) kernel methods, resolving inheritance.

usage: python3 kern_coverage.py PATH/TO/CKern.h
"""
import re
import sys

src = open(sys.argv[1]).read()
classes = {}
for m in re.finditer(r"^class\s+(C\w+)\s*(?::\s*public\s+(C\w+))?[^{;]*\{", src, re.M):
    name, base = m.group(1), m.group(2)
    depth, i = 1, m.end()
    while depth and i < len(src):
        depth += {"{": 1, "}": -1}.get(src[i], 0)
        i += 1
    classes[name] = (base, src[m.end():i])

METHODS = {
    "K(X,X2)": r"void\s+compute\s*\(\s*CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&\s*\w+\s*\)",
    "K(X)": r"void\s+compute\s*\(\s*CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&\s*\w+\s*\)",
    "diag": r"void\s+diagCompute\s*\(\s*CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&\s*\w+\s*\)",
    "dθ(X,X2)": r"void\s+getGradParams\s*\(\s*CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&",
    "dθ(X)": r"void\s+getGradParams\s*\(\s*CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&\s*\w+\s*,\s*const CMatrix\s*&\s*\w+\s*,\s*bool",
    "dθ diag": r"void\s+getDiagGradParams\s*\(",
    "dX bulk": r"void\s+getGradX\s*\(\s*vector<CMatrix\s*\*>",
    "dX via cotangent": r"void\s+inducingGradX\s*\(",
    "dZ via cotangent": r"void\s+inducingGradZ\s*\(",
}


def is_kernel(c):
    while c:
        if c == "CKern":
            return True
        c = classes.get(c, (None, ""))[0]
    return False


def has(c, pat):
    while c and c != "CKern":
        base, body = classes.get(c, (None, ""))
        if re.search(pat, body):
            return True
        c = base
    return False


kerns = sorted(c for c in classes if c != "CKern" and is_kernel(c))
concrete = [c for c in kerns if not re.search(r"=\s*0\s*;", classes[c][1]) or c in ("CCmpndKern",)]
print(f"{len(kerns)} CKern subclasses in CKern.h")
cols = list(METHODS)
print("kernel".ljust(28) + " ".join(k[:16].ljust(16) for k in cols))
tot = {k: 0 for k in cols}
for c in kerns:
    row = []
    for k in cols:
        h = has(c, METHODS[k])
        tot[k] += h
        row.append(("yes" if h else "-").ljust(16))
    print(c.ljust(28) + " ".join(row))
print("TOTAL".ljust(28) + " ".join(f"{tot[k]}/{len(kerns)}".ljust(16) for k in cols))
