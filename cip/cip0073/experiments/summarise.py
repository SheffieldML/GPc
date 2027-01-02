"""Mean errors for CIP-0073, from the files next to this script. A failed fit counts as 0.5."""
import collections
import csv
import math
import pathlib

HERE = pathlib.Path(__file__).parent
CRITERIA = ("entropy", "random", "expected", "random-then-expected", "random-then-entropy")


def table(title, D):
    print(f"\n{title}\n| Labels wrong | Points | " + " | ".join(CRITERIA) + " |\n|" + "---|" * 7)
    for flip, M in sorted({k[:2] for k in D}):
        v = [D.get((flip, M, c)) for c in CRITERIA]
        print(f"| {flip}% | {M} | " + " | ".join(f"{sum(x) / len(x):.3f}" if x else "" for x in v) + " |")


for name in ("synthetic_6_rounds", "synthetic_15_rounds"):
    D = collections.defaultdict(list)
    for line in open(HERE / f"{name}.txt"):
        if line[0] != "#":
            _, flip, M, c, e, _ = line.split()
            D[int(flip), int(M), c].append(0.5 if math.isnan(float(e)) else float(e))
    table(name, D)
D = collections.defaultdict(list)
for r in csv.DictReader(open(HERE / "real.csv")):
    D[round(100 * float(r["flip"])), int(r["M"]), r["criterion"]].append(float(r["error"]) if r["status"] == "ok" else 0.5)
table("real (8 tasks, 5 splits)", D)
