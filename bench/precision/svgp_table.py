"""Summarise `benchPrecision svgp` logs and apply the CIP-0068 SVGP rule.

    python svgp_table.py LOG...

Each number is a KL between predictions in millinats per test point: for "double",
between minibatch seeds; otherwise from the double run with the same minibatches.
"""
import math
import re
import statistics
import sys

STAGES = ["double", "solve", "solve+product", "kernel+solve+product", "all"]


def read(paths):
    cells = {}
    for p in paths:
        for line in open(p):
            if not line.startswith("SVGP "):
                continue
            kv = dict(re.findall(r"(\w+)=(\S+)", line))
            runs = re.search(r"stages=\S+((?: (?:fail|[-+.\deinfa]+))+)(?: |$)", line).group(1).split()
            key = (kv["problem"], float(kv["sd"]), float(kv["jitter"]), kv["natgrad"])
            cells.setdefault(key, {})[kv["stages"]] = [math.inf if r == "fail" else float(r) for r in runs]
    return cells


def show(v):
    bad = sum(not math.isfinite(x) for x in v)
    if bad == len(v):
        return "fail"
    text = "%.2g" % statistics.median(x for x in v if math.isfinite(x))
    return text + (" (%d of %d fail)" % (bad, len(v)) if bad else "")


def main(paths):
    cells = read(paths)
    print("Median KL over seeds, millinats per test point.\n")
    print("| Problem | Noise sd | Jitter | Step | Between minibatch seeds, double | "
          + " | ".join(STAGES[1:]) + " |")
    print("|" + "---|" * (4 + len(STAGES)))
    for key in sorted(cells, key=lambda k: (k[0], -k[1], -k[2], k[3])):
        c = cells[key]
        print("| %s | %g | %.0e | %s | " % (key[0], key[1], key[2], key[3])
              + " | ".join(show(c[s]) if s in c else "" for s in STAGES) + " |")
    print("\nRule: noise sd of 0.1 or more and jitter of at least 1e-6, no failures, and a "
          "median at most a tenth of the median between minibatch seeds.\n")
    for step in ("gram", "lq"):
        use = {k: v for k, v in cells.items() if k[3] == step and k[1] >= 0.1 and k[2] >= 0.99e-6}
        for s in STAGES[1:]:
            fails, worst, where, missing = 0, 0.0, None, 0
            for k, v in use.items():
                if s not in v or "double" not in v:
                    missing += 1
                    continue
                fails += sum(not math.isfinite(x) for x in v[s] + v["double"])
                ratio = statistics.median(v[s]) / statistics.median(v["double"])
                if not ratio <= worst:
                    worst, where = ratio, k
            verdict = "met" if use and not missing and not fails and worst <= 0.1 else "not met"
            print("- %s, %s: %s. %d cells, %d failed runs, worst ratio %.2g%s" % (
                step, s, verdict, len(use), fails, worst, " at %s sd %g jitter %.0e" % where[:3] if where else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
