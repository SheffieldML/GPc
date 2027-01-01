"""Apply the decision rule in protocol.md to a results file.

A fit that failed counts as 50% error and a probability of one half."""
import sys
import numpy as np

T9 = 2.2622  # two-sided 5% point of Student's t, 9 degrees of freedom
TASKS = ("cancer", "cancer-pc2", "digits-odd", "digits-8", "digits-odd-pc2", "oil-1", "oil-2", "oil-3")
RULES = ("entropy", "random", "expected")
rows = [l.strip().split(",") for l in open(sys.argv[1])][1:]
assert len(rows) == 960
for r in rows:
    if r[-1] != "ok":
        r[5:8] = 0.5, np.log(2), 0.0
D = {(r[0], float(r[2]), int(r[3]), r[4], int(r[1])): [float(v) for v in r[5:8]] for r in rows}


def get(task, flip, M, rule, k):
    return np.array([D[task, flip, M, rule, s][k] for s in range(10)])


def compare(a, b):  # -1: a significantly lower; 1: significantly higher
    d = a - b
    se = d.std(ddof=1) / 10**0.5
    return 0 if se == 0 and d.mean() == 0 else int(np.sign(d.mean())) * int(abs(d.mean()) > T9 * se)


for k, measure in ((0, "test error"), (1, "negative log predictive probability")):
    print(f"\n{measure} (mean of ten splits): entropy, random, expected; "
          "then expected against entropy and random (+ better, - worse, . neither)")
    wins, losses, pair = [], [], {}
    for flip in (0.0, 0.1):
        for task in TASKS:
            for M in (25, 100):
                v = [get(task, flip, M, r, k) for r in RULES]
                c = [compare(v[2], v[0]), compare(v[2], v[1])]
                win, loss = c == [-1, -1], 1 in c
                if win: wins.append((task, flip, M))
                if loss: losses.append((task, flip, M))
                for name, x in (("expected v entropy", c[0]), ("expected v random", c[1]), ("random v entropy", compare(v[1], v[0]))):
                    pair.setdefault((name, flip), []).append(x)
                print(f"{flip:4.0%} {task:15s} M={M:<4d}" + "".join(f"{x.mean():8.3f}" for x in v)
                      + "   " + "".join("+.-"[x + 1] for x in c) + ("  WIN" if win else "  LOSS" if loss else ""))
    for (name, flip), x in pair.items():
        print(f"{name}, {flip:.0%} flipped: better {x.count(-1)}, worse {x.count(1)}, neither {x.count(0)}")
    src = {t.split("-")[0] for t, _, _ in wins}
    print(f"wins {len(wins)} (from {sorted(src)}), of which labels as given {sum(f == 0 for _, f, _ in wins)}; losses {len(losses)}")
    if k == 0:
        print("DECISION:", "GO" if len(wins) >= 3 and len(src) >= 2 else "STOP")
print("\nshare of active points mislabelled, 10% flipped: entropy, random, expected")
for task in TASKS:
    for M in (25, 100):
        print(f"{task:15s} M={M:<4d}" + "".join(f"{get(task, 0.1, M, r, 2).mean():8.2f}" for r in RULES))
