"""Write the protocol's splits for one task to standard output: make_data.py TASK SPLITS, from the top of the repository."""
import sys, numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
task, splits = sys.argv[1], int(sys.argv[2])
pc2 = task.endswith('-pc2'); base = task[:-4] if pc2 else task
if base == 'cancer': X, t = load_breast_cancer(return_X_y=True); y = np.where(t == 1, 1, -1)
elif base.startswith('digits'):
    X, t = load_digits(return_X_y=True); y = np.where(t % 2 == 1 if base == 'digits-odd' else t == 8, 1, -1)
else:
    R = [l.split() for l in open('examples/oilTrain.svml') if l.strip() and l[0] != '#']
    t = np.array([int(r[0]) for r in R]); X = np.zeros((len(R), 12))
    for i, r in enumerate(R):
        for f in r[1:]: a, b = f.split(':'); X[i, int(a) - 1] = float(b)
    y = np.where(t == int(base[-1]), 1, -1)
out = sys.stdout
for s in range(splits):
    A, B, ya, yb = train_test_split(X, y, test_size=0.3, random_state=s, stratify=y)
    m, sd = A.mean(0), A.std(0); sd[sd < 1e-12] = 1; A, B = (A - m) / sd, (B - m) / sd
    if pc2:
        P = PCA(2, svd_solver='full').fit(A); A, B = P.transform(A), P.transform(B); m, sd = A.mean(0), A.std(0); A, B = (A - m) / sd, (B - m) / sd
    for flip in (0.0, 0.1):
        bad = np.zeros(len(ya), int); bad[np.random.default_rng(500 + s).choice(len(ya), round(flip * len(ya)), replace=False)] = 1
        print(task, s, flip, len(A), len(B), A.shape[1], file=out)
        np.savetxt(out, np.c_[bad, np.where(bad, -ya, ya), A], fmt='%.10g'); np.savetxt(out, np.c_[0 * yb, yb, B], fmt='%.10g')
