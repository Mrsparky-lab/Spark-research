"""Nibble-order test via the intermediate dimension: w1/w3 rows (unpacked index j)
vs w2 columns (packed along j). Per-neuron norm co-variation is only consistent
under the correct nibble order."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, dq
ly = dq.Layer(sys.argv[1], int(sys.argv[2]))
for order in (True, False):
    dq.LOW_FIRST = order
    cs = []
    for e in range(0, 384, 32):
        g = np.linalg.norm(ly.expert(e, "w1"), axis=1); u = np.linalg.norm(ly.expert(e, "w3"), axis=1)
        d = np.linalg.norm(ly.expert(e, "w2"), axis=0)
        cs.append(np.corrcoef(np.log(g * u), np.log(d))[0, 1])
    print("low_first" if order else "high_first", "mean corr(|gate||up|, |down|) over neurons:", np.mean(cs), np.round(cs, 3))
