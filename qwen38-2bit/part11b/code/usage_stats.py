import numpy as np, sys, json, glob, os
d = sys.argv[1]; tag = sys.argv[2]; out = sys.argv[3]
res = {}
C = []
for L in range(48):
    ids = np.fromfile(f"{d}/L{L}.ids", dtype=np.int32).reshape(-1, 10)
    c = np.bincount(ids.reshape(-1), minlength=512)
    C.append(c)
C = np.array(C)
np.save(out, C)
s = np.sort(C, 1)[:, ::-1]; tot = s.sum(1, keepdims=True)
cs = np.cumsum(s, 1) / tot
top10 = cs[:, 50]; top25 = cs[:, 127]; top50 = cs[:, 255]
bottom25 = 1 - cs[:, 383]
never = (C == 0).sum(1)
print(tag, "tokens", int(C[0].sum() // 10))
print("top10%% share mean %.3f (min %.3f max %.3f); top25%% %.3f; top50%% %.3f; bottom25%% %.4f; bottom50%% %.4f" % (top10.mean(), top10.min(), top10.max(), top25.mean(), top50.mean(), bottom25.mean(), (1 - cs[:, 255]).mean()))
print("never-used per layer: mean %.1f max %d total %d; <0.01%% hits: %d" % (never.mean(), never.max(), never.sum(), int((C / tot < 1e-4).sum())))
print("per-layer top10:", " ".join("%.2f" % x for x in top10))
