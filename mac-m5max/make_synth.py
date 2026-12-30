"""Part 12: write a synthetic model file with the exact shapes of Part 3's model B
(V=8192, D=448, L=8, H=7) in the format cache-tricks/cpu_drafter.c reads.
Random ternary weights: the cache footprint and work per token are identical to the trained
model; the tokens it emits are meaningless (only used for the interference test).
usage: python make_synth.py OUT.bin"""
import struct, sys
import numpy as np
V, D, L, CTX, H, PLEN, STEPS = 8192, 448, 8, 256, 7, 16, 128
r = np.random.default_rng(0)
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<6i", V, D, L, CTX, H, 0))
    f.write((r.standard_normal((V, D)) * 0.02).astype(np.float32).tobytes())
    f.write((r.standard_normal((CTX, D)) * 0.02).astype(np.float32).tobytes())
    f.write(np.ones(D, np.float32).tobytes())
    for _ in range(L):
        f.write(np.ones(D, np.float32).tobytes()); f.write(np.ones(D, np.float32).tobytes())
        for O, K in ((3 * D, D), (D, D), (4 * D, D), (D, 4 * D)):
            f.write(struct.pack("<f", 0.02))
            f.write(r.integers(-1, 2, (O, K)).astype(np.int8).tobytes())
            f.write(np.zeros((O, K), np.float32).tobytes())
    f.write(struct.pack("<2i", PLEN, STEPS))
    f.write(r.integers(0, V, PLEN).astype(np.int32).tobytes())
    f.write(np.zeros(STEPS, np.int32).tobytes()); f.write(np.zeros((STEPS, V), np.float32).tobytes())
