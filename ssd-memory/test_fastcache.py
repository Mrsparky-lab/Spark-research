"""Correctness check of fastcache.c against numpy on a small random table (CPU only)."""
import ctypes, os, sys, numpy as np
lib = ctypes.CDLL(sys.argv[1]); path = sys.argv[2]
lib.fc_new.restype = ctypes.c_void_p
lib.fc_new.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int]
lib.fc_preload.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
lib.fc_fetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
lib.fc_free.argtypes = [ctypes.c_void_p]
NR, RB, RPP = 65536, 896, 4; NP = NR // RPP
rs = np.random.RandomState(0)
rows = rs.randint(0, 255, (NR, RB), dtype=np.uint8)
order = rs.permutation(NR)  # physical position -> logical row
buf = np.zeros((NP, 4096), np.uint8); buf[:, :RPP * RB] = rows[order].reshape(NP, RPP * RB); buf.tofile(path)
pos = np.empty(NR, np.int32); pos[order] = np.arange(NR, dtype=np.int32)
for page_mode in (0, 1):
    for frac in (0.0, 0.1, 1.0):
        nunits = NP if page_mode else NR; ns = int(frac * nunits)
        h = lib.fc_new(path.encode(), NR, RB, RPP, pos.ctypes.data, page_mode, ns, 16, 4); assert h
        if ns:
            u = np.ascontiguousarray(rs.permutation(nunits)[:ns].astype(np.int64)); assert lib.fc_preload(h, u.ctypes.data, ns) == 0
        for n in (256, 8192, 300):
            idx = np.ascontiguousarray(rs.randint(0, NR, n).astype(np.int64)); idx[:10] = idx[0]
            out = np.zeros((n, RB), np.uint8); inv = np.zeros(n, np.int32)
            U = lib.fc_fetch(h, idx.ctypes.data, n, out.ctypes.data, inv.ctypes.data)
            assert U == len(np.unique(idx)), (U,)
            assert (out[:U][inv] == rows[idx]).all()
        lib.fc_free(h)
        print("ok", page_mode, frac)
os.remove(path); print("ALL OK")
