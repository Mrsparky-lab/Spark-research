"""Part 5e: Python side of unicache.cu (hot rows in GPU-accessible memory, cold rows SSD -> unified staging)."""
import ctypes
import numpy as np
import torch
import torch.nn.functional as F

CAP = 1 << 16


def load_lib(path):
    lib = ctypes.CDLL(path)
    lib.uc_new.restype = ctypes.c_void_p
    lib.uc_new.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.uc_start.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.uc_fetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.uc_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.uc_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.uc_reset_stats.argtypes = [ctypes.c_void_p]
    lib.uc_free.argtypes = [ctypes.c_void_p]
    return lib


class UniLayer:
    """One memory layer. values: (nrows, d) bf16 CPU tensor (source of the hot rows); path: page-aligned table file;
    pos: int32 row -> file position; hot_rows: row ids to keep hot; hot_where: 'gpu' (cudaMalloc) or 'pinned'
    (pinned host memory read by the GPU in place)."""

    def __init__(self, lib, path, values, pos, hot_rows, hot_where="gpu", io_threads=16):
        self.lib = lib
        nrows, d = values.shape
        self.rowbytes = d * 2
        dev = "cuda"
        r2s = torch.full((nrows,), -1, dtype=torch.int32)
        hot_rows = torch.as_tensor(np.ascontiguousarray(hot_rows), dtype=torch.int64)
        r2s[hot_rows] = torch.arange(hot_rows.numel(), dtype=torch.int32)
        self.row2slot = r2s.to(dev)
        hv = values[hot_rows].contiguous() if hot_rows.numel() else torch.zeros(1, d, dtype=values.dtype)
        self.hot = hv.to(dev) if hot_where == "gpu" else hv.pin_memory()
        self.stamp = torch.zeros(nrows, dtype=torch.int32, device=dev)
        self.missidx = torch.zeros(nrows, dtype=torch.int32, device=dev)
        self.pfstamp = torch.zeros(nrows, dtype=torch.int32, device=dev)
        self.dcnt = torch.zeros(2, dtype=torch.int32, device=dev)
        pin = lambda n, dt: torch.zeros(n, dtype=dt).pin_memory()
        self.req = pin(4, torch.int32); self.rows = pin(CAP, torch.int64)
        self.stage = pin(CAP * self.rowbytes, torch.uint8); self.done = pin(4, torch.int32)
        self.pfreq = pin(4, torch.int32); self.pfrows = pin(CAP, torch.int64)
        ptrs = np.array([t.data_ptr() for t in (self.row2slot, self.hot, self.stamp, self.missidx, self.pfstamp, self.dcnt,
                                                self.req, self.rows, self.stage, self.done, self.pfreq, self.pfrows)], dtype=np.int64)
        self.pos = np.ascontiguousarray(pos, dtype=np.int32)
        self.h = lib.uc_new(path.encode(), nrows, self.rowbytes, self.pos.ctypes.data, ptrs.ctypes.data, io_threads)
        assert self.h
        self.st = 0; self.pst = 0
        self.out = torch.empty(CAP * self.rowbytes, dtype=torch.uint8, device=dev)
        self.d = d

    def fetch(self, idx):
        """idx: int64 CUDA tensor of row ids (any shape, n <= CAP). Returns (n, d) bf16 rows (a view of a reused buffer)."""
        idx = idx.reshape(-1).contiguous()
        n = idx.numel(); assert n <= CAP
        self.st += 1
        s = torch.cuda.current_stream().cuda_stream
        assert self.lib.uc_fetch(self.h, idx.data_ptr(), n, self.st, self.out.data_ptr(), s) == 0
        return self.out[: n * self.rowbytes].view(torch.bfloat16).view(n, self.d)

    def prefetch(self, idx):
        idx = idx.reshape(-1).contiguous()
        self.pst += 1
        assert self.lib.uc_prefetch(self.h, idx.data_ptr(), idx.numel(), self.pst, torch.cuda.current_stream().cuda_stream) == 0

    def stats(self):
        o = (ctypes.c_long * 9)(); self.lib.uc_stats(self.h, o)
        k = ["d_calls", "d_rows", "d_pages_ssd", "d_pages_pf", "pf_calls", "pf_rows", "pf_pages_ssd", "errors", "d_us"]
        r = dict(zip(k, o[:]))
        r["gpu_wait_timeouts"] = int(self.dcnt[1].item())
        return r

    def reset(self):
        self.lib.uc_reset_stats(self.h); self.dcnt[1] = 0

    def close(self):
        self.lib.uc_free(self.h)


class UniService:
    def __init__(self, lib, layers, prefetch):
        self.lib = lib
        arr = (ctypes.c_void_p * len(layers))(*[l.h for l in layers])
        self.arr = arr
        assert lib.uc_start(arr, len(layers), int(prefetch)) == 0

    def stop(self):
        self.lib.uc_stop()


def bag(rows, w, k, H, d):
    """Same embedding_bag call as the GPU-resident reference, on rows already gathered in index order."""
    n = rows.shape[0]
    ar = torch.arange(n, device=rows.device).view(-1, k)
    o = F.embedding_bag(ar, rows, per_sample_weights=w.reshape(-1, k).to(torch.bfloat16), mode="sum")
    return o.view(-1, H, d).sum(1)
