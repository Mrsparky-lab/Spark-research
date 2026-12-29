"""Part 5f: Python side of unicache5f.cu. Same buffers and API as unimem.py (5e); the library differs only on the CPU
side (io_uring service thread), so the 5e UniLayer is reused and only stats / config are extended."""
import ctypes
from unimem import load_lib as _load, UniLayer, UniService, bag  # noqa: F401

STAT_KEYS_5E = ["d_calls", "d_rows", "d_pages_ssd", "d_pages_pf", "pf_calls", "pf_rows", "pf_pages_ssd", "errors", "d_us"]


def load_lib(path, is5f):
    lib = _load(path)
    if is5f:
        lib.uc_config.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.is5f = is5f
    return lib


def layer_stats(layer):
    """Stats for a UniLayer of either library (5f returns two more counters)."""
    n = 11 if layer.lib.is5f else 9
    o = (ctypes.c_long * n)(); layer.lib.uc_stats(layer.h, o)
    r = dict(zip(STAT_KEYS_5E + ["d_pages_inflight", "pf_dropped"], o[:]))
    r["gpu_wait_timeouts"] = int(layer.dcnt[1].item())
    return r
