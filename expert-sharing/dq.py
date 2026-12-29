"""Exact dequantisation of the checkpoint's expert formats in numpy.

Routed experts: weight stored as I8 with two FP4 (E2M1) codes per byte,
shape [out, in/2]; scale stored as F8_E8M0, shape [out, in/32]
(one power-of-two scale per 1x32 block along the input dimension, MXFP4-like).

Shared expert: weight F8_E4M3 [out, in]; scale F8_E8M0 [out/32, in/32]
(one power-of-two scale per 32x32 block).
"""
import json, os
import numpy as np

# E2M1 code -> value. bit3 = sign, bits2..1 = exponent, bit0 = mantissa.
FP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

# low nibble holds the first (even-index) element unless LOW_FIRST is False
LOW_FIRST = True


def _e4m3_lut():
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            lut[b] = np.nan  # e4m3fn has NaN only at S.1111.111
        elif e == 0:
            lut[b] = s * (m / 8.0) * 2.0 ** -6
        else:
            lut[b] = s * (1 + m / 8.0) * 2.0 ** (e - 7)
    return lut


E4M3_LUT = _e4m3_lut()


def e8m0(b):
    b = b.astype(np.int32)
    out = np.ldexp(np.float32(1.0), b - 127).astype(np.float32)
    out[b == 255] = np.nan
    return out


# byte -> pair of decoded fp4 values, for fast decoding
_pair = np.stack([FP4_LUT[np.arange(256) & 0xF], FP4_LUT[np.arange(256) >> 4]], 1)


class Layer:
    def __init__(self, root, L):
        self.dir = os.path.join(root, f"L{L}")
        self.man = json.load(open(os.path.join(self.dir, "manifest.json")))
        self.L = L
        self.pre = f"layers.{L}.ffn."

    def _raw(self, name):
        m = self.man[self.pre + name]
        return np.fromfile(os.path.join(self.dir, m["file"]), dtype=np.uint8), m

    def expert(self, e, w):
        """Dequantised routed expert e, projection w in {'w1','w2','w3'} as float32 [out, in]."""
        q, mq = self._raw(f"experts.{e}.{w}.weight")
        s, ms = self._raw(f"experts.{e}.{w}.scale")
        assert mq["dtype"] == "I8" and ms["dtype"] == "F8_E8M0", (mq, ms)
        out, half = mq["shape"]
        pair = _pair if LOW_FIRST else _pair[:, ::-1]
        v = pair[q].reshape(out, half * 2)
        so, sg = ms["shape"]
        assert so == out and sg * 32 == half * 2
        sc = e8m0(s).reshape(out, sg)
        v = (v.reshape(out, sg, 32) * sc[:, :, None]).reshape(out, half * 2)
        return v

    def codes(self, e, w):
        q, mq = self._raw(f"experts.{e}.{w}.weight")
        out, half = mq["shape"]
        lo, hi = q & 0xF, q >> 4
        return np.stack([lo, hi], 1) if LOW_FIRST else np.stack([hi, lo], 1)

    def shared(self, w):
        q, mq = self._raw(f"shared_experts.{w}.weight")
        s, ms = self._raw(f"shared_experts.{w}.scale")
        assert mq["dtype"] == "F8_E4M3" and ms["dtype"] == "F8_E8M0"
        out, inn = mq["shape"]
        v = E4M3_LUT[q].reshape(out, inn)
        bo, bi = ms["shape"]
        sc = e8m0(s).reshape(bo, bi)
        v = (v.reshape(bo, out // bo, bi, inn // bi) * sc[:, None, :, None]).reshape(out, inn)
        return v

    def norm_weight(self):
        p = os.path.join(self.dir, "ffn_norm.weight.bin")
        if not os.path.exists(p):
            return None
        raw = np.fromfile(p, dtype=np.uint16)
        return (raw.astype(np.uint32) << 16).view(np.float32)

    @property
    def n_experts(self):
        return len([k for k in self.man if k.endswith(".w1.weight") and ".experts." in k])
