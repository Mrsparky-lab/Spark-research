"""Part 10 ("MrSparky v0"): a small hybrid language model with switchable ingredients.

Every ingredient can be switched off, so the same code builds the baselines:
  quant   : "dense" (BF16 autocast) or "ternary" (BitNet b1.58-style QAT, as Part 3 B:
            absmean ternary weights, one scale per tensor, 8-bit per-token activations, STE)
  pattern : one letter per layer, "A" = causal softmax attention, "M" = Mamba-2 (SSD) mixer.
            "AAAAAAAA" is a plain transformer; "MMMAMMMA" puts attention in 1 of 4 layers.
  pos     : "learned" (Part 3 style, limited to the training context) or "none" (NoPE;
            the Mamba layers carry order information, as in Jamba)
  mem     : layers whose FFN is replaced by a product-key memory layer (Part 5a)

The Mamba-2 mixer is written in plain PyTorch. Its chunked scan follows the
"SSD minimal" listing from state-spaces/mamba (mamba_ssm/modules/ssd_minimal.py,
Apache-2.0, Gu and Dao 2024), rewritten here without einops and with one B/C group
shared by all heads. No custom CUDA or Triton kernels are used.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Lin(nn.Module):
    def __init__(self, i, o, quant):
        super().__init__()
        self.quant = quant
        self.weight = nn.Parameter(torch.empty(o, i))
        nn.init.normal_(self.weight, std=0.02)
        self.frozen = None

    def qweight(self):
        w = self.weight
        if self.quant != "ternary":
            return w
        s = w.abs().mean().clamp(min=1e-5)
        wq = (w / s).round().clamp(-1, 1) * s
        return w + (wq - w).detach()

    def freeze(self):  # inference: quantise once
        with torch.no_grad():
            self.frozen = self.qweight().detach().to(torch.bfloat16)

    def forward(self, x):
        if self.quant == "ternary":
            s = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
            xq = (x * s).round().clamp(-128, 127) / s
            x = x + (xq - x).detach()
        w = self.frozen if self.frozen is not None else self.qweight()
        return F.linear(x, w.to(x.dtype) if self.frozen is not None else w)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.g.to(x.dtype), 1e-6)


# ------------------------------------------------------------------ Mamba-2 (SSD), plain PyTorch
def segsum(x):
    """x: (..., T) -> (..., T, T) with out[i, j] = sum_{k=j+1..i} x[k] (i >= j), -inf above the diagonal."""
    T = x.size(-1)
    xr = x[..., :, None].expand(*x.shape, T)
    m1 = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
    xr = xr.masked_fill(~m1, 0)
    xs = torch.cumsum(xr, dim=-2)
    m0 = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
    return xs.masked_fill(~m0, -torch.inf)


def ssd_chunked(X, A, Bm, Cm, L, init=None):
    """X: (b,t,h,p)  A: (b,t,h)  Bm, Cm: (b,t,n)  t % L == 0.  Returns Y (b,t,h,p), final state (b,h,p,n)."""
    b, t, h, p = X.shape
    c = t // L
    X = X.view(b, c, L, h, p)
    Bm = Bm.view(b, c, L, -1)
    Cm = Cm.view(b, c, L, -1)
    A = A.view(b, c, L, h).permute(0, 3, 1, 2)  # b h c l
    Acs = torch.cumsum(A, dim=-1)
    Ld = torch.exp(segsum(A))  # b h c l s
    CB = torch.einsum("bcln,bcsn->bcls", Cm, Bm)
    Ydiag = torch.einsum("bhcls,bcshp->bclhp", Ld * CB[:, None], X)
    dstates = torch.exp(Acs[..., -1:] - Acs)  # b h c l
    states = torch.einsum("bcln,bhcl,bclhp->bchpn", Bm, dstates, X)
    if init is None:
        init = torch.zeros_like(states[:, :1])
    else:
        init = init[:, None]
    states = torch.cat([init, states], dim=1)
    dchunk = torch.exp(segsum(F.pad(Acs[..., -1], (1, 0))))  # b h c+1 c+1
    new = torch.einsum("bhzc,bchpn->bzhpn", dchunk, states)
    states, final = new[:, :-1], new[:, -1]
    Yoff = torch.einsum("bcln,bchpn,bhcl->bclhp", Cm, states, torch.exp(Acs))
    return (Ydiag + Yoff).reshape(b, t, h, p), final


class Mamba2(nn.Module):
    def __init__(self, d, quant, expand=1, headdim=64, d_state=64, d_conv=4, chunk=64):
        super().__init__()
        self.di = expand * d
        self.H = self.di // headdim
        self.P, self.N, self.K, self.chunk = headdim, d_state, d_conv, chunk
        self.cdim = self.di + 2 * d_state
        self.in_proj = Lin(d, 2 * self.di + 2 * d_state + self.H, quant)
        self.conv_w = nn.Parameter(torch.empty(self.cdim, d_conv).uniform_(-1, 1) / math.sqrt(d_conv))
        self.conv_b = nn.Parameter(torch.zeros(self.cdim))
        dt = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.H).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.H))
        self.norm = RMSNorm(self.di)
        self.out_proj = Lin(self.di, d, quant)

    def _split(self, zxbcdt):
        return zxbcdt.split([self.di, self.cdim, self.H], dim=-1)

    def forward(self, x, cache=None):
        """Full-sequence forward. If cache is a dict, it is filled with conv and SSM state for decoding."""
        Bsz, T, _ = x.shape
        z, xbc, dt = self._split(self.in_proj(x))
        xbc_raw = xbc
        xbc = F.conv1d(F.pad(xbc.transpose(1, 2), (self.K - 1, 0)), self.conv_w[:, None, :].to(xbc.dtype),
                       self.conv_b.to(xbc.dtype), groups=self.cdim).transpose(1, 2)
        xbc = F.silu(xbc)
        xs, Bm, Cm = xbc.split([self.di, self.N, self.N], dim=-1)
        with torch.autocast("cuda", enabled=False):
            dt = F.softplus(dt.float() + self.dt_bias)  # b t h
            A = -torch.exp(self.A_log.float())
            xh = xs.float().view(Bsz, T, self.H, self.P)
            pad = (-T) % self.chunk
            Xd, Ad, Bf, Cf = xh * dt[..., None], A * dt, Bm.float(), Cm.float()
            if pad:  # padded steps have dt = 0: no input, no decay, so the final state is unchanged
                Xd, Ad, Bf, Cf = (F.pad(u, (0, 0) * (u.dim() - 2) + (0, pad)) for u in (Xd, Ad, Bf, Cf))
            y, final = ssd_chunked(Xd, Ad, Bf, Cf, self.chunk)
            y = y[:, :T] + xh * self.D[:, None]
        if cache is not None:
            tail = xbc_raw[:, -(self.K - 1):].transpose(1, 2)
            if tail.shape[-1] < self.K - 1:
                tail = F.pad(tail, (self.K - 1 - tail.shape[-1], 0))
            cache["conv"] = tail.float()
            cache["ssm"] = final
        y = self.norm(y.reshape(Bsz, T, self.di).to(x.dtype) * F.silu(z))
        return self.out_proj(y)

    def step(self, x, cache):
        """x: (b,1,d). One recurrent step."""
        z, xbc, dt = self._split(self.in_proj(x))
        win = torch.cat([cache["conv"], xbc[:, 0, :, None].float()], dim=-1)  # b c K
        cache["conv"] = win[..., 1:]
        xbc = F.silu((win * self.conv_w).sum(-1) + self.conv_b)  # b c
        xs, Bm, Cm = xbc.split([self.di, self.N, self.N], dim=-1)
        dt = F.softplus(dt[:, 0].float() + self.dt_bias)  # b h
        A = -torch.exp(self.A_log.float())
        xh = xs.view(-1, self.H, self.P)
        h = cache["ssm"] * torch.exp(dt * A)[..., None, None] + (dt[..., None] * xh)[..., None] * Bm[:, None, None, :]
        cache["ssm"] = h
        y = torch.einsum("bhpn,bn->bhp", h, Cm) + xh * self.D[:, None]
        y = self.norm(y.reshape(-1, 1, self.di).to(x.dtype) * F.silu(z))
        return self.out_proj(y)


# ------------------------------------------------------------------ attention, FFN, memory layer
class Attn(nn.Module):
    def __init__(self, d, hd, quant):
        super().__init__()
        self.h = d // hd
        self.qkv = Lin(d, 3 * d, quant)
        self.o = Lin(d, d, quant)

    def forward(self, x, cache=None, maxlen=0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            K = torch.zeros(B, self.h, maxlen, C // self.h, device=x.device, dtype=k.dtype)
            Vv = torch.zeros_like(K)
            K[:, :, :T], Vv[:, :, :T] = k, v
            cache["k"], cache["v"], cache["n"] = K, Vv, T
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(a.transpose(1, 2).reshape(B, T, C))

    def step(self, x, cache):
        B, _, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, 1, self.h, -1).transpose(1, 2) for t in (q, k, v))
        n = cache["n"]
        cache["k"][:, :, n:n + 1] = k
        cache["v"][:, :, n:n + 1] = v
        cache["n"] = n + 1
        a = F.scaled_dot_product_attention(q, cache["k"][:, :, :n + 1], cache["v"][:, :, :n + 1])
        return self.o(a.transpose(1, 2).reshape(B, 1, C))


class FFN(nn.Module):
    def __init__(self, d, quant):
        super().__init__()
        self.fc1 = Lin(d, 4 * d, quant)
        self.fc2 = Lin(4 * d, d, quant)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class PKM(nn.Module):
    """Product-key memory layer, as Part 5a (Lample et al. 2019), with a smaller table."""

    def __init__(self, d, quant, n_sub, H, dk, k):
        super().__init__()
        self.n_sub, self.H, self.dk, self.k = n_sub, H, dk, k
        self.qproj = Lin(d, H * dk, quant)
        self.keys = nn.Parameter(torch.randn(H, 2, n_sub, dk // 2) / math.sqrt(dk // 2))
        self.values = nn.Parameter(torch.randn(n_sub * n_sub, d) * d ** -0.5)

    def forward(self, x):
        B, T, C = x.shape
        N = B * T
        H, k, ns, h2 = self.H, self.k, self.n_sub, self.dk // 2
        q = self.qproj(x.reshape(N, C)).view(N, H, 2, h2)
        q = F.rms_norm(q.float(), (h2,), None, 1e-6)
        s = torch.einsum("nhpd,hpkd->nhpk", q, self.keys.float())
        s1, i1 = s[:, :, 0].topk(k, dim=-1)
        s2, i2 = s[:, :, 1].topk(k, dim=-1)
        sc, ij = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).view(N, H, k * k).topk(k, dim=-1)
        idx = i1.gather(-1, ij // k) * ns + i2.gather(-1, ij % k)
        w = F.softmax(sc, dim=-1)
        vals = self.values if self.values.dtype == x.dtype else self.values
        o = F.embedding_bag(idx.view(-1, k), vals, per_sample_weights=w.view(-1, k).to(vals.dtype), mode="sum")
        return o.view(N, H, C).sum(1).view(B, T, C).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg, kind, mem):
        super().__init__()
        d, q = cfg["dim"], cfg["quant"]
        self.kind = kind
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        if kind == "A":
            self.mix = Attn(d, cfg["head_dim"], q)
        else:
            self.mix = Mamba2(d, q, expand=cfg["expand"], headdim=cfg["head_dim"], d_state=cfg["d_state"], chunk=cfg["chunk"])
        self.ff = PKM(d, q, cfg["n_sub"], cfg["mem_heads"], cfg["mem_dk"], cfg["mem_k"]) if mem else FFN(d, q)

    def forward(self, x, cache=None, maxlen=0):
        if cache is None:
            x = x + self.mix(self.n1(x))
        elif self.kind == "A":
            x = x + self.mix(self.n1(x), cache, maxlen)
        else:
            x = x + self.mix(self.n1(x), cache)
        return x + self.ff(self.n2(x))

    def step(self, x, cache):
        x = x + self.mix.step(self.n1(x), cache)
        return x + self.ff(self.n2(x))


class LM(nn.Module):
    def __init__(self, cfg, vocab):
        super().__init__()
        self.cfg = cfg
        d = cfg["dim"]
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.pos = None
        if cfg["pos"] == "learned":
            self.pos = nn.Embedding(cfg["ctx"], d)
            nn.init.normal_(self.pos.weight, std=0.01)
        mem = set(cfg["mem_layers"])
        self.blocks = nn.ModuleList([Block(cfg, kind, i in mem) for i, kind in enumerate(cfg["pattern"])])
        self.nf = RMSNorm(d)
        self.V = vocab

    def embed(self, idx, start=0):
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos.weight[start:start + idx.shape[1]]
        return x

    def forward(self, idx, tgt=None):
        x = self.embed(idx)
        for b in self.blocks:
            x = b(x)
        logits = F.linear(self.nf(x), self.tok.weight)
        if tgt is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, self.V), tgt.reshape(-1))

    # -------- inference with caches (attention KV cache, Mamba conv + SSM state)
    def freeze(self):
        for m in self.modules():
            if isinstance(m, Lin):
                m.freeze()

    @torch.no_grad()
    def prefill(self, idx, maxlen):
        caches = [dict() for _ in self.blocks]
        x = self.embed(idx)
        for b, c in zip(self.blocks, caches):
            x = b(x, c, maxlen)
        return F.linear(self.nf(x[:, -1:]), self.tok.weight), caches, idx.shape[1]

    @torch.no_grad()
    def step(self, tok, caches, pos):
        x = self.embed(tok, pos)
        for b, c in zip(self.blocks, caches):
            x = b.step(x, c)
        return F.linear(self.nf(x), self.tok.weight)


def cache_bytes(caches):
    n = 0
    for c in caches:
        for k in ("k", "v", "conv", "ssm"):
            if k in c:
                n += c[k].numel() * c[k].element_size()
    return n
