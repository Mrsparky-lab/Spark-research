"""Part 11e: Qwen4-35B-A3B in PyTorch (transformers qwen4_moe text model) with swappable routed experts.

- Non-expert weights: the original BF16 checkpoint (non-expert shards only).
- n-gram (PLE) table: BF16, memory-mapped from disk, gathered on the CPU (never put on the GPU).
- Routed experts, either
    'student': our GPTQ Q2_0 GGUF, codes FROZEN (packed 2-bit, on GPU), per-block scale d = d0 * exp(s), s trainable
    'teacher': the UD-Q4_K_XL GGUF experts dequantised to BF16 (Q4_K/Q5_K/Q6_K)
"""
import json, os, sys, glob, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

GGUF_PY = os.path.expanduser("~/p11/src/llama.cpp/gguf-py")
sys.path.insert(0, GGUF_PY)
from gguf import GGUFReader, GGMLQuantizationType as QT
from gguf.quants import dequantize as gguf_dequant

HF = os.path.expanduser("~/p11e/hf")
STUDENT = os.path.expanduser("~/p11c/models/qwen4-2bit-gptq-q2_0/Qwen4-35B-A3B-P11C-gptq-00001-of-00003.gguf")
TEACHER = os.path.expanduser("~/p11c/models/ref-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
TABLE = os.path.expanduser("~/p11e/table.bf16")
NL = 40


def open_split(first):
    if "-00001-of-" in first:
        n = int(first.split("-of-")[1][:5])
        files = [first.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, n + 1)]
    else:
        files = [first]
    t = {}
    for f in files:
        for x in GGUFReader(f, "r").tensors:
            t[x.name] = x
    return t


class Q2Experts(nn.Module):
    """Routed experts with frozen Q2_0 codes. value = (code - 1) * d, d = d0 * exp(s) per block of 64 inputs."""

    def __init__(self, tg, tu, td):
        super().__init__()
        for name, t in (("gate", tg), ("up", tu), ("down", td)):
            assert t.tensor_type == QT.Q2_0, t.tensor_type
            ne0, ne1, ne2 = [int(v) for v in t.shape[:3]]
            b = np.asarray(t.data).reshape(ne2, ne1, ne0 // 64, 18)
            d0 = torch.from_numpy(b[..., :2].copy().view(np.float16)[..., 0].astype(np.float32))
            qs = torch.from_numpy(b[..., 2:].copy())  # [E, R, nb, 16] uint8, 4 codes per byte
            self.register_buffer(f"{name}_qs", qs.cuda(), persistent=False)
            self.register_buffer(f"{name}_d0", d0.cuda(), persistent=False)
            self.register_parameter(f"{name}_s", nn.Parameter(torch.zeros_like(d0, device="cuda")))
        self.act_fn = F.silu

    def full_weight(self, name, dtype=torch.bfloat16):
        """dequantise all experts of one tensor: [E, R, C] (bf16; gradient flows to s through the scale)."""
        qs = getattr(self, f"{name}_qs")  # [E, R, nb, 16] uint8
        c = torch.stack([(qs >> (2 * k)) & 3 for k in range(4)], -1).reshape(*qs.shape[:3], 64)
        d = getattr(self, f"{name}_d0") * torch.exp(getattr(self, f"{name}_s"))  # [E, R, nb] fp32
        w = (c.to(dtype) - 1) * d[..., None].to(dtype)
        return w.reshape(qs.shape[0], qs.shape[1], -1)

    def scales_fp16(self, name):
        return (getattr(self, f"{name}_d0") * torch.exp(getattr(self, f"{name}_s"))).half()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return moe_dispatch(hidden_states, top_k_index, top_k_weights,
                            self.full_weight("gate"), self.full_weight("up"), self.full_weight("down"))


def moe_dispatch(hidden_states, top_k_index, top_k_weights, Wg, Wu, Wd):
    E = Wg.shape[0]
    # unbind once: its backward is a single stack, instead of one full-size zero tensor per expert slice
    Wg, Wu, Wd = Wg.unbind(0), Wu.unbind(0), Wd.unbind(0)
    with torch.no_grad():
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E).tolist()
        tok = order // top_k_index.shape[1]
        pos = order % top_k_index.shape[1]
    ys = []
    start = 0
    for e, n in enumerate(counts):
        if n == 0:
            continue
        ti = tok[start:start + n]; pi = pos[start:start + n]; start += n
        x = hidden_states[ti]
        h = F.silu(F.linear(x, Wg[e])) * F.linear(x, Wu[e])
        ys.append(F.linear(h, Wd[e]) * top_k_weights[ti, pi, None].to(h.dtype))
    y = torch.cat(ys, 0).to(hidden_states.dtype)
    return torch.zeros_like(hidden_states).index_add(0, tok, y)


class DenseExperts(nn.Module):
    """Teacher experts, dequantised from a K-quant GGUF to BF16."""

    def __init__(self, tg, tu, td):
        super().__init__()
        for name, t in (("gate", tg), ("up", tu), ("down", td)):
            ne0, ne1, ne2 = [int(v) for v in t.shape[:3]]
            w = gguf_dequant(np.asarray(t.data), t.tensor_type).reshape(ne2, ne1, ne0)
            self.register_buffer(name, torch.from_numpy(w).to(torch.bfloat16).cuda(), persistent=False)
            del w
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return moe_dispatch(hidden_states, top_k_index, top_k_weights, self.gate, self.up, self.down)


class MMapEmbedding(nn.Module):
    """nn.Embedding replacement for the 20.5B-value n-gram table: rows gathered from a memory-mapped BF16 file."""

    def __init__(self, path, rows, dim):
        super().__init__()
        self.mm = np.memmap(path, dtype=np.uint16, mode="r", shape=(rows, dim))
        self.dim = dim
        self.register_buffer("weight", torch.empty(0, device="cuda"), persistent=False)  # device probe only

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        uniq, inv = np.unique(flat, return_inverse=True)
        rows = torch.from_numpy(np.ascontiguousarray(self.mm[uniq])).view(torch.bfloat16).cuda()
        return rows[torch.from_numpy(inv).cuda()].reshape(*ids.shape, self.dim)


def build_table(out=TABLE):
    """concatenate the 128 BF16 table shards from the HF checkpoint into one raw file (rows in shard order)."""
    from safetensors import safe_open
    idx = json.load(open(f"{HF}/model.safetensors.index.json"))["weight_map"]
    pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    n = 1 + max(int(k[len(pre):].split(".")[0]) for k in idx if k.startswith(pre))
    with open(out + ".tmp", "wb") as fh:
        for i in range(n):
            k = f"{pre}{i}.weight"
            with safe_open(f"{HF}/{idx[k]}", "pt") as f:
                t = f.get_tensor(k)
            fh.write(t.view(torch.uint16).numpy().tobytes())
    os.replace(out + ".tmp", out)
    return n


def load_model(experts="student", attn="sdpa", layers_debug=None):
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    cfg = AutoConfig.from_pretrained(HF).text_config
    cfg._attn_implementation = attn
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = M.Qwen4MoeForCausalLM(cfg)
    torch.set_default_dtype(torch.float32)
    G = open_split(STUDENT if experts == "student" else TEACHER)
    t0 = time.time()
    for L, layer in enumerate(model.model.layers):
        args = [G[f"blk.{L}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down")]
        layer.mlp.experts = Q2Experts(*args) if experts == "student" else DenseExperts(*args)
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            nrows = int(emb.ngram_embedding.weight.shape[0])
            dim = int(emb.ngram_embedding.weight.shape[1])
            emb.ngram_embedding = MMapEmbedding(TABLE, os.path.getsize(TABLE) // (2 * dim), dim)
    print(f"experts loaded ({experts}) in {time.time() - t0:.0f}s", flush=True)
    # remaining (non-expert) params/buffers from the BF16 checkpoint
    from safetensors import safe_open
    idx = json.load(open(f"{HF}/model.safetensors.index.json"))["weight_map"]
    want = {}
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if p.device.type != "meta" or "rotary_emb" in name:
            continue
        hk = ("model.language_model." + name[len("model."):]) if name.startswith("model.") else name
        want[name] = hk
    byfile = {}
    for name, hk in want.items():
        if hk not in idx:
            byfile.setdefault(None, []).append(name)
        else:
            byfile.setdefault(idx[hk], []).append(name)
    missing = byfile.pop(None, [])
    for fn, names in byfile.items():
        with safe_open(f"{HF}/{fn}", "pt", device="cpu") as f:
            for name in names:
                t = f.get_tensor(want[name])
                mod_name, _, attr = name.rpartition(".")
                mod = model.get_submodule(mod_name)
                old = getattr(mod, attr)
                new = t.to(device="cuda")
                if isinstance(old, nn.Parameter):
                    setattr(mod, attr, nn.Parameter(new, requires_grad=False))
                else:
                    mod._buffers[attr] = new
    # non-persistent buffers (rotary inv_freq) -> rebuild
    still = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    rot = model.model.rotary_emb
    inv, sc = rot.compute_default_rope_parameters(cfg)
    rot.inv_freq = inv.cuda(); rot.original_inv_freq = inv.clone().cuda(); rot.attention_scaling = sc
    still = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    stillp = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if still or stillp or missing:
        raise SystemExit(f"unloaded: buffers {still[:10]} params {stillp[:10]} missing-in-ckpt {missing[:10]}")
    for n, p in model.named_parameters():
        p.requires_grad_(n.endswith("_s"))
    model.eval()
    return model


def hidden(model, ids):
    return model.model(input_ids=ids, use_cache=False).last_hidden_state
