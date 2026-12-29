"""Tokenise TinyStories once for every run.

Usage: python -I prep.py <raw_parquet_dir> <out_dir> [vocab_size]

Trains one byte-level BPE (default 8192 tokens) on the first 200k training
stories, then encodes the training shards and the official validation split
into flat uint16 token files (train.bin, val.bin). Stories are separated by an
end-of-text token. All runs read the same files, so the split is identical.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

raw, out = sys.argv[1], sys.argv[2]
vocab = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
os.makedirs(out, exist_ok=True)


def stories(pattern):
    texts = []
    for f in sorted(glob.glob(os.path.join(raw, pattern))):
        texts += [t for t in pq.read_table(f, columns=["text"]).column("text").to_pylist() if t and t.strip()]
    return texts


t0 = time.time()
train = stories("train-*.parquet")
val = stories("validation-*.parquet")
print(f"stories: train {len(train)} val {len(val)} ({time.time()-t0:.0f}s)", flush=True)

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(train[:200_000], trainer=tr)
tok.save(os.path.join(out, "tokenizer.json"))
eot = tok.token_to_id("<|endoftext|>")
print(f"tokenizer trained, vocab {tok.get_vocab_size()} eot {eot} ({time.time()-t0:.0f}s)", flush=True)


def encode(texts, path):
    chunks = []
    for i in range(0, len(texts), 20_000):
        for e in tok.encode_batch(texts[i:i + 20_000]):
            chunks.append(np.asarray(e.ids + [eot], dtype=np.uint16))
    arr = np.concatenate(chunks)
    arr.tofile(path)
    return int(arr.size)


meta = {"vocab": tok.get_vocab_size(), "eot": eot,
        "train_stories": len(train), "val_stories": len(val),
        "train_tokens": encode(train, os.path.join(out, "train.bin")),
        "val_tokens": encode(val, os.path.join(out, "val.bin"))}
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
print(meta, f"({time.time()-t0:.0f}s)", flush=True)
