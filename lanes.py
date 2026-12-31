"""The GPU side of Kura Engine: Gemma-4 E4B with one lane of memory per caller.

One pass over the weights serves every caller at once, whether they are writing a reply (one token each) or having new
words read (several). Attention is the only part done per caller.

Rows 0..n-1 of the memory are the callers writing a reply; the last SCRATCH rows are callers being read. Full-attention
layers keep every token. Sliding-window layers only look back WINDOW tokens, so they keep a ring of RING tokens. The spare
part of the ring is what lets a chunk of up to CHUNK tokens be written, and up to TRIM tokens be taken back.
"""
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.gemma4_text import logit_softcap

SCRATCH, CHUNK, TRIM = 4, 128, 128
GROW = 512


class DiskTable:
    """The per-layer word table: half of the model's bytes, but each token needs one row. It stays on disk, and macOS
    keeps the rows in use in memory it can take back at any time."""

    def __init__(self, folder: Path, name: str, config: dict) -> None:
        q = config["quantization"]
        q = q.get(name, q)
        self.group, self.bits = q["group_size"], q["bits"]
        self.parts = [self._map(folder, f"{name}.{part}") for part in ("weight", "scales", "biases")]

    @staticmethod
    def _map(folder: Path, tensor: str) -> np.memmap:
        for f in sorted(folder.glob("*.safetensors")):
            with f.open("rb") as h:
                size, = struct.unpack("<Q", h.read(8))
                info = json.loads(h.read(size)).get(tensor)
            if info:
                kind = {"U32": np.uint32, "BF16": np.uint16}[info["dtype"]]
                return np.memmap(f, kind, "r", 8 + size + info["data_offsets"][0], tuple(info["shape"]))
        raise KeyError(f"{tensor} is not in {folder}")

    def __call__(self, ids: list) -> mx.array:
        w, s, b = (mx.array(p[ids]) for p in self.parts)
        return mx.dequantize(w, s.view(mx.bfloat16), b.view(mx.bfloat16), group_size=self.group, bits=self.bits)


@dataclass
class Snapshot:
    """One caller's memory, set aside while they talk or listen."""
    tokens: list
    kv: list


class Lanes:
    def __init__(self, path: str, rows: int) -> None:
        model, self.tok, config = load(path, lazy=True, return_config=True)
        self.lm = model.language_model
        self.m = self.lm.model
        self.table = DiskTable(Path(path), "language_model.model.embed_tokens_per_layer", config)
        self.m.embed_tokens_per_layer = None  # not read yet, so it never takes GPU memory
        mx.eval(model.parameters())
        mx.set_cache_limit(256 << 20)  # by default MLX holds on to every buffer it has ever freed
        self.window = self.m.window_size
        self.ring = self.window + CHUNK + TRIM
        self.max_rows, self.n = rows, 0  # n callers are writing
        self.tokens = [[] for _ in range(rows + SCRATCH)]  # what each row's memory contains
        self.cap = 5 * GROW
        self.kv = {}
        for i, layer in enumerate(self.m.layers):
            a = layer.self_attn
            if a.has_kv:
                shape = (rows + SCRATCH, a.n_kv_heads, self.ring if a.is_sliding else self.cap, a.head_dim)
                self.kv[i] = [mx.zeros(shape, mx.bfloat16) for _ in range(2)]
        mx.eval(list(self.kv.values()))

    def scratch(self, k: int) -> int:
        return self.max_rows + k

    # --- moving callers in and out
    def park(self, row: int) -> Snapshot:
        used = len(self.tokens[row])
        kv = [[mx.contiguous(x[row:row + 1] if self.m.layers[i].self_attn.is_sliding else x[row:row + 1, :, :used]) for x in pair]
              for i, pair in self.kv.items()]
        mx.eval(kv)  # a real copy, so the big arrays stay free to be written in place
        return Snapshot(list(self.tokens[row]), kv)

    def load(self, row: int, snap: Snapshot, keep: int | None = None) -> None:
        """Put a caller back, keeping only their first `keep` tokens."""
        keep = len(snap.tokens) if keep is None else keep
        if not 0 <= len(snap.tokens) - keep <= TRIM:
            raise ValueError(f"cannot take back {len(snap.tokens) - keep} tokens")
        self._grow(len(snap.tokens))
        for pair, saved in zip(self.kv.values(), snap.kv):
            for j in (0, 1):
                pair[j][row:row + 1, :, :saved[j].shape[2]] = saved[j]
        self.tokens[row] = snap.tokens[:keep]

    def join(self, k: int) -> int:
        """The caller in scratch row k has been read and starts writing."""
        self.load(self.n, self.park(self.scratch(k)))
        self.n += 1
        return self.n - 1

    def leave(self, row: int) -> None:
        """Free a writing row. The last writing row moves into its place."""
        self.n -= 1
        if row != self.n:
            self.load(row, self.park(self.n))

    def _grow(self, need: int) -> None:
        if need <= self.cap:
            return
        extra = -(-(need - self.cap) // GROW) * GROW
        for i, pair in self.kv.items():
            if not self.m.layers[i].self_attn.is_sliding:
                self.kv[i] = [mx.concatenate([x, mx.zeros((*x.shape[:2], extra, x.shape[3]), x.dtype)], axis=2) for x in pair]
        self.cap += extra
        mx.eval(list(self.kv.values()))

    # --- one pass over the weights
    def _ring_mask(self, pos: np.ndarray, last: np.ndarray) -> np.ndarray:
        """Which ring entries a token at `pos` may see, when the newest token in its ring is at `last`."""
        slot = np.arange(self.ring)
        held = last[:, None] - (last[:, None] - slot) % self.ring  # the newest position that lands in each slot
        back = pos[:, None] - held
        return (held >= 0) & (back >= 0) & (back < self.window)

    def step(self, writing: list, reading: list) -> mx.array:
        """writing: the next token of rows 0..n-1. reading: (scratch k, tokens, is this the end of the text).

        Returns word scores for each writing row, then for each finished text, in order."""
        n = self.n
        if len(writing) != n:
            raise ValueError(f"{n} callers are writing but {len(writing)} tokens were given")
        ids, rows, pos, want, spans = list(writing), list(range(n)), [len(self.tokens[r]) for r in range(n)], list(range(n)), []
        for k, new, done in reading:
            if not 0 < len(new) <= CHUNK:
                raise ValueError(f"cannot read {len(new)} tokens at once")
            r, start = self.scratch(k), len(self.tokens[self.scratch(k)])
            spans.append((r, len(ids), len(ids) + len(new)))
            ids += new
            rows += [r] * len(new)
            pos += range(start, start + len(new))
            if done:
                want.append(len(ids) - 1)
        total, pos = len(ids), np.array(pos)
        self._grow(int(pos.max()) + 1)

        masks = []  # (rows, first query, last query, full-attention length, full mask, sliding mask)
        if n:
            size = int(pos[:n].max()) + 1
            masks.append((slice(0, n), 0, n, size, mx.array(np.arange(size) <= pos[:n, None])[:, None, None],
                          mx.array(self._ring_mask(pos[:n], pos[:n]))[:, None, None]))
        for r, a, b in spans:
            size, p = int(pos[b - 1]) + 1, pos[a:b]
            masks.append((slice(r, r + 1), a, b, size, mx.array(np.arange(size) <= p[:, None])[None, None],
                          mx.array(self._ring_mask(p, np.full(b - a, p[-1])))[None, None]))
        at, slots, row_ids = mx.array(pos), mx.array(pos % self.ring), mx.array(rows)

        m = self.m
        h = m.embed_tokens(mx.array(ids)) * m.embed_scale
        extra = m._project_per_layer_inputs(h, (self.table(ids) * m.embed_tokens_per_layer_scale).reshape(total, len(m.layers), -1))
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.rope(a.q_norm(a.q_proj(x).reshape(total, 1, a.n_heads, a.head_dim)).transpose(0, 2, 1, 3), offset=at)
            if a.has_kv:
                split = (total, 1, a.n_kv_heads, a.head_dim)
                k = a.rope(a.k_norm(a.k_proj(x).reshape(split)).transpose(0, 2, 1, 3), offset=at)
                v = a.v_norm(a.v_proj(x).reshape(split)).transpose(0, 2, 1, 3)
                where = slots if a.is_sliding else at
                self.kv[i][0][row_ids, :, where] = k[:, :, 0]
                self.kv[i][1][row_ids, :, where] = v[:, :, 0]
            keys, values = self.kv[m.previous_kvs[i]]
            out = []
            for g, (who, s, e, size, full, sliding) in enumerate(masks):
                size, mask = (self.ring, sliding) if a.is_sliding else (size, full)
                together = g > 0 or not n  # a text being read is one sequence; writing rows are one token each
                queries = q[s:e].transpose(2, 1, 0, 3) if together else q[s:e]
                y = mx.fast.scaled_dot_product_attention(queries, keys[who, :, :size], values[who, :, :size], scale=a.scale, mask=mask)
                out.append((y.transpose(2, 1, 0, 3) if together else y).reshape(e - s, -1))
            h = h + layer.post_attention_layernorm(a.o_proj(mx.concatenate(out) if len(out) > 1 else out[0]))
            h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
            gate = layer.per_layer_projection(nn.gelu_approx(layer.per_layer_input_gate(h)) * extra[:, i])
            h = (h + layer.post_per_layer_input_norm(gate)) * layer.layer_scalar
        for r in range(n):
            self.tokens[r].append(writing[r])
        for k, new, _ in reading:
            self.tokens[self.scratch(k)] += new
        if not want:
            mx.eval(list(self.kv.values()))
            return None
        scores = m.embed_tokens.as_linear(m.norm(h[mx.array(want)]))
        return logit_softcap(self.lm.final_logit_softcapping, scores)

    def pick(self, scores: mx.array, temperatures: list) -> list:
        best = mx.argmax(scores, axis=-1)
        if any(temperatures):
            t = mx.array([[x or 1.0] for x in temperatures])
            best = mx.where(t[:, 0] * mx.array([bool(x) for x in temperatures]) > 0, mx.random.categorical(scores / t), best)
        mx.eval(best, list(self.kv.values()))
        return best.tolist()

