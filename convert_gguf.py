"""Turn a Gemma-4 E4B Q4_K_M GGUF into an MLX model with the same weights.

Q4_K is carried over bit for bit (only its scales are rounded to bfloat16). MLX has no Q6_K, so those tensors are
stored at 8 bits. Every tensor is read back and compared with the GGUF. Config and tokenizer come from an MLX copy of the model.

convert_gguf.py MODEL.gguf MLX_MODEL_DIR OUT_DIR
"""
import json
import re
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from gguf import GGUFReader
from gguf.quants import Q4_K, dequantize

LAYER = {"attn_k": "self_attn.k_proj", "attn_q": "self_attn.q_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
         "attn_k_norm": "self_attn.k_norm", "attn_q_norm": "self_attn.q_norm", "ffn_down": "mlp.down_proj", "ffn_gate": "mlp.gate_proj",
         "ffn_up": "mlp.up_proj", "inp_gate": "per_layer_input_gate", "proj": "per_layer_projection", "attn_norm": "input_layernorm",
         "post_attention_norm": "post_attention_layernorm", "ffn_norm": "pre_feedforward_layernorm",
         "post_ffw_norm": "post_feedforward_layernorm", "post_norm": "post_per_layer_input_norm", "layer_output_scale": "layer_scalar"}
TOP = {"token_embd": "embed_tokens", "per_layer_token_embd": "embed_tokens_per_layer", "output_norm": "norm",
       "per_layer_model_proj": "per_layer_model_projection", "per_layer_proj_norm": "per_layer_projection_norm"}
BASE = "language_model.model."


def q4k(raw: np.ndarray, rows: int, cols: int):
    b = raw.reshape(-1, 144)
    d, dmin = (b[:, i:i + 2].copy().view(np.float16).astype(np.float32) for i in (0, 2))
    sc, m = Q4_K.get_scale_min(b[:, 4:16])
    qs = b[:, 16:].reshape(-1, 4, 1, 32)
    q = np.concatenate([qs & 15, qs >> 4], axis=2).reshape(rows, cols)
    packed = (q[:, ::2] | (q[:, 1::2] << 4)).copy().view(np.uint32)
    return [mx.array(packed), *(mx.array(x.reshape(rows, -1)).astype(mx.bfloat16) for x in (d * sc, -dmin * m))]


def main(gguf: str, ref: str, out: str) -> None:
    out = Path(out)
    out.mkdir(parents=True)
    tensors, special, worst = {}, {}, {}
    for t in GGUFReader(gguf).tensors:
        if t.name == "rope_freqs.weight":
            continue  # MLX works these out from the config
        m = re.fullmatch(r"(?:blk\.(\d+)\.)?(\w+)\.weight", t.name)
        path = BASE + (f"layers.{m[1]}.{LAYER[m[2]]}" if m[1] else TOP[m[2]])
        kind, shape = t.tensor_type.name, [int(x) for x in t.shape][::-1]
        if kind in ("Q4_K", "Q6_K"):
            bits, parts, err = (4 if kind == "Q4_K" else 8), [], 0.0
            for i in range(0, shape[0], 16384):  # in pieces: the largest tensor is 11 GB as float32
                raw = np.asarray(t.data[i:i + 16384])
                want = dequantize(raw, t.tensor_type)
                p = q4k(raw, *want.shape) if bits == 4 else list(mx.quantize(mx.array(want), group_size=32, bits=8))
                p = [p[0], p[1].astype(mx.bfloat16), p[2].astype(mx.bfloat16)]
                got = mx.dequantize(*p, group_size=32, bits=bits).astype(mx.float32)
                err = max(err, float(mx.linalg.norm(got - mx.array(want)) / mx.linalg.norm(mx.array(want))))
                parts.append(p)
            for name, xs in zip(("weight", "scales", "biases"), zip(*parts)):
                tensors[f"{path}.{name}"] = mx.concatenate(xs)
                mx.eval(tensors[f"{path}.{name}"])
            special[path] = {"group_size": 32, "bits": bits}
            worst[kind] = max(worst.get(kind, 0.0), err)
        else:
            a = mx.array(np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(shape)).astype(mx.bfloat16)
            tensors[path if path.endswith("layer_scalar") else path + ".weight"] = a
    print("largest relative error per type:", {k: f"{v:.4%}" for k, v in worst.items()})

    norms = same = 0
    for f in Path(ref).glob("*.safetensors"):  # proves the names are mapped right: norms are not quantized in either file
        for k, v in mx.load(str(f)).items():
            if k.endswith("norm.weight") or k.endswith("layer_scalar"):
                norms += 1
                same += bool(mx.allclose(v.astype(mx.float32), tensors[k].astype(mx.float32), rtol=1e-2))
    print(f"norms equal to the reference model: {same} of {norms}")

    size = sum(v.nbytes for v in tensors.values())
    mx.save_safetensors(str(out / "model.safetensors"), tensors, metadata={"format": "mlx"})
    for f in Path(ref).iterdir():
        if f.suffix in (".json", ".jinja") and f.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(f, out / f.name)
    cfg = json.loads((Path(ref) / "config.json").read_text())
    cfg["quantization"] = cfg["quantization_config"] = {"group_size": 32, "bits": 4, **special}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{len(tensors)} tensors, {size / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
