#!/usr/bin/env python3
"""Re-container a Qwen4-35B-A3B DFlash2 drafter GGUF (Q8_0, 81 tensors, llama.cpp "dflash" naming)
into the engine's DF2P v1 runtime pack without dequantizing the weight matrices.

    python tools/gguf_dflash2_pack.py in.gguf out.pack

The matrices stay in their original ggml Q8_0 blocks (the engine tiles Q8_0 itself, rows x cols blocks),
F32 vectors are copied byte for byte, and the two selector codebooks (Q8_0 [vocab, 256]) are dequantized
and re-quantized to ggml Q4_0 rows exactly like `tools/dflash2_pack.py --q4_0-selector`
(ggml quantize_row_q4_0_ref, block order, not tiled - the engine reads those rows directly).
Reads a GGUF v3 header with tools/gguf_reader.py; needs only numpy.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from dflash2_pack import quant_q4_0  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGUFFile  # noqa: E402


def tbytes(t):
    blk, size = BLOCK_GEOMETRY[t.type_name]
    return t.elements // blk * size

# gguf tensor name -> engine pack tensor name
MATRIX_MAP = {
    "fc.weight": "fc.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
}
LAYER_MATRIX_MAP = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
}
LAYER_VEC_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_conv_base": "attention_conv.base_kernel",
    "ffn_conv_base": "mlp_conv.base_kernel",
}
TOP_VEC_MAP = {
    "enc.output_norm.weight": "hidden_norm.weight",   # encoder (fc) output norm
    "output_norm.weight": "norm.weight",              # final output norm before the selector
}


def layer_key(name):
    """'blk.3.attn_q.weight' -> (3, 'attn_q.weight'), or None if not a block tensor."""
    if not name.startswith("blk."):
        return None
    rest = name[4:]
    head, _, tail = rest.partition(".")
    if not head.isdigit():
        return None
    return int(head), tail


def q8_0_dequant_rows(raw, n_cols, float_dtype=np.float32):
    """ggml Q8_0 bytes of `rows x n_cols` -> (rows, n_cols) float array (d fp16 + 32 int8 per 32 values)."""
    nb = n_cols // 32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, nb, 34)
    d = b[..., :2].copy().view(np.float16).astype(float_dtype)
    q = b[..., 2:].view(np.int8).astype(float_dtype)
    return (d * q).reshape(-1, n_cols)


def convert(gguf_path, out_path, say=print):
    g = GGUFFile(gguf_path)
    meta = g.metadata
    f32_of = lambda k, default=None: float(meta[k]) if k in meta else default
    int_of = lambda k, default=None: int(meta[k]) if k in meta else default

    layers = int_of("dflash.block_count")
    hidden = int_of("dflash.embedding_length")
    inter = int_of("dflash.feed_forward_length")
    heads = int_of("dflash.attention.head_count")
    kv_heads = int_of("dflash.attention.head_count_kv")
    head_dim = int_of("dflash.attention.key_length")
    block = int_of("dflash.block_size")
    group = int_of("dflash.conv_group_size")
    conv_kernel = int_of("dflash.conv_kernel_size")
    rank = int_of("dflash.selector_rank")
    top_k = int_of("dflash.selector_top_k")
    window = int_of("dflash.attention.sliding_window")
    rope_theta = f32_of("dflash.rope.freq_base")
    eps = f32_of("dflash.attention.layer_norm_rms_epsilon")
    taps = sorted(int(x) - 1 for x in meta["dflash.target_layers"])  # 1-based in gguf metadata -> 0-based layer ids
    vocab = len(meta["tokenizer.ggml.tokens"])
    mask_token = int(meta.get("tokenizer.ggml.mask_token_id", meta.get("dflash.mask_token_id", 0)))
    source = "RadixArk/Qwen4-35B-A3B-Dflash2 (GGUF Q8_0 re-pack)"

    pack_meta = {
        "hidden": hidden, "layers": layers, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
        "inter": inter, "window": window, "rope_theta": rope_theta, "eps": eps, "block": block,
        "conv_group": group, "conv_kernel": conv_kernel, "mask_token": mask_token, "rank": rank,
        "top_k": top_k, "taps": ",".join(str(x) for x in taps), "vocab": vocab, "source": source,
    }

    total_file = Path(gguf_path).stat().st_size
    tensors = []   # dicts: name, dtype, rows, cols, bytes, src_off (relative to data section), src_kind
    with open(gguf_path, "rb") as fh:
        fh.seek(g.data_start)

        def raw_at(t):
            fh.seek(g.data_start + t.offset)
        for t in g.tensors:
            name = t.name
            elem = int(np.prod(t.shape)) if t.shape else 1
            tb = tbytes(t)
            lk = layer_key(name)
            if name in MATRIX_MAP:
                dst = MATRIX_MAP[name]
            elif name in TOP_VEC_MAP:
                dst = TOP_VEC_MAP[name]
            elif name in ("selector_predecessor.weight", "selector_successor.weight"):
                dst = "candidate_selector." + ("predecessor_codebook" if "predecessor" in name else "successor_codebook")
            elif lk is not None and lk[1] in LAYER_MATRIX_MAP:
                dst = "layers.%d.%s" % (lk[0], LAYER_MATRIX_MAP[lk[1]])
            elif lk is not None and lk[1] in LAYER_VEC_MAP:
                dst = "layers.%d.%s" % (lk[0], LAYER_VEC_MAP[lk[1]])
            else:
                raise ValueError("unmapped GGUF tensor: %s" % name)

            if "_codebook" in dst:
                if t.type_name != "Q8_0" or len(t.shape) != 2:
                    raise ValueError("%s: expected 2-D Q8_0 codebook, got %s %s" % (name, t.shape, t.type_name))
                rows, cols = t.shape[1], t.shape[0]   # gguf [rank=256, vocab] -> pack rows=vocab, cols=rank
                if cols != rank:
                    raise ValueError("%s: codebook width %d != selector_rank %d" % (name, cols, rank))
                src_bytes = rows * cols // 32 * 34
                tensors.append({"name": dst, "dtype": "q4_0", "rows": rows, "cols": cols, "bytes": rows * cols // 32 * 18,
                                "src_kind": "q8_to_q4", "src_off": t.offset, "src_bytes": src_bytes})
            elif t.type_name == "Q8_0":
                if len(t.shape) != 2:
                    raise ValueError("%s: Q8_0 matrix with shape %s" % (name, t.shape))
                rows, cols = t.shape[1], t.shape[0]   # gguf [in, out] -> pack rows=out, cols=in
                nb = rows * cols // 32 * 34
                if nb != tb:
                    raise ValueError("%s: Q8_0 size %d != computed %d" % (name, tb, nb))
                tensors.append({"name": dst, "dtype": "q8_0", "rows": rows, "cols": cols, "bytes": nb,
                                "src_kind": "copy", "src_off": t.offset})
            elif t.type_name == "F32":
                vals = tb // 4
                if vals != elem or tb != elem * 4:
                    raise ValueError("%s: F32 byte size %d does not match %d elements" % (name, tb, elem))
                if len(t.shape) <= 1:
                    rows, cols = vals, 1
                else:
                    rev = list(reversed(t.shape))
                    rows, cols = int(np.prod(rev[:-1])), rev[-1]
                tensors.append({"name": dst, "dtype": "f32", "rows": rows, "cols": cols, "bytes": tb,
                                "src_kind": "copy", "src_off": t.offset})
            else:
                raise ValueError("%s: unsupported GGUF dtype %s" % (name, t.type_name))

        # index & offsets (relative to the end of the padded index; 256-byte aligned)
        off = 0
        for t in tensors:
            off = (off + 255) & ~255
            t["offset"] = off
            off += t["bytes"]
        lines = ["cfg %s %s" % (k, str(v).replace(" ", "_")) for k, v in pack_meta.items()]
        lines += ["t %s %s %d %d %d %d" % (t["name"], t["dtype"], t["rows"], t["cols"], t["offset"], t["bytes"]) for t in tensors]
        lines.append("end")
        js = ("\n".join(lines) + "\n").encode()
        js += b" " * ((-(len(js) + 12)) % 4096)

        with open(out_path, "wb") as o:
            o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
            base = o.tell()
            for t in tensors:
                o.seek(base + t["offset"])
                if t["src_kind"] == "copy":
                    left = t["bytes"]
                    fh.seek(g.data_start + t["src_off"])
                    while left:
                        chunk = fh.read(min(left, 1 << 24))
                        if not chunk:
                            raise ValueError("unexpected end of %s" % gguf_path)
                        o.write(chunk)
                        left -= len(chunk)
                else:
                    fh.seek(g.data_start + t["src_off"])
                    raw = fh.read(t["src_bytes"])
                    if len(raw) != t["src_bytes"]:
                        raise ValueError("short read for %s" % t["name"])
                    step = 4096
                    for r0 in range(0, t["rows"], step):
                        r1 = min(t["rows"], r0 + step)
                        part = raw[r0 * (t["src_bytes"] // t["rows"]): r1 * (t["src_bytes"] // t["rows"])]
                        w = q8_0_dequant_rows(part, t["cols"])
                        o.write(quant_q4_0(w))
            written = o.tell()
    size = base + off
    if Path(out_path).stat().st_size != size:
        with open(out_path, "r+b") as o:
            o.truncate(size)
    say("wrote %s: %d tensors, %.1f MB" % (out_path, len(tensors), size / 1e6))
    return size


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    convert(argv[1], argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
