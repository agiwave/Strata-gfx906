#!/usr/bin/env python3
"""Re-container a DFlash2 drafter GGUF (llama.cpp "dflash" naming) into the engine's DF2P v1
runtime pack without changing the weight values.

    python tools/gguf_dflash2_pack.py in.gguf out.pack [--codebook-from bf16.gguf]

Every weight is copied byte for byte from an ORIGINAL GGUF -- never dequantized then re-quantized:
there is no Q4 -> Q8 upcast (which cannot recover lost precision) and no codebook re-quantization.
Q8_0 / Q4_0 matrices stay in their original ggml blocks (the engine tiles them itself), F32 vectors
are copied verbatim, and selector codebooks are copied in their source dtype:

  * Q4_0 codebook  -> copied byte for byte (engine reads q4_0 rows directly);
  * BF16 codebook  -> copied byte for byte (engine accepts bf16 codebooks natively);
  * Q8_0 codebook  -> the engine does NOT accept q8_0 codebooks.  By default this is REJECTED with
                      a message telling the user to pass --codebook-from with the BF16 original.
                      Only the explicit --allow-q8-codebook-requant opt-in re-quantizes q8_0 -> q4_0
                      (legacy, lossy) for packs that have no BF16 original.

--codebook-from takes the two selector codebooks from a second, higher-precision ORIGINAL GGUF
(the official BF16 draft).  This is how to build a lossless Q8_0 pack: matrices from the Q8_0
original, codebooks from the BF16 original, both byte-for-byte copies.  Both 2-D and trailing-ones
4-D GGUF shapes are accepted.  Reads GGUF v3 headers with tools/gguf_reader.py; needs only the
stdlib; numpy is needed only for the lossy --allow-q8-codebook-requant path.
"""
import struct
import sys
from contextlib import ExitStack
from math import prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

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


def matrix_shape(t):
    """GGUF [in, out] or [in, out, 1, 1] -> the pack's (rows=out, cols=in)."""
    shape = [int(x) for x in t.shape]
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    if len(shape) != 2:
        raise ValueError("%s: expected a 2-D matrix, got %s" % (t.name, t.shape))
    return shape[1], shape[0]


def q8_0_dequant_rows(raw, n_cols, float_dtype=None):
    """ggml Q8_0 bytes of `rows x n_cols` -> float rows (d fp16 + 32 int8 per 32 values)."""
    import numpy as np

    if float_dtype is None:
        float_dtype = np.float32
    nb = n_cols // 32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, nb, 34)
    d = b[..., :2].copy().view(np.float16).astype(float_dtype)
    q = b[..., 2:].view(np.int8).astype(float_dtype)
    return (d * q).reshape(-1, n_cols)


def convert(gguf_path, out_path, codebook_from=None, allow_q8_requant=False, say=print):
    g = GGUFFile(gguf_path)
    g_cb = GGUFFile(codebook_from) if codebook_from else None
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
    source = str(meta.get("general.name", "GGUF DFlash2 drafter")) + " (GGUF re-pack)"

    pack_meta = {
        "hidden": hidden, "layers": layers, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
        "inter": inter, "window": window, "rope_theta": rope_theta, "eps": eps, "block": block,
        "conv_group": group, "conv_kernel": conv_kernel, "mask_token": mask_token, "rank": rank,
        "top_k": top_k, "taps": ",".join(str(x) for x in taps), "vocab": vocab, "source": source,
    }

    tensors = []   # dicts: name, dtype, rows, cols, bytes, src_off, src_kind, src_file(0=main,1=codebook)
    with ExitStack() as stack:
        fh = stack.enter_context(open(gguf_path, "rb"))
        fh_cb = stack.enter_context(open(codebook_from, "rb")) if codebook_from else None

        for t in g.tensors:
            name = t.name
            elem = int(prod(t.shape)) if t.shape else 1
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
                # Take the codebooks from the higher-precision original when requested; otherwise
                # from the main GGUF.  Never dequant/re-quant: copy the source dtype verbatim.
                src_g, src_file = g, 0
                if g_cb is not None:
                    matches = [x for x in g_cb.tensors if x.name == name]
                    if not matches:
                        raise ValueError("--codebook-from %s has no tensor %s" % (codebook_from, name))
                    t = matches[0]
                    tb = tbytes(t)
                    src_g, src_file = g_cb, 1
                rows, cols = matrix_shape(t)   # gguf [rank=256, vocab] -> pack rows=vocab, cols=rank
                if cols != rank:
                    raise ValueError("%s: codebook width %d != selector_rank %d" % (name, cols, rank))
                if t.type_name == "BF16":
                    tensors.append({"name": dst, "dtype": "bf16", "rows": rows, "cols": cols,
                                    "bytes": rows * cols * 2, "src_kind": "copy", "src_off": t.offset,
                                    "src_file": src_file})
                elif t.type_name == "Q4_0":
                    tensors.append({"name": dst, "dtype": "q4_0", "rows": rows, "cols": cols, "bytes": tb,
                                    "src_kind": "copy", "src_off": t.offset, "src_file": src_file})
                elif t.type_name == "Q8_0":
                    if not allow_q8_requant:
                        raise ValueError(
                            "%s: the engine has no q8_0 codebook path. Re-quantizing q8_0 -> q4_0 loses "
                            "precision. Pass --codebook-from with the official BF16 draft so the codebooks "
                            "are copied byte for byte as bf16 (or --allow-q8-codebook-requant for the "
                            "legacy lossy path)." % name)
                    src_bytes = rows * cols // 32 * 34
                    tensors.append({"name": dst, "dtype": "q4_0", "rows": rows, "cols": cols,
                                    "bytes": rows * cols // 32 * 18, "src_kind": "q8_to_q4",
                                    "src_off": t.offset, "src_bytes": src_bytes, "src_file": src_file})
                else:
                    raise ValueError("%s: expected BF16 or Q4_0 codebook, got %s (upcasting a lower "
                                     "precision codebook cannot recover lost precision)" % (name, t.type_name))
            elif t.type_name in ("Q8_0", "Q4_0"):
                rows, cols = matrix_shape(t)   # gguf [in, out] -> pack rows=out, cols=in
                nb = rows * cols // 32 * (34 if t.type_name == "Q8_0" else 18)
                if nb != tb:
                    raise ValueError("%s: %s size %d != computed %d" % (name, t.type_name, tb, nb))
                tensors.append({"name": dst, "dtype": t.type_name.lower(), "rows": rows, "cols": cols,
                                "bytes": nb, "src_kind": "copy", "src_off": t.offset, "src_file": 0})
            elif t.type_name == "F32":
                vals = tb // 4
                if vals != elem or tb != elem * 4:
                    raise ValueError("%s: F32 byte size %d does not match %d elements" % (name, tb, elem))
                if len(t.shape) <= 1:
                    rows, cols = vals, 1
                else:
                    rev = list(reversed(t.shape))
                    rows, cols = int(prod(rev[:-1])), rev[-1]
                tensors.append({"name": dst, "dtype": "f32", "rows": rows, "cols": cols, "bytes": tb,
                                "src_kind": "copy", "src_off": t.offset, "src_file": 0})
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
                    if t.get("src_file") == 1:
                        src_fh, src_g = fh_cb, g_cb
                    else:
                        src_fh, src_g = fh, g
                    src_fh.seek(src_g.data_start + t["src_off"])
                    while left:
                        chunk = src_fh.read(min(left, 1 << 24))
                        if not chunk:
                            raise ValueError("unexpected end of %s" % gguf_path)
                        o.write(chunk)
                        left -= len(chunk)
                else:  # q8_to_q4 (legacy, lossy): dequant q8_0 rows, re-quant to ggml q4_0 blocks
                    from dflash2_pack import quant_q4_0  # numpy is only needed for this path

                    if t.get("src_file") == 1:
                        src_fh, src_g = fh_cb, g_cb
                    else:
                        src_fh, src_g = fh, g
                    src_fh.seek(src_g.data_start + t["src_off"])
                    raw = src_fh.read(t["src_bytes"])
                    if len(raw) != t["src_bytes"]:
                        raise ValueError("short read for %s" % t["name"])
                    step = 4096
                    row_bytes = t["src_bytes"] // t["rows"]
                    for r0 in range(0, t["rows"], step):
                        r1 = min(t["rows"], r0 + step)
                        part = raw[r0 * row_bytes: r1 * row_bytes]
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
    args = argv[1:]
    codebook_from = None
    if "--codebook-from" in args:
        i = args.index("--codebook-from")
        if i + 1 >= len(args):
            print("--codebook-from needs a GGUF path", file=sys.stderr)
            return 2
        codebook_from = args[i + 1]
        del args[i:i + 2]
    allow_q8_requant = "--allow-q8-codebook-requant" in args
    if allow_q8_requant:
        args.remove("--allow-q8-codebook-requant")
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    convert(args[0], args[1], codebook_from=codebook_from, allow_q8_requant=allow_q8_requant)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
