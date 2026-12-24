#!/usr/bin/env python3
"""Slice a minimal Qwen4 (qwen4exp) model for fast kernel checks after a backend migration.

The minimal model keeps the FIRST N trunk layers of the source GGUF, the six blk.1.ple_* tensors (the PLE
wiring requires them; with N < 2 the PLE math never fires, so they are inert) and every global tensor
(token_embd / output / output_hc_*).  It also rebuilds the native pack beside it:

  qwen4-mini-<N>L.gguf        the sliced GGUF (block_count -> N, recurrent_layers / compress_ratios truncated)
  pack-mini-<N>L/index.txt    the source index filtered to the kept tensors, re-laid out (compacted, align from
                              the source header) exactly the way WeightTable::load re-computes dst_off when a
                              skip set is given - so the engine's compaction reproduces this layout
  pack-mini-<N>L/dense.bin    the kept data rows at their new compacted offsets (shape-only rows hold no bytes)
  pack-mini-<N>L/native_experts.txt   layer rows 0..N-1 with the new absolute GGUF offsets
  pack-mini-<N>L/tokenizer/   copied from the source pack
  manifest.json               provenance: source files, kept tensors, sizes, offsets

Run the slice with STRATA_MINIMAL_MODEL=1: the engine's strict guards (block_count pin, the interval
divisibility, the compiled layer count) yield to a strict prefix of the compiled layer count only under
that switch (core::minimal_geometry_allowed); every other shape stays pinned.

Memory: only the GGUF header (~11 MB, mostly the tokenizer arrays) is held; tensor data is copied in
chunks.  Nothing reads the source model whole.

Usage:
  make_minimal_qwen4.py --native TRUNK.gguf --pack PACK_DIR --layers N --out-dir DIR [--name STEM]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time

GGUF_MAGIC = 0x46554747
CHUNK = 16 << 20
HASH_BYTES = 4096

# ggml type -> (elements per block, bytes per block); mirrors strata's block_geometry() in
# engine/include/strata/artifact/gguf_reader.hpp exactly.
BLOCK_GEOMETRY = {
    0: (1, 4), 1: (1, 2), 30: (1, 2),
    2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
    24: (1, 1), 43: (1, 1),
    40: (64, 36), 39: (32, 17), 42: (64, 18),
    143: (128, 28), 144: (128, 34), 145: (128, 26), 146: (128, 30), 147: (128, 42), 148: (128, 50),
}

# GGUF KV value type -> scalar size / struct format (7 = BOOL, one byte).
KV_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
KV_PACK = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}

# index.txt v3 row: name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias
#                    group_elems codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind
IDX_FIELDS = 19


def die(msg):
    print("make_minimal_qwen4: " + msg, file=sys.stderr)
    sys.exit(1)


def align(x, a):
    return (x + a - 1) // a * a


def enc_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class Reader:
    """Seek-positioned reader over a file; only the bytes asked for are read."""

    def __init__(self, path):
        self.f = open(path, "rb")
        self.pos = 0

    def close(self):
        self.f.close()

    def seek(self, p):
        self.f.seek(p)
        self.pos = p

    def read(self, n):
        self.f.seek(self.pos)
        b = self.f.read(n)
        if len(b) != n:
            die(f"short read at offset {self.pos} (wanted {n}, got {len(b)})")
        self.pos += n
        return b

    def unpack(self, fmt):
        n = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(n))[0]


def walk_value(r, vtype):
    """Advance the reader past one GGUF KV value of `vtype` (scalars, strings, arrays of either)."""
    if vtype == 8:  # string
        n = r.unpack("<Q")
        r.read(n)
    elif vtype == 9:  # array
        elem = r.unpack("<I")
        count = r.unpack("<Q")
        for _ in range(count):
            walk_value(r, elem)
    elif vtype in KV_SIZE:
        r.read(KV_SIZE[vtype])
    else:
        die(f"unknown GGUF KV value type {vtype}")


def parse_header(path):
    """Parse the GGUF v3 header. Keeps every KV's raw payload (the header is ~11 MB, mostly tokenizer)."""
    r = Reader(path)
    magic, version, n_tensors, n_kv = r.unpack("<IIQQ")
    if magic != GGUF_MAGIC:
        die(f"{path}: not a GGUF file (magic {magic:#x})")
    if version != 3:
        die(f"{path}: GGUF version {version}, this tool writes/reads v3")
    kvs = []
    for _ in range(n_kv):
        klen = r.unpack("<Q")
        key = r.read(klen).decode("utf-8", "replace")
        vtype = r.unpack("<I")
        vstart = r.pos
        walk_value(r, vtype)
        vend = r.pos
        r.seek(vstart)
        payload = r.read(vend - vstart)
        r.seek(vend)
        kvs.append({"key": key, "vtype": vtype, "payload": payload})
    tensors = []
    for _ in range(n_tensors):
        klen = r.unpack("<Q")
        name = r.read(klen).decode("utf-8", "replace")
        nd = r.unpack("<I")
        if nd < 1 or nd > 4:
            die(f"{path}: {name}: n_dims {nd} out of range")
        dims = tuple(r.unpack("<Q") for _ in range(nd))
        ttype = r.unpack("<I")
        off = r.unpack("<Q")
        tensors.append({"name": name, "dims": dims, "type": ttype, "off": off})
    header_end = r.pos
    r.close()
    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv, "kvs": kvs, "tensors": tensors,
            "header_end": header_end, "file_size": os.path.getsize(path)}


def kv_int(payload):
    """The scalar integer a KV payload holds, or None."""
    if len(payload) not in KV_SIZE:
        return None
    # type is not carried here; callers pass the vtype too - this helper is only for uniform-size ints
    return None


def tensor_bytes(t):
    """Payload bytes of a tensor from its type and shape (quantized: ne0 must be a multiple of the block)."""
    if t["type"] not in BLOCK_GEOMETRY:
        die(f"{t['name']}: GGUF tensor type {t['type']} is not in the block-geometry table")
    be, bb = BLOCK_GEOMETRY[t["type"]]
    elems = 1
    for d in t["dims"]:
        elems *= d
    if be == 1:
        return elems * bb
    ne0 = t["dims"][0]
    if ne0 % be:
        die(f"{t['name']}: quantized type with ne0 = {ne0} not a multiple of block {be} - layout unexpected")
    rest = elems // ne0 if ne0 else 0
    return ne0 // be * bb * rest


def keep_tensor(name, n_layers):
    """Globals and blk.<l>.<rest> with l < N stay; blk.<l>.ple_* stay for the PLE wiring (inert below N+1)."""
    if not name.startswith("blk."):
        return True
    rest = name[4:]
    dot = rest.find(".")
    if dot < 0:
        die(f"tensor name {name}: malformed blk.<l>.<rest>")
    layer = int(rest[:dot])
    suffix = rest[dot + 1:]
    return layer < n_layers or suffix.startswith("ple_")


def is_expert_tensor(name):
    return name.endswith(".ffn_gate_exps.weight") or name.endswith(".ffn_up_exps.weight") \
        or name.endswith(".ffn_down_exps.weight")


def rewrite_kvs(kvs, n_layers, src_n_layers):
    """Return the KV section bytes: everything raw-copied except block_count and the two per-layer arrays."""
    out = bytearray()
    seen = {"qwen4exp.block_count": 0, "qwen4exp.attention.recurrent_layers": 0,
            "qwen4exp.attention.compress_ratios": 0}
    for kv in kvs:
        key, vtype, payload = kv["key"], kv["vtype"], kv["payload"]
        if key == "qwen4exp.block_count":
            seen[key] += 1
            if vtype not in KV_PACK or vtype == 6 or vtype == 12 or vtype == 7:
                die(f"block_count is KV type {vtype}, not an integer")
            out += enc_str(key) + struct.pack("<I", vtype) + struct.pack(KV_PACK[vtype], n_layers)
        elif key in ("qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios"):
            seen[key] += 1
            # payload = elem_type u32 + count u64 + elements; truncate to the first n_layers entries
            if len(payload) < 12:
                die(f"{key}: payload too short")
            elem, count = struct.unpack_from("<IQ", payload, 0)
            want_elem = 7 if key.endswith("recurrent_layers") else 4
            if elem != want_elem:
                die(f"{key}: element type {elem}, expected {want_elem} (fixed-width)")
            if count != src_n_layers:
                die(f"{key}: {count} entries, expected the source's {src_n_layers}")
            esize = KV_SIZE[want_elem]
            body = payload[12:12 + count * esize]
            if len(body) != count * esize:
                die(f"{key}: truncated payload")
            out += enc_str(key) + struct.pack("<I", vtype)
            out += struct.pack("<IQ", elem, n_layers) + body[:n_layers * esize]
        else:
            out += enc_str(key) + struct.pack("<I", vtype) + payload
    for k, c in seen.items():
        if c != 1:
            die(f"{k}: expected exactly one occurrence in the source header, found {c}")
    return bytes(out)


def parse_index(path):
    """Parse index.txt: header lines, rows as string lists, and the align/pool/tensors header."""
    header, rows = [], []
    align_v, pool_v, tensors_v = 64, 0, 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                header.append(line)
                m = re.match(r"# align (\d+) pool (\d+) tensors (\d+)", line)
                if m:
                    align_v, pool_v, tensors_v = int(m.group(1)), int(m.group(2)), int(m.group(3))
                continue
            if not line.strip():
                continue
            fields = line.split(" ")
            if len(fields) != IDX_FIELDS:
                die(f"{path}: a row has {len(fields)} fields, expected {IDX_FIELDS}: {line[:80]}")
            rows.append(fields)
    if not rows:
        die(f"{path}: no rows")
    return header, rows, align_v, pool_v


def parse_native_experts(path):
    rows = []
    n_expert = 256
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("#"):
                m = re.search(r"\(n_expert (\d+)", line)
                if m:
                    n_expert = int(m.group(1))
                continue
            f8 = line.split(" ")
            if len(f8) < 8:
                die(f"{path}: malformed line: {line}")
            rows.append({"layer": int(f8[0]), "gu_type": int(f8[1]), "d_type": int(f8[2]),
                         "off": int(f8[3]), "blob": int(f8[4]),
                         "gate": int(f8[5]), "up": int(f8[6]), "down": int(f8[7]),
                         "shard": f8[8] if len(f8) > 8 else None})
    return rows, n_expert


def sha_head_tail(path, off, size):
    """sha256 over the first and last HASH_BYTES of a byte range (cheap content identity)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        n = min(size, HASH_BYTES)
        f.seek(off)
        h.update(f.read(n))
        if size > HASH_BYTES:
            f.seek(off + size - HASH_BYTES)
            h.update(f.read(HASH_BYTES))
    return h.hexdigest()


def copy_range(src, s_off, s_size, dst, d_off):
    """Chunked copy of [s_off, s_off+s_size) from src (file object) into dst (file object) at d_off."""
    src.seek(s_off)
    dst.seek(d_off)
    remain = s_size
    while remain:
        b = src.read(min(CHUNK, remain))
        if not b:
            die(f"short read at {s_off} (remaining {remain})")
        dst.write(b)
        remain -= len(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--native", required=True, help="the source trunk GGUF (e.g. trunk40-UD-Q4_K_M.gguf)")
    ap.add_argument("--pack", required=True, help="the source native pack directory (with index.txt)")
    ap.add_argument("--layers", type=int, required=True, help="N: how many trunk layers to keep (1..compiled-1)")
    ap.add_argument("--out-dir", required=True, help="where the minimal GGUF and pack are written")
    ap.add_argument("--name", default=None, help="output GGUF stem (default qwen4-mini-<N>L)")
    args = ap.parse_args()

    n_layers = args.layers
    if n_layers < 1:
        die("--layers must be >= 1")
    src_gguf = os.path.abspath(args.native)
    src_pack = os.path.abspath(args.pack)
    out_dir = os.path.abspath(args.out_dir)
    stem = args.name or f"qwen4-mini-{n_layers}L"
    out_gguf = os.path.join(out_dir, stem + ".gguf")
    out_pack = os.path.join(out_dir, f"pack-mini-{n_layers}L")
    os.makedirs(out_pack, exist_ok=True)

    t0 = time.time()
    print(f"[1/7] parsing {src_gguf} header (seek-based)...", flush=True)
    hdr = parse_header(src_gguf)
    src_kvs, src_tensors = hdr["kvs"], hdr["tensors"]
    align_kv = None
    for kv in src_kvs:
        if kv["key"] == "general.alignment":
            align_kv = struct.unpack("<I", kv["payload"][:4])[0] if kv["vtype"] == 4 else None
    src_align = align_kv if align_kv else 32
    src_data_start = align(hdr["header_end"], src_align)
    if src_data_start > hdr["file_size"]:
        die("source: data section starts past EOF")
    by_off = sorted(src_tensors, key=lambda t: t["off"])
    # layout sanity: computed payload must fit the gap to the next tensor in offset order
    for i, t in enumerate(by_off):
        t["size"] = tensor_bytes(t)
        gap = (by_off[i + 1]["off"] if i + 1 < len(by_off) else hdr["file_size"] - src_data_start) - t["off"]
        if t["size"] > gap:
            die(f"{t['name']}: payload {t['size']} B exceeds its {gap} B gap to the next tensor - layout unexpected")
    print(f"      {hdr['n_tensors']} tensors, {hdr['n_kv']} KV, header_end={hdr['header_end']}, "
          f"data_start={src_data_start}, size={hdr['file_size']}", flush=True)

    # ---- selection
    kept = [t for t in src_tensors if keep_tensor(t["name"], n_layers)]
    kept_names = {t["name"] for t in kept}
    kept_sorted = sorted(kept, key=lambda t: t["off"])
    n_experts_kept = sum(1 for t in kept if is_expert_tensor(t["name"]))
    print(f"[2/7] keeping {len(kept)} tensors ({n_experts_kept} expert tensors, "
          f"{len(kept) - n_experts_kept} dense), dropping {len(src_tensors) - len(kept)}", flush=True)

    # ---- new GGUF
    print("[3/7] writing the sliced GGUF...", flush=True)
    src_n_layers = None
    for kv in src_kvs:
        if kv["key"] == "qwen4exp.block_count":
            src_n_layers = struct.unpack("<I", kv["payload"][:4])[0] if kv["vtype"] == 4 else None
    if src_n_layers is None or not (0 < n_layers < src_n_layers):
        die(f"--layers {n_layers} is not a strict prefix of the source block_count {src_n_layers}")
    if n_layers % 4 and False:
        pass  # the interval rule is the engine's; the hook accepts any strict prefix
    kv_section = rewrite_kvs(src_kvs, n_layers, src_n_layers)

    def dir_section(offsets):
        out = bytearray()
        for t in kept_sorted:
            out += enc_str(t["name"]) + struct.pack("<I", len(t["dims"]))
            for d in t["dims"]:
                out += struct.pack("<Q", d)
            out += struct.pack("<I", t["type"]) + struct.pack("<Q", offsets[id(t)])
        return bytes(out)

    # offsets depend on data_start, which depends on the section sizes; sizes do not depend on offsets
    dir_len_probe = sum(len(enc_str(t["name"])) + 4 + 8 * len(t["dims"]) + 4 + 8 for t in kept_sorted)
    new_header_end = 24 + len(kv_section) + dir_len_probe
    new_data_start = align(new_header_end, 32)
    new_offsets, cur = {}, new_data_start
    for t in kept_sorted:
        cur = align(cur, 32)
        new_offsets[id(t)] = cur - new_data_start
        cur += t["size"]
    new_total = cur - new_data_start
    directory = dir_section(new_offsets)
    if len(directory) != dir_len_probe:
        die("internal: directory length changed between probes")

    with open(out_gguf, "wb") as o, open(src_gguf, "rb") as s:
        o.write(struct.pack("<IIQQ", GGUF_MAGIC, hdr["version"], len(kept_sorted), hdr["n_kv"]))
        o.write(kv_section)
        o.write(directory)
        o.seek(new_data_start)
        for t in kept_sorted:
            copy_range(s, src_data_start + t["off"], t["size"], o, new_data_start + new_offsets[id(t)])
    out_size = os.path.getsize(out_gguf)
    print(f"      {out_gguf}: {out_size} B ({out_size >> 20} MiB), data_start={new_data_start}", flush=True)

    # absolute-offset map: source abs -> new abs (for native_experts.txt)
    abs_map = {src_data_start + t["off"]: new_data_start + new_offsets[id(t)] for t in kept_sorted}

    # ---- pack: index.txt filtered + re-laid out, dense.bin re-copied
    print("[4/7] filtering index.txt and re-laying out dense.bin...", flush=True)
    src_header, src_rows, src_align_pack, src_pool = parse_index(os.path.join(src_pack, "index.txt"))
    kept_rows = [r for r in src_rows if r[0] in kept_names]
    # every kept non-expert tensor must have exactly one row; expert tensors have none (native experts)
    row_names = {r[0] for r in kept_rows}
    expect_rows = kept_names - {t["name"] for t in kept if is_expert_tensor(t["name"])}
    if row_names != expect_rows:
        missing = sorted(expect_rows - row_names)
        extra = sorted(row_names - expect_rows)
        die(f"index.txt coverage mismatch: missing {missing[:5]} extra {extra[:5]}")
    at = 0
    new_rows = []
    dense_plan = []  # (src_off, src_bytes, dst_off)
    for r in kept_rows:
        code_bits = int(r[9])
        dst_bytes = int(r[6])
        src_bytes = int(r[4])
        if code_bits != 0 and dst_bytes == 0:
            # shape-only: the GGUF serves it; it holds no bytes and takes no space
            nr = list(r)
            nr[5] = str(at)
            new_rows.append(nr)
            continue
        if src_bytes != dst_bytes:
            die(f"{r[0]}: src_bytes {src_bytes} != dst_bytes {dst_bytes} - this tool only re-lays copy rows")
        nr = list(r)
        nr[3] = str(at)
        nr[5] = str(at)
        new_rows.append(nr)
        dense_plan.append((int(r[3]), src_bytes, at))
        at += align(dst_bytes, src_align_pack)
    new_pool = at
    print(f"      {len(new_rows)} rows kept ({len(dense_plan)} data rows, {len(new_rows) - len(dense_plan)} "
          f"shape-only), new pool {new_pool} B ({new_pool >> 20} MiB, source {src_pool} B)", flush=True)

    with open(os.path.join(src_pack, "dense.bin"), "rb") as s, open(os.path.join(out_pack, "dense.bin"), "wb") as o:
        for s_off, s_size, d_off in dense_plan:
            copy_range(s, s_off, s_size, o, d_off)
        o.truncate(new_pool)

    header_out = [f"# strata pack index v3 -- generated by tools/make_minimal_qwen4.py (minimal {n_layers}-layer "
                  f"slice) from {os.path.basename(src_gguf)}"]
    for h in src_header:
        if h.startswith("# align "):
            continue
        header_out.append(h)
    header_out.append(f"# align {src_align_pack} pool {new_pool} tensors {len(new_rows)}")
    with open(os.path.join(out_pack, "index.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(header_out) + "\n")
        for r in new_rows:
            f.write(" ".join(r) + "\n")

    # ---- native_experts.txt: layers 0..N-1, new absolute offsets
    print("[5/7] regenerating native_experts.txt...", flush=True)
    ne_rows, ne_n_expert = parse_native_experts(os.path.join(src_pack, "native_experts.txt"))
    by_layer = {r["layer"]: r for r in ne_rows}
    missing = [l for l in range(n_layers) if l not in by_layer]
    if missing:
        die(f"native_experts.txt has no rows for layers {missing[:5]}")
    arena_at = 0
    ne_lines = []
    tensor_by_name = {t["name"]: t for t in kept_sorted}
    for l in range(n_layers):
        r = by_layer[l]
        gate_name = f"blk.{l}.ffn_gate_exps.weight"
        up_name = f"blk.{l}.ffn_up_exps.weight"
        down_name = f"blk.{l}.ffn_down_exps.weight"
        for nm, ty in ((gate_name, r["gu_type"]), (up_name, r["gu_type"]), (down_name, r["d_type"])):
            t = tensor_by_name.get(nm)
            if t is None:
                die(f"expert tensor {nm} is not in the kept set")
            if t["type"] != ty:
                die(f"{nm}: GGUF type {t['type']} but native_experts.txt says {ty}")
            if t["size"] != r["blob"] * ne_n_expert:
                die(f"{nm}: payload {t['size']} != blob {r['blob']} x {ne_n_expert} experts")
        for role in ("gate", "up", "down"):
            if r[role] not in abs_map:
                die(f"layer {l} {role} absolute offset {r[role]} does not map into the minimal GGUF")
        ne_lines.append(f"{l} {r['gu_type']} {r['d_type']} {arena_at} {r['blob']} "
                        f"{abs_map[r['gate']]} {abs_map[r['up']]} {abs_map[r['down']]}")
        arena_at += r["blob"] * ne_n_expert
    ne_total = arena_at
    ne_header = (f"# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                 f"[shard] (n_expert {ne_n_expert}, total {ne_total}; absolute offsets in {stem}.gguf, or in the "
                 f"named shard beside it)")
    with open(os.path.join(out_pack, "native_experts.txt"), "w", encoding="utf-8") as f:
        f.write(ne_header + "\n")
        for line in ne_lines:
            f.write(line + "\n")
    print(f"      {n_layers} layer rows, arena {ne_total} B ({ne_total >> 20} MiB)", flush=True)

    # ---- tokenizer + tool metadata
    src_tok = os.path.join(src_pack, "tokenizer")
    if os.path.isdir(src_tok):
        shutil.copytree(src_tok, os.path.join(out_pack, "tokenizer"), dirs_exist_ok=True)
    for j in ("conversions.json", "compat-bf16.json"):
        p = os.path.join(src_pack, j)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(out_pack, j))

    # ---- verification
    print("[6/7] verifying the outputs...", flush=True)
    hdr2 = parse_header(out_gguf)
    if hdr2["n_tensors"] != len(kept_sorted) or hdr2["n_kv"] != hdr["n_kv"]:
        die(f"re-parse: {hdr2['n_tensors']} tensors / {hdr2['n_kv']} KV, expected {len(kept_sorted)} / {hdr['n_kv']}")
    if align(hdr2["header_end"], 32) != new_data_start:
        die("re-parse: data_start does not match the written layout")
    bc = [kv for kv in hdr2["kvs"] if kv["key"] == "qwen4exp.block_count"][0]
    if struct.unpack("<I", bc["payload"][:4])[0] != n_layers:
        die("re-parse: block_count was not rewritten")
    for key, want_elem in (("qwen4exp.attention.recurrent_layers", 7),
                           ("qwen4exp.attention.compress_ratios", 4)):
        kv = [k for k in hdr2["kvs"] if k["key"] == key][0]
        elem, count = struct.unpack_from("<IQ", kv["payload"], 0)
        if elem != want_elem or count != n_layers:
            die(f"re-parse: {key} has elem {elem} count {count}")
    new_by_name = {t["name"]: t for t in hdr2["tensors"]}
    for t in kept_sorted:
        t2 = new_by_name[t["name"]]
        if t2["dims"] != t["dims"] or t2["type"] != t["type"]:
            die(f"re-parse: {t['name']} shape/type changed")
        if t2["off"] != new_offsets[id(t)]:
            die(f"re-parse: {t['name']} offset mismatch")
        s_hash = sha_head_tail(src_gguf, src_data_start + t["off"], t["size"])
        d_hash = sha_head_tail(out_gguf, new_data_start + new_offsets[id(t)], t["size"])
        if s_hash != d_hash:
            die(f"content check: {t['name']} differs between source and slice")
    # dense.bin rows
    if os.path.getsize(os.path.join(out_pack, "dense.bin")) != new_pool:
        die("dense.bin size != new pool")
    with open(os.path.join(src_pack, "dense.bin"), "rb") as s, \
            open(os.path.join(out_pack, "dense.bin"), "rb") as o:
        for (s_off, s_size, d_off), r in zip(dense_plan, [x for x in new_rows if int(x[9]) == 0 or int(x[6]) != 0]):
            if sha_head_tail_src(s, s_off, s_size) != sha_head_tail_src(o, d_off, s_size):
                die(f"dense.bin content check failed at row {r[0]}")
    # index re-parse + shape-only coverage
    _, rows2, align2, pool2 = parse_index(os.path.join(out_pack, "index.txt"))
    if align2 != src_align_pack or pool2 != new_pool or len(rows2) != len(new_rows):
        die("index.txt re-parse mismatch")
    shape_only = [r[0] for r in rows2 if int(r[9]) != 0 and int(r[6]) == 0]
    ok_suffixes = (".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight", ".attn_q.weight", ".attn_k.weight",
                   ".attn_v.weight", ".attn_output.weight", ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight",
                   ".ffn_down_shexp.weight")
    for nm in shape_only:
        if nm in ("output.weight", "token_embd.weight"):
            continue  # skipped via --native head / native pack rules
        if not (nm.startswith("blk.") and nm.endswith(ok_suffixes)):
            die(f"shape-only row {nm} is not in the runtime skip set - the load would refuse it")
    print("      GGUF re-parse, content hashes, dense.bin, index.txt: all OK", flush=True)

    # ---- manifest
    print("[7/7] writing manifest...", flush=True)
    manifest = {
        "generated_by": "tools/make_minimal_qwen4.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_gguf": src_gguf,
        "source_pack": src_pack,
        "layers": n_layers,
        "source_block_count": src_n_layers,
        "output_gguf": out_gguf,
        "output_gguf_bytes": out_size,
        "output_pack": out_pack,
        "data_start": new_data_start,
        "tensors_kept": len(kept_sorted),
        "expert_tensors_kept": n_experts_kept,
        "index_rows": len(new_rows),
        "dense_pool_bytes": new_pool,
        "native_expert_arena_bytes": ne_total,
        "n_expert": ne_n_expert,
        "run_with": "STRATA_MINIMAL_MODEL=1",
        "tensors": [{"name": t["name"], "dims": list(t["dims"]), "type": t["type"],
                     "src_off": t["off"], "new_off": new_offsets[id(t)], "bytes": t["size"]}
                    for t in kept_sorted],
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)

    dt = time.time() - t0
    print(f"done in {dt:.1f} s:  {out_gguf}\n               {out_pack}/\n               {out_dir}/manifest.json")
    print("\nrun it with (the engine's strict guards yield to a strict prefix only under this switch):")
    print(f"  STRATA_MINIMAL_MODEL=1 strata --gpu 0 --pack {out_pack} --native {out_gguf} \\")
    print(f"    --native-dense-gguf {out_gguf} --ple-gguf <the model's PLE shard> \\")
    print(f"    --expert-cache auto --vram-reserve-mib 512 --max-context 512 --kv int8 \\")
    print(f"    --tokens \"1,2,3,4,5,6,7,8\" --max-new 4")


def sha_head_tail_src(f, off, size):
    """sha256 over the first and last HASH_BYTES of [off, off+size) in an open file object."""
    h = hashlib.sha256()
    n = min(size, HASH_BYTES)
    f.seek(off)
    h.update(f.read(n))
    if size > HASH_BYTES:
        f.seek(off + size - HASH_BYTES)
        h.update(f.read(HASH_BYTES))
    return h.hexdigest()


if __name__ == "__main__":
    main()